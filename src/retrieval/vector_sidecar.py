"""Runtime hybrid sidecar corpus generation.

This module builds a query-specific TSV under ``data/vector_sidecar_runtime``:

    query rewrites -> rewritten BM25 topK + original BM25 topK
    + HyDE Qdrant vector topK -> weighted RRF -> atomic TSV write

The public ``generate_vector_sidecar_tsv`` name is kept for compatibility with
the existing request pipeline. It writes a hybrid retrieval sidecar sorted by
RRF score descending.
"""

from __future__ import annotations

import csv
import heapq
import json
import math
import re
import sys
import time
import urllib.error
import urllib.request
import uuid
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data"


class VectorSidecarError(RuntimeError):
    """Raised when runtime sidecar generation fails."""


@dataclass(frozen=True)
class VectorSidecarConfig:
    embedding_url: str = "http://localhost:8001/encode"
    qdrant_url: str = "http://localhost:6333"
    collection: str = "litsearch_papers_jina_1024"
    top_k: int = 2000
    bm25_top_k: int = 2000
    output_top_k: int = 1000
    rrf_k: int = 60
    vector_weight: float = 2.0
    qdrant_exact: bool = False
    data_root: Path = DEFAULT_DATA_ROOT
    corpus_path: str = "corpus.tsv"
    include_full_text: bool = True
    full_text_corpus_path: str = ""
    sidecar_dir: str = "vector_sidecar_runtime"
    abstract_chars: int = 2000
    full_text_chars: int = 0
    timeout_seconds: float = 30.0


@dataclass(frozen=True)
class VectorSidecarResult:
    relative_path: str
    absolute_path: Path
    returned_count: int
    bm25_count: int
    bm25_rewrite_count: int
    bm25_original_count: int
    vector_count: int
    full_text_count: int
    embedding_ms: int
    qdrant_ms: int
    bm25_ms: int
    rrf_ms: int
    write_ms: int
    total_ms: int
    bm25_query: str
    vector_query: str
    hyde_abstract: str
    vector_weight: float
    top_result_ids: list[str]


@dataclass(frozen=True)
class _CorpusDoc:
    paper_id: str
    title: str
    abstract: str


@dataclass
class _BM25Index:
    path: Path
    mtime_ns: int
    size: int
    docs: list[_CorpusDoc]
    title_lengths: list[int]
    abstract_lengths: list[int]
    normalized_titles: list[str]
    avg_title_len: float
    avg_abstract_len: float
    postings: dict[str, list[tuple[int, int, int]]]


_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+\-/]*|[\u4e00-\u9fff]+")
_BM25_INDEX_CACHE: dict[Path, _BM25Index] = {}


def generate_vector_sidecar_tsv(
    query: str,
    *,
    session_id: str | None = None,
    bm25_query: str | None = None,
    vector_query: str | None = None,
    hyde_abstract: str | None = None,
    config: VectorSidecarConfig | None = None,
) -> VectorSidecarResult:
    """Generate a query-specific hybrid sidecar TSV.

    The returned ``relative_path`` is relative to ``config.data_root`` and is
    suitable for ``grep_search_default_corpus_path``.
    """
    if not query or not query.strip():
        raise VectorSidecarError("query must be a non-empty string")

    cfg = config or VectorSidecarConfig()
    _validate_config(cfg)
    bm25_query_text = (bm25_query or query).strip()
    vector_query_text = (vector_query or query).strip()
    hyde_abstract_text = (hyde_abstract or vector_query_text or query).strip()

    started = time.perf_counter()
    data_root = Path(cfg.data_root)
    sidecar_root = data_root / cfg.sidecar_dir
    sidecar_root.mkdir(parents=True, exist_ok=True)
    final_path = sidecar_root / _build_filename(session_id)
    tmp_path = final_path.with_suffix(final_path.suffix + ".tmp")

    try:
        bm25_rewrite_results, bm25_rewrite_ms = _search_bm25(bm25_query_text, cfg)
        bm25_original_results, bm25_original_ms = _search_bm25(query, cfg)
        bm25_ms = bm25_rewrite_ms + bm25_original_ms
        embedding, embedding_ms = _embed_query(hyde_abstract_text, cfg)
        points, qdrant_ms = _query_qdrant(embedding, cfg)
        vector_results = _points_to_docs(points)
        merged_all, rrf_ms = _weighted_rrf_merge(
            [bm25_rewrite_results, bm25_original_results, vector_results],
            weights=[1.0, 1.0, cfg.vector_weight],
            k=cfg.rrf_k,
        )
        merged = merged_all[:cfg.output_top_k]
        full_text_count = _attach_full_text(merged, cfg)
        include_full_text = cfg.include_full_text and bool(cfg.full_text_corpus_path)
        write_ms = _write_runtime_tsv(
            tmp_path,
            final_path,
            merged,
            cfg.abstract_chars,
            include_full_text=include_full_text,
            full_text_chars=cfg.full_text_chars,
        )
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    total_ms = round((time.perf_counter() - started) * 1000)
    relative_path = final_path.relative_to(data_root).as_posix()
    return VectorSidecarResult(
        relative_path=relative_path,
        absolute_path=final_path,
        returned_count=len(merged),
        bm25_count=len(bm25_rewrite_results) + len(bm25_original_results),
        bm25_rewrite_count=len(bm25_rewrite_results),
        bm25_original_count=len(bm25_original_results),
        vector_count=len(vector_results),
        full_text_count=full_text_count,
        embedding_ms=round(embedding_ms),
        qdrant_ms=round(qdrant_ms),
        bm25_ms=round(bm25_ms),
        rrf_ms=round(rrf_ms),
        write_ms=round(write_ms),
        total_ms=total_ms,
        bm25_query=bm25_query_text,
        vector_query=vector_query_text,
        hyde_abstract=hyde_abstract_text,
        vector_weight=cfg.vector_weight,
        top_result_ids=[str(doc.get("paper_id", "")) for doc in merged[:20]],
    )


def _validate_config(config: VectorSidecarConfig) -> None:
    if config.top_k <= 0:
        raise VectorSidecarError("top_k must be positive")
    if config.bm25_top_k <= 0:
        raise VectorSidecarError("bm25_top_k must be positive")
    if config.output_top_k <= 0:
        raise VectorSidecarError("output_top_k must be positive")
    if config.rrf_k <= 0:
        raise VectorSidecarError("rrf_k must be positive")
    if config.vector_weight <= 0:
        raise VectorSidecarError("vector_weight must be positive")
    if config.abstract_chars < 0:
        raise VectorSidecarError("abstract_chars must be >= 0")
    if config.full_text_chars < 0:
        raise VectorSidecarError("full_text_chars must be >= 0")
    if not config.sidecar_dir or Path(config.sidecar_dir).is_absolute():
        raise VectorSidecarError("sidecar_dir must be a relative directory name")
    if not config.corpus_path:
        raise VectorSidecarError("corpus_path must be a non-empty path")
    if config.include_full_text and config.full_text_corpus_path:
        full_text_path = _resolve_full_text_corpus_path(config)
        if not full_text_path.exists():
            raise VectorSidecarError(f"full_text_corpus_path not found: {full_text_path}")


def _build_filename(session_id: str | None) -> str:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    suffix = _safe_identifier(session_id) if session_id else uuid.uuid4().hex[:8]
    return f"{stamp}_{suffix}.tsv"


def _safe_identifier(value: str | None) -> str:
    text = value or uuid.uuid4().hex[:8]
    text = re.sub(r"[^A-Za-z0-9_-]+", "", text)
    return (text or uuid.uuid4().hex[:8])[:48]


def _post_json(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
    except urllib.error.HTTPError as exc:
        error_body = exc.read().decode("utf-8", "replace")
        raise VectorSidecarError(
            f"HTTP {exc.code} from {url}: {error_body[:500]}"
        ) from exc
    except urllib.error.URLError as exc:
        raise VectorSidecarError(f"Could not reach {url}: {exc}") from exc

    try:
        return json.loads(raw.decode("utf-8"))
    except json.JSONDecodeError as exc:
        sample = raw[:500].decode("utf-8", "replace")
        raise VectorSidecarError(f"Invalid JSON from {url}: {sample}") from exc


def _embed_query(query: str, config: VectorSidecarConfig) -> tuple[list[float], float]:
    started = time.perf_counter()
    data = _post_json(
        config.embedding_url,
        {"texts": [query]},
        config.timeout_seconds,
    )
    embedding_ms = (time.perf_counter() - started) * 1000
    embeddings = data.get("embeddings")
    if not embeddings or not isinstance(embeddings, list):
        raise VectorSidecarError("Embedding response did not contain embeddings")
    embedding = embeddings[0]
    if not isinstance(embedding, list) or not embedding:
        raise VectorSidecarError("Embedding response did not contain a vector")
    return embedding, embedding_ms


def _query_qdrant(
    embedding: list[float],
    config: VectorSidecarConfig,
) -> tuple[list[dict[str, Any]], float]:
    url = (
        f"{config.qdrant_url.rstrip('/')}/collections/"
        f"{config.collection}/points/query"
    )
    payload = {
        "query": embedding,
        "limit": config.top_k,
        "with_payload": True,
    }
    if config.qdrant_exact:
        payload["params"] = {"exact": True}
    started = time.perf_counter()
    data = _post_json(url, payload, config.timeout_seconds)
    qdrant_ms = (time.perf_counter() - started) * 1000

    result = data.get("result")
    if isinstance(result, dict) and isinstance(result.get("points"), list):
        return result["points"], qdrant_ms
    if isinstance(result, list):
        return result, qdrant_ms
    raise VectorSidecarError("Qdrant response did not contain result.points")


def _search_bm25(query: str, config: VectorSidecarConfig) -> tuple[list[dict[str, Any]], float]:
    started = time.perf_counter()
    index = _load_bm25_index(config)
    query_terms = _unique_terms(_tokenize(query))
    if not query_terms:
        return [], (time.perf_counter() - started) * 1000

    scores: dict[int, float] = {}
    for term in query_terms:
        postings = index.postings.get(term)
        if not postings:
            continue

        idf = _idf(len(index.docs), len(postings))
        for doc_idx, title_tf, abstract_tf in postings:
            score = 0.0
            if title_tf:
                score += 3.0 * _bm25_field_score(
                    tf=title_tf,
                    doc_len=index.title_lengths[doc_idx],
                    avg_len=index.avg_title_len,
                    idf=idf,
                )
            if abstract_tf:
                score += _bm25_field_score(
                    tf=abstract_tf,
                    doc_len=index.abstract_lengths[doc_idx],
                    avg_len=index.avg_abstract_len,
                    idf=idf,
                )
            if score:
                scores[doc_idx] = scores.get(doc_idx, 0.0) + score

    _apply_title_phrase_boost(scores, query, query_terms, index)

    ranked = heapq.nlargest(config.bm25_top_k, scores.items(), key=lambda item: item[1])
    results: list[dict[str, Any]] = []
    for doc_idx, score in ranked:
        doc = index.docs[doc_idx]
        results.append({
            "paper_id": doc.paper_id,
            "title": doc.title,
            "abstract": doc.abstract,
            "bm25_score": score,
        })

    return results, (time.perf_counter() - started) * 1000


def _load_bm25_index(config: VectorSidecarConfig) -> _BM25Index:
    path = _resolve_corpus_path(config)
    try:
        stat = path.stat()
    except OSError as exc:
        raise VectorSidecarError(f"BM25 corpus not found: {path}") from exc

    cached = _BM25_INDEX_CACHE.get(path)
    if cached and cached.mtime_ns == stat.st_mtime_ns and cached.size == stat.st_size:
        return cached

    docs: list[_CorpusDoc] = []
    title_lengths: list[int] = []
    abstract_lengths: list[int] = []
    normalized_titles: list[str] = []
    postings: dict[str, list[tuple[int, int, int]]] = {}

    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            paper_id = _tsv_cell(row.get("paper_id", ""))
            if not paper_id:
                continue

            title = _tsv_cell(row.get("title", ""))
            abstract = _tsv_cell(row.get("abstract", ""))
            doc_idx = len(docs)
            docs.append(_CorpusDoc(paper_id=paper_id, title=title, abstract=abstract))

            title_tokens = _tokenize(title)
            abstract_tokens = _tokenize(abstract)
            title_lengths.append(len(title_tokens))
            abstract_lengths.append(len(abstract_tokens))
            normalized_titles.append(" ".join(title_tokens))

            title_counts = Counter(title_tokens)
            abstract_counts = Counter(abstract_tokens)
            for term in set(title_counts) | set(abstract_counts):
                postings.setdefault(term, []).append((
                    doc_idx,
                    int(title_counts.get(term, 0)),
                    int(abstract_counts.get(term, 0)),
                ))

    if not docs:
        raise VectorSidecarError(f"BM25 corpus is empty: {path}")

    index = _BM25Index(
        path=path,
        mtime_ns=stat.st_mtime_ns,
        size=stat.st_size,
        docs=docs,
        title_lengths=title_lengths,
        abstract_lengths=abstract_lengths,
        normalized_titles=normalized_titles,
        avg_title_len=sum(title_lengths) / max(1, len(title_lengths)),
        avg_abstract_len=sum(abstract_lengths) / max(1, len(abstract_lengths)),
        postings=postings,
    )
    _BM25_INDEX_CACHE[path] = index
    return index


def _resolve_corpus_path(config: VectorSidecarConfig) -> Path:
    requested = Path(config.corpus_path)
    data_root = Path(config.data_root).resolve(strict=False)
    candidate = requested if requested.is_absolute() else data_root / requested
    resolved = candidate.resolve(strict=False)
    if resolved != data_root and data_root not in resolved.parents:
        raise VectorSidecarError(
            f"BM25 corpus path must stay inside {data_root}: {config.corpus_path!r}"
        )
    return resolved


def _resolve_full_text_corpus_path(config: VectorSidecarConfig) -> Path:
    requested = Path(config.full_text_corpus_path).expanduser()
    if requested.is_absolute():
        return requested.resolve(strict=False)
    return (PROJECT_ROOT / requested).resolve(strict=False)


def _tokenize(text: Any) -> list[str]:
    raw_tokens = _TOKEN_RE.findall(str(text or "").lower())
    tokens: list[str] = []
    for token in raw_tokens:
        if len(token) > 1:
            tokens.append(token)
        if any(sep in token for sep in ("-", "/", "_")):
            for part in re.split(r"[-/_]+", token):
                if len(part) > 1:
                    tokens.append(part)
    return tokens


def _unique_terms(tokens: list[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for token in tokens:
        if token not in seen:
            seen.add(token)
            unique.append(token)
    return unique


def _idf(num_docs: int, doc_freq: int) -> float:
    return math.log(1.0 + (num_docs - doc_freq + 0.5) / (doc_freq + 0.5))


def _bm25_field_score(
    *,
    tf: int,
    doc_len: int,
    avg_len: float,
    idf: float,
    k1: float = 1.2,
    b: float = 0.75,
) -> float:
    if tf <= 0:
        return 0.0
    normalized_len = doc_len / max(avg_len, 1e-9)
    denom = tf + k1 * (1.0 - b + b * normalized_len)
    return idf * (tf * (k1 + 1.0)) / denom


def _apply_title_phrase_boost(
    scores: dict[int, float],
    query: str,
    query_terms: list[str],
    index: _BM25Index,
) -> None:
    if not scores:
        return

    phrases = _query_phrase_chunks(query, query_terms)
    if not phrases:
        return

    for doc_idx in list(scores.keys()):
        normalized_title = index.normalized_titles[doc_idx]
        for phrase, terms in phrases:
            if phrase and phrase in normalized_title:
                avg_idf = sum(_idf(len(index.docs), len(index.postings.get(t, ()))) for t in terms)
                avg_idf /= max(1, len(terms))
                scores[doc_idx] += 6.0 * avg_idf


def _query_phrase_chunks(query: str, query_terms: list[str]) -> list[tuple[str, list[str]]]:
    chunks = re.split(r"[;,\n|()]+", query)
    phrases: list[tuple[str, list[str]]] = []
    seen: set[str] = set()

    for chunk in chunks:
        terms = _unique_terms(_tokenize(chunk))
        if 2 <= len(terms) <= 10:
            phrase = " ".join(terms)
            if phrase not in seen:
                seen.add(phrase)
                phrases.append((phrase, terms))

    if 2 <= len(query_terms) <= 10:
        phrase = " ".join(query_terms)
        if phrase not in seen:
            phrases.append((phrase, query_terms))

    return phrases


def _points_to_docs(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    docs: list[dict[str, Any]] = []
    for point in points:
        payload = point.get("payload") or {}
        docs.append({
            "paper_id": _paper_id(point),
            "title": _tsv_cell(payload.get("title", "")),
            "abstract": _tsv_cell(payload.get("abstract", "")),
            "vector_score": point.get("score"),
        })
    return docs


def _attach_full_text(docs: list[dict[str, Any]], config: VectorSidecarConfig) -> int:
    if not docs or not config.include_full_text or not config.full_text_corpus_path:
        return 0

    wanted_ids = {
        str(doc.get("paper_id", "")).strip()
        for doc in docs
        if str(doc.get("paper_id", "")).strip()
    }
    if not wanted_ids:
        return 0

    full_text_by_id = _load_full_text_for_ids(
        _resolve_full_text_corpus_path(config),
        wanted_ids,
    )
    for doc in docs:
        paper_id = str(doc.get("paper_id", "")).strip()
        doc["full_text"] = full_text_by_id.get(paper_id, "")
    return sum(1 for doc in docs if doc.get("full_text"))


def _load_full_text_for_ids(path: Path, paper_ids: set[str]) -> dict[str, str]:
    _raise_csv_field_limit()
    found: dict[str, str] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            paper_id = _tsv_cell(row.get("paper_id", ""))
            if paper_id not in paper_ids or paper_id in found:
                continue
            found[paper_id] = _tsv_cell(row.get("full_text", ""))
            if len(found) >= len(paper_ids):
                break
    return found


def _rrf_merge(result_lists: list[list[dict[str, Any]]], k: int = 60) -> tuple[list[dict[str, Any]], float]:
    return _weighted_rrf_merge(result_lists, weights=[1.0] * len(result_lists), k=k)


def _weighted_rrf_merge(
    result_lists: list[list[dict[str, Any]]],
    weights: list[float],
    k: int = 60,
) -> tuple[list[dict[str, Any]], float]:
    started = time.perf_counter()
    if len(weights) != len(result_lists):
        raise VectorSidecarError("weights length must match result_lists length")

    scores: dict[str, float] = {}
    docs: dict[str, dict[str, Any]] = {}

    for weight, results in zip(weights, result_lists):
        for rank, doc in enumerate(results, start=1):
            paper_id = str(doc.get("paper_id", "")).strip()
            if not paper_id:
                continue

            scores[paper_id] = scores.get(paper_id, 0.0) + weight / (k + rank)

            if paper_id not in docs:
                docs[paper_id] = dict(doc)
            else:
                for key in ("bm25_score", "vector_score"):
                    if doc.get(key) is not None:
                        docs[paper_id][key] = doc[key]

    merged: list[dict[str, Any]] = []
    for paper_id, score in sorted(scores.items(), key=lambda item: item[1], reverse=True):
        doc = docs[paper_id]
        doc["rrf_score"] = score
        merged.append(doc)

    return merged, (time.perf_counter() - started) * 1000


def _write_runtime_tsv(
    tmp_path: Path,
    final_path: Path,
    docs: list[dict[str, Any]],
    abstract_chars: int,
    *,
    include_full_text: bool = False,
    full_text_chars: int = 0,
) -> float:
    started = time.perf_counter()
    max_score = max((float(doc.get("rrf_score") or 0.0) for doc in docs), default=0.0)
    with tmp_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        header = ["paper_id", "score", "title", "abstract"]
        if include_full_text:
            header.append("full_text")
        writer.writerow(header)
        for doc in docs:
            row = [
                _tsv_cell(doc.get("paper_id", "")),
                _score_cell(_normalized_total_score(doc.get("rrf_score"), max_score)),
                _tsv_cell(doc.get("title", "")),
                _tsv_cell(doc.get("abstract", ""), abstract_chars),
            ]
            if include_full_text:
                row.append(_tsv_cell(doc.get("full_text", ""), full_text_chars))
            writer.writerow(row)
    tmp_path.replace(final_path)
    return (time.perf_counter() - started) * 1000


def _normalized_total_score(score: Any, max_score: float) -> float:
    if max_score <= 0:
        return 0.0
    try:
        value = float(score)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, value / max_score))


def _paper_id(point: dict[str, Any]) -> str:
    payload = point.get("payload") or {}
    paper_id = payload.get("paper_id", point.get("id", ""))
    return "" if paper_id is None else str(paper_id)


def _tsv_cell(value: Any, limit: int = 0) -> str:
    text = "" if value is None else str(value)
    text = text.replace("\t", " ").replace("\r", " ").replace("\n", " ").strip()
    if limit and len(text) > limit:
        return text[:limit]
    return text


def _score_cell(value: Any) -> str:
    if value is None or value == "":
        return ""
    try:
        return f"{float(value):.8g}"
    except (TypeError, ValueError):
        return ""


def _raise_csv_field_limit() -> None:
    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:
            limit //= 10
