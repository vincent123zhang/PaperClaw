"""HTTP rerank client for paper candidates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx


class RerankError(RuntimeError):
    """Raised when the rerank service cannot produce a usable ordering."""


@dataclass(frozen=True)
class RerankedPaper:
    paper_id: str
    index: int
    score: float | None = None


@dataclass(frozen=True)
class RerankedText:
    index: int
    score: float | None = None


def rerank_papers(
    *,
    query: str,
    papers: list[dict[str, str]],
    base_url: str,
    timeout_seconds: float,
    top_k: int,
    abstract_chars: int,
    include_snippet: bool = False,
) -> list[dict[str, str]]:
    if not query.strip():
        raise RerankError("query must be non-empty")
    if not papers:
        return []

    limited_papers = papers[: max(1, min(int(top_k), len(papers)))]
    texts = [
        _paper_text(
            paper,
            abstract_chars=abstract_chars,
            include_snippet=include_snippet,
        )
        for paper in limited_papers
    ]
    data = _post_rerank(
        query=query,
        texts=texts,
        base_url=base_url,
        timeout_seconds=timeout_seconds,
    )

    ranked_refs = _parse_rerank_response(data, limited_papers)
    if not ranked_refs:
        raise RerankError("rerank response did not contain any ranked results")

    ranked: list[dict[str, str]] = []
    seen: set[str] = set()
    for ref in ranked_refs:
        if ref.index < 0 or ref.index >= len(limited_papers):
            continue
        paper = dict(limited_papers[ref.index])
        paper_id = paper.get("paper_id", "")
        if not paper_id or paper_id in seen:
            continue
        seen.add(paper_id)
        if ref.score is not None:
            paper["rerank_score"] = f"{ref.score:.8g}"
        ranked.append(paper)

    return ranked


def rerank_texts(
    *,
    query: str,
    texts: list[str],
    base_url: str,
    timeout_seconds: float,
    top_k: int | None = None,
) -> list[RerankedText]:
    if not query.strip():
        raise RerankError("query must be non-empty")
    if not texts:
        return []

    limit = len(texts) if top_k is None else max(1, min(int(top_k), len(texts)))
    limited_texts = [str(text or "").strip() for text in texts[:limit]]
    data = _post_rerank(
        query=query,
        texts=limited_texts,
        base_url=base_url,
        timeout_seconds=timeout_seconds,
    )
    ranked_refs = _parse_text_rerank_response(data, len(limited_texts))
    if not ranked_refs:
        raise RerankError("rerank response did not contain any ranked results")
    return ranked_refs


def _post_rerank(
    *,
    query: str,
    texts: list[str],
    base_url: str,
    timeout_seconds: float,
) -> Any:
    payload = {"query": query, "texts": texts}

    try:
        response = httpx.post(
            _rerank_url(base_url),
            json=payload,
            timeout=float(timeout_seconds),
        )
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as exc:
        detail = exc.response.text.strip()
        message = str(exc)
        if detail:
            message = f"{message}; response={detail[:1000]}"
        raise RerankError(message) from exc
    except (httpx.HTTPError, ValueError) as exc:
        raise RerankError(str(exc)) from exc


def _rerank_url(base_url: str) -> str:
    base = base_url.strip().rstrip("/")
    if not base:
        raise RerankError("rerank_base_url must be non-empty")
    if base.endswith("/rerank"):
        return base
    return f"{base}/rerank"


def _paper_text(
    paper: dict[str, str],
    *,
    abstract_chars: int,
    include_snippet: bool = False,
) -> str:
    title = str(paper.get("title", "")).strip()
    abstract = _paper_abstract(paper, abstract_chars=abstract_chars)
    parts = [f"Title: {title}", f"Abstract: {abstract}"]
    if include_snippet:
        snippet = str(paper.get("snippet", "")).strip()
        if snippet:
            parts.append(f"Matched full-text snippet (weak evidence): {snippet}")
    return "\n\n".join(part for part in parts if part.strip()).strip()


def _paper_abstract(paper: dict[str, str], *, abstract_chars: int) -> str:
    abstract = str(paper.get("abstract", "")).strip()
    if abstract_chars > 0 and len(abstract) > abstract_chars:
        return abstract[:abstract_chars]
    return abstract


def _parse_rerank_response(data: Any, papers: list[dict[str, str]]) -> list[RerankedPaper]:
    if isinstance(data, dict) and isinstance(data.get("scores"), list):
        ranked = [
            RerankedPaper(
                paper_id=str(paper.get("paper_id", "")),
                index=idx,
                score=_coerce_score(score) or 0.0,
            )
            for idx, (paper, score) in enumerate(zip(papers, data["scores"]))
        ]
        return sorted(ranked, key=lambda item: item.score or 0.0, reverse=True)

    raw_results = data
    if isinstance(data, dict):
        raw_results = data.get("results", data.get("data", []))
    if not isinstance(raw_results, list):
        return []

    id_to_index = {
        str(paper.get("paper_id", "")): idx
        for idx, paper in enumerate(papers)
        if str(paper.get("paper_id", ""))
    }
    ranked: list[RerankedPaper] = []
    for item in raw_results:
        if not isinstance(item, dict):
            continue
        index = _coerce_index(_first_present(
            item,
            "index",
            "document_index",
            "doc_index",
        ))
        if index is None:
            document_id = _result_document_id(item)
            index = id_to_index.get(document_id)
        if index is None:
            continue
        ranked.append(RerankedPaper(
            paper_id=str(papers[index].get("paper_id", "")) if 0 <= index < len(papers) else "",
            index=index,
            score=_coerce_score(_first_present(
                item,
                "score",
                "relevance_score",
                "rerank_score",
            )),
        ))
    return ranked


def _parse_text_rerank_response(data: Any, text_count: int) -> list[RerankedText]:
    if isinstance(data, dict) and isinstance(data.get("scores"), list):
        ranked = [
            RerankedText(
                index=idx,
                score=_coerce_score(score) or 0.0,
            )
            for idx, score in enumerate(data["scores"][:text_count])
        ]
        return sorted(ranked, key=lambda item: item.score or 0.0, reverse=True)

    raw_results = data
    if isinstance(data, dict):
        raw_results = data.get("results", data.get("data", []))
    if not isinstance(raw_results, list):
        return []

    ranked: list[RerankedText] = []
    for item in raw_results:
        if not isinstance(item, dict):
            continue
        index = _coerce_index(_first_present(
            item,
            "index",
            "document_index",
            "doc_index",
        ))
        if index is None or index < 0 or index >= text_count:
            continue
        ranked.append(RerankedText(
            index=index,
            score=_coerce_score(_first_present(
                item,
                "score",
                "relevance_score",
                "rerank_score",
            )),
        ))
    return ranked


def _first_present(item: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in item:
            return item[key]
    return None


def _result_document_id(item: dict[str, Any]) -> str:
    value = _first_present(item, "id", "document_id", "doc_id")
    if value is not None:
        return str(value)
    document = item.get("document")
    if isinstance(document, dict):
        value = _first_present(document, "id", "document_id", "doc_id")
        if value is not None:
            return str(value)
    return ""


def _coerce_index(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _coerce_score(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
