"""Helpers for parsing and hydrating PAPER_SEARCH_RESULTS blocks."""

from __future__ import annotations

import csv
import json
import logging
import re
from pathlib import Path

logger = logging.getLogger(__name__)
_PAPER_RESULTS_RE = re.compile(
    r"<PAPER_SEARCH_RESULTS>\s*([\s\S]*?)\s*</PAPER_SEARCH_RESULTS>",
    re.IGNORECASE,
)
_paper_lookup_cache: dict[Path, dict[str, dict[str, str]]] = {}


def build_paper_results(answer: str, corpus_file: Path, max_results: int = 100) -> dict | None:
    payload = extract_paper_result_ids(answer)
    if payload is None:
        return None
    return hydrate_paper_result_payload(payload, corpus_file=corpus_file, max_results=max_results)


def extract_paper_result_ids(answer: str) -> dict | None:
    answer = answer or ""
    candidates: list[str] = []
    match = _PAPER_RESULTS_RE.search(answer)
    if match:
        candidates.append(match.group(1))
    if '"paper_id"' in answer or "'paper_id'" in answer:
        candidates.append(answer)

    for candidate in candidates:
        payload = _decode_paper_results_payload(candidate)
        if payload is not None:
            return payload
    return None


def hydrate_paper_result_payload(payload: dict, *, corpus_file: Path, max_results: int = 100) -> dict:
    if not isinstance(payload, dict):
        payload = {"results": []}

    by_id: dict[str, dict] = {}
    for raw_item in payload.get("results", []):
        if not isinstance(raw_item, dict):
            continue
        paper_id = str(raw_item.get("paper_id") or "").strip()
        if not paper_id:
            continue
        try:
            score = float(raw_item.get("score", 0))
        except (TypeError, ValueError):
            score = 0.0
        score = max(0.0, min(score, 1.0))
        old = by_id.get(paper_id)
        if old is None or score > old["score"]:
            by_id[paper_id] = {"paper_id": paper_id, "score": score}

    ranked = sorted(by_id.values(), key=lambda item: item["score"], reverse=True)[:max_results]
    lookup = _get_paper_lookup(corpus_file)
    results = []
    missing = []
    for item in ranked:
        paper = lookup.get(item["paper_id"])
        if paper is None:
            missing.append(item["paper_id"])
            title = ""
            abstract = ""
        else:
            title = paper["title"]
            abstract = paper["abstract"]
        results.append({
            "paper_id": item["paper_id"],
            "title": title,
            "abstract": abstract,
            "score": item["score"],
        })

    return {"total": len(results), "results": results, "missing": missing}


def _decode_paper_results_payload(text: str) -> dict | None:
    text = (text or "").strip()
    if not text:
        return None
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text).strip()
    text = re.sub(r"</PAPER_SEARCH_RESULTS>[\s\S]*$", "", text, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r",\s*([}\]])", r"\1", text)

    decoder = json.JSONDecoder()
    for source in (cleaned, text):
        start = source.find("{")
        while start >= 0:
            try:
                payload, _ = decoder.raw_decode(source[start:])
            except json.JSONDecodeError:
                start = source.find("{", start + 1)
                continue
            if isinstance(payload, dict) and isinstance(payload.get("results"), list):
                return payload
            start = source.find("{", start + 1)
    logger.warning("Failed to parse PAPER_SEARCH_RESULTS JSON payload")
    return None


def _get_paper_lookup(corpus_file: Path) -> dict[str, dict[str, str]]:
    corpus_file = corpus_file.resolve(strict=False)
    if corpus_file in _paper_lookup_cache:
        return _paper_lookup_cache[corpus_file]
    lookup: dict[str, dict[str, str]] = {}
    if not corpus_file.exists():
        _paper_lookup_cache[corpus_file] = lookup
        return lookup
    with corpus_file.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            paper_id = (row.get("paper_id") or "").strip()
            if not paper_id:
                continue
            lookup[paper_id] = {
                "paper_id": paper_id,
                "title": row.get("title") or "",
                "abstract": row.get("abstract") or "",
            }
    _paper_lookup_cache[corpus_file] = lookup
    return lookup
