"""
PaperClaw LitSearch evaluation script.

Loads queries from dataset/queries.jsonl, calls the PaperClaw CLI runtime in
process, compares returned paper_id values with gold_corpusids, and writes
monitoring artifacts for later failure analysis.

Basic usage:
    python evaluate_your_system_on_litsearch.py --limit 10 --workers 1
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import re
import shutil
import time
import traceback
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

from tqdm import tqdm

# ========== Defaults ==========
QUERIES_FILE = str(Path(__file__).resolve().parent / "dataset" / "queries.jsonl")
MAX_WORKERS = 4
QUERY_LIMIT = 100
EVAL_K_VALUES = [5, 10, 20, 30]
SEARCH_TOP_K = max(EVAL_K_VALUES)
DEFAULT_OUTPUT_ROOT = "eval_logs"


logger = logging.getLogger("litsearch_eval")


def _json_default(value: Any) -> str:
    return str(value)


def _id_sort_key(value: str) -> tuple[int, Any]:
    text = str(value)
    return (0, int(text)) if text.isdigit() else (1, text)


def _sorted_ids(values: set[str] | list[str]) -> list[str]:
    return sorted((str(v) for v in values), key=_id_sort_key)


def _shorten(text: str, limit: int = 100) -> str:
    text = " ".join((text or "").split())
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate PaperClaw on LitSearch and write structured monitoring logs."
    )
    parser.add_argument("--queries-file", default=QUERIES_FILE)
    parser.add_argument("--include-events", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--grep-trace",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Extract per-call grep_search traces from runtime events and write grep_traces.* artifacts.",
    )
    parser.add_argument("--save-answer", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save-raw-response", action="store_true")
    parser.add_argument(
        "--save-sidecar",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Copy each query's runtime sidecar TSV into <output_dir>/sidecars/ so it survives for failure analysis.",
    )
    parser.add_argument(
        "--rank-good-threshold",
        type=int,
        default=10,
        help="A gold ranked beyond this position (but still in the final list) is flagged as a ranking issue.",
    )
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--limit", type=int, default=QUERY_LIMIT)
    parser.add_argument("--workers", type=int, default=MAX_WORKERS)
    parser.add_argument("--top-k", type=int, default=SEARCH_TOP_K)
    parser.add_argument("--max-turns", type=int, default=None)
    parser.add_argument("--max-search", type=int, default=None)
    return parser.parse_args()


def make_output_dir(args: argparse.Namespace) -> Path:
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path(args.output_root) / f"litsearch_cli_{stamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def setup_logging(output_dir: Path) -> None:
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    file_handler = logging.FileHandler(output_dir / "run.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)


def _flush_log_handlers() -> None:
    for handler in logger.handlers:
        handler.flush()


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )


def write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False, default=_json_default) + "\n")


def write_csv(path: Path, records: list[dict]) -> None:
    fieldnames = [
        "qid",
        "query_set",
        "specificity",
        "quality",
        "status",
        "failure_class",
        "hit_count",
        "gold_count",
        "first_hit_rank",
        "retrieved_count",
        "gold_in_sidecar_count",
        "approx_context_tokens",
        "grep_result_chars_max",
        "latency_ms",
        "turn_count",
        "session_id",
        "query",
        "gold_ids",
        "hit_ids",
        "top_result_ids",
        "grep_calls",
        "grep_saw_gold",
        "grep_unique_paper_ids_count",
        "grep_patterns",
        "grep_paths",
        "produced_output",
        "query_rewrite_applied",
        "tool_calls_total",
        "tool_errors_total",
        "duplicate_grep_count",
        "stopped_reason",
        "llm_retry_count",
        "llm_error_count",
        "fallback_used",
        "error",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            top_ids = [item.get("paper_id", "") for item in record.get("top_results", [])]
            ctx = record.get("context_stats", {}) or {}
            sidecar = record.get("sidecar", {}) or {}
            traj = record.get("trajectory", {}) or {}
            rewrite = record.get("query_rewrite", {}) or {}
            writer.writerow({
                "qid": record.get("qid"),
                "query_set": record.get("query_set"),
                "specificity": record.get("specificity"),
                "quality": record.get("quality"),
                "status": record.get("status"),
                "failure_class": record.get("failure_class"),
                "hit_count": record.get("hit_count"),
                "gold_count": record.get("gold_count"),
                "first_hit_rank": record.get("first_hit_rank"),
                "retrieved_count": record.get("retrieved_count"),
                "gold_in_sidecar_count": sidecar.get("gold_in_sidecar_count"),
                "approx_context_tokens": ctx.get("approx_context_tokens"),
                "grep_result_chars_max": ctx.get("grep_result_chars_max"),
                "latency_ms": record.get("latency_ms"),
                "turn_count": record.get("turn_count"),
                "session_id": record.get("session_id"),
                "query": record.get("query"),
                "gold_ids": json.dumps(record.get("gold_ids", []), ensure_ascii=False),
                "hit_ids": json.dumps(record.get("hit_ids", []), ensure_ascii=False),
                "top_result_ids": json.dumps(top_ids, ensure_ascii=False),
                "grep_calls": record.get("grep_trace_summary", {}).get("grep_calls", 0),
                "grep_saw_gold": record.get("grep_trace_summary", {}).get("grep_saw_gold", False),
                "grep_unique_paper_ids_count": record.get("grep_trace_summary", {}).get("unique_paper_ids_count", 0),
                "grep_patterns": json.dumps(record.get("grep_trace_summary", {}).get("patterns", []), ensure_ascii=False),
                "grep_paths": json.dumps(record.get("grep_trace_summary", {}).get("paths", []), ensure_ascii=False),
                "produced_output": record.get("produced_output"),
                "query_rewrite_applied": rewrite.get("applied"),
                "tool_calls_total": traj.get("tool_calls_total"),
                "tool_errors_total": traj.get("tool_errors_total"),
                "duplicate_grep_count": traj.get("duplicate_grep_count"),
                "stopped_reason": traj.get("stopped_reason"),
                "llm_retry_count": traj.get("llm_retry_count"),
                "llm_error_count": traj.get("llm_error_count"),
                "fallback_used": traj.get("fallback_used"),
                "error": record.get("error") or "",
            })


def load_queries(path: str, limit: int | None) -> list[dict]:
    logger.info("=" * 60)
    logger.info("Loading queries from %s", path)
    logger.info("=" * 60)

    queries = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            queries.append(json.loads(line))
            if limit is not None and len(queries) >= limit:
                break

    limit_msg = f" (limited to {limit})" if limit is not None else ""
    logger.info("Loaded %s queries%s", len(queries), limit_msg)
    return queries


def build_qrels(queries: list[dict]) -> dict:
    qrels = {}
    for q in queries:
        qid = q.get("qid")
        gold = q.get("gold_corpusids", [])
        qrels[qid] = set(str(g) for g in gold) if gold else set()
    return qrels


def search_with_paperclaw(
    query_text: str,
    *,
    args: argparse.Namespace,
    trace_path: Path | None = None,
) -> dict:
    from src.core.loop import QueryParams, query_loop
    from src.core.types import EventType
    from src.llm.client import LLMClient
    from src.retrieval.paper_results import build_paper_results
    from src.retrieval.runtime import (
        build_hook_engine,
        build_runtime_resources,
        load_runtime_settings,
    )

    settings = load_runtime_settings()
    session_id = f"eval-{uuid.uuid4().hex[:12]}"
    runtime = build_runtime_resources(
        query_text,
        session_id=session_id,
        settings=settings,
        target_results=args.top_k,
    )
    registry = runtime["tool_registry"]
    params = QueryParams(
        query=query_text,
        system_prompt=runtime["context_builder"].build_system_prompt(registry.all_tools()),
        tool_registry=registry,
        llm_client=LLMClient(config=settings.model_config),
        retrieval_hints=runtime.get("retrieval_hints"),
        max_turns=args.max_turns if args.max_turns is not None else settings.max_turns,
        max_search=args.max_search if args.max_search is not None else settings.max_search,
        plan_enforcement=settings.plan_enforcement_enabled,
        session_id=session_id,
        hook_engine=build_hook_engine(settings),
        cache_dir=str(settings.cache_dir),
        corpus_path=runtime["corpus_path"],
        grep_result_compaction_enabled=settings.grep_result_compaction_enabled,
        grep_result_compaction_candidate_limit=settings.grep_result_compaction_candidate_limit,
    )

    # Capture the per-query sidecar BEFORE the runtime dir can be cleaned up.
    sidecar_payload = runtime.get("sidecar") or {}
    sidecar_info = _capture_sidecar(
        sidecar_payload,
        trace_path=trace_path,
        save_sidecar=getattr(args, "save_sidecar", False),
    )

    events = []
    final_answer = ""
    turn_count = None
    grep_count = None
    plan_findings = ""
    trace_handle = trace_path.open("w", encoding="utf-8") if trace_path else None
    try:
        for event in query_loop(params):
            if trace_handle is not None:
                trace_handle.write(json.dumps(
                    {"event": event.type.value, "data": event.data},
                    ensure_ascii=False,
                    default=str,
                ) + "\n")
                trace_handle.flush()
            event_dict = event.to_dict()
            if args.include_events:
                events.append(event_dict)
            if event.type == EventType.DONE:
                turn_count = event.data.get("turn_count")
                grep_count = event.data.get("grep_count")
                summary = event.data.get("session_summary") or {}
                final_answer = summary.get("final_answer", "")
                plan_findings = summary.get("plan_findings", "")
    finally:
        if trace_handle is not None:
            trace_handle.close()

    corpus_file = settings.data_root / runtime["corpus_path"]
    paper_results = build_paper_results(
        final_answer,
        corpus_file=corpus_file,
        max_results=max(1, int(args.top_k or settings.max_results)),
    ) or {"total": 0, "results": [], "missing": []}
    return {
        "results": paper_results["results"],
        "total": paper_results["total"],
        "missing": paper_results["missing"],
        "turn_count": turn_count,
        "grep_count": grep_count,
        "session_id": session_id,
        "answer": final_answer,
        "events": events if args.include_events else [],
        "plan_findings": plan_findings,
        "paper_results": paper_results,
        "sidecar_info": sidecar_info,
    }


def _capture_sidecar(
    sidecar_payload: dict,
    *,
    trace_path: Path | None,
    save_sidecar: bool,
) -> dict:
    """Read the sidecar paper_id set and optionally copy the TSV next to the eval artifacts.

    The runtime sidecar dir is sometimes cleaned up after a run, which makes it
    impossible to tell whether a missed gold was ever in the candidate pool.
    Snapshotting it here preserves that signal for failure analysis.
    """
    info = {
        "relative_path": sidecar_payload.get("relative_path"),
        "returned_count": sidecar_payload.get("returned_count"),
        "paper_ids": [],
        "row_count": 0,
        "saved_path": None,
        "available": False,
        # Rewrite fields: when rewrite fails/skips, the runtime falls back to the
        # raw query, so bm25==vector==hyde==original. Capturing them lets the eval
        # flag queries that never got rewritten.
        "bm25_query": sidecar_payload.get("bm25_query"),
        "vector_query": sidecar_payload.get("vector_query"),
        "hyde_abstract": sidecar_payload.get("hyde_abstract"),
        "bm25_rewrite_count": sidecar_payload.get("bm25_rewrite_count"),
        "bm25_original_count": sidecar_payload.get("bm25_original_count"),
    }
    abs_path = sidecar_payload.get("absolute_path")
    if not abs_path:
        return info
    src = Path(abs_path)
    if not src.exists():
        return info

    info["available"] = True
    try:
        ids: list[str] = []
        with src.open("r", encoding="utf-8") as handle:
            next(handle, None)  # header
            for line in handle:
                cell = line.split("\t", 1)[0].strip()
                if cell:
                    ids.append(cell)
        info["paper_ids"] = ids
        info["row_count"] = len(ids)
    except OSError as exc:
        logger.warning("Failed reading sidecar %s: %s", src, exc)

    if save_sidecar and trace_path is not None:
        try:
            dest_dir = Path(trace_path).parent / "sidecars"
            dest_dir.mkdir(parents=True, exist_ok=True)
            stem = Path(trace_path).stem.replace("trace", "")  # query{N}
            dest = dest_dir / f"{stem}.tsv"
            shutil.copyfile(src, dest)
            info["saved_path"] = str(dest)
        except OSError as exc:
            logger.warning("Failed copying sidecar %s: %s", src, exc)

    return info


def extract_paper_results(data: dict) -> tuple[list[dict], dict]:
    if isinstance(data.get("results"), list):
        results = data.get("results", [])
        meta = {
            "total": data.get("total", len(results)),
            "missing": data.get("missing", []),
            "turn_count": data.get("turn_count"),
            "grep_count": data.get("grep_count"),
            "session_id": data.get("session_id"),
            "answer": data.get("answer", ""),
            "metrics": data.get("metrics", {}),
            "events": data.get("events", []),
            "sidecar_info": data.get("sidecar_info", {}),
        }
        return results, meta

    paper_results = data.get("paper_results") or {}
    results = paper_results.get("results", []) if isinstance(paper_results, dict) else []
    meta = {
        "total": paper_results.get("total", len(results)) if isinstance(paper_results, dict) else len(results),
        "missing": paper_results.get("missing", []) if isinstance(paper_results, dict) else [],
        "turn_count": data.get("turn_count"),
        "grep_count": data.get("grep_count"),
        "session_id": data.get("session_id"),
        "answer": data.get("answer", ""),
        "metrics": data.get("metrics", {}),
        "events": data.get("events", []),
        "plan_findings": data.get("plan_findings", ""),
        "sidecar_info": data.get("sidecar_info", {}),
    }
    return results, meta


def top_result_preview(results: list[dict], limit: int = 10) -> list[dict]:
    preview = []
    for item in results[:limit]:
        preview.append({
            "paper_id": str(item.get("paper_id", "")),
            "score": item.get("score"),
            "title": item.get("title", ""),
            "reason": item.get("reason", ""),
        })
    return preview


def _as_int(value: Any) -> int | None:
    if value in (None, ""):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _ordered_unique(values: list[Any]) -> list[str]:
    seen = set()
    ordered = []
    for value in values:
        text = str(value)
        if text and text not in seen:
            seen.add(text)
            ordered.append(text)
    return ordered


def _parse_grep_trace_from_result(result_text: str, tool_input: dict) -> dict:
    """Best-effort fallback for older event payloads that lack grep_trace metadata."""
    text = result_text or ""
    matches_shown = None
    match = re.search(r"- Matches shown:\s*`?(\d+)`?", text)
    if match:
        matches_shown = int(match.group(1))

    path = tool_input.get("path") if isinstance(tool_input, dict) else None
    match = re.search(r"- Search path:\s*`([^`]+)`", text)
    if match:
        path = match.group(1)

    last_line = None
    match = re.search(r"after_line=(\d+)", text)
    if match:
        last_line = int(match.group(1))
    else:
        line_numbers = [int(item) for item in re.findall(r"`[^`\n]+:(\d+)(?::\d+)?`\s+\[match\]", text)]
        if line_numbers:
            last_line = max(line_numbers)

    unique_ids = _ordered_unique(re.findall(r"\[match\]\s+([^\t\n`]+)\t", text))
    stopped_by_max = "Showing first" in text

    return {
        "pattern": tool_input.get("pattern", "") if isinstance(tool_input, dict) else "",
        "path": path or ".",
        "matches_shown": matches_shown,
        "last_line": last_line,
        "stopped_by_max": stopped_by_max,
        "exhausted": (not stopped_by_max) if matches_shown is not None else None,
        "unique_paper_ids": unique_ids,
        "after_line": tool_input.get("after_line", 0) if isinstance(tool_input, dict) else 0,
        "max_matches": tool_input.get("max_matches") if isinstance(tool_input, dict) else None,
        "regex": tool_input.get("regex", False) if isinstance(tool_input, dict) else False,
        "case_sensitive": tool_input.get("case_sensitive", False) if isinstance(tool_input, dict) else False,
        "context_lines": tool_input.get("context_lines", 0) if isinstance(tool_input, dict) else 0,
    }


def extract_grep_traces(events: list[dict], *, qid: Any, gold_ids: list[str]) -> list[dict]:
    """Extract one structured record per grep_search call from saved events."""
    if not events:
        return []

    tool_uses: dict[str, dict] = {}
    traces: list[dict] = []
    gold_set = set(str(item) for item in gold_ids)

    for event in events:
        event_type = event.get("type")
        data = event.get("data") or {}
        if not isinstance(data, dict):
            continue

        tool_name = data.get("tool_name")
        tool_use_id = data.get("tool_use_id")
        if tool_name != "grep_search" or not tool_use_id:
            continue

        if event_type == "tool_use":
            tool_uses[tool_use_id] = {
                "tool_input": data.get("tool_input") or {},
                "elapsed_ms": event.get("elapsed_ms"),
            }
            continue

        if event_type != "tool_result":
            continue

        use = tool_uses.get(tool_use_id, {})
        tool_input = use.get("tool_input") or {}
        metadata = data.get("metadata") or {}
        trace = metadata.get("grep_trace") if isinstance(metadata, dict) else None
        if not isinstance(trace, dict):
            trace = _parse_grep_trace_from_result(data.get("result", ""), tool_input)

        unique_ids = _ordered_unique(trace.get("unique_paper_ids") or [])
        saw_gold_ids = _sorted_ids(set(unique_ids) & gold_set)
        # >20 unique ids triggers the grep tool's "too_broad" map mode (id+title+100char),
        # otherwise the model gets the full-abstract view. This distinction is the key
        # signal for whether a recalled gold was actually inspectable vs. a title-only row.
        mode = "map" if len(unique_ids) > 20 else "full"
        traces.append({
            "qid": qid,
            "call_index": len(traces) + 1,
            "tool_use_id": tool_use_id,
            "elapsed_ms": event.get("elapsed_ms"),
            "tool_use_elapsed_ms": use.get("elapsed_ms"),
            "pattern": trace.get("pattern") or tool_input.get("pattern", ""),
            "path": trace.get("path") or tool_input.get("path", "."),
            "mode": mode,
            "matches_shown": _as_int(trace.get("matches_shown")),
            "last_line": _as_int(trace.get("last_line")),
            "stopped_by_max": bool(trace.get("stopped_by_max")),
            "exhausted": trace.get("exhausted"),
            "unique_paper_ids": unique_ids,
            "unique_paper_id_count": len(unique_ids),
            "saw_gold": bool(saw_gold_ids),
            "saw_gold_ids": saw_gold_ids,
            "gold_ids": gold_ids,
            "after_line": _as_int(trace.get("after_line")),
            "max_matches": _as_int(trace.get("max_matches")),
            "regex": bool(trace.get("regex")),
            "case_sensitive": bool(trace.get("case_sensitive")),
            "context_lines": _as_int(trace.get("context_lines")),
            "is_error": bool(data.get("is_error")),
            "truncated": bool(data.get("truncated")),
            "cached_path": data.get("cached_path"),
        })

    return traces


def summarize_grep_traces(traces: list[dict], gold_ids: list[str]) -> dict:
    unique_ids = _ordered_unique([
        paper_id
        for trace in traces
        for paper_id in trace.get("unique_paper_ids", [])
    ])
    gold_set = set(str(item) for item in gold_ids)
    seen_gold_ids = _sorted_ids(set(unique_ids) & gold_set)
    return {
        "grep_calls": len(traces),
        "grep_saw_gold": bool(seen_gold_ids),
        "grep_seen_gold_ids": seen_gold_ids,
        "unique_paper_ids_count": len(unique_ids),
        "patterns": _ordered_unique([trace.get("pattern", "") for trace in traces if trace.get("pattern")]),
        "paths": _ordered_unique([trace.get("path", "") for trace in traces if trace.get("path")]),
        "stopped_by_max_count": sum(1 for trace in traces if trace.get("stopped_by_max")),
        "exhausted_count": sum(1 for trace in traces if trace.get("exhausted") is True),
    }


def flatten_grep_traces(records: list[dict]) -> list[dict]:
    flattened = []
    for record in records:
        for trace in record.get("grep_traces", []):
            flattened.append(trace)
    return flattened


def flatten_gold_journeys(records: list[dict]) -> list[dict]:
    rows = []
    for record in records:
        for entry in record.get("gold_journey", []):
            rows.append({
                "qid": record.get("qid"),
                "status": record.get("status"),
                "failure_class": record.get("failure_class"),
                **entry,
            })
    return rows


def write_gold_journey_csv(path: Path, rows: list[dict]) -> None:
    fieldnames = [
        "qid",
        "status",
        "failure_class",
        "gold_id",
        "in_sidecar",
        "recalled",
        "recall_mode",
        "recall_calls",
        "in_final",
        "final_rank",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def write_grep_trace_csv(path: Path, traces: list[dict]) -> None:
    fieldnames = [
        "qid",
        "call_index",
        "tool_use_id",
        "elapsed_ms",
        "pattern",
        "path",
        "mode",
        "matches_shown",
        "last_line",
        "stopped_by_max",
        "exhausted",
        "unique_paper_id_count",
        "unique_paper_ids",
        "saw_gold",
        "saw_gold_ids",
        "gold_ids",
        "after_line",
        "max_matches",
        "regex",
        "case_sensitive",
        "context_lines",
        "is_error",
        "truncated",
        "cached_path",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for trace in traces:
            row = dict(trace)
            for key in ("unique_paper_ids", "saw_gold_ids", "gold_ids"):
                row[key] = json.dumps(row.get(key, []), ensure_ascii=False)
            writer.writerow({key: row.get(key) for key in fieldnames})


def classify_outcome(error: str | None, gold_set: set[str], paper_ids: list[str], hits: list[str]) -> str:
    if error:
        return "error"
    if not gold_set:
        return "no_gold"
    if len(hits) == len(gold_set):
        return "full_hit"
    if hits:
        return "partial_hit"
    if not paper_ids:
        return "miss_no_results"
    return "miss_with_results"


def build_gold_journey(
    gold_ids: list[str],
    grep_traces: list[dict],
    sidecar_ids: list[str] | None,
    paper_ids: list[str],
) -> list[dict]:
    """Trace each gold from the candidate pool through grep recall to the final list.

    Per gold we record:
      - in_sidecar:   was it ever a candidate the agent could reach via grep?
      - recalled:     did any grep call surface it?
      - recall_mode:  none / map_only (title-row only) / full (full-abstract view)
      - final_rank:   position in the returned list (None if dropped)
    """
    sidecar_set = set(sidecar_ids) if sidecar_ids else None
    final_rank = {pid: idx + 1 for idx, pid in enumerate(paper_ids)}

    journey = []
    for gold in gold_ids:
        modes = [
            trace.get("mode", "full")
            for trace in grep_traces
            if gold in (trace.get("unique_paper_ids") or [])
        ]
        recalled = bool(modes)
        if not recalled:
            recall_mode = "none"
        elif "full" in modes:
            recall_mode = "full"
        else:
            recall_mode = "map_only"
        journey.append({
            "gold_id": gold,
            "in_sidecar": (gold in sidecar_set) if sidecar_set is not None else None,
            "recalled": recalled,
            "recall_mode": recall_mode,
            "recall_calls": len(modes),
            "final_rank": final_rank.get(gold),
            "in_final": gold in final_rank,
        })
    return journey


def classify_failure(status: str, journey: list[dict], rank_good_threshold: int) -> str:
    """Pinpoint where each query lost its gold, for roll-up across the run.

    Ordered by how upstream the problem is:
      upstream_not_in_sidecar  -> gold never made it into the candidate pool (retrieval)
      search_never_recalled    -> in pool but no grep pattern ever matched it (search direction)
      selection_drop_map_only  -> only ever seen as a title row in a broad map, never narrowed
      selection_drop_full      -> seen in full-abstract view yet excluded from the final list
      full_hit_low_rank        -> all gold returned but some ranked beyond the good threshold
      full_hit                 -> all gold returned and well ranked
    """
    if status in ("error", "no_gold"):
        return status

    missed = [j for j in journey if not j["in_final"]]
    if not missed:
        if any((j["final_rank"] or 1) > rank_good_threshold for j in journey):
            return "full_hit_low_rank"
        return "full_hit"

    if any(j["in_sidecar"] is False for j in missed):
        return "upstream_not_in_sidecar"
    if any((j["in_sidecar"] is not False) and not j["recalled"] for j in missed):
        return "search_never_recalled"
    if any(j["recall_mode"] == "map_only" for j in missed):
        return "selection_drop_map_only"
    if any(j["recall_mode"] == "full" for j in missed):
        return "selection_drop_full"
    return "other"


def build_context_stats(events: list[dict]) -> dict:
    """Estimate how big the model's context grew, from the full-content trace events.

    The TRACE (kind=tool_result) events carry the untruncated grep output the model
    actually saw. TOOL_RESULT events may also carry full output, but the TRACE
    copy is the stable source for context-size accounting.
    """
    sys_chars = 0
    grep_chars: list[int] = []
    for event in events:
        data = event.get("data") or {}
        if not isinstance(data, dict):
            continue
        if data.get("kind") == "session_start":
            sys_chars = len(data.get("system_prompt", "") or "")
        if (
            event.get("type") == "trace"
            and data.get("kind") == "tool_result"
            and data.get("tool_name") == "grep_search"
        ):
            grep_chars.append(len(data.get("result", "") or ""))

    total_chars = sys_chars + sum(grep_chars)
    return {
        "system_prompt_chars": sys_chars,
        "grep_calls": len(grep_chars),
        "grep_result_chars_total": sum(grep_chars),
        "grep_result_chars_max": max(grep_chars, default=0),
        "approx_context_chars": total_chars,
        "approx_context_tokens": int(total_chars / 3.5),
    }


def analyze_trajectory(events: list[dict], grep_traces: list[dict]) -> dict:
    """Tool-use + execution-path metrics: what the agent did, not just what it returned.

    Covers the "tool use" and "trajectory" eval dimensions:
      - per-tool call counts and error counts (every tool, not just grep_search)
      - duplicate grep patterns (wasted retries searching the exact same thing)
      - LLM reliability signals: retries, fatal errors, fallback switches
      - stopped_reason: why the loop ended (normal / max_turns / max_search / llm_error)
      - first_gold_grep_call: how many grep calls until the first gold surfaced
    """
    tool_calls_by_name: Counter = Counter()
    tool_errors_by_name: Counter = Counter()
    pending_tool_names: dict[str, str] = {}
    llm_retry_count = 0
    llm_error_count = 0
    fallback_used = False
    hit_max_turns = False
    hit_max_search = False
    search_cap_blocked_calls = 0

    for event in events:
        etype = event.get("type")
        data = event.get("data") or {}
        if not isinstance(data, dict):
            continue
        if etype == "tool_use":
            name = data.get("tool_name") or "unknown"
            tool_calls_by_name[name] += 1
            tid = data.get("tool_use_id")
            if tid:
                pending_tool_names[tid] = name
        elif etype == "tool_result":
            if data.get("is_error"):
                tid = data.get("tool_use_id")
                name = pending_tool_names.get(tid) or data.get("tool_name") or "unknown"
                tool_errors_by_name[name] += 1
            if str(data.get("result", "")).startswith("Search limit reached"):
                search_cap_blocked_calls += 1
        elif etype == "status":
            msg = str(data.get("message", "") or "")
            if "retrying" in msg.lower():
                llm_retry_count += 1
            if "Switched to fallback" in msg:
                fallback_used = True
            if msg.startswith("Reached maximum turns"):
                hit_max_turns = True
            if msg.startswith("All tools at limit"):
                hit_max_search = True
        elif etype == "error":
            llm_error_count += 1

    pattern_counts = Counter(t.get("pattern", "") for t in grep_traces if t.get("pattern"))
    duplicate_grep_count = sum(c - 1 for c in pattern_counts.values() if c > 1)

    first_gold_grep_call = None
    for trace in grep_traces:
        if trace.get("saw_gold"):
            first_gold_grep_call = trace.get("call_index")
            break

    if llm_error_count:
        stopped_reason = "llm_error"
    elif hit_max_turns:
        stopped_reason = "max_turns"
    elif hit_max_search:
        stopped_reason = "max_search"
    else:
        stopped_reason = "normal"

    return {
        "tool_calls_total": sum(tool_calls_by_name.values()),
        "tool_calls_by_name": dict(tool_calls_by_name),
        "tool_errors_total": sum(tool_errors_by_name.values()),
        "tool_errors_by_name": dict(tool_errors_by_name),
        "duplicate_grep_count": duplicate_grep_count,
        "first_gold_grep_call": first_gold_grep_call,
        "search_cap_blocked_calls": search_cap_blocked_calls,
        "llm_retry_count": llm_retry_count,
        "llm_error_count": llm_error_count,
        "fallback_used": fallback_used,
        "hit_max_turns": hit_max_turns,
        "hit_max_search": hit_max_search,
        "stopped_reason": stopped_reason,
    }


def detect_query_rewrite(sidecar_info: dict, original_query: str) -> dict:
    """Did query rewrite actually run, or did the runtime fall back to the raw query?

    On rewrite failure / missing API key the runtime returns
    {bm25, vector, hyde} == original_query (see rewrite_paper_retrieval_queries).
    So a rewrite is considered applied only when at least one field is non-empty
    and differs from the original query.
    """
    bm25 = (sidecar_info.get("bm25_query") or "").strip()
    vector = (sidecar_info.get("vector_query") or "").strip()
    hyde = (sidecar_info.get("hyde_abstract") or "").strip()
    original = (original_query or "").strip()
    have_fields = bool(bm25 or vector or hyde)
    differs = any(field and field != original for field in (bm25, vector, hyde))
    applied = have_fields and differs
    return {
        "applied": applied,
        "fields_available": have_fields,
        "bm25_query": bm25,
        "vector_query": vector,
        "hyde_abstract": hyde,
        "bm25_rewrite_count": sidecar_info.get("bm25_rewrite_count"),
        "bm25_original_count": sidecar_info.get("bm25_original_count"),
    }


def build_query_record(q: dict, data: dict | None, error: str | None, elapsed: float, args: argparse.Namespace) -> dict:
    qid = q.get("qid")
    gold_set = set(str(g) for g in q.get("gold_corpusids", []) or [])
    results, meta = extract_paper_results(data or {})
    paper_ids = [str(r.get("paper_id")) for r in results if r.get("paper_id") is not None]
    hits = _sorted_ids(set(paper_ids) & gold_set)
    hit_ranks = [idx + 1 for idx, paper_id in enumerate(paper_ids) if paper_id in gold_set]
    status = classify_outcome(error, gold_set, paper_ids, hits)
    gold_ids = _sorted_ids(gold_set)
    grep_traces = (
        extract_grep_traces(meta.get("events", []), qid=qid, gold_ids=gold_ids)
        if args.grep_trace
        else []
    )
    grep_trace_summary = summarize_grep_traces(grep_traces, gold_ids)
    if meta.get("grep_count") is not None and not grep_traces:
        grep_trace_summary["grep_calls"] = meta.get("grep_count")

    sidecar_info = meta.get("sidecar_info") or {}
    sidecar_ids = sidecar_info.get("paper_ids") or None
    gold_journey = build_gold_journey(gold_ids, grep_traces, sidecar_ids, paper_ids)
    gold_in_sidecar = [j["gold_id"] for j in gold_journey if j["in_sidecar"]]
    failure_class = classify_failure(status, gold_journey, args.rank_good_threshold)
    context_stats = build_context_stats(meta.get("events", []))
    trajectory = analyze_trajectory(meta.get("events", []), grep_traces)
    query_rewrite = detect_query_rewrite(sidecar_info, q.get("query", ""))
    produced_output = len(paper_ids) > 0

    record = {
        "qid": qid,
        "query_set": q.get("query_set"),
        "specificity": q.get("specificity"),
        "quality": q.get("quality"),
        "query": q.get("query", ""),
        "gold_ids": gold_ids,
        "status": status,
        "failure_class": failure_class,
        "hit_count": len(hits),
        "gold_count": len(gold_set),
        "hit_ids": hits,
        "hit_ranks": hit_ranks,
        "first_hit_rank": hit_ranks[0] if hit_ranks else None,
        "retrieved_count": len(paper_ids),
        "retrieved_ids": paper_ids,
        "top_results": top_result_preview(results),
        "latency_ms": int(elapsed * 1000),
        "turn_count": meta.get("turn_count"),
        "session_id": meta.get("session_id"),
        "api_total": meta.get("total"),
        "hydration_missing_ids": meta.get("missing", []),
        "debug_metrics": meta.get("metrics", {}),
        "grep_trace_summary": grep_trace_summary,
        "gold_journey": gold_journey,
        "context_stats": context_stats,
        "trajectory": trajectory,
        "query_rewrite": query_rewrite,
        "produced_output": produced_output,
        "sidecar": {
            "relative_path": sidecar_info.get("relative_path"),
            "row_count": sidecar_info.get("row_count"),
            "available": sidecar_info.get("available", False),
            "saved_path": sidecar_info.get("saved_path"),
            "gold_in_sidecar_count": len(gold_in_sidecar),
            "gold_in_sidecar_ids": gold_in_sidecar,
        },
        "error": error,
    }

    if args.grep_trace:
        record["grep_traces"] = grep_traces
    if args.save_answer:
        record["answer"] = meta.get("answer", "")
        if meta.get("plan_findings"):
            record["plan_findings"] = meta.get("plan_findings", "")
    if args.include_events:
        record["events"] = meta.get("events", [])
    if args.save_raw_response and data is not None:
        record["raw_response"] = data

    return record


def _search_one_query(payload: tuple[int, dict, argparse.Namespace, Path]) -> dict:
    index, q, args, output_dir = payload
    qid = q.get("qid")
    query_text = q.get("query", "")
    start = time.time()
    data = None
    error = None

    trace_path = Path(output_dir) / f"query{index}trace.jsonl"
    try:
        data = search_with_paperclaw(query_text, args=args, trace_path=trace_path)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        logger.error("Query %s failed: %s", qid, error)
        logger.debug("Traceback for query %s:\n%s", qid, traceback.format_exc())

    elapsed = time.time() - start
    record = build_query_record(q, data, error, elapsed, args)

    hit_str = (
        f"HIT {record['hit_count']}/{record['gold_count']}: {record['hit_ids']}"
        if record["hit_count"]
        else f"MISS gold={record['gold_ids']}"
    )
    sc = record["sidecar"]
    sidecar_str = (
        f"sidecar={sc.get('row_count')} rows"
        if sc.get("available")
        else "FULL corpus.tsv"
    )
    logger.info(
        "[Query %s] %s | %s | %s results | %.2fs | turns=%s | grep=%s | %s | %s",
        qid,
        record["status"],
        _shorten(query_text, 70),
        record["retrieved_count"],
        elapsed,
        record.get("turn_count") if record.get("turn_count") is not None else "?",
        record.get("grep_trace_summary", {}).get("grep_calls", 0),
        sidecar_str,
        hit_str,
    )
    return record


def _run_searches(
    queries: list[dict],
    *,
    args: argparse.Namespace,
    output_dir: Path,
) -> list[dict]:
    payloads = [(idx, q, args, output_dir) for idx, q in enumerate(queries, 1)]
    completed: list[tuple[int, dict]] = []
    executor = ThreadPoolExecutor(max_workers=args.workers)
    future_to_index = {
        executor.submit(_search_one_query, payload): payload[0]
        for payload in payloads
    }
    try:
        with tqdm(total=len(future_to_index), desc="Evaluating") as progress:
            for future in as_completed(future_to_index):
                completed.append((future_to_index[future], future.result()))
                progress.update(1)
    except KeyboardInterrupt:
        logger.warning("Evaluation interrupted by user; cancelling pending queries.")
        for future in future_to_index:
            future.cancel()
        executor.shutdown(wait=False, cancel_futures=True)
        _flush_log_handlers()
        os._exit(130)
    else:
        executor.shutdown(wait=True)
    return [record for _, record in sorted(completed, key=lambda item: item[0])]


def calculate_metrics(results: dict, qrels: dict, k_values: list[int] = EVAL_K_VALUES) -> dict:
    metrics = {f"Recall@{k}": [] for k in k_values}
    metrics.update({f"NDCG@{k}": [] for k in k_values})
    metrics.update({f"Precision@{k}": [] for k in k_values})
    metrics["MRR"] = []

    for qid, retrieved in results.items():
        if qid not in qrels:
            continue

        relevant = qrels[qid]
        if not relevant:
            continue

        retrieved_list = [str(item) for item in retrieved[:max(k_values)]]

        for k in k_values:
            r_k = set(retrieved_list[:k])
            recall = len(r_k & relevant) / len(relevant) if relevant else 0
            metrics[f"Recall@{k}"].append(recall)

        for k in k_values:
            dcg = 0
            for i, doc_id in enumerate(retrieved_list[:k]):
                if doc_id in relevant:
                    dcg += 1 / (i + 1)
            idcg = sum(1 / (i + 1) for i in range(min(k, len(relevant))))
            ndcg = dcg / idcg if idcg > 0 else 0
            metrics[f"NDCG@{k}"].append(ndcg)

        for k in k_values:
            r_k = set(retrieved_list[:k])
            precision = len(r_k & relevant) / k if k > 0 else 0
            metrics[f"Precision@{k}"].append(precision)

        mrr = 0
        for i, doc_id in enumerate(retrieved_list):
            if doc_id in relevant:
                mrr = 1 / (i + 1)
                break
        metrics["MRR"].append(mrr)

    return {key: (sum(values) / len(values) if values else 0.0) for key, values in metrics.items()}


def log_results(metrics: dict, system_name: str = "PaperClaw") -> None:
    logger.info("")
    logger.info("=" * 60)
    logger.info("Results: %s", system_name)
    logger.info("=" * 60)

    logger.info("")
    logger.info("-" * 45)
    logger.info("%-20s %15s", "Metric", "Value")
    logger.info("-" * 45)

    logger.info("")
    logger.info("Recall:")
    for k in EVAL_K_VALUES:
        if f"Recall@{k}" in metrics:
            logger.info("  Recall@%-3d        %10.4f", k, metrics[f"Recall@{k}"])

    logger.info("")
    logger.info("NDCG:")
    for k in EVAL_K_VALUES:
        if f"NDCG@{k}" in metrics:
            logger.info("  NDCG@%-3d         %10.4f", k, metrics[f"NDCG@{k}"])

    logger.info("")
    logger.info("Precision:")
    for k in EVAL_K_VALUES:
        if f"Precision@{k}" in metrics:
            logger.info("  Precision@%-2d       %10.4f", k, metrics[f"Precision@{k}"])

    if "MRR" in metrics:
        logger.info("")
        logger.info("MRR               %10.4f", metrics["MRR"])

    logger.info("")
    logger.info("-" * 45)


def summarize_failures(records: list[dict], output_dir: Path) -> dict:
    status_counts = Counter(record["status"] for record in records)
    miss_statuses = {"miss_no_results", "miss_with_results", "partial_hit", "error"}
    failures = [record for record in records if record["status"] in miss_statuses]
    hard_misses = [record for record in records if record["status"] in {"miss_no_results", "miss_with_results"}]

    by_query_set = Counter(
        (str(record.get("query_set")), record["status"]) for record in records
    )
    by_specificity = Counter(
        (str(record.get("specificity")), record["status"]) for record in records
    )
    by_quality = Counter(
        (str(record.get("quality")), record["status"]) for record in records
    )

    failure_class_counts = Counter(record.get("failure_class") for record in records)
    ctx_tokens = [
        record.get("context_stats", {}).get("approx_context_tokens", 0) or 0
        for record in records
    ]
    sidecar_available = sum(1 for r in records if r.get("sidecar", {}).get("available"))
    queries_full_corpus = len(records) - sidecar_available
    sidecar_row_counts = Counter(
        r.get("sidecar", {}).get("row_count", 0)
        for r in records if r.get("sidecar", {}).get("available")
    )
    gold_total = sum(r.get("gold_count", 0) for r in records)
    gold_in_sidecar = sum(r.get("sidecar", {}).get("gold_in_sidecar_count", 0) or 0 for r in records)

    # Tool-use + trajectory + reliability roll-up.
    trajectories = [r.get("trajectory", {}) or {} for r in records]
    tool_calls_by_name: Counter = Counter()
    tool_errors_by_name: Counter = Counter()
    for traj in trajectories:
        tool_calls_by_name.update(traj.get("tool_calls_by_name", {}) or {})
        tool_errors_by_name.update(traj.get("tool_errors_by_name", {}) or {})
    stopped_reason_counts = Counter(t.get("stopped_reason") for t in trajectories)
    tool_calls_per_query = [t.get("tool_calls_total", 0) or 0 for t in trajectories]
    duplicate_grep_total = sum(t.get("duplicate_grep_count", 0) or 0 for t in trajectories)
    queries_with_dup_grep = sum(1 for t in trajectories if (t.get("duplicate_grep_count", 0) or 0) > 0)
    llm_retry_total = sum(t.get("llm_retry_count", 0) or 0 for t in trajectories)
    queries_with_retry = sum(1 for t in trajectories if (t.get("llm_retry_count", 0) or 0) > 0)
    queries_with_llm_error = sum(1 for t in trajectories if (t.get("llm_error_count", 0) or 0) > 0)
    queries_with_fallback = sum(1 for t in trajectories if t.get("fallback_used"))
    queries_no_output = sum(1 for r in records if r.get("produced_output") is False)

    rewrites = [r.get("query_rewrite", {}) or {} for r in records]
    queries_without_rewrite = sum(1 for w in rewrites if w.get("applied") is False)
    queries_rewrite_unknown = sum(1 for w in rewrites if not w.get("fields_available"))

    summary = {
        "total_queries": len(records),
        "status_counts": dict(status_counts),
        "failure_class_counts": dict(failure_class_counts),
        "failure_count": len(failures),
        "hard_miss_count": len(hard_misses),
        "error_count": status_counts.get("error", 0),
        "context_tokens": {
            "max": max(ctx_tokens, default=0),
            "avg": int(sum(ctx_tokens) / len(ctx_tokens)) if ctx_tokens else 0,
        },
        "sidecar": {
            "queries_with_sidecar": sidecar_available,
            "queries_full_corpus": queries_full_corpus,
            "row_count_distribution": dict(sidecar_row_counts),
            "gold_total": gold_total,
            "gold_in_sidecar": gold_in_sidecar,
            "gold_not_in_sidecar": gold_total - gold_in_sidecar,
        },
        "tool_use": {
            "calls_by_tool": dict(tool_calls_by_name),
            "errors_by_tool": dict(tool_errors_by_name),
            "tool_calls_total": sum(tool_calls_per_query),
            "tool_calls_avg": (
                round(sum(tool_calls_per_query) / len(tool_calls_per_query), 2)
                if tool_calls_per_query else 0
            ),
            "tool_calls_max": max(tool_calls_per_query, default=0),
            "duplicate_grep_total": duplicate_grep_total,
            "queries_with_duplicate_grep": queries_with_dup_grep,
        },
        "trajectory": {
            "stopped_reason_counts": dict(stopped_reason_counts),
            "queries_no_output": queries_no_output,
        },
        "reliability": {
            "llm_retry_total": llm_retry_total,
            "queries_with_retry": queries_with_retry,
            "queries_with_llm_error": queries_with_llm_error,
            "queries_with_fallback": queries_with_fallback,
        },
        "query_rewrite": {
            "queries_without_rewrite": queries_without_rewrite,
            "queries_rewrite_unknown": queries_rewrite_unknown,
        },
        "by_query_set_status": {f"{k[0]}::{k[1]}": v for k, v in by_query_set.items()},
        "by_specificity_status": {f"{k[0]}::{k[1]}": v for k, v in by_specificity.items()},
        "by_quality_status": {f"{k[0]}::{k[1]}": v for k, v in by_quality.items()},
    }

    write_json(output_dir / "failure_summary.json", summary)
    write_json(output_dir / "failures.json", failures)
    write_csv(output_dir / "failures.csv", failures)
    write_failure_markdown(output_dir / "failure_summary.md", summary, failures)

    logger.info("")
    logger.info("Failure breakdown:")
    for status, count in status_counts.most_common():
        logger.info("  %-18s %s", status, count)

    logger.info("")
    logger.info("Failure class (where gold was lost):")
    for fclass, count in failure_class_counts.most_common():
        logger.info("  %-26s %s", fclass, count)

    logger.info("")
    logger.info("Sidecar / corpus:")
    logger.info("  queries using sidecar:   %s", sidecar_available)
    logger.info("  queries on FULL corpus:  %s", queries_full_corpus)
    if sidecar_row_counts:
        rows_str = ", ".join(
            f"{rows} rows x{n}" for rows, n in sidecar_row_counts.most_common()
        )
        logger.info("  sidecar row counts:      %s", rows_str)

    logger.info("")
    logger.info("Tool use:")
    for tool, count in tool_calls_by_name.most_common():
        errs = tool_errors_by_name.get(tool, 0)
        logger.info("  %-18s calls=%s errors=%s", tool, count, errs)
    logger.info("  duplicate grep patterns: %s (in %s queries)",
                duplicate_grep_total, queries_with_dup_grep)

    logger.info("")
    logger.info("Trajectory (stopped reason):")
    for reason, count in stopped_reason_counts.most_common():
        logger.info("  %-18s %s", reason, count)
    logger.info("  queries with no output: %s", queries_no_output)

    logger.info("")
    logger.info("Reliability / errors:")
    logger.info("  llm retries total:        %s", llm_retry_total)
    logger.info("  queries with retry:       %s", queries_with_retry)
    logger.info("  queries with llm error:   %s", queries_with_llm_error)
    logger.info("  queries with fallback:    %s", queries_with_fallback)
    logger.info("  queries WITHOUT rewrite:  %s", queries_without_rewrite)
    if queries_rewrite_unknown:
        logger.info("  rewrite unknown (no data):%s", queries_rewrite_unknown)

    if failures:
        logger.info("")
        logger.info("Failure samples:")
        for record in failures[:20]:
            logger.info(
                "  [Q%s] %-17s hit=%s/%s first_rank=%s query=%s",
                record["qid"],
                record["status"],
                record["hit_count"],
                record["gold_count"],
                record["first_hit_rank"],
                _shorten(record["query"], 110),
            )

    return summary


def write_failure_markdown(path: Path, summary: dict, failures: list[dict]) -> None:
    lines = [
        "# LitSearch Evaluation Failure Summary",
        "",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "## Overall",
        "",
        f"- Total queries: {summary['total_queries']}",
        f"- Failure count: {summary['failure_count']}",
        f"- Hard misses: {summary['hard_miss_count']}",
        f"- Errors: {summary['error_count']}",
        "",
        "## Status Counts",
        "",
        "| status | count |",
        "| --- | ---: |",
    ]
    for status, count in Counter(summary["status_counts"]).most_common():
        lines.append(f"| {status} | {count} |")

    lines.extend([
        "",
        "## Failure Samples",
        "",
        "| qid | status | hit | first rank | query | gold ids | top result ids |",
        "| ---: | --- | ---: | ---: | --- | --- | --- |",
    ])

    for record in failures[:100]:
        top_ids = [item.get("paper_id", "") for item in record.get("top_results", [])[:5]]
        first_rank = record.get("first_hit_rank") or ""
        lines.append(
            "| {qid} | {status} | {hit_count}/{gold_count} | {first_rank} | {query} | {gold} | {top} |".format(
                qid=record.get("qid"),
                status=record.get("status"),
                hit_count=record.get("hit_count"),
                gold_count=record.get("gold_count"),
                first_rank=first_rank,
                query=_shorten(record.get("query", ""), 120).replace("|", "\\|"),
                gold=", ".join(record.get("gold_ids", [])),
                top=", ".join(top_ids),
            )
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> dict:
    args = parse_args()
    output_dir = make_output_dir(args)
    setup_logging(output_dir)

    logger.info("=" * 60)
    logger.info("Evaluating PaperClaw")
    logger.info("=" * 60)
    logger.info("Output directory: %s", output_dir)
    logger.info("Mode: cli")
    logger.info("Workers: %s | top_k: %s", args.workers, args.top_k)

    write_json(output_dir / "config.json", vars(args))

    queries = load_queries(args.queries_file, args.limit)
    qrels = build_qrels(queries)

    logger.info("")
    logger.info("Running search (concurrent)...")
    start_time = time.time()

    records = _run_searches(queries, args=args, output_dir=output_dir)

    elapsed = time.time() - start_time
    results = {record["qid"]: record["retrieved_ids"] for record in records}
    errors = sum(1 for record in records if record["status"] == "error")

    logger.info("")
    logger.info("Evaluation completed in %.1fs", elapsed)
    logger.info("Errors: %s", errors)
    logger.info("Average time per query: %.2fs", elapsed / len(queries) if queries else 0)

    metrics = calculate_metrics(results, qrels)
    log_results(metrics, "PaperClaw")

    summary = {
        "elapsed_seconds": elapsed,
        "average_seconds_per_query": elapsed / len(queries) if queries else 0,
        "errors": errors,
        "metrics": metrics,
    }
    failure_summary = summarize_failures(records, output_dir)
    summary.update(failure_summary)
    grep_traces = flatten_grep_traces(records) if args.grep_trace else []
    if args.grep_trace:
        summary["grep_trace"] = {
            "total_calls": len(grep_traces),
            "queries_with_grep": sum(
                1 for record in records if record.get("grep_trace_summary", {}).get("grep_calls", 0)
            ),
            "queries_where_grep_saw_gold": sum(
                1 for record in records if record.get("grep_trace_summary", {}).get("grep_saw_gold")
            ),
            "stopped_by_max_count": sum(1 for trace in grep_traces if trace.get("stopped_by_max")),
            "exhausted_count": sum(1 for trace in grep_traces if trace.get("exhausted") is True),
        }

    gold_journeys = flatten_gold_journeys(records)

    write_jsonl(output_dir / "query_details.jsonl", records)
    write_csv(output_dir / "query_details.csv", records)
    if args.grep_trace:
        write_jsonl(output_dir / "grep_traces.jsonl", grep_traces)
        write_grep_trace_csv(output_dir / "grep_traces.csv", grep_traces)
    write_jsonl(output_dir / "gold_journeys.jsonl", gold_journeys)
    write_gold_journey_csv(output_dir / "gold_journeys.csv", gold_journeys)
    write_json(output_dir / "metrics.json", metrics)
    write_json(output_dir / "run_summary.json", summary)

    logger.info("")
    logger.info("Artifacts written:")
    logger.info("  %s", output_dir / "run.log")
    logger.info("  %s", output_dir / "query_details.jsonl")
    logger.info("  %s", output_dir / "query_details.csv")
    logger.info("  %s", output_dir / "query<N>trace.jsonl (one per query)")
    if args.grep_trace:
        logger.info("  %s", output_dir / "grep_traces.jsonl")
        logger.info("  %s", output_dir / "grep_traces.csv")
    logger.info("  %s", output_dir / "gold_journeys.jsonl")
    logger.info("  %s", output_dir / "gold_journeys.csv")
    if getattr(args, "save_sidecar", False):
        logger.info("  %s", output_dir / "sidecars/<N>.tsv (one per query)")
    logger.info("  %s", output_dir / "failures.csv")
    logger.info("  %s", output_dir / "failure_summary.md")
    logger.info("  %s", output_dir / "run_summary.json")

    return metrics


if __name__ == "__main__":
    main()
