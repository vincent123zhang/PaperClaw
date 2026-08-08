from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("LiteLLM").setLevel(logging.ERROR)
logging.getLogger("litellm").setLevel(logging.ERROR)

logger = logging.getLogger(__name__)


def run_query(
    query: str,
    *,
    sidecar: bool | None = None,
    sidecar_full_text: bool | None = None,
    target_results: int | None = None,
    search_keyword_suggestions: str | None = None,
) -> dict:
    from src.core.loop import QueryParams, query_loop
    from src.core.types import EventType
    from src.llm.client import LLMClient
    from src.retrieval.runtime import (
        build_hook_engine,
        build_runtime_resources,
        load_runtime_settings,
    )

    settings = load_runtime_settings()
    llm_client = LLMClient(config=settings.model_config)
    session_id = str(uuid.uuid4())
    runtime = build_runtime_resources(
        query,
        session_id=session_id,
        settings=settings,
        target_results=target_results,
        sidecar_enabled_override=sidecar,
        sidecar_full_text_override=sidecar_full_text,
        search_keyword_suggestions=search_keyword_suggestions,
    )
    registry = runtime["tool_registry"]
    system_prompt = runtime["context_builder"].build_system_prompt(registry.all_tools())
    hook_engine = build_hook_engine(settings)

    params = QueryParams(
        query=query,
        system_prompt=system_prompt,
        tool_registry=registry,
        llm_client=llm_client,
        retrieval_hints=runtime.get("retrieval_hints"),
        max_turns=settings.max_turns,
        max_search=settings.max_search,
        plan_enforcement=settings.plan_enforcement_enabled,
        session_id=session_id,
        hook_engine=hook_engine,
        cache_dir=str(settings.cache_dir),
        corpus_path=runtime["corpus_path"],
        grep_result_compaction_enabled=settings.grep_result_compaction_enabled,
        grep_result_compaction_candidate_limit=settings.grep_result_compaction_candidate_limit,
    )

    trace_path = settings.cache_dir / f"{session_id}_trace.jsonl"
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    sidecar_payload = runtime.get("sidecar")
    if sidecar_payload:
        print(
            f"[corpus] {sidecar_payload['relative_path']} "
            f"rows={sidecar_payload['returned_count']} "
            f"full_text={sidecar_payload.get('full_text_count', 0)}"
        )
    else:
        print(f"[corpus] {runtime['corpus_path']}")
    print(f"[session] {session_id}")
    print(f"[trace_file] {trace_path}")

    final_payload: dict = {}
    printed_text = False
    last_plan_signature = ""
    with trace_path.open("w", encoding="utf-8") as trace_file:
        for event in query_loop(params):
            _write_trace_event(trace_file, event)
            if event.type == EventType.TRACE:
                continue
            if event.type == EventType.TEXT_DELTA:
                print(event.data.get("text", ""), end="", flush=True)
                printed_text = True
            elif event.type == EventType.TOOL_USE:
                if printed_text:
                    print()
                    printed_text = False
                line = _format_tool_use(event.data)
                if line:
                    print(line)
            elif event.type == EventType.TOOL_RESULT:
                line = _format_tool_result(event.data)
                if line:
                    print(line)
            elif event.type == EventType.PLAN_UPDATE:
                signature = _plan_signature(event.data)
                if signature != last_plan_signature:
                    print(_format_plan_update(event.data))
                    last_plan_signature = signature
            elif event.type == EventType.STATUS:
                message = event.data.get("message", "")
                if message and _should_print_status(message):
                    if printed_text:
                        print()
                        printed_text = False
                    print(f"[status] {message}")
            elif event.type == EventType.ERROR:
                if printed_text:
                    print()
                    printed_text = False
                print(f"[error] {event.data.get('message', '')}", file=sys.stderr)
            elif event.type == EventType.DONE:
                if printed_text:
                    print()
                    printed_text = False
                print(
                    f"[done] turns={event.data.get('turn_count', 0)} "
                    f"grep={event.data.get('grep_count', 0)}"
                )
                final_payload = event.data

    return final_payload


def repl(
    *,
    sidecar: bool | None = None,
    sidecar_full_text: bool | None = None,
    target_results: int | None = None,
    search_keyword_suggestions: str | None = None,
) -> None:
    from src.retrieval.runtime import load_runtime_settings

    settings = load_runtime_settings()
    os.chdir(PROJECT_ROOT)
    print(f"PaperClaw CLI at {PROJECT_ROOT}")
    print("Type q, quit, exit, or an empty line to stop.")
    while True:
        try:
            query = input("paperclaw >> ").strip()
            keyword_suggestions = search_keyword_suggestions
            should_prompt_for_suggestions = (
                settings.search_keyword_suggestions_prompt_enabled
                and keyword_suggestions is None
                and query
                and query.lower() not in {"q", "quit", "exit"}
            )
            if should_prompt_for_suggestions:
                keyword_suggestions = input("搜索关键词建议（可空）>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not query or query.lower() in {"q", "quit", "exit"}:
            return
        try:
            run_query(
                query,
                sidecar=sidecar,
                sidecar_full_text=sidecar_full_text,
                target_results=target_results,
                search_keyword_suggestions=keyword_suggestions,
            )
        except KeyboardInterrupt:
            print("\n[interrupted]")
        except Exception as exc:
            logger.exception("Query failed")
            print(f"[error] {exc}", file=sys.stderr)


def _write_trace_event(trace_file, event) -> None:
    trace_file.write(json.dumps({
        "event": event.type.value,
        "data": event.data,
    }, ensure_ascii=False, default=str))
    trace_file.write("\n")
    trace_file.flush()


def _format_tool_use(data: dict) -> str:
    tool_name = data.get("tool_name")
    tool_input = data.get("tool_input") or {}
    if tool_name == "grep_search":
        pattern = tool_input.get("pattern", "")
        return f"[grep] pattern={pattern!r} mode=regex"
    if tool_name == "research_plan":
        return f"[plan_tool] action={tool_input.get('action', '')}"
    return ""


def _format_tool_result(data: dict) -> str:
    tool_name = data.get("tool_name")
    if tool_name == "grep_search":
        metadata = data.get("metadata") or {}
        trace = metadata.get("grep_trace") or {}
        pattern = trace.get("pattern", "")
        matches = trace.get("matches_shown", 0)
        ids = trace.get("unique_paper_ids") or []
        if data.get("is_error"):
            result = str(data.get("result", "")).replace("\n", " ").strip()
            return f"[grep_result] error pattern={pattern!r} {result}"
        if trace.get("skipped"):
            result = str(data.get("result", "")).replace("\n", " ").strip()
            return f"[grep_result] skipped pattern={pattern!r} {result}"
        if trace.get("too_broad"):
            suppressed_count = len(ids)
            if trace.get("rerank_succeeded"):
                rerank_ids = trace.get("rerank_top_ids") or []
                ids_text = ", ".join(rerank_ids) if rerank_ids else "-"
                return (
                    f"[grep_result] pattern={pattern!r} matches={matches} "
                    f"too_broad=true rerank=ok returned_ids=[{ids_text}] "
                    f"suppressed_ids={suppressed_count}"
                )
            status = "failed" if trace.get("rerank_attempted") else "disabled"
            return (
                f"[grep_result] pattern={pattern!r} matches={matches} "
                f"too_broad=true rerank={status} returned_ids=[] "
                f"suppressed_ids={suppressed_count}"
            )
        ids_text = ", ".join(ids) if ids else "-"
        return f"[grep_result] pattern={pattern!r} matches={matches} ids=[{ids_text}]"
    if tool_name == "research_plan":
        return "[plan_result]"
    return ""


def _plan_signature(data: dict) -> str:
    tasks = data.get("tasks") or []
    return "|".join(
        f"{task.get('id')}:{task.get('status')}:{task.get('title')}"
        for task in tasks
    )


def _format_plan_update(data: dict) -> str:
    tasks = data.get("tasks") or []
    completed = int(data.get("completed_count", 0))
    total = int(data.get("total_count", len(tasks)))
    lines = [f"[plan] progress {completed}/{total}"]
    marks = {"pending": "[ ]", "in_progress": "[~]", "completed": "[x]"}
    for task in tasks:
        status = task.get("status", "pending")
        title = str(task.get("title", "")).strip()
        lines.append(f"  {marks.get(status, '[ ]')} {task.get('id')}. {title}")
        findings = str(task.get("findings", "")).strip()
        if status == "completed" and findings:
            lines.append(f"      findings: {' '.join(findings.split())}")
    return "\n".join(lines)


def _should_print_status(message: str) -> bool:
    visible_prefixes = (
        "Reached maximum turns",
        "All tools at limit",
        "Quality check:",
    )
    return message.startswith(visible_prefixes)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PaperClaw CLI")
    parser.add_argument(
        "--sidecar",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override runtime sidecar generation for this run.",
    )
    parser.add_argument(
        "--sidecar-full-text",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override whether runtime sidecar TSV includes a full_text column.",
    )
    parser.add_argument(
        "--target-results",
        type=int,
        default=None,
        help="Override paper_search.target_results for this run.",
    )
    parser.add_argument(
        "--search-keyword-suggestions",
        default=None,
        help="Manual search keyword suggestions to append to agent retrieval context.",
    )
    parser.add_argument("query", nargs="*", help="Optional one-shot query.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    query = " ".join(args.query).strip()
    if query:
        run_query(
            query,
            sidecar=args.sidecar,
            sidecar_full_text=args.sidecar_full_text,
            target_results=args.target_results,
            search_keyword_suggestions=args.search_keyword_suggestions,
        )
    else:
        repl(
            sidecar=args.sidecar,
            sidecar_full_text=args.sidecar_full_text,
            target_results=args.target_results,
            search_keyword_suggestions=args.search_keyword_suggestions,
        )


if __name__ == "__main__":
    main()
