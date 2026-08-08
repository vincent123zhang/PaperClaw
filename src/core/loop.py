"""
Synchronous agentic query loop for the CLI.

The loop exposes a plain event generator: callers iterate over StreamEvent
values and render or record them however they want.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from src.core.tool import ToolRegistry, ToolUseContext
from src.core.types import (
    ContentBlock,
    EventType,
    LoopState,
    Message,
    StreamEvent,
    ToolResult,
)
from src.llm.client import LLMClient

logger = logging.getLogger(__name__)


@dataclass
class QueryParams:
    query: str
    system_prompt: str
    tool_registry: ToolRegistry
    llm_client: LLMClient
    retrieval_hints: str | None = None
    history: list[Message] = field(default_factory=list)
    max_turns: int = 20
    max_search: int = 20
    plan_enforcement: bool = True
    session_id: str = ""
    hook_engine: object | None = None
    cache_dir: str = "./cache"
    corpus_path: str = "corpus.tsv"
    grep_result_compaction_enabled: bool = True
    grep_result_compaction_candidate_limit: int = 0


def query_loop(params: QueryParams):
    state = LoopState(messages=list(params.history), turn_count=0)

    if hasattr(params.llm_client, "reset_response_chain"):
        params.llm_client.reset_response_chain(session_id=params.session_id)

    if not state.messages or state.messages[-1].role != "user":
        state.messages.append(Message(
            role="user",
            content=_compose_initial_user_message(params.query, params.retrieval_hints),
        ))

    tool_schemas = params.tool_registry.get_api_schemas()

    yield StreamEvent(type=EventType.STATUS, data={"message": "Research started"})
    yield StreamEvent(
        type=EventType.TRACE,
        data={
            "kind": "session_start",
            "session_id": params.session_id,
            "query": params.query,
            "corpus_path": params.corpus_path,
            "system_prompt": params.system_prompt,
            "retrieval_hints": params.retrieval_hints,
        },
    )

    consecutive_all_skipped = 0
    force_final = False

    while True:
        state.turn_count += 1

        if state.turn_count > params.max_turns:
            yield StreamEvent(
                type=EventType.STATUS,
                data={"message": f"Reached maximum turns ({params.max_turns}). Synthesizing final answer..."},
            )
            yield from _final_answer(state, params)
            break

        request_messages, compaction_metadata = _messages_for_llm_request(state, params)
        api_messages = [msg.to_api_dict() for msg in request_messages]
        yield StreamEvent(
            type=EventType.TRACE,
            data={
                "kind": "llm_request",
                "turn": state.turn_count,
                "messages": api_messages,
                "tools": tool_schemas,
                **compaction_metadata,
            },
        )

        tool_calls: list[dict] = []
        assistant_text_parts: list[str] = []
        llm_error = False

        try:
            for event in params.llm_client.stream(
                messages=api_messages,
                system_prompt=params.system_prompt,
                tools=tool_schemas if tool_schemas else None,
                max_tokens=params.llm_client.config.max_tokens,
                session_id=params.session_id,
            ):
                yield event
                if event.type == EventType.TEXT_DELTA:
                    assistant_text_parts.append(event.data.get("text", ""))
                elif event.type == EventType.TOOL_USE:
                    tool_calls.append(event.data)
                elif event.type == EventType.ERROR:
                    llm_error = True
                    break
        except Exception as exc:
            logger.exception("LLM stream failed")
            yield StreamEvent(type=EventType.ERROR, data={"message": f"LLM stream error: {exc}"})
            break

        if llm_error:
            break

        full_text = "".join(assistant_text_parts)
        yield StreamEvent(
            type=EventType.TRACE,
            data={
                "kind": "assistant_response",
                "turn": state.turn_count,
                "text": full_text,
                "tool_calls": tool_calls,
            },
        )

        if tool_calls:
            blocks: list[ContentBlock] = []
            if full_text:
                blocks.append(ContentBlock(type="text", text=full_text))
            for tool_call in tool_calls:
                blocks.append(ContentBlock(
                    type="tool_use",
                    tool_use_id=tool_call["tool_use_id"],
                    tool_name=tool_call["tool_name"],
                    tool_input=tool_call["tool_input"],
                ))
            state.messages.append(Message(role="assistant", content=blocks))
        elif full_text:
            state.messages.append(Message(role="assistant", content=full_text))

        if not tool_calls:
            should_continue, feedback = _run_stop_hooks(state, params)
            if should_continue and feedback:
                yield StreamEvent(
                    type=EventType.STATUS,
                    data={"message": f"Quality check: {feedback}"},
                )
                state.messages.append(Message(role="user", content=feedback))
                continue
            break

        processed_tool_calls: list[dict] = []
        tool_results: list[ToolResult] = []
        skipped_tool_use_ids: set[str] = set()
        grep_round_task_ids: set[str] = set()
        pending_search = state.search_count
        executed_call_count = 0
        context = _build_tool_context(state, params)

        yield StreamEvent(
            type=EventType.STATUS,
            data={"message": f"Executing {len(tool_calls)} tool(s)..."},
        )

        for tool_call in tool_calls:
            name = tool_call["tool_name"]
            if name == "grep_search":
                if pending_search >= params.max_search:
                    result = _skipped_tool_result(
                        tool_call,
                        _reminder(
                            "Global grep_search limit reached. You cannot perform more searches."
                        ),
                    )
                    skipped_tool_use_ids.add(tool_call["tool_use_id"])
                    processed_tool_calls.append(tool_call)
                    tool_results.append(result)
                    continue

            hook_feedback = _run_pre_tool_hooks(state, params, tool_call)
            if hook_feedback:
                result = _skipped_tool_result(tool_call, hook_feedback)
                skipped_tool_use_ids.add(tool_call["tool_use_id"])
                processed_tool_calls.append(tool_call)
                tool_results.append(result)
                continue

            result = _execute_single_tool(tool_call, params.tool_registry, context)
            executed_call_count += 1
            _maybe_update_grep_result_compaction_boundary(
                state,
                params,
                tool_call,
                result,
                boundary_index=len(state.messages),
            )

            if name == "grep_search":
                pending_search += 1
                task_id = _active_plan_task_id(state)
                if task_id:
                    grep_round_task_ids.add(task_id)
                else:
                    state.outside_task_grep_count += 1

            processed_tool_calls.append(tool_call)
            tool_results.append(result)

        if executed_call_count == 0 and skipped_tool_use_ids:
            consecutive_all_skipped += 1
            if consecutive_all_skipped >= 3:
                yield StreamEvent(
                    type=EventType.STATUS,
                    data={"message": "All tools at limit for 3 turns. Synthesizing final answer..."},
                )
                force_final = True
        else:
            consecutive_all_skipped = 0

        for tool_call, result in zip(processed_tool_calls, tool_results):
            yield StreamEvent(
                type=EventType.TRACE,
                data={
                    "kind": "tool_result",
                    "turn": state.turn_count,
                    "tool_use_id": tool_call["tool_use_id"],
                    "tool_name": tool_call["tool_name"],
                    "tool_input": tool_call.get("tool_input", {}),
                    "result": result.data or "",
                    "is_error": result.is_error,
                    "truncated": result.truncated,
                    "cached_path": result.cached_path,
                    "metadata": result.metadata,
                },
            )
            yield StreamEvent(
                type=EventType.TOOL_RESULT,
                data={
                    "tool_use_id": tool_call["tool_use_id"],
                    "tool_name": tool_call["tool_name"],
                    "result": result.data or "",
                    "is_error": result.is_error,
                    "truncated": result.truncated,
                    "cached_path": result.cached_path,
                    "metadata": result.metadata,
                },
            )

            state.messages.append(Message(
                role="tool",
                content=result.data,
                metadata={
                    "tool_call_id": tool_call["tool_use_id"],
                    "tool_name": tool_call["tool_name"],
                    "tool_result_metadata": result.metadata,
                },
            ))

            if (
                tool_call["tool_name"] == "grep_search"
                and tool_call["tool_use_id"] not in skipped_tool_use_ids
            ):
                state.search_count += 1

        for task_id in grep_round_task_ids:
            state.plan_task_grep_round_counts[task_id] = (
                state.plan_task_grep_round_counts.get(task_id, 0) + 1
            )

        if state.research_plan is not None:
            yield StreamEvent(type=EventType.PLAN_UPDATE, data=state.research_plan.to_dict())

        if force_final:
            yield from _final_answer(state, params)
            break

        already_nudged = any(
            "plan_nudge" in (message.metadata.get("_tag", "") or "")
            for message in state.messages
        )
        if (
            params.plan_enforcement
            and not already_nudged
            and state.research_plan is None
            and state.search_count >= 3
        ):
            state.messages.append(Message(
                role="user",
                content=(
                    "You've done several searches without creating a research plan. "
                    "This query appears to have multiple aspects. Please use "
                    "research_plan(action='create') now to organize your remaining "
                    "research into sub-tasks before continuing."
                ),
                metadata={"_tag": "plan_nudge"},
            ))

    final_answer = state.last_assistant_message or ""
    plan_findings = ""
    if state.research_plan and state.research_plan.tasks:
        plan_findings = "\n".join(
            f"- {task.title}: {task.findings}"
            for task in state.research_plan.tasks
            if task.findings
        )

    yield StreamEvent(
        type=EventType.STATUS,
        data={"message": f"Research complete. Turns: {state.turn_count}."},
    )
    condensed_history = _condense_for_history(state.messages)
    yield StreamEvent(
        type=EventType.DONE,
        data={
            "turn_count": state.turn_count,
            "grep_count": state.search_count,
            "session_summary": {
                "query": params.query,
                "final_answer": final_answer,
                "plan_findings": plan_findings,
            },
            "final_messages": [
                {"role": message.role, "content": message.text_content}
                for message in condensed_history
            ],
        },
    )


def _execute_tools(
    tool_calls: list[dict],
    registry: ToolRegistry,
    state: LoopState,
    params: QueryParams,
) -> list[ToolResult]:
    context = _build_tool_context(state, params)
    return [_execute_single_tool(tool_call, registry, context) for tool_call in tool_calls]


def _build_tool_context(state: LoopState, params: QueryParams) -> ToolUseContext:
    return ToolUseContext(
        session_id=params.session_id,
        turn_count=state.turn_count,
        cache_dir=Path(params.cache_dir),
        extra={
            "loop_state": state,
            "research_query": params.query,
        },
    )


def _messages_for_llm_request(
    state: LoopState,
    params: QueryParams,
) -> tuple[list[Message], dict]:
    original_api_messages = [message.to_api_dict() for message in state.messages]
    original_chars = _api_messages_chars(original_api_messages)
    metadata = {
        "grep_result_compaction_enabled": bool(params.grep_result_compaction_enabled),
        "grep_result_compact_before_message_index": state.grep_result_compact_before_message_index,
        "compacted_grep_result_count": 0,
        "original_request_chars": original_chars,
        "compacted_request_chars": original_chars,
    }

    if (
        not params.grep_result_compaction_enabled
        or state.grep_result_compact_before_message_index is None
    ):
        return state.messages, metadata

    boundary = max(0, min(state.grep_result_compact_before_message_index, len(state.messages)))
    compacted_messages: list[Message] = []
    compacted_count = 0
    for index, message in enumerate(state.messages):
        if index < boundary and _is_grep_tool_message(message):
            compacted_count += 1
            compacted_messages.append(Message(
                role=message.role,
                content=_compact_grep_tool_message(
                    message,
                    candidate_limit=params.grep_result_compaction_candidate_limit,
                ),
                metadata=dict(message.metadata),
                timestamp=message.timestamp,
            ))
        else:
            compacted_messages.append(message)

    compacted_api_messages = [message.to_api_dict() for message in compacted_messages]
    metadata.update({
        "compacted_grep_result_count": compacted_count,
        "compacted_request_chars": _api_messages_chars(compacted_api_messages),
    })
    return compacted_messages, metadata


def _api_messages_chars(api_messages: list[dict]) -> int:
    return sum(len(json.dumps(message, ensure_ascii=False)) for message in api_messages)


def _is_grep_tool_message(message: Message) -> bool:
    return (
        message.role == "tool"
        and message.metadata.get("tool_name") == "grep_search"
    )


def _compact_grep_tool_message(message: Message, *, candidate_limit: int = 0) -> str:
    trace = _grep_trace_metadata(message)
    candidates = _grep_candidate_summaries(trace)
    if not candidates:
        candidates = _parse_grep_candidates_from_text(message.text_content)
    if not candidates:
        candidates = [
            {"paper_id": str(paper_id), "title": ""}
            for paper_id in trace.get("unique_paper_ids", []) or []
            if str(paper_id).strip()
        ]
    if candidate_limit > 0:
        omitted_count = max(0, len(candidates) - candidate_limit)
        candidates = candidates[:candidate_limit]
    else:
        omitted_count = 0

    lines = ["[compressed grep_search result]"]
    pattern = str(trace.get("pattern") or "").strip()
    if pattern:
        lines.append(f"pattern: {pattern}")
    if "matches_shown" in trace:
        lines.append(f"matches_shown: {trace.get('matches_shown')}")
    unique_ids = trace.get("unique_paper_ids") or []
    if isinstance(unique_ids, list):
        lines.append(f"unique_paper_ids: {len(unique_ids)}")
    if candidates:
        lines.append("candidates:")
        for candidate in candidates:
            paper_id = str(candidate.get("paper_id") or "").strip()
            title = _one_line(str(candidate.get("title") or "").strip() or "-")
            if paper_id:
                lines.append(f"- {paper_id} | {title}")
    else:
        lines.append("candidates: none")
    if omitted_count:
        lines.append(f"omitted_candidates: {omitted_count}")
    lines.append("raw grep result omitted from current model context")
    return "\n".join(lines)


def _grep_trace_metadata(message: Message) -> dict:
    metadata = message.metadata.get("tool_result_metadata") or {}
    if not isinstance(metadata, dict):
        return {}
    trace = metadata.get("grep_trace") or {}
    return trace if isinstance(trace, dict) else {}


def _grep_candidate_summaries(trace: dict) -> list[dict[str, str]]:
    raw_candidates = (
        trace.get("candidate_summaries")
        or trace.get("compaction_candidates")
        or []
    )
    candidates: list[dict[str, str]] = []
    if not isinstance(raw_candidates, list):
        return candidates
    for item in raw_candidates:
        if not isinstance(item, dict):
            continue
        paper_id = str(item.get("paper_id") or "").strip()
        if not paper_id:
            continue
        candidates.append({
            "paper_id": paper_id,
            "title": str(item.get("title") or "").strip(),
        })
    return candidates


def _parse_grep_candidates_from_text(text: str) -> list[dict[str, str]]:
    candidates: list[dict[str, str]] = []
    current: dict[str, str] | None = None
    for line in (text or "").splitlines():
        match = re.match(r"\s*\d+\.\s+paper_id=([^\s]+)(?:\s+score=[^\s]+)?\s*$", line)
        if match:
            if current is not None:
                candidates.append(current)
            current = {"paper_id": match.group(1).strip(), "title": ""}
            continue
        if current is not None:
            title_match = re.match(r"\s*title:\s*(.*)\s*$", line)
            if title_match:
                current["title"] = title_match.group(1).strip()
    if current is not None:
        candidates.append(current)
    return candidates


def _one_line(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _maybe_update_grep_result_compaction_boundary(
    state: LoopState,
    params: QueryParams,
    tool_call: dict,
    result: ToolResult,
    *,
    boundary_index: int,
) -> None:
    if (
        not params.grep_result_compaction_enabled
        or result.is_error
        or tool_call.get("tool_name") != "research_plan"
    ):
        return

    tool_input = tool_call.get("tool_input") or {}
    if (
        tool_input.get("action") != "update"
        or tool_input.get("status") != "in_progress"
    ):
        return

    task_id = str(tool_input.get("task_id") or "").strip()
    if not task_id:
        return

    previous_task_id = state.last_in_progress_plan_task_id
    has_completed_task = _has_completed_plan_task(state)
    if previous_task_id is not None and task_id != previous_task_id:
        state.grep_result_compact_before_message_index = boundary_index
    elif previous_task_id is None and has_completed_task:
        state.grep_result_compact_before_message_index = boundary_index
    state.last_in_progress_plan_task_id = task_id


def _has_completed_plan_task(state: LoopState) -> bool:
    if state.research_plan is None:
        return False
    return any(task.status == "completed" for task in state.research_plan.tasks)


def _skipped_tool_result(tool_call: dict, feedback: str) -> ToolResult:
    metadata = {"skipped": True}
    if tool_call.get("tool_name") == "grep_search":
        tool_input = tool_call.get("tool_input") or {}
        metadata["grep_trace"] = {
            "pattern": tool_input.get("pattern", ""),
            "matches_shown": 0,
            "unique_paper_ids": [],
            "skipped": True,
        }
    return ToolResult(
        data=feedback,
        is_error=False,
        metadata=metadata,
    )


def _execute_single_tool(
    tool_call: dict,
    registry: ToolRegistry,
    context: ToolUseContext,
) -> ToolResult:
    tool_name = tool_call["tool_name"]
    tool_input = tool_call.get("tool_input", {})
    tool = registry.get(tool_name)
    if tool is None:
        return ToolResult(
            data=f"Error: Unknown tool '{tool_name}'. Available tools: "
            f"{', '.join(tool.name for tool in registry.all_tools())}",
            is_error=True,
        )

    validation = tool.validate_input(tool_input)
    if not validation.valid:
        return ToolResult(
            data=f"Invalid input for {tool_name}: {validation.message}",
            is_error=True,
        )

    max_retries = 3
    for attempt in range(max_retries + 1):
        try:
            result = tool.call(tool_input, context)
            logger.info(
                "Tool %s completed: %s chars, truncated=%s",
                tool_name,
                len(result.data or ""),
                result.truncated,
            )
            return result
        except Exception as exc:
            if "429" in str(exc) and attempt < max_retries:
                wait = 2 ** attempt
                time.sleep(wait)
                continue
            logger.exception("Tool %s execution error", tool_name)
            return ToolResult(
                data=f"The {tool_name} service is temporarily unavailable. Please try again later.",
                is_error=False,
            )


def _run_pre_tool_hooks(state: LoopState, params: QueryParams, tool_call: dict) -> str | None:
    if params.hook_engine is None:
        return None
    try:
        hook_engine = params.hook_engine
        if hasattr(hook_engine, "run_pre_tool_hooks"):
            evaluation = hook_engine.run_pre_tool_hooks(state, tool_call)
            if not evaluation.passed:
                return _reminder(evaluation.feedback)
    except Exception as exc:
        logger.warning("Pre-tool hook error (ignoring): %s", exc)
    return None


def _active_plan_task_id(state: LoopState) -> str | None:
    if state.research_plan is None:
        return None
    active_tasks = [
        task
        for task in state.research_plan.tasks
        if task.status == "in_progress"
    ]
    if len(active_tasks) != 1:
        return None
    return active_tasks[0].id


def _reminder(text: str) -> str:
    text = (text or "").strip()
    if text.startswith("<reminder>") and text.endswith("</reminder>"):
        return text
    return f"<reminder>{text}</reminder>"


def _final_answer(state: LoopState, params: QueryParams):
    clean_messages = []
    tool_findings = []
    for message in state.messages:
        if message.role == "user":
            clean_messages.append({"role": "user", "content": message.text_content})
        elif message.role == "assistant":
            text = message.text_content.strip()
            if text:
                clean_messages.append({"role": "assistant", "content": text})
        elif message.role == "tool":
            tool_name = message.metadata.get("tool_name", "tool")
            content = message.text_content[:500]
            if content.strip():
                tool_findings.append(f"[{tool_name}]: {content}")

    synthesis_msg = ""
    if tool_findings:
        synthesis_msg += "Here is a summary of your research findings:\n\n"
        synthesis_msg += "\n\n".join(tool_findings[-10:])
        synthesis_msg += "\n\n---\n\n"
    synthesis_msg += (
        "You have reached the limit and cannot make any more tool calls. "
        "Based on the research you have already gathered, provide the final "
        "PAPER_SEARCH_RESULTS answer now."
    )
    clean_messages.append({"role": "user", "content": synthesis_msg})

    try:
        final_text_parts: list[str] = []
        if hasattr(params.llm_client, "reset_response_chain"):
            params.llm_client.reset_response_chain(session_id=params.session_id)
        final_max_tokens = min(params.llm_client.config.max_tokens, 16384)
        for event in params.llm_client.stream(
            messages=clean_messages,
            system_prompt=params.system_prompt,
            tools=None,
            max_tokens=final_max_tokens,
            session_id=params.session_id,
        ):
            if event.type == EventType.TEXT_DELTA:
                final_text_parts.append(event.data.get("text", ""))
            yield event

        final_text = "".join(final_text_parts)
        if final_text.strip():
            state.messages.append(Message(role="assistant", content=final_text))
    except Exception as exc:
        logger.exception("Final answer LLM error")
        yield StreamEvent(
            type=EventType.ERROR,
            data={"message": f"Failed to generate final answer: {exc}"},
        )


def _run_stop_hooks(state: LoopState, params: QueryParams) -> tuple[bool, str | None]:
    if params.hook_engine is None:
        return False, None
    try:
        hook_engine = params.hook_engine
        if hasattr(hook_engine, "run_stop_hooks"):
            result = hook_engine.run_stop_hooks(state)
            return result.should_continue, getattr(result, "feedback", None)
    except Exception as exc:
        logger.warning("Stop hook error (ignoring): %s", exc)
    return False, None


def _compose_initial_user_message(query: str, retrieval_hints: str | None) -> str:
    if not retrieval_hints:
        return query
    return (
        f"用户原始查询：\n{query}\n\n"
        "以下是检索辅助参考：\n"
        f"{retrieval_hints}"
    )


def _condense_for_history(messages: list[Message]) -> list[Message]:
    condensed = []
    for message in messages:
        if message.role == "user":
            if not message.metadata.get("_tag"):
                condensed.append(message)
        elif message.role == "assistant":
            text = message.text_content.strip()
            if text:
                condensed.append(Message(role="assistant", content=text))
    return condensed
