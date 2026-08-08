from __future__ import annotations

from types import SimpleNamespace

from src.core.loop import _messages_for_llm_request
from src.core.types import LoopState, Message


def _grep_result_message(*, paper_id: str, title: str, raw_marker: str) -> Message:
    return Message(
        role="tool",
        content=(
            "## grep_search results\n"
            "Matches shown: 7\n\n"
            f"1. paper_id={paper_id} score=0.91\n"
            f"   title: {title}\n"
            f"   abstract: {raw_marker}\n"
            f"   snippet: {raw_marker}"
        ),
        metadata={
            "tool_call_id": f"call-{paper_id}",
            "tool_name": "grep_search",
            "tool_result_metadata": {
                "grep_trace": {
                    "pattern": "retrieval\\s+augmented",
                    "matches_shown": 7,
                    "unique_paper_ids": [paper_id],
                    "candidate_summaries": [
                        {"paper_id": paper_id, "title": title},
                    ],
                },
            },
        },
    )


def test_context_compaction_preserves_provenance_and_current_observation():
    old_result = _grep_result_message(
        paper_id="2401.00001",
        title="Evidence Before the Boundary",
        raw_marker="OLD_RAW_EVIDENCE_SHOULD_BE_COMPACTED",
    )
    current_result = _grep_result_message(
        paper_id="2401.00002",
        title="Evidence After the Boundary",
        raw_marker="CURRENT_RAW_EVIDENCE_MUST_REMAIN",
    )
    state = LoopState(
        messages=[old_result, current_result],
        grep_result_compact_before_message_index=1,
    )
    params = SimpleNamespace(
        grep_result_compaction_enabled=True,
        grep_result_compaction_candidate_limit=0,
    )

    messages, metadata = _messages_for_llm_request(state, params)

    compacted = messages[0].text_content
    assert "OLD_RAW_EVIDENCE_SHOULD_BE_COMPACTED" not in compacted
    assert "pattern: retrieval\\s+augmented" in compacted
    assert "matches_shown: 7" in compacted
    assert "2401.00001 | Evidence Before the Boundary" in compacted

    assert messages[1] is current_result
    assert "CURRENT_RAW_EVIDENCE_MUST_REMAIN" in messages[1].text_content
    assert old_result.text_content.endswith("OLD_RAW_EVIDENCE_SHOULD_BE_COMPACTED")
    assert metadata["compacted_grep_result_count"] == 1
    assert metadata["compacted_request_chars"] < metadata["original_request_chars"]
