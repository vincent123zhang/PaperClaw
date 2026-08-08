"""Limit grep_search calls that are not associated with an active plan task."""

from __future__ import annotations

from src.core.types import LoopState
from src.hooks.engine import Hook, HookEvaluation


class OutsideTaskGrepLimitHook(Hook):
    name = "outside_task_grep_limit"
    description = "Limits grep_search calls made outside an active research plan task"

    def __init__(self, max_calls: int) -> None:
        self.max_calls = max(0, int(max_calls))

    def evaluate(self, state: LoopState, **kwargs) -> HookEvaluation:
        tool_call = kwargs.get("tool_call") or {}
        if tool_call.get("tool_name") != "grep_search":
            return HookEvaluation(passed=True)
        if self.max_calls <= 0:
            return HookEvaluation(passed=True)
        if _active_plan_task_id(state):
            return HookEvaluation(passed=True)
        if state.outside_task_grep_count >= self.max_calls:
            return HookEvaluation(
                passed=False,
                feedback=(
                    "<reminder>"
                    f"You have already used {state.outside_task_grep_count}/{self.max_calls} "
                    "grep_search calls outside any active research_plan task. "
                    "Do not run more outside-task grep_search. Create or activate a "
                    "research_plan task before searching again, or synthesize the final "
                    "answer from existing evidence."
                    "</reminder>"
                ),
            )
        return HookEvaluation(passed=True)


def _active_plan_task_id(state: LoopState) -> str | None:
    if state.research_plan is None:
        return None
    active_tasks = [
        task
        for task in state.research_plan.tasks
        if task.status == "in_progress"
    ]
    if not active_tasks:
        return None
    return active_tasks[0].id
