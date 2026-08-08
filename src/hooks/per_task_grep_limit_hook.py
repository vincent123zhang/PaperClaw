"""
Per-plan-task grep round limit hook.

Limits grep_search by rounds, not by individual grep calls. One assistant turn
may issue multiple grep_search calls; if at least one is allowed for the active
plan task, that batch counts as one grep round for the task.
"""

from __future__ import annotations

from src.core.types import LoopState, ResearchTask
from src.hooks.engine import Hook, HookEvaluation


class PerTaskGrepRoundLimitHook(Hook):
    name = "per_task_grep_round_limit"
    description = "Limits grep_search rounds for each active research plan task"

    def __init__(self, max_rounds_per_task: int) -> None:
        self.max_rounds_per_task = max(0, int(max_rounds_per_task))

    def evaluate(self, state: LoopState, **kwargs) -> HookEvaluation:
        tool_call = kwargs.get("tool_call") or {}
        if tool_call.get("tool_name") != "grep_search":
            return HookEvaluation(passed=True)
        if self.max_rounds_per_task <= 0:
            return HookEvaluation(passed=True)
        if state.research_plan is None:
            return HookEvaluation(passed=True)

        active_tasks = [
            task
            for task in state.research_plan.tasks
            if task.status == "in_progress"
        ]
        if not active_tasks:
            return HookEvaluation(passed=True)

        task = active_tasks[0]
        used_rounds = state.plan_task_grep_round_counts.get(task.id, 0)
        if used_rounds >= self.max_rounds_per_task:
            return HookEvaluation(
                passed=False,
                feedback=self._limit_feedback(task, used_rounds),
            )
        return HookEvaluation(passed=True)

    def _limit_feedback(self, task: ResearchTask, used_rounds: int) -> str:
        return (
            "<reminder>"
            f"Task [{task.id}] {task.title!r} has already used "
            f"{used_rounds}/{self.max_rounds_per_task} grep_search rounds. "
            "Do not run more grep_search for this task. Record findings with "
            "research_plan, then complete this task or switch exactly one other "
            "task to in_progress before searching again."
            "</reminder>"
        )
