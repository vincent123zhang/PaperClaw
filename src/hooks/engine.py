"""Synchronous hook execution engine."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass

from src.core.types import LoopState

logger = logging.getLogger(__name__)


@dataclass
class HookEvaluation:
    passed: bool
    feedback: str = ""


@dataclass
class HookResult:
    should_continue: bool = False
    feedback: str | None = None


class Hook(ABC):
    name: str = ""
    description: str = ""

    @abstractmethod
    def evaluate(self, state: LoopState, **kwargs) -> HookEvaluation:
        ...


class HookEngine:
    def __init__(self) -> None:
        self.stop_hooks: list[Hook] = []
        self.pre_tool_hooks: list[Hook] = []

    def register_stop_hook(self, hook: Hook) -> None:
        self.stop_hooks.append(hook)
        logger.info("Registered stop hook: %s", hook.name)

    def register_pre_tool_hook(self, hook: Hook) -> None:
        self.pre_tool_hooks.append(hook)
        logger.info("Registered pre-tool hook: %s", hook.name)

    def run_pre_tool_hooks(self, state: LoopState, tool_call: dict) -> HookEvaluation:
        for hook in self.pre_tool_hooks:
            try:
                evaluation = hook.evaluate(state, tool_call=tool_call)
            except Exception as exc:
                logger.warning("Pre-tool hook %r error (skipping): %s", hook.name, exc)
                continue
            if not evaluation.passed:
                logger.info("Pre-tool hook %r failed: %s", hook.name, evaluation.feedback)
                return evaluation
        return HookEvaluation(passed=True)

    def run_stop_hooks(self, state: LoopState) -> HookResult:
        result = HookResult()
        for hook in self.stop_hooks:
            try:
                evaluation = hook.evaluate(state)
            except Exception as exc:
                logger.warning("Stop hook %r error (skipping): %s", hook.name, exc)
                continue
            if not evaluation.passed:
                logger.info("Stop hook %r failed: %s", hook.name, evaluation.feedback)
                result.should_continue = True
                result.feedback = evaluation.feedback
                return result
        return result
