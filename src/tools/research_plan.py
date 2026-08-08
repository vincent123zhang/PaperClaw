"""
Research plan tool — structured task decomposition for complex queries.

Lets the LLM decompose complex, multi-part research questions into
tracked sub-tasks, work through them systematically, and record
findings as it goes.

A single tool with action={create, update, check} to keep the tool
count small. State lives on LoopState.research_plan (in-memory, single
session — no file persistence needed).

The companion PlanCompletenessHook (stop hook) ensures the agent doesn't
finalize until all sub-tasks are completed.
"""

from __future__ import annotations

import logging

from src.core.tool import Tool, ToolUseContext
from src.core.types import (
    ResearchPlan,
    ResearchTask,
    ToolResult,
    ValidationResult,
)

logger = logging.getLogger(__name__)


class ResearchPlanTool(Tool):
    name = "research_plan"
    description = (
        "创建和管理当前论文检索会话的结构化研究计划。"
        "用于复杂查询的多角度拆解、检索进度跟踪和发现记录。"
    )
    input_schema = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["create", "update", "check"],
                "description": (
                    "要执行的计划操作：create=创建检索计划；"
                    "update=更新子任务状态并记录发现；"
                    "check=查看当前计划状态。"
                ),
            },
            "tasks": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "title": {
                            "type": "string",
                            "description": "检索子任务标题。",
                        },
                        "details": {
                            "type": "string",
                            "description": "该子任务的补充说明、关键词方向或检索策略。",
                        },
                    },
                    "required": ["title"],
                },
                "description": "创建计划时使用的检索子任务列表，仅用于 action='create'。",
            },
            "task_id": {
                "type": "string",
                "description": "要更新的子任务 ID，仅用于 action='update'。",
            },
            "status": {
                "type": "string",
                "enum": ["in_progress", "completed"],
                "description": (
                    "子任务的新状态：in_progress=当前正在处理；"
                    "completed=该检索方向已完成。仅用于 action='update'。"
                ),
            },
            "findings": {
                "type": "string",
                "description": (
                    "该子任务的关键检索发现，仅用于 action='update'。"
                    "记录相关 paper_id、title/abstract 证据、无召回、偏题或重复等情况。"
                ),
            },
        },
        "required": ["action"],
    }

    max_result_size_chars = 10000

    def prompt(self) -> str:
        return """

使用这个工具来创建和管理当前论文检索会话中的结构化研究计划。它可以帮助你跟踪检索进展、组织复杂查询、避免遗漏重要检索角度，并让用户理解当前检索任务的整体推进情况。

  ## 何时使用这个工具

  在以下场景中，应主动使用这个工具：

  1. 复杂多角度检索任务：用户问题包含多个概念、方法、任务、数据集、约束或同义表达。
  2. 非平凡论文检索任务：需要多轮搜索、对比 title/abstract、判断相关性，而不是一次 grep 就能完成。
  3. 用户明确要求制定计划、分步骤检索或说明检索思路。
  4. 用户的问题可能有多种表达方式：例如缩写/全称、任务名/方法名互换、近义词、不同词序。
  5. 在开始复杂检索前：先把用户 query 拆成若干检索方向。
  6. 每完成一个检索方向后：立即更新该方向的状态和发现，不要等所有方向都完成后再批量更新。
  7. 当检索过程中发现新的重要方向、偏差或缺口时：新增或调整计划。

  ## 何时不使用这个工具

  在以下场景中，可以跳过这个工具：

  1. 用户只查找一篇非常明确的论文，例如给出了完整标题、唯一方法名或明显专有短语。
  2. 查询非常简单，一次 grep_search 就能得到清晰结果。
  3. 任务不需要多角度判断，只是解释某个 paper_id 或查看已有结果。
  4. 纯对话或说明性问题，不需要实际检索本地语料库。

  注意：如果任务只是一个非常简单的精确查找，不需要创建研究计划，直接使用 grep_search 即可。

  ## 使用示例

  <example>
  用户：我想找 task-agnostic knowledge distillation for compressing LLMs 相关论文。

  助手：先创建研究计划，将 query 拆成多个检索方向：
  1. 检索 knowledge distillation / distillation 与 language model compression 的组合
  2. 检索 task-agnostic / task-free / task-independent 等表达
  3. 检索 model compression / pruning / quantization 与 LLM 的相关候选
  4. 对召回结果的 title 和 abstract 判断是否真正符合用户意图

  <reasoning>
  助手使用研究计划是因为：
  1. 用户 query 包含多个核心概念：task-agnostic、knowledge distillation、LLM compression。
  2. 这些概念可能有多种同义表达和不同词序。
  3. 需要多轮 grep_search，并根据 title/abstract 判断哪些论文是真正高相似。
  4. 研究计划可以避免只沿一个关键词方向搜索而漏掉相关论文。
  </reasoning>
  </example>

  <example>
  用户：帮我找 neural machine translation 里关于 domain adaptation 的论文。

  助手：先搜索核心方向，并创建计划：
  1. 检索 neural machine translation / NMT 与 domain adaptation
  2. 检索 domain transfer / domain robustness / cross-domain translation 等近义表达
  3. 检查召回论文是否同时覆盖机器翻译和领域适应，而不是只相关其中一个主题

  <reasoning>
  助手使用研究计划是因为：
  1. 查询主题较宽，可能召回大量相邻但不高相似的论文。
  2. “domain adaptation” 在论文中可能有多种表达。
  3. 需要逐步排除仅涉及机器翻译或仅涉及领域泛化的低相似候选。
  </reasoning>
  </example>

  ## 任务状态与管理

  1. **任务状态**
     - pending：该检索方向尚未开始。
     - in_progress：当前正在检索或判断该方向。
     - completed：该方向已经完成检索，并记录了明确发现。

  2. **任务管理原则**
     - 默认一次只推进一个检索方向。
     - 开始某个方向前，将它标记为 in_progress。
     - 完成某个方向后，立即更新为 completed，并记录 findings。
     - 不要等多个方向都完成后再一次性更新。
     - 如果某个方向无召回、召回偏题或重复，应在 findings 中说明，并决定是否换词、换角度或放弃该方向。

  3. **任务完成标准**
     一个检索方向只有同时满足以下条件，才可以标记为 completed：
     - 已尝试该方向下的核心关键词、同义词、缩写/全称或词序变体。
     - 已判断是否存在高相似paper而且大于3篇。
     - 如果有高相似结果，必须记录关键 paper_id 和相关证据。
     - 如果没有高相似结果，必须说明该方向无召回、偏题或只有低相似候选。

  4. **不要错误完成任务**
     不要在以下情况下标记 completed：
     - 只看到了关键词命中，但没有判断 title/abstract。
     - 召回结果只是背景相关或主题相邻。
     - 该方向还有明显未尝试的同义表达。
     - 结果 too broad，但还没有进行合理收窄。
     - 还没有记录本轮检索发现。
"""

    def validate_input(self, args: dict) -> ValidationResult:
        action = args.get("action")
        if action not in ("create", "update", "check"):
            return ValidationResult(
                valid=False,
                message="action must be one of: create, update, check",
            )
        if action == "create":
            tasks = args.get("tasks")
            if not tasks or not isinstance(tasks, list) or len(tasks) == 0:
                return ValidationResult(
                    valid=False,
                    message="action='create' requires a non-empty 'tasks' array",
                )
            for i, t in enumerate(tasks):
                if not t.get("title"):
                    return ValidationResult(
                        valid=False,
                        message=f"Task {i} is missing a 'title'",
                    )
        if action == "update":
            if not args.get("task_id"):
                return ValidationResult(
                    valid=False,
                    message="action='update' requires 'task_id'",
                )
            if not args.get("status"):
                return ValidationResult(
                    valid=False,
                    message="action='update' requires 'status' (in_progress or completed)",
                )
        return ValidationResult(valid=True)

    def call(self, args: dict, context: ToolUseContext) -> ToolResult:
        action = args["action"]

        # Get LoopState reference from context.extra
        loop_state = context.extra.get("loop_state")
        if loop_state is None:
            return ToolResult(
                data="Error: research_plan tool requires loop_state in context. This is a bug.",
                is_error=True,
            )

        if action == "create":
            return self._create_plan(args, loop_state)
        elif action == "update":
            return self._update_plan(args, loop_state)
        elif action == "check":
            return self._check_plan(loop_state)
        else:
            return ToolResult(data=f"Unknown action: {action}", is_error=True)

    def _create_plan(self, args: dict, loop_state) -> ToolResult:
        """Create a new research plan from a list of sub-tasks."""
        tasks_input = args["tasks"]

        # Build ResearchTask objects with auto-assigned IDs
        tasks = []
        for i, t in enumerate(tasks_input, start=1):
            tasks.append(ResearchTask(
                id=str(i),
                title=t["title"],
                details=t.get("details", ""),
                status="pending",
            ))

        plan = ResearchPlan(tasks=tasks)
        loop_state.research_plan = plan

        logger.info(f"Research plan created with {len(tasks)} sub-tasks")

        summary = f"Research plan created with {len(tasks)} sub-tasks:\n\n"
        summary += plan.summary()
        summary += "\n\nWork through each sub-task by searching and reading sources, "
        summary += "then call research_plan(action='update') to record your findings."

        return ToolResult(data=summary)

    def _update_plan(self, args: dict, loop_state) -> ToolResult:
        """Update a sub-task's status and record findings."""
        plan = loop_state.research_plan
        if plan is None:
            return ToolResult(
                data="No research plan exists. Call with action='create' first.",
                is_error=True,
            )

        task_id = args["task_id"]
        task = plan.get_task(task_id)
        if task is None:
            available = ", ".join(t.id for t in plan.tasks)
            return ToolResult(
                data=f"Task '{task_id}' not found. Available IDs: {available}",
                is_error=True,
            )

        new_status = args["status"]
        findings = args.get("findings", "")

        task.status = new_status
        if findings:
            task.findings = findings

        logger.info(f"Task [{task_id}] '{task.title}' → {new_status}")

        summary = f"Task [{task_id}] updated to '{new_status}'.\n\n"
        summary += plan.summary()

        if plan.is_complete:
            summary += "\n\nAll sub-tasks completed! You can now synthesize your final answer."

        return ToolResult(data=summary)

    def _check_plan(self, loop_state) -> ToolResult:
        """Return current plan status."""
        plan = loop_state.research_plan
        if plan is None:
            return ToolResult(data="No research plan exists yet.")

        summary = "Current research plan:\n\n"
        summary += plan.summary()

        if plan.is_complete:
            summary += "\n\nAll sub-tasks completed! Ready to synthesize final answer."
        else:
            pending = [t for t in plan.tasks if t.status != "completed"]
            summary += f"\n\n{len(pending)} sub-task(s) remaining."

        return ToolResult(data=summary)
