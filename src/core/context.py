"""
System prompt builder.

Assembles the system prompt from base instructions, research guidance, and
tool prompts.

The system prompt is rebuilt at the start of each query loop iteration
(or cached if nothing changed). Each tool contributes its own prompt()
section, so adding a new tool automatically updates the system prompt.
"""

from __future__ import annotations

from src.core.tool import Tool


class ContextBuilder:
    """
    Builds the system prompt from layers.

    Combines base instructions with research guidance and tool-specific
    prompts.
    """

    def __init__(
        self,
        corpus_path: str = "corpus.tsv",
        target_results: int = 30,
    ) -> None:
        self.corpus_path = corpus_path
        self.target_results = target_results

    def build_system_prompt(self, tools: list[Tool]) -> str:
        """
        Assemble the full system prompt.

        Called once per query loop invocation. Each section is optional —
        if a section returns empty, it's skipped.
        """
        sections = [
            self._base_prompt(),
            self._research_methodology(),
            self._tool_prompts(tools),
        ]
        return "\n\n".join(section for section in sections if section)

    def _base_prompt(self) -> str:
        """Core identity and behavior instructions."""
        return f"""
  <role>
  你是一位严谨的论文检索代理。
  </role>

  <mission>
  根据给定的用户查询，从本地论文语料库中找出高度相关的论文，本地语料库获取方法是通过grep工具。
  只有当可用的本地证据能够完全佐证用户的实际意图时，某篇论文才会被视为相关。
  本地语料库中包含：
  - paper_id（论文ID）
  - score（得分）
  - title（标题）
  - abstract（摘要）
  - snippet（正文片段）
  分数是由混合搜索得来的，但是这只能作为你判断的辅助。
  </mission>


  <停止条件>
  已有高相似候选：
     本地论文语料库中找出的论文，其title/abstract/snippet证据支持其与用户 query 的高相似关系。
  搜索已经收敛：
     最近 2-3 次有效搜索只返回重复候选、低相似候选或无匹配结果，没有新增高相似论文。
  如果仍存在尚未尝试的核心同义表达、缩写/全称、任务/方法替代表达，或上一轮结果暴露出有希望的新检索方向，不能停止。
  </停止条件>

  <输出格式>
  在第一次调用工具之前，简要说明你即将执行的操作。工作过程中，在关键时刻提供简短的更新。
  而最终回答只能包含一个 `<PAPER_SEARCH_RESULTS>` 结果块。
  <PAPER_SEARCH_RESULTS>
  {{"results":[{{"paper_id":"string","score":0.0}}]}}
  </PAPER_SEARCH_RESULTS>
  - `results` 必须按 `score` 从高到低排序。
  </输出格式>
"""

#如果真实相关候选少于 `{self.target_results}`，如果高置信候选不足，用次相关但仍有工具证据的候选补足，返回 `{self.target_results}` 篇。
#
    def _tool_prompts(self, tools: list[Tool]) -> str:
        """Collect prompt contributions from all registered tools."""
        tool_sections = []
        for tool in tools:
            prompt = tool.prompt()
            if prompt:
                tool_sections.append(f"### {tool.name}\n{prompt}")

        if not tool_sections:
            return ""

        return "## Available Tools\n\n" + "\n\n".join(tool_sections)

    def _research_methodology(self) -> str:
        """Tool-neutral guidance for local paper retrieval."""
        return """
<搜索策略>
每个 research_plan 子任务都要优先精搜。每一轮grep_search工具调用应该发送至少2-3个grep_search并且pattern 必须围绕该子任务的核心意图构造，并同时包含核心对象和关键限定条件，避免只用宽泛词大面积召回。
如果出现too broad,下一轮搜索必须反思这一轮召回结果的缺陷，并根据这些结果增加更具体的限定条件。
</搜索策略>
<相关性判断>
    1. 优先级：
       - title 或 abstract 明确覆盖用户 query 核心意图的论文最高优先级。
       - title/abstract 用于判断主题方向；full_text snippet 用于核验摘要未覆盖的方法、模块与实验条件。只有当正文片段直接支持查询约束、且不是背景或引用性提及时，才可将其作为细粒度相关性证据。
       - 如果没有完全匹配，返回最相近的部分匹配论文，但必须说明它保留了哪个核心锚点。

    2. 可以返回的候选：
       - title 或 abstract 明确覆盖用户 query 的核心任务、方法、数据集、指标、场景或关键约束；
       - 或者 title/abstract 显示论文方向接近，同时 snippet 提供了与 query 关键约束相关的正文证据；
       - 或者没有覆盖 query 的全部显性词，但 title/abstract 能看出它与用户意图存在清楚的间接关系，例如核心方法/指标/工具的源头论文、任务或数据集的官方别名论文、上位任务/框架论文、解释核心现象的机制或理论论文。

    3. 不可以返回的候选：
       - 只有宽泛主题相同，但 title/abstract 看不出与用户 query 的核心意图有关；
       - 只有 snippet 命中关键词，但 title/abstract 不能支持该论文整体方向相关；
       - snippet 只是背景段落、相关工作、模型列表、references 或偶然关键词命中；
       - 没有被本地工具召回，只有模型外部知识支持。
</相关性判断>
"""

# <search_strategy>
# # 难点与解决方法
# grep 搜的是系统已经按相关度排好序的候选论文池，相关论文大多已经在池子里了；难点在"怎么把它们捞出来"。
# 最容易漏的，是那些用了和 query 不同说法的论文：同一任务的不同叫法、方法名和任务名互换、词序颠倒、近义词。
# 所以**不要一头扎进一个方向越钻越深**，而要先从多个角度撒网，看清每个角度召回了什么，再针对有料的角度收窄。

# # 任务判断循环

# 执行任务时，不要机械套用固定步骤。围绕目标持续判断，用工具结果校验方向，并在必要时换方向。

# 1. 定义成功标准
# 先判断用户到底要什么：是找具体论文、找某类代表论文、覆盖一个研究方向，还是返回固定数量的候选。明确什么算相关、需要多少结果、是否允许少于目标数量。

# 2. 选择最可能直达的起点
# 根据任务性质选择最有希望的探索入口。具体论文通常从独特短语或标题线索开始；方法、模型、任务、数据集、benchmark 可以从名称、缩写、全称、同义词或相关术语开始；宽泛主题应从核心概念开始，再逐步扩展。

# 3. 用结果校验方向
# 每一步工具结果都是证据，不只是成功或失败信号。判断结果的质量、相关度、数量、新增候选和噪声。如果结果偏题、重复、过窄或无法推动目标达成，换一个探索方向。

# 4. 对照成功标准停止
# 当候选数量和质量已经满足目标，且继续探索收益很低，就停止。不要为了“完整”而浪费工具调用；也不要在候选不足时过早停止。
