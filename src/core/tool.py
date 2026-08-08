"""
Tool base class and registry for the CLI research agent.

Tools are synchronous. Each tool contributes a prompt section and exposes an
OpenAI-compatible JSON schema for function calling.
"""

from __future__ import annotations

import hashlib
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

from src.core.types import ToolResult, ValidationResult

logger = logging.getLogger(__name__)
CACHE_DIR = Path("./cache")


@dataclass
class ToolUseContext:
    session_id: str = ""
    turn_count: int = 0
    cache_dir: Path = field(default_factory=lambda: CACHE_DIR)
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)


class Tool(ABC):
    name: str = ""
    description: str = ""
    input_schema: dict
    max_result_size_chars: int = 50000

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if "input_schema" not in cls.__dict__:
            cls.input_schema = {}

    @abstractmethod
    def call(self, args: dict, context: ToolUseContext) -> ToolResult:
        """Execute the tool synchronously."""
        ...

    def prompt(self) -> str:
        return ""

    def validate_input(self, args: dict) -> ValidationResult:
        return ValidationResult(valid=True)

    def to_api_schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.prompt(),
                "parameters": self.input_schema,
            },
        }

    def _maybe_truncate(
        self,
        data: str,
        url: str,
        context: ToolUseContext,
    ) -> tuple[str, bool, str | None]:
        max_chars = int(self.max_result_size_chars or 0)
        if max_chars <= 0 or len(data) <= max_chars:
            return data, False, None

        url_hash = hashlib.sha256(url.encode()).hexdigest()[:16]
        cached_path = context.cache_dir / f"{self.name}_{url_hash}.md"
        cached_path.write_text(data, encoding="utf-8")
        preview = data[:max_chars]
        preview += f"\n\n---\n[Content truncated. Full content saved to: {cached_path}]"
        logger.info("Tool %s cached %s chars to %s", self.name, len(data), cached_path)
        return preview, True, str(cached_path)


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            logger.warning("Tool %r already registered, overwriting", tool.name)
        self._tools[tool.name] = tool
        logger.info("Registered tool: %s", tool.name)

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def all_tools(self) -> list[Tool]:
        return list(self._tools.values())

    def get_api_schemas(self) -> list[dict]:
        return [tool.to_api_schema() for tool in self._tools.values()]


def build_default_registry(config: dict | None = None) -> ToolRegistry:
    from src.tools.grep_search import GrepSearchTool
    from src.tools.research_plan import ResearchPlanTool

    cfg = config or {}
    registry = ToolRegistry()
    registry.register(GrepSearchTool(
        default_max_matches=cfg.get("grep_search_default_max_matches", 50),
        hard_max_matches=cfg.get("grep_search_hard_max_matches", 200),
        timeout_seconds=cfg.get("grep_search_timeout_seconds", 10),
        max_result_size_chars=cfg.get("grep_search_max_result_size_chars", 20000),
        max_unique_paper_ids=cfg.get("grep_search_max_unique_paper_ids", 20),
        too_broad_full_abstract_top_k=cfg.get("grep_search_too_broad_full_abstract_top_k", 5),
        data_root=cfg.get("grep_search_data_root"),
        default_corpus_path=cfg.get("grep_search_default_corpus_path", "corpus.tsv"),
        restrict_to_default_corpus=cfg.get("grep_search_restrict_to_default_corpus", False),
        rerank_enabled=cfg.get("rerank_enabled", False),
        rerank_base_url=cfg.get("rerank_base_url", "http://localhost:8002"),
        rerank_timeout_seconds=cfg.get("rerank_timeout_seconds", 30),
        rerank_top_k=cfg.get("rerank_top_k", 100),
        rerank_abstract_chars=cfg.get("rerank_abstract_chars", 1500),
        rerank_include_snippet=cfg.get("rerank_include_snippet", False),
        reflect_footer_enabled=cfg.get("grep_search_reflect_footer_enabled", True),
        fulltext_snippet_n=cfg.get("grep_search_fulltext_snippet_n", 3),
        fulltext_snippet_enabled=cfg.get("grep_search_fulltext_snippet_enabled", True),
        fulltext_snippet_candidate_n=cfg.get("grep_search_fulltext_snippet_candidate_n", 4),
        fulltext_snippet_rerank_enabled=cfg.get("grep_search_fulltext_snippet_rerank_enabled", True),
        fulltext_snippet_rerank_threshold=cfg.get("grep_search_fulltext_snippet_rerank_threshold", 2),
        fulltext_snippet_rerank_timeout_seconds=cfg.get(
            "grep_search_fulltext_snippet_rerank_timeout_seconds",
            5.0,
        ),
        fulltext_context_words=cfg.get("grep_search_fulltext_context_words", 100),
    ))
    registry.register(ResearchPlanTool())
    return registry
