"""
Local grep search tool backed by ripgrep.

The tool is intentionally locked to the project data directory. It never
accepts an arbitrary root from the model, and every requested path is resolved
before execution to prevent path traversal or symlink escapes.
"""

from __future__ import annotations

import csv
import json
import logging
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from src.core.tool import Tool, ToolUseContext
from src.core.types import ToolResult, ValidationResult
from src.retrieval.rerank import RerankError, rerank_papers, rerank_texts

logger = logging.getLogger(__name__)


DEFAULT_GREP_ROOT = Path(__file__).resolve().parents[2] / "data"
TITLE_PREVIEW_CHARS = 300
ABSTRACT_PREVIEW_CHARS = 1200
TOO_BROAD_TITLE_PREVIEW_CHARS = 300
FULLTEXT_LOCAL_WINDOW_WORDS = 300


def _reflect_footer(kind: str) -> str:
      footers = {
          "normal": (
              "本次 pattern 已返回可用候选。请结合 paper_id、score、title、abstract 以及按需返回的 "
              "full-text snippet，判断这些论文是否满足用户 query。"
          ),
          "no_match": (
              "本次 pattern 没有召回任何论文。"
          ),
          "too_broad_rerank_ok": (
              "本次 pattern 召回范围过宽。下面只展示 rerank 后的少量候选，用于了解当前召回的大致方向；"
              "这些候选不代表完整结果集合。"
          ),
          "too_broad_suppressed": (
              "本次 pattern 召回范围过宽，且没有可靠的 rerank 候选可展示。"
          ),
          "too_broad_hard": (
              "本次 pattern 命中达到单次 grep 上限，结果被截断；请先收窄关键词后再检索。"
          ),
      }
      return "\n————\n（" + footers[kind] + "）"



@dataclass
class _GrepRecord:
    kind: str
    path: str
    line_number: int
    column: int | None
    text: str


class GrepSearchTool(Tool):
    name = "grep_search"
    description = (
        "在当前论文语料中执行本地全文检索，用于按关键词或正则表达式查找可能相关的论文记录。"
    )
    input_schema = {
        "type": "object",
        "properties": {
            "pattern": {
                "type": "string",
                "description": (
                    "要在当前论文语料中搜索的 ripgrep ERE 正则表达式；搜索时不区分大小写。"
                ),
            },
        },
        "required": ["pattern"],
    }

    def __init__(
        self,
        default_max_matches: int = 50,
        hard_max_matches: int = 200,
        timeout_seconds: int = 10,
        max_result_size_chars: int = 20000,
        max_unique_paper_ids: int = 20,
        too_broad_full_abstract_top_k: int = 5,
        data_root: str | Path | None = None,
        default_corpus_path: str = "corpus.tsv",
        restrict_to_default_corpus: bool = False,
        rerank_enabled: bool = False,
        rerank_base_url: str = "http://localhost:8002",
        rerank_timeout_seconds: float = 30.0,
        rerank_top_k: int = 100,
        rerank_abstract_chars: int = 1500,
        rerank_include_snippet: bool = False,
        reflect_footer_enabled: bool = True,
        fulltext_snippet_n: int = 3,
        fulltext_snippet_enabled: bool = True,
        fulltext_snippet_candidate_n: int = 4,
        fulltext_snippet_rerank_enabled: bool = True,
        fulltext_snippet_rerank_threshold: int = 2,
        fulltext_snippet_rerank_timeout_seconds: float = 5.0,
        fulltext_context_words: int = 100,
    ):
        root = Path(data_root) if data_root is not None else DEFAULT_GREP_ROOT
        self.allowed_root = root.resolve(strict=False)
        self.default_corpus_path = default_corpus_path
        self.restricted_path = (
            self._resolve_default_corpus_path(default_corpus_path)
            if restrict_to_default_corpus
            else None
        )
        self.max_matches = max(1, min(int(default_max_matches), int(hard_max_matches)))
        self.max_unique_paper_ids = max(1, int(max_unique_paper_ids))
        self.too_broad_full_abstract_top_k = max(0, int(too_broad_full_abstract_top_k))
        self.timeout_seconds = timeout_seconds
        self.max_result_size_chars = max_result_size_chars
        self.rerank_enabled = bool(rerank_enabled)
        self.rerank_base_url = rerank_base_url
        self.rerank_timeout_seconds = float(rerank_timeout_seconds)
        self.rerank_top_k = max(1, int(rerank_top_k))
        self.rerank_abstract_chars = max(0, int(rerank_abstract_chars))
        self.rerank_include_snippet = bool(rerank_include_snippet)
        self.reflect_footer_enabled = bool(reflect_footer_enabled)
        self.fulltext_snippet_n = max(0, int(fulltext_snippet_n))
        self.fulltext_snippet_enabled = bool(fulltext_snippet_enabled)
        self.fulltext_snippet_candidate_n = max(
            self.fulltext_snippet_n,
            int(fulltext_snippet_candidate_n),
        )
        self.fulltext_snippet_rerank_enabled = bool(fulltext_snippet_rerank_enabled)
        self.fulltext_snippet_rerank_threshold = max(0, int(fulltext_snippet_rerank_threshold))
        self.fulltext_snippet_rerank_timeout_seconds = max(
            0.1,
            float(fulltext_snippet_rerank_timeout_seconds),
        )
        self.fulltext_context_words = max(0, int(fulltext_context_words))
        self.description = (
            "在当前论文语料中执行本地全文检索，用于按关键词或正则表达式查找可能相关的论文记录。"
        )

    def prompt(self) -> str:
        return f"""
        一个基于 ripgrep 的本地论文语料搜索工具。
  用法：
  - 论文检索任务必须使用本工具，不要绕过工具直接执行系统命令里的 grep 或 rg。本工具已限制在当前本地论文语料范围内，并适配了权限、访问路径和返回格式。
  - 支持 ripgrep 正则语法，例如 `(transformer|attention)`、`domain\\s+adaptation`。
  - 只接受 `pattern` 参数；大小写不敏感，只返回命中的 TSV 行。单次最多收集 `{self.max_matches}` 个 match。
  - 用它搜索论文 title、abstract 和已物化 full_text 中的关键词、短语、缩写、方法名、任务名、数据集名或 benchmark 名称。
  - 对开放式论文检索任务，可以多轮调用本工具，从不同关键词、同义词、缩写/全称和相关概念角度搜索。
  - pattern 使用 ripgrep 语法；字面量大括号需要转义，例如 `interface\\{{\\}}`。
  - 不要把关键词命中直接当作最终相关证据。title/abstract 用于判断论文的主题方向，full-text snippet 用于核验方法、模块和实验条件等细粒度约束。
  - 如果结果达到单次 match 上限，工具会直接提示 too broad，要求收窄 pattern。

  本工具的检索改造：
  - 本工具不是直接暴露系统 grep，而是在受限论文语料路径内运行 ripgrep。
  - 工具会解析命中的 TSV 行，提取 paper_id，并统计本次 pattern 召回了多少不同论文。
  - 如果召回范围正常，工具会返回可用的论文候选行，供你根据 title 和 abstract 判断相关性。
  - 如果 unique paper id 超过阈值但没有达到 match 上限，工具先按 title+abstract 对论文 rerank，再只展示前若干候选。

  rerank 机制：
  - 当 unique paper id 超过阈值时，如果 rerank 可用，工具会把召回候选交给 rerank 服务重新排序。
  - rerank 会根据当前用户 query，对召回论文的 title 和 abstract 做相关性排序。
  - 工具只展示 rerank 后的少量 top K 候选作为预览。
  - 最终展示候选会从 full_text 中抽取 pattern 命中的局部 snippet；snippet 候选较多时会批量 rerank 后选择最高分片段。
  - rerank top K 只是过宽召回下的预览结果，不代表完整结果集合，也不能直接当作最终答案。
  - 最终结果必须由本地 title、abstract 或与查询直接相关的 full-text snippet 共同支持；不要依据模型记忆补充未观察到的证据。
"""

    def validate_input(self, args: dict) -> ValidationResult:
        if not isinstance(args, dict):
            return ValidationResult(valid=False, message="tool input must be an object")
        pattern = args.get("pattern", "")
        if not isinstance(pattern, str) or not pattern.strip():
            return ValidationResult(valid=False, message="pattern must be a non-empty string")
        if "\x00" in pattern:
            return ValidationResult(valid=False, message="pattern cannot contain NUL bytes")
        if len(pattern) > 500:
            return ValidationResult(valid=False, message="pattern is too long (max 500 chars)")

        return ValidationResult(valid=True)

    def call(self, args: dict, context: ToolUseContext) -> ToolResult:
        rg_binary = shutil.which("rg")
        if not rg_binary:
            return ToolResult(
                data=(
                    "ripgrep is required for grep_search but the `rg` binary was "
                    "not found on PATH. Install ripgrep and restart PaperClaw."
                ),
                is_error=True,
            )

        pattern = args["pattern"]
        search_path = self.restricted_path or self._resolve_default_corpus_path(self.default_corpus_path)
        if not search_path.exists():
            return ToolResult(
                data=f"grep_search corpus path not found: {self._display_path(search_path)}",
                is_error=True,
            )

        cmd = self._build_command(
            rg_binary=rg_binary,
            pattern=pattern,
            search_path=search_path,
            max_matches=self.max_matches,
        )

        try:
            completed = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=float(self.timeout_seconds),
                check=False,
            )
            stdout_text = completed.stdout.decode("utf-8", errors="replace")
            stderr_text = completed.stderr.decode("utf-8", errors="replace").strip()
            proc_returncode = completed.returncode
        except subprocess.TimeoutExpired:
            return ToolResult(
                data=(
                    f"grep_search timed out after {self.timeout_seconds}s while "
                    f"searching {self._display_path(search_path)}."
                ),
                is_error=True,
            )
        except OSError as exc:
            return ToolResult(data=f"Failed to start ripgrep: {exc}", is_error=True)

        if proc_returncode == 2:
            return ToolResult(
                data=(
                    "ripgrep failed. If this is a regex error, revise `pattern` "
                    f"using ripgrep ERE syntax. Details: {stderr_text or 'unknown ripgrep error'}"
                ),
                is_error=True,
            )

        records, match_count = self._parse_json_output(stdout_text)
        trace_metadata = self._build_trace_metadata(
            pattern=pattern,
            search_path=search_path,
            records=records,
            match_count=match_count,
            max_matches=self.max_matches,
        )
        if proc_returncode == 1 or match_count == 0:
            suffix = f" ripgrep stderr: {stderr_text}" if stderr_text else ""
            return ToolResult(
                data=f"No matches found.{suffix}" + self._reflect_footer("no_match"),
                is_error=False,
                metadata={"grep_trace": trace_metadata},
            )

        unique_paper_ids = trace_metadata["unique_paper_ids"]
        hard_too_broad = bool(trace_metadata["stopped_by_max"])
        too_broad = len(unique_paper_ids) > self.max_unique_paper_ids
        formatted, result_metadata = self._format_results(
            pattern=pattern,
            records=records,
            match_count=match_count,
            max_matches=self.max_matches,
            too_broad=too_broad,
            hard_too_broad=hard_too_broad,
            stderr_text=stderr_text,
            context=context,
        )
        trace_metadata.update(result_metadata)
        formatted, truncated, cached_path = self._maybe_truncate(
            formatted,
            f"{search_path}:{pattern}",
            context,
        )

        return ToolResult(
            data=formatted,
            truncated=truncated,
            cached_path=cached_path,
            metadata={"grep_trace": trace_metadata},
        )

    def _build_command(
        self,
        rg_binary: str,
        pattern: str,
        search_path: Path,
        max_matches: int,
    ) -> list[str]:
        cmd = [
            rg_binary,
            "--json",
            "--line-number",
            "--column",
            "--color",
            "never",
            "--no-messages",
            "--max-count",
            str(max_matches),
            "--ignore-case",
        ]

        cmd.extend(["--", pattern, str(search_path)])
        return cmd

    def _resolve_default_corpus_path(self, raw_path: str) -> Path:
        requested = Path(raw_path)
        candidate = requested if requested.is_absolute() else self.allowed_root / requested
        resolved = candidate.resolve(strict=False)
        if not self._is_within_allowed_root(resolved):
            raise ValueError(
                f"default corpus path must stay inside {self.allowed_root}; received {raw_path!r}"
            )
        return resolved

    def _is_within_allowed_root(self, path: Path) -> bool:
        return path == self.allowed_root or self.allowed_root in path.parents

    def _parse_json_output(
        self,
        stdout_text: str,
    ) -> tuple[list[_GrepRecord], int]:
        records: list[_GrepRecord] = []
        match_count = 0

        for raw_line in stdout_text.splitlines():
            try:
                event = json.loads(raw_line)
            except json.JSONDecodeError:
                logger.debug("Ignoring malformed ripgrep JSON line: %r", raw_line[:200])
                continue

            event_type = event.get("type")
            if event_type == "match":
                kind = "match"
                match_count += 1
            else:
                continue

            data = event.get("data", {})
            path_text = data.get("path", {}).get("text", "")
            line_text = data.get("lines", {}).get("text", "").rstrip("\n\r")
            line_number = data.get("line_number") or 0
            submatches = data.get("submatches") or []
            column = None
            if submatches and isinstance(submatches[0], dict):
                start = submatches[0].get("start")
                if isinstance(start, int):
                    column = start + 1

            records.append(
                _GrepRecord(
                    kind=kind,
                    path=self._display_path(Path(path_text).resolve(strict=False)),
                    line_number=int(line_number),
                    column=column,
                    text=line_text,
                )
            )

        return records, match_count

    def _format_results(
        self,
        pattern: str,
        records: list[_GrepRecord],
        match_count: int,
        max_matches: int,
        too_broad: bool,
        hard_too_broad: bool,
        stderr_text: str,
        context: ToolUseContext,
    ) -> tuple[str, dict]:
        header = [
            "## grep_search results",
            f"Matches shown: {match_count}",
        ]
        if stderr_text:
            header.append(f"ripgrep stderr: `{stderr_text}`")

        papers = self._extract_paper_rows(records, pattern=pattern)

        if hard_too_broad:
            body = [
                "",
                (
                    f"这条 pattern 已达到单次 grep match 上限 {max_matches}，"
                    "结果被截断，无法可靠排序或展示候选。"
                ),
                "请添加更具体关键词、短语或共现约束后重新检索。",
            ]
            return (
                "\n".join(header + body)
                + self._reflect_footer("too_broad_hard")
            ), {
                "too_broad": True,
                "hard_too_broad": True,
                "too_broad_reason": "max_matches",
                "too_broad_threshold": max_matches,
                "rerank_attempted": False,
                "rerank_succeeded": False,
                "rerank_error": "",
                "rerank_top_ids": [],
                **self._empty_snippet_metadata(),
                "candidate_summaries": [],
            }

        if too_broad:
            ranked_papers, rerank_metadata = self._rank_too_broad_papers(
                pattern=pattern,
                papers=papers,
                context=context,
            )
            shown = ranked_papers[:self.too_broad_full_abstract_top_k] if rerank_metadata.get("rerank_succeeded") else []
            snippet_metadata = (
                self._select_fulltext_snippets(
                    pattern=pattern,
                    papers=shown,
                    context=context,
                )
                if shown
                else self._empty_snippet_metadata()
            )
            body = [
                "",
                (
                    f"这条 pattern 命中了 {len(papers)} 篇 unique paper id，超过当前阈值 "
                    f"{self.max_unique_paper_ids}（较宽）。"
                ),
                self._too_broad_rerank_message(
                    shown_count=len(shown),
                    rerank_metadata=rerank_metadata,
                ),
                "",
            ]
            for idx, paper in enumerate(shown, 1):
                body.extend(self._format_paper_row(
                    idx,
                    paper,
                    abstract_max_chars=ABSTRACT_PREVIEW_CHARS,
                    title_max_chars=TOO_BROAD_TITLE_PREVIEW_CHARS,
                    include_score=False,
                ))
            footer_kind = (
                "too_broad_rerank_ok"
                if rerank_metadata.get("rerank_succeeded")
                else "too_broad_suppressed"
            )
            return (
                "\n".join(header + body)
                + self._reflect_footer(footer_kind)
            ), {
                **rerank_metadata,
                **snippet_metadata,
                "candidate_summaries": self._candidate_summaries(shown),
            }

        snippet_metadata = self._select_fulltext_snippets(
            pattern=pattern,
            papers=papers,
            context=context,
        )
        body = []
        for idx, paper in enumerate(papers, 1):
            body.extend(self._format_paper_row(
                idx,
                paper,
                abstract_max_chars=ABSTRACT_PREVIEW_CHARS,
            ))

        return (
            "\n".join(header + [""] + body)
            + self._reflect_footer("normal")
        ), {
            "too_broad": False,
            "hard_too_broad": False,
            "too_broad_threshold": self.max_unique_paper_ids,
            **snippet_metadata,
            "candidate_summaries": self._candidate_summaries(papers),
        }

    def _reflect_footer(self, kind: str) -> str:
        if not self.reflect_footer_enabled:
            return ""
        return _reflect_footer(kind)

    def _rank_too_broad_papers(
        self,
        *,
        pattern: str,
        papers: list[dict[str, str]],
        context: ToolUseContext,
    ) -> tuple[list[dict[str, str]], dict]:
        metadata = {
            "too_broad": True,
            "too_broad_threshold": self.max_unique_paper_ids,
            "too_broad_full_abstract_top_k": self.too_broad_full_abstract_top_k,
            "rerank_attempted": False,
            "rerank_succeeded": False,
            "rerank_error": "",
            "rerank_top_ids": [],
            "rerank_include_snippet": False,
        }
        if (
            not self.rerank_enabled
            or len(papers) <= 1
            or self.too_broad_full_abstract_top_k <= 0
        ):
            return papers, metadata

        query = str(context.extra.get("research_query") or pattern).strip()
        candidates = papers
        metadata["rerank_attempted"] = True
        try:
            reranked = rerank_papers(
                query=query,
                papers=candidates,
                base_url=self.rerank_base_url,
                timeout_seconds=self.rerank_timeout_seconds,
                top_k=len(candidates),
                abstract_chars=self.rerank_abstract_chars,
                include_snippet=False,
            )
        except RerankError as exc:
            logger.warning("grep_search rerank failed; suppressing broad candidates: %s", exc)
            metadata["rerank_error"] = self._truncate_line(str(exc), max_chars=500)
            return papers, metadata

        if not reranked:
            metadata["rerank_error"] = "rerank returned no ranked papers"
            return papers, metadata

        ranked_ids = {paper["paper_id"] for paper in reranked if paper.get("paper_id")}
        ranked = reranked + [paper for paper in papers if paper.get("paper_id") not in ranked_ids]
        metadata["rerank_succeeded"] = True
        metadata["rerank_top_ids"] = [
            paper["paper_id"]
            for paper in reranked[:self.too_broad_full_abstract_top_k]
            if paper.get("paper_id")
        ]
        return ranked, metadata

    def _too_broad_rerank_message(
        self,
        *,
        shown_count: int,
        rerank_metadata: dict,
    ) -> str:
        if rerank_metadata.get("rerank_succeeded"):
            prefix = "已按原始问题对候选 rerank。"
            return (
                f"{prefix}下面只展示前 {shown_count} 篇的 id + 标题 + 摘要，"
                "并按需附上正文命中片段；其余候选不返回。"
            )
        elif rerank_metadata.get("rerank_attempted"):
            prefix = "rerank 失败。"
        else:
            prefix = "未启用 rerank。"
        return (
            f"{prefix}本次 pattern 太宽，且没有可靠排序依据；不返回任何 paper id、标题或摘要。"
            "请加更具体关键词或局部共现约束，把 pattern 收窄到阈值以内。"
        )

    def _last_match_line(self, records: list[_GrepRecord]) -> int | None:
        for record in reversed(records):
            if record.kind == "match":
                return record.line_number
        return None

    def _build_trace_metadata(
        self,
        pattern: str,
        search_path: Path,
        records: list[_GrepRecord],
        match_count: int,
        max_matches: int,
    ) -> dict:
        last_line = self._last_match_line(records)
        stopped_by_max = bool(last_line is not None and match_count >= max_matches)
        return {
            "pattern": pattern,
            "path": self._display_path(search_path),
            "matches_shown": match_count,
            "last_line": last_line,
            "stopped_by_max": stopped_by_max,
            "exhausted": not stopped_by_max,
            "unique_paper_ids": self._extract_unique_paper_ids(records),
            "max_matches": max_matches,
            "regex": True,
            "case_sensitive": False,
            "context_lines": 0,
        }

    def _extract_unique_paper_ids(self, records: list[_GrepRecord]) -> list[str]:
        ids: set[str] = set()
        for record in records:
            paper_id = self._parse_paper_row(record.text)["paper_id"]
            if paper_id:
                ids.add(paper_id)
        return sorted(ids, key=lambda value: (0, int(value)) if value.isdigit() else (1, value))

    def _extract_paper_rows(self, records: list[_GrepRecord], *, pattern: str) -> list[dict[str, str]]:
        papers: list[dict[str, str]] = []
        by_id: dict[str, dict[str, str]] = {}
        for record in records:
            paper = self._parse_paper_row(record.text)
            paper_id = paper["paper_id"]
            if not paper_id:
                continue
            existing = by_id.get(paper_id)
            if existing:
                self._merge_paper_row(existing, paper)
                continue
            by_id[paper_id] = paper
            papers.append(paper)
        return papers

    def _merge_paper_row(self, existing: dict[str, str], incoming: dict[str, str]) -> None:
        for key in ("score", "title", "abstract"):
            if not existing.get(key) and incoming.get(key):
                existing[key] = incoming[key]
        if not existing.get("full_text") and incoming.get("full_text"):
            existing["full_text"] = incoming["full_text"]
        if not existing.get("snippet") and incoming.get("snippet"):
            existing["snippet"] = incoming["snippet"]

    def _empty_snippet_metadata(self) -> dict:
        return {
            "snippet_enabled": self.fulltext_snippet_enabled,
            "snippet_rerank_attempted": False,
            "snippet_rerank_succeeded": False,
            "snippet_rerank_error": "",
            "snippet_candidate_count": 0,
            "snippet_rerank_text_count": 0,
            "snippet_selected_count": 0,
        }

    def _select_fulltext_snippets(
        self,
        *,
        pattern: str,
        papers: list[dict[str, str]],
        context: ToolUseContext,
    ) -> dict:
        metadata = self._empty_snippet_metadata()
        if (
            not self.fulltext_snippet_enabled
            or self.fulltext_snippet_n <= 0
            or not papers
        ):
            return metadata

        query = str(context.extra.get("research_query") or pattern).strip()
        fallback_by_paper: dict[int, list[str]] = {}
        rerank_refs: list[tuple[dict[str, str], str]] = []
        rerank_texts_payload: list[str] = []

        for paper in papers:
            snippets = self._collect_snippets(pattern, paper.get("full_text", ""))
            metadata["snippet_candidate_count"] += len(snippets)
            if not snippets:
                continue
            fallback_by_paper[id(paper)] = snippets[:self.fulltext_snippet_n]
            if (
                self.rerank_enabled
                and self.fulltext_snippet_rerank_enabled
                and query
                and len(snippets) > self.fulltext_snippet_rerank_threshold
            ):
                for snippet in snippets:
                    rerank_refs.append((paper, snippet))
                    rerank_texts_payload.append(snippet)

        if rerank_texts_payload:
            metadata["snippet_rerank_attempted"] = True
            metadata["snippet_rerank_text_count"] = len(rerank_texts_payload)
            try:
                ranked = rerank_texts(
                    query=query,
                    texts=rerank_texts_payload,
                    base_url=self.rerank_base_url,
                    timeout_seconds=self.fulltext_snippet_rerank_timeout_seconds,
                    top_k=len(rerank_texts_payload),
                )
            except RerankError as exc:
                logger.warning("grep_search snippet rerank failed; falling back to first snippets: %s", exc)
                metadata["snippet_rerank_error"] = self._truncate_line(str(exc), max_chars=500)
            else:
                selected_by_paper: dict[int, list[str]] = {}
                for ref in ranked:
                    if ref.index < 0 or ref.index >= len(rerank_refs):
                        continue
                    paper, snippet = rerank_refs[ref.index]
                    selected = selected_by_paper.setdefault(id(paper), [])
                    if len(selected) < self.fulltext_snippet_n:
                        selected.append(snippet)
                for paper in papers:
                    selected = selected_by_paper.get(id(paper))
                    if selected:
                        paper["snippet"] = self._format_snippet_text(selected)
                metadata["snippet_rerank_succeeded"] = True

        for paper in papers:
            if paper.get("snippet"):
                continue
            fallback = fallback_by_paper.get(id(paper))
            if fallback:
                paper["snippet"] = self._format_snippet_text(fallback)

        metadata["snippet_selected_count"] = sum(1 for paper in papers if paper.get("snippet"))
        return metadata

    def _candidate_summaries(self, papers: list[dict[str, str]]) -> list[dict[str, str]]:
        summaries: list[dict[str, str]] = []
        for paper in papers:
            paper_id = str(paper.get("paper_id") or "").strip()
            if not paper_id:
                continue
            summaries.append({
                "paper_id": paper_id,
                "title": str(paper.get("title") or "").strip(),
            })
        return summaries

    def _parse_paper_row(self, row_text: str) -> dict[str, str]:
        empty = {
            "paper_id": "",
            "score": "",
            "title": "",
            "abstract": "",
            "full_text": "",
        }
        try:
            cells = next(csv.reader([row_text], delimiter="\t"))
        except csv.Error:
            cells = row_text.split("\t")
        if len(cells) < 3:
            return empty

        paper_id = cells[0].strip()
        if not paper_id or paper_id.lower() == "paper_id":
            return empty

        # Runtime sidecars use:
        #   paper_id, score, title, abstract[, full_text]
        # The base corpus intentionally remains usable without the sidecar:
        #   paper_id, title, abstract[, full_text]
        # Detect the schema from the score column instead of requiring callers
        # to rewrite their source corpus.
        if len(cells) >= 4 and self._looks_like_score(cells[1].strip()):
            score = cells[1].strip()
            title = cells[2].strip()
            abstract = cells[3].strip()
            full_text = cells[4].strip() if len(cells) >= 5 else ""
        else:
            score = ""
            title = cells[1].strip()
            abstract = cells[2].strip()
            full_text = cells[3].strip() if len(cells) >= 4 else ""

        return {
            "paper_id": paper_id,
            "score": score,
            "title": title,
            "abstract": abstract,
            "full_text": full_text,
        }

    def _format_paper_row(
        self,
        idx: int,
        paper: dict[str, str],
        *,
        abstract_max_chars: int,
        title_max_chars: int = TITLE_PREVIEW_CHARS,
        include_abstract: bool = True,
        include_score: bool = True,
    ) -> list[str]:
        score = paper["score"] or "-"
        title = self._truncate_line(paper["title"] or "-", max_chars=title_max_chars)
        first_line = (
            f"{idx}. paper_id={paper['paper_id']} score={score}"
            if include_score
            else f"{idx}. paper_id={paper['paper_id']}"
        )
        lines = [
            first_line,
            f"   title: {title}",
        ]
        if include_abstract:
            abstract = self._truncate_line(
                paper["abstract"] or "-",
                max_chars=abstract_max_chars,
            )
            lines.append(f"   abstract: {abstract}")
        if paper.get("snippet"):
            snippet = paper["snippet"]
            if "\n" in snippet:
                lines.append("   snippet:")
                lines.extend(snippet.splitlines())
            else:
                lines.append(f"   snippet: {snippet}")
        return lines

    def _collect_snippets(self, pattern: str, full_text: str) -> list[str]:
        if (
            not full_text
            or not self.fulltext_snippet_enabled
            or self.fulltext_snippet_n <= 0
            or self.fulltext_snippet_candidate_n <= 0
        ):
            return []
        try:
            regex = re.compile(pattern, flags=re.IGNORECASE)
        except re.error:
            return []

        snippets: list[str] = []
        seen: set[str] = set()
        for start, end in self._iter_local_fulltext_matches(regex, full_text):
            snippet = self._snippet_around_match(full_text, start, end)
            if snippet and snippet not in seen:
                seen.add(snippet)
                snippets.append(snippet)
            if len(snippets) >= self.fulltext_snippet_candidate_n:
                break
        return snippets

    def _format_snippet_text(self, snippets: list[str]) -> str:
        selected = [snippet for snippet in snippets if snippet][:self.fulltext_snippet_n]
        if not selected:
            return ""
        if len(selected) == 1:
            return selected[0]
        return "\n".join(f"      {idx}) {snippet}" for idx, snippet in enumerate(selected, 1))

    def _build_snippet_text(self, pattern: str, full_text: str) -> str:
        snippets = self._collect_snippets(pattern, full_text)
        if not snippets:
            return ""
        return self._format_snippet_text(snippets)

    def _iter_local_fulltext_matches(self, regex: re.Pattern[str], text: str):
        tokens = list(re.finditer(r"\S+", text))
        if not tokens:
            return

        window_words = max(FULLTEXT_LOCAL_WINDOW_WORDS, self.fulltext_context_words * 2 + 1)
        stride_words = max(1, window_words // 2)
        seen: set[tuple[int, int]] = set()
        token_idx = 0
        while token_idx < len(tokens):
            window_end_idx = min(len(tokens), token_idx + window_words)
            start_char = tokens[token_idx].start()
            end_char = tokens[window_end_idx - 1].end()
            window_text = text[start_char:end_char]
            for match in regex.finditer(window_text):
                span = (start_char + match.start(), start_char + match.end())
                if span in seen:
                    continue
                seen.add(span)
                yield span
            if window_end_idx >= len(tokens):
                break
            token_idx += stride_words

    def _snippet_around_match(self, text: str, start: int, end: int) -> str:
        tokens = list(re.finditer(r"\S+", text))
        if not tokens:
            return ""

        start_token = 0
        end_token = len(tokens) - 1
        for idx, token in enumerate(tokens):
            if token.end() > start:
                start_token = idx
                break
        for idx in range(start_token, len(tokens)):
            if tokens[idx].start() >= end:
                end_token = max(start_token, idx - 1)
                break

        left = max(0, start_token - self.fulltext_context_words)
        right = min(len(tokens), end_token + self.fulltext_context_words + 1)
        prefix = "... " if left > 0 else ""
        suffix = " ..." if right < len(tokens) else ""
        return prefix + " ".join(token.group(0) for token in tokens[left:right]) + suffix

    def _looks_like_score(self, value: str) -> bool:
        try:
            float(value)
            return True
        except (TypeError, ValueError):
            return False

    def _display_path(self, path: Path) -> str:
        try:
            return str(path.relative_to(self.allowed_root))
        except ValueError:
            return str(path)

    def _truncate_line(self, text: str, max_chars: int = 800) -> str:
        if len(text) <= max_chars:
            return text
        return text[:max_chars] + " ... [line truncated]"
