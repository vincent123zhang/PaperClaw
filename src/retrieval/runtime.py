from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path

import httpx
import yaml

from src.core.context import ContextBuilder
from src.core.tool import build_default_registry
from src.hooks.engine import HookEngine
from src.hooks.outside_task_grep_limit_hook import OutsideTaskGrepLimitHook
from src.hooks.plan_completeness_hook import PlanCompletenessHook
from src.hooks.per_task_grep_limit_hook import PerTaskGrepRoundLimitHook
from src.llm.client import ModelConfig
from src.retrieval.vector_sidecar import (
    VectorSidecarConfig,
    VectorSidecarResult,
    generate_vector_sidecar_tsv,
)

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def trace(message: str) -> None:
    if message.startswith("rewrite "):
        print(f"[rewrite] {message.removeprefix('rewrite ')}", flush=True)
    else:
        print(f"[runtime] {message}", flush=True)


@dataclass(frozen=True)
class RuntimeSettings:
    model_config: ModelConfig
    data_root: Path
    cache_dir: Path
    corpus_path: str
    target_results: int
    max_results: int
    search_keyword_suggestions_prompt_enabled: bool
    rewrite_hints_context_enabled: bool
    hook_top_k: int
    max_turns: int
    max_search: int
    plan_enforcement_enabled: bool
    grep_search_max_rounds_per_plan_task: int
    grep_search_max_outside_plan_task: int
    grep_result_compaction_enabled: bool
    grep_result_compaction_candidate_limit: int
    vector_sidecar_runtime_enabled: bool
    vector_sidecar_embedding_url: str
    vector_sidecar_qdrant_url: str
    vector_sidecar_collection: str
    vector_sidecar_top_k: int
    vector_sidecar_bm25_top_k: int
    vector_sidecar_output_top_k: int
    vector_sidecar_rrf_k: int
    vector_sidecar_vector_weight: float
    vector_sidecar_qdrant_exact: bool
    vector_sidecar_dir: str
    vector_sidecar_abstract_chars: int
    vector_sidecar_include_full_text: bool
    vector_sidecar_full_text_corpus_path: str
    vector_sidecar_full_text_chars: int
    vector_sidecar_timeout_seconds: float
    vector_sidecar_fail_mode: str
    query_rewrite_provider: str
    query_rewrite_api_key: str
    query_rewrite_api_key_env: str
    query_rewrite_model: str
    query_rewrite_base_url: str
    grep_search_default_max_matches: int
    grep_search_hard_max_matches: int
    grep_search_max_unique_paper_ids: int
    grep_search_too_broad_full_abstract_top_k: int
    grep_search_timeout_seconds: int
    grep_search_max_result_size_chars: int
    grep_search_reflect_footer_enabled: bool
    grep_search_fulltext_snippet_n: int
    grep_search_fulltext_snippet_enabled: bool
    grep_search_fulltext_snippet_candidate_n: int
    grep_search_fulltext_snippet_rerank_enabled: bool
    grep_search_fulltext_snippet_rerank_threshold: int
    grep_search_fulltext_snippet_rerank_timeout_seconds: float
    grep_search_fulltext_context_words: int
    web_search_enabled: bool
    web_search_default_results: int
    web_search_max_results: int
    web_search_pre_plan_max_calls: int
    web_search_timeout_seconds: int
    web_search_max_result_size_chars: int
    web_search_provider: str
    web_search_api_key_env: str
    web_search_api_url: str
    web_search_minimax_api_key_env: str
    web_search_minimax_api_host: str
    rerank_enabled: bool
    rerank_active_profile: str
    rerank_base_url: str
    rerank_timeout_seconds: float
    rerank_top_k: int
    rerank_abstract_chars: int
    rerank_include_snippet: bool


def load_runtime_settings(settings_path: Path | None = None) -> RuntimeSettings:
    _load_dotenv(PROJECT_ROOT / ".env")
    path = settings_path or PROJECT_ROOT / "config" / "settings.yaml"
    data = _load_yaml(path)
    limits = data.get("limits", {})
    paper = data.get("paper_search", {})
    tools = data.get("tools", {})
    hooks = data.get("hooks", {})

    data_root = _resolve_project_path(tools.get("grep_search_data_root", "./data"))
    cache_dir = _resolve_project_path(tools.get("cache_dir", "./cache"))

    fail_mode = str(paper.get("vector_sidecar_fail_mode", "fallback")).lower().strip()
    if fail_mode not in {"fallback", "error"}:
        fail_mode = "fallback"

    max_results = max(1, int(paper.get("max_results", 100)))
    target_results = max(1, min(int(paper.get("target_results", 30)), max_results))
    rerank_profile_name, rerank_profile = _rerank_profile(paper)

    return RuntimeSettings(
        model_config=ModelConfig.from_settings(path),
        data_root=data_root,
        cache_dir=cache_dir,
        corpus_path=str(paper.get("corpus_path", "corpus.tsv")),
        target_results=target_results,
        max_results=max_results,
        search_keyword_suggestions_prompt_enabled=bool(
            paper.get("search_keyword_suggestions_prompt_enabled", False),
        ),
        rewrite_hints_context_enabled=bool(paper.get("rewrite_hints_context_enabled", True)),
        hook_top_k=max(1, min(int(hooks.get("top_k", target_results)), max_results)),
        max_turns=int(limits.get("max_turns", 20)),
        max_search=int(limits.get("max_search", 20)),
        plan_enforcement_enabled=bool(limits.get("plan_enforcement_enabled", True)),
        grep_search_max_rounds_per_plan_task=max(
            0,
            int(limits.get("grep_search_max_rounds_per_plan_task", 5)),
        ),
        grep_search_max_outside_plan_task=max(
            0,
            int(limits.get("grep_search_max_outside_plan_task", 5)),
        ),
        grep_result_compaction_enabled=bool(limits.get("grep_result_compaction_enabled", True)),
        grep_result_compaction_candidate_limit=max(
            0,
            int(limits.get("grep_result_compaction_candidate_limit", 0)),
        ),
        vector_sidecar_runtime_enabled=bool(paper.get("vector_sidecar_runtime_enabled", False)),
        vector_sidecar_embedding_url=str(paper.get("vector_sidecar_embedding_url", "http://127.0.0.1:8001/encode")),
        vector_sidecar_qdrant_url=str(paper.get("vector_sidecar_qdrant_url", "http://127.0.0.1:6333")),
        vector_sidecar_collection=str(paper.get("vector_sidecar_collection", "litsearch_papers_jina_1024")),
        vector_sidecar_top_k=max(1, int(paper.get("vector_sidecar_top_k", 2000))),
        vector_sidecar_bm25_top_k=max(1, int(paper.get("bm25_top_k", 2000))),
        vector_sidecar_output_top_k=max(1, int(paper.get("vector_sidecar_output_top_k", 1000))),
        vector_sidecar_rrf_k=max(1, int(paper.get("rrf_k", 60))),
        vector_sidecar_vector_weight=max(0.000001, float(paper.get("vector_weight", 2.0))),
        vector_sidecar_qdrant_exact=bool(paper.get("vector_sidecar_qdrant_exact", False)),
        vector_sidecar_dir=str(paper.get("vector_sidecar_dir", "vector_sidecar_runtime")),
        vector_sidecar_abstract_chars=max(0, int(paper.get("vector_sidecar_abstract_chars", 2000))),
        vector_sidecar_include_full_text=bool(paper.get("vector_sidecar_include_full_text", True)),
        vector_sidecar_full_text_corpus_path=str(paper.get("vector_sidecar_full_text_corpus_path", "")),
        vector_sidecar_full_text_chars=max(0, int(paper.get("vector_sidecar_full_text_chars", 0))),
        vector_sidecar_timeout_seconds=max(1.0, float(paper.get("vector_sidecar_timeout_seconds", 30.0))),
        vector_sidecar_fail_mode=fail_mode,
        query_rewrite_provider=_rewrite_provider(paper),
        query_rewrite_api_key_env=_rewrite_api_key_env(paper),
        query_rewrite_api_key=_env_first(*_rewrite_api_key_env_names(paper)),
        query_rewrite_model=(
            os.environ.get("PAPER_CLAW_REWRITE_MODEL")
            or str(paper.get("query_rewrite_model", "MiniMax-M2.7-highspeed"))
        ),
        query_rewrite_base_url=(
            os.environ.get("PAPER_CLAW_REWRITE_BASE_URL")
            or str(paper.get("query_rewrite_base_url", "https://api.minimaxi.com/anthropic"))
        ),
        grep_search_default_max_matches=int(tools.get("grep_search_default_max_matches", 50)),
        grep_search_hard_max_matches=int(tools.get("grep_search_hard_max_matches", 200)),
        grep_search_max_unique_paper_ids=int(tools.get("grep_search_max_unique_paper_ids", 20)),
        grep_search_too_broad_full_abstract_top_k=max(
            0,
            int(tools.get("grep_search_too_broad_full_abstract_top_k", 5)),
        ),
        grep_search_timeout_seconds=int(tools.get("grep_search_timeout_seconds", 10)),
        grep_search_max_result_size_chars=int(tools.get("grep_search_max_result_size_chars", 20000)),
        grep_search_reflect_footer_enabled=bool(tools.get("grep_search_reflect_footer_enabled", True)),
        grep_search_fulltext_snippet_n=max(0, int(tools.get("grep_search_fulltext_snippet_n", 3))),
        grep_search_fulltext_snippet_enabled=bool(
            tools.get("grep_search_fulltext_snippet_enabled", True),
        ),
        grep_search_fulltext_snippet_candidate_n=max(
            0,
            int(tools.get("grep_search_fulltext_snippet_candidate_n", 4)),
        ),
        grep_search_fulltext_snippet_rerank_enabled=bool(
            tools.get("grep_search_fulltext_snippet_rerank_enabled", True),
        ),
        grep_search_fulltext_snippet_rerank_threshold=max(
            0,
            int(tools.get("grep_search_fulltext_snippet_rerank_threshold", 2)),
        ),
        grep_search_fulltext_snippet_rerank_timeout_seconds=max(
            0.1,
            float(tools.get("grep_search_fulltext_snippet_rerank_timeout_seconds", 5.0)),
        ),
        grep_search_fulltext_context_words=max(
            0,
            int(tools.get("grep_search_fulltext_context_words", 100)),
        ),
        web_search_enabled=bool(tools.get("web_search_enabled", True)),
        web_search_default_results=int(tools.get("web_search_default_results", 5)),
        web_search_max_results=int(tools.get("web_search_max_results", 8)),
        web_search_pre_plan_max_calls=int(tools.get("web_search_pre_plan_max_calls", 5)),
        web_search_timeout_seconds=int(tools.get("web_search_timeout_seconds", 10)),
        web_search_max_result_size_chars=int(tools.get("web_search_max_result_size_chars", 12000)),
        web_search_provider=str(tools.get("web_search_provider", "brave")).lower().strip(),
        web_search_api_key_env=str(tools.get("web_search_api_key_env", "BRAVE_SEARCH_API_KEY")),
        web_search_api_url=str(tools.get("web_search_api_url", "https://api.search.brave.com/res/v1/web/search")),
        web_search_minimax_api_key_env=str(tools.get("web_search_minimax_api_key_env", "MINIMAX_API_KEY")),
        web_search_minimax_api_host=(
            os.environ.get("MINIMAX_API_HOST")
            or str(tools.get("web_search_minimax_api_host", "https://api.minimax.chat"))
        ),
        rerank_enabled=bool(paper.get("rerank_enabled", False)),
        rerank_active_profile=rerank_profile_name,
        rerank_base_url=str(_rerank_setting(
            paper,
            rerank_profile,
            "base_url",
            "rerank_base_url",
            "http://localhost:8002",
        )),
        rerank_timeout_seconds=max(1.0, float(_rerank_setting(
            paper,
            rerank_profile,
            "timeout_seconds",
            "rerank_timeout_seconds",
            30.0,
        ))),
        rerank_top_k=max(1, int(_rerank_setting(
            paper,
            rerank_profile,
            "top_k",
            "rerank_top_k",
            200,
        ))),
        rerank_abstract_chars=max(0, int(_rerank_setting(
            paper,
            rerank_profile,
            "abstract_chars",
            "rerank_abstract_chars",
            1500,
        ))),
        rerank_include_snippet=bool(_rerank_setting(
            paper,
            rerank_profile,
            "include_snippet",
            "rerank_include_snippet",
            False,
        )),
    )


def _rerank_profile(paper: dict) -> tuple[str, dict]:
    active_profile = (
        os.environ.get("PAPERCLAW_RERANK_PROFILE")
        or os.environ.get("RERANK_PROFILE")
        or str(paper.get("rerank_active_profile", "") or paper.get("rerank_profile", "") or "")
    ).strip()
    if not active_profile:
        return "", {}

    profiles = paper.get("rerank_profiles", {})
    if not isinstance(profiles, dict):
        logger.warning("Ignoring non-dict rerank_profiles config")
        return active_profile, {}

    raw_profile = profiles.get(active_profile, {})
    if not isinstance(raw_profile, dict):
        logger.warning("Ignoring non-dict rerank profile %r", active_profile)
        return active_profile, {}
    return active_profile, raw_profile


def _rerank_setting(
    paper: dict,
    profile: dict,
    profile_key: str,
    legacy_key: str,
    default: object,
) -> object:
    if profile:
        if profile_key in profile:
            return profile[profile_key]
        if legacy_key in profile:
            return profile[legacy_key]
    return paper.get(legacy_key, default)


def build_runtime_resources(
    query: str,
    *,
    session_id: str,
    settings: RuntimeSettings,
    target_results: int | None = None,
    sidecar_enabled_override: bool | None = None,
    sidecar_full_text_override: bool | None = None,
    search_keyword_suggestions: str | None = None,
) -> dict:
    sidecar = _generate_request_sidecar(
        query,
        session_id=session_id,
        settings=settings,
        enabled_override=sidecar_enabled_override,
        full_text_override=sidecar_full_text_override,
    )
    sidecar_payload = _sidecar_payload(sidecar)
    corpus_path = sidecar.relative_path if sidecar else settings.corpus_path
    restrict_to_corpus = sidecar is not None
    result_count = target_results or settings.target_results
    return {
        "sidecar": sidecar_payload,
        "retrieval_hints": _build_retrieval_hints_for_agent(
            sidecar_payload,
            include_rewrite_hints=settings.rewrite_hints_context_enabled,
            search_keyword_suggestions=search_keyword_suggestions,
        ),
        "corpus_path": corpus_path,
        "tool_registry": build_request_tool_registry(
            settings=settings,
            corpus_path=corpus_path,
            restrict_to_default_corpus=restrict_to_corpus,
        ),
        "context_builder": ContextBuilder(
            corpus_path=corpus_path,
            target_results=result_count,
        ),
    }


def build_request_tool_registry(
    *,
    settings: RuntimeSettings,
    corpus_path: str,
    restrict_to_default_corpus: bool = False,
):
    return build_default_registry(config={
        "grep_search_default_max_matches": settings.grep_search_default_max_matches,
        "grep_search_hard_max_matches": settings.grep_search_hard_max_matches,
        "grep_search_max_unique_paper_ids": settings.grep_search_max_unique_paper_ids,
        "grep_search_too_broad_full_abstract_top_k": settings.grep_search_too_broad_full_abstract_top_k,
        "grep_search_timeout_seconds": settings.grep_search_timeout_seconds,
        "grep_search_max_result_size_chars": settings.grep_search_max_result_size_chars,
        "grep_search_reflect_footer_enabled": settings.grep_search_reflect_footer_enabled,
        "grep_search_fulltext_snippet_n": settings.grep_search_fulltext_snippet_n,
        "grep_search_fulltext_snippet_enabled": settings.grep_search_fulltext_snippet_enabled,
        "grep_search_fulltext_snippet_candidate_n": settings.grep_search_fulltext_snippet_candidate_n,
        "grep_search_fulltext_snippet_rerank_enabled": settings.grep_search_fulltext_snippet_rerank_enabled,
        "grep_search_fulltext_snippet_rerank_threshold": settings.grep_search_fulltext_snippet_rerank_threshold,
        "grep_search_fulltext_snippet_rerank_timeout_seconds": settings.grep_search_fulltext_snippet_rerank_timeout_seconds,
        "grep_search_fulltext_context_words": settings.grep_search_fulltext_context_words,
        "web_search_enabled": settings.web_search_enabled,
        "web_search_default_results": settings.web_search_default_results,
        "web_search_max_results": settings.web_search_max_results,
        "web_search_pre_plan_max_calls": settings.web_search_pre_plan_max_calls,
        "web_search_timeout_seconds": settings.web_search_timeout_seconds,
        "web_search_max_result_size_chars": settings.web_search_max_result_size_chars,
        "web_search_provider": settings.web_search_provider,
        "web_search_api_key_env": settings.web_search_api_key_env,
        "web_search_api_url": settings.web_search_api_url,
        "web_search_minimax_api_key_env": settings.web_search_minimax_api_key_env,
        "web_search_minimax_api_host": settings.web_search_minimax_api_host,
        "grep_search_data_root": settings.data_root,
        "grep_search_default_corpus_path": corpus_path,
        "grep_search_restrict_to_default_corpus": restrict_to_default_corpus,
        "rerank_enabled": settings.rerank_enabled,
        "rerank_active_profile": settings.rerank_active_profile,
        "rerank_base_url": settings.rerank_base_url,
        "rerank_timeout_seconds": settings.rerank_timeout_seconds,
        "rerank_top_k": settings.rerank_top_k,
        "rerank_abstract_chars": settings.rerank_abstract_chars,
        "rerank_include_snippet": settings.rerank_include_snippet,
    })


def build_hook_engine(settings: RuntimeSettings | None = None) -> HookEngine:
    engine = HookEngine()
    if settings is not None and settings.grep_search_max_outside_plan_task > 0:
        engine.register_pre_tool_hook(OutsideTaskGrepLimitHook(
            max_calls=settings.grep_search_max_outside_plan_task,
        ))
    if settings is not None and settings.grep_search_max_rounds_per_plan_task > 0:
        engine.register_pre_tool_hook(PerTaskGrepRoundLimitHook(
            max_rounds_per_task=settings.grep_search_max_rounds_per_plan_task,
        ))
    if settings is None or settings.plan_enforcement_enabled:
        engine.register_stop_hook(PlanCompletenessHook())
    return engine


def _generate_request_sidecar(
    query: str,
    *,
    session_id: str,
    settings: RuntimeSettings,
    enabled_override: bool | None = None,
    full_text_override: bool | None = None,
) -> VectorSidecarResult | None:
    enabled = settings.vector_sidecar_runtime_enabled if enabled_override is None else enabled_override
    if not enabled:
        return None

    try:
        trace("rewrite start")
        rewritten = rewrite_paper_retrieval_queries(query, settings=settings)
        trace(f"rewrite bm25={rewritten['bm25_query']}")
        trace(f"rewrite vector={_preview(rewritten['vector_query'], 180)}")
        result = generate_vector_sidecar_tsv(
            query,
            session_id=session_id,
            bm25_query=rewritten["bm25_query"],
            vector_query=rewritten["vector_query"],
            hyde_abstract=rewritten["hyde_abstract"],
            config=_runtime_sidecar_config(
                settings,
                include_full_text_override=full_text_override,
            ),
        )
        logger.info("Hybrid sidecar generated: %s", result.relative_path)
        return result
    except Exception as exc:
        if settings.vector_sidecar_fail_mode == "fallback":
            logger.warning("Hybrid sidecar failed; falling back to %s: %s", settings.corpus_path, exc)
            trace(f"sidecar failed; fallback corpus={settings.corpus_path}; error={exc}")
            return None
        raise


def rewrite_paper_retrieval_queries(
    query: str,
    *,
    settings: RuntimeSettings,
) -> dict[str, str]:
    fallback = {"bm25_query": query, "vector_query": query, "hyde_abstract": query}
    prompt = f"""You are an academic paper search query rewriter.

Rewrite the user's query into three retrieval fields:
1. bm25_query: compact lexical keywords, synonyms, acronyms, and exact terms for title/abstract BM25.
2. vector_query: one natural-language English paragraph describing the desired papers.
3. hyde_abstract: 2-3 realistic pseudo-abstract sentences for HyDE vector retrieval.

Return only valid JSON:
{{
  "bm25_query": "...",
  "vector_query": "...",
  "hyde_abstract": "..."
}}

Rules:
- Do not answer the question.
- Do not invent specific paper names, authors, datasets, or results.
- bm25_query: at most 16 keywords/phrases.
- vector_query: at most 60 words.
- hyde_abstract: at most 120 words.
- Preserve core terms, methods, tasks, datasets, and constraints from the user.

User query:
{query}"""

    response = _call_query_rewriter(prompt, settings=settings)
    payload = _decode_json_object(response)
    if not payload:
        trace("rewrite fallback=empty_or_invalid_json")
        return fallback

    bm25_query = _compact_rewrite_field(str(payload.get("bm25_query") or ""), max_words=24, max_chars=220)
    vector_query = _compact_rewrite_field(str(payload.get("vector_query") or ""), max_words=80, max_chars=700)
    hyde_abstract = _compact_rewrite_field(str(payload.get("hyde_abstract") or ""), max_words=140, max_chars=1200)
    if not bm25_query or not vector_query:
        trace("rewrite fallback=missing_required_fields")
        return fallback
    return {
        "bm25_query": bm25_query,
        "vector_query": vector_query,
        "hyde_abstract": hyde_abstract or vector_query,
    }


def _call_query_rewriter(prompt: str, *, settings: RuntimeSettings) -> str:
    provider = settings.query_rewrite_provider
    if provider == "anthropic":
        return _call_anthropic_query_rewriter(prompt, settings=settings)
    if provider == "openai":
        return _call_openai_query_rewriter(prompt, settings=settings)
    trace(f"rewrite request failed: unsupported provider={provider!r}")
    return ""


def _call_minimax_query_rewriter(prompt: str, *, settings: RuntimeSettings) -> str:
    return _call_anthropic_query_rewriter(prompt, settings=settings)


def _call_anthropic_query_rewriter(prompt: str, *, settings: RuntimeSettings) -> str:
    if not settings.query_rewrite_api_key:
        logger.warning("Query rewrite skipped; no rewrite API key found")
        trace(f"rewrite skipped; no API key found in {settings.query_rewrite_api_key_env}")
        return ""

    model = settings.query_rewrite_model
    if model.startswith("anthropic/"):
        model = model.removeprefix("anthropic/")
    base_url = settings.query_rewrite_base_url or "https://api.minimaxi.com/anthropic"
    url = f"{base_url.rstrip('/')}/v1/messages"
    headers = {
        "X-Api-Key": settings.query_rewrite_api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
        "accept": "application/json",
    }
    payload = {
        "model": model,
        "max_tokens": 1000,
        "temperature": 0,
        "system": (
            "Return exactly one compact JSON object with keys bm25_query, "
            "vector_query, and hyde_abstract. No Markdown and no explanation."
        ),
        "messages": [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
    }

    try:
        with httpx.Client(timeout=30.0) as client:
            response = client.post(url, headers=headers, json=payload)
        response.raise_for_status()
        data = response.json()
        return _extract_anthropic_message_text(data.get("content"))
    except Exception as exc:
        logger.warning("Query rewrite failed: %s", exc)
        trace(f"rewrite request failed: {exc}")
        return ""


def _call_openai_query_rewriter(prompt: str, *, settings: RuntimeSettings) -> str:
    if not settings.query_rewrite_api_key:
        logger.warning("Query rewrite skipped; no rewrite API key found")
        trace(f"rewrite skipped; no API key found in {settings.query_rewrite_api_key_env}")
        return ""

    model = settings.query_rewrite_model
    if model.startswith("openai/"):
        model = model.removeprefix("openai/")
    base_url = settings.query_rewrite_base_url or settings.model_config.base_url
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {settings.query_rewrite_api_key}",
        "content-type": "application/json",
        "accept": "application/json",
    }
    payload = {
        "model": model,
        "max_tokens": 1000,
        "temperature": 0,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Return exactly one compact JSON object with keys bm25_query, "
                    "vector_query, and hyde_abstract. No Markdown and no explanation."
                ),
            },
            {"role": "user", "content": prompt},
        ],
    }
    if "bigmodel.cn" in base_url.lower() or model.lower().startswith("glm"):
        payload["thinking"] = {"type": "disabled"}

    try:
        with httpx.Client(timeout=30.0) as client:
            response = client.post(url, headers=headers, json=payload)
        response.raise_for_status()
        data = response.json()
        return _extract_openai_message_text(data)
    except Exception as exc:
        logger.warning("Query rewrite failed: %s", exc)
        trace(f"rewrite request failed: {exc}")
        return ""


def _runtime_sidecar_config(
    settings: RuntimeSettings,
    *,
    include_full_text_override: bool | None = None,
) -> VectorSidecarConfig:
    include_full_text = (
        settings.vector_sidecar_include_full_text
        if include_full_text_override is None
        else include_full_text_override
    )
    return VectorSidecarConfig(
        embedding_url=settings.vector_sidecar_embedding_url,
        qdrant_url=settings.vector_sidecar_qdrant_url,
        collection=settings.vector_sidecar_collection,
        top_k=settings.vector_sidecar_top_k,
        bm25_top_k=settings.vector_sidecar_bm25_top_k,
        output_top_k=settings.vector_sidecar_output_top_k,
        rrf_k=settings.vector_sidecar_rrf_k,
        vector_weight=settings.vector_sidecar_vector_weight,
        qdrant_exact=settings.vector_sidecar_qdrant_exact,
        data_root=settings.data_root,
        corpus_path=settings.corpus_path,
        include_full_text=include_full_text,
        full_text_corpus_path=settings.vector_sidecar_full_text_corpus_path,
        sidecar_dir=settings.vector_sidecar_dir,
        abstract_chars=settings.vector_sidecar_abstract_chars,
        full_text_chars=settings.vector_sidecar_full_text_chars,
        timeout_seconds=settings.vector_sidecar_timeout_seconds,
    )


def _sidecar_payload(result: VectorSidecarResult | None) -> dict | None:
    if result is None:
        return None
    return {
        "relative_path": result.relative_path,
        "absolute_path": str(result.absolute_path),
        "returned_count": result.returned_count,
        "bm25_count": result.bm25_count,
        "bm25_rewrite_count": result.bm25_rewrite_count,
        "bm25_original_count": result.bm25_original_count,
        "vector_count": result.vector_count,
        "full_text_count": result.full_text_count,
        "embedding_ms": result.embedding_ms,
        "qdrant_ms": result.qdrant_ms,
        "bm25_ms": result.bm25_ms,
        "rrf_ms": result.rrf_ms,
        "write_ms": result.write_ms,
        "total_ms": result.total_ms,
        "bm25_query": result.bm25_query,
        "vector_query": result.vector_query,
        "hyde_abstract": result.hyde_abstract,
        "vector_weight": result.vector_weight,
        "top_result_ids": result.top_result_ids,
    }


def _build_retrieval_hints_for_agent(
    sidecar: dict | None,
    *,
    include_rewrite_hints: bool = True,
    search_keyword_suggestions: str | None = None,
) -> str | None:
    bm25_query = ""
    vector_query = ""
    if include_rewrite_hints:
        bm25_query = str((sidecar or {}).get("bm25_query") or "").strip()
        vector_query = str((sidecar or {}).get("vector_query") or "").strip()
    suggestions = _normalize_optional_text(search_keyword_suggestions)
    if not bm25_query and not vector_query and not suggestions:
        return None
    lines = [
        "检索改写提示（只帮你挑词，不是证据）：",
    ]
    if bm25_query:
        lines.append(f"- BM25 关键词改写：{bm25_query}")
    if vector_query:
        lines.append(f"- 向量语义改写：{vector_query}")
    if suggestions:
        lines.append(f"- 搜索关键词建议：{suggestions}")
    return "\n".join(lines)


def _decode_json_object(text: str) -> dict | None:
    text = (text or "").strip()
    if not text:
        return None
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text).strip()
    decoder = json.JSONDecoder()
    start = text.find("{")
    while start >= 0:
        try:
            payload, _ = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            start = text.find("{", start + 1)
            continue
        if isinstance(payload, dict):
            return payload
        start = text.find("{", start + 1)
    return None


def _extract_anthropic_message_text(content) -> str:
    parts: list[str] = []
    for block in content or []:
        block_type = getattr(block, "type", None)
        text = getattr(block, "text", None)
        if isinstance(block, dict):
            block_type = block.get("type")
            text = block.get("text")
        if block_type == "text":
            parts.append(str(text or ""))
        elif text is not None:
            parts.append(str(text or ""))
    return "".join(parts)


def _extract_openai_message_text(data: dict) -> str:
    choices = data.get("choices") or []
    if not choices:
        return ""
    content = (choices[0].get("message") or {}).get("content")
    if isinstance(content, list):
        return "".join(
            str(block.get("text", "")) for block in content if isinstance(block, dict)
        ).strip()
    return str(content or "").strip()


def _compact_rewrite_field(text: str, *, max_words: int, max_chars: int) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    words = text.split()
    if len(words) > max_words:
        text = " ".join(words[:max_words])
    if len(text) > max_chars:
        text = text[:max_chars].rsplit(" ", 1)[0] or text[:max_chars]
    return text.strip(" ,;")


def _normalize_optional_text(text: str | None) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _preview(text: str, max_chars: int) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "..."


def _load_yaml(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key and key not in os.environ:
            os.environ[key] = value.strip().strip("'\"")
    _alias_env("ANTHROPIC_AUTH_TOKEN", "MINIMAX_API_KEY")
    _alias_env("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "MINIMAX_API_KEY")


def _env_first(*names: str) -> str:
    for name in names:
        value = os.environ.get(name, "")
        if value:
            return value
    return ""


def _rewrite_provider(paper: dict) -> str:
    provider = (
        os.environ.get("PAPER_CLAW_REWRITE_PROVIDER")
        or str(paper.get("query_rewrite_provider", ""))
    ).lower().strip()
    provider = provider.replace("_", "-")
    if provider in {"openai", "openai-compatible", "openai-compatible-chat"}:
        return "openai"
    if provider in {"anthropic", "minimax", "minimax-anthropic"}:
        return "anthropic"

    base_url = (
        os.environ.get("PAPER_CLAW_REWRITE_BASE_URL")
        or str(paper.get("query_rewrite_base_url", ""))
    ).lower()
    if "anthropic" in base_url:
        return "anthropic"
    return "openai"


def _rewrite_api_key_env(paper: dict) -> str:
    env_name = (
        os.environ.get("PAPER_CLAW_REWRITE_API_KEY_ENV")
        or str(paper.get("query_rewrite_api_key_env", ""))
    ).strip()
    if env_name:
        return env_name
    return ", ".join(_rewrite_api_key_env_names(paper))


def _rewrite_api_key_env_names(paper: dict) -> tuple[str, ...]:
    explicit = (
        os.environ.get("PAPER_CLAW_REWRITE_API_KEY_ENV")
        or str(paper.get("query_rewrite_api_key_env", ""))
    ).strip()
    if explicit:
        return (explicit,)

    provider = _rewrite_provider(paper)
    common = (
        "PAPER_CLAW_REWRITE_API_KEY",
        "PAPER_CLAW_REWRITE_OPENAI_API_KEY",
        "REWRITE_OPENAI_API_KEY",
    )
    if provider == "openai":
        return (*common, "OPENAI_API_KEY", "ZHIPUAI_API_KEY")
    return (*common, "ANTHROPIC_AUTH_TOKEN", "MINIMAX_API_KEY")


def _alias_env(target: str, *sources: str) -> None:
    if os.environ.get(target):
        return
    for source in sources:
        value = os.environ.get(source, "")
        if value:
            os.environ[target] = value
            return


def _resolve_project_path(raw_path: str | os.PathLike) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path.resolve(strict=False)
    return (PROJECT_ROOT / path).resolve(strict=False)
