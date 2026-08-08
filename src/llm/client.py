"""
Synchronous LiteLLM client for the CLI research loop.
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import litellm

from src.core.types import EventType, StreamEvent

logger = logging.getLogger(__name__)
litellm.suppress_debug_info = True
litellm.drop_params = True


def _is_retryable(error: Exception) -> bool:
    error_str = str(error).lower()
    error_type = type(error).__name__.lower()
    if "connection" in error_type or "connect" in error_str:
        return True
    if "ratelimit" in error_type or "429" in error_str:
        return True
    if "overloaded" in error_str or "529" in error_str:
        return True
    if "internalservererror" in error_type or "500" in error_str:
        return True
    if "timeout" in error_str or "timeout" in error_type or "408" in error_str:
        return True
    return False


@dataclass
class ModelConfig:
    default_model: str = "anthropic/claude-sonnet-4-20250514"
    fallback_model: str = "openai/gpt-4o-mini"
    max_tokens: int = 4096
    base_url: str = ""
    api_key_literal: str = ""
    api_key_env: str = ""
    api_key_envs: tuple[str, ...] = ()
    timeout_ms: int | None = None
    max_retries: int = 3
    retry_base_delay_ms: int = 500
    reasoning_effort: str = ""
    profile_name: str = ""

    @classmethod
    def from_settings(cls, settings_path: str | Path = "config/settings.yaml") -> ModelConfig:
        path = Path(settings_path)
        if not path.exists():
            return cls()
        try:
            import yaml

            with path.open("r", encoding="utf-8") as handle:
                data = yaml.safe_load(handle) or {}
            llm = data.get("llm", {})
            active_profile = (
                os.environ.get("PAPERCLAW_LLM_PROFILE")
                or os.environ.get("LLM_PROFILE")
                or str(llm.get("active_profile", "") or "")
            )
            base_config = {
                key: value
                for key, value in llm.items()
                if key not in {"active_profile", "profiles"}
            }
            profiles = llm.get("profiles", {})
            profile_config = {}
            if active_profile and isinstance(profiles, dict):
                raw_profile = profiles.get(active_profile, {})
                if isinstance(raw_profile, dict):
                    profile_config = raw_profile
                else:
                    logger.warning("Ignoring non-dict llm profile %r", active_profile)
            merged = {**base_config, **profile_config}
            return cls(
                default_model=str(_setting_value(merged, "default_model", "defaultModel", default=cls.default_model)),
                fallback_model=str(_setting_value(merged, "fallback_model", "fallbackModel", default=cls.fallback_model)),
                max_tokens=int(_setting_value(merged, "max_tokens", "maxTokens", default=cls.max_tokens)),
                base_url=str(_setting_value(merged, "base_url", "baseUrl", default="") or ""),
                api_key_literal=str(_setting_value(merged, "api_key", "apiKey", default="") or ""),
                api_key_env=str(merged.get("api_key_env", "") or ""),
                api_key_envs=_normalize_api_key_envs(
                    merged.get("api_key_envs"),
                    merged.get("api_key_env"),
                ),
                timeout_ms=_optional_int(
                    merged.get("timeout_ms")
                    or merged.get("api_timeout_ms")
                    or os.environ.get("API_TIMEOUT_MS")
                ),
                max_retries=int(merged.get("max_retries", cls.max_retries)),
                retry_base_delay_ms=int(merged.get("retry_base_delay_ms", cls.retry_base_delay_ms)),
                reasoning_effort=str(merged.get("reasoning_effort", "") or ""),
                profile_name=active_profile,
            )
        except Exception as exc:
            logger.warning("Failed to load settings from %s: %s", path, exc)
            return cls()

    @property
    def api_key(self) -> str:
        if self.api_key_literal:
            return self.api_key_literal
        env_names = self.api_key_envs or ((self.api_key_env,) if self.api_key_env else ())
        for env_name in env_names:
            value = os.environ.get(env_name, "").strip()
            if value:
                return value
        return ""


def _is_gpt_model(model: str) -> bool:
    lower = model.lower()
    prefixes = (
        "openai/gpt", "gpt-", "gpt5",
        "openai/o1", "openai/o3", "openai/o4",
        "o1-", "o3-", "o4-",
    )
    return any(lower.startswith(prefix) for prefix in prefixes)


def _convert_tools_to_responses_format(tools: list[dict]) -> list[dict]:
    converted = []
    for tool in tools:
        if tool.get("type") == "function" and "function" in tool:
            func = tool["function"]
            converted.append({
                "type": "function",
                "name": func["name"],
                "description": func.get("description", ""),
                "parameters": func.get("parameters", {}),
            })
        else:
            converted.append(tool)
    return converted


def _extract_delta_items(messages: list[dict]) -> list[dict]:
    last_assistant_idx = -1
    for index in range(len(messages) - 1, -1, -1):
        if messages[index].get("role") == "assistant":
            last_assistant_idx = index
            break
    if last_assistant_idx < 0:
        return []

    items = []
    for msg in messages[last_assistant_idx + 1:]:
        role = msg.get("role", "")
        if role == "tool":
            items.append({
                "type": "function_call_output",
                "call_id": msg.get("tool_call_id", ""),
                "output": msg.get("content", ""),
            })
        elif role == "user":
            items.append({"role": "user", "content": msg.get("content", "")})
    return items


class LLMClient:
    def __init__(self, config: ModelConfig | None = None) -> None:
        self.config = config or ModelConfig()
        self._response_ids: dict[str, str] = {}

    def reset_response_chain(self, session_id: str = "") -> None:
        self._response_ids.pop(session_id, None)

    @property
    def uses_responses_api(self) -> bool:
        return _is_gpt_model(self.config.default_model)

    def stream(
        self,
        messages: list[dict],
        system_prompt: str,
        tools: list[dict] | None = None,
        model: str | None = None,
        max_tokens: int | None = None,
        session_id: str = "",
    ):
        target_model = model or self.config.default_model
        target_max_tokens = max_tokens or self.config.max_tokens
        if _is_gpt_model(target_model) and hasattr(litellm, "responses"):
            yield from self._stream_responses(
                messages=messages,
                system_prompt=system_prompt,
                tools=tools,
                model=target_model,
                max_tokens=target_max_tokens,
                session_id=session_id,
            )
            return

        api_messages = [{"role": "system", "content": system_prompt}] + messages
        last_error: Exception | None = None

        for attempt in range(1, self.config.max_retries + 2):
            litellm_http_client = None
            try:
                is_anthropic_model = target_model.lower().startswith("anthropic/")
                timeout_seconds = (
                    self.config.timeout_ms / 1000
                    if self.config.timeout_ms is not None
                    else None
                )
                kwargs: dict = {
                    "model": target_model,
                    "messages": api_messages,
                    "max_tokens": target_max_tokens,
                    "stream": True,
                }
                if not is_anthropic_model:
                    kwargs["max_completion_tokens"] = target_max_tokens
                    kwargs["stream_options"] = {"include_usage": True}
                if tools:
                    kwargs["tools"] = tools
                if self.config.base_url:
                    kwargs["api_base"] = self.config.base_url
                if self.config.api_key:
                    kwargs["api_key"] = self.config.api_key
                if timeout_seconds is not None:
                    kwargs["timeout"] = timeout_seconds
                if is_anthropic_model:
                    litellm_http_client = _new_litellm_http_client(timeout_seconds)
                    if litellm_http_client is not None:
                        kwargs["client"] = litellm_http_client

                response = litellm.completion(**kwargs)
                current_tool_call: dict | None = None
                tool_call_args_buffer = ""
                attempt_events: list[StreamEvent] = []

                try:
                    for chunk in response:
                        delta = chunk.choices[0].delta if chunk.choices else None
                        if delta is None:
                            continue

                        if getattr(delta, "content", None):
                            attempt_events.append(StreamEvent(
                                type=EventType.TEXT_DELTA,
                                data={"text": delta.content},
                            ))

                        tool_calls = getattr(delta, "tool_calls", None)
                        if tool_calls:
                            for tool_call in tool_calls:
                                function = getattr(tool_call, "function", None)
                                name = getattr(function, "name", None) if function else None
                                arguments = getattr(function, "arguments", None) if function else None
                                if name:
                                    if current_tool_call is not None:
                                        attempt_events.append(
                                            _tool_use_event(current_tool_call, tool_call_args_buffer)
                                        )
                                    current_tool_call = {
                                        "id": tool_call.id or f"call_{id(tool_call)}",
                                        "name": name,
                                    }
                                    tool_call_args_buffer = arguments or ""
                                elif arguments:
                                    tool_call_args_buffer += arguments
                finally:
                    _close_litellm_http_client(litellm_http_client)
                    litellm_http_client = None

                if current_tool_call is not None:
                    attempt_events.append(_tool_use_event(current_tool_call, tool_call_args_buffer))
                for event in attempt_events:
                    yield event
                return

            except Exception as exc:
                _close_litellm_http_client(litellm_http_client)
                last_error = exc
                logger.error(
                    "LLM call failed with %s (attempt %s/%s): %s",
                    target_model,
                    attempt,
                    self.config.max_retries + 1,
                    exc,
                )
                if not _is_retryable(exc) or attempt > self.config.max_retries:
                    break
                delay = (self.config.retry_base_delay_ms / 1000) * (2 ** (attempt - 1))
                yield StreamEvent(
                    type=EventType.STATUS,
                    data={
                        "message": (
                            f"API error, retrying in {delay:.0f}s... "
                            f"(attempt {attempt}/{self.config.max_retries})"
                        )
                    },
                )
                time.sleep(delay)

        if last_error and target_model != self.config.fallback_model:
            yield StreamEvent(
                type=EventType.STATUS,
                data={"message": f"Switched to fallback model: {self.config.fallback_model}"},
            )
            yield from self.stream(
                messages=messages,
                system_prompt=system_prompt,
                tools=tools,
                model=self.config.fallback_model,
                max_tokens=max_tokens,
                session_id=session_id,
            )
        elif last_error:
            yield StreamEvent(
                type=EventType.ERROR,
                data={"message": f"LLM call failed: {last_error}"},
            )

    def _stream_responses(
        self,
        messages: list[dict],
        system_prompt: str,
        tools: list[dict] | None = None,
        model: str | None = None,
        max_tokens: int | None = None,
        session_id: str = "",
    ):
        target_model = model or self.config.default_model
        target_max_tokens = max_tokens or self.config.max_tokens
        prev_response_id = self._response_ids.get(session_id)
        api_tools = _convert_tools_to_responses_format(tools) if tools else None

        if prev_response_id is None:
            input_items = []
            if system_prompt:
                input_items.append({"role": "developer", "content": system_prompt})
            for msg in messages:
                role = msg.get("role", "")
                content = msg.get("content", "")
                if role in ("user", "assistant") and content:
                    input_items.append({"role": role, "content": content})
        else:
            input_items = _extract_delta_items(messages)
            if not input_items:
                for msg in reversed(messages):
                    if msg.get("role") == "user":
                        input_items = [{"role": "user", "content": msg.get("content", "")}]
                        break

        last_error: Exception | None = None
        for attempt in range(1, self.config.max_retries + 2):
            try:
                kwargs: dict = {
                    "model": target_model,
                    "input": input_items,
                    "max_output_tokens": target_max_tokens,
                    "truncation": "auto",
                    "store": True,
                }
                if api_tools:
                    kwargs["tools"] = api_tools
                if prev_response_id:
                    kwargs["previous_response_id"] = prev_response_id
                if self.config.reasoning_effort:
                    kwargs["reasoning"] = {"effort": self.config.reasoning_effort}
                if self.config.base_url:
                    kwargs["api_base"] = self.config.base_url
                if self.config.api_key:
                    kwargs["api_key"] = self.config.api_key

                response = litellm.responses(**kwargs)
                prev_response_id = response.id
                self._response_ids[session_id] = response.id

                for item in response.output:
                    item_type = getattr(item, "type", None)
                    if item_type == "message":
                        for part in getattr(item, "content", []):
                            if getattr(part, "type", None) == "output_text":
                                yield StreamEvent(
                                    type=EventType.TEXT_DELTA,
                                    data={"text": part.text},
                                )
                    elif item_type == "function_call":
                        try:
                            parsed_args = json.loads(item.arguments)
                        except (json.JSONDecodeError, AttributeError):
                            parsed_args = {"raw": getattr(item, "arguments", "")}
                        yield StreamEvent(
                            type=EventType.TOOL_USE,
                            data={
                                "tool_use_id": item.call_id,
                                "tool_name": item.name,
                                "tool_input": parsed_args,
                            },
                        )
                return
            except Exception as exc:
                last_error = exc
                logger.error(
                    "Responses API call failed with %s (attempt %s/%s): %s",
                    target_model,
                    attempt,
                    self.config.max_retries + 1,
                    exc,
                )
                if not _is_retryable(exc) or attempt > self.config.max_retries:
                    break
                delay = (self.config.retry_base_delay_ms / 1000) * (2 ** (attempt - 1))
                yield StreamEvent(
                    type=EventType.STATUS,
                    data={
                        "message": (
                            f"API error, retrying in {delay:.0f}s... "
                            f"(attempt {attempt}/{self.config.max_retries})"
                        )
                    },
                )
                time.sleep(delay)

        if last_error and target_model != self.config.fallback_model:
            self.reset_response_chain(session_id=session_id)
            yield StreamEvent(
                type=EventType.STATUS,
                data={"message": f"Switched to fallback model: {self.config.fallback_model}"},
            )
            yield from self.stream(
                messages=messages,
                system_prompt=system_prompt,
                tools=tools,
                model=self.config.fallback_model,
                max_tokens=max_tokens,
                session_id=session_id,
            )
        elif last_error:
            yield StreamEvent(
                type=EventType.ERROR,
                data={"message": f"LLM call failed: {last_error}"},
            )


def _new_litellm_http_client(timeout_seconds: float | None):
    try:
        from litellm.llms.custom_httpx.http_handler import HTTPHandler

        return HTTPHandler(timeout=timeout_seconds)
    except Exception as exc:
        logger.warning("Failed to create per-call LiteLLM HTTP client: %s", exc)
        return None


def _close_litellm_http_client(client) -> None:
    if client is None:
        return
    try:
        client.close()
    except Exception:
        logger.debug("Failed to close per-call LiteLLM HTTP client", exc_info=True)


def _tool_use_event(tool_call: dict, args_buffer: str) -> StreamEvent:
    try:
        parsed_args = json.loads(args_buffer) if args_buffer else {}
    except json.JSONDecodeError:
        parsed_args = {"raw": args_buffer}
    return StreamEvent(
        type=EventType.TOOL_USE,
        data={
            "tool_use_id": tool_call["id"],
            "tool_name": tool_call["name"],
            "tool_input": parsed_args,
        },
    )


def _normalize_api_key_envs(*values: Any) -> tuple[str, ...]:
    env_names: list[str] = []
    for value in values:
        candidates = value if isinstance(value, (list, tuple)) else [value]
        for candidate in candidates:
            if candidate is None:
                continue
            env_name = str(candidate).strip()
            if env_name and env_name not in env_names:
                env_names.append(env_name)
    return tuple(env_names)


def _setting_value(settings: dict[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in settings:
            return settings[key]
    return default


def _optional_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
