from __future__ import annotations

from pathlib import Path

from src.llm.client import ModelConfig


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_environment_can_override_default_llm_profile(monkeypatch):
    monkeypatch.setenv("PAPERCLAW_LLM_PROFILE", "minimax-anthropic")

    config = ModelConfig.from_settings(PROJECT_ROOT / "config" / "settings.yaml")

    assert config.profile_name == "minimax-anthropic"
    assert config.default_model == "anthropic/MiniMax-M2.7-highspeed"
    assert config.api_key_literal == ""
