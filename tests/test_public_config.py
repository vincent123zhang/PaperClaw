from __future__ import annotations

import re
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PUBLIC_CONFIG = PROJECT_ROOT / "config" / "settings.yaml"


def _walk(value, path=()):
    if isinstance(value, dict):
        for key, child in value.items():
            child_path = (*path, str(key))
            yield child_path, child
            yield from _walk(child, child_path)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            child_path = (*path, str(index))
            yield child_path, child
            yield from _walk(child, child_path)


def test_public_config_contains_no_inline_api_key():
    raw = PUBLIC_CONFIG.read_text(encoding="utf-8")
    config = yaml.safe_load(raw)

    forbidden_keys = [
        ".".join(path)
        for path, _ in _walk(config)
        if path[-1].strip().lower() == "api_key"
    ]

    assert forbidden_keys == []
    assert re.search(r"(?mi)^\s*api_key\s*:", raw) is None


def test_public_config_contains_no_absolute_user_home_path():
    raw = PUBLIC_CONFIG.read_text(encoding="utf-8")

    posix_home = re.compile(r"(?:^|[\s\"':=])/(?:Users|home)/[^/\s]+(?:/|$)")
    windows_home = re.compile(r"(?:^|[\s\"':=])[A-Za-z]:\\Users\\[^\\\s]+(?:\\|$)")

    assert posix_home.search(raw) is None
    assert windows_home.search(raw) is None
