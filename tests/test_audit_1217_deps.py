"""Dependency audit (2026-12-17): minimum versions for the pack's own packages, kept in step, and a clear
message when the anthropic SDK is older than RulZ Claude Vision needs."""
import os
import re
import sys
import types

import pytest

from conftest import ROOT, load


def _requirements():
    lines = open(os.path.join(ROOT, "requirements.txt"), encoding="utf-8").read().splitlines()
    return sorted(line.strip() for line in lines if line.strip() and not line.startswith("#"))


def _pyproject_dependencies():
    text = open(os.path.join(ROOT, "pyproject.toml"), encoding="utf-8").read()
    match = re.search(r"^dependencies\s*=\s*\[([^\]]*)\]", text, re.M)
    assert match, "dependencies not found in pyproject.toml"
    return sorted(re.findall(r'"([^"]+)"', match.group(1)))


def test_requirements_and_pyproject_list_the_same_dependencies():
    # ComfyUI-Manager installs requirements.txt; the Comfy Registry reads pyproject.toml.
    assert _requirements() == _pyproject_dependencies()


def test_every_dependency_has_a_minimum_version():
    # Without a floor, `pip install -r requirements.txt` keeps whatever old copy is already installed.
    for requirement in _requirements():
        assert ">=" in requirement, f"{requirement} has no minimum version"


def test_anthropic_floor_matches_what_claude_vision_needs():
    vision = load("claude_vision")
    assert f"anthropic>={vision.MIN_SDK}" in _requirements()


def test_pillow_heif_floor_has_the_encode_overflow_fix():
    # CVE-2026-28231 / GHSA-5gjj-6r7v-ph3x is fixed in pillow-heif 1.3.0.
    floor = next(r for r in _requirements() if r.startswith("pillow-heif"))
    version = tuple(int(x) for x in floor.split(">=")[1].split("."))
    assert version >= (1, 3, 0)


def _old_sdk(monkeypatch, vision, message):
    class _Stream:
        def __call__(self, **request):
            raise TypeError(message)

    client = types.SimpleNamespace(
        messages=types.SimpleNamespace(stream=_Stream()),
        beta=types.SimpleNamespace(messages=types.SimpleNamespace(stream=_Stream())),
    )
    errors = {name: type(name, (Exception,), {}) for name in (
        "AuthenticationError", "PermissionDeniedError", "NotFoundError", "RateLimitError",
        "BadRequestError", "APIStatusError", "APIConnectionError")}
    monkeypatch.setitem(sys.modules, "anthropic", types.SimpleNamespace(__version__="0.107.0", **errors))
    return client


def test_old_anthropic_sdk_gives_an_upgrade_message(monkeypatch):
    vision = load("claude_vision")
    # What anthropic 0.107.0 raises for the fallbacks argument (checked against the real package).
    client = _old_sdk(monkeypatch, vision, "Messages.stream() got an unexpected keyword argument 'fallbacks'")
    with pytest.raises(RuntimeError) as info:
        vision.ask_claude(client, vision.DEFAULT_MODEL, "high", "", "hi", [], 1024)
    text = str(info.value)
    assert "pip install -U anthropic" in text and "0.107.0" in text and vision.MIN_SDK in text


def test_other_type_errors_are_not_reworded(monkeypatch):
    vision = load("claude_vision")
    client = _old_sdk(monkeypatch, vision, "something else went wrong")
    with pytest.raises(TypeError, match="something else"):
        vision.ask_claude(client, "claude-haiku-4-5", "off", "", "hi", [], 1024)
