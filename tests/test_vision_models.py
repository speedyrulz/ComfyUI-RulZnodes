"""Claude Vision / OpenRouter Vision: model list handling (no network)."""
import sys
import types
import threading
import time

from conftest import load


def test_claude_model_list_with_only_the_default_model(monkeypatch):
    mod = load("claude_vision")

    class _Models:
        def list(self, limit=100):
            return iter([types.SimpleNamespace(id=mod.DEFAULT_MODEL)])

    class _Client:
        def __init__(self, **kwargs):
            self.models = _Models()

    monkeypatch.setitem(sys.modules, "anthropic", types.SimpleNamespace(Anthropic=_Client))
    monkeypatch.setattr(mod, "_resolve_key", lambda widget_key="": "sk-test-not-a-real-key")
    monkeypatch.setattr(mod, "_MODEL_CACHE", None)
    assert mod.get_models() == [mod.DEFAULT_MODEL]


def test_openrouter_retry_does_not_block_input_types(monkeypatch):
    mod = load("openrouter_vision")
    release = threading.Event()
    started = threading.Event()
    calls = []

    def fetch(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise OSError("offline")
        started.set()
        release.wait(10)
        raise OSError("offline")

    monkeypatch.setattr(mod.requests, "get", fetch)
    monkeypatch.setattr(mod, "_DROPDOWN", None)
    monkeypatch.setattr(mod, "_INFLIGHT", None)
    monkeypatch.setattr(mod, "_NEXT_TRY", 0.0)
    monkeypatch.setattr(mod, "_ATTEMPTS", 0, raising=False)
    try:
        mod.RulZOpenRouterVision.INPUT_TYPES()
        monkeypatch.setattr(mod, "_NEXT_TRY", 0.0)
        before = time.monotonic()
        result = mod.RulZOpenRouterVision.INPUT_TYPES()
        elapsed = time.monotonic() - before
        assert started.wait(1)
        assert result["required"]["model"][0] == mod.FALLBACK_MODELS
        assert elapsed < 1.0
    finally:
        release.set()
