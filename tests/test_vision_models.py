"""Claude Vision / OpenRouter Vision: model list handling (no network)."""
import sys
import types
import threading
import time

from conftest import load


def _drain(mod, timeout=5.0):
    """Wait until the model-list fetch thread a test started has finished, so it cannot
    change the module's state under the next test."""
    deadline = time.monotonic() + timeout
    while mod._INFLIGHT is not None and time.monotonic() < deadline:
        time.sleep(0.01)
    assert mod._INFLIGHT is None, "a model-list fetch thread did not finish"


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
    monkeypatch.setattr(mod, "_MODELS", mod.llm_common.ModelList(mod._fetch_models))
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

    _drain(mod, 25)  # the fetch the module starts when it is imported
    monkeypatch.setattr(mod.requests, "get", fetch)
    monkeypatch.setattr(mod, "_DROPDOWN", None)
    monkeypatch.setattr(mod, "_INFLIGHT", None)
    monkeypatch.setattr(mod, "_NEXT_TRY", 0.0)
    monkeypatch.setattr(mod, "_INPUT_TYPES_WAITED", False, raising=False)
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
        _drain(mod)


def test_openrouter_input_types_waits_once_during_a_slow_first_fetch(monkeypatch):
    mod = load("openrouter_vision")
    release = threading.Event()

    def slow_fetch(*args, **kwargs):
        release.wait(10)  # a fetch that takes longer than the wait
        raise OSError("offline")

    _drain(mod, 25)  # the fetch the module starts when it is imported
    monkeypatch.setattr(mod.requests, "get", slow_fetch)
    monkeypatch.setattr(mod, "LIST_NODES_WAIT", 0.3)
    monkeypatch.setattr(mod, "_DROPDOWN", None)
    monkeypatch.setattr(mod, "_INFLIGHT", None)
    monkeypatch.setattr(mod, "_NEXT_TRY", 0.0)
    monkeypatch.setattr(mod, "_INPUT_TYPES_WAITED", False, raising=False)
    try:
        mod.RulZOpenRouterVision.INPUT_TYPES()  # the first call may wait (0.3 s here)
        before = time.monotonic()
        for _ in range(3):  # the same fetch is still running: these must not wait again
            result = mod.RulZOpenRouterVision.INPUT_TYPES()
        assert time.monotonic() - before < 0.2
        assert result["required"]["model"][0] == mod.FALLBACK_MODELS
    finally:
        release.set()
        _drain(mod)
