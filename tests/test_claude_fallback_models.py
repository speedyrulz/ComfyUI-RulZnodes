"""Claude Vision: which models ask the API to re-run a refused request on a fallback model."""
import types

import pytest

from conftest import load

cv = load("claude_vision")


class _Client:
    """Notes which endpoint a request went to and what it held, and answers "ok"."""

    def __init__(self):
        self.calls = []
        self.messages = types.SimpleNamespace(stream=lambda **request: self._stream("plain", request))
        self.beta = types.SimpleNamespace(
            messages=types.SimpleNamespace(stream=lambda **request: self._stream("beta", request)))

    def _stream(self, endpoint, request):
        self.calls.append((endpoint, request))
        return self

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def __iter__(self):
        return iter(())

    def get_final_message(self):
        text = types.SimpleNamespace(type="text", text="ok")
        return types.SimpleNamespace(content=[text], stop_reason="end_turn", model="claude-x", usage=None)


def _request(model):
    client = _Client()
    cv.ask_claude(client, model, "low", "", "hi", [], 100)
    return client.calls[0]


@pytest.mark.parametrize("model", [
    "claude-opus-5-6", "claude-sonnet-5-6", "claude-fable-5", "claude-mythos-5-2", "claude-mythos-5-1",
    "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5", "claude-fable-5-2", "claude-fable-5-1",
    "claude-opus-5-6-20261201"])
def test_a_model_with_server_side_fallback_asks_for_it(model):
    endpoint, request = _request(model)
    assert endpoint == "beta"
    assert request["betas"] == ["server-side-fallback-2026-07-01"] and request["fallbacks"] == "default"


@pytest.mark.parametrize("model", [
    "claude-haiku-5-5", "claude-sonnet-5", "claude-opus-4-8", "claude-haiku-4-5", "claude-mythos-5"])
def test_a_model_without_it_is_sent_the_plain_request(model):
    endpoint, request = _request(model)
    assert endpoint == "plain" and "betas" not in request and "fallbacks" not in request
