"""Claude Vision / OpenRouter Vision: requests, answers and errors, with every network layer faked.

No test makes a real network call: `requests.get`, the POST of a session and the `anthropic` client are replaced by
fakes, API keys are fake values set with monkeypatch, and retry waits are zero.
"""
import base64
import io
import json
import logging
import sys
import threading
import time
import types

import pytest
import torch
from PIL import Image

from conftest import load

cv = load("claude_vision")
orv = load("openrouter_vision")
KEY = "sk-test-SECRET-0123456789"


@pytest.fixture(scope="module", autouse=True)
def _no_model_list_fetch_running():
    """OpenRouter Vision asks for its model list when it is imported. That must be over before a test changes state."""
    deadline = time.monotonic() + sum(orv.LIST_TIMEOUT) + 5
    while orv._INFLIGHT is not None and time.monotonic() < deadline:
        time.sleep(0.01)
    assert orv._INFLIGHT is None


@pytest.fixture(autouse=True)
def _no_real_keys(monkeypatch, tmp_path):
    """No key from the environment or from a key file in the repository, whatever the machine has."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(cv, "KEY_FILE", str(tmp_path / "no_such_claude_key.txt"))
    monkeypatch.setattr(orv, "KEY_FILE", str(tmp_path / "no_such_or_key.txt"))


def _frames(n=1, size=8, value=None):
    if value is not None:
        return torch.full((n, size, size, 3), value)
    return torch.rand(n, size, size, 3)


# =====================================================================================================
# Claude Vision: key, client, model list
# =====================================================================================================
def test_claude_key_order_widget_env_file(monkeypatch, tmp_path):
    keyfile = tmp_path / "anthropic_api_key.txt"
    keyfile.write_text("\n\n  file-key  \nsecond line\n", encoding="utf-8-sig")
    monkeypatch.setattr(cv, "KEY_FILE", str(keyfile))
    assert cv._resolve_key("") == "file-key"  # first non-empty line, stripped, BOM removed
    monkeypatch.setenv("ANTHROPIC_API_KEY", "  env-key ")
    assert cv._resolve_key("") == "env-key"
    assert cv._resolve_key("  widget-key ") == "widget-key"
    assert cv._resolve_key(None) == "env-key"


def test_claude_no_key_anywhere_is_empty(monkeypatch, tmp_path):
    assert cv._resolve_key("") == ""
    empty = tmp_path / "empty.txt"
    empty.write_text("\n  \n")
    monkeypatch.setattr(cv, "KEY_FILE", str(empty))
    assert cv._key_from_file() == ""


def test_claude_missing_package_message(monkeypatch):
    monkeypatch.setitem(sys.modules, "anthropic", None)  # makes `import anthropic` raise ImportError
    with pytest.raises(RuntimeError, match="pip install anthropic"):
        cv._import_anthropic()


def test_claude_make_client_passes_key_only_when_there_is_one(monkeypatch):
    made = []

    class _Client:
        def __init__(self, **kwargs):
            made.append(kwargs)

    monkeypatch.setitem(sys.modules, "anthropic", types.SimpleNamespace(Anthropic=_Client))
    cv._make_client("", timeout=5.0)
    cv._make_client(KEY, max_retries=0)
    assert made == [{"timeout": 5.0}, {"api_key": KEY, "max_retries": 0}]  # no key: the SDK looks for its own


def _fake_anthropic_models(monkeypatch, listing):
    class _Models:
        def list(self, limit=100):
            return listing() if callable(listing) else iter(listing)

    class _Client:
        def __init__(self, **kwargs):
            self.models = _Models()

    monkeypatch.setitem(sys.modules, "anthropic", types.SimpleNamespace(Anthropic=_Client))
    _new_model_list(monkeypatch)


def _new_model_list(monkeypatch):
    monkeypatch.setattr(cv, "_MODELS", cv.llm_common.ModelList(cv._fetch_models))


def test_claude_model_list_filters_dedupes_and_puts_default_first(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    ids = ["claude-haiku-5-5", "not-claude", "claude-haiku-5-5", "claude-opus-5-5", 5, "claude-sonnet-5-5"]
    _fake_anthropic_models(monkeypatch, [types.SimpleNamespace(id=i) for i in ids])
    models = cv.get_models()
    assert models == ["claude-opus-5-5", "claude-haiku-5-5", "claude-sonnet-5-5"]
    models.append("changed by the caller")
    _no_client(monkeypatch)
    assert cv.get_models() == models[:-1]  # fetched once per run: cached, and a copy


def _no_client(monkeypatch):
    monkeypatch.setattr(cv, "_make_client", lambda *a, **k: pytest.fail("no request may be sent"))


def test_claude_model_list_falls_back_without_key_or_on_error(monkeypatch):
    _fake_anthropic_models(monkeypatch, lambda: (_ for _ in ()).throw(OSError("offline")))
    assert cv.get_models() == [cv.DEFAULT_MODEL] + [m for m in cv.FALLBACK_MODELS if m != cv.DEFAULT_MODEL]
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)  # a key, but the call fails
    assert cv.get_models()[0] == cv.DEFAULT_MODEL and "claude-haiku-5-5" in cv.get_models()


def test_claude_model_list_stops_at_300(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    _fake_anthropic_models(monkeypatch, (types.SimpleNamespace(id=f"claude-x-{i}") for i in range(1000)))
    assert len(cv.get_models()) == 301  # 300 listed + the default put in front


def test_claude_input_types_and_validate(monkeypatch):
    monkeypatch.setattr(cv, "get_models", lambda: ["claude-opus-5-5"])
    spec = cv.RulZClaudeVision.INPUT_TYPES()
    assert spec["required"]["model"][0] == ["claude-opus-5-5"]
    assert spec["required"]["max_tokens"][1]["default"] == 16000
    assert cv.RulZClaudeVision.VALIDATE_INPUTS(None) is True
    assert cv.RulZClaudeVision.VALIDATE_INPUTS(["claude-future-9"]) is True  # a model missing from the list still runs
    assert cv.RulZClaudeVision.VALIDATE_INPUTS("gpt-4") != True  # noqa: E712
    assert cv.RulZClaudeVision.VALIDATE_INPUTS(["gpt-4"]) != True  # noqa: E712


# =====================================================================================================
# Claude Vision: thinking plan
# =====================================================================================================
@pytest.mark.parametrize("model,expected", [
    ("claude-opus-5-5", False), ("claude-opus-5-5-20261101", False), ("claude-opus-5", False),
    ("claude-opus-4-6", False), ("claude-sonnet-4-6", False), ("claude-opus-4-8", False),
    ("claude-opus-4-5", True), ("claude-sonnet-4-5", True), ("claude-haiku-4-5-20251001", True),
    ("claude-opus-4-1-20250805", True), ("claude-opus-4-20250514", True), ("claude-3-5-sonnet-20241022", True),
    ("claude-3-opus-20240229", True), ("claude-instant-1.2", True), ("claude-fable-5-2", False),
])
def test_is_legacy(model, expected):
    assert cv._is_legacy(model) is expected


@pytest.mark.parametrize("model,level,thinking,effort", [
    # adaptive thinking with the effort, on current models
    ("claude-opus-5-5", "high", {"type": "adaptive", "display": "summarized"}, "high"),
    ("claude-fable-5-2", "max", {"type": "adaptive", "display": "summarized"}, "max"),
    ("claude-sonnet-5-5", "xhigh", {"type": "adaptive", "display": "summarized"}, "xhigh"),
    # "off" is bent where the model cannot switch thinking off
    ("claude-sonnet-5-5", "off", {"type": "between_tools"}, "low"),
    ("claude-haiku-5-5", "off", {"type": "disabled"}, "low"),
    ("claude-opus-5", "off", {"type": "disabled"}, "low"),
    ("claude-opus-4-8", "off", {"type": "disabled"}, "low"),
    ("claude-sonnet-5", "off", {"type": "disabled"}, "low"),
    ("claude-opus-4-6", "off", {"type": "disabled"}, None),
    ("claude-sonnet-4-6", "medium", {"type": "adaptive", "display": "summarized"}, "medium"),
    ("claude-opus-5-5", "off", {"type": "adaptive", "display": "summarized"}, "low"),
])
def test_thinking_plan_current_models(model, level, thinking, effort):
    plan = cv._thinking_plan(model, level, 1000)
    assert plan[0] == thinking and plan[1] == effort and plan[2] == 1000


def test_thinking_plan_notes_when_a_setting_is_bent():
    assert "off is not available on Opus 5.5; used low" in cv._thinking_plan("claude-opus-5-5", "off", 10)[3]
    assert "off is not available on Fable 5.2" in cv._thinking_plan("claude-fable-5-2", "off", 10)[3][0]
    thinking, effort, _, notes = cv._thinking_plan("claude-opus-4-6", "xhigh", 10)
    assert effort == "high" and "xhigh is not available" in notes[0]


def test_thinking_plan_legacy_models_take_a_budget_below_max_tokens():
    thinking, effort, tokens, notes = cv._thinking_plan("claude-sonnet-4-5", "medium", 20000)
    assert (thinking, effort, tokens, notes) == ({"type": "enabled", "budget_tokens": 8000}, None, 20000, [])
    thinking, effort, tokens, notes = cv._thinking_plan("claude-sonnet-4-5", "high", 1000)
    assert thinking["budget_tokens"] == 16000 and tokens == 16000 + 4096 and "raised" in notes[0]
    assert cv._thinking_plan("claude-sonnet-4-5", "off", 1000) == (None, None, 1000, [])
    # the budget must always stay under max_tokens, or the API answers HTTP 400
    for level in ("low", "medium", "high", "xhigh", "max"):
        for limit in (1, 2048, 8000, 32000, 100000):
            t, _, m, _ = cv._thinking_plan("claude-opus-4-5", level, limit)
            assert t["budget_tokens"] < m


def test_thinking_plan_haiku_45_output_cap():
    thinking, _, tokens, notes = cv._thinking_plan("claude-haiku-4-5", "low", 100000)
    assert tokens == cv.HAIKU_45_MAX_OUTPUT and "64000" in notes[0] and thinking["budget_tokens"] == 2048
    assert cv._thinking_plan("claude-haiku-4-5-20251001", "off", 100000)[2] == 64000
    assert cv._thinking_plan("claude-opus-4-5", "off", 100000)[2] == 100000  # only Haiku is capped


def test_pretty_model_names():
    assert cv._pretty("claude-opus-5-5") == "Opus 5.5"
    assert cv._pretty("claude-fable-5-2-20261101") == "Fable 5.2"
    assert cv._pretty("claude-mythos-6") == "Mythos 6"
    assert cv._pretty("weird") == "weird"


# =====================================================================================================
# Claude Vision: image encoding
# =====================================================================================================
def _decode(block):
    assert block["type"] == "image" and block["source"]["type"] == "base64"
    raw = base64.b64decode(block["source"]["data"], validate=True)
    return block["source"]["media_type"], Image.open(io.BytesIO(raw))


def test_encode_image_png_roundtrip():
    frame = torch.zeros(4, 6, 3)
    frame[..., 0] = 1.0
    media, image = _decode(cv.encode_image(frame))
    assert media == "image/png" and image.size == (6, 4) and image.mode == "RGB"
    assert image.getpixel((0, 0)) == (255, 0, 0)


def test_encode_image_clamps_and_drops_alpha_and_expands_grey():
    rgba = torch.cat([torch.full((2, 2, 3), 2.0), torch.zeros(2, 2, 1)], dim=2)  # out of range, with alpha
    assert _decode(cv.encode_image(rgba))[1].getpixel((0, 0)) == (255, 255, 255)
    grey = torch.full((2, 3, 1), 0.5)
    assert _decode(cv.encode_image(grey))[1].getpixel((0, 0)) == (128, 128, 128)
    grey_alpha = torch.full((2, 3, 2), 0.5)
    assert _decode(cv.encode_image(grey_alpha))[1].size == (3, 2)
    flat = torch.full((2, 3), 0.0)  # no channel axis at all
    assert _decode(cv.encode_image(flat))[1].mode == "RGB"


def test_encode_image_shrinks_to_the_edge_limit():
    media, image = _decode(cv.encode_image(torch.zeros(10, 8100, 3)))
    assert max(image.size) == cv.MAX_EDGE and image.size[1] >= 1
    media, image = _decode(cv.encode_image(torch.zeros(1, 20000, 3)))
    assert image.size == (cv.MAX_EDGE, 1)  # never a zero-sized edge


def test_encode_image_exact_limit_is_not_resized():
    assert _decode(cv.encode_image(torch.zeros(2, cv.MAX_EDGE, 3)))[1].size == (cv.MAX_EDGE, 2)


def test_encode_image_falls_back_to_jpeg_and_shrinks_under_the_size_limit(monkeypatch):
    monkeypatch.setattr(cv, "MAX_IMAGE_B64", 3000)
    torch.manual_seed(0)
    block = cv.encode_image(torch.rand(128, 128, 3))  # noise: a big PNG and a big JPEG
    media, image = _decode(block)
    assert media == "image/jpeg" and len(block["source"]["data"]) <= 3000
    assert image.size[0] < 128  # it was made smaller to fit


# =====================================================================================================
# Claude Vision: ask_claude (request and answer)
# =====================================================================================================
def _final(text="the answer", thinking="", stop="end_turn", model="claude-opus-5-5", usage=(11, 7), blocks=None):
    content = blocks if blocks is not None else []
    if blocks is None:
        if thinking:
            content.append(types.SimpleNamespace(type="thinking", thinking=thinking))
        content.append(types.SimpleNamespace(type="text", text=text))
    return types.SimpleNamespace(content=content, stop_reason=stop, model=model, stop_details=None,
                                 usage=types.SimpleNamespace(input_tokens=usage[0], output_tokens=usage[1]) if usage else None)


class _FakeStream:
    def __init__(self, final, events=3, raises=None):
        self.final, self.events, self.raises = final, events, raises

    def __enter__(self):
        if self.raises:
            raise self.raises
        return self

    def __exit__(self, *exc):
        return False

    def __iter__(self):
        return iter(range(self.events))

    def get_final_message(self):
        return self.final


class _FakeClient:
    def __init__(self, final=None, raises=None, events=3):
        self.calls = []
        self.final, self.raises, self.events = final or _final(), raises, events
        outer = self

        def opener(which):
            def open_stream(**request):
                outer.calls.append((which, request))
                return _FakeStream(outer.final, outer.events, outer.raises)
            return open_stream
        self.messages = types.SimpleNamespace(stream=opener("plain"))
        self.beta = types.SimpleNamespace(messages=types.SimpleNamespace(stream=opener("beta")))


def _img_block(data="AAAA", media="image/png"):
    return {"type": "image", "source": {"type": "base64", "media_type": media, "data": data}}


def test_ask_claude_request_shape_and_answer():
    client = _FakeClient(_final("hello", thinking="musing"))
    text, thoughts, status = cv.ask_claude(client, "claude-opus-4-6", "high", "be brief", "what is it?",
                                           [_img_block("QUJD")], 2000)
    (which, request), = client.calls
    assert which == "plain"
    assert request["model"] == "claude-opus-4-6" and request["max_tokens"] == 2000
    assert request["system"] == "be brief"
    assert request["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert request["output_config"] == {"effort": "high"}
    # images first, the prompt last
    assert request["messages"] == [{"role": "user", "content": [_img_block("QUJD"),
                                                                {"type": "text", "text": "what is it?"}]}]
    assert "betas" not in request and "temperature" not in request
    assert (text, thoughts) == ("hello", "musing")
    assert "claude-opus-5-5 (asked for claude-opus-4-6)" in status and "effort high" in status
    assert "11 tokens in, 7 out" in status


def test_ask_claude_leaves_out_empty_system_prompt_and_prompt_and_off_thinking():
    client = _FakeClient(_final(model="claude-sonnet-4-5"))
    cv.ask_claude(client, "claude-sonnet-4-5", "off", "", "", [_img_block()], 500)
    request = client.calls[0][1]
    assert "system" not in request and "thinking" not in request and "output_config" not in request
    assert request["messages"][0]["content"] == [_img_block()]  # no empty text block, which the API rejects


def test_ask_claude_fallback_models_use_the_beta_stream():
    client = _FakeClient()
    cv.ask_claude(client, "claude-opus-5-5", "low", "", "x", [], 100)
    cv.ask_claude(client, "claude-sonnet-5-5-20261101", "low", "", "x", [], 100)
    cv.ask_claude(client, "claude-haiku-5-5", "low", "", "x", [], 100)
    assert [w for w, _ in client.calls] == ["beta", "beta", "plain"]
    beta = client.calls[0][1]
    assert beta["betas"] == [cv.FALLBACK_BETA] and beta["fallbacks"] == "default"


def test_ask_claude_status_notes_and_truncation():
    client = _FakeClient(_final("part", stop="max_tokens", model="claude-sonnet-4-5"))
    text, _, status = cv.ask_claude(client, "claude-sonnet-4-5", "high", "", "x", [], 10)
    assert text == "part" and "cut off at max_tokens" in status and "raised to" in status
    assert client.calls[0][1]["max_tokens"] == 16000 + 4096


def test_ask_claude_joins_text_blocks_and_ignores_others():
    blocks = [types.SimpleNamespace(type="thinking", thinking="a"), types.SimpleNamespace(type="text", text="One "),
              types.SimpleNamespace(type="tool_use"), types.SimpleNamespace(type="thinking", thinking=""),
              types.SimpleNamespace(type="text", text="two"), types.SimpleNamespace(type="thinking", thinking="b")]
    client = _FakeClient(_final(blocks=blocks, usage=None))
    text, thoughts, status = cv.ask_claude(client, "claude-opus-5-5", "low", "", "x", [], 10)
    assert text == "One two" and thoughts == "a\n\nb" and "tokens" not in status


def test_ask_claude_empty_answer_comes_back_empty():
    client = _FakeClient(_final(blocks=[]))
    assert cv.ask_claude(client, "claude-opus-5-5", "low", "", "x", [], 10)[:2] == ("", "")


def test_ask_claude_refusal_is_an_error_with_the_reason():
    final = _final("", stop="refusal")
    final.stop_details = types.SimpleNamespace(category="cyber", explanation="not allowed")
    with pytest.raises(RuntimeError, match=r"declined.*category cyber: not allowed"):
        cv.ask_claude(_FakeClient(final), "claude-opus-5-5", "low", "", "x", [], 10)
    with pytest.raises(RuntimeError, match="category unspecified: no explanation given"):
        cv.ask_claude(_FakeClient(_final("", stop="refusal")), "claude-opus-5-5", "low", "", "x", [], 10)


class _FakeAnthropicError(Exception):
    """Stand-ins for the SDK's exception classes, with the same family tree (so no SDK version matters)."""

    def __init__(self, message="", status_code=None):
        super().__init__(message)
        self.message, self.status_code = message, status_code


def _fake_sdk():
    ns = types.SimpleNamespace()
    ns.APIError = type("APIError", (_FakeAnthropicError,), {})
    ns.APIStatusError = type("APIStatusError", (ns.APIError,), {})
    for name in ("AuthenticationError", "PermissionDeniedError", "NotFoundError", "RateLimitError", "BadRequestError",
                 "InternalServerError"):
        setattr(ns, name, type(name, (ns.APIStatusError,), {}))
    ns.APIConnectionError = type("APIConnectionError", (ns.APIError,), {})
    ns.APITimeoutError = type("APITimeoutError", (ns.APIConnectionError,), {})
    return ns


@pytest.fixture(autouse=True)
def anthropic(monkeypatch):
    sdk = _fake_sdk()
    monkeypatch.setitem(sys.modules, "anthropic", sdk)
    return sdk


def _api_error(cls, status, message="nope"):
    return cls(message, status)


@pytest.mark.parametrize("make,match", [
    (lambda a: _api_error(a.PermissionDeniedError, 403, "no access"), r"may not use .*permission denied.*no access"),
    (lambda a: _api_error(a.NotFoundError, 404, "no such model"), r"no model called .*not found.*no such model"),
    (lambda a: _api_error(a.RateLimitError, 429), r"rate limiting"),
    (lambda a: _api_error(a.BadRequestError, 400, "bad field"), r"refused the request .* invalid: bad field"),
    (lambda a: _api_error(a.InternalServerError, 500, "boom"), r"HTTP 500\): boom"),
    (lambda a: a.APIConnectionError("x"), r"Could not reach the Claude API"),
    (lambda a: a.APITimeoutError("x"), r"timed out"),
])
def test_ask_claude_maps_errors_to_clear_messages(anthropic, make, match):
    client = _FakeClient(raises=make(anthropic))
    with pytest.raises(RuntimeError, match=match):
        cv.ask_claude(client, "claude-opus-5-5", "low", "", "x", [], 10)
    assert len(client.calls) == 1  # one request: the node does no retrying of its own


def test_ask_claude_auth_error_never_repeats_the_servers_text_or_the_key(anthropic):
    err = _api_error(anthropic.AuthenticationError, 401, f"invalid x-api-key {KEY}")
    with pytest.raises(RuntimeError) as info:
        cv.ask_claude(_FakeClient(raises=err), "claude-opus-5-5", "low", "", "x", [], 10)
    assert KEY not in str(info.value) and "ANTHROPIC_API_KEY" in str(info.value)


def test_ask_claude_missing_credentials_typeerror_is_explained():
    err = TypeError('"Could not resolve authentication method. Expected one of api_key or auth_token"')
    with pytest.raises(RuntimeError, match="credentials"):
        cv.ask_claude(_FakeClient(raises=err), "claude-opus-5-5", "low", "", "x", [], 10)
    with pytest.raises(TypeError, match="unrelated"):
        cv.ask_claude(_FakeClient(raises=TypeError("unrelated bug")), "claude-opus-5-5", "low", "", "x", [], 10)


def test_ask_claude_cancel_stops_the_stream(monkeypatch):
    mm = sys.modules["comfy.model_management"]
    seen, read, closed = [], [], threading.Event()

    def interrupted():
        seen.append(1)
        if len(seen) >= 3:
            raise mm.InterruptProcessingException()

    class _SlowStream(_FakeStream):
        def __iter__(self):
            for event in range(200):
                time.sleep(0.02)
                read.append(event)
                yield event

        def __exit__(self, *exc):
            closed.set()
            return False

    client = _FakeClient()
    client.beta.messages.stream = lambda **request: _SlowStream(_final())
    monkeypatch.setattr(mm, "throw_exception_if_processing_interrupted", interrupted)
    with pytest.raises(mm.InterruptProcessingException):
        cv.ask_claude(client, "claude-opus-5-5", "low", "", "x", [], 10)
    assert len(seen) == 3  # checked before the request and while Claude writes: it stopped at the first Cancel
    assert closed.wait(2) and len(read) < 100  # and the request thread stopped reading too


# =====================================================================================================
# Claude Vision: the node
# =====================================================================================================
@pytest.fixture
def claude_node(monkeypatch):
    sent, clients = [], []
    monkeypatch.setattr(cv, "_make_client", lambda key="": clients.append(key) or object())
    monkeypatch.setattr(cv, "encode_image", lambda frame: {"frame": round(float(frame.mean()), 3)})
    monkeypatch.setattr(cv, "ask_claude", lambda client, model, level, system, prompt, blocks, tokens:
                        sent.append(dict(model=model, level=level, system=system, prompt=prompt, blocks=blocks,
                                         tokens=tokens)) or (f"A:{prompt}", f"T:{prompt}", "status"))
    node = cv.RulZClaudeVision()
    base = dict(model=["claude-opus-5-5"], thinking=["low"], system_prompt=[""], prompt=["hi"], max_tokens=[100], seed=[0])
    return node, sent, clients, base


def test_claude_node_all_images_in_one_request(claude_node):
    node, sent, clients, base = claude_node
    out = node.ask(**{**base, "image": [_frames(3, value=0.5)], "api_key": [" widget "]})
    assert len(sent) == 1 and len(sent[0]["blocks"]) == 3 and sent[0]["tokens"] == 100
    assert out["result"] == (["A:hi"], ["T:hi"]) and clients == [" widget "]


def test_claude_node_one_answer_per_image(claude_node):
    node, sent, _, base = claude_node
    images = torch.stack([torch.full((4, 4, 3), v) for v in (0.1, 0.2, 0.3)])
    out = node.ask(**{**base, "image": [images], "image_mode": [cv.IMAGE_MODES[1]]})
    assert [s["blocks"] for s in sent] == [[{"frame": 0.1}], [{"frame": 0.2}], [{"frame": 0.3}]]
    assert len(out["result"][0]) == 3 and out["ui"]["generated"] == out["result"][0]


def test_claude_node_prompt_list_pairs_with_images_and_repeats_the_last_item(claude_node):
    node, sent, clients, base = claude_node
    node.ask(**{**base, "prompt": ["a", "b", "c"], "system_prompt": ["s1", "s2"], "image": [_frames(1, value=0.2)]})
    assert [(s["prompt"], s["system"]) for s in sent] == [("a", "s1"), ("b", "s2"), ("c", "s2")]
    assert all(s["blocks"] == [{"frame": 0.2}] for s in sent)
    assert len(clients) == 1  # one client for the whole run


def test_claude_node_text_only_and_blank_prompt_with_image(claude_node):
    node, sent, _, base = claude_node
    node.ask(**base)
    assert sent[0]["blocks"] == []
    node.ask(**{**base, "prompt": ["  "], "image": [_frames(1)]})
    assert sent[1]["prompt"] == ""  # an image alone is a valid question


@pytest.mark.parametrize("override,match", [
    ({"model": ["gpt-4"]}, "starts with claude-"),
    ({"model": [""]}, "starts with claude-"),
    ({"prompt": [" "]}, "needs a prompt or an image"),
    ({"prompt": ["ok", ""]}, "needs a prompt or an image"),
])
def test_claude_node_rejects_bad_input_before_any_request(claude_node, override, match):
    node, sent, clients, base = claude_node
    with pytest.raises(ValueError, match=match):
        node.ask(**{**base, **override})
    assert sent == [] and clients == []


def test_claude_node_too_many_images_in_one_request(claude_node):
    node, sent, _, base = claude_node
    with pytest.raises(ValueError, match="at most 100 images"):
        node.ask(**{**base, "image": [_frames(cv.MAX_IMAGES + 1, size=2)]})
    assert sent == []
    node.ask(**{**base, "image": [_frames(cv.MAX_IMAGES + 1, size=2)], "image_mode": [cv.IMAGE_MODES[1]]})
    assert len(sent) == cv.MAX_IMAGES + 1  # per image there is no limit


def test_claude_node_end_to_end_with_real_encoding_and_fake_client(monkeypatch):
    client = _FakeClient(_final("seen"))
    monkeypatch.setattr(cv, "_make_client", lambda key="": client)
    out = cv.RulZClaudeVision().ask(model=["claude-opus-4-6"], thinking=["medium"], system_prompt=["sys"],
                                    prompt=["describe"], max_tokens=[300], seed=[1], image=[_frames(2)])
    request = client.calls[0][1]
    blocks = request["messages"][0]["content"]
    assert [b["type"] for b in blocks] == ["image", "image", "text"]
    assert all(_decode(b)[0] == "image/png" for b in blocks[:2])
    assert out["result"][0] == ["seen"]


# =====================================================================================================
# OpenRouter: key, model list, metadata
# =====================================================================================================
def test_openrouter_key_order_and_file(monkeypatch, tmp_path):
    keyfile = tmp_path / "openrouter_api_key.txt"
    keyfile.write_text("\n sk-or-file \n", encoding="utf-8-sig")
    monkeypatch.setattr(orv, "KEY_FILE", str(keyfile))
    assert orv._resolve_key("") == "sk-or-file"
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-env")
    assert orv._resolve_key("") == "sk-or-env"
    assert orv._checked_key(" sk-or-widget ") == "sk-or-widget"


def test_openrouter_missing_key_message():
    with pytest.raises(RuntimeError, match="No OpenRouter API key found"):
        orv._checked_key("")


@pytest.mark.parametrize("bad", ["sk or key", "sk-or-\u00e9\u00e8", "sk-or-key\u2028x", "sk-or-\tx"])
def test_openrouter_unsendable_key_is_refused_without_quoting_it(bad):
    with pytest.raises(RuntimeError) as info:
        orv._checked_key(bad)
    assert bad.strip() not in str(info.value) and "cannot be sent" in str(info.value)


def _entry(model_id, inputs=("text", "image"), outputs=("text",), **extra):
    return {"id": model_id, "architecture": {"input_modalities": list(inputs), "output_modalities": list(outputs)}, **extra}


def test_parse_models_filters_sorts_and_keeps_metadata():
    payload = {"data": [
        _entry("zeta/m"), _entry("Alpha/m"), _entry("text/only", inputs=("text",)), _entry("a/img-gen", outputs=("image",)),
        _entry("openrouter/auto", outputs=("text", "image")), _entry("x/y:batch"), _entry(orv.DEFAULT_MODEL),
        {"id": "no/arch"}, {"id": "  "}, {"id": 5}, "junk", None, _entry("beta/m"), _entry("zeta/m"),
        {"id": "bad/arch", "architecture": {"input_modalities": "image"}},
    ]}
    meta, ids = orv._parse_models(payload)
    assert ids == [orv.DEFAULT_MODEL, "Alpha/m", "beta/m", "openrouter/auto", "zeta/m"]
    assert "text/only" in meta and "no/arch" in meta and "x/y:batch" in meta  # metadata of every model is kept
    assert "  " not in meta


@pytest.mark.parametrize("payload", [None, [], {}, {"data": "x"}, {"data": []}, {"data": [1, None]}])
def test_parse_models_rejects_an_unusable_list(payload):
    with pytest.raises(ValueError):
        orv._parse_models(payload)


@pytest.fixture
def model_list(monkeypatch):
    """A clean model-list state; the fetch thread of a test is waited for before the state is restored."""
    for name, value in (("_META", {}), ("_DROPDOWN", None), ("_INFLIGHT", None), ("_NEXT_TRY", 0.0),
                        ("_INPUT_TYPES_WAITED", False)):
        monkeypatch.setattr(orv, name, value)
    yield
    deadline = time.monotonic() + 5
    while orv._INFLIGHT is not None and time.monotonic() < deadline:
        time.sleep(0.01)
    assert orv._INFLIGHT is None


class _GetResponse:
    def __init__(self, status=200, payload=None, bad_json=False):
        self.status_code, self.payload, self.bad_json = status, payload, bad_json

    def json(self):
        if self.bad_json:
            raise ValueError("not json")
        return self.payload


def test_get_models_fetches_once_and_keeps_the_list(model_list, monkeypatch):
    calls = []

    def fake_get(url, **kwargs):
        calls.append((url, kwargs))
        return _GetResponse(payload={"data": [_entry("b/m"), _entry("a/m", supported_parameters=["seed"])]})

    monkeypatch.setattr(orv.requests, "get", fake_get)
    assert orv.get_models(wait=5) == [orv.DEFAULT_MODEL, "a/m", "b/m"]
    assert orv.get_models(wait=5) == [orv.DEFAULT_MODEL, "a/m", "b/m"]
    assert len(calls) == 1
    url, kwargs = calls[0]
    assert url == orv.BASE_URL + "/models" and kwargs["allow_redirects"] is False
    assert "headers" not in kwargs  # the list needs no key and sends none
    assert orv._params(orv._meta_for("a/m")) == {"seed"}
    assert orv._meta_for("a/m:free")["id"] == "a/m"  # a :suffix falls back to the plain id
    assert orv._meta_for("nope/x") is None


@pytest.mark.parametrize("response", [_GetResponse(503), _GetResponse(bad_json=True), _GetResponse(payload={"data": []}),
                                      OSError("offline")])
def test_get_models_failure_uses_the_fixed_list_and_waits_before_trying_again(model_list, monkeypatch, response):
    calls = []

    def fake_get(url, **kwargs):
        calls.append(1)
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(orv.requests, "get", fake_get)
    assert orv.get_models(wait=5) == orv.FALLBACK_MODELS
    assert orv._NEXT_TRY > time.monotonic() + orv.LIST_RETRY - 10
    assert orv.get_models(wait=5) == orv.FALLBACK_MODELS
    assert len(calls) == 1  # not hammered: the next try is five minutes away


def test_get_models_returns_the_fixed_list_when_the_fetch_is_slow_and_keeps_the_late_list(model_list, monkeypatch):
    release = threading.Event()

    def slow_get(url, **kwargs):
        release.wait(5)
        return _GetResponse(payload={"data": [_entry("late/m")]})

    monkeypatch.setattr(orv.requests, "get", slow_get)
    polled = []
    assert orv.get_models(wait=0.25, poll=lambda: polled.append(1)) == orv.FALLBACK_MODELS
    assert polled  # the caller's Cancel check ran while waiting
    release.set()
    assert orv.get_models(wait=5) == [orv.DEFAULT_MODEL, "late/m"]


def test_metadata_helpers():
    assert orv._params(None) is None and orv._params({"supported_parameters": "seed"}) is None
    assert orv._params({"supported_parameters": ["seed", 5, "temperature"]}) == {"seed", "temperature"}
    assert orv._has_image_input(None) is True and orv._has_image_input({}) is True
    assert orv._has_image_input({"architecture": {"input_modalities": ["text"]}}) is False
    assert orv._has_image_input({"architecture": {"input_modalities": ["text", "image"]}}) is True


# =====================================================================================================
# OpenRouter: what is sent
# =====================================================================================================
def _meta(params=("max_tokens", "temperature", "seed", "reasoning"), reasoning=None, **extra):
    meta = {"id": "p/model", "supported_parameters": list(params), "architecture": {"input_modalities": ["text", "image"]}}
    if reasoning is not None:
        meta["reasoning"] = reasoning
    meta.update(extra)
    return meta


def test_build_request_without_metadata_sends_everything():
    body, label, notes = orv._build_request("p/model", None, "high", "be brief", "describe",
                                            [_img_block("QUJD", "image/jpeg")], 500, 0.7, 2**40 + 5, "any provider")
    assert body == {
        "model": "p/model", "stream": True, "max_tokens": 500, "temperature": 0.7, "seed": (2**40 + 5) & 0x7FFFFFFF,
        "reasoning": {"effort": "high"},
        "messages": [{"role": "system", "content": "be brief"},
                     {"role": "user", "content": [{"type": "text", "text": "describe"},
                                                  {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,QUJD"}}]}]}
    assert label == "high" and notes == []


def test_build_request_leaves_out_empty_parts_and_default_temperature():
    body, _, _ = orv._build_request("p/m", None, "off", "", "", [_img_block()], 10, -1.0, 3, "any provider")
    assert body["messages"] == [{"role": "user", "content": [{"type": "image_url",
                                                              "image_url": {"url": "data:image/png;base64,AAAA"}}]}]
    assert "temperature" not in body and body["reasoning"] == {"effort": "none"}
    assert body["seed"] == 3 and "provider" not in body
    body, _, _ = orv._build_request("p/m", None, "off", "", "x", [], 10, 0.0, 0, "any provider")
    assert body["temperature"] == 0.0  # 0 is a real temperature, only -1 means "the model's own"


@pytest.mark.parametrize("policy,provider", [
    ("any provider", None), ("no training on data", {"data_collection": "deny"}),
    ("zero data retention", {"data_collection": "deny", "zdr": True})])
def test_build_request_data_policy(policy, provider):
    body, _, _ = orv._build_request("p/m", None, "low", "", "x", [], 10, -1, 0, policy)
    assert body.get("provider") == provider
    if provider:
        body["provider"]["zdr"] = "changed"
        assert orv.PROVIDER_FOR_POLICY[policy] != body["provider"]  # a copy was sent, the table stays intact


def test_build_request_leaves_out_what_the_model_does_not_take():
    meta = _meta(params=("max_completion_tokens",))
    body, label, notes = orv._build_request("p/model", meta, "medium", "", "x", [], 100, 0.5, 1, "any provider")
    assert "max_tokens" not in body and body["max_completion_tokens"] == 100
    assert "temperature" not in body and "seed" not in body and "reasoning" not in body
    assert any("temperature not sent" in n for n in notes) and any("seed not sent" in n for n in notes)
    assert any("no thinking" in n for n in notes) and label == "off"


def test_build_request_lowers_max_tokens_to_the_model_limit():
    meta = _meta(top_provider={"max_completion_tokens": 4096})
    body, _, notes = orv._build_request("p/model", meta, "off", "", "x", [], 16000, -1, 0, "any provider")
    assert body["max_tokens"] == 4096 and "lowered to 4096" in notes[0]
    for odd in (None, 0, -5, True, "x", float("nan"), 99999):
        meta = _meta(top_provider={"max_completion_tokens": odd})
        assert orv._build_request("p/model", meta, "off", "", "x", [], 16000, -1, 0, "any provider")[0]["max_tokens"] == 16000


@pytest.mark.parametrize("meta,level,reasoning,label,note", [
    (None, "medium", {"effort": "medium"}, "medium", None),
    (None, "off", {"effort": "none"}, "off", None),
    (_meta(params=("seed",)), "high", None, "off", "has no thinking"),
    (_meta(params=("seed",)), "off", None, "off", None),
    (_meta(params=("reasoning",)), "off", None, "default", "picks the model"),
    (_meta(params=("reasoning",)), "high", {"effort": "high"}, "high", None),
    (_meta(reasoning={"mandatory": True}), "off", None, "default", "cannot be turned off"),
    (_meta(reasoning={}), "off", {"enabled": False}, "off", None),
    (_meta(reasoning={}), "max", {"effort": "max"}, "max", None),
    (_meta(reasoning={"supported_efforts": ["low", "high"]}), "medium", {"effort": "low"}, "low", "used low"),  # tie: lower
    (_meta(reasoning={"supported_efforts": ["low", "medium", "high"]}), "xhigh", {"effort": "high"}, "high", "used high"),
    (_meta(reasoning={"supported_efforts": ["low", "medium", "high"]}), "high", {"effort": "high"}, "high", None),
    (_meta(reasoning={"supported_efforts": ["none", "low"]}), "off", {"effort": "none"}, "off", None),
    (_meta(reasoning={"supported_efforts": ["low"]}), "off", {"enabled": False}, "off", None),
    (_meta(reasoning={"supported_efforts": ["medium", "high"], "mandatory": True}), "off", {"effort": "medium"}, "medium",
     "off is not available"),
    (_meta(reasoning={"supported_efforts": ["none"], "mandatory": True}), "off", None, "default", "lists no effort"),
    (_meta(reasoning={"supported_efforts": ["none"]}), "high", None, "default", "accepts no thinking level but off"),
    (_meta(reasoning={"supported_efforts": ["minimal", "low"]}), "max", {"effort": "low"}, "low", "used low"),
])
def test_reasoning_plan(meta, level, reasoning, label, note):
    got, got_label, notes = orv._reasoning_plan(meta, level)
    assert (got, got_label) == (reasoning, label)
    assert (note is None and notes == []) or (note and note in notes[0])


def test_positive_int():
    assert orv._positive_int(5.9) == 5 and orv._positive_int(1) == 1
    for bad in (0, 0.5, -1, True, None, "5", float("inf"), float("nan")):
        assert orv._positive_int(bad) is None


# =====================================================================================================
# OpenRouter: reading errors and answers
# =====================================================================================================
def test_short_strips_tags_and_cuts_long_text():
    assert orv._short("<html><style>x{}</style><body>Bad\n gateway</body></html>") == "Bad gateway"
    assert orv._short("a" * 500, 20) == "a" * 20 + "..."
    assert orv._short("fine") == "fine"


def test_short_keeps_comparison_signs_in_a_message():
    # An error text such as this is not HTML: it must stay readable.
    assert orv._short("max_tokens must be <= 100 and > 0") == "max_tokens must be <= 100 and > 0"


def test_error_text_adds_provider_details_when_they_help():
    err = {"message": "Provider returned error", "metadata": {"provider_name": "Acme", "raw": {"detail": "quota"}}}
    text = orv._error_text(err)
    assert "Provider returned error" in text and "provider Acme" in text and 'provider said: {"detail": "quota"}' in text
    clear = {"message": "Image too large", "metadata": {"provider_name": "Acme", "raw": "ignored raw"}}
    assert "provider said" not in orv._error_text(clear)  # a clear message is not buried under raw text
    flagged = {"message": "Moderation", "metadata": {"reasons": ["violence", "hate"]}}
    assert "flagged for violence, hate" in orv._error_text(flagged)
    assert orv._error_text(None) == "no message given" and orv._error_text("plain") == "plain"
    assert orv._error_text({"metadata": {"raw": "only raw"}}) == "no message given; provider said: only raw"


@pytest.mark.parametrize("status,match", [
    (401, r"did not accept the API key.*\(bad key\)"), (402, r"too little credit.*openrouter.ai/credits"),
    (403, r"refused the request for p/m \(HTTP 403\)"), (404, r"no model or no provider for p/m"),
    (429, r"rate limiting"), (400, r"as invalid \(HTTP 400\)"), (500, r"error for p/m \(HTTP 500\)")])
def test_http_error_messages(status, match):
    err = orv._http_error(status, json.dumps({"error": {"message": "bad key"}}), "p/m", "any provider")
    assert isinstance(err, RuntimeError) and __import__("re").search(match, str(err))


def test_http_error_404_hints_at_the_data_policy_only_when_one_is_set():
    assert "data_policy" not in str(orv._http_error(404, "{}", "p/m", "any provider"))
    assert "data_policy setting 'zero data retention'" in str(orv._http_error(404, "{}", "p/m", "zero data retention"))


def test_http_error_with_html_or_empty_or_odd_bodies():
    html = str(orv._http_error(502, "<html><body><h1>Bad Gateway</h1></body></html>", "p/m", "any provider"))
    assert "Bad Gateway" in html and "<" not in html
    assert "no message given" in str(orv._http_error(500, "", "p/m", "any provider"))
    assert "[1, 2]" in str(orv._http_error(500, "[1, 2]", "p/m", "any provider"))
    assert "nope" in str(orv._http_error(500, json.dumps({"error": "nope"}), "p/m", "any provider"))


def test_transport_errors_never_use_the_exception_text():
    secret = f"Bearer {KEY}"
    for exc, match in ((orv.requests.ConnectionError(secret), "Could not reach OpenRouter"),
                       (orv.requests.ReadTimeout(secret), "did not answer for p/m in time"),
                       (orv.requests.exceptions.ChunkedEncodingError(secret), "broke while p/m was answering"),
                       (ValueError(secret), "failed while talking to OpenRouter \\(ValueError\\)")):
        err = orv._transport_error(exc, "p/m")
        assert KEY not in str(err)
        assert __import__("re").search(match, str(err))


@pytest.mark.parametrize("header,default,expected", [
    ("3", 2.0, 3.0), ("0", 2.0, 0.0), ("999", 2.0, orv.RETRY_AFTER_CAP), (None, 5.0, 5.0), ("-4", 2.0, 2.0),
    ("Wed, 21 Oct 2026 07:28:00 GMT", 2.0, 2.0), ("inf", 2.0, 2.0), ("nan", 2.0, 2.0)])
def test_retry_wait(header, default, expected):
    assert orv._retry_wait(header, default) == expected


@pytest.mark.parametrize("value,expected", [
    (0, "free"), (2.5, "$2.50"), (1, "$1.00"), (0.05, "$0.0500"), (0.0001234, "$0.000123"), (0.5, "$0.5000"),
    (-1, None), (True, None), ("1", None), (None, None), (float("nan"), None), (float("inf"), None)])
def test_cost_text(value, expected):
    assert orv._cost(value) == expected


def test_cost_never_shows_a_tiny_cost_as_zero():
    assert set(orv._cost(1e-13).replace("$", "").replace(".", "")) != {"0"}
    assert orv._cost(1e-13) == "<$0.00000000001"
    assert orv._cost(1e-11) == "$0.000000000010"


def test_answer_feed_collects_text_thinking_and_usage():
    a = orv._Answer("p/m")
    a.feed({"model": "q/served", "provider": "Acme", "choices": [{"delta": {"content": "Hel", "reasoning": "t1"}}]})
    a.feed({"choices": [{"delta": {"content": "lo", "reasoning": "", "reasoning_content": "t2"}}]})
    a.feed({"choices": [{"delta": {"reasoning_details": [
        {"type": "reasoning.text", "text": "t3"}, {"type": "reasoning.summary", "summary": "t4"},
        {"type": "reasoning.encrypted", "data": "xx"}, "junk"]}}]})
    a.feed({"choices": [{"delta": {"content": None, "refusal": "no"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 4}})
    a.feed("junk"), a.feed({"choices": []}), a.feed({"choices": ["x", {"delta": "str"}]})
    assert "".join(a.text) == "Hello" and a.thinking == ["t1", "t2", "t3", "t4"] and a.refusal == ["no"]
    assert (a.model, a.provider, a.finish, a.usage["prompt_tokens"]) == ("q/served", "Acme", "stop", 3)


def test_answer_feed_does_not_double_count_thinking_sent_twice():
    a = orv._Answer("p/m")
    a.feed({"choices": [{"delta": {"reasoning": "same", "reasoning_details": [{"type": "reasoning.text", "text": "same"}]}}]})
    assert a.thinking == ["same"]


def test_answer_feed_whole_reply_uses_the_message_field():
    a = orv._Answer("p/m")
    a.feed({"choices": [{"message": {"content": "whole", "reasoning": "why"}, "finish_reason": "stop"}]}, "message")
    assert a.text == ["whole"] and a.thinking == ["why"]


def test_answer_feed_raises_on_errors_in_the_stream():
    with pytest.raises(RuntimeError, match=r"error while p/m was answering: Overloaded; provider Acme"):
        orv._Answer("p/m").feed({"error": {"message": "Overloaded", "metadata": {"provider_name": "Acme"}}})
    with pytest.raises(RuntimeError, match="stopped with an error"):
        orv._Answer("p/m").feed({"choices": [{"delta": {}, "finish_reason": "error"}]})
    with pytest.raises(RuntimeError, match="answering: it broke"):
        orv._Answer("p/m").feed({"choices": [{"delta": {}, "finish_reason": "error", "error": {"message": "it broke"}}]})


def test_status_line():
    a = orv._Answer("p/m")
    assert orv._status_line("p/m", a, "off", []) == "p/m  |  thinking off"
    a.model, a.provider = "q/served", "Acme"
    a.usage = {"prompt_tokens": 10.0, "completion_tokens": 5, "cost": 0.0025}
    line = orv._status_line("p/m", a, "high", ["a note"])
    assert line == "q/served (asked for p/m)  |  via Acme  |  thinking high  |  10 tokens in, 5 out  |  $0.00250  |  a note"
    a.usage = {"prompt_tokens": "x", "cost": 0}
    assert orv._status_line("q/served", a, "low", []) == "q/served  |  via Acme  |  thinking low  |  free"


# =====================================================================================================
# OpenRouter: the HTTP exchange (Session.post faked)
# =====================================================================================================
class _PostResponse:
    def __init__(self, status=200, lines=(), body=b"", headers=None, stream=True, break_after=None):
        self.status_code = status
        self.headers = {"Content-Type": "text/event-stream"} if stream else {"Content-Type": "application/json"}
        self.headers.update(headers or {})
        self.lines, self.body, self.break_after = list(lines), body, break_after
        self.closed = False

    def iter_content(self, size):
        for i, line in enumerate(self.lines):
            if self.break_after is not None and i >= self.break_after:
                raise orv.requests.exceptions.ChunkedEncodingError(f"cut {KEY}")
            yield line + b"\n"
        if self.body:
            yield self.body

    def close(self):
        self.closed = True


def _sse(*objects, done=True):
    lines = [b": OPENROUTER PROCESSING", b""]
    for obj in objects:
        lines += [b"data: " + (obj if isinstance(obj, bytes) else json.dumps(obj).encode()), b""]
    if done:
        lines += [b"data: [DONE]", b""]
    return lines


def _text_chunks(text="Hello", finish="stop", **extra):
    return [{"model": "q/served", "provider": "Acme", "choices": [{"delta": {"content": text[:2]}}]},
            {"choices": [{"delta": {"content": text[2:]}, "finish_reason": finish}]},
            {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.0025}, **extra}]


@pytest.fixture
def post(monkeypatch):
    """Fake POST answering from a list (the last answer repeats). Retry waits are zero."""
    state = types.SimpleNamespace(calls=[], responses=[])

    def fake_post(_session, url, data=None, headers=None, **kwargs):
        state.calls.append(types.SimpleNamespace(url=url, body=json.load(data), headers=headers, kwargs=kwargs))
        item = state.responses[min(len(state.calls), len(state.responses)) - 1]
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(orv.requests.Session, "post", fake_post)
    monkeypatch.setattr(orv, "RETRY_WAITS", (0.0, 0.0))
    return state


def _ask(post_state=None, meta=None, key=KEY, **kw):
    args = dict(model="p/model", meta=meta, key=key, level="medium", system_prompt="", prompt="what?", images=[],
                max_tokens=100, temperature=-1.0, seed=7, data_policy="any provider")
    args.update(kw)
    return orv.ask_openrouter(**args)


def test_request_happy_path_sends_the_right_http_request(post):
    post.responses = [_PostResponse(lines=_sse(*_text_chunks()))]
    text, thoughts, status = _ask(system_prompt="sys", images=[_img_block("QUJD")], temperature=0.3)
    call, = post.calls
    assert call.url == orv.BASE_URL + "/chat/completions"
    assert call.headers["Authorization"] == f"Bearer {KEY}" and call.headers["Accept"] == "text/event-stream"
    assert call.kwargs["stream"] is True and call.kwargs["allow_redirects"] is False and call.kwargs["timeout"] == orv.TIMEOUT
    assert call.body["model"] == "p/model" and call.body["max_tokens"] == 100 and call.body["temperature"] == 0.3
    assert call.body["seed"] == 7 and call.body["messages"][-1]["content"][1]["image_url"]["url"] == "data:image/png;base64,QUJD"
    assert KEY not in json.dumps(call.body)  # the key travels in the header only
    assert (text, thoughts) == ("Hello", "")
    assert "q/served (asked for p/model)" in status and "via Acme" in status and "10 tokens in, 5 out" in status
    assert status.count("$0.0025") == 1 and KEY not in status


def test_request_collects_thinking_and_ignores_garbage_lines(post):
    lines = _sse({"choices": [{"delta": {"reasoning": "hmm "}}]}, b"{not json", {"choices": [{"delta": {"content": "ok"}}]},
                 {"choices": [{"delta": {"reasoning": "done"}, "finish_reason": "stop"}]}, done=False)
    lines.insert(2, b"event: ping")
    post.responses = [_PostResponse(lines=lines)]
    text, thoughts, _ = _ask()
    assert (text, thoughts) == ("ok", "hmm done")  # the stream ended without [DONE] but with a finish reason


def test_request_non_stream_json_reply(post):
    reply = {"model": "q/m", "choices": [{"message": {"content": "whole answer"}, "finish_reason": "stop"}]}
    post.responses = [_PostResponse(stream=False, body=json.dumps(reply).encode())]
    assert _ask()[0] == "whole answer"
    post.calls.clear()
    post.responses = [_PostResponse(stream=False, body=b"<html>Welcome to a captive portal</html>")]
    with pytest.raises(RuntimeError, match="neither a stream nor JSON: Welcome to a captive portal"):
        _ask()


def test_request_stream_cut_before_a_finish_is_an_error(post):
    post.responses = [_PostResponse(lines=_sse({"choices": [{"delta": {"content": "par"}}]}, done=False))]
    with pytest.raises(RuntimeError, match="ended before p/model finished"):
        _ask()


def test_request_stream_broken_midway_gives_a_message_without_the_key(post):
    post.responses = [_PostResponse(lines=_sse(*_text_chunks()), break_after=1)]
    with pytest.raises(RuntimeError, match="broke while p/model was answering") as info:
        _ask()
    assert KEY not in str(info.value)


def test_request_connection_error_is_clear_and_not_retried(post):
    post.responses = [orv.requests.ConnectionError(f"HTTPSConnectionPool: Bearer {KEY}")]
    with pytest.raises(RuntimeError, match="Could not reach OpenRouter for p/model") as info:
        _ask()
    assert KEY not in str(info.value) and len(post.calls) == 1


@pytest.mark.parametrize("status", [408, 429, 502, 503])
def test_request_retries_a_few_times_then_succeeds(post, status):
    bad = lambda: _PostResponse(status=status, body=b'{"error": {"message": "busy"}}', headers={"Retry-After": "0"})  # noqa: E731
    post.responses = [bad(), bad(), _PostResponse(lines=_sse(*_text_chunks()))]
    assert _ask()[0] == "Hello" and len(post.calls) == 3


@pytest.mark.parametrize("status,match", [(429, "rate limiting"), (503, "HTTP 503"), (408, "HTTP 408"), (502, "HTTP 502")])
def test_request_retries_stop_after_the_limit(post, status, match):
    responses = [_PostResponse(status=status, body=b'{"error": {"message": "busy"}}') for _ in range(5)]
    post.responses = responses
    with pytest.raises(RuntimeError, match=match):
        _ask()
    assert len(post.calls) == 1 + len(orv.RETRY_WAITS)  # the first try and two retries, no more
    assert all(r.closed for r in responses[:3])


@pytest.mark.parametrize("status", [400, 401, 402, 403, 404, 500])
def test_request_other_errors_are_not_retried(post, status):
    post.responses = [_PostResponse(status=status, body=b'{"error": {"message": "no"}}')]
    with pytest.raises(RuntimeError, match="HTTP|API key|not found"):
        _ask()
    assert len(post.calls) == 1


def test_request_waits_the_retry_after_time_capped(post, monkeypatch):
    waits = []
    real = threading.Event.wait

    def fake_wait(self, timeout=None):
        if timeout is not None and timeout >= 1:
            waits.append(timeout)
            return False
        return real(self, timeout)

    monkeypatch.setattr(threading.Event, "wait", fake_wait)
    post.responses = [_PostResponse(status=429, headers={"Retry-After": "7"}), _PostResponse(status=503, headers={"Retry-After": "900"}),
                      _PostResponse(lines=_sse(*_text_chunks()))]
    _ask()
    assert waits == [7.0, orv.RETRY_AFTER_CAP]


def test_request_error_text_never_contains_the_key(post):
    # a server (or a proxy) that repeats the Authorization header in its error page
    for body in (json.dumps({"error": {"message": f"Invalid key {KEY}"}}).encode(), f"<p>bad {KEY}</p>".encode(),
                 json.dumps({"error": {"message": "Error", "metadata": {"raw": f"token={KEY}"}}}).encode()):
        post.calls.clear()
        post.responses = [_PostResponse(status=401, body=body)]
        with pytest.raises(RuntimeError) as info:
            _ask()
        assert KEY not in str(info.value) and "***" in str(info.value)
    post.calls.clear()
    post.responses = [_PostResponse(lines=_sse({"error": {"message": f"echo {KEY}"}}))]
    with pytest.raises(RuntimeError) as info:
        _ask()
    assert KEY not in str(info.value)
    post.responses = [_PostResponse(stream=False, body=f"not json {KEY}".encode())]
    with pytest.raises(RuntimeError) as info:
        _ask()
    assert KEY not in str(info.value)


def test_request_http_401_names_the_ways_to_give_a_key(post):
    post.responses = [_PostResponse(status=401, body=b'{"error": {"message": "No auth credentials found"}}')]
    with pytest.raises(RuntimeError, match=r"OPENROUTER_API_KEY.*No auth credentials found"):
        _ask()


def test_request_refusals_truncation_and_empty_answers(post):
    post.responses = [_PostResponse(lines=_sse({"choices": [{"delta": {"refusal": "I cannot help"}, "finish_reason": "stop"}]}))]
    with pytest.raises(RuntimeError, match="p/model declined this request: I cannot help"):
        _ask()
    post.responses = [_PostResponse(lines=_sse({"choices": [{"delta": {}, "finish_reason": "content_filter"}]}))]
    with pytest.raises(RuntimeError, match="content filter, no reason given"):
        _ask()
    # a refusal next to real text is not an error: the text wins
    post.responses = [_PostResponse(lines=_sse({"choices": [{"delta": {"content": "partial", "refusal": "hm"}, "finish_reason": "stop"}]}))]
    assert _ask()[0] == "partial"
    post.responses = [_PostResponse(lines=_sse({"choices": [{"delta": {"content": "cut"}, "finish_reason": "length"}]}))]
    text, _, status = _ask()
    assert text == "cut" and "cut off at max_tokens" in status and "no answer text" not in status
    post.responses = [_PostResponse(lines=_sse({"choices": [{"delta": {"reasoning": "x" * 5}, "finish_reason": "length"}]}))]
    text, thoughts, status = _ask()
    assert text == "" and thoughts == "xxxxx" and "thinking used up all the tokens" in status
    post.responses = [_PostResponse(lines=_sse({"choices": [{"delta": {"content": "  "}, "finish_reason": "stop"}]}))]
    assert "the model returned no text" in _ask()[2]


def test_ask_openrouter_refuses_images_for_a_text_only_model_without_a_request(post):
    meta = {"id": "p/text", "architecture": {"input_modalities": ["text"]}}
    with pytest.raises(ValueError, match="does not take images"):
        _ask(meta=meta, images=[_img_block()])
    assert post.calls == []
    post.responses = [_PostResponse(lines=_sse(*_text_chunks()))]
    _ask(meta=meta, images=[])  # no image, no problem
    assert len(post.calls) == 1


def test_ask_openrouter_uses_the_model_metadata_in_the_request(post):
    post.responses = [_PostResponse(lines=_sse(*_text_chunks()))]
    meta = _meta(params=("max_completion_tokens", "reasoning"), reasoning={"supported_efforts": ["low", "high"]})
    _, _, status = _ask(meta=meta, level="medium", temperature=0.5)
    body = post.calls[0].body
    assert body["max_completion_tokens"] == 100 and "max_tokens" not in body and "temperature" not in body
    assert body["reasoning"] == {"effort": "low"}
    assert "medium is not available on p/model; used low" in status and "temperature not sent" in status


def test_request_cancel_stops_waiting_and_the_worker(post, monkeypatch):
    mm = sys.modules["comfy.model_management"]
    release = threading.Event()

    class _Hanging(_PostResponse):
        def iter_content(self, size):
            release.wait(5)
            return iter(())

    hanging = _Hanging()
    post.responses = [hanging]
    seen = []

    def interrupted():
        seen.append(1)
        if len(seen) >= 3:
            raise mm.InterruptProcessingException()

    monkeypatch.setattr(mm, "throw_exception_if_processing_interrupted", interrupted)
    monkeypatch.setattr(orv, "POLL", 0.01)
    before = time.monotonic()
    with pytest.raises(mm.InterruptProcessingException):
        _ask()
    assert time.monotonic() - before < 2
    release.set()
    deadline = time.monotonic() + 3
    while not hanging.closed and time.monotonic() < deadline:
        time.sleep(0.01)
    assert hanging.closed  # the worker closed the connection


# =====================================================================================================
# OpenRouter: the node
# =====================================================================================================
@pytest.fixture
def or_node(monkeypatch):
    sent, listed = [], []
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    monkeypatch.setattr(orv, "get_models", lambda **k: listed.append(k))
    monkeypatch.setattr(orv, "_META", {"p/model": _meta(), "p/other": {"id": "p/other"}})
    monkeypatch.setattr(orv, "encode_image", lambda frame: {"frame": round(float(frame.mean()), 3)})
    monkeypatch.setattr(orv, "ask_openrouter", lambda *a: sent.append(a) or (f"A:{a[5]}", f"T:{a[5]}", "status"))
    base = dict(model=["p/model"], thinking=["low"], system_prompt=[""], prompt=["hi"], max_tokens=[100],
                temperature=[-1.0], seed=[5])
    return orv.RulZOpenRouterVision(), sent, listed, base


def test_openrouter_node_passes_everything_to_ask_openrouter(or_node):
    node, sent, listed, base = or_node
    out = node.ask(**{**base, "system_prompt": ["sys"], "temperature": [0.4], "image": [_frames(2, value=0.5)],
                      "data_policy": ["zero data retention"], "thinking": ["high"], "max_tokens": [321]})
    (model, meta, key, level, system, prompt, blocks, tokens, temp, seed, policy), = sent
    assert (model, key, level, system, prompt, tokens, temp, seed, policy) == (
        "p/model", KEY, "high", "sys", "hi", 321, 0.4, 5, "zero data retention")
    assert meta["id"] == "p/model" and blocks == [{"frame": 0.5}, {"frame": 0.5}]
    assert out["result"] == (["A:hi"], ["T:hi"]) and out["ui"]["text"] == ["status"]
    assert len(listed) == 1 and callable(listed[0]["poll"])  # the model list is awaited with a Cancel check


def test_openrouter_node_widget_key_wins_over_environment(or_node):
    node, sent, _, base = or_node
    node.ask(**{**base, "api_key": ["sk-widget"]})
    assert sent[0][2] == "sk-widget"


def test_openrouter_node_one_setup_for_many_requests_and_per_image_answers(or_node):
    node, sent, listed, base = or_node
    images = torch.stack([torch.full((4, 4, 3), v) for v in (0.1, 0.2)])
    out = node.ask(**{**base, "prompt": ["a", "b"], "image": [images], "image_mode": [orv.IMAGE_MODES[1]],
                      "seed": [1, 2], "model": ["p/model:free"]})
    # prompt a pairs with the image batch (2 images -> 2 requests), prompt b repeats the last batch
    assert [(s[5], s[6], s[9]) for s in sent] == [("a", [{"frame": 0.1}], 1), ("a", [{"frame": 0.2}], 1),
                                                  ("b", [{"frame": 0.1}], 2), ("b", [{"frame": 0.2}], 2)]
    assert len(out["result"][0]) == 4 and len(listed) == 1
    assert sent[0][1]["id"] == "p/model"  # metadata of the model without its :free suffix


def test_openrouter_node_unknown_model_runs_without_metadata(or_node):
    node, sent, _, base = or_node
    node.ask(**{**base, "model": ["new/unlisted"]})
    assert sent[0][1] is None


def test_openrouter_node_bad_data_policy_falls_back_to_the_default(or_node):
    node, sent, _, base = or_node
    node.ask(**{**base, "data_policy": ["whatever"]})
    assert sent[0][10] == orv.DATA_POLICIES[1]
    node.ask(**base)
    assert sent[1][10] == orv.DATA_POLICIES[1]


@pytest.mark.parametrize("override,match", [
    ({"model": ["noslash"]}, "provider/model-name"), ({"model": ["a b/c"]}, "provider/model-name"),
    ({"model": [""]}, "provider/model-name"), ({"prompt": [""]}, "needs a prompt or an image"),
])
def test_openrouter_node_rejects_bad_input_before_any_request(or_node, override, match):
    node, sent, listed, base = or_node
    with pytest.raises(ValueError, match=match):
        node.ask(**{**base, **override})
    assert sent == [] and listed == []


def test_openrouter_node_missing_key_is_reported_before_any_request(or_node, monkeypatch):
    node, sent, _, base = or_node
    monkeypatch.delenv("OPENROUTER_API_KEY")
    with pytest.raises(RuntimeError, match="No OpenRouter API key"):
        node.ask(**base)
    assert sent == []


def test_openrouter_node_too_many_images(or_node):
    node, sent, _, base = or_node
    with pytest.raises(ValueError, match="at most 100 images"):
        node.ask(**{**base, "image": [_frames(orv.MAX_IMAGES + 1, size=2)]})
    assert sent == []


def test_openrouter_validate_inputs_and_input_types(or_node):
    assert orv.RulZOpenRouterVision.VALIDATE_INPUTS(None) is True
    assert orv.RulZOpenRouterVision.VALIDATE_INPUTS(["~anthropic/claude-opus-latest"]) is True
    assert orv.RulZOpenRouterVision.VALIDATE_INPUTS(["meta/llama:free"]) is True
    assert orv.RulZOpenRouterVision.VALIDATE_INPUTS(["noslash"]) != True  # noqa: E712
    assert orv.RulZOpenRouterVision.VALIDATE_INPUTS("a b/c") != True  # noqa: E712
    spec = orv.RulZOpenRouterVision.INPUT_TYPES()
    assert spec["required"]["temperature"][1]["default"] == -1.0
    assert spec["optional"]["data_policy"][1]["default"] == orv.DATA_POLICIES[1]


def test_openrouter_node_end_to_end_with_real_encoding_and_faked_http(or_node, post, monkeypatch, caplog):
    node, _, _, base = or_node
    monkeypatch.undo()  # drop the stubs of the fixture: the real ask_openrouter and encode_image run
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    monkeypatch.setattr(orv, "get_models", lambda **k: None)
    monkeypatch.setattr(orv, "_META", {})
    monkeypatch.setattr(orv, "RETRY_WAITS", (0.0, 0.0))
    monkeypatch.setattr(orv.requests.Session, "post", lambda _session, url, data=None, headers=None, **k: (
        post.calls.append(types.SimpleNamespace(body=json.load(data), headers=headers)) or
        _PostResponse(lines=_sse(*_text_chunks("Fine")))))
    with caplog.at_level(logging.DEBUG):
        out = node.ask(**{**base, "image": [_frames(1)], "api_key": [KEY]})
    call, = post.calls
    url = call.body["messages"][0]["content"][1]["image_url"]["url"]
    assert url.startswith("data:image/png;base64,") and Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).size == (8, 8)
    assert out["result"][0] == ["Fine"]
    assert KEY not in caplog.text and KEY not in json.dumps(out["ui"])  # never logged, never shown
