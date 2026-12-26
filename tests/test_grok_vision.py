"""Grok Vision: model list, thinking levels, requests, answers and errors, with the network faked (`requests.get/post`)."""
import base64
import io
import json
import threading
import types

import pytest
import torch
from PIL import Image

import conftest
from conftest import load
from test_vision_requests import _PostResponse

gv = load("grok_vision")
orv = load("openrouter_vision")
KEY = "xai-test-SECRET-0123456789"


@pytest.fixture(autouse=True)
def _clean(monkeypatch, tmp_path):
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    monkeypatch.setattr(gv, "KEY_FILE", str(tmp_path / "no_such_key.txt"))
    monkeypatch.setattr(gv, "_MODEL_CACHE", None)
    monkeypatch.setattr(gv, "_META", {})
    monkeypatch.setattr(orv, "RETRY_WAITS", (0.0, 0.0))


# ---- key and model list ----

def test_key_order_widget_env_file(monkeypatch, tmp_path):
    with pytest.raises(RuntimeError, match="No xAI API key found.*XAI_API_KEY.*xai_api_key.txt"):
        gv._checked_key("")
    keyfile = tmp_path / "xai_api_key.txt"
    keyfile.write_text("\n  file-key \nsecond\n", encoding="utf-8-sig")
    monkeypatch.setattr(gv, "KEY_FILE", str(keyfile))
    assert gv._checked_key("") == "file-key"
    monkeypatch.setenv("XAI_API_KEY", " env-key ")
    assert gv._checked_key(None) == "env-key"
    assert gv._checked_key(" widget-key ") == "widget-key"
    with pytest.raises(RuntimeError, match="cannot be sent") as info:
        gv._checked_key("bad\nkey")
    assert "bad" not in str(info.value)


def _entry(model_id, inputs=("text", "image"), outputs=("text",), **extra):
    return {"id": model_id, "input_modalities": list(inputs), "output_modalities": list(outputs), **extra}


def test_model_list_live_then_cached(monkeypatch):
    calls = []
    payload = {"models": [_entry("grok-9", aliases=["grok-9-latest"], capabilities={"reasoning_effort": ["low"]}),
                          _entry("grok-text", inputs=["text"]), _entry("grok-paint", outputs=["image"]), _entry("grok-9"),
                          "odd", {"id": 5}, _entry("other")]}

    def get(url, **kwargs):
        calls.append((url, kwargs))
        return types.SimpleNamespace(status_code=200, json=lambda: payload)

    monkeypatch.setattr(gv.requests, "get", get)
    monkeypatch.setenv("XAI_API_KEY", KEY)
    assert gv.get_models() == [gv.DEFAULT_MODEL, "grok-9"] == gv.get_models()
    (url, kwargs), = calls
    assert url == "https://api.grok.com/v1/language-models"
    assert kwargs["headers"]["Authorization"] == f"Bearer {KEY}" and kwargs["allow_redirects"] is False
    assert gv._thinking_plan("grok-9-latest", "high")[0] == "low"  # the alias finds what the API said


def test_model_list_falls_back_without_key_or_on_error(monkeypatch, caplog):
    def get(*args, **kwargs):
        raise OSError(f"Bearer {KEY}")

    monkeypatch.setattr(gv.requests, "get", lambda *a, **k: pytest.fail("no key: nothing may be sent"))
    assert gv.get_models() == gv.FALLBACK_MODELS
    monkeypatch.setattr(gv, "_MODEL_CACHE", None)
    monkeypatch.setattr(gv.requests, "get", get)
    monkeypatch.setenv("XAI_API_KEY", KEY)
    with caplog.at_level("INFO"):
        assert gv.get_models() == gv.FALLBACK_MODELS
    assert "OSError" in caplog.text and KEY not in caplog.text


def test_same_inputs_and_outputs_as_the_claude_node(monkeypatch):
    claude = load("claude_vision")
    monkeypatch.setattr(claude, "_MODEL_CACHE", ["claude-x"])
    ours, theirs = gv.RulZGrokVision.INPUT_TYPES(), claude.RulZClaudeVision.INPUT_TYPES()
    for group in ("required", "optional"):
        assert list(ours[group]) == list(theirs[group])
    for name in ("RETURN_TYPES", "RETURN_NAMES", "OUTPUT_IS_LIST", "INPUT_IS_LIST", "OUTPUT_NODE", "FUNCTION", "CATEGORY"):
        assert getattr(gv.RulZGrokVision, name) == getattr(claude.RulZClaudeVision, name)
    check = gv.RulZGrokVision.VALIDATE_INPUTS
    assert check(None) is True and check("grok-new") is True and check(["grok-4.7"]) is True
    assert "grok-" in check("claude-opus-5-5")


# ---- thinking ----

@pytest.mark.parametrize("model,level,effort,note", [
    ("grok-4.7", "medium", "medium", ""), ("grok-4.7", "off", "low", "off is not available"),
    ("grok-4.7", "xhigh", "xhigh", ""), ("grok-4.7", "max", "xhigh", "max is not available"),
    ("grok-4.7-latest", "off", "low", "off is not"), ("grok-4.6", "xhigh", "xhigh", ""),
    ("grok-4.5", "xhigh", "high", "xhigh is not"), ("grok-4.5-latest", "max", "high", "max is not"),
    ("grok-4.3", "off", "none", ""), ("grok-4.3", "low", "low", ""),
    ("grok-4.20-0309-reasoning", "high", None, "takes no thinking level"),
    ("grok-4.20-0309-non-reasoning", "off", None, ""), ("grok-4.20-0309-non-reasoning", "low", None, "has no thinking"),
    ("grok-4.20-multi-agent-0309", "high", "high", "how many agents"),
    ("grok-4-0709", "high", None, "takes no thinking level"), ("grok-3", "low", None, "takes no"),
    ("grok-5", "off", "low", "off is not"), ("grok-4.10", "high", "high", ""), ("grok-build", "high", "high", ""),
])
def test_thinking_plan(model, level, effort, note):
    got, label, notes = gv._thinking_plan(model, level)
    assert got == effort and note in " ".join(notes) and bool(notes) == bool(note)
    assert label == {"none": "off", None: "off" if "non-reasoning" in model else "default"}.get(effort, effort)


# ---- requests ----

def _response(text="Hello", thinking="", status="completed", refusal=None, **extra):
    output = [{"type": "reasoning", "summary": [{"type": "summary_text", "text": thinking}]}] if thinking else []
    part = {"type": "refusal", "refusal": refusal} if refusal else {"type": "output_text", "text": text}
    output.append({"type": "message", "role": "assistant", "content": [part]})
    return {"object": "response", "model": "grok-4.7", "status": status, "error": None, "incomplete_details": None,
            "output": output, "usage": {"input_tokens": 10, "output_tokens": 5, "cost_in_usd_ticks": 25_000_000}, **extra}


def _sse(*events):
    lines = []
    for event in events:
        lines += [f"event: {event.get('type')}".encode(), b"data: " + json.dumps(event).encode(), b""]
    return _PostResponse(lines=lines + [b"data: [DONE]", b""])


def _done(**kw):
    response = _response(**kw)
    return {"type": f"response.{response['status']}", "response": response}


@pytest.fixture
def post(monkeypatch):
    """Fake requests.post answering from a list (the last answer repeats)."""
    state = types.SimpleNamespace(calls=[], responses=[_sse(_done())])

    def fake_post(url, data=None, headers=None, **kwargs):
        state.calls.append(types.SimpleNamespace(url=url, body=json.loads(data), headers=headers, kwargs=kwargs))
        item = state.responses[min(len(state.calls), len(state.responses)) - 1]
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(gv.requests, "post", fake_post)
    return state


BLOCK = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "QUJD"}}


def _ask(**kw):
    args = dict(key=KEY, model="grok-4.7", level="medium", system_prompt="", prompt="what?", images=[], max_tokens=100)
    args.update(kw)
    return gv.ask_grok(**args)


def test_request_shape_and_answer(post):
    post.responses = [_sse({"type": "response.output_text.delta", "delta": "Hel"}, _done(thinking="hmm"))]
    text, thoughts, status = _ask(system_prompt="sys", images=[BLOCK])
    call, = post.calls
    assert call.url == "https://api.grok.com/v1/responses"
    assert call.headers["Authorization"] == f"Bearer {KEY}"
    assert call.kwargs == {"stream": True, "timeout": gv.TIMEOUT, "allow_redirects": False}
    assert call.body == {
        "model": "grok-4.7", "max_output_tokens": 100, "stream": True, "store": False, "reasoning": {"effort": "medium"},
        "input": [{"role": "system", "content": "sys"}, {"role": "user", "content": [
            {"type": "input_image", "detail": "high", "image_url": "data:image/png;base64,QUJD"},
            {"type": "input_text", "text": "what?"}]}]}
    assert (text, thoughts) == ("Hello", "hmm")
    assert status == "grok-4.7  |  thinking medium  |  10 tokens in, 5 out  |  $0.00250"


def test_request_leaves_out_what_is_empty(post):
    _ask(model="grok-4.20-0309-non-reasoning", level="off", prompt="", images=[BLOCK])
    body = post.calls[0].body
    assert "reasoning" not in body and [m["role"] for m in body["input"]] == ["user"]
    assert [p["type"] for p in body["input"][0]["content"]] == ["input_image"]


def test_answer_from_the_pieces_when_the_last_event_has_no_output(post):
    post.responses = [_sse({"type": "response.reasoning_summary_text.delta", "delta": "th"},
                           {"type": "response.reasoning_summary_text.delta", "delta": "ink"},
                           {"type": "response.output_text.delta", "delta": "a"},
                           {"type": "response.output_text.delta", "delta": "b"}, _done(output=[]))]
    assert _ask()[:2] == ("ab", "think")


def test_notes_for_cut_off_stopped_empty_and_other_model(post):
    cache = load("llm_cache")
    post.responses = [_sse(_done(status="incomplete", incomplete_details={"reason": "max_output_tokens"}))]
    text, _, status = _ask()
    assert text == "Hello" and "cut off at max_tokens" in status and not cache.complete(text, status)
    post.responses = [_sse(_done(status="incomplete", incomplete_details={"reason": "tired"}, model="grok-4.7-0901"))]
    text, _, status = _ask()
    assert "stopped early: tired" in status and not cache.complete(text, status)
    assert "grok-4.7-0901 (asked for grok-4.7)" in status
    post.responses = [_sse(_done(text="", usage=None))]
    assert "the model returned no text" in _ask()[2]


@pytest.mark.parametrize("event,match", [
    (_done(refusal="I can't"), "declined.*I can't"),
    (_done(status="incomplete", incomplete_details={"reason": "content_filter"}), "declined.*content filter"),
    ({"type": "error", "code": "x", "message": "boom"}, "reported an error.*boom"),
    ({"error": {"message": "boom"}}, "reported an error.*boom"),
    ({"type": "response.failed", "response": {"error": {"code": "server_error", "message": "boom"}}}, "reported an error.*boom"),
    ({"type": "response.output_text.delta", "delta": "par"}, "ended before grok-4.7 finished"),
])
def test_declined_failed_and_broken_off_answers_raise(post, event, match):
    post.responses = [_sse(event)]
    with pytest.raises(RuntimeError, match=match):
        _ask()


def test_reply_that_is_not_a_stream(post):
    post.responses = [_PostResponse(stream=False, body=json.dumps(_response("whole")).encode())]
    assert _ask()[0] == "whole"
    post.responses = [_PostResponse(stream=False, body=b"<html>portal</html>")]
    with pytest.raises(RuntimeError, match="neither a stream nor JSON: portal"):
        _ask()


@pytest.mark.parametrize("status,body,match", [
    (400, {"code": "invalid-argument", "error": "Incorrect API key provided. You can obtain ..."}, "did not accept the API key"),
    (401, {"code": "unauthenticated:no-credentials", "error": "No credentials presented."}, "did not accept the API key"),
    (400, {"error": "bad size"}, "as invalid .HTTP 400.: bad size"), (422, {"error": "bad"}, "HTTP 422"),
    (403, {"error": {"message": "blocked"}}, "HTTP 403.: blocked"), (404, {"error": "gone"}, "no model called grok-4.7"),
    (500, {}, "HTTP 500.: no message given"), (500, {"error": f"echo {KEY}"}, r"echo \*\*\*"),
])
def test_http_errors(post, status, body, match):
    post.responses = [_PostResponse(status=status, body=json.dumps(body).encode())]
    with pytest.raises(RuntimeError, match=match) as info:
        _ask()
    assert len(post.calls) == 1 and KEY not in str(info.value)


def test_rate_limit_is_retried_and_transport_errors_are_not(post):
    busy = _PostResponse(status=429, body=b'{"error": "slow down"}', headers={"Retry-After": "0"})
    post.responses = [busy, busy, _sse(_done())]
    assert _ask()[0] == "Hello" and len(post.calls) == 3
    post.calls.clear()
    post.responses = [busy]
    with pytest.raises(RuntimeError, match="rate limiting"):
        _ask()
    for error, match in ((gv.requests.ReadTimeout(KEY), "900 s"),
                         (gv.requests.ConnectionError(gv.ReadTimeoutError(None, "u", KEY)), "900 s"),
                         (gv.requests.ConnectionError(KEY), "Could not reach"),
                         (gv.requests.RequestException(KEY), "broke while"), (ValueError(KEY), "ValueError")):
        post.calls.clear()
        post.responses = [error]
        with pytest.raises(RuntimeError, match=match) as info:
            _ask()
        assert KEY not in str(info.value) and len(post.calls) == 1


def test_cancel_works_while_waiting_for_the_first_byte(monkeypatch):
    release, waiting = threading.Event(), threading.Event()

    def slow_post(*args, **kwargs):
        waiting.set()
        release.wait(10)
        raise OSError("late")

    def check():
        if waiting.is_set():
            raise conftest.InterruptProcessingException()

    monkeypatch.setattr(gv.requests, "post", slow_post)
    monkeypatch.setattr(gv.comfy.model_management, "throw_exception_if_processing_interrupted", check)
    try:
        with pytest.raises(conftest.InterruptProcessingException):
            _ask()
    finally:
        release.set()


# ---- the node ----

BASE = dict(model=["grok-4.7"], thinking=["low"], system_prompt=[""], prompt=["hi"], max_tokens=[100], seed=[0])


def _run(**kw):
    return gv.RulZGrokVision().ask(**{**BASE, "api_key": [KEY], **kw})


def _pictures(body):
    urls = [p["image_url"] for p in body["input"][-1]["content"] if p["type"] == "input_image"]
    return [Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))) for url in urls]


def test_node_batches_lists_and_small_images(post):
    image = torch.rand(3, 30, 40, 3)
    out = _run(image=[image])
    assert out["result"] == (["Hello"], [""]) and out["ui"]["generated"] == ["Hello"] and KEY not in str(out)
    assert [p.size for p in _pictures(post.calls[0].body)] == [(40, 30)] * 3
    post.calls.clear()
    assert len(_run(image=[image], image_mode=["one answer per image"])["result"][0]) == 3 == len(post.calls)
    post.calls.clear()
    _run(prompt=["a", "b"], image=[torch.rand(1, 4, 10, 3)])
    assert [c.body["input"][-1]["content"][-1]["text"] for c in post.calls] == ["a", "b"]
    (width, height), = [p.size for p in _pictures(post.calls[0].body)]
    assert height >= 8 and width >= 8 and width * height >= 512


@pytest.mark.parametrize("size", [(8, 64), (16, 32), (23, 23), (8, 8), (1, 1), (2, 300)])
def test_big_enough(size):
    frame = torch.rand(*size, 3)
    height, width, channels = gv._big_enough(frame).shape
    assert channels == 3 and min(height, width) >= 8 and height * width >= 512
    if min(size) >= 8 and size[0] * size[1] >= 512:
        assert gv._big_enough(frame) is frame


@pytest.mark.parametrize("size", [(8, 9000), (1500, 1), (4, 4001), (8, 8000)])
def test_thin_strips_stay_above_the_minimum_after_the_edge_limit(size):
    data = gv.encode_image(gv._big_enough(torch.rand(*size, 3)))["source"]["data"]
    assert min(Image.open(io.BytesIO(base64.b64decode(data))).size) >= 8


@pytest.mark.parametrize("override,match", [
    (dict(model=["claude-opus-5-5"]), "starts with grok-"), (dict(prompt=[" "]), "both are empty"),
    (dict(image=[torch.zeros(101, 2, 2, 3)]), "at most 100 images"), (dict(api_key=[""]), "No xAI API key found"),
])
def test_node_rejects_bad_input_before_any_request(post, override, match):
    with pytest.raises((ValueError, RuntimeError), match=match):
        _run(**override)
    assert not post.calls


def test_cached_answer_needs_no_key(post, monkeypatch, tmp_path):
    monkeypatch.setitem(conftest.DIRS, "user", str(tmp_path))
    _run(cache=["read and write"])
    out = _run(cache=["read and write"], api_key=[""])
    assert len(post.calls) == 1 and out["result"][0] == ["Hello"] and "from cache" in out["ui"]["text"][0]
