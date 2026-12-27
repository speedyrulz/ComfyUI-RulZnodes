"""Claude Vision: Cancel, cut-off answers, request size, the model list and clear errors.

The requests go through the real `anthropic` package to a small server on this machine. Nothing leaves it."""
import asyncio
import base64
import contextlib
import gc
import io
import json
import socket
import sys
import threading
import time
import types
import weakref

import anthropic
import pytest
import torch
from PIL import Image

from conftest import load

cv = load("claude_vision")
cache = load("llm_cache")
mm = sys.modules["comfy.model_management"]
KEY = "sk-ant-test-not-a-key"
OPUS = "claude-opus-5-5"
START = {"type": "message_start", "message": {
    "id": "msg_1", "type": "message", "role": "assistant", "model": OPUS, "content": [], "stop_reason": None,
    "stop_sequence": None, "usage": {"input_tokens": 3, "output_tokens": 1}}}
TEXT = [{"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "half an ans"}}]
STOP = [{"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
         "usage": {"output_tokens": 5}}, {"type": "message_stop"}]
END = b"0\r\n\r\n"
HEAD = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n"


def _sse(*events):
    out = b""
    for event in events:
        data = f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()
        out += b"%x\r\n%s\r\n" % (len(data), data)
    return out


class _Server:
    """Answers each request with the next of `replies`; None and what follows a reply without END stay silent."""

    def __init__(self, *replies, pings=False):
        self.replies, self.pings = list(replies), pings
        self.bodies, self.asked, self.gone = [], threading.Event(), threading.Event()
        self.socket = socket.create_server(("127.0.0.1", 0))
        self.url = f"http://127.0.0.1:{self.socket.getsockname()[1]}"
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        with contextlib.suppress(OSError):
            while True:
                conn, _ = self.socket.accept()
                threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _serve(self, conn):
        with conn, contextlib.suppress(OSError):
            data = b""
            while True:
                while b"\r\n\r\n" not in data:
                    data += self._read(conn)
                head, data = data.split(b"\r\n\r\n", 1)
                length = int(head.lower().split(b"content-length:")[1].split(b"\r\n")[0])
                while len(data) < length:
                    data += self._read(conn)
                self.bodies.append(json.loads(data[:length]))
                data = data[length:]
                self.asked.set()
                reply = self.replies.pop(0) if self.replies else None
                conn.sendall(reply or b"")
                if reply is None or not reply.endswith(END):
                    self._stay_silent(conn)

    def _read(self, conn):
        data = conn.recv(65536)
        if not data:
            self.gone.set()
            raise OSError("closed")
        return data

    def _stay_silent(self, conn):
        conn.settimeout(0.05)
        while True:
            try:
                self._read(conn)
            except TimeoutError:
                if self.pings:
                    conn.sendall(_sse({"type": "ping"}))


@pytest.fixture
def serve(monkeypatch):
    """serve(*replies) -> a _Server that the node's own client talks to."""
    servers = []
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)

    def start(*replies, **kwargs):
        servers.append(_Server(*replies, **kwargs))
        monkeypatch.setenv("ANTHROPIC_BASE_URL", servers[-1].url)
        return servers[-1]
    yield start
    for server in servers:
        server.socket.close()


@pytest.fixture
def cancel(monkeypatch):
    """The Cancel button: an Event that makes ComfyUI's check raise."""
    pressed = threading.Event()

    def check():
        if pressed.is_set():
            raise mm.InterruptProcessingException()
    monkeypatch.setattr(mm, "throw_exception_if_processing_interrupted", check)
    return pressed


def _ask(**inputs):
    return cv.RulZClaudeVision().ask(**{**dict(model=[OPUS], thinking=["low"], system_prompt=[""], prompt=["hi"],
                                               max_tokens=[100], seed=[0]), **inputs})


# ---------------------------------------------------------------- Cancel
def _request_threads():
    return [thread for thread in threading.enumerate() if thread.name == cv.REQUEST_THREAD]


@pytest.mark.parametrize("replies,pings", [
    ([None], False),                       # no answer yet, not even its headers
    ([HEAD + _sse(START)], False),         # the answer began, then nothing
    ([HEAD + _sse(START)], True),          # only pings, which the SDK does not pass on
    ([HEAD + _sse(START, *TEXT, *STOP) + END, None], False),  # the second request, on the kept connection
], ids=["before headers", "silent", "pings", "second request"])
def test_cancel_works_at_once_while_claude_is_silent(serve, cancel, replies, pings):
    server = serve(*replies, pings=pings)
    result = []

    def run():
        try:
            _ask(prompt=["hi"] * len(replies))
        except BaseException as e:
            result.append(e)

    node = threading.Thread(target=run, daemon=True)
    node.start()
    deadline = time.monotonic() + 20
    while len(server.bodies) < len(replies) and time.monotonic() < deadline:
        time.sleep(0.01)
    time.sleep(0.2)
    assert node.is_alive()
    cancel.set()
    node.join(2)
    assert not node.is_alive() and isinstance(result[0], mm.InterruptProcessingException)
    assert server.gone.wait(2)  # the connection is closed, so Claude stops too
    while _request_threads() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not _request_threads()  # nothing goes on in the background
    assert len(server.bodies) == len(replies)  # and the SDK did not send the request again


def test_cancel_works_while_images_are_encoded(cancel):
    encoded = []

    def encoder(frame):
        encoded.append(1)
        if len(encoded) == 2:
            cancel.set()
        return {}

    encode = cv.run_encoder(encoder)
    with pytest.raises(mm.InterruptProcessingException):
        for frame in torch.rand(10, 4, 4, 3):
            encode(frame)
    assert len(encoded) == 2


# ---------------------------------------------------------------- an answer that was cut off
@pytest.mark.parametrize("reply", [HEAD + _sse(START, *TEXT) + END, HEAD + END, HEAD + _sse({"type": "ping"}) + END],
                         ids=["half an answer", "nothing", "only a ping"])
def test_an_answer_cut_off_by_the_connection_is_an_error_and_not_cached(dirs, serve, reply):
    server = serve(reply, HEAD + _sse(START, *TEXT, *STOP) + END)
    with pytest.raises(RuntimeError, match=f"The connection to Claude ended before {OPUS} finished its answer"):
        _ask(cache=["read and write"])
    assert _ask(cache=["read and write"])["result"][0] == ["half an ans"]  # asked again, nothing came from the cache
    assert len(server.bodies) == 2


def test_a_failed_request_does_not_keep_its_images_in_memory():
    class _Block(dict):  # a dict that can be watched
        pass

    class _Messages:
        def stream(self, **request):
            raise anthropic.APIConnectionError(request=None)

    client = types.SimpleNamespace(messages=_Messages())
    block = _Block(type="image", source={"type": "base64", "media_type": "image/png", "data": "AAAA"})
    alive = weakref.ref(block)
    gc.collect()
    gc.disable()
    try:
        with contextlib.suppress(RuntimeError):
            cv.ask_claude(client, "claude-haiku-5-5", "low", "", "x", [block], 10)
        deadline = time.monotonic() + 2
        del block
        while alive() is not None and time.monotonic() < deadline:  # the request thread may still be ending
            time.sleep(0.01)
        assert alive() is None  # gone at once, not whenever Python next looks for reference cycles
    finally:
        gc.enable()


# ---------------------------------------------------------------- errors in a run of several requests
def _failing(monkeypatch, fail_at):
    sent = []

    def ask(client, model, level, system, prompt, blocks, tokens):
        sent.append(prompt)
        if prompt == fail_at:
            raise RuntimeError("Claude declined this request.")
        return f"A:{prompt}", "", "status"
    monkeypatch.setattr(cv, "_make_client", lambda key="": object())
    monkeypatch.setattr(cv, "ask_claude", ask)
    return sent


def test_the_error_says_which_request_failed_and_what_happens_to_the_answers(dirs, monkeypatch):
    sent = _failing(monkeypatch, "c")
    with pytest.raises(RuntimeError, match=r"Request 3 of 4 failed: Claude declined this request\. .*'read and write'"):
        _ask(prompt=["a", "b", "c", "d"])
    with pytest.raises(RuntimeError, match=r"Request 3 of 4 failed: .*in the cache"):
        _ask(prompt=["a", "b", "c", "d"], cache=["read and write"])
    sent.clear()
    with pytest.raises(RuntimeError, match="Request 3 of 4 failed"):
        _ask(prompt=["a", "b", "c", "d"], cache=["read and write"])
    assert sent == ["c"]
    with pytest.raises(RuntimeError, match=r"^Claude declined this request\.$"):
        _ask(prompt=["c"])  # a run of one request: the plain message


# ---------------------------------------------------------------- inputs
def test_a_key_file_written_by_powershell_is_read(monkeypatch, tmp_path):
    path = tmp_path / "key.txt"
    path.write_text(f"{KEY}\r\n", encoding="utf-16")
    monkeypatch.setattr(cv, "KEY_FILE", str(path))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert cv._resolve_key("") == KEY


def test_a_linked_model_is_accepted():
    check = cv.RulZClaudeVision.VALIDATE_INPUTS
    assert check((None,)) is True  # what ComfyUI passes for a link, as this node takes lists
    assert check(("claude-opus-5-6",)) is True
    assert check(("gpt-4",)) is not True


@pytest.mark.parametrize("mode", cv.IMAGE_MODES)
def test_an_empty_image_batch_is_named_in_the_status(dirs, monkeypatch, mode):
    _failing(monkeypatch, None)
    inputs = dict(prompt=["a", "b"], image=[torch.zeros(0, 8, 8, 3), torch.zeros(1, 8, 8, 3)], image_mode=[mode],
                  cache=["read and write"])
    note = cv.llm_common.EMPTY_BATCH_NOTE
    first, second = _ask(**inputs)["ui"]["text"][0].split("\n")
    assert first == f"status  |  {note}" and second == "status"
    again = _ask(**inputs)["ui"]["text"][0].split("\n")[0]
    assert again == f"status  |  {cache.CACHED_NOTE}  |  {note}"
    # Without an image input the same request has no note, also when its answer comes from the cache.
    assert _ask(prompt=["a"], cache=["read and write"])["ui"]["text"][0] == f"status  |  {cache.CACHED_NOTE}"


# ---------------------------------------------------------------- the size of a request
def _noise(count, size=64):
    return torch.rand(count, size, size, 3, generator=torch.Generator().manual_seed(1))


def _sent_images(server):
    images = []
    for block in server.bodies[-1]["messages"][0]["content"]:
        if block["type"] == "image":
            picture = Image.open(io.BytesIO(base64.b64decode(block["source"]["data"])))
            images.append((block["source"]["media_type"], picture.format, picture.size))
    return images


def test_a_request_over_the_size_limit_is_sent_as_jpeg(serve, monkeypatch):
    answer = HEAD + _sse(START, *TEXT, *STOP) + END
    server = serve(answer, answer)
    frames = _noise(4)
    size = sum(len(cv.encode_image(frame)["source"]["data"]) for frame in frames)
    monkeypatch.setattr(cv, "MAX_REQUEST", size + 2000)
    status = _ask(image=[frames])["ui"]["text"][0]
    assert _sent_images(server) == [("image/png", "PNG", (64, 64))] * 4 and "JPEG" not in status
    monkeypatch.setattr(cv, "MAX_REQUEST", size)
    status = _ask(image=[frames])["ui"]["text"][0]
    assert _sent_images(server) == [("image/jpeg", "JPEG", (64, 64))] * 4
    assert "images sent as JPEG to fit the" in status


def test_a_request_that_fits_keeps_the_very_same_images():
    # Proves that nothing changed for the requests that worked before.
    blocks = [cv.encode_image(frame) for frame in _noise(3)]
    images, note = cv._fit_request(blocks, 5000)
    assert images is blocks and note is None


def test_an_image_that_is_smaller_as_png_stays_png(monkeypatch):
    flat, noise = cv.encode_image(torch.zeros(64, 64, 3)), cv.encode_image(_noise(1)[0])
    monkeypatch.setattr(cv, "MAX_REQUEST", len(flat["source"]["data"]) + len(noise["source"]["data"]))
    images, _note = cv._fit_request([flat, noise], 0)
    assert images[0] is flat and images[1]["source"]["media_type"] == "image/jpeg"


def test_a_request_too_big_even_as_jpeg_is_refused_before_sending(serve, monkeypatch):
    server = serve()
    monkeypatch.setattr(cv, "MAX_REQUEST", 8000)
    with pytest.raises(RuntimeError, match="4 images of this request are too big together.*one answer per image"):
        _ask(image=[_noise(4)])
    assert server.bodies == []


def test_the_request_limit_is_the_one_of_the_api():
    assert cv.MAX_REQUEST == 128_000_000


# ---------------------------------------------------------------- the model list
def _listing(*ids):
    return types.SimpleNamespace(models=types.SimpleNamespace(
        list=lambda limit=100: iter([types.SimpleNamespace(id=i) for i in ids])))


@pytest.fixture
def new_list(monkeypatch):
    """new_list(wait=, retry=): the model list as it is right after ComfyUI starts, with a key set."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)

    def make(**kwargs):
        monkeypatch.setattr(cv, "_MODELS", cv.llm_common.ModelList(cv._fetch_models, **kwargs))
    return make


def test_a_model_list_that_does_not_come_holds_the_page_only_briefly_and_only_once(new_list, monkeypatch):
    release = threading.Event()

    def slow_client(key="", **kwargs):
        release.wait(10)
        return _listing("claude-late-9")
    monkeypatch.setattr(cv, "_make_client", slow_client)
    new_list(wait=0.2)
    started = time.monotonic()
    first = cv.RulZClaudeVision.INPUT_TYPES()["required"]["model"][0]
    middle = time.monotonic()
    second = cv.RulZClaudeVision.INPUT_TYPES()["required"]["model"][0]
    assert middle - started < 1.5 and time.monotonic() - middle < 0.15
    assert first == second and first[0] == cv.DEFAULT_MODEL and "claude-late-9" not in first
    release.set()
    assert cv.get_models(wait=5) == [cv.DEFAULT_MODEL, "claude-late-9"]  # the late list is used


def test_a_failed_model_list_is_fetched_again_later(new_list, monkeypatch):
    replies = [OSError("the VPN is not up yet"), _listing("claude-new-9")]

    def client(key="", **kwargs):
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply
    monkeypatch.setattr(cv, "_make_client", client)
    new_list(retry=0.05)
    assert "claude-new-9" not in cv.get_models(wait=5)
    time.sleep(0.1)
    assert cv.get_models(wait=5) == [cv.DEFAULT_MODEL, "claude-new-9"]


def test_the_list_is_fetched_when_the_server_starts_and_only_with_a_key(new_list, monkeypatch):
    app = types.SimpleNamespace(on_startup=[])
    monkeypatch.setattr(cv.PromptServer.instance, "app", app)
    asked = threading.Event()
    monkeypatch.setattr(cv, "_make_client", lambda key="", **kwargs: asked.set() or _listing("claude-new-9"))
    monkeypatch.setattr(cv, "KEY_FILE", "no such file")
    new_list()
    cv._fetch_at_startup()
    (start,) = app.on_startup
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    asyncio.run(start(app))
    assert not asked.wait(0.2)
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    asyncio.run(start(app))
    assert asked.wait(2)
    assert "claude-new-9" in cv.get_models(wait=5)
    # A server that already runs takes no more start handlers: loading the node must not fail then.
    monkeypatch.setattr(app, "on_startup", types.SimpleNamespace(append=lambda f: (_ for _ in ()).throw(RuntimeError("frozen"))))
    cv._fetch_at_startup()


# ---------------------------------------------------------------- the 5.6 models
def test_the_built_in_list_has_the_newest_models_and_the_same_default():
    assert cv.DEFAULT_MODEL == OPUS == cv.FALLBACK_MODELS[0]
    assert {"claude-opus-5-6", "claude-sonnet-5-6"} <= set(cv.FALLBACK_MODELS)
    assert len(set(cv.FALLBACK_MODELS)) == len(cv.FALLBACK_MODELS)


@pytest.mark.parametrize("model,name", [("claude-opus-5-6", "Opus 5.6"), ("claude-sonnet-5-6", "Sonnet 5.6")])
def test_thinking_cannot_be_switched_off_on_the_56_models(model, name):
    # The plan was right before the models were listed; this keeps it so.
    adaptive = {"type": "adaptive", "display": "summarized"}
    assert cv._thinking_plan(model, "off", 500) == (adaptive, "low", 500, [f"off is not available on {name}; used low"])
    for level in ("low", "medium", "high", "xhigh", "max"):
        assert cv._thinking_plan(model, level, 500) == (adaptive, level, 500, [])
