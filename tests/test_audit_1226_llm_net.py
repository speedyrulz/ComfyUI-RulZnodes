"""The network side of the Grok, OpenRouter and LLM Suite nodes, against servers on 127.0.0.1: slow uploads, Cancel,
broken connections, model lists, key files, and the helpers in llm_common.py that they share."""
import codecs
import importlib.util
import json
import os
import shutil
import socket
import ssl
import subprocess
import threading
import time
import types

import pytest
import requests
import torch

import conftest
from conftest import ROOT, load

orv = load("openrouter_vision")
gv = load("grok_vision")
lsv = load("llm_suite_vision")
cache = load("llm_cache")
KEY = "test-key-0123456789"
SSE = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
CHUNKED = SSE + b"Transfer-Encoding: chunked\r\n\r\n"  # then events made with chunked=True
STARTED = pytest.mark.parametrize("started", [False, True], ids=["silent", "started"])


@pytest.fixture(autouse=True)
def _offline(monkeypatch, tmp_path):
    """No keys, no proxy and no model-list fetch left over from an import."""
    for name in ("OPENROUTER_API_KEY", "XAI_API_KEY", "RULZ_LLM_SUITE_API_KEY", "RULZ_LLM_SUITE_URL",
                 "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NO_PROXY", "*")
    for module in (orv, gv, lsv):
        monkeypatch.setattr(module, "KEY_FILE", str(tmp_path / "no_key.txt"))
    deadline = time.monotonic() + 25
    while (orv._INFLIGHT is not None or lsv._INFLIGHT is not None) and time.monotonic() < deadline:
        time.sleep(0.01)


class Server:
    """A raw HTTP server on 127.0.0.1. `handle(conn, request)` answers one connection; request has path, headers (raw
    text) and body. With `read_body` False the body is left unread."""

    def __init__(self, handle, tls=None, read_body=True, rcvbuf=None):
        self.requests, self.handle, self.tls, self.read_body = [], handle, tls, read_body
        self.sock = socket.socket()
        if rcvbuf:
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, rcvbuf)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(8)
        self.url = f"{'https://localhost' if tls else 'http://127.0.0.1'}:{self.sock.getsockname()[1]}"
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _serve(self, conn):
        try:
            if self.tls:
                conn = self.tls.wrap_socket(conn, server_side=True)
            conn.settimeout(20)
            data = b""
            while b"\r\n\r\n" not in data:
                piece = conn.recv(4096)
                if not piece:
                    return
                data += piece
            head, body = data.split(b"\r\n\r\n", 1)
            head = head.decode()
            length = next((int(line.split(":")[1]) for line in head.split("\r\n")
                           if line.lower().startswith("content-length:")), 0)
            while self.read_body and len(body) < length:
                piece = conn.recv(1 << 16)
                if not piece:
                    return
                body += piece
            request = types.SimpleNamespace(path=head.split(" ")[1], head=head, body=body, length=length)
            self.requests.append(request)
            self.handle(conn, request)
        except OSError:
            pass
        finally:
            conn.close()

    def close(self):
        self.sock.close()


@pytest.fixture
def serve():
    servers = []

    def start(*args, **kwargs):
        servers.append(Server(*args, **kwargs))
        return servers[-1]
    yield start
    for server in servers:
        server.close()


@pytest.fixture(scope="module")
def tls(tmp_path_factory):
    """(server context, certificate file) for https on localhost, made with the openssl program."""
    if shutil.which("openssl") is None:
        pytest.skip("needs the openssl program")
    folder = tmp_path_factory.mktemp("tls")
    cert, key = str(folder / "cert.pem"), str(folder / "key.pem")
    subprocess.run(["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1", "-nodes",
                    "-keyout", key, "-out", cert, "-days", "2", "-subj", "/CN=localhost",
                    "-addext", "subjectAltName=DNS:localhost"], check=True, capture_output=True)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert, key)
    return context, cert


def event(obj, chunked=False):
    data = b"data: " + (obj if isinstance(obj, bytes) else json.dumps(obj).encode()) + b"\n\n"
    return b"%x\r\n%s\r\n" % (len(data), data) if chunked else data


def text(content, finish=None):
    return {"choices": [{"delta": {"content": content}, "finish_reason": finish}]}


def grok_done(answer="ok", **extra):
    return {"type": "response.completed", "response": {
        "model": "grok-4.7", "status": "completed", "usage": None, **extra,
        "output": [{"type": "message", "content": [{"type": "output_text", "text": answer}]}]}}


def answer(conn, _request=None):
    """A short, complete answer that the readers of all three nodes understand."""
    conn.sendall(SSE + b"Connection: close\r\n\r\n" + event(text("ok", "stop")) + event(grok_done())
                 + event(b"[DONE]"))


def ask(module, url, monkeypatch, body=None):
    """One request of `module` to `url`; returns the answer's text."""
    body = {"q": "hi"} if body is None else body
    if module is lsv:
        return "".join(lsv._request(url, "m", KEY, body).text)
    monkeypatch.setattr(module, "BASE_URL", url)
    args = (body, "any provider") if module is orv else (body,)
    return "".join(module._request("p/m" if module is orv else "grok-4.7", KEY, *args).text)


NODES = pytest.mark.parametrize("module", [orv, gv, lsv], ids=["openrouter", "grok", "llm_suite"])


# ---------------------------------------------------------------- the upload
@pytest.mark.parametrize("module", [orv, lsv], ids=["openrouter", "llm_suite"])  # Grok sends with OpenRouter's code
def test_an_upload_may_take_longer_than_the_connect_timeout(module, serve, monkeypatch):
    def slowly(conn, request):
        left = request.length - len(request.body)
        while left > 0:
            left -= len(conn.recv(min(left, 1 << 16)))
            time.sleep(0.02)
        answer(conn)

    server = serve(slowly, read_body=False, rcvbuf=1 << 16)
    monkeypatch.setattr(module, "TIMEOUT", (1, 10))
    started = time.monotonic()
    assert ask(module, server.url, monkeypatch, {"image": "A" * 8_000_000}) == "ok"
    assert time.monotonic() - started > 1.5  # else this proves nothing


def test_every_attempt_sends_the_whole_body(serve, monkeypatch):
    def busy_once(conn, _request):
        if len(server.requests) == 1:
            conn.sendall(b"HTTP/1.1 503 Busy\r\nContent-Length: 0\r\nRetry-After: 0\r\n\r\n")
        else:
            answer(conn)

    server = serve(busy_once)
    body = {"image": "A" * 100_000}
    assert ask(orv, server.url, monkeypatch, body) == "ok"
    assert [json.loads(r.body) for r in server.requests] == [body, body]
    assert all(f"content-length: {r.length}" in r.head.lower() and "chunked" not in r.head for r in server.requests)


# ---------------------------------------------------------------- Cancel
MM = orv.comfy.model_management


def _workers():
    return [t for t in threading.enumerate() if "_stream_worker" in t.name]


def _cancel(module, server, monkeypatch, when, body=None):
    """Ask, press Cancel once `when` is set, and return what the node raised. The worker must be gone soon after."""
    def check():
        if when.is_set():
            raise conftest.InterruptProcessingException()

    monkeypatch.setattr(MM, "throw_exception_if_processing_interrupted", check)
    with pytest.raises(conftest.InterruptProcessingException):
        ask(module, server.url, monkeypatch, body)
    deadline = time.monotonic() + 3
    while _workers() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not _workers(), "the worker still waits for the server"


class Watcher:
    """A handler that sends `first` (or nothing, not even headers), waits, and notes when the client goes away."""

    def __init__(self, first=None):
        self.first = CHUNKED + event(first, chunked=True) if first else b""
        self.ready, self.gone = threading.Event(), threading.Event()

    def __call__(self, conn, _request):
        if self.first:
            conn.sendall(self.first)
        self.ready.set()
        try:
            conn.settimeout(8)
            while conn.recv(1 << 16):
                pass
        except TimeoutError:
            return  # still connected
        except OSError:
            pass
        self.gone.set()


@NODES
@STARTED
def test_cancel_disconnects_at_once(module, started, serve, monkeypatch):
    # A server that sees the client leave can stop working. llama-server sends nothing at all before its first token.
    watcher = Watcher({"type": "response.created"} if started else None)
    _cancel(module, serve(watcher), monkeypatch, watcher.ready)
    assert watcher.gone.wait(2)


@STARTED
def test_cancel_disconnects_at_once_over_https(started, serve, tls, monkeypatch):
    context, cert = tls
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", cert)
    watcher = Watcher({"type": "response.created"} if started else None)
    server = serve(watcher, tls=context)
    _cancel(orv, server, monkeypatch, watcher.ready)
    assert watcher.gone.wait(2)
    server.handle = answer
    monkeypatch.setattr(MM, "throw_exception_if_processing_interrupted", lambda: None)
    assert ask(orv, server.url, monkeypatch) == "ok"  # and an uncancelled request works the same


def test_cancel_ends_an_upload(serve, monkeypatch):
    started, release = threading.Event(), threading.Event()

    def never_reads(_conn, _request):
        started.set()
        release.wait(8)

    if os.name == "nt":
        # Windows does not wake an upload that waits for a server which stopped reading: it ends at the connect timeout.
        monkeypatch.setattr(lsv, "TIMEOUT", (1.5, 600))
    server = serve(never_reads, read_body=False, rcvbuf=1 << 16)
    try:
        _cancel(lsv, server, monkeypatch, started, {"image": "A" * 8_000_000})
    finally:
        release.set()


def test_a_request_given_up_after_an_error_disconnects_too(serve, monkeypatch):
    watcher = Watcher({"error": {"message": "slot failed"}})
    with pytest.raises(RuntimeError, match="slot failed"):
        ask(lsv, serve(watcher).url, monkeypatch)
    assert watcher.gone.wait(2)


def test_cancel_before_the_connection_is_there():
    stop = load("llm_common").StopSignal()
    stop.set()  # nothing to close yet: no error
    ours, theirs = socket.socketpair()
    with ours, theirs:
        theirs.settimeout(2)
        stop.connected(ours)  # made after the cancel: ended at once
        assert theirs.recv(1) == b""
    stop.set()  # already closed: no error


def test_the_connection_is_watched_through_a_proxy(serve, monkeypatch):
    watcher = Watcher()
    proxy = serve(watcher)
    monkeypatch.delenv("NO_PROXY")
    monkeypatch.setenv("HTTP_PROXY", proxy.url)
    _cancel(orv, types.SimpleNamespace(url="http://openrouter.invalid"), monkeypatch, watcher.ready)
    assert watcher.gone.wait(2) and proxy.requests[0].path.startswith("http://openrouter.invalid/")


# ---------------------------------------------------------------- reading the stream
def _reply(*chunks):
    return types.SimpleNamespace(iter_content=lambda size: iter(chunks))


@pytest.mark.parametrize("chunks,lines", [
    ([b"a\nb\n"], [b"a", b"b"]), ([b"a", b"b", b"\n", b"c"], [b"ab", b"c"]),
    ([b"a\r\n\r\nb\r", b"\nc"], [b"a", b"", b"b", b"c"]),
    ([b"\n\n"], [b"", b""]), ([], []), ([b"", b"x"], [b"x"]),
    ("a\u2028b\u0085\n".encode(), ["a\u2028b\u0085".encode()]),
])
def test_read_lines(chunks, lines):
    chunks = [chunks] if isinstance(chunks, bytes) else chunks
    assert list(load("llm_common").read_lines(_reply(*chunks))) == lines


def test_a_line_of_megabytes_is_read_in_a_moment(serve, monkeypatch):
    # xAI's last event is one long line that repeats the answer and holds the encrypted thinking.
    last = grok_done(encrypted="A" * 3_000_000)
    server = serve(lambda conn, _request: conn.sendall(SSE + b"Connection: close\r\n\r\n" + event(last)))
    started = time.monotonic()
    assert ask(gv, server.url, monkeypatch) == "ok"
    assert time.monotonic() - started < 3  # about 0.1 s; copying the unfinished line for every piece took over 10 s


def test_an_event_is_passed_on_as_soon_as_it_arrives(serve, monkeypatch):
    seen, sent_second = threading.Event(), []

    def one_at_a_time(conn, _request):
        conn.sendall(CHUNKED + event(text("a"), chunked=True))
        sent_second.append(seen.wait(5))  # only goes on once the node has the first event
        conn.sendall(event(text("b", "stop"), chunked=True) + event(b"[DONE]", chunked=True) + b"0\r\n\r\n")

    feed = orv._Answer.feed
    monkeypatch.setattr(orv._Answer, "feed", lambda self, obj, *a: feed(self, obj, *a) or seen.set())
    assert ask(orv, serve(one_at_a_time).url, monkeypatch) == "ab"
    assert sent_second == [True]


# ---------------------------------------------------------------- a connection that breaks
def _cut(*events):
    """A chunked reply that ends without its last chunk, as when the connection breaks."""
    return lambda conn, _request: conn.sendall(CHUNKED + b"".join(event(e, chunked=True) for e in events))


@pytest.mark.parametrize("module", [orv, lsv], ids=["openrouter", "llm_suite"])
def test_a_finished_answer_survives_a_broken_connection(module, serve, monkeypatch):
    assert ask(module, serve(_cut(text("A cat."), text("", "stop"))).url, monkeypatch) == "A cat."
    with pytest.raises(RuntimeError, match="broke while|Lost the connection"):
        ask(module, serve(_cut(text("A c"))).url, monkeypatch)  # not finished: still an error


def test_a_finished_grok_answer_survives_a_broken_connection(serve, monkeypatch):
    # Its last event holds the whole answer, so the node stops reading there.
    assert ask(gv, serve(_cut(grok_done("A cat."))).url, monkeypatch) == "A cat."
    with pytest.raises(RuntimeError, match="broke while"):
        ask(gv, serve(_cut({"type": "response.output_text.delta", "delta": "A c"})).url, monkeypatch)


def test_llm_suite_gives_up_when_only_pings_arrive(serve, monkeypatch):
    def pings(conn, _request):
        conn.sendall(CHUNKED + event(text("a"), chunked=True))
        for _ in range(60):
            conn.sendall(b"8\r\n: ping\n\n\r\n")
            time.sleep(0.05)

    monkeypatch.setattr(lsv, "STALL_LIMIT", 0.3, raising=False)
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="only keep-alive pings"):
        ask(lsv, serve(pings).url, monkeypatch)
    assert time.monotonic() - started < 2


# ---------------------------------------------------------------- LLM Suite: thinking inside the text
@pytest.mark.parametrize("level,reply,finish,want", [
    ("model default", "<think>\nThe user wants", "length", ("", "The user wants")),
    ("model default", "<think>\nThe user wants", "stop", ("", "The user wants")),
    ("model default", " <think>why</think>\n\nA cat.", "stop", ("A cat.", "why")),
    ("on", "The user wants it.\n</think>\n\nA cat.", "stop", ("A cat.", "The user wants it.")),
    # Not clearly the model's own thinking: the text stays as it is.
    ("model default", "I say.\n</think>\n\nA cat.", "stop", ("I say.\n</think>\n\nA cat.", "")),
    ("off", "I say.\n</think>\n\nA cat.", "stop", ("I say.\n</think>\n\nA cat.", "")),
    ("on", "Close it with `</think>` then.", "stop", ("Close it with `</think>` then.", "")),
    ("on", "Write\n<think>\nx\n</think>\nfirst.", "stop", ("Write\n<think>\nx\n</think>\nfirst.", "")),
    ("on", "a\n</think>\nb\n</think>\nc", "stop", ("a\n</think>\nb\n</think>\nc", "")),
])
def test_thinking_tags_in_the_text(level, reply, finish, want, monkeypatch):
    def request(*_args):
        result = lsv._Answer("m")
        result.feed(text(reply, finish))
        return result

    monkeypatch.setattr(lsv, "_request", request)
    got, thoughts, status = lsv.ask_llm_suite("u", "m", "m", "", level, "", "hi", [], 10, -1.0, 0, "", "")
    assert (got, thoughts) == want
    assert ("no answer text: thinking used up" in status) == (finish == "length")


# ---------------------------------------------------------------- the nodes
def _nodes(monkeypatch, send):
    """Every node as a function of its inputs, with `send(prompt)` in place of the request."""
    def fake(position):
        def request(*args):
            return send(args[position]) or (f"A:{args[position]}", "", "status")
        return request

    monkeypatch.setattr(orv, "get_models", lambda **k: None)
    monkeypatch.setattr(orv, "ask_openrouter", fake(5))
    monkeypatch.setattr(gv, "ask_grok", fake(4))
    monkeypatch.setattr(lsv, "ask_llm_suite", fake(6))
    monkeypatch.setattr(lsv, "list_models", lambda base, key: {"data": [{"id": "m", "state": "loaded"}]})
    monkeypatch.setattr(lsv, "_check_vision", lambda *a: None)
    monkeypatch.setattr(lsv, "where_it_runs", lambda *a: ("", ""))
    base = dict(thinking=["low"], system_prompt=[""], max_tokens=[10], seed=[0], api_key=[KEY])

    def run(module, **kw):
        node = {orv: "RulZOpenRouterVision", gv: "RulZGrokVision", lsv: "RulZLLMSuiteVision"}[module]
        own = {"model": [{orv: "p/m", gv: "grok-4.7", lsv: "loaded model"}[module]]}
        if module is not gv:
            own["temperature"] = [-1.0]
        return getattr(module, node)().ask(**{**base, **own, **kw})
    return run


@NODES
def test_a_failed_request_says_which_one_it_was(module, dirs, monkeypatch):
    def second_fails(prompt):
        if prompt == "b":
            raise RuntimeError("declined: content filter")

    run = _nodes(monkeypatch, second_fails)
    with pytest.raises(RuntimeError, match=r"^Request 2 of 3 failed: declined: content filter\. .*are lost"):
        run(module, prompt=["a", "b", "c"])
    with pytest.raises(RuntimeError, match=r"^Request 2 of 3 failed: .*are in the cache: run again"):
        run(module, prompt=["a", "b", "c"], cache=["read and write"])
    with pytest.raises(RuntimeError, match=r"^declined: content filter$"):
        run(module, prompt=["b"])


def test_a_missing_key_is_not_a_failed_request(monkeypatch):
    run = _nodes(monkeypatch, lambda prompt: None)
    for module in (orv, gv):
        with pytest.raises(RuntimeError, match="^No .* API key found"):
            run(module, prompt=["a", "b"], api_key=[""])


@NODES
def test_an_empty_image_batch_is_noted_but_not_stored(module, dirs, monkeypatch):
    note = "the connected image batch is empty: no image was sent"
    run = _nodes(monkeypatch, lambda prompt: None)
    empty = [torch.zeros(0, 8, 8, 3)]
    out = run(module, prompt=["a", "b"], image=empty, cache=["read and write"])
    assert out["ui"]["text"] == [f"status  |  {note}\nstatus  |  {note}"] and out["result"][0] == ["A:a", "A:b"]
    # the same request without a batch
    assert note not in run(module, prompt=["a"], cache=["read and write"])["ui"]["text"][0]
    assert note in run(module, prompt=["a"], image=empty, cache=["read and write"])["ui"]["text"][0]
    assert note not in run(module, prompt=["a"], image=[torch.zeros(1, 8, 8, 3)])["ui"]["text"][0]


@NODES
def test_a_linked_model_is_accepted(module):
    node = next(iter(module.NODE_CLASS_MAPPINGS.values()))
    assert node.VALIDATE_INPUTS((None,)) is True  # what ComfyUI passes for a link to a node that has not run
    assert node.VALIDATE_INPUTS(("",)) is not True


def test_grok_hashes_each_frame_once_per_run(dirs, monkeypatch):
    run, calls, digest = _nodes(monkeypatch, lambda prompt: None), [], cache.frame_digest
    monkeypatch.setattr(cache, "frame_digest", lambda frame: calls.append(1) or digest(frame))
    kw = dict(image=[torch.rand(2, 8, 8, 3)], cache=["read and write"])
    first = run(gv, prompt=["a", "b", "c"], **kw)
    assert len(calls) == 2 and cache.CACHED_NOTE not in first["ui"]["text"][0]
    assert run(gv, prompt=["a", "b", "c"], **kw)["ui"]["text"][0].count(cache.CACHED_NOTE) == 3


def test_the_cache_key_is_the_same_as_before():
    # Answers stored by an older version must still be found.
    frame = torch.arange(4 * 5 * 3, dtype=torch.float32).reshape(4, 5, 3) / 60
    want = "ba55c4f7eb9b6f7e01737117bf43fdd5d774e7859d0d22478b19cb41df37f0ba"
    assert cache.make_key("grok", [frame, frame[:, :, :1]], model="m", seed=1) == want
    if hasattr(cache, "run_digests"):
        assert cache.make_key("grok", [frame, frame[:, :, :1]], digest=cache.run_digests(), model="m", seed=1) == want


# ---------------------------------------------------------------- key files
@NODES
@pytest.mark.parametrize("encoding,bom", [("utf-16-le", codecs.BOM_UTF16_LE), ("utf-16-be", codecs.BOM_UTF16_BE),
                                          ("utf-8", codecs.BOM_UTF8), ("utf-8", b"")])
def test_a_key_file_in_the_encodings_windows_writes(module, encoding, bom, tmp_path, monkeypatch):
    path = tmp_path / "key.txt"
    path.write_bytes(bom + f"\r\n {KEY} \r\nsecond\r\n".encode(encoding))
    monkeypatch.setattr(module, "KEY_FILE", str(path))
    assert module._checked_key("") == KEY


@NODES
def test_a_damaged_key_file_gives_a_clear_error(module, tmp_path, monkeypatch):
    path = tmp_path / "key.txt"
    monkeypatch.setattr(module, "KEY_FILE", str(path))
    for data in (b"key-\xff\xe9", "key".encode("utf-16-le")):  # not UTF-8; UTF-16 without its mark
        path.write_bytes(data)
        with pytest.raises(RuntimeError, match="characters that cannot be sent"):
            module._checked_key("")
    path.write_bytes(b"\xff\xfe\r")  # UTF-16 cut in the middle of a character
    assert module._resolve_key("") == "\ufffd"


def test_read_key_file_without_a_key(tmp_path):
    read = load("llm_common").read_key_file
    (tmp_path / "blank.txt").write_text(" \n\n")
    assert read(str(tmp_path / "blank.txt")) == read(str(tmp_path / "missing.txt")) == read(str(tmp_path)) == ""


# ---------------------------------------------------------------- llm_common: which request failed
@pytest.mark.parametrize("index,mode,want", [
    (0, "off", "Request 1 of 3 failed: it broke"),
    (2, "off", "Request 3 of 3 failed: it broke. "
               "The answers before it are lost, and running again asks for them again. "
               "With cache on 'read and write' and a fixed seed, the finished answers of a run that fails are kept."),
    (2, "read and write", "Request 3 of 3 failed: it broke. The finished answers before it are in the cache: run again "
                          "with the same seed to send only the rest."),
    (2, "refresh", "Request 3 of 3 failed: it broke. "
                   "The finished answers before it are in the cache: set cache to 'read "
                   "and write' and run again with the same seed to send only the rest."),
])
def test_request_number(index, mode, want):
    request_number = load("llm_common").request_number
    with pytest.raises(RuntimeError) as info:
        with request_number(index, 3, mode):
            raise RuntimeError("it broke")
    assert str(info.value) == want
    with pytest.raises(RuntimeError, match="^it broke$"):
        with request_number(0, 1, mode):
            raise RuntimeError("it broke")
    with pytest.raises(conftest.InterruptProcessingException):
        with request_number(index, 3, mode):
            raise conftest.InterruptProcessingException()


def test_add_note():
    add_note = load("llm_common").add_note
    assert add_note("m", "n") == "m  |  n" and add_note("", "n") == "n"


# ---------------------------------------------------------------- the model lists
def test_model_list_waits_once_and_keeps_a_late_list():
    release, calls = threading.Event(), []

    def fetch():
        calls.append(1)
        release.wait(5)
        return ["a", "b"]

    models = load("llm_common").ModelList(fetch, wait=0.2)
    assert models.get(wait=0) is None  # starts the fetch, does not wait
    started = time.monotonic()
    assert models.get() is None
    assert 0.1 < time.monotonic() - started < 1
    started = time.monotonic()
    assert [models.get() for _ in range(5)] == [None] * 5
    assert time.monotonic() - started < 0.15  # only the first caller waits
    release.set()
    assert models.get(wait=5) == ["a", "b"] and calls == [1]
    models.get().append("c")
    assert models.get() == ["a", "b"]  # a copy


def test_model_list_wait_counts_from_the_start_of_the_fetch():
    release = threading.Event()
    models = load("llm_common").ModelList(lambda: release.wait(5) and ["a"], wait=0.3)
    models.get(wait=0)
    time.sleep(0.35)  # ComfyUI starts, then the first page asks
    started = time.monotonic()
    assert models.get() is None and time.monotonic() - started < 0.2
    release.set()


@pytest.mark.parametrize("result", [[], None, OSError("offline")], ids=["empty", "none", "error"])
def test_model_list_tries_a_failed_fetch_again_later(result):
    calls = []

    def fetch():
        calls.append(1)
        if len(calls) > 1:
            return ["a"]
        if isinstance(result, Exception):
            raise result
        return result

    models = load("llm_common").ModelList(fetch, wait=5, retry=0.3)
    assert models.get() is None and models.get(wait=5) is None and calls == [1]
    time.sleep(0.35)
    assert models.get(wait=5) == ["a"] and calls == [1, 1]


def test_the_first_node_list_tries_again_when_the_network_came_up_after_the_start(monkeypatch):
    """The fetch at import fails when ComfyUI starts before the network does."""
    calls = []

    def fetch(*args, **kwargs):
        calls.append(1)
        if len(calls) % 2:
            raise requests.ConnectionError("offline")
        entry = {"id": "live/model", "architecture": {"input_modalities": ["image"], "output_modalities": ["text"]}}
        return types.SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: {"data": [entry]})

    models = load("llm_common").ModelList(lambda: fetch() and ["a"], wait=5)
    assert models.get(wait=0) is None
    models.get(wait=5)
    assert models.get() == ["a"] and calls == [1, 1]
    calls.clear()

    monkeypatch.setattr(orv.requests, "get", fetch)
    for name, value in (("_META", {}), ("_DROPDOWN", None), ("_NEXT_TRY", 0.0), ("_INPUT_TYPES_WAITED", False)):
        monkeypatch.setattr(orv, name, value)
    assert orv.get_models(wait=5) == orv.FALLBACK_MODELS and calls == [1]
    assert orv.get_models(wait=5) == orv.FALLBACK_MODELS and calls == [1]  # a run waits for the retry time
    assert "live/model" in orv.get_models(input_types=True) and calls == [1, 1]


def test_a_page_that_waited_for_a_hanging_start_up_fetch_does_not_start_the_long_pause():
    release, calls = threading.Event(), []

    def fetch():
        calls.append(1)
        if len(calls) == 1:
            release.wait(5)
            raise OSError("offline")
        return ["a"]

    models = load("llm_common").ModelList(fetch, wait=0.1)
    models.get(wait=0)
    assert models.get() is None  # the first page gives up waiting
    release.set()
    deadline = time.monotonic() + 5
    while models._inflight is not None and time.monotonic() < deadline:
        time.sleep(0.01)
    assert models.get(wait=5) == ["a"]  # the next one asks again


def test_grok_node_list_does_not_wait_for_a_dead_network(monkeypatch):
    release, done = threading.Event(), []

    def slow(*args, **kwargs):
        release.wait(10)
        entry = {"id": "grok-9", "input_modalities": ["image"], "output_modalities": ["text"]}
        return types.SimpleNamespace(status_code=200, json=lambda: {"models": [entry]})

    monkeypatch.setattr(gv.requests, "get", slow)
    monkeypatch.setenv("XAI_API_KEY", KEY)
    monkeypatch.setattr(gv, "_META", {})
    if hasattr(gv, "_fetch_models"):
        monkeypatch.setattr(gv, "_MODELS", load("llm_common").ModelList(gv._fetch_models, wait=0.2))
    thread = threading.Thread(target=lambda: done.append(gv.RulZGrokVision.INPUT_TYPES()["required"]["model"][0]))
    thread.start()
    thread.join(2)
    release.set()
    in_time = list(done)
    thread.join(5)
    assert in_time == [gv.FALLBACK_MODELS]
    deadline = time.monotonic() + 5
    while "grok-9" not in gv.get_models() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert gv.get_models() == [gv.DEFAULT_MODEL, "grok-9"] and "grok-9" in gv._META  # the late list is kept


@pytest.mark.parametrize("name,env,calls", [
    ("openrouter_vision", {}, 1), ("grok_vision", {"XAI_API_KEY": KEY}, 1), ("grok_vision", {}, 0)])
def test_the_model_list_is_asked_for_when_comfyui_starts(name, env, calls, monkeypatch):
    if name == "grok_vision" and os.path.exists(os.path.join(ROOT, "xai_api_key.txt")):
        pytest.skip("there is a key file")
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    asked = []

    def get(url, **kwargs):
        asked.append(url)
        raise OSError("offline")

    monkeypatch.setattr(requests, "get", get)
    spec = importlib.util.spec_from_file_location(f"rulznodes.{name}_again", os.path.join(ROOT, f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    started = time.monotonic()
    spec.loader.exec_module(module)
    assert time.monotonic() - started < 1  # the import itself does not wait
    deadline = time.monotonic() + (2 if calls else 0.2)
    while len(asked) < max(calls, 1) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert len(asked) == calls and all(url.endswith("models") for url in asked)


def test_openrouter_node_list_waits_less_than_a_run(monkeypatch):
    release = threading.Event()

    def slow(*args, **kwargs):
        release.wait(10)
        raise OSError("offline")

    monkeypatch.setattr(orv.requests, "get", slow)
    for name, value in (("_META", {}), ("_DROPDOWN", None), ("_NEXT_TRY", 0.0), ("_INPUT_TYPES_WAITED", False)):
        monkeypatch.setattr(orv, name, value)
    try:
        started = time.monotonic()
        assert orv.get_models(input_types=True) == orv.FALLBACK_MODELS
        assert time.monotonic() - started < 3 < orv.LIST_WAIT
    finally:
        release.set()
        while orv._INFLIGHT is not None:
            time.sleep(0.01)


# ---------------------------------------------------------------- LLM Suite: another model behind 'loaded model'
@pytest.fixture
def suite(serve, monkeypatch):
    """A fake LLM Suite that lists `suite.models`; `suite.changed(...)` is IS_CHANGED as ComfyUI calls it."""
    def handle(conn, _request):
        body = json.dumps({"data": state.models}).encode()
        conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\nConnection: close\r\n\r\n%s" % (len(body), body))

    def changed(model="loaded model", **inputs):
        inputs = {"server_url": state.server.url, "prompt": "hi", "seed": 1, **inputs}
        return lsv.RulZLLMSuiteVision.IS_CHANGED(model=[model], **{k: [v] for k, v in inputs.items()})

    state = types.SimpleNamespace(models=[], server=serve(handle), changed=changed)
    if hasattr(lsv, "_LAST_LOADED"):
        monkeypatch.setattr(lsv, "_LAST_LOADED", {})
    monkeypatch.setattr(lsv, "_NO_ANSWER", {}, raising=False)
    monkeypatch.setenv("RULZ_LLM_SUITE_URL", state.server.url)
    return state


def _model(name, state="loaded"):
    return {"id": name, "path": f"lib/{name}.gguf", "state": state}


def test_loading_another_model_runs_the_node_again(suite):
    suite.models = [_model("gemma"), _model("qwen", "not-loaded")]
    first = suite.changed()
    assert first == suite.changed() == "lib/gemma.gguf"
    suite.models = [_model("gemma", "not-loaded"), _model("qwen")]
    assert suite.changed() == "lib/qwen.gguf"
    suite.models = [_model("gemma", "not-loaded"), _model("qwen", "not-loaded")]
    assert suite.changed() == "lib/qwen.gguf"  # unloaded: the answer the node has stays valid
    suite.server.close()
    assert suite.changed() == "lib/qwen.gguf"  # and also when LLM Suite was closed


def test_a_model_picked_by_name_is_not_looked_up(suite):
    suite.models = [_model("gemma")]
    assert suite.changed("gemma") == suite.changed("other") == ""
    node = lsv.RulZLLMSuiteVision
    assert node.IS_CHANGED(model=(None,), server_url=[suite.server.url]) == ""  # linked: not known yet
    assert node.IS_CHANGED(model=["loaded model"], server_url=(None,)) == ""
    assert suite.server.requests == []


def test_the_look_up_never_raises_and_never_waits_long(serve, monkeypatch):
    silent = serve(lambda conn, _request: time.sleep(4))
    monkeypatch.setattr(lsv, "_LAST_LOADED", {}, raising=False)
    started = time.monotonic()
    for url in (silent.url, "ftp://nowhere", "http://127.0.0.1:1", ""):
        monkeypatch.setenv("RULZ_LLM_SUITE_URL", url or "http://127.0.0.1:1")  # "" alone is the user's own server
        assert lsv.RulZLLMSuiteVision.IS_CHANGED(model=["loaded model"], server_url=[url], api_key=["bad key"]) == ""
    assert time.monotonic() - started < 6


def test_one_unanswered_look_up_counts_for_every_node_of_the_workflow(serve, monkeypatch):
    silent = serve(lambda conn, _request: time.sleep(4))
    monkeypatch.setenv("RULZ_LLM_SUITE_URL", silent.url)
    monkeypatch.setattr(lsv, "_LAST_LOADED", {silent.url: "lib/gemma.gguf"}, raising=False)
    monkeypatch.setattr(lsv, "_NO_ANSWER", {}, raising=False)
    monkeypatch.setattr(lsv, "NO_ANSWER_FOR", 0.5, raising=False)
    look_up = lambda: lsv.RulZLLMSuiteVision.IS_CHANGED(model=["loaded model"], server_url=[silent.url])  # noqa: E731
    assert look_up() == "lib/gemma.gguf"
    started = time.monotonic()
    assert [look_up() for _ in range(5)] == ["lib/gemma.gguf"] * 5
    assert time.monotonic() - started < 0.4 and len(silent.requests) == 1
    time.sleep(0.5)
    look_up()
    assert len(silent.requests) == 2  # asked again a little later


def test_the_look_up_uses_the_same_key_as_the_run(suite, monkeypatch):
    def sent():
        lines = suite.server.requests[-1].head.split("\r\n")
        return [line for line in lines if line.lower().startswith("authorization")]

    suite.models = [_model("gemma")]
    monkeypatch.setenv("RULZ_LLM_SUITE_API_KEY", "stored-key")
    assert suite.changed() and sent() == ["Authorization: Bearer stored-key"]
    assert suite.changed(api_key="typed-key") and sent() == ["Authorization: Bearer typed-key"]


# ---------------------------------------------------------------- the cache tooltip
def test_the_cache_tooltip_says_what_the_seed_does():
    assert "control after generate" in cache.CACHE_TOOLTIP and "fixed" in cache.CACHE_TOOLTIP
