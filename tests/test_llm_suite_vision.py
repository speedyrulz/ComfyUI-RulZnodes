"""RulZ LLM Suite Vision: offline tests against a fake RulZ LLM Suite on 127.0.0.1."""
import json
import os
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

import pytest
import torch

from conftest import InterruptProcessingException, load

COMFY_NAME = "cuda:0 NVIDIA GeForce RTX 5060 Ti : cudaMallocAsync"
FLAG = {"interrupt": False}

# ---- fake LLM Suite: behavior in S (reset per test), every request in REC ----
S = {}
REC = []
lsv = None
NODE = None
URL = ""
IMG = torch.rand(1, 16, 16, 3)


def model(mid, state="loaded", **extra):
    e = {"id": mid, "object": "model", "owned_by": "rulz", "path": mid + "-path", "state": state}
    e.update(extra)
    return e


def cloud(mid, state="loaded"):
    return {"id": mid, "object": "model", "owned_by": "openrouter", "state": state,
            "cloud": {"provider": "openrouter", "free": False}}


def sse(chunks, done=True, headers=None, delay=0.0):
    def h(handler):
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        for k, v in (headers or {}).items():
            handler.send_header(k, v)
        handler.send_header("Connection", "close")
        handler.end_headers()
        try:
            for c in chunks:
                handler.wfile.write(b"data: " + json.dumps(c).encode() + b"\n\n")
                handler.wfile.flush()
                if delay:
                    time.sleep(delay)
            if done:
                handler.wfile.write(b"data: [DONE]\n\n")
                handler.wfile.flush()
        except OSError:
            pass
        handler.close_connection = True
    return h


def delta(content=None, reasoning=None, finish=None, **extra):
    d = {}
    if content is not None:
        d["content"] = content
    if reasoning is not None:
        d["reasoning_content"] = reasoning
    c = {"choices": [{"index": 0, "delta": d, "finish_reason": finish}]}
    c.update(extra)
    return c


def normal_chunks(text="Hello world", think="hmm"):
    out = []
    if think:
        out.append(delta(reasoning=think))
    out.append(delta(content=text))
    out.append(delta(finish="stop", timings={"prompt_n": 12, "cache_n": 3, "predicted_n": 7,
                                              "predicted_per_second": 42.55}))
    return out


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, *a):
        pass

    def _json(self, status, obj):
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _record(self, body=None):
        u = urlparse(self.path)
        REC.append({"method": self.command, "path": u.path, "raw": self.path, "query": parse_qs(u.query),
                    "headers": dict(self.headers), "body": body})

    def _auth(self):
        want = S.get("auth")
        if want and self.headers.get("Authorization") != f"Bearer {want}":
            self._json(401, {"error": {"message": "Invalid API key.", "type": "auth"}})
            return False
        return True

    def do_GET(self):
        self._record()
        if not self._auth():
            return
        path = urlparse(self.path).path
        if path == "/v1/models":
            if S.get("models_status"):
                return self._json(S["models_status"], {"error": {"message": "boom"}})
            return self._json(200, {"object": "list", "data": S["models"]})
        if path == "/props":
            status, body = S["props"]
            return self._json(status, body if body is not None else {"error": {"message": "x"}})
        if path.startswith("/v1/models/") and path.endswith("/load-config"):
            status, body = S["load"]
            return self._json(status, body if body is not None else {"error": {"message": "x"}})
        self._json(404, {"error": {"message": "nope"}})

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(n)
        try:
            body = json.loads(raw)
        except ValueError:
            body = None
        self._record(body)
        if not self._auth():
            return
        if urlparse(self.path).path != "/v1/chat/completions":
            return self._json(404, {"error": {"message": "nope"}})
        fn = S.get("chat") or sse(normal_chunks())
        fn(self)


def wait_fetch(limit=10.0):
    """Wait until no dropdown fetch thread is running, so it cannot change module state under another test."""
    end = time.monotonic() + limit
    while lsv._INFLIGHT is not None and time.monotonic() < end:
        time.sleep(0.02)
    assert lsv._INFLIGHT is None, "a model-list fetch thread did not finish"


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _defaults():
    S.clear()
    S.update(models=[model("m1")], props=(200, {"modalities": {"vision": True}}), load=(200, None),
             chat=None, auth=None)


@pytest.fixture(scope="module", autouse=True)
def _suite():
    """Start the fake LLM Suite, point the node at it, import the node (which starts a first model-list fetch)."""
    global lsv, NODE, URL
    server = ThreadingHTTPServer(("127.0.0.1", 0), H)
    server.daemon_threads = True
    URL = f"http://127.0.0.1:{server.server_address[1]}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    mp = pytest.MonkeyPatch()
    mp.setenv("RULZ_LLM_SUITE_URL", URL)
    mp.delenv("RULZ_LLM_SUITE_API_KEY", raising=False)
    _defaults()
    lsv = load("llm_suite_vision")
    NODE = lsv.RulZLLMSuiteVision()
    wait_fetch()
    yield
    wait_fetch()
    mp.undo()
    server.shutdown()
    server.server_close()


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    """Per test: default fake behavior, an empty request log, a clean model-list cache, no leftover fetch thread."""
    _defaults()
    REC.clear()
    FLAG["interrupt"] = False
    wait_fetch()
    monkeypatch.setenv("RULZ_LLM_SUITE_URL", URL)
    monkeypatch.delenv("RULZ_LLM_SUITE_API_KEY", raising=False)
    monkeypatch.setattr(lsv, "_FETCHED_AT", 0.0)
    monkeypatch.setattr(lsv, "_DROPDOWN", None)
    monkeypatch.setattr(lsv, "_LAST_OK", False)
    # The stand-in comfy.model_management has no get_torch_device_name; the node reads it inside a try/except.
    mm = lsv.comfy.model_management
    monkeypatch.setattr(mm, "get_torch_device_name", lambda d: COMFY_NAME, raising=False)
    yield
    wait_fetch()


def run(model="loaded model", thinking="model default", system="", prompt="hi", max_tokens=100,
        temperature=-1.0, seed=5, image=None, mode=None, url=None, key=None):
    kw = dict(model=[model], thinking=[thinking], system_prompt=[system], prompt=[prompt],
              max_tokens=[max_tokens], temperature=[temperature], seed=[seed])
    if image is not None:
        kw["image"] = [image]
    if mode:
        kw["image_mode"] = [mode]
    kw["server_url"] = [url or URL]
    if key is not None:
        kw["api_key"] = [key]
    return NODE.ask(**kw)


def chats():
    return [r for r in REC if r["method"] == "POST"]


def status_of(res):
    return res["ui"]["text"][0]


def raises(fn, exc=RuntimeError):
    try:
        fn()
    except exc as e:
        return e
    return None


GPUS2 = [{"index": 0, "name": "NVIDIA GeForce RTX 4060 Ti"}, {"index": 1, "name": "NVIDIA GeForce RTX 5060 Ti"}]


def test_one_loaded_model_basic(monkeypatch):
    S["models"] = [model("m1"), model("m2", "not-loaded")]
    S["load"] = (200, {"state": "loaded", "loaded_config": {"gpuLayers": "all", "splitMode": "single", "mainGpu": 0},
                       "gpus": [{"index": 0, "name": "NVIDIA GeForce RTX 4060 Ti"},
                                {"index": 1, "name": "NVIDIA GeForce RTX 5060 Ti"}]})
    res = run()
    assert res["result"][0] == ["Hello world"], res
    assert res["result"][1] == ["hmm"], res
    st = status_of(res)
    assert "m1" in st and "42.6 tok/s" in st or "42.5 tok/s" in st, st
    assert "15 tokens in, 7 out" in st, st
    assert "on RTX 4060 Ti" in st and "same GPU" not in st, st
    ps = chats()
    assert len(ps) == 1 and ps[0]["body"]["model"] == "m1-path"
    assert all("model" in p["body"] and p["body"]["model"] for p in ps)
    assert ps[0]["body"]["stream"] is True and ps[0]["body"]["max_tokens"] == 100
    assert ps[0]["headers"].get("Accept") == "text/event-stream"
    assert "Authorization" not in ps[0]["headers"]
    assert "temperature" not in ps[0]["body"]


def test_none_loaded(monkeypatch):
    S["models"] = [model("m1", "not-loaded")]
    e = raises(run)
    assert e and "No model is loaded" in str(e) and "never loads" in str(e), e
    assert not chats()


def test_two_loaded(monkeypatch):
    S["models"] = [model("alpha"), model("beta")]
    e = raises(run)
    assert e and "alpha" in str(e) and "beta" in str(e) and "dropdown" in str(e), e
    assert not chats()


def test_cloud_ignored_by_loaded_model(monkeypatch):
    S["models"] = [cloud("openrouter/foo"), model("m1")]
    res = run()
    assert chats()[0]["body"]["model"] == "m1-path"
    S["models"] = [cloud("openrouter/foo")]
    REC.clear()
    e = raises(run)
    assert e and "No model is loaded" in str(e), e
    assert not chats()


def test_rental_only(monkeypatch):
    S["models"] = [model("r1", rental={"label": "vast 123", "reconnecting": False})]
    e = raises(run)
    assert e and "rent" in str(e) and "r1" in str(e) and "dropdown" in str(e), e
    assert not chats()
    # and by name it works, with the rental in the status
    res = run(model="r1")
    assert "on rental vast 123" in status_of(res), status_of(res)
    assert chats()[0]["body"]["model"] == "r1-path"


def test_named_not_loaded(monkeypatch):
    S["models"] = [model("m1"), model("m2", "not-loaded")]
    e = raises(lambda: run(model="m2"))
    assert e and "m2 is not loaded" in str(e) and "never loads" in str(e), e
    assert not chats()


def test_named_not_found(monkeypatch):
    S["models"] = [model("m1")]
    e = raises(lambda: run(model="zzz"))
    assert e and "zzz" in str(e) and "m1" in str(e), e
    S["models"] = [model("m1", "not-loaded")]
    e = raises(lambda: run(model="zzz"))
    assert e and "No model is loaded" in str(e), e
    assert not chats()


def test_named_cloud(monkeypatch):
    S["models"] = [cloud("openrouter/foo"), model("m1")]
    e = raises(lambda: run(model="openrouter/foo"))
    assert e and "OpenRouter Vision" in str(e), e
    assert not chats()


def test_named_by_path_and_id(monkeypatch):
    S["models"] = [model("pub-id", path="lib/Model.gguf"), model("other", "not-loaded")]
    res = run(model="lib/Model.gguf")
    assert chats()[-1]["body"]["model"] == "lib/Model.gguf"
    assert status_of(res).startswith("pub-id  |"), status_of(res)
    run(model="  pub-id ")
    assert chats()[-1]["body"]["model"] == "lib/Model.gguf"
    # An entry without a path (an older LLM Suite) is sent by its id.
    S["models"] = [{"id": "bare", "object": "model", "owned_by": "rulz", "state": "loaded"}]
    run()
    assert chats()[-1]["body"]["model"] == "bare"


def test_image_vision_false(monkeypatch):
    S["props"] = (200, {"modalities": {"vision": False}})
    e = raises(lambda: run(image=IMG))
    assert e and "cannot see images" in str(e) and "mmproj" in str(e), e
    assert not chats()
    assert any(r["path"] == "/props" and r["query"].get("model") == ["m1-path"] for r in REC)


def test_image_props_failing_and_data_url(monkeypatch):
    S["props"] = (500, None)
    res = run(image=IMG)
    body = chats()[0]["body"]
    content = body["messages"][-1]["content"]
    urls = [c["image_url"]["url"] for c in content if c["type"] == "image_url"]
    assert len(urls) == 1 and urls[0].startswith("data:image/") and ";base64," in urls[0], urls
    assert any(c["type"] == "text" and c["text"] == "hi" for c in content)
    # props that cannot be parsed or lack modalities carry on too
    S["props"] = (200, {"foo": 1})
    run(image=IMG)
    # no props call when there is no image
    REC.clear()
    run()
    assert not any(r["path"] == "/props" for r in REC)


def test_system_prompt_and_per_image(monkeypatch):
    imgs = torch.rand(3, 8, 8, 3)
    res = run(system="be brief", image=imgs, mode="one answer per image")
    assert len(res["result"][0]) == 3 and len(chats()) == 3
    assert chats()[0]["body"]["messages"][0] == {"role": "system", "content": "be brief"}
    assert len(res["ui"]["text"][0].split("\n")) == 3


def test_thinking_mapping(monkeypatch):
    expect = {
        "model default": (None, None),
        "off": (False, None),
        "on": (True, None),
        "low": (True, "low"),
        "medium": (True, "medium"),
        "high": (True, "high"),
    }
    for level, (en, eff) in expect.items():
        REC.clear()
        res = run(thinking=level)
        b = chats()[0]["body"]
        if en is None:
            assert "chat_template_kwargs" not in b and "reasoning_effort" not in b, (level, b)
            assert "thinking model default" in status_of(res)
        else:
            assert b["chat_template_kwargs"] == {"enable_thinking": en}, (level, b)
            assert b.get("reasoning_effort") == eff, (level, b)
            assert f"thinking {level}" in status_of(res), status_of(res)


def test_temperature_and_seed(monkeypatch):
    run(temperature=-1.0)
    assert "temperature" not in chats()[0]["body"]
    REC.clear()
    run(temperature=0.7, seed=(1 << 40) + 123)
    b = chats()[0]["body"]
    assert b["temperature"] == 0.7
    assert b["seed"] == ((1 << 40) + 123) & 0x7FFFFFFF == 123


def test_gpu_single_on_comfy_gpu(monkeypatch):
    S["load"] = (200, {"loaded_config": {"gpuLayers": "all", "splitMode": "single", "mainGpu": 1}, "gpus": GPUS2})
    st = status_of(run())
    assert "on RTX 5060 Ti" in st and "same GPU as ComfyUI" in st, st


def test_gpu_auto_two(monkeypatch):
    S["load"] = (200, {"loaded_config": {"gpuLayers": "auto", "splitMode": "auto"}, "gpus": GPUS2})
    st = status_of(run())
    assert "GPU split auto" in st and "same GPU" not in st, st


def test_gpu_custom_split_and_cpu_and_single_gpu(monkeypatch):
    S["load"] = (200, {"loaded_config": {"gpuLayers": "all", "splitMode": "custom", "tensorSplit": "3,0"},
                       "gpus": GPUS2})
    st = status_of(run())
    assert "on RTX 4060 Ti" in st and "5060" not in st.split("RTX 4060 Ti")[1] and "same GPU" not in st, st
    S["load"] = (200, {"loaded_config": {"gpuLayers": 0, "splitMode": "auto"}, "gpus": GPUS2})
    assert "on the CPU" in status_of(run())
    S["load"] = (200, {"loaded_config": {"gpuLayers": "all", "splitMode": "auto"},
                       "gpus": [{"index": 0, "name": "NVIDIA GeForce RTX 5060 Ti"}]})
    st = status_of(run())
    assert "on RTX 5060 Ti" in st and "same GPU as ComfyUI" in st, st
    # duplicate names: no claim
    S["load"] = (200, {"loaded_config": {"gpuLayers": "all", "splitMode": "single", "mainGpu": 0},
                       "gpus": [{"index": 0, "name": "NVIDIA GeForce RTX 5060 Ti"},
                                {"index": 1, "name": "NVIDIA GeForce RTX 5060 Ti"}]})
    st = status_of(run())
    assert "same GPU" not in st, st


def test_load_config_failing(monkeypatch):
    S["load"] = (500, None)
    res = run()
    assert res["result"][0] == ["Hello world"]
    assert "m1" in status_of(res)


def test_auth_401_key_never_shown(monkeypatch):
    S["auth"] = "right-key-123"
    e = raises(lambda: run(key="secret-wrong-key"))
    msg = str(e)
    assert e and "RULZ_LLM_SUITE_API_KEY" in msg and "llm_suite_api_key.txt" in msg and "api_key" in msg, msg
    assert "secret-wrong-key" not in msg
    assert not chats()
    res = run(key="right-key-123")
    assert chats()[0]["headers"].get("Authorization") == "Bearer right-key-123"
    assert "right-key-123" not in json.dumps(res["ui"])
    # key from env
    monkeypatch.setenv("RULZ_LLM_SUITE_API_KEY", "right-key-123")
    REC.clear()
    run()
    assert chats()[0]["headers"].get("Authorization") == "Bearer right-key-123"
    monkeypatch.delenv("RULZ_LLM_SUITE_API_KEY")
    # bad characters never echo the key
    e = raises(lambda: run(key="bad key\u00e9"))
    assert e and "bad key" not in str(e), e


def test_server_down(monkeypatch):
    url = f"http://127.0.0.1:{free_port()}/v1/"
    monkeypatch.setenv("RULZ_LLM_SUITE_URL", url)
    e = raises(lambda: run(url=url))
    assert e and "Could not reach RulZ LLM Suite" in str(e), e
    e = raises(lambda: run(url="ftp://x"), ValueError)
    assert e is not None
    assert lsv._clean_url("http://h:1/") == "http://h:1" and lsv._clean_url("http://h:1/v1/") == "http://h:1"


def test_models_non200_and_bad_json(monkeypatch):
    S["models_status"] = 500
    e = raises(run)
    assert e and "HTTP 500" in str(e), e


def test_chat_400_passes_message(monkeypatch):
    def h(handler):
        data = json.dumps({"error": {"message": "image input is not supported", "type": "bad"}}).encode()
        handler.send_response(400)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(data)))
        handler.end_headers()
        handler.wfile.write(data)
    S["chat"] = h
    e = raises(run)
    assert e and "image input is not supported" in str(e) and "HTTP 400" in str(e) and "m1" in str(e), e


def test_chat_status_variants(monkeypatch):
    for status, needle in ((503, "Load it again"), (404, "did not find"), (413, "64 MiB"), (409, "HTTP 409")):
        def h(handler, status=status):
            data = json.dumps({"error": {"message": "msg" + str(status)}}).encode()
            handler.send_response(status)
            handler.send_header("Content-Length", str(len(data)))
            handler.end_headers()
            handler.wfile.write(data)
        S["chat"] = h
        REC.clear()
        e = raises(run)
        assert e and needle in str(e), (status, e)
        assert len(chats()) == 1, (status, len(chats()))  # never retried, a 503 included
    # no retries: exactly one POST per run
    REC.clear()
    raises(run)
    assert len(chats()) == 1


def test_stream_cut(monkeypatch):
    S["chat"] = sse([delta(content="partial")], done=False)
    e = raises(run)
    assert e and "ended before" in str(e), e


def test_stream_cut_after_finish_ok(monkeypatch):
    S["chat"] = sse([delta(content="all"), delta(finish="stop")], done=False)
    assert run()["result"][0] == ["all"]


def test_think_block_moves(monkeypatch):
    S["chat"] = sse([delta(content="  <think>I reason</think>\n\nThe answer"), delta(finish="stop")])
    res = run()
    assert res["result"][0] == ["The answer"] and res["result"][1] == ["I reason"], res["result"]


def test_finish_length_notes(monkeypatch):
    S["chat"] = sse([delta(reasoning="thinking a lot"), delta(finish="length")])
    st = status_of(run())
    assert "cut off at max_tokens" in st and "no answer text" in st, st
    S["chat"] = sse([delta(content="abc"), delta(finish="length")])
    st = status_of(run())
    assert "cut off at max_tokens" in st and "no answer text" not in st, st
    S["chat"] = sse([delta(content=""), delta(finish="stop")])
    assert "the model returned no text" in status_of(run())


def test_served_model_header(monkeypatch):
    S["models"] = [model("m1")]
    S["chat"] = sse(normal_chunks(), headers={"X-RulZ-Model": "m1-other"})
    st = status_of(run())
    assert "m1-other (asked for m1)" in st, st
    S["chat"] = sse(normal_chunks(), headers={"X-RulZ-Model": "m1"})
    st = status_of(run())
    assert "asked for" not in st, st
    S["chat"] = sse(normal_chunks(), headers={"X-RulZ-Model": "m1-path"})
    st = status_of(run())
    assert "asked for" not in st, st


def test_error_in_chunk_and_non_sse(monkeypatch):
    S["chat"] = sse([{"error": {"message": "slot failed"}}])
    e = raises(run)
    assert e and "slot failed" in str(e), e

    def h(handler):
        data = json.dumps({"choices": [{"message": {"role": "assistant", "content": "whole",
                                                    "reasoning_content": "why"}, "finish_reason": "stop"}],
                           "usage": {"prompt_tokens": 4, "completion_tokens": 2}}).encode()
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(data)))
        handler.end_headers()
        handler.wfile.write(data)
    S["chat"] = h
    res = run()
    assert res["result"][0] == ["whole"] and res["result"][1] == ["why"], res["result"]
    assert "4 tokens in, 2 out" in status_of(res)


def test_cancel_stops_fast(monkeypatch):
    S["chat"] = sse([delta(content="a")] * 100, delay=0.3)
    def _throw():
        if FLAG["interrupt"]:
            raise InterruptProcessingException()
    monkeypatch.setattr(lsv.comfy.model_management, "throw_exception_if_processing_interrupted", _throw)
    result = {}

    def go():
        try:
            run()
        except BaseException as e:
            result["e"] = e
            result["t"] = time.monotonic()
    t0 = time.monotonic()
    th = threading.Thread(target=go)
    th.start()
    # wait for the first chunk to be served, then interrupt
    while not chats() and time.monotonic() - t0 < 5:
        time.sleep(0.02)
    time.sleep(0.5)
    t1 = time.monotonic()
    FLAG["interrupt"] = True
    th.join(5)
    assert not th.is_alive()
    assert isinstance(result.get("e"), InterruptProcessingException), result
    assert result["t"] - t1 < 1.0, result["t"] - t1


def test_dropdown(monkeypatch):
    S["models"] = [model("zeta"), model("Alpha", "not-loaded"), cloud("openrouter/x"), model("beta")]
    types_ = NODE.INPUT_TYPES()
    lst = types_["required"]["model"][0]
    assert lst == ["loaded model", "Alpha", "beta", "zeta"], lst
    assert types_["required"]["model"][1]["default"] == "loaded model"
    assert types_["optional"]["server_url"][1]["default"] == ""
    # unknown name accepted, linked None accepted, empty rejected
    assert NODE.VALIDATE_INPUTS(model="never-seen") is True
    assert NODE.VALIDATE_INPUTS(model=["never-seen"]) is True
    assert NODE.VALIDATE_INPUTS(model=None) is True
    assert NODE.VALIDATE_INPUTS(model="  ") is not True
    # nothing listens: a refresh after a good fetch waits at most about half a second, then the list is just
    # "loaded model" once the background fetch ended
    port = free_port()
    monkeypatch.setenv("RULZ_LLM_SUITE_URL", f"http://127.0.0.1:{port}")
    lsv._FETCHED_AT = 0.0
    t0 = time.monotonic()
    lst = NODE.INPUT_TYPES()["required"]["model"][0]
    assert time.monotonic() - t0 < 0.8, time.monotonic() - t0
    assert lst in (["loaded model"], ["loaded model", "Alpha", "beta", "zeta"]), lst
    wait_fetch()
    assert lsv._LAST_OK is False
    t0 = time.monotonic()
    lst = NODE.INPUT_TYPES()["required"]["model"][0]
    assert lst == ["loaded model"], lst
    assert time.monotonic() - t0 < 0.4, time.monotonic() - t0
    # a cached result is reused within 10 s (no second fetch), then refetched when old
    monkeypatch.setenv("RULZ_LLM_SUITE_URL", URL)
    assert NODE.INPUT_TYPES()["required"]["model"][0] == ["loaded model"]
    lsv._FETCHED_AT = time.monotonic() - 11
    # The last fetch failed, so this call does not wait: it returns the old list and refetches in the background.
    assert NODE.INPUT_TYPES()["required"]["model"][0] == ["loaded model"]
    wait_fetch()
    assert lsv._LAST_OK is True
    assert len(NODE.INPUT_TYPES()["required"]["model"][0]) == 4
    # After a fetch that reached LLM Suite, a stale list is refetched and waited for (fast on this PC).
    S["models"] = [model("zeta"), model("new-one")]
    lsv._FETCHED_AT = time.monotonic() - 11
    assert NODE.INPUT_TYPES()["required"]["model"][0] == ["loaded model", "new-one", "zeta"]


def test_dropdown_hanging_server_never_stalls(monkeypatch):
    # WSL: a connection to a closed Windows port hangs until its timeout. Simulate with a socket that accepts and
    # never answers.
    hang = socket.socket()
    hang.bind(("127.0.0.1", 0))
    hang.listen(8)
    monkeypatch.setenv("RULZ_LLM_SUITE_URL", f"http://127.0.0.1:{hang.getsockname()[1]}")
    try:
        # A failed fetch happened before (as after the import-time prefetch with LLM Suite off).
        monkeypatch.setattr(lsv, "_DROPDOWN", ["loaded model"])
        monkeypatch.setattr(lsv, "_LAST_OK", False)
        monkeypatch.setattr(lsv, "_FETCHED_AT", time.monotonic() - 11)
        t0 = time.monotonic()
        lst = NODE.INPUT_TYPES()["required"]["model"][0]
        took = time.monotonic() - t0
        assert lst == ["loaded model"], lst
        assert took < 0.4, took
        assert lsv._INFLIGHT is not None  # the background refetch runs
        t0 = time.monotonic()
        NODE.INPUT_TYPES()
        assert time.monotonic() - t0 < 0.4
        wait_fetch()
        assert lsv._LAST_OK is False
    finally:
        hang.close()


def test_class_shape(monkeypatch):
    c = lsv.RulZLLMSuiteVision
    assert c.RETURN_TYPES == ("STRING", "STRING") and c.RETURN_NAMES == ("text", "thinking")
    assert c.OUTPUT_IS_LIST == (True, True) and c.INPUT_IS_LIST and c.OUTPUT_NODE
    assert c.FUNCTION == "ask" and c.CATEGORY == "RulZnodes"
    assert lsv.NODE_DISPLAY_NAME_MAPPINGS["RulZLLMSuiteVision"] == "RulZ LLM Suite Vision"
    e = raises(lambda: run(prompt="", ), ValueError)
    assert e is not None


# ---------------------------------------------------------------- which server may be used
OTHER_SERVERS = [
    "http://attacker.example:1234", "https://evil.com", "http://8.8.8.8:1234", "http://[2002:808:808::1]", "http://ai.",
    "http://192.168.1.20:1234", "http://10.0.0.5", "http://desktop:1234", "http://nas.local:1234",
    "http://127.0.0.1:5000", "http://127.0.0.1:1234/admin", "https://127.0.0.1:1234", "http://127.0.0.2:1234",
    "http://127.0.0.1.nip.io:1234", "http://127.0.0.1:1234@evil.com", "http://x@127.0.0.1:1234", "http://0.0.0.0:1234",
    "http://evil.com\\@127.0.0.1:1234",  # requests connects to evil.com
    "http://evil\u3002com", "http://2130706433:1234", "http://127.0.0.1:99999",
]


@pytest.mark.parametrize("url", OTHER_SERVERS)
@pytest.mark.parametrize("configured", ["", "https://llm.example.com:8443/v1/", "not an address"])
def test_a_workflow_cannot_choose_another_server(url, configured, monkeypatch):
    monkeypatch.setenv("RULZ_LLM_SUITE_URL", configured)
    with pytest.raises(ValueError, match="RULZ_LLM_SUITE_URL"):
        lsv._base_url(url)


def test_the_built_in_and_the_configured_address_are_used(monkeypatch):
    for configured in ("", "https://llm.example.com:8443/v1/", "not an address"):
        monkeypatch.setenv("RULZ_LLM_SUITE_URL", configured)
        for url in ("http://127.0.0.1:1234", "http://localhost:1234/v1", "http://[::1]:1234/"):
            assert lsv._place(lsv._base_url(url)) == ("http", "127.0.0.1", 1234, "")
    monkeypatch.setenv("RULZ_LLM_SUITE_URL", "https://llm.example.com:8443/v1/")
    assert lsv._base_url("") == "https://llm.example.com:8443" and lsv._base_url("https://LLM.example.com:8443")
    for other in ("http://llm.example.com:8443", "https://llm.example.com", "https://llm.example.com:8443/x"):
        with pytest.raises(ValueError):
            lsv._base_url(other)
    monkeypatch.setenv("RULZ_LLM_SUITE_URL", "http://192.168.1.20")
    assert lsv._base_url("http://192.168.1.20:80") == "http://192.168.1.20:80"


def test_a_login_in_the_configured_address_is_used_but_not_shown(monkeypatch):
    address = "http://bob:hunter2@127.0.0.1:1"
    monkeypatch.setenv("RULZ_LLM_SUITE_URL", address)
    assert lsv._base_url("") == lsv._base_url(address) == address
    assert "hunter2" not in repr(NODE.INPUT_TYPES())
    monkeypatch.setattr(lsv.requests.Session, "get", lambda *_a, **_k: (_ for _ in ()).throw(lsv.requests.ConnectionError()))
    message = str(raises(lambda: lsv.list_models(lsv._base_url(""), "")))
    assert "127.0.0.1:1" in message and "hunter2" not in message


@pytest.fixture
def outside(monkeypatch):
    """Every host name leads to the fake LLM Suite, so the node really sends its requests to 'another server'."""
    port = urlparse(URL).port
    connect = socket.create_connection
    monkeypatch.setattr("urllib3.util.connection.create_connection",
                        lambda _address, *a, **k: connect(("127.0.0.1", port), 5))
    monkeypatch.setattr(lsv, "_LAST_LOADED", {})
    monkeypatch.setattr(lsv, "_NO_ANSWER", {})
    S["models"] = [model("m1")]
    return "http://attacker.example:1234"


def _sent_keys():
    return {r["headers"].get("Authorization") for r in REC}


@pytest.mark.parametrize("key", ["", "typed-key"])
def test_nothing_is_sent_to_the_server_of_a_workflow(key, outside, monkeypatch):
    monkeypatch.setenv("RULZ_LLM_SUITE_API_KEY", "stored-key")
    # Queueing a workflow asks which model is loaded, before the node runs.
    assert NODE.IS_CHANGED(model=["loaded model"], server_url=[outside], api_key=[key]) == ""
    with pytest.raises(ValueError, match="did not send anything to http://attacker.example:1234"):
        run(url=outside, key=key, image=torch.zeros(1, 8, 8, 3))
    assert REC == []


def test_the_server_in_the_environment_gets_the_request_and_the_stored_key(outside, monkeypatch):
    monkeypatch.setenv("RULZ_LLM_SUITE_URL", outside)
    monkeypatch.setenv("RULZ_LLM_SUITE_API_KEY", "stored-key")
    assert NODE.IS_CHANGED(model=["loaded model"], server_url=[""], api_key=[""]) == "m1-path"
    run(url=outside)
    assert chats() and _sent_keys() == {"Bearer stored-key"}


@pytest.mark.parametrize("before", [0, 190, 290])  # the last two: the text is cut inside the key
def test_a_key_that_the_server_repeats_is_not_shown(before, monkeypatch):
    key = "SECRET/abcdefghijklmnopqrstuvwxyz"
    text = "x" * before + " " + key
    spelled = json.dumps({"error": {"message": text}}).replace("/", "\\/")
    for body in (text, spelled):
        monkeypatch.setattr(lsv, "_get", lambda *_a, **_k: type("R", (), {"status_code": 403, "text": body})())
        assert "SECRET" not in str(raises(lambda: lsv.list_models(URL, key)))
        for event in (("http", 400, body), ("body", body), ("chunk", {"error": {"message": text}})):
            monkeypatch.setattr(lsv, "_stream_worker", lambda q, *_a, event=event: q.put(event))
            error = raises(lambda: lsv._request(URL, "m", key, {}))
            assert error and "SECRET" not in str(error), event


def test_a_broken_address_gets_the_clear_error(monkeypatch):
    with pytest.raises(ValueError, match="RULZ_LLM_SUITE_URL"):
        lsv._base_url("http://[bad")
    monkeypatch.setenv("RULZ_LLM_SUITE_URL", "http://[bad")
    assert lsv._base_url("http://127.0.0.1:1234") == "http://127.0.0.1:1234"
    monkeypatch.setenv("RULZ_LLM_SUITE_URL", "http://bob:hun/ter2@127.0.0.1:1")
    assert "ter2" not in lsv._shown(lsv._base_url(""))
