"""RulZ LLM Suite Vision: ask the model that is already loaded in RulZ LLM Suite about an image (or several).

The node sends an optional image or image batch, a system prompt and a prompt to the local API server of RulZ LLM Suite
(the desktop app that runs llama.cpp `llama-server`) and returns the model's reply and, when the model shows it, its
thinking. It is the sibling of RulZ Claude Vision and RulZ OpenRouter Vision for a model that runs on your own PC, for
example on a second GPU while ComfyUI renders on the first. It needs no package beyond `requests`.

- It never loads a model. LLM Suite loads a model when a request names none, an unknown one or one that is not loaded,
  so before every run the node reads `GET /v1/models` and sends only the exact library path (`path`, which LLM Suite
  matches first and exactly; else the `id`) of a model that is listed as loaded.
  Without such a model the node stops with an error and sends no chat request. A small race remains: when the model
  is unloaded between that check and the request, LLM Suite would load it again; nothing in its API can forbid that.
- The model is picked like this. `loaded model` uses the one local model that is loaded (a model on a rented cloud
  computer is skipped), and is an error when none or several are loaded. A name picks the model whose id (or library
  path) is exactly that, when it is loaded. OpenRouter models that LLM Suite lists are never used: they cost money,
  and RulZ OpenRouter Vision exists for them.
- The server is `http://127.0.0.1:1234` or the address in the `RULZ_LLM_SUITE_URL` environment variable. A workflow can
  name any server in `server_url`, so any other address is an error and nothing is sent to it. The call never goes
  through a proxy. The API key is optional: the `api_key` input, else the `RULZ_LLM_SUITE_API_KEY`
  environment variable, else the first line of `llm_suite_api_key.txt` in this folder, else none is sent. The key is
  never logged and never appears in an error message.
- Thinking is sent the way llama-server takes it: `off` and `on` set `chat_template_kwargs.enable_thinking`, and `low`,
  `medium` and `high` also set `reasoning_effort`. `model default` sends nothing.
- The status line says which GPU the model runs on (from LLM Suite's load settings, best effort) and warns when it is
  the GPU ComfyUI itself uses.
- The request is streamed and run in a worker thread, so the Cancel button of ComfyUI works at once. It also ends the
  connection, which makes LLM Suite stop, also while it still reads the prompt. A request is never tried again: a 503
  from LLM Suite means a model load failed, and a retry could start another load.
- Several prompts (a list wired into `prompt`) or `one answer per image` give one request, and one answer, each.
"""
import json
import logging
import math
import os
import queue
import re
import threading
import time
from urllib.parse import quote, urlsplit

import requests

import comfy.model_management

from . import llm_cache, llm_common
from .claude_vision import IMAGE_MODES, MAX_SEED, _at, encode_image, run_encoder
from .openrouter_vision import _read_body, _short, is_read_timeout

logger = logging.getLogger("RulZnodes.llm_suite_vision")

DEFAULT_URL = "http://127.0.0.1:1234"
URL_ENV = "RULZ_LLM_SUITE_URL"
KEY_ENV = "RULZ_LLM_SUITE_API_KEY"
KEY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "llm_suite_api_key.txt")
LOADED_MODEL = "loaded model"
THINKING_CHOICES = ["model default", "off", "on", "low", "medium", "high"]
MAX_IMAGES = 100

# The dropdown list is fetched in a daemon thread and kept for this long; LLM Suite may start or load models later.
# INPUT_TYPES runs on ComfyUI's event loop, so a refresh waits only briefly: LLM Suite on this PC answers in
# milliseconds, and a slower answer is shown on the next refresh instead.
LIST_WAIT = 2.0
LIST_REFRESH_WAIT = 0.5
LIST_MAX_AGE = 10.0
LIST_TIMEOUT = (1.5, 3.0)
# Calls made at the start of a run (model list, /props, load settings).
CALL_TIMEOUT = (5, 15)
# The question which model is loaded that IS_CHANGED asks before every queued prompt: LLM Suite on this PC answers in
# milliseconds, and one that is off must not hold up the queue.
CHANGED_TIMEOUT = (1.0, 1.0)
# requests' timeout is per step: connecting and each piece of the upload, then the pause between two bytes of the
# reply. A big image prompt on a slow GPU may take a while before the first byte.
TIMEOUT = (5, 600)
# Seconds with nothing but keep-alive pings before the request is given up. They end the read timeout's wait each
# time, so a server that hangs behind them would keep the node waiting for good. Generous: a long prompt on a slow GPU
# or CPU is silent too.
STALL_LIMIT = 1800
POLL = 0.1

_KEY_HELP = ("RulZ LLM Suite did not accept the API key. Give the key in the api_key input, set the "
             "RULZ_LLM_SUITE_API_KEY environment variable, or put the key on the first line of "
             "llm_suite_api_key.txt in this node pack's folder (custom_nodes/ComfyUI-RulZnodes). (LLM Suite: Developer "
             "tab, API server.)")

_LOCK = threading.Lock()
_DROPDOWN = None      # the ids for the dropdown from the last fetch; None until a fetch ended
_FETCHED_AT = 0.0     # time.monotonic() of the last finished fetch
_INFLIGHT = None      # an Event while a fetch runs
_LAST_OK = False      # whether the last fetch reached LLM Suite
_NO_ANSWER = {}       # when IS_CHANGED last got no answer, by server address
NO_ANSWER_FOR = 1.0   # covers the nodes of one queued workflow, which are asked one after the other
_LAST_LOADED = {}     # what IS_CHANGED saw last: the name of the loaded model, by server address


# ---- the address and the key ----

def _default_url():
    return os.environ.get(URL_ENV, "").strip() or DEFAULT_URL


def _clean_url(text):
    """An address without a trailing slash or `/v1`. An error for anything that is not http(s)."""
    text = text.strip()
    if re.fullmatch(r"https?://[^\s/?#]+(/[^\s?#]*)?", text, flags=re.I) is None:
        raise ValueError("server_url must be an address like http://127.0.0.1:1234 (starting with http:// or https://). "
                         f"When server_url is empty, check the {URL_ENV} environment variable.")
    text = text.rstrip("/")
    if text.lower().endswith("/v1"):
        text = text[:-3].rstrip("/")
    return text


# The host and port of an address every URL reader understands the same way: a plain name or IPv4 address, or an IPv6
# one in brackets. With anything else (http://evil.com\@127.0.0.1, or a dot from another alphabet) the request can go to
# another host than the one checked here.
_PLAIN_HOST = re.compile(r"(?:[a-z0-9._-]+|\[[0-9a-f:.]+\])(?::[0-9]+)?", flags=re.I)


def _place(base):
    """(scheme, host, port, path) of `base`, or None when its host is not plainly written or its port is out of range.
    The names of this PC count as one."""
    try:
        parts = urlsplit(base)
        if _PLAIN_HOST.fullmatch(parts.netloc) is None:
            return None
        scheme = parts.scheme.lower()
        port = parts.port or (443 if scheme == "https" else 80)
    except ValueError:
        return None
    host = (parts.hostname or "").lower()
    return scheme, "127.0.0.1" if host in ("localhost", "::1") else host, port, parts.path


def _base_url(value):
    """The address to call for the `server_url` input: empty means RULZ_LLM_SUITE_URL, else the built-in address.

    A workflow can name any server, and it would get the prompt, the images and the key. So only those two addresses are
    used, and any other one is an error before anything is sent."""
    text = str(value or "").strip()
    if not text:
        return _clean_url(_default_url())
    base = _clean_url(text)
    known = [DEFAULT_URL]
    try:
        known.append(_clean_url(_default_url()))
    except ValueError:  # a mistyped RULZ_LLM_SUITE_URL allows nothing extra
        pass
    place = _place(base)
    if base in known or (place is not None and place in map(_place, known)):
        return base
    raise ValueError(f"RulZ LLM Suite Vision did not send anything to {_shown(base)}: a workflow could name any server, so the "
                     f"node only uses {DEFAULT_URL} and the address in the {URL_ENV} environment variable. If this is "
                     f"your LLM Suite, set {URL_ENV} to this address and restart ComfyUI. If not, empty server_url.")


def _shown(base):
    """`base` for a message: without a user name and password."""
    return re.sub(r"//.*@", "//***@", base)


def _key_from_file():
    """First non-empty line of llm_suite_api_key.txt next to this module, or ''."""
    return llm_common.read_key_file(KEY_FILE)


def _resolve_key(widget_key=""):
    """The API key to use: the widget, then the environment, then the key file. '' means none."""
    return (widget_key or "").strip() or os.environ.get(KEY_ENV, "").strip() or _key_from_file()


def _checked_key(widget_key=""):
    """The key to send ('' for none), or an error that says what is wrong without containing the key."""
    key = _resolve_key(widget_key)
    if key and re.fullmatch(r"[\x21-\x7e]+", key) is None:
        # requests would refuse such a header with a message that quotes the key.
        raise RuntimeError("The LLM Suite API key has characters that cannot be sent: spaces, line breaks or "
                           "characters that are not plain ASCII. Check it was copied whole, with nothing around it.")
    return key


def _headers(key, extra=None):
    headers = dict(extra or {})
    if key:
        headers["Authorization"] = f"Bearer {key}"
    return headers


def _session():
    """A requests session that ignores proxy settings: a call to this PC must never go through a proxy."""
    session = requests.Session()
    session.trust_env = False
    return session


# ---- the model list ----

def _local_entries(payload):
    """The local (non-cloud) model entries of the body of GET /v1/models, as dicts with a string `id`."""
    entries = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        raise ValueError("no model list in the reply")
    return [e for e in entries if isinstance(e, dict) and isinstance(e.get("id"), str) and e["id"].strip()
            and "cloud" not in e]


def _fetch_models(done, base):
    """Worker: GET /v1/models and keep the ids. Runs in a daemon thread; its result is kept even when it comes late."""
    global _DROPDOWN, _FETCHED_AT, _INFLIGHT, _LAST_OK
    ids, ok = [], False
    try:
        key = _resolve_key()
        if key and re.fullmatch(r"[\x21-\x7e]+", key) is None:
            key = ""
        response = _session().get(f"{base}/v1/models", headers=_headers(key), timeout=LIST_TIMEOUT,
                                  allow_redirects=False)
        if response.status_code != 200:
            raise ValueError(f"HTTP {response.status_code}")
        ids = sorted({e["id"].strip() for e in _local_entries(response.json())}, key=lambda m: (m.lower(), m))
        ok = True
    except Exception as e:  # LLM Suite not running, an odd reply: the list is just "loaded model"
        logger.info("RulZ LLM Suite Vision: model list not fetched (%s)", type(e).__name__)
    finally:
        with _LOCK:
            _DROPDOWN, _FETCHED_AT, _INFLIGHT, _LAST_OK = [LOADED_MODEL] + ids, time.monotonic(), None, ok
        done.set()


def get_models(wait=LIST_WAIT):
    """The ids for the dropdown: `loaded model`, then the local models LLM Suite lists, within about `wait` seconds.

    One fetch runs at a time. A result is kept for ten seconds only, because LLM Suite is often not running when
    ComfyUI starts and models get loaded later. When there is no answer in time the list is the last one, or just
    `loaded model`.

    A caller waits up to `wait` seconds only while no fetch has ended yet (in practice only just after ComfyUI starts,
    since the module starts a fetch when it loads), and up to half a second when the last fetch reached LLM Suite.
    From WSL, a connection to a port nothing listens on in Windows hangs until its timeout instead of being refused
    at once, so after a failed fetch the last list is returned straight away and the new one is ready for the next
    caller. ComfyUI calls INPUT_TYPES on its event loop when its page loads and for every queued prompt, so it must
    not wait on a server that is off.
    """
    global _INFLIGHT
    try:
        base = _base_url("")
    except ValueError:
        return [LOADED_MODEL]
    with _LOCK:
        stale = _DROPDOWN is None or time.monotonic() - _FETCHED_AT > LIST_MAX_AGE
        if stale and _INFLIGHT is None:
            _INFLIGHT = threading.Event()
            threading.Thread(target=_fetch_models, args=(_INFLIGHT, base), daemon=True).start()
        event = _INFLIGHT
        if _DROPDOWN is not None:
            wait = min(wait, LIST_REFRESH_WAIT) if _LAST_OK else 0
    if event is not None and wait > 0:
        event.wait(wait)
    with _LOCK:
        return list(_DROPDOWN) if _DROPDOWN is not None else [LOADED_MODEL]


# ---- talking to LLM Suite before the request ----

def _without_key(text, key):
    """`text` of a server without the key. Before it is cut to length: a part of the key would stay."""
    return str(text).replace(key, "***") if key else str(text)


def _error_message(text, key=""):
    """The message of an OpenAI-shaped error body `text`, or the text itself, short and without the key."""
    text = _without_key(text, key)
    try:
        err = json.loads(text)
    except (ValueError, TypeError):
        return _short(text, 200) or "no message given"
    err = err.get("error", err) if isinstance(err, dict) else err
    message = err.get("message") if isinstance(err, dict) else err
    if isinstance(message, (str, int, float)) and str(message).strip():
        return _short(_without_key(message, key), 300)  # again: JSON may have spelled the key another way
    return _short(text, 200) or "no message given"


def _unreachable(base):
    return RuntimeError(f"Could not reach RulZ LLM Suite at {_shown(base)}. Start LLM Suite and turn on its API server "
                        f"(Developer tab), or check server_url and {URL_ENV}.")


def _get(base, path, key, params=None):
    """GET `path` on LLM Suite. Connection problems become one clear RuntimeError (no exception text: it may name
    the request)."""
    comfy.model_management.throw_exception_if_processing_interrupted()
    try:
        return _session().get(f"{base}{path}", params=params, headers=_headers(key), timeout=CALL_TIMEOUT,
                              allow_redirects=False)
    except (requests.ConnectionError, requests.Timeout):
        raise _unreachable(base) from None
    except requests.RequestException as e:
        raise RuntimeError(f"The connection to RulZ LLM Suite at {_shown(base)} broke ({type(e).__name__}).") from None


def list_models(base, key):
    """The body of GET /v1/models on LLM Suite, checked to hold a model list."""
    response = _get(base, "/v1/models", key)
    if response.status_code == 401:
        raise RuntimeError(_KEY_HELP)
    if response.status_code != 200:
        raise RuntimeError(f"RulZ LLM Suite answered the model list request with HTTP {response.status_code}: "
                           f"{_error_message(response.text, key)}. Check server_url: it must be LLM Suite's API server.")
    try:
        payload = response.json()
        _local_entries(payload)
        return payload
    except ValueError:
        raise RuntimeError(f"RulZ LLM Suite at {_shown(base)} did not send a model list. Check server_url: it must be "
                           f"LLM Suite's API server.") from None


def _ids(entries):
    return ", ".join(e["id"] for e in entries)


def pick_model(payload, requested):
    """The entry of the model to use, from the body of GET /v1/models. Never picks a model that is not loaded.

    Raises RuntimeError with a message that says what to do.
    """
    entries = payload.get("data") if isinstance(payload, dict) else None
    entries = [e for e in entries or [] if isinstance(e, dict) and isinstance(e.get("id"), str)]
    local = [e for e in entries if "cloud" not in e]
    loaded = [e for e in local if e.get("state") == "loaded"]
    wanted = (requested or "").strip()

    if not wanted or wanted == LOADED_MODEL:
        plain = [e for e in loaded if "rental" not in e]
        if not plain:
            text = "No model is loaded in RulZ LLM Suite. Load one there first: this node never loads a model."
            if loaded:
                text += (f" A model on a rented computer is loaded ({_ids(loaded)}) and was skipped; "
                         f"pick it by name in the model dropdown to use it.")
            raise RuntimeError(text)
        if len(plain) > 1:
            raise RuntimeError(f"More than one model is loaded in RulZ LLM Suite: {_ids(plain)}. Pick the one to use "
                               f"in the model dropdown.")
        return plain[0]

    found = [e for e in entries if e["id"].strip() == wanted] or \
            [e for e in entries if isinstance(e.get("path"), str) and e["path"].strip() == wanted]
    if not found:
        known = f"Loaded models: {_ids(loaded)}." if loaded else "No model is loaded."
        raise RuntimeError(f"RulZ LLM Suite has no model called {wanted}. {known}")
    ready = [e for e in found if "cloud" not in e and e.get("state") == "loaded"]
    if ready:
        return ready[0]
    if any("cloud" in e for e in found):
        raise RuntimeError(f"{wanted} is an OpenRouter model that LLM Suite lists. This node only uses models "
                           f"loaded in LLM Suite: use RulZ OpenRouter Vision for it.")
    raise RuntimeError(f"{wanted} is not loaded in RulZ LLM Suite. Load it there first, or pick 'loaded model'. "
                       f"This node never loads a model.")


def _sent_id(entry):
    """The name to send for a picked model: its library path when LLM Suite lists one, else its id.

    LLM Suite looks a requested name up as an exact library path first, so the path can only ever name this model.
    The public id is checked later, after case-insensitive matches of other models' paths.
    """
    path = entry.get("path")
    return path if isinstance(path, str) and path.strip() else entry["id"]


def _loaded_now(base, key):
    """The name of the model `loaded model` means at `base` right now. When that cannot be told, the last one seen
    there: an LLM Suite that was closed (or unloaded its model) to free memory must not make the node drop the
    answer it has and fail."""
    if time.monotonic() - _NO_ANSWER.get(base, -NO_ANSWER_FOR) < NO_ANSWER_FOR:
        return _LAST_LOADED.get(base, "")  # just asked for another node: do not wait for every one of them
    try:
        response = _session().get(f"{base}/v1/models", headers=_headers(key), timeout=CHANGED_TIMEOUT,
                                  allow_redirects=False)
        if response.status_code == 200:
            _LAST_LOADED[base] = _sent_id(pick_model(response.json(), LOADED_MODEL))
    except requests.RequestException:
        _NO_ANSWER[base] = time.monotonic()
    except Exception as e:  # not running, no model loaded, several loaded: the run itself says so
        logger.debug("RulZ LLM Suite Vision: could not ask which model is loaded (%s)", type(e).__name__)
    return _LAST_LOADED.get(base, "")


def _check_vision(base, key, model, shown):
    """Raise when /props says the model has no vision. Any problem with the check itself is ignored."""
    try:
        response = _get(base, "/props", key, params={"model": model})
        if response.status_code != 200:
            return
        vision = response.json()["modalities"]["vision"]
    except (RuntimeError, ValueError, KeyError, TypeError):
        logger.info("RulZ LLM Suite Vision: could not check whether %s takes images; carrying on", shown)
        return
    if vision is False:
        raise RuntimeError(f"{shown} cannot see images: it was loaded without a vision projector (mmproj). In LLM "
                           f"Suite load a vision model with its mmproj file, or remove the image.")


def _gpu_label(name):
    return re.sub(r"^(NVIDIA\s+)?(GeForce\s+)?", "", str(name).strip(), flags=re.I) or str(name)


def _placement(entry, config):
    """(text, gpu names) for where the model runs: `text` is None when unknown, the names are the GPUs it uses
    when that is known, else None."""
    rental = entry.get("rental")
    if isinstance(rental, dict):
        return f"on rental {rental.get('label') or 'computer'}", []
    loaded = config.get("loaded_config")
    loaded = loaded if isinstance(loaded, dict) else {}
    gpus = [g for g in config.get("gpus") or [] if isinstance(g, dict) and isinstance(g.get("name"), str)]
    layers = loaded.get("gpuLayers")
    if layers == 0 or layers == "0":
        return "on the CPU", []
    by_index = {g.get("index"): g for g in gpus}
    mode = loaded.get("splitMode")
    used = None
    if mode == "single" and loaded.get("mainGpu") in by_index:
        used = [by_index[loaded["mainGpu"]]]
    elif mode == "custom":
        try:
            shares = [float(p) for p in str(loaded.get("tensorSplit", "")).split(",") if p.strip()]
            used = [by_index[i] for i, share in enumerate(shares) if share > 0 and i in by_index] or None
        except ValueError:
            used = None
    elif mode == "auto" and len(gpus) > 1:
        return "GPU split auto", None
    if used is None and len(gpus) == 1:
        used = gpus
    if not used:
        return None, None
    return "on " + " + ".join(_gpu_label(g["name"]) for g in used), [g["name"] for g in used]


def _comfy_device_name():
    try:
        mm = comfy.model_management
        return str(mm.get_torch_device_name(mm.get_torch_device()))
    except Exception:
        return ""


def _same_gpu(config, used_names, device_name):
    """True when the model runs on the GPU ComfyUI uses. Only claimed when the names make it certain."""
    gpus = [g["name"].strip().lower() for g in config.get("gpus") or [] if isinstance(g, dict)
            and isinstance(g.get("name"), str) and g["name"].strip()]
    if not used_names or not device_name or len(set(gpus)) != len(gpus):
        return False
    device = device_name.lower()
    # The longest listed name inside ComfyUI's device name is its GPU ("RTX 5060" is inside "RTX 5060 Ti").
    matches = [g for g in gpus if g in device]
    return bool(matches) and max(matches, key=len) in [n.strip().lower() for n in used_names]


def where_it_runs(base, key, entry):
    """(status text, note) for where the model runs. Best effort: never raises."""
    try:
        comfy.model_management.throw_exception_if_processing_interrupted()
        config = {}
        if "rental" not in entry:
            response = _session().get(f"{base}/v1/models/{quote(entry['id'], safe='')}/load-config",
                                      headers=_headers(key), timeout=CALL_TIMEOUT, allow_redirects=False)
            if response.status_code != 200:
                return "", ""
            config = response.json()
            if not isinstance(config, dict):
                return "", ""
        text, names = _placement(entry, config)
        note = "same GPU as ComfyUI" if names and _same_gpu(config, names, _comfy_device_name()) else ""
        return text or "", note
    except Exception as e:
        if type(e).__name__ == "InterruptProcessingException" or "Interrupt" in type(e).__name__:
            raise
        logger.info("RulZ LLM Suite Vision: could not find where the model runs (%s)", type(e).__name__)
        return "", ""


# ---- what to send ----

def _thinking_fields(level):
    """(fields to add to the request body, label for the status line) for the `thinking` choice."""
    if level == "off":
        return {"chat_template_kwargs": {"enable_thinking": False}}, "off"
    if level == "on":
        return {"chat_template_kwargs": {"enable_thinking": True}}, "on"
    if level in ("low", "medium", "high"):
        return {"chat_template_kwargs": {"enable_thinking": True}, "reasoning_effort": level}, level
    return {}, "model default"


def _build_request(model, level, system_prompt, prompt, images, max_tokens, temperature, seed):
    """The JSON body for POST /v1/chat/completions and the thinking label for the status line.

    `images` are the blocks `encode_image` makes. `model` is always set to an id seen as loaded.
    """
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    content = []
    if prompt:
        content.append({"type": "text", "text": prompt})
    for block in images:
        source = block["source"]
        content.append({"type": "image_url",
                        "image_url": {"url": f"data:{source['media_type']};base64,{source['data']}"}})
    messages.append({"role": "user", "content": content})
    body = {"model": model, "messages": messages, "stream": True, "max_tokens": int(max_tokens),
            "seed": int(seed) & 0x7FFFFFFF}
    if temperature >= 0:
        body["temperature"] = temperature
    fields, label = _thinking_fields(level)
    body.update(fields)
    return body, label


# ---- reading the answer ----

def _http_error(status, text, model, key=""):
    """The RuntimeError for an HTTP error reply `text` (JSON or not) with status `status`."""
    detail = _error_message(text, key)
    if status == 401:
        return RuntimeError(f"{_KEY_HELP} ({detail})")
    if status == 404:
        return RuntimeError(f"LLM Suite did not find {model} (HTTP 404): {detail}. "
                            "Check in LLM Suite that the model is still loaded.")
    if status == 409:
        return RuntimeError(f"RulZ LLM Suite refused the request for {model} (HTTP 409): {detail}")
    if status == 413:
        return RuntimeError("The images are too large for LLM Suite's 64 MiB request limit: send fewer or smaller "
                            "images, or set image_mode to 'one answer per image'.")
    if status == 503:
        return RuntimeError(f"RulZ LLM Suite answered HTTP 503 for {model}: {detail}. The model was probably "
                            "unloaded just before the request. Load it again in LLM Suite, then run again.")
    return RuntimeError(f"LLM Suite / llama-server refused the request for {model} (HTTP {status}): {detail}")


def _transport_error(exc, base, model):
    """The RuntimeError for an exception the worker met. Its text is not used: it may name the request."""
    if is_read_timeout(exc):  # a ConnectTimeout is a ConnectionError: "lost the connection" below
        return RuntimeError(f"RulZ LLM Suite at {_shown(base)} did not answer for {model} in time (timed out after "
                            f"{TIMEOUT[1]} s). Try again, or lower max_tokens.")
    if isinstance(exc, requests.ConnectionError):
        return RuntimeError(f"Lost the connection to RulZ LLM Suite at {_shown(base)} while {model} was answering. "
                            f"Check that LLM Suite is still running.")
    if isinstance(exc, requests.RequestException):
        return RuntimeError(f"The connection to RulZ LLM Suite broke while {model} was answering ({type(exc).__name__}).")
    return RuntimeError(f"RulZ LLM Suite Vision failed while talking to LLM Suite ({type(exc).__name__}).")


def _stream_worker(q, stop, url, headers, data):
    """Worker thread: post the request once and put events on `q`.

    Events: ("head", headers), ("http", status, text), ("body", text) for a reply that is not a stream,
    ("chunk", object), ("done",), ("end",) when the stream ended without [DONE], ("stalled",) when only keep-alive
    pings came for STALL_LIMIT seconds, and ("exc", exception). It closes the response itself and ends as soon as
    `stop` (an llm_common.StopSignal) is set.
    """
    response = None
    try:
        response = stop.post(_session(), url, headers, data, TIMEOUT)
        if stop.is_set():
            return
        if response.status_code != 200:
            q.put(("http", response.status_code, _read_body(response, 100_000)))
            return
        q.put(("head", response.headers))
        if "text/event-stream" not in (response.headers.get("Content-Type") or "").lower():
            q.put(("body", _read_body(response)))
            return
        # Lines are read as bytes: str.splitlines would also split at U+2028 inside the text.
        last_data = time.monotonic()
        for raw in llm_common.read_lines(response):
            if stop.is_set():
                return
            line = raw.decode("utf-8", errors="replace")
            if not line.startswith("data:"):
                # blank lines, comments (llama-server's keep-alive pings), other SSE fields
                if time.monotonic() - last_data > STALL_LIMIT:
                    q.put(("stalled",))
                    return
                continue
            last_data = time.monotonic()
            payload = line[5:].strip()
            if payload == "[DONE]":
                q.put(("done",))
                return
            try:
                q.put(("chunk", json.loads(payload)))
            except ValueError:
                continue
        q.put(("end",))
    except Exception as e:
        q.put(("exc", e))
    finally:
        if response is not None:
            try:
                response.close()
            except Exception:
                pass


class _Answer:
    """What the chunks of one reply add up to."""

    def __init__(self, model, key=""):
        self.asked, self.key = model, key  # the key only to keep it out of messages
        self.text, self.thinking = [], []
        self.served = None
        self.finish = self.usage = self.timings = None

    def head(self, headers):
        served = headers.get("X-RulZ-Model")
        if isinstance(served, str) and served.strip():
            self.served = served.strip()

    def feed(self, obj, field="delta"):
        """Take one parsed chunk (or, with field='message', one whole reply). Raises on an error in it."""
        if not isinstance(obj, dict):
            return
        if obj.get("error") is not None:
            err = obj["error"]
            message = err.get("message") if isinstance(err, dict) else err
            raise RuntimeError(f"LLM Suite / llama-server reported an error while {self.asked} was answering: "
                               f"{_short(_without_key(message, self.key), 300) if message else 'no message given'}")
        if isinstance(obj.get("usage"), dict):
            self.usage = obj["usage"]
        if isinstance(obj.get("timings"), dict):
            self.timings = obj["timings"]
        choices = obj.get("choices")
        choice = next((c for c in choices if isinstance(c, dict)), None) if isinstance(choices, list) else None
        if choice is None:
            return
        part = choice.get(field)
        if isinstance(part, dict):
            if isinstance(part.get("content"), str):
                self.text.append(part["content"])
            thought = part.get("reasoning_content")
            if not (isinstance(thought, str) and thought):
                thought = part.get("reasoning")
            if isinstance(thought, str) and thought:
                self.thinking.append(thought)
        reason = choice.get("finish_reason")
        if isinstance(reason, str) and reason:
            self.finish = reason


def _number(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None


def _tokens(answer):
    """(tokens in, tokens out) from usage, else from timings; None where unknown."""
    usage, timings = answer.usage or {}, answer.timings or {}
    tokens_in, tokens_out = _number(usage.get("prompt_tokens")), _number(usage.get("completion_tokens"))
    if tokens_in is None and _number(timings.get("prompt_n")) is not None:
        tokens_in = timings["prompt_n"] + (_number(timings.get("cache_n")) or 0)
    if tokens_out is None:
        tokens_out = _number(timings.get("predicted_n"))
    return tokens_in, tokens_out


def _status_line(model, sent, answer, label, where, notes):
    """`model` is the id shown to the user, `sent` the name in the request; either counts as what was asked for."""
    asked_for = answer.served and answer.served not in (model, sent)
    parts = [f"{answer.served} (asked for {model})" if asked_for else model, f"thinking {label}"]
    tokens_in, tokens_out = _tokens(answer)
    if tokens_in is not None and tokens_out is not None:
        parts.append(f"{int(tokens_in)} tokens in, {int(tokens_out)} out")
    speed = _number((answer.timings or {}).get("predicted_per_second"))
    if speed is not None and speed > 0:
        parts.append(f"{speed:.1f} tok/s")
    if where:
        parts.append(where)
    return "  |  ".join(parts + [n for n in notes if n])


def _request(base, model, key, body):
    """Send `body` and wait for the whole answer, checking for Cancel every tenth of a second. Returns an _Answer."""
    headers = _headers(key, {"Content-Type": "application/json", "Accept": "text/event-stream",
                             "Accept-Encoding": "identity"})
    data = json.dumps(body).encode("utf-8")
    q, stop = queue.Queue(), llm_common.StopSignal()
    answer, complete = _Answer(model, key), False
    try:
        comfy.model_management.throw_exception_if_processing_interrupted()
        threading.Thread(target=_stream_worker, args=(q, stop, f"{base}/v1/chat/completions", headers, data),
                         daemon=True).start()
        while True:
            comfy.model_management.throw_exception_if_processing_interrupted()
            try:
                event = q.get(timeout=POLL)
            except queue.Empty:
                continue
            kind = event[0]
            if kind == "head":
                answer.head(event[1])
            elif kind == "chunk":
                answer.feed(event[1])
            elif kind == "done":
                complete = True
                break
            elif kind == "end":
                break
            elif kind == "body":
                try:
                    reply = json.loads(event[1])
                except ValueError:
                    raise RuntimeError(f"RulZ LLM Suite sent a reply for {model} that is neither a stream nor JSON: "
                                       f"{_short(_without_key(event[1], key), 200)}") from None
                answer.feed(reply, "message")
                complete = True
                break
            elif answer.finish is not None:
                break  # the connection broke after the end of the answer: only token counts are missing
            elif kind == "http":
                raise _http_error(event[1], event[2], model, key)
            elif kind == "stalled":
                raise RuntimeError(f"RulZ LLM Suite sent only keep-alive pings and no answer from {model} for "
                                   f"{STALL_LIMIT / 60:g} minutes. Check in LLM Suite that the model still works, "
                                   f"then run again.")
            else:
                raise _transport_error(event[1], base, model)
    except RuntimeError as e:
        text = str(e)
        if key and key in text:
            raise RuntimeError(text.replace(key, "***")) from None
        raise
    finally:
        stop.set()
    if not complete and answer.finish is None:
        raise RuntimeError(f"The connection to RulZ LLM Suite ended before {model} finished its answer.")
    return answer


def _split_thinking(text, level):
    """(thinking, answer) of a reply whose thinking came inside the text, else ('', text)."""
    stripped = text.lstrip()
    if stripped.startswith("<think>"):
        # Without a closing tag the model was cut off (or stopped) while it was thinking: there is no answer yet.
        thoughts, _tag, rest = stripped[len("<think>"):].partition("</think>")
        return thoughts.strip(), rest.lstrip()
    # Some chat templates put the opening tag in the prompt, so only the closing one comes back. An answer may also
    # quote that tag, so it only counts when thinking was asked for and it is the one tag, alone on its line.
    if level in ("on", "low", "medium", "high") and "<think>" not in text and text.count("</think>") == 1:
        parts = re.split(r"^[ \t]*</think>[ \t]*\r?$", text, flags=re.M)
        if len(parts) == 2:
            return parts[0].strip(), parts[1].lstrip()
    return "", text


def ask_llm_suite(base, sent, model, key, level, system_prompt, prompt, images, max_tokens, temperature, seed, where,
                  note):
    """One request for the model named `sent` in the request and `model` in messages. Returns (text, thinking, status)."""
    body, label = _build_request(sent, level, system_prompt, prompt, images, max_tokens, temperature, seed)
    answer = _request(base, model, key, body)

    text, thoughts, notes = "".join(answer.text), "".join(answer.thinking), []
    if not thoughts:
        thoughts, text = _split_thinking(text, level)
    if answer.finish == "length":
        notes.append("cut off at max_tokens")
        if not text.strip():
            notes.append("no answer text: thinking used up all the tokens, raise max_tokens or lower thinking")
    elif not text.strip():
        notes.append("the model returned no text")
    if note:
        notes.append(note)
    return text, thoughts, _status_line(model, sent, answer, label, where, notes)


class RulZLLMSuiteVision:
    """Ask the model loaded in RulZ LLM Suite about an image. See the module docstring."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": (get_models(), {"default": LOADED_MODEL,
                                         "tooltip": "Which model answers. 'loaded model' uses the one model that is loaded in "
                                                    "RulZ LLM Suite. This node never loads a model: a model that is not loaded "
                                                    "there is an error. 'loaded model' skips models on a rented "
                                                    "computer; pick one by name to use it. The list is read from LLM Suite "
                                                    "when the node list loads; press R to read it again after you load "
                                                    "another model."}),
                "thinking": (THINKING_CHOICES, {"default": "model default",
                                                "tooltip": "How the model thinks before it answers. 'model default' sends nothing. "
                                                           "Not every model has thinking or effort levels; a chat template "
                                                           "without the switch ignores it."}),
                "system_prompt": ("STRING", {"multiline": True, "default": "",
                                             "tooltip": "Standing instructions for the model, such as a role or an output format. Can stay empty."}),
                "prompt": ("STRING", {"multiline": True, "default": "",
                                      "tooltip": "What to ask. Wire a list of prompts to get an answer for each of them."}),
                "max_tokens": ("INT", {"default": 16000, "min": 1, "max": 131072,
                                       "tooltip": "The most tokens the model may write, thinking included."}),
                "temperature": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 2.0, "step": 0.05,
                                          "tooltip": "How varied the answers are. -1 = nothing is sent and the model's own default "
                                                     "applies. When 'API server sampling override' is on for the model in LLM "
                                                     "Suite, that setting replaces this value."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": MAX_SEED, "control_after_generate": True,
                                 "tooltip": "Sent to the model (lowered to 31 bits), which makes its answers repeatable but not "
                                            "guaranteed identical. It also lets you force the node to run again."}),
            },
            "optional": {
                "image": ("IMAGE", {"tooltip": "A picture, or a batch of pictures, to ask about. Needs a vision model loaded with its mmproj file. Can stay empty for a text-only question."}),
                "image_mode": (IMAGE_MODES, {"default": IMAGE_MODES[0],
                                             "tooltip": "What an image batch means: every image in one request, or the prompt asked once per image."}),
                "server_url": ("STRING", {"default": "",
                                          "tooltip": "Where RulZ LLM Suite's API server listens (Developer tab). Leave it empty for "
                                                     "http://127.0.0.1:1234, or for the address in the RULZ_LLM_SUITE_URL "
                                                     "environment variable when that is set. No other address is used, because a "
                                                     "workflow could send your prompt and images anywhere: for another PC or port, "
                                                     "set that variable and restart ComfyUI."}),
                "api_key": ("STRING", {"default": "",
                                       "tooltip": "The API key of LLM Suite's API server, only needed when you set one there. WARNING: a "
                                                  "key typed here is saved in the workflow file and in the metadata of every PNG "
                                                  "ComfyUI saves, so anyone you share them with gets the key. Safer: set the "
                                                  "RULZ_LLM_SUITE_API_KEY environment variable, or put the key on the first line of "
                                                  "llm_suite_api_key.txt in this node pack's folder (custom_nodes/ComfyUI-RulZnodes), and leave this empty."}),
                # Last, so workflows saved before it existed keep their values in place.
                "cache": (llm_cache.CACHE_MODES, {"default": "off", "tooltip": llm_cache.CACHE_TOOLTIP}),
            },
        }

    @classmethod
    def VALIDATE_INPUTS(cls, model=None):
        # Naming `model` here makes ComfyUI skip its dropdown check for that input only, so a workflow saved with a
        # model that is not in today's list still runs. No **kwargs: with them ComfyUI would skip the checks of every
        # input. A linked model arrives as (None,).
        value = model[0] if isinstance(model, (list, tuple)) and model else model
        if value is None or (isinstance(value, str) and value.strip()):
            return True
        return "Pick a model, or 'loaded model'."

    @classmethod
    def IS_CHANGED(cls, model=None, server_url=None, api_key=None, **_other):
        # The text 'loaded model' stays the same when another model is loaded in LLM Suite, so without this ComfyUI
        # would keep showing the old model's answer. Every input comes as a list, a linked one as (None,).
        url = _at(server_url, 0, "")
        if _at(model, 0) != LOADED_MODEL or url is None:
            return ""
        try:
            base = _base_url(url)
            key = _checked_key(str(_at(api_key, 0, "") or ""))  # the same key as the run
        except (ValueError, RuntimeError):  # the run itself says what is wrong with them
            return ""
        return _loaded_now(base, key)

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("text", "thinking")
    OUTPUT_TOOLTIPS = (
        "The answers, one per request. Nodes connected here run once per answer.",
        "The thinking the model showed, one per answer. Empty when it showed none.",
    )
    OUTPUT_IS_LIST = (True, True)
    INPUT_IS_LIST = True
    OUTPUT_NODE = True
    FUNCTION = "ask"
    CATEGORY = "RulZnodes"
    DESCRIPTION = ("Send an image (or several), a system prompt and a prompt to the model that is loaded in RulZ LLM "
                   "Suite and get its answer and, when the model shows it, its thinking. Runs on your own PC at no "
                   "cost, unless you pick a model that LLM Suite runs on a rented computer: your prompt and images then go to "
                   "that computer. It never loads a model: load one in LLM Suite first.")

    def ask(self, model, thinking, system_prompt, prompt, max_tokens, temperature, seed, image=None,
            image_mode=None, server_url=None, api_key=None, cache=None):
        wanted = str(_at(model, 0, LOADED_MODEL) or "").strip() or LOADED_MODEL
        level = _at(thinking, 0, THINKING_CHOICES[0])
        per_image = _at(image_mode, 0, IMAGE_MODES[0]) == IMAGE_MODES[1]
        tokens = int(_at(max_tokens, 0, 16000))
        degrees = float(_at(temperature, 0, -1.0))
        base = _base_url(str(_at(server_url, 0, "") or ""))
        widget_key = str(_at(api_key, 0, "") or "")
        cache_mode = _at(cache, 0, "off")

        # One job per item of the list inputs, paired by position (a shorter list repeats its last item),
        # and per image when asked.
        jobs, empty = [], set()  # empty: the jobs whose connected image batch holds no image
        paired = (prompt, image, system_prompt, seed)
        for i in range(max(1, *(len(values or []) for values in paired))):
            text = str(_at(prompt, i, "") or "").strip()
            system = str(_at(system_prompt, i, "") or "").strip()
            picture = _at(image, i)
            number = int(_at(seed, i, 0) or 0)
            frames = [] if picture is None else [picture[j] for j in range(picture.shape[0])]
            if frames and per_image:
                jobs += [(text, system, [frame], number) for frame in frames]
            else:
                if len(frames) > MAX_IMAGES:
                    raise ValueError(f"RulZ LLM Suite Vision takes at most {MAX_IMAGES} images in one request and {len(frames)} were given. "
                                     f"Use image_mode 'one answer per image' or send fewer.")
                if picture is not None and not frames:
                    empty.add(len(jobs))
                jobs.append((text, system, frames, number))
        llm_common.check_not_empty("RulZ LLM Suite Vision", jobs)

        key = _checked_key(widget_key)
        entry = pick_model(list_models(base, key), wanted)
        shown, sent = entry["id"], _sent_id(entry)
        has_images = any(job[2] for job in jobs)
        placed = []

        def setup():
            # On the first request actually sent. A run answered from the cache skips this, but it has still asked the
            # server for its models above, so it fails when LLM Suite is off. The vision check runs once per run when
            # any job has images, before that send.
            if not placed:
                if has_images:
                    _check_vision(base, key, sent, shown)
                placed.append(where_it_runs(base, key, entry))
            return placed[0]

        encode = run_encoder(lambda frame: encode_image(frame))  # the jobs hold every frame for the whole run, so a key cannot be reused by another tensor
        digest = llm_cache.run_digests()  # each frame hashed once per run, however many prompts reuse it
        answers, thoughts, statuses = [], [], []
        for index, (text, system, frames, number) in enumerate(jobs):
            def send(index=index, text=text, system=system, frames=frames, number=number):
                where, note = setup()
                with llm_common.request_number(index, len(jobs), cache_mode):
                    blocks = [encode(frame) for frame in frames]
                    return ask_llm_suite(base, sent, shown, key, level, system, text, blocks, tokens, degrees, number,
                                         where, note)

            # The model actually loaded is part of the key, so another model never gets this answer.
            answer, thought, status = llm_cache.cached_call(
                cache_mode, "llm_suite", frames,
                dict(model=sent, thinking=level, system=system, prompt=text, max_tokens=tokens,
                     temperature=degrees, seed=number),
                send, digest=digest)
            answers.append(answer)
            thoughts.append(thought)
            if index in empty:
                status = llm_common.add_note(status, llm_common.EMPTY_BATCH_NOTE)
            statuses.append(status)
            logger.info("RulZ LLM Suite Vision: %s", status)
        return {"ui": {"text": ["\n".join(statuses)], "generated": answers}, "result": (answers, thoughts)}


# Start the first fetch in the background now, so the browser's first node list does not wait for it.
get_models(wait=0)

NODE_CLASS_MAPPINGS = {"RulZLLMSuiteVision": RulZLLMSuiteVision}
NODE_DISPLAY_NAME_MAPPINGS = {"RulZLLMSuiteVision": "RulZ LLM Suite Vision"}
