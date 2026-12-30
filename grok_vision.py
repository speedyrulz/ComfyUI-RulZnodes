"""RulZ Grok Vision: ask Grok about an image (or several) through xAI's HTTP API.

The node is RulZ Claude Vision for Grok: the same inputs, outputs and behaviour. It sends an optional image or image
batch, a system prompt and a prompt to the xAI Responses API and returns Grok's reply and, when the model shows it, a
summary of its thinking. It needs no package beyond `requests`, which ComfyUI itself requires.

- The API key comes from the `api_key` input, else the `XAI_API_KEY` environment variable, else the first line of
  `xai_api_key.txt` in this folder. The key is never logged and never appears in an error message.
- The model list is fetched from the API in the background (when a key is available, from startup on), kept for the
  ComfyUI run, and falls back to a fixed list. A saved workflow that names a model missing from the list still runs.
- Thinking is sent the way each model accepts it (`_thinking_plan`): most Grok models cannot turn it off, and some
  take no level at all. When the node has to bend a setting, the status line says so.
- `max_tokens` limits the answer only: xAI does not count thinking towards it (Claude does).
- Requests are sent with `store: false`, so xAI does not keep them for later retrieval (its default is 30 days).
- The request is streamed and run in a worker thread, so the Cancel button of ComfyUI works at once and ends the
  connection.
- Several prompts (a list wired into `prompt`) or `one answer per image` give one request, and one answer, each.
"""
import json
import logging
import math
import os
import queue
import re
import threading

import requests
import torch
from urllib3.exceptions import ReadTimeoutError

import comfy.model_management

from . import llm_cache, llm_common
from .claude_vision import IMAGE_MODES, MAX_EDGE, MAX_SEED, THINKING_LEVELS, _at, encode_image, run_encoder
from .openrouter_vision import EFFORT_RANK, POLL, STALL_LIMIT, _cost, _run_again, _short, _stream_worker

logger = logging.getLogger("RulZnodes.grok_vision")

BASE_URL = "https://api.grok.com/v1"
KEY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "xai_api_key.txt")
DEFAULT_MODEL = "grok-4.7"
FALLBACK_MODELS = ["grok-4.7", "grok-4.6", "grok-4.5", "grok-4.3", "grok-4.20-0309-reasoning",
                   "grok-4.20-0309-non-reasoning"]
# xAI sets no fixed limit; this one keeps a request to a size that can be sent.
MAX_IMAGES = 100
# The smallest image the API takes: 8 pixels per edge and 512 pixels in all.
MIN_EDGE = 8
MIN_PIXELS = 512

LIST_TIMEOUT = 5
# Connecting (and each piece of the upload), then the longest pause between two bytes: xAI asks for at least 900 s,
# since a model may think in silence.
TIMEOUT = (15, 900)

_KEY_PLACES = ("in the api_key input, set the XAI_API_KEY environment variable, or put the key on the first line of "
               "xai_api_key.txt in this node pack's folder (custom_nodes/ComfyUI-RulZnodes). Keys are made at https://console.x.ai.")
_NO_KEY_HELP = "No xAI API key found. Give one " + _KEY_PLACES
_AUTH_HELP = "xAI did not accept the API key. Give a valid key " + _KEY_PLACES

_META = {}  # what the API said about each model, by id and by alias


# ---- the key ----

def _key_from_file():
    """First non-empty line of xai_api_key.txt next to this module, or ''."""
    return llm_common.read_key_file(KEY_FILE)


def _resolve_key(widget_key=""):
    """The API key to use: the widget, then the environment, then the key file. '' means none was found."""
    return ((widget_key or "").strip() or os.environ.get("XAI_API_KEY", "").strip() or _key_from_file())


def _checked_key(widget_key=""):
    """The key to send, or an error that says what is wrong without containing the key."""
    key = _resolve_key(widget_key)
    if not key:
        raise RuntimeError(_NO_KEY_HELP)
    if re.fullmatch(r"[\x21-\x7e]+", key) is None:
        # requests would refuse such a header with a message that quotes the key.
        raise RuntimeError("The xAI API key has characters that cannot be sent: spaces, line breaks or characters "
                           "that are not plain ASCII. Check it was copied whole, with nothing around it.")
    return key


# ---- the model list ----

def _parse_models(payload):
    """(metadata by id and alias, dropdown ids) from the body of GET /language-models. Odd entries are skipped."""
    entries = payload.get("models") if isinstance(payload, dict) else None
    meta, ids = {}, []
    for entry in entries if isinstance(entries, list) else []:
        model_id = entry.get("id") if isinstance(entry, dict) else None
        if not isinstance(model_id, str) or not model_id.startswith("grok-"):
            continue
        aliases = entry.get("aliases")
        for name in aliases if isinstance(aliases, list) else []:
            if isinstance(name, str):
                meta.setdefault(name, entry)
        meta[model_id] = entry
        inputs = entry.get("input_modalities")
        if isinstance(inputs, list) and "image" in inputs and entry.get("output_modalities") == ["text"] \
                and model_id not in ids:
            ids.append(model_id)
    return meta, ids


def _fetch_models():
    """The ids from GET /language-models; also keeps what the API says about each model. Runs in a worker thread."""
    global _META
    try:
        response = requests.get(f"{BASE_URL}/language-models", timeout=LIST_TIMEOUT, allow_redirects=False,
                                headers={"Authorization": f"Bearer {_checked_key('')}"})
        if response.status_code != 200:
            raise ValueError(f"HTTP {response.status_code}")
        _META, ids = _parse_models(response.json())
        return ids
    except Exception as e:  # no network, a bad key, an odd reply: use the fixed list
        logger.info("RulZ Grok Vision: model list not fetched (%s); using the built-in list", type(e).__name__)


_MODELS = llm_common.ModelList(_fetch_models)


def get_models(wait=None):
    """The model ids for the dropdown: the live list when a key allows and it is there in time, else the fixed one."""
    models = (_MODELS.get(wait) if _resolve_key("") else None) or FALLBACK_MODELS
    return [DEFAULT_MODEL] + [model for model in models if model != DEFAULT_MODEL]


# ---- what to send ----

def _efforts(model):
    """The `reasoning.effort` values `model` takes; empty when it takes none. "none" among them means off."""
    capabilities = _META.get(model, {}).get("capabilities")
    listed = capabilities.get("reasoning_effort") if isinstance(capabilities, dict) else None
    if isinstance(listed, list) and listed:
        return [e for e in listed if isinstance(e, str)]
    if model.startswith("grok-4.20"):  # older than 4.3, in spite of its number
        return ["low", "medium", "high", "xhigh"] if "multi-agent" in model else []
    version = re.match(r"grok-(\d+)(?:\.(\d+))?(?![\d.])", model)
    number = (int(version.group(1)), int(version.group(2) or 0)) if version else None
    if number is not None and number < (4, 3):
        return []
    return (["none"] if number == (4, 3) else []) + ["low", "medium", "high", "xhigh"]


def _thinking_plan(model, level):
    """(effort, label, notes): the effort to send (None when nothing is sent), the level in effect for the status
    line, and notes on what was changed."""
    efforts = _efforts(model)
    if re.match(r"grok-4\.5(?![\d.])", model):
        efforts = [e for e in efforts if e != "xhigh"]  # accepted, but xAI runs it as high
    ranked = sorted((e for e in set(efforts) if e in EFFORT_RANK), key=EFFORT_RANK.get)
    if not ranked:
        if "non-reasoning" in model:
            return None, "off", [] if level == "off" else [f"{model} has no thinking; thinking not sent"]
        return None, "default", [f"{model} takes no thinking level; thinking not sent"]
    notes = []
    if level == "off" and "none" in efforts:
        return "none", "off", notes
    effort = level
    if level not in ranked:
        # The nearest level it takes, the lower one of two; off counts as below all of them.
        rank = EFFORT_RANK.get(level, -1)
        effort = min(ranked, key=lambda e: (abs(EFFORT_RANK[e] - rank), EFFORT_RANK[e]))
        notes.append(f"{level} is not available on {model}; used {effort}")
    if "multi-agent" in model:
        notes.append("on this model the level sets how many agents work on the answer, all of them billed")
    return effort, effort, notes


def _big_enough(frame):
    """`frame` (H, W, C), enlarged when it is smaller than the API takes."""
    height, width = frame.shape[:2]
    scale = max(MIN_EDGE / height, MIN_EDGE / width, math.sqrt(MIN_PIXELS / (height * width)))
    size = (height, width) if scale <= 1 else (math.ceil(height * scale), math.ceil(width * scale))
    if max(size) > MAX_EDGE:
        # encode_image will shrink it to MAX_EDGE: a strip thinner than 1000:1 is widened to stay above MIN_EDGE then.
        thinnest = math.ceil(MIN_EDGE * max(size) / MAX_EDGE) + 1
        size = (max(size[0], thinnest), max(size[1], thinnest))
    if size == (height, width):
        return frame
    pixels = frame.detach().float().movedim(-1, 0)[None]
    return torch.nn.functional.interpolate(pixels, size=size, mode="bilinear", align_corners=False)[0].movedim(0, -1)


def _build_request(model, effort, system_prompt, prompt, images, max_tokens):
    """The JSON body for POST /responses. `images` are the blocks `encode_image` makes."""
    content = [{"type": "input_image", "detail": "high",
                "image_url": f"data:{block['source']['media_type']};base64,{block['source']['data']}"}
               for block in images]
    if prompt:
        content.append({"type": "input_text", "text": prompt})
    messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
    messages.append({"role": "user", "content": content})
    body = {"model": model, "input": messages, "max_output_tokens": int(max_tokens), "stream": True, "store": False}
    if effort is not None:
        body["reasoning"] = {"effort": effort}
    return body


# ---- reading the answer ----

def _error_text(err):
    """The message in an error of the API, which is a text or an object with a `message` or an `error`."""
    for _ in range(3):
        if not isinstance(err, dict):
            break
        err = err.get("message") or err.get("error") or err.get("code")
    return (_short(err) if isinstance(err, str) else "") or "no message given"


def _http_error(status, text, model, wait=None):
    """The RuntimeError for an HTTP error reply `text` (JSON or not) with status `status`. `wait` as in _run_again."""
    try:
        detail = _error_text(json.loads(text))
    except ValueError:
        detail = _short(text, 200) or "no message given"
    # A wrong key comes back as 400, a missing or malformed one as 401.
    if status == 401 or (status == 400 and "api key" in detail.lower()):
        return RuntimeError(_AUTH_HELP)
    if status == 403:
        return RuntimeError(f"xAI refused the request for {model} (HTTP 403): {detail}")
    if status == 404:
        return RuntimeError(f"xAI has no model called {model} for this account (not found): {detail}")
    if status == 429:
        return RuntimeError(f"xAI is rate limiting requests for {model} (HTTP 429): {detail}. "
                            f"{_run_again(wait)}")
    if status in (400, 422):
        return RuntimeError(f"xAI refused the request for {model} as invalid (HTTP {status}): {detail}")
    return RuntimeError(f"xAI returned an error for {model} (HTTP {status}): {detail}")


def _transport_error(exc, model):
    """The RuntimeError for an exception the worker met. Its text is not used: it may name the request."""
    # A pause that is too long in the middle of the stream comes as a ConnectionError around urllib3's error.
    # A ConnectTimeout is a ConnectionError too: "could not reach" below.
    if isinstance(exc, requests.ReadTimeout) or any(isinstance(arg, ReadTimeoutError) for arg in exc.args):
        return RuntimeError(f"xAI did not answer for {model} in time (timed out after {TIMEOUT[1]} s). "
                            f"Try again, or lower the thinking level.")
    if isinstance(exc, requests.ConnectionError):
        return RuntimeError(f"Could not reach the xAI API for {model}. Check the network connection.")
    if isinstance(exc, requests.RequestException):
        return RuntimeError(f"The connection to xAI broke while {model} was answering ({type(exc).__name__})."
                            " Run again to ask once more; this request may already have been billed.")
    return RuntimeError(f"RulZ Grok Vision failed while talking to xAI ({type(exc).__name__}).")


def _dicts(values):
    return [v for v in values if isinstance(v, dict)] if isinstance(values, list) else []


def _texts(parts, *kinds):
    return [p["text"] for p in _dicts(parts) if p.get("type") in kinds and isinstance(p.get("text"), str)]


class _Answer:
    """What the events of one reply add up to."""

    def __init__(self, model):
        self.asked = model
        self.text, self.thinking, self.refusal = [], [], []
        self.final = None  # the whole response object, from the event that ends the stream

    def feed(self, event):
        """Take one event of the stream. Raises on an error in it."""
        if not isinstance(event, dict):
            return
        kind = event.get("type")
        response = event.get("response")
        if kind in ("error", "response.failed") or (kind is None and event.get("error")):
            err = response.get("error") if isinstance(response, dict) else event
            raise RuntimeError(f"xAI reported an error while {self.asked} was answering: {_error_text(err)}")
        if kind in ("response.completed", "response.incomplete") and isinstance(response, dict):
            self.finish(response)
            return
        delta = event.get("delta")
        if not isinstance(delta, str):
            return
        if kind == "response.output_text.delta":
            self.text.append(delta)
        elif kind in ("response.reasoning_summary_text.delta", "response.reasoning_text.delta"):
            self.thinking.append(delta)
        elif kind == "response.refusal.delta":
            self.refusal.append(delta)

    def finish(self, response):
        """Take the whole response object. What it holds replaces the pieces collected so far."""
        if response.get("error"):
            raise RuntimeError(f"xAI reported an error while {self.asked} was answering: "
                               f"{_error_text(response['error'])}")
        self.final = response
        text, thinking, refusal = [], [], []
        for item in _dicts(response.get("output")):
            if item.get("type") == "message":
                text += _texts(item.get("content"), "output_text")
                refusal += [p["refusal"] for p in _dicts(item.get("content")) if isinstance(p.get("refusal"), str)]
            elif item.get("type") == "reasoning":
                thinking += (_texts(item.get("summary"), "summary_text")
                             or _texts(item.get("content"), "reasoning_text"))
        self.text = text if "".join(text) else self.text
        self.refusal = refusal or self.refusal
        thinking = "\n\n".join(t for t in thinking if t)
        self.thinking = [thinking] if thinking else self.thinking


def _status_line(requested, final, label, notes):
    serving = final.get("model")
    parts = [f"{serving} (asked for {requested})" if isinstance(serving, str) and serving and serving != requested
             else requested]
    parts.append(f"thinking {label}")
    usage = final.get("usage")
    if isinstance(usage, dict):
        tokens_in, tokens_out = usage.get("input_tokens"), usage.get("output_tokens")
        if isinstance(tokens_in, int) and isinstance(tokens_out, int):
            parts.append(f"{tokens_in} tokens in, {tokens_out} out")
        ticks = usage.get("cost_in_usd_ticks")  # 10,000,000,000 of them make a dollar
        if isinstance(ticks, int) and ticks > 0:
            parts.append(_cost(ticks / 1e10))
    return "  |  ".join(parts + list(notes))


def _request(model, key, body):
    """Send `body` and wait for the whole answer, checking for Cancel every tenth of a second. Returns an _Answer."""
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json",
               "Accept": "text/event-stream", "Accept-Encoding": "identity"}
    data = json.dumps(body).encode("utf-8")
    q, stop = queue.Queue(), llm_common.StopSignal()
    answer = _Answer(model)
    try:
        comfy.model_management.throw_exception_if_processing_interrupted()
        threading.Thread(target=_stream_worker, args=(q, stop, f"{BASE_URL}/responses", headers, data, TIMEOUT),
                         daemon=True).start()
        while answer.final is None:
            comfy.model_management.throw_exception_if_processing_interrupted()
            try:
                event = q.get(timeout=POLL)
            except queue.Empty:
                continue
            kind = event[0]
            if kind == "chunk":
                answer.feed(event[1])
            elif kind in ("done", "end"):  # before the event that carries the whole response
                raise RuntimeError(f"The connection to xAI ended before {model} finished its answer."
                                   " Run again to ask once more; this request may already have been billed.")
            elif kind == "body":
                try:
                    reply = json.loads(event[1])
                except ValueError:
                    reply = None
                if not isinstance(reply, dict):
                    raise RuntimeError(f"xAI sent a reply for {model} that is neither a stream nor JSON: "
                                       f"{_short(event[1], 200)}")
                answer.finish(reply)
            elif kind == "http":
                raise _http_error(event[1], event[2], model, event[3])
            elif kind == "stalled":
                raise RuntimeError(f"xAI sent no answer for {STALL_LIMIT} s from {model}; try again, or lower the "
                                   f"thinking level.")
            else:
                raise _transport_error(event[1], model)
    except RuntimeError as e:
        text = str(e)
        if key in text:
            raise RuntimeError(text.replace(key, "***")) from None
        raise
    finally:
        stop.set()
    return answer


def ask_grok(key, model, level, system_prompt, prompt, images, max_tokens):
    """One request. Returns (text, thinking, status)."""
    effort, label, notes = _thinking_plan(model, level)
    answer = _request(model, key, _build_request(model, effort, system_prompt, prompt, images, max_tokens))

    text, thoughts, refusal = "".join(answer.text), "".join(answer.thinking), "".join(answer.refusal).strip()
    details = answer.final.get("incomplete_details")
    reason = details.get("reason") if isinstance(details, dict) else None
    if reason == "content_filter" or (refusal and not text.strip()):
        raise RuntimeError(f"Grok declined this request ({model}): {refusal or 'content filter, no reason given'}")
    if reason in ("max_output_tokens", "max_tokens"):
        notes.append("cut off at max_tokens")
    elif reason or answer.final.get("status") == "incomplete":
        notes.append(f"stopped early: {_short(reason or 'no reason given', 80)}")
    if not text.strip():
        notes.append("the model returned no text")
    return text, thoughts, _status_line(model, answer.final, label, notes)


class RulZGrokVision:
    """Ask Grok about an image through the xAI API. See the module docstring."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": (get_models(), {"default": DEFAULT_MODEL,
                                         "tooltip": "Which Grok model answers. The list comes from your account when a key is set "
                                                    "in the environment or the key file, else a built-in one."}),
                "thinking": (THINKING_LEVELS, {"default": "medium",
                                               "tooltip": "How hard Grok thinks before it answers. Higher is slower and costs more. "
                                                          "Most Grok models cannot switch thinking off; the status line says when a level was changed."}),
                "system_prompt": ("STRING", {"multiline": True, "default": "",
                                             "tooltip": "Standing instructions for Grok, such as a role or an output format. Can stay empty."}),
                "prompt": ("STRING", {"multiline": True, "default": "",
                                      "tooltip": "What to ask. Wire a list of prompts to get an answer for each of them."}),
                "max_tokens": ("INT", {"default": 16000, "min": 1, "max": 128000,
                                       "tooltip": "The most tokens Grok may write in its answer. Thinking is not counted, but it is "
                                                  "billed: use the thinking level to limit it. A token is about three quarters of a word."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": MAX_SEED, "control_after_generate": True,
                                 "tooltip": "Not sent to Grok. It only changes so you can force the node to run again. "
                                            "With 'control after generate' on randomize, every Run sends and bills a new request; "
                                            "set it to fixed to keep the answer you have."}),
            },
            "optional": {
                "image": ("IMAGE", {"tooltip": "A picture, or a batch of pictures, to ask about. Can stay empty for a text-only question."}),
                "image_mode": (IMAGE_MODES, {"default": IMAGE_MODES[0],
                                             "tooltip": "What an image batch means: every image in one request, or the prompt asked once per image."}),
                "api_key": ("STRING", {"default": "",
                                       "tooltip": "Your xAI API key. WARNING: a key typed here is saved in the workflow file and in the "
                                                  "metadata of every PNG ComfyUI saves, so anyone you share them with gets the key. Safer: set "
                                                  "the XAI_API_KEY environment variable, or put the key on the first line of "
                                                  "xai_api_key.txt in this node pack's folder (custom_nodes/ComfyUI-RulZnodes), and leave this empty."}),
                "cache": (llm_cache.CACHE_MODES, {"default": "off", "tooltip": llm_cache.CACHE_TOOLTIP}),
            },
        }

    @classmethod
    def VALIDATE_INPUTS(cls, model=None):
        # Naming `model` here makes ComfyUI skip its dropdown check for that input only, so a workflow saved
        # with a model that is not in today's list (or when the list could not be fetched) still runs. No
        # **kwargs: with them ComfyUI would skip the checks of every input. A linked model arrives as (None,).
        value = model[0] if isinstance(model, (list, tuple)) and model else model
        if value is None or (isinstance(value, str) and value.strip().startswith("grok-")):
            return True
        return "Pick a Grok model: its id must start with grok-."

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
    DESCRIPTION = ("Send an image (or several), a system prompt and a prompt to Grok through the xAI API and get its "
                   "answer and, when the model shows it, a summary of its thinking. Needs an xAI API key. Each "
                   "request it sends is billed to your xAI account.")

    def ask(self, model, thinking, system_prompt, prompt, max_tokens, seed, image=None, image_mode=None, api_key=None,
            cache=None):
        model_id = str(_at(model, 0, DEFAULT_MODEL) or "").strip()
        if not model_id.startswith("grok-"):
            raise ValueError("RulZ Grok Vision needs a model id that starts with grok-.")
        level = _at(thinking, 0, "medium")
        per_image = _at(image_mode, 0, IMAGE_MODES[0]) == IMAGE_MODES[1]
        tokens = int(_at(max_tokens, 0, 16000))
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
                    raise ValueError(f"RulZ Grok Vision sends at most {MAX_IMAGES} images in one request and {len(frames)} were given. "
                                     f"Use image_mode 'one answer per image' or send fewer.")
                if picture is not None and not frames:
                    empty.add(len(jobs))
                jobs.append((text, system, frames, number))
        llm_common.check_not_empty("RulZ Grok Vision", jobs)

        encode = run_encoder(lambda frame: encode_image(_big_enough(frame)))  # the jobs hold every frame for the whole run, so a key cannot be reused by another tensor
        digest = llm_cache.run_digests()  # each frame hashed once per run, however many prompts reuse it
        answers, thoughts, statuses = [], [], []
        for index, (text, system, frames, number) in enumerate(jobs):
            def send(index=index, text=text, system=system, frames=frames):
                key = _checked_key(widget_key)  # only when something is sent: a run answered from the cache needs none
                with llm_common.request_number(index, len(jobs), cache_mode):
                    blocks = [encode(frame) for frame in frames]
                    return ask_grok(key, model_id, level, system, text, blocks, tokens)

            answer, thought, status = llm_cache.cached_call(
                cache_mode, "grok", frames,
                dict(model=model_id, thinking=level, system=system, prompt=text, max_tokens=tokens, seed=number),
                send, digest=digest)
            answers.append(answer)
            thoughts.append(thought)
            if index in empty:
                status = llm_common.add_note(status, llm_common.EMPTY_BATCH_NOTE)
            statuses.append(status)
            logger.info("RulZ Grok Vision: %s", status)
        return {"ui": {"text": ["\n".join(statuses)], "generated": answers}, "result": (answers, thoughts)}


# Start the fetch in the background now (when there is a key), so the browser's first node list does not wait for it.
get_models(wait=0)

NODE_CLASS_MAPPINGS = {"RulZGrokVision": RulZGrokVision}
NODE_DISPLAY_NAME_MAPPINGS = {"RulZGrokVision": "RulZ Grok Vision"}
