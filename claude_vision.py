"""RulZ Claude Vision: ask Claude about an image (or several) through the official `anthropic` Python SDK.

The node sends an optional image or image batch, a system prompt and a prompt to the Claude API and returns
Claude's reply and a summary of its thinking. You pick the model and how hard it thinks.

- The API key comes from the `api_key` input, else the `ANTHROPIC_API_KEY` environment variable, else the first
  line of `anthropic_api_key.txt` in this folder, else whatever the SDK finds itself (`ANTHROPIC_AUTH_TOKEN` or
  an `ant auth login` profile). The key is never logged.
- The model list is fetched from the API in the background, once per ComfyUI run, when a key is found (a failed fetch
  is tried again later). Until then a fixed list is used. A saved workflow that names a model missing from the list
  still runs.
- Thinking is sent the way each model family accepts it. Some models cannot turn thinking off, some reject
  certain levels, and older ones take a token budget instead of an effort. `_thinking_plan` holds those rules;
  a request that broke them would come back as HTTP 400. When the node has to bend a setting, the status line says so.
- The request runs in a thread of its own, so the Cancel button of ComfyUI works at once, also while Claude is silent.
- Several prompts (a list wired into `prompt`) or `one answer per image` give one request, and one answer, each.
"""
import base64
import concurrent.futures
import io
import json
import logging
import os
import re
import socket
import threading

import numpy as np
import torch
from PIL import Image

import comfy.model_management
from server import PromptServer

from . import llm_cache, llm_common

logger = logging.getLogger("RulZnodes.claude_vision")

MAX_SEED = 0xFFFFFFFFFFFFFFFF
THINKING_LEVELS = ["off", "low", "medium", "high", "xhigh", "max"]
IMAGE_MODES = ["all images in one request", "one answer per image"]
DEFAULT_MODEL = "claude-opus-5-5"
FALLBACK_MODELS = ["claude-opus-5-5", "claude-opus-5-6", "claude-sonnet-5-6", "claude-sonnet-5-5", "claude-haiku-5-5",
                   "claude-fable-5-2", "claude-opus-5",
                   "claude-sonnet-5", "claude-opus-4-8", "claude-haiku-4-5"]
KEY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "anthropic_api_key.txt")

# Limits for one image, and for the images of one request. The API takes 8000 px per edge and 10 MB of base64
# per image (5 MB on Amazon Bedrock); 5 MB keeps a request of many images small. With more than MANY_IMAGES
# images in a request the API takes a smaller edge per image; its docs say 3000 px is under that limit everywhere.
MAX_EDGE = 8000
MAX_IMAGE_B64 = 5_000_000
MAX_IMAGES = 100
MANY_IMAGES = 20
MANY_IMAGES_EDGE = 3000
# Models that can re-run a refused request on a fallback model, and the beta that switches that on.
FALLBACK_BETA = "server-side-fallback-2026-07-01"
FALLBACK_MODELS_WITH_BETA = ("claude-opus-5-6", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-6", "claude-sonnet-5-5",
                             "claude-fable-5-2", "claude-fable-5-1", "claude-fable-5", "claude-mythos-5-2", "claude-mythos-5-1")
# Thinking token budgets for models that take a budget instead of an effort, by level.
LEGACY_BUDGETS = {"low": 2048, "medium": 8000, "high": 16000, "xhigh": 32000, "max": 32000}
HAIKU_45_MAX_OUTPUT = 64000
# The API takes at most 128 MB per request, prompt and images together.
MAX_REQUEST = 128_000_000
POLL = 0.1  # seconds between two looks at ComfyUI's Cancel while Claude works
REQUEST_THREAD = "RulZ Claude Vision request"

_AUTH_HELP = ("Claude did not accept the credentials (or none were found). Give a valid key in the api_key input, "
              "set the ANTHROPIC_API_KEY environment variable, put the key on the first line of anthropic_api_key.txt "
              "in this node pack's folder (custom_nodes/ComfyUI-RulZnodes), or set ANTHROPIC_AUTH_TOKEN / sign in with `ant auth login`.")
# The oldest anthropic SDK that takes every argument ask_claude sends (`fallbacks` arrived in 0.108.0).
# Keep it in step with requirements.txt and pyproject.toml.
MIN_SDK = "0.108.0"
_OLD_SDK_HELP = ("The installed anthropic package is too old for RulZ Claude Vision (it needs {min} or newer, "
                 "found {found}). Run: pip install -U anthropic (with ComfyUI's own Python), then restart ComfyUI.")


def _at(values, index, default=None):
    """Item `index` of a list input, repeating the last item as ComfyUI does for shorter lists."""
    if not values:
        return default
    return values[min(index, len(values) - 1)]


def _import_anthropic():
    try:
        import anthropic
    except ImportError as e:
        raise RuntimeError("RulZ Claude Vision needs the anthropic package. Run: pip install anthropic "
                           "(with ComfyUI's own Python), then restart ComfyUI.") from e
    return anthropic


def _key_from_file():
    """First non-empty line of anthropic_api_key.txt next to this module, or ''."""
    return llm_common.read_key_file(KEY_FILE)


def _resolve_key(widget_key=""):
    """The API key to use: the widget, then the environment, then the key file. '' means let the SDK look."""
    return ((widget_key or "").strip() or os.environ.get("ANTHROPIC_API_KEY", "").strip() or _key_from_file())


def _make_client(widget_key="", **kwargs):
    anthropic = _import_anthropic()
    key = _resolve_key(widget_key)
    if key:
        if re.fullmatch(r"[\x21-\x7e]+", key) is None:
            # Sent as it is, such a key fails as a network error ("could not reach") after the SDK's retries.
            raise RuntimeError("The Anthropic API key has characters that cannot be sent: spaces, line breaks or "
                               "characters that are not plain ASCII. Check it was copied whole, with nothing around it.")
        return anthropic.Anthropic(api_key=key, **kwargs)
    return anthropic.Anthropic(**kwargs)


def _fetch_models():
    """The Claude ids the API lists for the key, or [] when it cannot be asked. Runs in a thread of its own."""
    models = []
    try:
        client = _make_client("", timeout=5.0, max_retries=0)
        for count, item in enumerate(client.models.list(limit=100)):
            if count >= 300:
                break
            model_id = getattr(item, "id", "")
            if isinstance(model_id, str) and model_id.startswith("claude-") and model_id not in models:
                models.append(model_id)
    except Exception as e:  # no network, a bad key, a missing package: use the fixed list
        logger.info("RulZ Claude Vision: model list not fetched (%s); using the built-in list", type(e).__name__)
        return []
    return models


_MODELS = llm_common.ModelList(_fetch_models)


def get_models(wait=None):
    """The model ids for the dropdown: the live list once it was fetched with a key, else the fixed one.
    `wait` is for ModelList.get: 0 only starts the fetch."""
    models = (_MODELS.get(wait) if _resolve_key("") else None) or FALLBACK_MODELS
    return [DEFAULT_MODEL] + [model for model in models if model != DEFAULT_MODEL]


async def _on_server_start(_app):
    get_models(wait=0)


def _fetch_at_startup():
    """Fetch the model list when ComfyUI's server starts, so the first page load does not wait for it.

    Not already while this file loads: the fetch imports the anthropic package in a thread, and another node pack that
    ComfyUI loads at that moment and that imports a part of the package too can fail with an import deadlock error."""
    try:
        PromptServer.instance.app.on_startup.append(_on_server_start)
    except (AttributeError, RuntimeError):  # no server, or it runs already: the first INPUT_TYPES starts the fetch
        pass


def _is(model, base):
    """True for `base` itself or a dated snapshot of it (`base-20261101`)."""
    return model == base or re.fullmatch(re.escape(base) + r"-\d{8}", model) is not None


def _is_legacy(model):
    """True for models older than 4.6, which take a thinking budget and no effort."""
    m = re.match(r"claude-(?:opus|sonnet|haiku)-(\d+)(?:-(\d{1,2}))?(?:-|$)", model)
    if m:
        return (int(m.group(1)), int(m.group(2) or 0)) < (4, 6)
    return re.match(r"claude-\d+(?:-\d+)?-(?:opus|sonnet|haiku)", model) is not None or model.startswith("claude-instant")


def _thinking_plan(model, level, max_tokens):
    """The thinking, effort and max_tokens to send for `model` at `level`, plus notes for the status line.

    Returns (thinking, effort, max_tokens, notes); `thinking` or `effort` is None when it is not sent.
    """
    notes = []
    adaptive = {"type": "adaptive", "display": "summarized"}

    if _is_legacy(model):
        # No effort and no adaptive thinking on these: a token budget, which must stay below max_tokens.
        if _is(model, "claude-haiku-4-5") and max_tokens > HAIKU_45_MAX_OUTPUT:
            max_tokens = HAIKU_45_MAX_OUTPUT
            notes.append("Haiku 4.5 writes at most 64000 tokens; max_tokens lowered to 64000")
        if level == "off":
            return None, None, max_tokens, notes
        budget = LEGACY_BUDGETS[level]
        if budget >= max_tokens:
            max_tokens = budget + 4096
            notes.append(f"max_tokens raised to {max_tokens} to fit the {budget}-token thinking budget")
            if _is(model, "claude-haiku-4-5") and max_tokens > HAIKU_45_MAX_OUTPUT:
                budget = HAIKU_45_MAX_OUTPUT - 4096
                max_tokens = HAIKU_45_MAX_OUTPUT
                notes[-1] = f"thinking budget lowered to {budget} to fit the 64000-token output limit"
        return {"type": "enabled", "budget_tokens": budget}, None, max_tokens, notes

    if _is(model, "claude-sonnet-5-5"):
        if level == "off":
            # between_tools is rejected at xhigh and max; it carries no other field.
            return {"type": "between_tools"}, "low", max_tokens, notes
        return adaptive, level, max_tokens, notes

    if _is(model, "claude-haiku-5-5") or _is(model, "claude-opus-5"):
        if level == "off":
            # disabled is accepted only at effort high or below.
            return {"type": "disabled"}, "low", max_tokens, notes
        return adaptive, level, max_tokens, notes

    if (_is(model, "claude-opus-4-8") or _is(model, "claude-opus-4-7") or _is(model, "claude-sonnet-5")):
        if level == "off":
            return {"type": "disabled"}, "low", max_tokens, notes
        return adaptive, level, max_tokens, notes

    if _is(model, "claude-opus-4-6") or _is(model, "claude-sonnet-4-6"):
        if level == "off":
            return {"type": "disabled"}, None, max_tokens, notes
        if level == "xhigh":
            level = "high"
            notes.append("xhigh is not available on this model; used high")
        return adaptive, level, max_tokens, notes

    # Opus 5.5 and 5.6, Sonnet 5.6, claude-fable-5*, claude-mythos-* and any newer model: thinking cannot be turned off.
    if level == "off":
        notes.append(f"off is not available on {_pretty(model)}; used low")
        level = "low"
    return adaptive, level, max_tokens, notes


def _pretty(model):
    """`claude-opus-5-5` -> `Opus 5.5`, for the status line; unknown shapes come back unchanged."""
    m = re.fullmatch(r"claude-(opus|sonnet|haiku|fable|mythos)-(\d+)(?:-(\d{1,2}))?(?:-\d{8})?", model)
    if not m:
        return model
    version = m.group(2) + ("." + m.group(3) if m.group(3) else "")
    return f"{m.group(1).capitalize()} {version}"


def _to_pil(frame):
    """One ComfyUI image (H, W, C floats 0..1) as an 8-bit RGB PIL image. Alpha is dropped."""
    array = (frame.detach().float().clamp(0, 1) * 255.0).round().to(torch.uint8).cpu().numpy()
    if array.ndim == 2:
        array = array[:, :, None]
    if array.shape[2] < 3:  # greyscale, or greyscale + alpha
        array = np.repeat(array[:, :, :1], 3, axis=2)
    return Image.fromarray(array[:, :, :3], "RGB")


class _TooBig(Exception):
    pass


class _CappedBuffer(io.BytesIO):
    """A BytesIO that stops the encoder (raises _TooBig) as soon as it holds more than `cap` bytes."""

    def __init__(self, cap):
        super().__init__()
        self.cap = cap

    def write(self, data):
        written = super().write(data)
        if self.tell() > self.cap:
            raise _TooBig
        return written


def _png(image, max_b64=None):
    """Base64 PNG of `image`; None when it would be longer than `max_b64` characters. The encoder stops as soon
    as the file passes that size, so a photo too big for PNG is not compressed in full only to be thrown away."""
    buffer = io.BytesIO() if max_b64 is None else _CappedBuffer(max_b64 // 4 * 3)  # n bytes -> 4 * ceil(n / 3) chars
    try:
        image.save(buffer, format="PNG")
    except _TooBig:
        return None
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _jpeg(image):
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=92)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def encode_image(frame, max_edge=None):
    """An image block for the API from one ComfyUI image: PNG, or JPEG and smaller when the limits need it.

    At most `max_edge` (default MAX_EDGE) pixels per edge and MAX_IMAGE_B64 characters of base64 per image.
    """
    max_edge = MAX_EDGE if max_edge is None else max_edge
    image = _to_pil(frame)
    width, height = image.size
    if max(width, height) > max_edge:
        scale = max_edge / max(width, height)
        image = image.resize((max(1, int(width * scale)), max(1, int(height * scale))), Image.Resampling.LANCZOS)
    data, media = _png(image, MAX_IMAGE_B64), "image/png"
    if data is None:
        data, media = _jpeg(image), "image/jpeg"
        while len(data) > MAX_IMAGE_B64 and min(image.size) > 1:
            image = image.resize((max(1, int(image.width * 0.8)), max(1, int(image.height * 0.8))), Image.Resampling.LANCZOS)
            data = _jpeg(image)
    return {"type": "image", "source": {"type": "base64", "media_type": media, "data": data}}


def run_encoder(encoder=None):
    """An `encode_image` for one run that reuses the last frame's encoding: a list input repeats its image for
    every prompt, so the same frame comes again and again. Only the last one is kept, so a run of many different
    images holds no more encoded data than before.

    `encoder` is how a node calls its own module-global `encode_image` (so a patched one is used); default: this module's.
    Cancel is looked at before each image, because a large one takes seconds."""
    last = []

    def encode(frame):
        comfy.model_management.throw_exception_if_processing_interrupted()
        key = (frame.data_ptr(), tuple(frame.shape), tuple(frame.stride()), frame.dtype, str(frame.device))
        if not last or last[0][0] != key:
            last[:] = [(key, (encoder or encode_image)(frame))]
        return last[0][1]
    return encode


def _fit_request(images, text_size):
    """The image blocks of one request so that they fit in it next to `text_size` characters of prompt, and a note
    for the status line or None. Unchanged when they fit; else sent as JPEG, and an error when that is not enough."""
    def size(blocks):
        return text_size + sum(len(block["source"]["data"]) + 100 for block in blocks)  # 100: the JSON around it

    if size(images) <= MAX_REQUEST:
        return images, None
    smaller = []
    for block in images:
        comfy.model_management.throw_exception_if_processing_interrupted()
        if block["source"]["media_type"] == "image/png":
            data = _jpeg(Image.open(io.BytesIO(base64.b64decode(block["source"]["data"]))))
            if len(data) < len(block["source"]["data"]):
                block = {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}}
        smaller.append(block)
    if size(smaller) > MAX_REQUEST:
        raise RuntimeError(f"The {len(images)} images of this request are too big together: {size(smaller) / 1e6:.0f} MB, "
                           f"and Claude takes at most {MAX_REQUEST // 1_000_000} MB in one request. Send fewer or smaller "
                           f"images, or set image_mode to 'one answer per image'.")
    return smaller, f"images sent as JPEG to fit the {MAX_REQUEST // 1_000_000} MB request limit"


class _Stopped(BaseException):
    """Ends a request thread after Cancel. Not an Exception: the SDK would take that for a network error and retry."""


class _Connection:
    """The network connection of one SDK client, so that Cancel can cut it from another thread.

    A thread that waits for data does not notice when its client is closed, and the SDK would send a failed request
    again. So this is told by httpx about every request (retries too) and every new connection."""

    def __init__(self):
        self.streams, self.stopped = [], False

    @classmethod
    def of(cls, client):
        """The _Connection of `client`, set up on its first request."""
        known = getattr(client, "rulz_connection", None)
        if known is None:
            known = cls()
            hooks = getattr(getattr(client, "_client", None), "event_hooks", None)
            if hooks is not None:  # without them Cancel still returns at once, but the request ends by itself
                hooks["request"].append(known.on_request)
                client.rulz_connection = known
        return known

    def on_request(self, request):
        if self.stopped:
            raise _Stopped
        request.extensions = {**request.extensions, "trace": self.on_event}

    def on_event(self, name, info):
        stream = info.get("return_value") if name.endswith(".complete") else None
        if hasattr(stream, "get_extra_info"):  # a new connection, or the same one after its TLS handshake
            self.streams.append(stream)
            if self.stopped:
                self.cut()

    def cut(self):
        self.stopped = True
        for stream in list(self.streams):
            try:
                # Wakes the request thread, and Claude's server sees it. Not sock.shutdown(): on a TLS socket that
                # switches the encryption off first, and an upload still running could send a piece as plain text.
                socket.socket.shutdown(stream.get_extra_info("socket"), socket.SHUT_RDWR)
            except (TypeError, OSError):  # closed already
                pass


def _final_message(client, open_stream, request):
    """Send `request` and return Claude's finished message, or None when the stream held none.

    The SDK can be silent for minutes (before the answer starts, between two thoughts, before a retry), so it runs in
    a thread while this one looks at Cancel. An error in the thread is raised here."""
    comfy.model_management.throw_exception_if_processing_interrupted()
    connection, stopped, answer = _Connection.of(client), threading.Event(), concurrent.futures.Future()

    def work(answer):
        try:
            with open_stream(**request) as stream:
                for _event in stream:
                    if stopped.is_set():
                        raise _Stopped
                try:
                    final = stream.get_final_message()
                except AssertionError:  # the SDK's way to say that no message came
                    final = None
            answer.set_result(final)
        except BaseException as e:
            answer.set_exception(e)
        finally:
            answer = None  # an error holds this frame: no reference cycle, or the images would stay in memory

    threading.Thread(target=work, args=(answer,), daemon=True, name=REQUEST_THREAD).start()
    try:
        while not concurrent.futures.wait([answer], timeout=POLL).done:
            comfy.model_management.throw_exception_if_processing_interrupted()
    except BaseException:  # Cancel: nothing may go on in the background
        stopped.set()
        connection.cut()
        raise
    try:
        return answer.result()
    finally:
        answer = None  # as above


def _status_line(requested, final, level, notes):
    serving = getattr(final, "model", None)
    parts = [str(serving or requested)]
    if serving and serving != requested:
        parts[0] = f"{serving} (asked for {requested})"
    parts.append("thinking off" if level == "off" else f"effort {level}")
    usage = getattr(final, "usage", None)
    if usage is not None:
        parts.append(f"{getattr(usage, 'input_tokens', 0)} tokens in, {getattr(usage, 'output_tokens', 0)} out")
    return "  |  ".join(parts + list(notes))


def _blocks(final):
    texts, thoughts = [], []
    for block in getattr(final, "content", None) or []:
        kind = getattr(block, "type", None)
        if kind == "text":
            texts.append(getattr(block, "text", "") or "")
        elif kind == "thinking":
            thoughts.append(getattr(block, "thinking", "") or "")
    return "".join(texts), "\n\n".join(t for t in thoughts if t)


def ask_claude(client, model, level, system_prompt, prompt, images, max_tokens):
    """One request. Returns (text, thinking, status)."""
    anthropic = _import_anthropic()
    thinking, effort, max_tokens, notes = _thinking_plan(model, level, int(max_tokens))

    images, note = _fit_request(images, len(json.dumps([system_prompt, prompt])) + 1000)
    if note:
        notes.append(note)
    content = list(images)
    if prompt:
        content.append({"type": "text", "text": prompt})
    request = dict(model=model, max_tokens=max_tokens, messages=[{"role": "user", "content": content}])
    if system_prompt:
        request["system"] = system_prompt
    if thinking is not None:
        request["thinking"] = thinking
    if effort is not None:
        request["output_config"] = {"effort": effort}

    if any(_is(model, base) for base in FALLBACK_MODELS_WITH_BETA):
        request.update(betas=[FALLBACK_BETA], fallbacks="default")
        open_stream = client.beta.messages.stream
    else:
        open_stream = client.messages.stream

    try:
        final = _final_message(client, open_stream, request)
    except anthropic.AuthenticationError as e:
        raise RuntimeError(_AUTH_HELP) from e
    except TypeError as e:  # the SDK raises this when it finds no credentials at all
        if "authentication" in str(e).lower():
            raise RuntimeError(_AUTH_HELP) from e
        if "unexpected keyword argument" in str(e):  # an SDK older than MIN_SDK
            raise RuntimeError(_OLD_SDK_HELP.format(min=MIN_SDK, found=getattr(anthropic, "__version__", "unknown"))) from e
        raise
    except anthropic.PermissionDeniedError as e:
        raise RuntimeError(f"This API key may not use {model} (permission denied): {getattr(e, 'message', e)}") from e
    except anthropic.NotFoundError as e:
        raise RuntimeError(f"Claude has no model called {model} for this account (not found): {getattr(e, 'message', e)}") from e
    except anthropic.RateLimitError as e:
        raise RuntimeError(f"Claude is rate limiting requests for {model}. Wait a little and run again.") from e
    except anthropic.BadRequestError as e:
        raise RuntimeError(f"Claude refused the request for {model} as invalid: {getattr(e, 'message', e)}") from e
    except anthropic.APIStatusError as e:
        raise RuntimeError(f"Claude returned an error for {model} (HTTP {getattr(e, 'status_code', '?')}): "
                           f"{getattr(e, 'message', e)}") from e
    except anthropic.APITimeoutError as e:  # a subclass of APIConnectionError: checked first
        raise RuntimeError(f"Claude request for {model} timed out. Try again, or lower max_tokens or the thinking level.") from e
    except anthropic.APIConnectionError as e:
        raise RuntimeError(f"Could not reach the Claude API for {model}. Check the network connection.") from e
    except anthropic.APIError as e:
        raise RuntimeError(f"Claude request for {model} failed ({type(e).__name__}): {e}") from e

    stop = getattr(final, "stop_reason", None)
    if stop is None:  # a proxy or VPN closed the stream early: what came is only a part of the answer
        raise RuntimeError(f"The connection to Claude ended before {model} finished its answer."
                           " Run again to ask once more; this request may already have been billed.")
    if stop == "refusal":
        details = getattr(final, "stop_details", None)
        category = getattr(details, "category", None) or "unspecified"
        explanation = getattr(details, "explanation", None) or "no explanation given"
        raise RuntimeError(f"Claude declined this request ({model}): category {category}: {explanation}")
    if stop == "max_tokens":
        notes.append("cut off at max_tokens")
    elif stop not in ("end_turn", "stop_sequence", "tool_use"):
        notes.append(f"stopped early: {stop}")
    text, thoughts = _blocks(final)
    if not text.strip() and stop != "max_tokens":
        notes.append("the model returned no text")
    # A model whose thinking is off still gets an effort. between_tools never thinks here: this node sends no tools.
    off = level == "off" and (thinking or {}).get("type") in (None, "disabled", "between_tools")
    return text, thoughts, _status_line(model, final, "off" if off else effort or level, notes)


class RulZClaudeVision:
    """Ask Claude about an image through the Anthropic API. See the module docstring."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": (get_models(), {"default": DEFAULT_MODEL,
                                         "tooltip": "Which Claude model answers. The list comes from your account when a key is set "
                                                    "outside the workflow, else it is a built-in one."}),
                "thinking": (THINKING_LEVELS, {"default": "medium",
                                               "tooltip": "How hard Claude thinks before it answers. Higher is slower and costs more. "
                                                          "Some models cannot switch thinking off; the status line says when a level was changed."}),
                "system_prompt": ("STRING", {"multiline": True, "default": "",
                                             "tooltip": "Standing instructions for Claude, such as a role or an output format. Can stay empty."}),
                "prompt": ("STRING", {"multiline": True, "default": "",
                                      "tooltip": "What to ask. Wire a list of prompts to get an answer for each of them."}),
                "max_tokens": ("INT", {"default": 16000, "min": 1, "max": 128000,
                                       "tooltip": "The most tokens Claude may write, thinking included. A token is about three quarters of a word. "
                                                  "Some older models need more for a high thinking level: the node then raises it and the "
                                                  "status line says so."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": MAX_SEED, "control_after_generate": True,
                                 "tooltip": "Not sent to Claude, which has no seed. It only changes so you can force the node to run again. "
                                            "With 'control after generate' on randomize, every Run sends and bills a new request; "
                                            "set it to fixed to keep the answer you have."}),
            },
            "optional": {
                "image": ("IMAGE", {"tooltip": "A picture, or a batch of pictures, to ask about. Can stay empty for a text-only question."}),
                "image_mode": (IMAGE_MODES, {"default": IMAGE_MODES[0],
                                             "tooltip": "What an image batch means: every image in one request, or the prompt asked once per image."}),
                "api_key": ("STRING", {"default": "",
                                       "tooltip": "Your Anthropic API key. WARNING: a key typed here is saved in the workflow file and in the "
                                                  "metadata of every PNG ComfyUI saves, so anyone you share them with gets the key. Safer: set "
                                                  "the ANTHROPIC_API_KEY environment variable, or put the key on the first line of "
                                                  "anthropic_api_key.txt in this node pack's folder (custom_nodes/ComfyUI-RulZnodes), and leave this empty."}),
                # Last, so workflows saved before it existed keep their values in place.
                "cache": (llm_cache.CACHE_MODES, {"default": "off", "tooltip": llm_cache.CACHE_TOOLTIP}),
            },
        }

    @classmethod
    def VALIDATE_INPUTS(cls, model=None):
        # Naming `model` here makes ComfyUI skip its dropdown check for that input only, so a workflow saved
        # with a model that is not in today's list (or when the list could not be fetched) still runs. No
        # **kwargs: with them ComfyUI would skip the checks of every input. A linked model arrives as (None,).
        value = model[0] if isinstance(model, (list, tuple)) and model else model
        if value is None or (isinstance(value, str) and value.strip().startswith("claude-")):
            return True
        return "Pick a Claude model: its id must start with claude-."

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
    DESCRIPTION = ("Send an image (or several), a system prompt and a prompt to Claude through the Anthropic API and get "
                   "its answer and a summary of its thinking. Needs an Anthropic API key and the anthropic Python package. "
                   "Each request it sends is billed to your Anthropic account.")

    def ask(self, model, thinking, system_prompt, prompt, max_tokens, seed, image=None, image_mode=None, api_key=None,
            cache=None):
        model_id = str(_at(model, 0, DEFAULT_MODEL) or "").strip()
        if not model_id.startswith("claude-"):
            raise ValueError("RulZ Claude Vision needs a model id that starts with claude-.")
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
                    raise ValueError(f"Claude takes at most {MAX_IMAGES} images in one request and {len(frames)} were given. "
                                     f"Use image_mode 'one answer per image' or send fewer.")
                if picture is not None and not frames:
                    empty.add(len(jobs))
                jobs.append((text, system, frames, number))
        llm_common.check_not_empty("RulZ Claude Vision", jobs)

        clients = []

        def client():
            # Made on the first request actually sent, so a run answered from the cache needs no key.
            if not clients:
                clients.append(_make_client(widget_key))
            return clients[0]

        encode = run_encoder(lambda frame: encode_image(frame))  # the jobs hold every frame for the whole run, so a key cannot be reused by another tensor
        # A request of more than MANY_IMAGES images has a smaller edge limit per image.
        encode_many = run_encoder(lambda frame: encode_image(frame, max_edge=MANY_IMAGES_EDGE))
        digest = llm_cache.run_digests()  # each frame hashed once per run, however many prompts reuse it
        answers, thoughts, statuses = [], [], []
        for text, system, frames, number in jobs:
            @llm_common.request_number(len(answers), len(jobs), cache_mode)
            def send(text=text, system=system, frames=frames):
                blocks = [(encode_many if len(frames) > MANY_IMAGES else encode)(frame) for frame in frames]
                return ask_claude(client(), model_id, level, system, text, blocks, tokens)

            answer, thought, status = llm_cache.cached_call(
                cache_mode, "claude", frames,
                dict(model=model_id, thinking=level, system=system, prompt=text, max_tokens=tokens, seed=number),
                send, digest=digest)
            answers.append(answer)
            thoughts.append(thought)
            if len(statuses) in empty:
                status = llm_common.add_note(status, llm_common.EMPTY_BATCH_NOTE)
            statuses.append(status)
            logger.info("RulZ Claude Vision: %s", status)
        return {"ui": {"text": ["\n".join(statuses)], "generated": answers}, "result": (answers, thoughts)}


_fetch_at_startup()

NODE_CLASS_MAPPINGS = {"RulZClaudeVision": RulZClaudeVision}
NODE_DISPLAY_NAME_MAPPINGS = {"RulZClaudeVision": "RulZ Claude Vision"}
