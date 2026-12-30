"""Block-sparse SageAttention for Qwen Image 2.1.

While sampling, Qwen Image 2.1 caches the text and reference-image keys, so from the second step on the
target image's queries attend [text, references, target]. Most of that attention lands on a minority of
64-token key blocks. On the second step this patch estimates, per layer, head and 128-query block, the
fewest key blocks that hold `tau` of the attention mass, always keeps the text blocks, and reuses that
block list for the rest of the sampling run. SageAttention's own kernel, changed to walk the list
(sparse_sage/), computes only those blocks; a full list is as accurate as sageattn (not bit-identical).

Everything else runs dense through the attention override already on the model (Patch Sage Attention KJ,
say) or sageattn: the first step, masked prefix attention, the dense_layers, layers whose estimate keeps
most blocks anyway, and any model that is not Qwen Image 2.1.
"""
import contextlib
import logging
import re
import threading

import torch

import comfy.model_management
import comfy.patcher_extension

from .sparse_sage import BK, mask_to_lut, predict, sage_dense, sageattn, sparse_sageattn, unsupported_reason

# torch.OutOfMemoryError is torch 2.5+; older torch has only the CUDA one.
_OOM_ERROR = getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError)

try:
    from comfy.ldm.qwen_image21.model import QwenImage21Transformer2DModel
except ImportError:  # ComfyUI without Qwen Image 2.1
    QwenImage21Transformer2DModel = None

KEY = "rulz_qwen_sparse_sage"
MAX_DENSITY = 0.85  # above this the block list saves too little over dense Sage
SAGE_MAX_HEAD_DIM = 128  # sageattn pads smaller head dims to 64 or 128 and raises above 128


def _pause_malloc_graph():
    """comfy.model_prefetch.pause_malloc_graph() where this ComfyUI has it, else a no-op context."""
    try:
        import comfy.model_prefetch as model_prefetch
        pause = getattr(model_prefetch, "pause_malloc_graph", None)
    except ImportError:
        pause = None
    return pause() if pause is not None else contextlib.nullcontext()


def parse_layers(text):
    """'0, 30-31' -> {0, 30, 31}."""
    layers = set()
    for part in re.findall(r"\d+\s*-\s*\d+|\d+", text or ""):
        if "-" in part:
            a, b = (int(x) for x in part.split("-"))
            layers.update(range(min(a, b), min(max(a, b), 4095) + 1))   # no model has more layers; a huge end would build a huge set
        else:
            layers.add(int(part))
    return layers


# What parse_layers reads in full: block numbers and ranges, set apart by commas, semicolons or spaces.
_LAYERS_TEXT = re.compile(r"[\s,;]*(?:\d+(?:\s*-\s*\d+)?(?:(?=[\s,;])[\s,;]*|$))*")


def sequence_layout(x, context, ref_latents, image_slots):
    """(target tokens, total tokens, text key blocks) of the joint sequence Qwen Image 2.1 builds:
    text with each reference spliced in at its slot, then the target (QwenImage21Transformer2DModel.build_sequence).
    Several targets come as one latent with an image dimension, (B, C, N, H, W), and follow each other."""
    refs = [r.shape[-2] * r.shape[-1] for r in (ref_latents or [])]
    ctx = context.shape[1]
    slots = (list(image_slots or []) + [ctx] * len(refs))[:len(refs)]
    bounds = [0] + slots + [ctx]
    blocks, pos = set(), 0
    for i, (start, end) in enumerate(zip(bounds[:-1], bounds[1:])):
        if end > start:
            blocks.update(range(pos // BK, (pos + end - start + BK - 1) // BK))
            pos += end - start
        if i < len(refs):
            pos += refs[i]
    target = x.shape[-2] * x.shape[-1] * (x.shape[2] if x.ndim == 5 else 1)
    return target, pos + target, sorted(blocks)


class SparsePatch:
    """Options and per-sampling-run state; the ON_CLEANUP callback drops the block lists after each run.

    With CFG split across GPUs, cond and uncond run the model at the same time in separate threads, so
    the sequence layout of the forward pass in progress is kept per thread."""

    def __init__(self, tau, dense_layers, previous):
        self.tau = tau
        self.dense_layers = dense_layers
        self.previous = previous
        self.local = threading.local()
        self.masks = {}
        self.logged = False
        self.warned = False
        self.sage_failed = False
        self.sparse_failed = False

    @property
    def layout(self):
        return getattr(self.local, "layout", None)

    @layout.setter
    def layout(self, value):
        self.local.layout = value
        self.local.seen = {}  # block index -> its sparse calls so far in this forward pass

    def reset(self):
        self.masks = {}
        self.layout = None
        self.logged = False

    def forward(self, executor, args, kwargs):
        if len(args) < 6 or not isinstance(args[5], dict):
            self.layout = None          # not the call shape this patch knows: run dense
            return executor(*args, **kwargs)
        x, context, ref_latents, image_slots, transformer_options = args[0], args[2], args[3], args[4], args[5]
        sigmas, schedule = transformer_options.get("sigmas"), transformer_options.get("sample_sigmas")
        # the first step fills the text/reference K/V cache and its target attention stays dense
        first = sigmas is None or schedule is None or float(sigmas[0]) >= float(schedule[0])
        if first:
            self.reset()
        else:
            self.layout = sequence_layout(x, context, ref_latents, image_slots)
        try:
            return executor(*args, **kwargs)
        finally:
            self.layout = None
            if self.masks and not self.logged:
                self.logged = True
                # A snapshot: with CFG split across GPUs another thread may still be adding entries.
                entries = list(self.masks.values())
                sparse = [e[2] for e in entries if e]
                if sparse:
                    logging.info(f"RulZ Qwen Sparse Sage: {len(sparse)} attention layers sparse at {sum(sparse) / len(sparse):.0%} "
                                 f"of key blocks on average, {len(entries) - len(sparse)} dense")

    def attention(self, func, q, k, v, heads, mask, kwargs):
        if mask is None and self.layout is not None and not self.sparse_failed and q.dim() == 3 and not kwargs.get("skip_reshape", False):
            try:
                out = self.sparse(q, k, v, heads, kwargs.get("transformer_options") or {})
            except _OOM_ERROR:
                raise                            # as for dense Sage below
            except Exception as e:
                out = None
                self.sparse_failed = True        # this patch runs dense from now on
                self.masks = {}
                logging.warning(f"RulZ Qwen Sparse Sage: the sparse kernel failed ({type(e).__name__}: {e}), running dense "
                                "instead. It needs SageAttention 2.1 or newer")
            if out is not None:
                return out
        if self.previous is not None:
            return self.previous(func, q, k, v, heads, mask=mask, **kwargs)
        skip_reshape = kwargs.get("skip_reshape", False)
        # ComfyUI passes low_precision_attention=False where Sage's int8 is known to go wrong (NaNs in Wan's image attention, say)
        precise = kwargs.get("low_precision_attention", True) is False
        if mask is None and not precise and sageattn is not None and q.is_cuda and not self.sage_failed and q.dim() == (4 if skip_reshape else 3) and q.dtype in (torch.float16, torch.bfloat16):
            # sageattn pads head dims up to 64 or 128 and raises above 128; other models may have larger ones
            head_dim = q.shape[-1] if skip_reshape else q.shape[-1] // heads
            if 0 < head_dim <= SAGE_MAX_HEAD_DIM:
                try:
                    return sage_dense(q, k, v, heads, kwargs.get("skip_output_reshape", False))
                except _OOM_ERROR:
                    raise                        # ComfyUI handles running out of memory; not a reason to drop Sage
                except Exception as e:
                    self.sage_failed = True      # this patch uses the model's normal attention from now on
                    logging.warning(f"RulZ Qwen Sparse Sage: Sage attention failed ({e}), using the normal attention instead")
        return func(q, k, v, heads, mask=mask, **kwargs)

    def sparse(self, q, k, v, heads, transformer_options):
        target, total, text_blocks = self.layout
        layer = transformer_options.get("block_index")
        b, nq, c = q.shape
        nk = k.shape[1]
        d = c // heads
        if nq != target or nk != total or layer in self.dense_layers or q.dtype not in (torch.float16, torch.bfloat16) or d not in (64, 128):
            return None
        # cond and uncond run as separate calls when they are not batched together and can have the
        # same token counts, and with CFG split across GPUs on different devices: each gets its own
        # block list, on its own GPU. Fun Control runs a block of its own after a base block, in the same forward
        # pass and under the same index: the count of calls tells them apart.
        seen = self.local.seen
        seen[layer] = seen.get(layer, 0) + 1
        key = (layer, seen[layer], b, nq, nk, q.device, tuple(transformer_options.get("cond_or_uncond") or ()))
        entry = self.masks.get(key)
        qn, kn, vn = q.view(b, nq, heads, d), k.view(b, nk, heads, d), v.view(b, nk, heads, d)
        # The quantization and sparse kernels launch on the current CUDA device. ComfyUI's multi-GPU
        # pool threads set theirs already; this makes sure it is the tensors' device in any case.
        with torch.cuda.device(q.device) if q.device.type == "cuda" else contextlib.nullcontext():
            if entry is None:
                entry = False
                reason = unsupported_reason(q.device)
                if reason is not None:
                    if not self.warned:
                        self.warned = True
                        logging.warning(f"RulZ Qwen Sparse Sage: running dense, {reason}")
                else:
                    # The block lists live across steps, so allocate them outside ComfyUI's malloc graph
                    # (Qwen Image 2.1's forward runs inside malloc_graph_begin/end).
                    with _pause_malloc_graph():
                        m = predict(qn, kn, self.tau, text_blocks)
                        density = m.float().mean().item()
                        if density <= MAX_DENSITY:
                            entry = mask_to_lut(m) + (density,)
                self.masks[key] = entry
            if not entry:
                return None
            return sparse_sageattn(qn, kn, vn, entry[0], entry[1]).reshape(b, nq, c)


class QwenSparseSageAttention:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "A Qwen Image 2.1 model. Other models are not made faster by this node; when SageAttention "
                                               "is installed their attention runs through it, so their pictures can change slightly."}),
                "tau": ("FLOAT", {"default": 0.99, "min": 0.9, "max": 1.0, "step": 0.001,
                                  "tooltip": "Share of the estimated attention each query block keeps. Lower skips more blocks: faster, less exact."}),
                "dense_layers": ("STRING", {"default": "0",
                                            "tooltip": "Transformer blocks that always run dense, e.g. '0, 30-31'. Block 0 attends almost everywhere. Use numbers from 0 and ranges."}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    OUTPUT_TOOLTIPS = ("The model with sparse attention added.",)
    DESCRIPTION = (
        "Speeds up Qwen Image 2.1 sampling by computing attention only for the parts of the picture that matter, using "
        "a SageAttention kernel. It needs an RTX 40 or RTX 50 card, SageAttention 2.1 or newer, the CUDA toolkit "
        "(nvcc), ninja and a C++ compiler. The first run builds the kernel, which takes a few minutes. Other models "
        "and other cards run without the speed-up; the console says what is missing."
    )
    FUNCTION = "patch"
    CATEGORY = "RulZnodes"

    def patch(self, model, tau=0.99, dense_layers="0"):
        if not _LAYERS_TEXT.fullmatch(dense_layers or ""):
            logging.warning(f"RulZ Qwen Sparse Sage: dense_layers: could not read all of '{dense_layers}'. Use block "
                            "numbers from 0 and ranges, such as 0, 30-31.")
        m = model.clone()
        if sageattn is None:
            # Nothing here can run. An attention override would only cost speed: with one, ComfyUI does not use the
            # fast attention some checkpoints ask for.
            logging.warning(f"RulZ Qwen Sparse Sage: running dense, {unsupported_reason(comfy.model_management.get_torch_device())}")
            return (m,)
        transformer_options = m.model_options.setdefault("transformer_options", {})
        patch = SparsePatch(tau, parse_layers(dense_layers), transformer_options.get("optimized_attention_override"))

        # closures, not bound methods: a deep copy of the model options must keep sharing this patch's state
        def override(func, q, k, v, heads, mask=None, **kwargs):
            return patch.attention(func, q, k, v, heads, mask, kwargs)

        def wrapper(executor, *args, **kwargs):
            return patch.forward(executor, args, kwargs)

        transformer_options["optimized_attention_override"] = override
        if QwenImage21Transformer2DModel is None or not isinstance(m.get_model_object("diffusion_model"), QwenImage21Transformer2DModel):
            logging.info("RulZ Qwen Sparse Sage: not a Qwen Image 2.1 model, attention runs dense")
            return (m,)
        # load (or on first use build) the kernel now rather than in the middle of the second sampling step
        reason = unsupported_reason(comfy.model_management.get_torch_device())
        if reason is not None:
            logging.warning(f"RulZ Qwen Sparse Sage: running dense, {reason}")
            return (m,)
        m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, KEY, wrapper)
        m.add_callback_with_key(comfy.patcher_extension.CallbacksMP.ON_CLEANUP, KEY, lambda model_patcher: patch.reset())
        return (m,)


NODE_CLASS_MAPPINGS = {"QwenSparseSageAttention": QwenSparseSageAttention}
NODE_DISPLAY_NAME_MAPPINGS = {"QwenSparseSageAttention": "RulZ Qwen Sparse Sage Attention"}
