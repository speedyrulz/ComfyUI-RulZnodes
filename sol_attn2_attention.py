"""Sol-Attn2: 4-bit block-sparse attention for long image and video sequences on RTX 50 cards.

The patch sits on ComfyUI's attention override and sends the long self-attention of a diffusion model through NVIDIA's
Sol-Attn2 kernel (sol_attn2/). The kernel attends the key blocks that matter to a query block token by token and stands
in for the others with their mean.

Text and audio rows are few and matter to every pixel, so they are never approximated: their keys are always attended
in full, and their own rows are computed with the model's normal attention. Where those rows are differs per model. A
wrapper around the model's forward works it out once per step (text_rows), and the override moves them to the front,
where the kernel wants them, and back afterwards.

Everything the kernel does not take runs with ComfyUI's attention, or the attention patch that was on the model before.
"""
import inspect
import logging
import types

import torch

import comfy.ldm.modules.attention
import comfy.model_management
import comfy.patcher_extension

from . import sol_attn2
from .qwen_sparse_attention import _LAYERS_TEXT, parse_layers

# torch.OutOfMemoryError is torch 2.5+; older torch has only the CUDA one.
_OOM_ERROR = getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError)

NAME = "RulZ Sol-Attn2"
KEY = "rulz_sol_attn2"
# MiniMax-H3's row kinds that stay exact. The others are the video, reference pictures and guide frames.
H3_EXACT = ("text", "audio", "cond_audio", "ref_audio")
# Models whose long self-attention holds picture rows only: text comes in through a cross-attention of its own.
NO_TEXT = {"WanModel", "LTXVModel", "GeneralDIT", "MiniTrainDIT", "Kandinsky5"}
# Models that take their text from the front of the sequence, and whose post_input patches can add to it.
TEXT_FIRST = {"Flux", "Chroma", "QwenImageTransformer2DModel", "MageFlowTransformer2DModel"}
KNOWN = NO_TEXT | TEXT_FIRST | {"MiniMaxH3Model", "PAN2", "SingleStreamDiT", "HunyuanVideo", "NextDiT", "Flux3",
                                "HiDreamImageTransformer2DModel", "JoyImageTransformer3DModel"}
# The kernel gets the rows of a last key block wrong when that block holds only a few keys, more so in long sequences: by
# about 60% for 8 keys of 5000, against 6% elsewhere. From about 20 keys on it is as good as elsewhere.
SHORT_BLOCK = 32


def _is_oom(error):
    check = getattr(comfy.model_management, "is_oom", None)   # knows more kinds than the class; newer ComfyUI only
    return isinstance(error, _OOM_ERROR) or (check is not None and check(error))


def _ceil_to(n, multiple):
    return -(-n // multiple) * multiple if multiple else n


def _patches(shape, patch_size):
    """Rows of a latent of this (B, C, ...) shape once it is cut into patches, padded where it does not fit."""
    n = 1
    for size, patch in zip(shape[2:], patch_size):
        n *= -(-size // patch)
    return n


def model_classes(model):
    """The names of ComfyUI's model classes that this model is one of, as far as this node knows them."""
    return {c.__name__ for c in type(model).__mro__ if c.__module__.startswith("comfy.ldm.")} & KNOWN


def text_rows(model, args):
    """Where a model's joint sequence has its text: (side, rows, block type), or None for a model not known here.

    `side` is "front" or "back". A negative number of rows counts the picture rows instead. The block type is the one
    whose blocks hold text when others do not ("any" for blocks that have one at all), else None. `args` are the arguments of the model's forward by name."""
    classes = model_classes(model)
    context = args.get("context")
    length = context.shape[1] if torch.is_tensor(context) and context.ndim == 3 else 0
    if classes & {"MiniMaxH3Model", "PAN2"}:
        return "layout", 0, None   # read from the transformer options in exact_rows
    if classes & TEXT_FIRST:
        return "front", length, None
    if "SingleStreamDiT" in classes:   # Krea 2; its text fusion blocks have no block type
        return "front", length, "single"
    if "HunyuanVideo" in classes:      # up to three kinds of text, so the picture is counted
        pictures = [x for x in (args.get("x"), args.get("ref_latent")) if x is not None]
        return "front", -sum(_patches(x.shape, model.patch_size) for x in pictures), "any"
    if "NextDiT" in classes:           # Z-Image; every caption is padded on its own
        multiple = getattr(model, "pad_tokens_multiple", None)
        extra = args.get("direct_context")
        rows = _ceil_to(length + (extra.shape[1] if extra is not None else 0), multiple)
        references = len(args.get("ref_latents") or ())
        captions = args.get("ref_contexts") or () if references else ()   # ignored without reference pictures
        for i in range(max(references, len(captions))):
            caption = captions[i] if i < len(captions) else None
            rows += _ceil_to(caption.shape[1], multiple) if caption is not None else multiple or 0
        return "front", rows, "double"
    if "Flux3" in classes:
        text = args.get("txt_states")
        return "back", text.shape[1] if text is not None else length, "single"
    if "HiDreamImageTransformer2DModel" in classes:   # T5, then two layers of Llama
        llama = args.get("encoder_hidden_states_llama3")
        return "back", length + (2 * llama.shape[2] if llama is not None else 0), None
    if "JoyImageTransformer3DModel" in classes:
        return "back", length, None
    if classes & NO_TEXT:              # Kandinsky 5 has blocks for the text alone, which have no block type
        return "front", 0, "any" if "Kandinsky5" in classes else None
    return None


def exact_rows(rows, options, tokens):
    """The (start, stop) spans of a sequence of `tokens` rows that are not approximated, in order. None when the
    sequence is not the one text_rows described, such as a block that sees only text."""
    side, count, block_type = rows
    if side == "layout":
        layout = options.get("minimax_h3_layout")
        if layout is not None:
            return [(a, b) for a, b, kind in layout.segments if kind in H3_EXACT] if layout.seq_len == tokens else None
        grid = options.get("grid_sizes")   # PAN2: the video, then the text
        if grid is None:
            return None
        side, count = "back", -int(grid[0]) * int(grid[1]) * int(grid[2])
    elif block_type == "any" and options.get("block_type") is None:
        return None
    elif block_type not in (None, "any") and options.get("block_type") != block_type:
        # Flux 3's first blocks see the picture alone. Elsewhere a missing block type means a text or picture refiner.
        return [] if block_type == "single" and side == "back" else None
    elif side == "front" and count > 0 and options.get("img_slice"):
        count = int(options["img_slice"][0])   # single blocks say so themselves, also when a patch added to the text
    if count < 0:
        count += tokens
        if count == 0:
            return None                        # the picture rows alone: not the joint sequence
    if not 0 <= count < tokens:
        return None
    if not count:
        return []
    return [(0, count)] if side == "front" else [(tokens - count, tokens)]


class RowOrder:
    """Moves the exact rows of a (1, N, H, D) tensor to the front and back again."""

    def __init__(self, exact, tokens):
        self.exact = sum(b - a for a, b in exact)
        # rows at the end that the kernel gets wrong (SHORT_BLOCK)
        last = tokens % sol_attn2.BK
        self.last = min(last, tokens - self.exact) if last < SHORT_BLOCK else 0
        rest, position = [], 0
        for a, b in exact:
            if a > position:
                rest.append((position, a))
            position = b
        if position < tokens:
            rest.append((position, tokens))
        spans = []
        for a, b in list(exact) + rest:
            if spans and spans[-1][1] == a:
                spans[-1] = (spans[-1][0], b)
            else:
                spans.append((a, b))
        self.spans = spans

    def front(self, x):
        if len(self.spans) == 1:
            return x.contiguous()
        return torch.cat([x[:, a:b] for a, b in self.spans], dim=1)

    def restore(self, x):
        if len(self.spans) == 1:
            return x
        out, position = torch.empty_like(x), 0
        for a, b in self.spans:
            out[:, a:b] = x[:, position:position + b - a]
            position += b - a
        return out


class SolAttn2Patch:
    """The node's settings, and what has been logged. Nothing else is kept between calls: what a step needs is in its
    transformer options, so CFG split across GPUs, which runs the model in several threads, is fine."""

    def __init__(self, sparsity, sigma_start, sigma_end, dense_blocks, min_tokens, previous):
        self.sparsity = sparsity
        self.sigma_start = sigma_start
        self.sigma_end = sigma_end
        self.dense_blocks = dense_blocks
        self.min_tokens = min_tokens
        self.previous = previous
        self.failed = False
        self.override = make_override(self)
        self.logged = set()

    def log_once(self, key, message):
        if key not in self.logged:
            self.logged.add(key)
            logging.info(f"{NAME}: {message}")

    def prepare(self, executor, args, kwargs):
        """Leaves this step's text rows in the transformer options, or None for a step that runs dense."""
        try:
            bound = inspect.signature(executor.original).bind(*args, **kwargs).arguments
        except (TypeError, ValueError):
            return
        bound.update(bound.pop("kwargs", {}))
        options = bound.get("transformer_options")
        if not isinstance(options, dict):
            return
        options[KEY] = None
        sigmas = options.get("sigmas")
        rows = None
        if not self.failed and (sigmas is None or self.sigma_end <= float(sigmas[0]) <= self.sigma_start):
            rows = text_rows(executor.class_obj, bound)
        if rows is None:
            # ComfyUI leaves out some of its own speedups when there is an override, so a dense step goes without this
            # one. The options are this step's own copy.
            if options.get("optimized_attention_override") is self.override:
                if self.previous is not None:
                    options["optimized_attention_override"] = self.previous
                else:
                    del options["optimized_attention_override"]
            return
        # The patch is noted too: an earlier Sol-Attn2 node may still be there below another attention patch.
        step = options[KEY] = types.SimpleNamespace(patch=self, rows=rows)
        patches = options.get("patches") or {}
        if patches.get("post_input") and model_classes(executor.class_obj) & TEXT_FIRST:
            def count_text(out):   # after the patches that can add to the text
                step.rows = (rows[0], out["txt"].shape[1], rows[2])
                return out
            options["patches"] = {**patches, "post_input": [*patches["post_input"], count_text]}

    def plan(self, q, k, v, heads, mask, kwargs):
        """The RowOrder for a call the kernel takes, or None to run it dense. Looks at shapes only."""
        options = kwargs.get("transformer_options") or {}
        step = options.get(KEY)
        if step is None or step.patch is not self or self.failed:
            return None
        by_head = kwargs.get("skip_reshape", False)          # (B, H, N, D), else (B, N, H * D)
        if q.ndim != (4 if by_head else 3) or q.shape != k.shape or q.shape != v.shape:
            return None
        tokens = q.shape[2] if by_head else q.shape[1]
        if tokens < self.min_tokens:
            return None
        size = q.shape[3] if by_head else q.shape[2] / heads
        if size != sol_attn2.HEAD_DIM or mask is not None:
            why = "it has a mask" if mask is not None else f"its heads have {size:g} channels, and the kernel needs {sol_attn2.HEAD_DIM}"
            self.log_once(("declined", why), f"attention over {tokens} tokens runs dense, {why}")
            return None
        if not all(t.dtype in (torch.bfloat16, torch.float16, torch.float32) for t in (q, k, v)):
            return None
        # ComfyUI passes low_precision_attention=False where quantized attention is known to go wrong
        if kwargs.get("low_precision_attention", True) is False or kwargs.get("enable_gqa", False):
            return None
        scale = kwargs.get("scale")
        if scale is not None and abs(scale - sol_attn2.HEAD_DIM ** -0.5) > 1e-6:
            return None
        if options.get("block_index") in self.dense_blocks or options.get("seamless_tiling") or options.get("torus"):
            return None
        if getattr(comfy.model_management, "in_training", False) or (torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v))):
            return None
        exact = exact_rows(step.rows, options, tokens)
        if exact is None:
            if options.get("block_type") is not None or options.get("block_index") is not None:   # else a refiner, as expected
                self.log_once(("declined", tokens), f"attention over {tokens} tokens runs dense, its text was not found")
            return None
        if sol_attn2.unsupported_reason(q.device) is not None:
            return None
        if self.dense_blocks and options.get("block_index") is None:
            self.log_once("unnumbered", "blocks of this model that have no number run sparse, whatever dense_blocks says")
        return RowOrder(exact, tokens)

    def run(self, order, qkv, heads, kwargs, dense):
        """The attention output for qkv = [q, k, v], which is emptied. `dense` runs the attention that this call would
        have had on (B, H, N, D) tensors and returns the same layout."""
        by_head = kwargs.get("skip_reshape", False)
        batch, dtype = qkv[0].shape[0], qkv[0].dtype
        outputs = []
        for i in range(batch):
            item = []
            for t in qkv:
                t = t[i:i + 1]
                t = t.transpose(1, 2) if by_head else t.unflatten(2, (heads, sol_attn2.HEAD_DIM))
                item.append(order.front(t).to(torch.bfloat16))
            del t
            if i == batch - 1:
                qkv.clear()
            outputs.append(self.run_one(order, item, dense).to(dtype))
        out = torch.cat(outputs) if batch > 1 else outputs[0]
        if kwargs.get("skip_output_reshape", False):
            return out.transpose(1, 2)
        return out.flatten(2)

    def run_one(self, order, item, dense):
        exact = out = None
        first, last = order.exact, item[0].shape[1] - order.last
        q, k, v = item
        if first or order.last:   # before the kernel runs, which gives up k and v
            exact = dense(*(t.transpose(1, 2) for t in (torch.cat([q[:, :first], q[:, last:]], 1), k, v))).transpose(1, 2)
        del q, k, v
        if not self.failed:
            try:
                out = sol_attn2.attention(item, self.sparsity, first)
            except Exception as e:
                if _is_oom(e):
                    raise            # ComfyUI handles running out of memory
                self.fail(e, not item)
                if not item:
                    raise
        if out is None:              # not in the except block, which would keep the kernel's buffers
            out = dense(*(t.transpose(1, 2) for t in item)).transpose(1, 2).contiguous()
        if exact is not None:
            out[:, :first] = exact[:, :first]
            out[:, last:] = exact[:, first:]
        return order.restore(out)

    def fail(self, error, lost):
        """From now on this patch runs dense. `lost`: the inputs are gone, so this call can't."""
        if not self.failed:
            self.failed = True
            logging.warning(f"{NAME}: the kernel failed ({type(error).__name__}: {error}). "
                            + ("This run stops here. Queue it again and it runs with normal attention." if lost
                               else "Attention runs dense from now on."))

    def report(self, order, tokens):
        self.log_once((tokens, order.exact), f"4-bit attention over {tokens} tokens, {order.exact} of them exact"
                      + (f", skipping {self.sparsity:.0%} of the other key blocks" if self.sparsity > 0 else ""))


def _dense(call, heads, kwargs):
    """`call(q, k, v, heads, **kwargs)` as a function of (B, H, N, D) tensors that returns the same layout."""
    kwargs = {**kwargs, "skip_reshape": True, "skip_output_reshape": True}
    kwargs.pop("mask", None)
    return lambda q, k, v: call(q, k, v, heads, **kwargs)


def make_override(patch):
    previous = patch.previous

    def override(func, q, k, v, heads, mask=None, attn_precision=None, **kwargs):
        def call(q, k, v, heads, mask=None, **kw):
            if previous is not None:
                return previous(func, q, k, v, heads, mask=mask, attn_precision=attn_precision, **kw)
            return func(q, k, v, heads, mask=mask, attn_precision=attn_precision, **kw)

        order = patch.plan(q, k, v, heads, mask, kwargs)
        if order is None:
            return call(q, k, v, heads, mask=mask, **kwargs)
        patch.report(order, q.shape[2] if kwargs.get("skip_reshape", False) else q.shape[1])
        return patch.run(order, [q, k, v], heads, kwargs, _dense(call, heads, kwargs))

    def container_function(q, k, v, heads, mask=None, attn_precision=None, **kwargs):
        """For models that hand over q, k and v in containers (MiniMax-H3), so that their memory can be freed early."""
        def call(q, k, v, heads, mask=None, **kw):
            attention = comfy.ldm.modules.attention.optimized_attention if mask is None else comfy.ldm.modules.attention.optimized_attention_masked
            if previous is None:   # _inside_attn_wrapper is in the kwargs, so this does not come back here
                return attention(q, k, v, heads, mask=mask, attn_precision=attn_precision, **kw)
            contained = getattr(previous, "container_function", None)
            if hasattr(q, "peek"):   # a container; the rows that run_one computes itself come as tensors
                if contained is not None:
                    return contained(q, k, v, heads, mask=mask, attn_precision=attn_precision, **kw)
                q, k, v = q.take(), k.take(), v.take()
            return previous(getattr(attention, "__wrapped__", attention), q, k, v, heads, mask=mask, attn_precision=attn_precision, **kw)

        order = patch.plan(q.peek(), k.peek(), v.peek(), heads, mask, kwargs)
        if order is None:
            return call(q, k, v, heads, mask=mask, **kwargs)
        patch.report(order, q.peek().shape[2] if kwargs.get("skip_reshape", False) else q.peek().shape[1])
        return patch.run(order, [q.take(), k.take(), v.take()], heads, kwargs, _dense(call, heads, kwargs))

    override.container_function = container_function
    override.rulz_sol_attn2_previous = (previous,)
    return override


class RulZSolAttn2:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "The diffusion model. It pays off for long sequences: video, or pictures of about 4 megapixels and up."}),
                "sparsity": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 0.95, "step": 0.01,
                                       "tooltip": "Share of the picture's key blocks that are approximated by their mean. Higher is faster and less exact. "
                                                  "0 approximates none and only computes in 4 bits. 0.8 is only a little faster than 0.5 and less exact, which shows most in video."}),
                "start_percent": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 1.0, "step": 0.01,
                                            "tooltip": "Where in the sampling the node starts working. The steps before it set the composition and run with normal attention."}),
                "end_percent": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                                          "tooltip": "Where in the sampling the node stops working."}),
                "dense_blocks": ("STRING", {"default": "0-1",
                                            "tooltip": "Transformer blocks that always run with normal attention, e.g. '0-1, 47'. Use numbers from 0 and ranges, or leave it empty for none. "
                                                       "Models with double and single blocks count each kind from 0. LTX, HiDream and Cosmos 1 do not number their blocks, so it does nothing for them."}),
                "min_tokens": ("INT", {"default": 12288, "min": 1024, "max": 1 << 20, "step": 512,
                                       "tooltip": "Shorter sequences run with normal attention, which is usually faster for them."}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    OUTPUT_TOOLTIPS = ("The model with Sol-Attn2 attention added.",)
    DESCRIPTION = (
        "Speeds up long videos and very large pictures with NVIDIA's Sol-Attn2: attention in 4 bits that looks closely "
        "only at the parts of the picture that matter and at an average of the rest. Text and audio stay exact. It needs "
        "an RTX 50 card, nvcc and a C++ compiler; the first run builds the kernel. On other cards, and for models it "
        "does not know, nothing changes and the console says why. Connect it after other attention nodes, and do not "
        "combine it with Model Sparse Attention."
    )
    FUNCTION = "patch"
    CATEGORY = "RulZnodes"

    def patch(self, model, sparsity=0.5, start_percent=0.2, end_percent=1.0, dense_blocks="0-1", min_tokens=12288):
        if not _LAYERS_TEXT.fullmatch(dense_blocks or ""):
            logging.warning(f"{NAME}: dense_blocks: could not read all of '{dense_blocks}'. Use block numbers from 0 and "
                            "ranges, such as 0-1, 47.")
        m = model.clone()
        # Builds the kernel now rather than in the middle of the sampling. Where it cannot run, no override is added:
        # ComfyUI leaves out some of its own speedups for a model that has one.
        diffusion_model = m.get_model_object("diffusion_model")
        if model_classes(diffusion_model):
            reason = sol_attn2.unsupported_reason(comfy.model_management.get_torch_device())
        else:
            reason = f"{type(diffusion_model).__name__} is not a model this node knows"
        if reason is not None:
            logging.warning(f"{NAME}: not used, {reason}")
            return (m,)
        options = m.model_options.setdefault("transformer_options", {})
        previous = options.get("optimized_attention_override")
        # A second Sol-Attn2 node replaces the first
        previous = getattr(previous, "rulz_sol_attn2_previous", (previous,))[0]
        sampling = m.get_model_object("model_sampling")
        patch = SolAttn2Patch(sparsity, float(sampling.percent_to_sigma(start_percent)), float(sampling.percent_to_sigma(end_percent)),
                              parse_layers(dense_blocks), min_tokens, previous)

        def wrapper(executor, *args, **kwargs):
            patch.prepare(executor, args, kwargs)
            return executor(*args, **kwargs)

        options["optimized_attention_override"] = patch.override
        kind = comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL
        m.remove_wrappers_with_key(kind, KEY)
        m.add_wrapper_with_key(kind, KEY, wrapper)
        return (m,)


NODE_CLASS_MAPPINGS = {"RulZSolAttn2": RulZSolAttn2}
NODE_DISPLAY_NAME_MAPPINGS = {"RulZSolAttn2": "RulZ Sol-Attn2 Sparse Attention"}
