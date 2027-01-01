"""sol_attn2_attention: which rows stay exact, how they reach the kernel and come back, what runs dense, and how
the kernel is built and told how much to skip. The kernel itself is replaced by exact attention on the CPU."""
import importlib
import os
import subprocess
import sys
import types

import pytest
import torch
import torch.nn.functional as F

import conftest  # noqa: F401  (stubs comfy, folder_paths, ...)

# stand-ins for the parts of ComfyUI this module imports beyond conftest's
for _name in ("comfy.patcher_extension", "comfy.ldm", "comfy.ldm.modules", "comfy.ldm.modules.attention"):
    sys.modules.setdefault(_name, types.ModuleType(_name))
    _parent, _, _child = _name.rpartition(".")
    setattr(sys.modules[_parent], _child, sys.modules[_name])

from conftest import load  # noqa: E402

node = load("sol_attn2_attention")
kernel = importlib.import_module("rulznodes.sol_attn2")

HEADS = 2


def sdpa(q, k, v):
    return F.scaled_dot_product_attention(q.float(), k.float(), v.float())


def core_attention(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
    """ComfyUI's attention_pytorch in short. `calls` records the number of query rows."""
    core_attention.calls.append(q.shape[2] if skip_reshape else q.shape[1])
    if not skip_reshape:
        q, k, v = (t.unflatten(2, (heads, -1)).transpose(1, 2) for t in (q, k, v))
    out = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), attn_mask=mask).to(q.dtype)
    return out if skip_output_reshape else out.transpose(1, 2).flatten(2)


@pytest.fixture
def seen(monkeypatch):
    """Exact attention in place of the kernel. The rows the node must compute itself come back as NaN."""
    calls = []
    core_attention.calls = []

    def attention(qkv, sparsity, prefix=0):
        q, k, v = qkv
        for t in qkv:
            assert t.shape == q.shape and t.shape[0] == 1 and t.shape[3] == 128
            assert t.dtype == torch.bfloat16 and t.is_contiguous()
        calls.append(types.SimpleNamespace(prefix=prefix, sparsity=sparsity, k=k.clone()))
        qkv.clear()
        out = sdpa(*(t.transpose(1, 2) for t in (q, k, v))).transpose(1, 2).to(torch.bfloat16).contiguous()
        out[:, :prefix] = float("nan")
        return out

    monkeypatch.setattr(kernel, "unsupported_reason", lambda device: None)
    monkeypatch.setattr(kernel, "attention", attention)
    return calls


def make_patch(previous=None, dense_blocks=(), min_tokens=1024):
    return node.SolAttn2Patch(0.8, 1.0, 0.0, set(dense_blocks), min_tokens, previous)


def step(patch, rows, **options):
    """The transformer options of a step that the wrapper has prepared."""
    return {node.KEY: types.SimpleNamespace(patch=patch, rows=rows), **options}


def qkv(tokens=1500, batch=1, by_head=False, dtype=torch.bfloat16, seed=0):
    g = torch.Generator().manual_seed(seed)
    shape = (batch, HEADS, tokens, 128) if by_head else (batch, tokens, HEADS * 128)
    return [torch.randn(shape, generator=g).to(dtype) for _ in range(3)]


def close(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    assert torch.isfinite(a.float()).all()
    torch.testing.assert_close(a.float(), b.float(), atol=0.03, rtol=0.03)


# --- the override -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("by_head", [False, True])
@pytest.mark.parametrize("keep_heads", [False, True])
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("rows", [("front", 0, None), ("front", 77, None), ("back", 77, None)])
def test_output_is_the_models_own_attention(seen, by_head, keep_heads, batch, dtype, rows):
    q, k, v = qkv(batch=batch, by_head=by_head, dtype=dtype)
    patch = make_patch()
    kwargs = {"skip_reshape": by_head, "skip_output_reshape": keep_heads, "transformer_options": step(patch, rows)}
    out = patch.override(core_attention, q, k, v, HEADS, **kwargs)
    assert len(seen) == batch and all(c.prefix == rows[1] for c in seen)
    close(out, core_attention(q, k, v, HEADS, **kwargs))


def test_text_rows_move_to_the_front(seen):
    q, k, v = qkv(1536)
    patch = make_patch()
    patch.override(core_attention, q, k, v, HEADS, transformer_options=step(patch, ("back", 100, None)))
    rows = k.unflatten(2, (HEADS, 128))
    assert torch.equal(seen[0].k, torch.cat([rows[:, -100:], rows[:, :-100]], 1))
    assert core_attention.calls == [100]      # the text rows, and nothing else, ran with the model's attention


def h3_layout():
    segments = [(0, 70, "text"), (70, 370, "ref_img"), (370, 400, "ref_audio"), (400, 500, "audio"), (500, 1500, "video")]
    return types.SimpleNamespace(segments=segments, seq_len=1500)


def test_h3_keeps_text_and_audio_exact_around_references(seen):
    q, k, v = qkv()
    patch = make_patch()
    options = step(patch, ("layout", 0, None), minimax_h3_layout=h3_layout())
    out = patch.override(core_attention, q, k, v, HEADS, transformer_options=options)
    assert seen[0].prefix == 200
    rows = k.unflatten(2, (HEADS, 128))
    assert torch.equal(seen[0].k, torch.cat([rows[:, :70], rows[:, 370:500], rows[:, 70:370], rows[:, 500:]], 1))
    close(out, core_attention(q, k, v, HEADS))


def test_row_order_of_touching_and_leading_spans():
    order = node.RowOrder([(0, 10), (10, 30)], 100)
    assert order.spans == [(0, 100)] and order.exact == 30
    order = node.RowOrder([], 100)
    assert order.spans == [(0, 100)] and order.exact == 0
    x = torch.arange(100.0).view(1, 100, 1, 1)
    order = node.RowOrder([(5, 10), (90, 100)], 100)
    assert torch.equal(order.restore(order.front(x)), x)


@pytest.mark.parametrize("change", [
    {"mask": torch.zeros(1500, 1500)},
    {"low_precision_attention": False},
    {"enable_gqa": True},
    {"scale": 0.5},
    {"options": {"block_index": 1}},
    {"options": {"seamless_tiling": "x"}},
    {"options": {node.KEY: None}},
    {"tokens": 1000},
    {"heads": 4},
])
def test_other_calls_run_as_without_the_patch(seen, change):
    q, k, v = qkv(change.pop("tokens", 1500))
    patch = make_patch(dense_blocks={1})
    options = {**step(patch, ("front", 0, None)), **change.pop("options", {})}
    heads = change.pop("heads", HEADS)
    kwargs = {"transformer_options": options, "_inside_attn_wrapper": True, **change}
    got = {}

    def func(q_, k_, v_, heads_, **kw):
        got.update(kw, q=q_, heads=heads_)
        return "dense"

    assert patch.override(func, q, k, v, heads, **kwargs) == "dense"
    assert not seen
    assert got["q"] is q and got["heads"] == heads and got["_inside_attn_wrapper"]
    for name, value in kwargs.items():
        assert got[name] is value


def test_cross_attention_runs_dense(seen):
    q, k, v = qkv()
    patch = make_patch()
    options = step(patch, ("front", 0, None))
    patch.override(core_attention, q, k[:, :77], v[:, :77], HEADS, transformer_options=options)
    assert not seen


def test_the_attention_patch_before_it_serves_the_rest(seen):
    used = []

    def previous(func, q, k, v, heads, **kwargs):
        used.append(q.shape)
        return func(q, k, v, heads, **kwargs)

    patch = make_patch(previous)
    override = patch.override
    q, k, v = qkv(1536)
    override(core_attention, q, k, v, HEADS, transformer_options=step(patch, ("front", 50, None)))
    assert used == [(1, HEADS, 50, 128)]      # the text rows
    override(core_attention, q, k, v, HEADS, transformer_options={})
    assert used[1:] == [(1, 1536, HEADS * 128)]


class Container:
    """ComfyUI's AttentionTensorContainer in short."""
    def __init__(self, tensor):
        self.tensor = tensor

    def peek(self):
        return self.tensor

    def take(self):
        tensor, self.tensor = self.tensor, None
        return tensor


@pytest.mark.parametrize("kind", [None, "plain", "containers"])
@pytest.mark.parametrize("sparse", [True, False])
@pytest.mark.parametrize("broken", [True, False])
def test_containers_with_an_earlier_attention_patch(seen, monkeypatch, kind, sparse, broken):
    attention = sys.modules["comfy.ldm.modules.attention"]

    def model_attention(q, k, v, heads, **kwargs):
        q, k, v = (t.take() if isinstance(t, Container) else t for t in (q, k, v))
        return core_attention(q, k, v, heads, **kwargs)
    monkeypatch.setattr(attention, "optimized_attention", model_attention, raising=False)
    monkeypatch.setattr(attention, "optimized_attention_masked", model_attention, raising=False)
    if broken:
        monkeypatch.setattr(kernel, "attention", lambda *a: 1 / 0)

    def previous(func, q, k, v, heads, **kwargs):
        assert torch.is_tensor(q)
        return core_attention(q, k, v, heads, **kwargs)
    if kind == "containers":
        previous.container_function = lambda q, k, v, heads, **kwargs: core_attention(q.take(), k.take(), v.take(), heads, **kwargs)
    patch = make_patch(None if kind is None else previous)
    q, k, v = qkv()
    options = step(patch, ("front", 50, None)) if sparse else {}
    out = patch.override.container_function(*map(Container, (q, k, v)), HEADS, transformer_options=options)
    assert len(seen) == (sparse and not broken)
    close(out, core_attention(q, k, v, HEADS))


def test_an_earlier_node_below_another_patch_stays_out(seen):
    first = make_patch()
    second = make_patch(first.override, dense_blocks={7})
    second.override(core_attention, *qkv(), HEADS, transformer_options=step(second, ("front", 0, None), block_index=7))
    assert not seen


@pytest.mark.parametrize("tokens, last", [(1537, 1), (1567, 31), (1568, 0), (1536, 0)])
def test_the_rows_of_a_short_last_block_are_computed_exactly(seen, monkeypatch, tokens, last):
    fake = kernel.attention

    def wrong_at_the_end(qkv, sparsity, prefix=0):
        out = fake(qkv, sparsity, prefix)
        if last:
            out[:, -last:] = float("nan")
        return out
    monkeypatch.setattr(kernel, "attention", wrong_at_the_end)
    patch = make_patch()
    q, k, v = qkv(tokens)
    for rows in (("front", 0, None), ("back", 60, None)):
        core_attention.calls.clear()
        out = patch.override(core_attention, q, k, v, HEADS, transformer_options=step(patch, rows))
        assert core_attention.calls == ([rows[1] + last] if rows[1] + last else [])
        close(out, core_attention(q, k, v, HEADS))


# --- when the kernel fails ----------------------------------------------------------------------------------------

def test_a_failing_kernel_falls_back_and_stays_off(seen, monkeypatch, caplog):
    def broken(qkv, sparsity, prefix=0):
        raise RuntimeError("no such kernel")
    monkeypatch.setattr(kernel, "attention", broken)
    patch = make_patch()
    override = patch.override
    q, k, v = qkv(batch=3)
    kwargs = {"transformer_options": step(patch, ("back", 60, None))}
    close(override(core_attention, q, k, v, HEADS, **kwargs), core_attention(q, k, v, HEADS))
    assert patch.failed and caplog.text.count("runs dense from now on") == 1
    monkeypatch.setattr(kernel, "attention", lambda *a: pytest.fail("tried again"))
    override(core_attention, q, k, v, HEADS, **kwargs)


def test_a_kernel_that_fails_late_stops_the_run(seen, monkeypatch, caplog):
    def broken(qkv, sparsity, prefix=0):
        qkv.clear()
        raise RuntimeError("too late")
    monkeypatch.setattr(kernel, "attention", broken)
    patch = make_patch()
    with pytest.raises(RuntimeError, match="too late"):
        patch.override(core_attention, *qkv(), HEADS, transformer_options=step(patch, ("front", 0, None)))
    assert "Queue it again" in caplog.text


@pytest.mark.parametrize("error", [torch.cuda.OutOfMemoryError("full"), ArithmeticError("full")])
def test_running_out_of_memory_is_not_hidden(seen, monkeypatch, error):
    monkeypatch.setattr(sys.modules["comfy.model_management"], "is_oom", lambda e: isinstance(e, ArithmeticError), raising=False)

    def full(qkv, sparsity, prefix=0):
        raise error
    monkeypatch.setattr(kernel, "attention", full)
    patch = make_patch()
    with pytest.raises(type(error)):
        patch.override(core_attention, *qkv(), HEADS, transformer_options=step(patch, ("front", 0, None)))
    assert not patch.failed


# --- where the text is --------------------------------------------------------------------------------------------

def model(*names, **attrs):
    cls = object
    for name in reversed(names):
        cls = type(name, (cls,), {"__module__": "comfy.ldm.test.model"})
    m = cls()
    m.__dict__.update(attrs)
    return m


CONTEXT = torch.zeros(1, 100, 8)


@pytest.mark.parametrize("m, args, options, exact", [
    (model("Flux"), {"context": CONTEXT}, {}, [(0, 100)]),
    (model("Flux"), {"context": CONTEXT}, {"img_slice": [130, 5000]}, [(0, 130)]),
    (model("QwenImageTransformer2DModel"), {"context": CONTEXT}, {}, [(0, 100)]),
    (model("SingleStreamDiT"), {"context": CONTEXT}, {"block_type": "single", "img_slice": [90, 5000]}, [(0, 90)]),
    (model("SingleStreamDiT"), {"context": CONTEXT}, {}, None),
    (model("NextDiT", pad_tokens_multiple=32), {"context": CONTEXT}, {"block_type": "double"}, [(0, 128)]),
    (model("NextDiT", pad_tokens_multiple=None), {"context": CONTEXT}, {"block_type": "double"}, [(0, 100)]),
    (model("NextDiT", pad_tokens_multiple=32), {"context": CONTEXT}, {}, None),
    (model("NextDiT", pad_tokens_multiple=32), {"context": CONTEXT, "ref_latents": [1, 2], "ref_contexts": [torch.zeros(1, 33, 8)]},
     {"block_type": "double"}, [(0, 128 + 64 + 32)]),
    (model("Flux3"), {"context": None, "txt_states": CONTEXT}, {"block_type": "single"}, [(4900, 5000)]),
    (model("Flux3"), {"context": None, "txt_states": CONTEXT}, {}, []),
    (model("HiDreamImageTransformer2DModel"), {"context": CONTEXT, "encoder_hidden_states_llama3": torch.zeros(1, 2, 50, 8)}, {}, [(4800, 5000)]),
    (model("JoyImageTransformer3DModel"), {"context": CONTEXT}, {}, [(4900, 5000)]),
    (model("HunyuanVideo", patch_size=[1, 2, 2]), {"x": torch.zeros(1, 4, 3, 40, 81)}, {"block_type": "double"}, [(0, 5000 - 3 * 20 * 41)]),
    (model("HunyuanVideo", patch_size=[1, 2, 2]), {"x": torch.zeros(1, 4, 5, 40, 100)}, {"block_type": "double"}, None),
    (model("HunyuanVideo", patch_size=[1, 2, 2]), {"x": torch.zeros(1, 4, 3, 40, 81)}, {}, None),
    (model("Kandinsky5"), {"context": CONTEXT}, {"block_type": "double"}, []),
    (model("Kandinsky5"), {"context": CONTEXT}, {}, None),
    (model("NextDiT", pad_tokens_multiple=32), {"context": CONTEXT, "ref_contexts": [torch.zeros(1, 33, 8)]},
     {"block_type": "double"}, [(0, 128)]),
    (model("PAN2"), {}, {"grid_sizes": (4, 30, 40)}, [(4800, 5000)]),
    (model("PAN2"), {}, {}, None),
    (model("VaceWanModel", "WanModel"), {"context": CONTEXT}, {}, []),
    (model("LTXAVModel", "LTXVModel"), {"context": [CONTEXT]}, {}, []),
])
def test_exact_rows_by_model(m, args, options, exact):
    assert node.exact_rows(node.text_rows(m, args), options, 5000) == exact


def test_unknown_models_are_left_alone():
    assert node.text_rows(model("SomethingNew"), {"context": CONTEXT}) is None
    assert node.text_rows(types.SimpleNamespace(), {}) is None


def test_h3_text_refiner_is_not_the_joint_sequence():
    assert node.exact_rows(("layout", 0, None), {"minimax_h3_layout": h3_layout()}, 1400) is None
    assert node.exact_rows(("layout", 0, None), {}, 1400) is None


# --- the wrapper around the model's forward -----------------------------------------------------------------------

def executor(m):
    def forward(x, timestep, context, control=None, transformer_options={}, **kwargs):
        return transformer_options
    return types.SimpleNamespace(original=forward, class_obj=m)


@pytest.mark.parametrize("sigma, active", [(1.0, False), (0.8, True), (0.5, True), (0.2, True), (0.1, False)])
def test_only_steps_in_the_window_are_sparse(sigma, active):
    patch = node.SolAttn2Patch(0.8, 0.8, 0.2, set(), 1024, None)
    options = {"sigmas": torch.tensor([sigma], dtype=torch.float64), node.KEY: "of an earlier step"}
    expected = types.SimpleNamespace(patch=patch, rows=("front", 100, None)) if active else None
    patch.prepare(executor(model("Flux")), (None, None, CONTEXT), {"transformer_options": options})
    assert options[node.KEY] == expected
    options[node.KEY] = "of an earlier step"
    patch.prepare(executor(model("Flux")), (None, None, CONTEXT, None, options), {})
    assert options[node.KEY] == expected


@pytest.mark.parametrize("previous", [None, print])
def test_a_dense_step_runs_without_the_override(previous):
    patch = node.SolAttn2Patch(0.8, 0.8, 0.2, set(), 1024, previous)
    for sigma, expected in ((0.5, patch.override), (1.0, previous)):
        options = {"sigmas": torch.tensor([sigma]), "optimized_attention_override": patch.override}
        patch.prepare(executor(model("Flux")), (None, None, CONTEXT), {"transformer_options": options})
        assert options.get("optimized_attention_override") is expected
    options = {"sigmas": torch.tensor([1.0]), "optimized_attention_override": len}   # another patch on top of this one
    patch.prepare(executor(model("Flux")), (None, None, CONTEXT), {"transformer_options": options})
    assert options["optimized_attention_override"] is len


def test_text_that_a_patch_adds_is_exact_too():
    def add_text(args):
        return {**args, "txt": torch.cat([args["txt"], args["txt"]], 1)}
    patch, patches = make_patch(), {"post_input": [add_text]}
    options = {"patches": patches}
    patch.prepare(executor(model("Flux")), (None, None, CONTEXT), {"transformer_options": options})
    args = {"txt": CONTEXT, "img": None}
    for p in options["patches"]["post_input"]:
        args = p(args)
    assert options[node.KEY].rows == ("front", 200, None) and args["txt"].shape[1] == 200
    assert patches == {"post_input": [add_text]}     # the model's own list is as it was


# --- the node -----------------------------------------------------------------------------------------------------

class Patcher:
    def __init__(self, options=None, diffusion_model=None):
        self.diffusion_model = diffusion_model or model("Flux")
        self.model_options = {"transformer_options": dict(options or {})}
        self.wrappers = []

    def clone(self):
        other = Patcher(self.model_options["transformer_options"], self.diffusion_model)
        other.wrappers = list(self.wrappers)
        return other

    def get_model_object(self, name):
        return self.diffusion_model if name == "diffusion_model" else types.SimpleNamespace(percent_to_sigma=lambda p: 1.0 - p)

    def add_wrapper_with_key(self, kind, key, wrapper):
        self.wrappers.append(key)

    def remove_wrappers_with_key(self, kind, key):
        self.wrappers = [k for k in self.wrappers if k != key]


@pytest.fixture
def comfy_parts(monkeypatch):
    wrappers = types.SimpleNamespace(DIFFUSION_MODEL="diffusion_model")
    monkeypatch.setattr(sys.modules["comfy.patcher_extension"], "WrappersMP", wrappers, raising=False)
    monkeypatch.setattr(sys.modules["comfy.model_management"], "get_torch_device", lambda: torch.device("cpu"), raising=False)


def test_nothing_is_patched_where_the_kernel_cannot_run(comfy_parts, caplog):
    m, = node.RulZSolAttn2().patch(Patcher())
    assert m.model_options == {"transformer_options": {}} and not m.wrappers
    assert "not CUDA" in caplog.text


def test_nothing_is_patched_on_an_unknown_model(comfy_parts, monkeypatch, caplog):
    monkeypatch.setattr(kernel, "unsupported_reason", lambda device: pytest.fail("built the kernel for nothing"))
    m, = node.RulZSolAttn2().patch(Patcher(diffusion_model=model("SomethingNew")))
    assert m.model_options == {"transformer_options": {}} and not m.wrappers
    assert "SomethingNew is not a model this node knows" in caplog.text


def test_a_second_node_replaces_the_first(comfy_parts, monkeypatch):
    monkeypatch.setattr(kernel, "unsupported_reason", lambda device: None)

    def sage(func, *args, **kwargs):
        pass
    first, = node.RulZSolAttn2().patch(Patcher({"optimized_attention_override": sage}))
    second, = node.RulZSolAttn2().patch(first, sparsity=0.5)
    override = second.model_options["transformer_options"]["optimized_attention_override"]
    assert override.rulz_sol_attn2_previous == (sage,)
    assert second.wrappers == [node.KEY]


# --- the kernel's Python side -------------------------------------------------------------------------------------

@pytest.mark.parametrize("samples", [1 << 20, 1 << 15])
@pytest.mark.parametrize("density", [0.05, 0.2, 0.5, 0.95])
def test_threshold_keeps_the_asked_share(monkeypatch, samples, density):
    monkeypatch.setattr(kernel, "SAMPLES", samples)
    torch.manual_seed(0)
    heads, nq, nk, sink, skip = 6, 150, 300, 8, 4
    qc = torch.randn(heads, nq, 128) + torch.randn(heads, 1, 128)
    km = torch.randn(heads, nk, 128) * (1 + torch.rand(heads, nk, 1))
    scores = qc @ km.mT
    mean, std = scores.mean(-1), scores.std(-1, correction=0)
    beta = kernel.threshold(qc, km, mean, std, density, sink, skip)
    # the kernel's rule (route() in core.cu): above the threshold, or next to the query block's own position
    query, key = torch.arange(nq)[:, None] * 2, torch.arange(nk)[None]
    kept = (scores > (mean + beta * std)[..., None]) | ((key >= query - 1) & (key <= query + 2))
    assert kept[:, skip:, sink:].float().mean().item() == pytest.approx(density, abs=0.01)


def test_threshold_without_any_spread_is_finite():
    zero = torch.zeros(2, 20)
    assert torch.isfinite(kernel.threshold(torch.zeros(2, 20, 128), torch.zeros(2, 40, 128), zero, zero, 0.2, 0, 0))


def test_threshold_sample_covers_every_place_of_a_frame(monkeypatch):
    seen_rows = []
    bmm = torch.bmm
    monkeypatch.setattr(kernel.torch, "bmm", lambda a, b: seen_rows.append(a[..., 0].long()) or bmm(a, b))
    monkeypatch.setattr(kernel, "SAMPLES", 40 * 500 * 100 // 10)
    qc = torch.arange(500.0)[None, :, None].expand(40, 500, 128)      # 25 frames of 20 query blocks
    kernel.threshold(qc, torch.randn(40, 100, 128), torch.zeros(40, 500), torch.ones(40, 500), 0.2, 0, 0)
    assert len((seen_rows[0] % 20).unique()) == 20


def test_build_compiles_once_and_reports_the_error(monkeypatch, tmp_path):
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "with space"))
    monkeypatch.setattr(kernel, "find_nvcc", lambda: ("/cuda/nvcc", "nvcc 13"))
    built = []

    def run(command, **kwargs):
        built.append(command[-3])
        assert os.path.isfile(os.path.join(kwargs["cwd"], command[-3])) and os.path.isfile(os.path.join(kwargs["cwd"], "mma.cuh"))
        with open(os.path.join(kwargs["cwd"], command[-1]), "w") as f:
            f.write("library")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(kernel.subprocess, "run", run)
    paths = kernel.build()
    assert sorted(built) == ["core.cu", "dense_core.cu", "prep.cu"] and all(os.path.isfile(p) for p in paths.values())
    assert kernel.build() == paths and len(built) == 3

    os.remove(paths["core"])
    monkeypatch.setattr(kernel.subprocess, "run", lambda command, **kwargs: subprocess.CompletedProcess(
        command, 1, "In file x\ncore.cu:3: fatal error: nv/target", ""))
    with pytest.raises(RuntimeError, match="nv/target"):
        kernel.build()


def test_new_compile_flags_mean_a_new_build(monkeypatch, tmp_path):
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path))
    monkeypatch.setattr(kernel, "find_nvcc", lambda: ("/cuda/nvcc", "nvcc 13"))

    def run(command, **kwargs):
        open(os.path.join(kwargs["cwd"], command[-1]), "w").close()
        return subprocess.CompletedProcess(command, 0, "", "")
    monkeypatch.setattr(kernel.subprocess, "run", run)
    before, command = kernel.build(), kernel.build_command
    monkeypatch.setattr(kernel, "build_command", lambda *args: command(*args)[:1] + ["-G"] + command(*args)[1:])
    assert kernel.build()["core"] != before["core"]


def test_a_missing_compiler_is_named():
    text = "gcc: No such file or directory\nnvcc fatal   : Failed to preprocess host compiler properties."
    assert "g++" in kernel.short_reason(text)
    assert "nv/target" in kernel.short_reason("core.cu:3: fatal error: nv/target: No such file or directory")


def test_a_cache_folder_that_cannot_be_made_is_explained(monkeypatch, tmp_path):
    (tmp_path / "file").write_text("")
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "file"))
    monkeypatch.setattr(kernel, "find_nvcc", lambda: ("/cuda/nvcc", "nvcc 13"))
    with pytest.raises(RuntimeError, match="Set TORCH_EXTENSIONS_DIR"):
        kernel.build()


def test_an_old_nvcc_does_not_hide_a_new_one(monkeypatch):
    versions = {"/old/nvcc": "Cuda compilation tools, release 12.0, V12.0.1", "/pip/nvcc": "Cuda compilation tools, release 13.5, V13.5.2"}
    monkeypatch.setattr(kernel, "nvcc_candidates", lambda: list(versions))
    monkeypatch.setattr(kernel.subprocess, "run", lambda command, **kwargs: subprocess.CompletedProcess(command, 0, versions[command[0]], ""))
    assert kernel.find_nvcc() == ("/pip/nvcc", versions["/pip/nvcc"])
    del versions["/pip/nvcc"]
    with pytest.raises(RuntimeError, match="/old/nvcc is 12.0.*pip install"):
        kernel.find_nvcc()


def test_cuda_errors_that_have_a_meaning():
    kernel.check(0, "x")
    with pytest.raises(torch.cuda.OutOfMemoryError):
        kernel.check(2, "x")
    with pytest.raises(RuntimeError, match="driver"):
        kernel.check(35, "x")
    with pytest.raises(RuntimeError, match="x failed with CUDA error 9"):
        kernel.check(9, "x")


def test_a_missing_nvcc_is_explained_once(monkeypatch):
    monkeypatch.setattr(kernel, "_libs", None)
    monkeypatch.setattr(kernel, "_error", None)
    monkeypatch.setattr(kernel, "nvcc_candidates", lambda: [])
    assert kernel.load() is None and "pip install nvidia-cuda-nvcc" in kernel._error
    monkeypatch.setattr(kernel, "nvcc_candidates", lambda: pytest.fail("looked again"))
    assert kernel.load() is None
