"""qwen_sparse_attention and sparse_sage: every attention call of a block keeps its own block list, several target
images are counted, a missing SageAttention leaves the model alone, and kernel trouble ends in dense attention with
one clear message. The CUDA kernel, SageAttention and PyTorch's extension builder are stand-ins."""
import logging
import os
import sys
import types

import pytest
import torch

import conftest  # noqa: F401  (stubs comfy, folder_paths, ...)

# stand-in for the part of ComfyUI this module imports beyond conftest's
sys.modules.setdefault("comfy.patcher_extension", types.ModuleType("comfy.patcher_extension"))

from conftest import load  # noqa: E402

qsa = load("qwen_sparse_attention")
sparse_sage = load("sparse_sage")

HEADS, DIM = 2, 64
SIGMAS = torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0])


def dense(q, k, v, heads, mask=None, **kwargs):
    return "dense"


@pytest.fixture
def kernel(monkeypatch):
    """The sparse path on the CPU; every estimate gets a number, and the kernel notes which list it was given."""
    calls = types.SimpleNamespace(estimates=0, lists=[], error=None)

    def predict(q, k, tau, text_blocks):
        calls.estimates += 1
        return torch.zeros(1, 1, 1, 8)

    def sparse_sageattn(q, k, v, lut, count):
        calls.lists.append(lut)
        if calls.error is not None:
            raise calls.error
        return torch.zeros_like(q)

    monkeypatch.setattr(qsa, "unsupported_reason", lambda device: None)
    monkeypatch.setattr(qsa, "predict", predict)
    monkeypatch.setattr(qsa, "mask_to_lut", lambda m: (calls.estimates, "count"))
    monkeypatch.setattr(qsa, "sparse_sageattn", sparse_sageattn)
    return calls


def forward(patch, step, body, targets=None):
    """One forward pass of a model with a 16x8 latent, 10 text tokens and no reference."""
    x = torch.zeros((1, 64, 16, 8) if targets is None else (1, 64, targets, 16, 8))
    options = {"sigmas": SIGMAS[step:step + 1], "sample_sigmas": SIGMAS}
    return patch.forward(lambda *args: body(), (x, None, torch.zeros(1, 10, 16), [], [], options), {})


def attend(patch, layer, targets=1):
    nq = 16 * 8 * targets
    q = torch.zeros(1, nq, HEADS * DIM, dtype=torch.bfloat16)
    k = torch.zeros(1, nq + 10, HEADS * DIM, dtype=torch.bfloat16)
    return patch.attention(dense, q, k, k, HEADS, None, {"transformer_options": {"block_index": layer}})


# ---- block lists ----

def test_a_second_block_under_the_same_index_gets_its_own_list(kernel):
    # Fun Control: after base blocks 0 and 2 a control block attends with the same index and token counts
    patch = qsa.SparsePatch(0.99, set(), None)
    order = (0, 0, 1, 2, 2)
    for step in range(4):
        forward(patch, step, lambda: [attend(patch, layer) for layer in order])
    assert kernel.estimates == 5
    assert kernel.lists == [1, 2, 3, 4, 5] * 3  # the same list for the same block on every step


def test_a_plain_model_still_estimates_each_block_once(kernel):
    patch = qsa.SparsePatch(0.99, {0}, None)
    for step in range(4):
        forward(patch, step, lambda: [attend(patch, layer) for layer in (0, 1, 2)])
    assert kernel.estimates == 2 and kernel.lists == [1, 2] * 3


def test_layout_counts_every_target_image():
    context = torch.zeros(1, 70, 16)
    ref = torch.zeros(1, 64, 4, 4)
    assert qsa.sequence_layout(torch.zeros(1, 64, 16, 8), context, [ref], [20]) == (128, 128 + 70 + 16, [0, 1])
    assert qsa.sequence_layout(torch.zeros(1, 64, 3, 16, 8), context, [ref], [20]) == (384, 384 + 70 + 16, [0, 1])


def test_two_targets_go_sparse(kernel):
    patch = qsa.SparsePatch(0.99, set(), None)
    for step in range(2):
        forward(patch, step, lambda: attend(patch, 1, targets=2), targets=2)
    assert kernel.lists == [1]


# ---- trouble in the sparse path ----

def test_a_kernel_error_falls_back_to_dense_with_one_warning(kernel, caplog):
    kernel.error = TypeError("per_warp_int8() got an unexpected keyword argument 'BLKQ'")
    patch = qsa.SparsePatch(0.99, set(), None)
    outs = []
    with caplog.at_level(logging.INFO):
        for step in range(4):
            forward(patch, step, lambda: outs.extend(attend(patch, layer) for layer in (0, 1)))
    assert outs == ["dense"] * 8
    assert len(kernel.lists) == 1  # not tried again
    assert len(caplog.records) == 1
    assert "SageAttention 2.1 or newer" in caplog.text and "BLKQ" in caplog.text


def test_out_of_memory_in_the_sparse_path_still_raises(kernel):
    kernel.error = qsa._OOM_ERROR("CUDA out of memory")
    patch = qsa.SparsePatch(0.99, set(), None)
    with pytest.raises(qsa._OOM_ERROR):
        forward(patch, 1, lambda: attend(patch, 0))
    kernel.error = None
    assert isinstance(forward(patch, 2, lambda: attend(patch, 0)), torch.Tensor)  # sparse is not given up


# ---- dense Sage and the node ----

@pytest.mark.parametrize("flag, expected", [({}, "sage"), ({"low_precision_attention": True}, "sage"),
                                            ({"low_precision_attention": False}, "dense")])
def test_dense_sage_respects_a_request_for_full_precision(monkeypatch, flag, expected):
    monkeypatch.setattr(qsa, "sageattn", object())
    monkeypatch.setattr(qsa, "sage_dense", lambda *args, **kwargs: "sage")
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    q = torch.zeros(1, 128, HEADS * DIM, dtype=torch.bfloat16)
    assert qsa.SparsePatch(0.99, set(), None).attention(dense, q, q, q, HEADS, None, dict(flag)) == expected


class FakeModel:
    def __init__(self, options=None):
        self.model_options = {"transformer_options": dict(options or {})}

    def clone(self):
        return FakeModel(self.model_options["transformer_options"])

    def get_model_object(self, name):
        return object()


@pytest.mark.parametrize("options", [{}, {"optimized_attention_override": "from another node"}])
def test_without_sageattention_the_attention_hook_is_left_alone(monkeypatch, caplog, options):
    monkeypatch.setattr(qsa, "sageattn", None)
    monkeypatch.setattr(qsa, "unsupported_reason", lambda device: "SageAttention 2 is not installed")
    model = FakeModel(options)
    with caplog.at_level(logging.WARNING):
        out, = qsa.QwenSparseSageAttention().patch(model)
    assert out is not model and out.model_options == {"transformer_options": options}
    assert "running dense, SageAttention 2 is not installed" in caplog.text


def test_with_sageattention_another_model_still_gets_dense_sage(monkeypatch):
    monkeypatch.setattr(qsa, "sageattn", object())
    out, = qsa.QwenSparseSageAttention().patch(FakeModel())
    assert callable(out.model_options["transformer_options"]["optimized_attention_override"])


# ---- building the kernel ----

BUILD_ERROR = "\n".join(
    ["Error building extension 'rulz_sparse_sage_sm89': [1/2] /usr/bin/nvcc -O3 -Werror -c sparse_attn.cu", "FAILED: x.o"]
    + ["/usr/include/type_traits(3482): error: the host compiler is not supported"] * 400
)


@pytest.fixture
def builder(monkeypatch):
    """torch.utils.cpp_extension of an older PyTorch (one that has FileBaton), whose load() fails with `error`."""
    module = types.ModuleType("torch.utils.cpp_extension")
    module.error = RuntimeError(BUILD_ERROR)
    module.loads = []

    def load_extension(**kwargs):
        module.loads.append(kwargs["name"])
        if module.error is not None:
            raise module.error
        return "extension"

    module.load = load_extension
    module.FileBaton = object
    module._get_build_directory = lambda name, verbose: "/nowhere"
    monkeypatch.setitem(sys.modules, "torch.utils.cpp_extension", module)
    monkeypatch.setattr(torch.utils, "cpp_extension", module, raising=False)
    monkeypatch.setattr(sparse_sage, "SAGE_ERROR", None)
    monkeypatch.setattr(sparse_sage, "_ext", None)
    monkeypatch.setattr(sparse_sage, "_ext_error", None)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (8, 9))
    return module


def test_a_failed_build_is_logged_once_and_the_reason_is_short(builder, caplog):
    with caplog.at_level(logging.INFO):
        reason = sparse_sage.unsupported_reason(torch.device("cuda", 0))
    assert reason == (
        "the sparse kernel could not be built (/usr/include/type_traits(3482): error: the host compiler is not supported)"
    )
    assert caplog.text.count(BUILD_ERROR) == 1
    caplog.clear()
    with caplog.at_level(logging.INFO):  # the node runs again
        assert sparse_sage.unsupported_reason(torch.device("cuda", 0)) == reason
    assert caplog.text == "" and len(builder.loads) == 1


@pytest.mark.parametrize("text, expected", [
    ("Ninja is required to load C++ extensions (pip install ninja to get it)",
     "Ninja is required to load C++ extensions (pip install ninja to get it)"),
    ("Error building extension 'x': [1/2] nvcc\nnvcc fatal   : Unsupported gpu architecture 'compute_120a'",
     "nvcc fatal   : Unsupported gpu architecture 'compute_120a'"),
    ("Error building extension 'x': " + "a" * 500 + "\nstopped", "Error building extension 'x': " + "a" * 170 + "..."),
    ("", "no reason given"),
])
def test_short_reason(builder, text, expected):
    builder.error = RuntimeError(text)
    assert sparse_sage.unsupported_reason(torch.device("cuda", 0)) == f"the sparse kernel could not be built ({expected})"


@pytest.mark.parametrize("old_torch, lock, warned", [(True, True, True), (True, False, False), (False, True, False)])
def test_a_leftover_lock_file_is_named(builder, monkeypatch, tmp_path, caplog, old_torch, lock, warned):
    builder.error = None
    monkeypatch.setattr(builder, "_get_build_directory", lambda name, verbose: str(tmp_path))
    if not old_torch:
        monkeypatch.delattr(builder, "FileBaton")
    if lock:
        (tmp_path / "lock").write_text("")
    with caplog.at_level(logging.WARNING):
        assert sparse_sage.unsupported_reason(torch.device("cuda", 0)) is None
    assert (os.path.join(str(tmp_path), "lock") in caplog.text and "delete that file" in caplog.text) is warned
    assert len(caplog.records) == int(warned)


def test_the_lock_hint_is_only_a_hint(builder, monkeypatch, caplog):
    builder.error = None
    monkeypatch.delattr(builder, "_get_build_directory")  # private in PyTorch: it may go
    with caplog.at_level(logging.WARNING):
        assert sparse_sage.unsupported_reason(torch.device("cuda", 0)) is None
    assert caplog.text == ""
