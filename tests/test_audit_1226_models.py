"""oftlora_loader: the OFT strength counts once and the rotation also works in half precision, with ComfyUI's own
adapter formula as a stand-in. ksampler_step: its switches do not make ComfyUI sample a finished image again."""
import importlib.util
import json
import logging
import os
import shutil
import subprocess
import sys
import types

import pytest
import torch

import conftest  # noqa: F401  (stubs comfy, folder_paths, ...)
from conftest import ROOT

KEY = "diffusion_model.x.weight"


# ---- OFT strength ----

class WeightAdapter:
    def __init__(self, loaded_keys, weights):
        self.loaded_keys = loaded_keys
        self.weights = weights


class LoRAAdapter(WeightAdapter):
    name = "lora"


class OFTAdapter(WeightAdapter):
    """What ComfyUI 0.50's OFTAdapter does to a weight, with its two multiplications by the strength."""

    name = "oft"
    second = True  # False: as if ComfyUI multiplied once

    def calculate_weight(self, weight, key, strength, strength_model, offset, function,
                         intermediate_dtype=torch.float32, original_weight=None):
        blocks, _rescale, alpha, _dora_scale = self.weights
        blocks = blocks.to(intermediate_dtype)
        block_num, block_size, _ = blocks.shape
        try:
            eye = torch.eye(block_size, dtype=blocks.dtype)
            q = blocks - blocks.transpose(1, 2)
            norm = torch.norm(q) + 1e-8
            if alpha and norm > alpha:
                q = q * alpha / norm
            r = ((eye + q) @ (eye - q).float().inverse()).to(weight)
            diff = torch.einsum(
                "k n m, k n ... -> k m ...", (r * strength) - strength * torch.eye(block_size, dtype=weight.dtype),
                weight.view(block_num, block_size, *weight.shape[1:]),
            ).view(weight.shape)
            weight += function(((strength if self.second else 1.0) * diff).type(weight.dtype))
        except Exception as e:
            logging.error("ERROR %s %s %s", self.name, key, e)
        return weight


class OnceOFTAdapter(OFTAdapter):
    second = False


def _load_module(monkeypatch, adapter_class):
    """A fresh oftlora_loader whose comfy.weight_adapter is the stand-in."""
    adapters = types.ModuleType("comfy.weight_adapter")
    adapters.OFTAdapter = adapter_class
    lora = types.ModuleType("comfy.lora")

    def load_lora(state_dict, key_map):
        if "x.oft_blocks" in state_dict:
            alpha = state_dict.get("x.alpha")
            weights = (state_dict["x.oft_blocks"], None, alpha, state_dict.get("x.dora_scale"))
            return {KEY: adapter_class({"x.oft_blocks"}, weights), "bias": ("diff", (torch.zeros(1),))}
        return {KEY: LoRAAdapter(set(state_dict), tuple(state_dict.values()))}

    lora.load_lora = load_lora
    convert = types.ModuleType("comfy.lora_convert")
    convert.convert_lora = lambda state_dict: state_dict
    for name, module in (("weight_adapter", adapters), ("lora", lora), ("lora_convert", convert)):
        monkeypatch.setitem(sys.modules, f"comfy.{name}", module)
        monkeypatch.setattr(sys.modules["comfy"], name, module, raising=False)
    spec = importlib.util.spec_from_file_location("oftlora_loader_1226", os.path.join(ROOT, "oftlora_loader.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _blocks():
    return torch.randn(2, 4, 4, generator=torch.Generator().manual_seed(1)) * 0.2


def _weight(*rest):
    return torch.randn(8, *(rest or (6,)), generator=torch.Generator().manual_seed(2))


def _change(blocks, weight, alpha=0.0):
    """(R - I)^T W, worked out on its own from the formula in the docs."""
    q = blocks - blocks.transpose(1, 2)
    if alpha and q.norm() > alpha:
        q = q * alpha / q.norm()
    eye = torch.eye(4)
    r = (eye + q) @ torch.linalg.inv(eye - q)
    parts = [(r[i] - eye).T @ weight[4 * i:4 * i + 4].flatten(1) for i in range(2)]
    return torch.cat(parts).view(weight.shape)


def _apply(patch, weight, strength, function=lambda a: a, dtype=torch.float32):
    # comfy.lora.calculate_weight's own call, and the copy comfy.lora makes for offloaded weights
    patch = type(patch)(patch.loaded_keys, tuple(patch.weights))
    return patch.calculate_weight(weight.clone(), KEY, strength, 1.0, None, function, dtype, None)


@pytest.mark.parametrize("adapter_class", [OFTAdapter, OnceOFTAdapter])
@pytest.mark.parametrize("strength", [0.5, 0.25, 2.0, -1.0, -0.5, 1.0, 0.0])
def test_oft_strength_is_applied_once(monkeypatch, adapter_class, strength):
    module = _load_module(monkeypatch, adapter_class)
    blocks, weight = _blocks(), _weight()
    patch = module._load_part({"x.oft_blocks": blocks}, {})[KEY]
    assert isinstance(patch, adapter_class) and patch.name == "oft"
    torch.testing.assert_close(_apply(patch, weight, strength), weight + strength * _change(blocks, weight))


@pytest.mark.parametrize("strength", [0.0, 1.0])
def test_oft_at_strength_0_and_1_is_exactly_comfyuis_result(monkeypatch, strength):
    module = _load_module(monkeypatch, OFTAdapter)
    blocks, weight = _blocks(), _weight()
    patch = module._load_part({"x.oft_blocks": blocks, "x.alpha": 0.3}, {})[KEY]
    stock = OFTAdapter(set(), (blocks, None, 0.3, None))
    assert torch.equal(_apply(patch, weight, strength), _apply(stock, weight, strength))


def test_oft_strength_for_conv_weights_the_rotation_limit_and_a_slice(monkeypatch):
    module = _load_module(monkeypatch, OFTAdapter)
    blocks, weight = _blocks(), _weight(3, 2, 2)
    patch = module._load_part({"x.oft_blocks": blocks, "x.alpha": 0.5}, {})[KEY]
    wanted = weight + 0.5 * _change(blocks, weight, alpha=0.5)
    torch.testing.assert_close(_apply(patch, weight, 0.5), wanted)
    # the function a patch may carry still sees the whole, scaled change
    seen = []
    _apply(patch, weight, 0.5, function=lambda a: seen.append(a) or a)
    torch.testing.assert_close(seen[0], wanted - weight)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_oft_is_applied_when_comfyui_patches_in_half_precision(monkeypatch, caplog, dtype):
    module = _load_module(monkeypatch, OFTAdapter)
    blocks, weight = _blocks(), _weight()
    patch = module._load_part({"x.oft_blocks": blocks}, {})[KEY]
    out = _apply(patch, weight.to(dtype), 0.5, dtype=dtype)  # as with Dynamic VRAM or offloaded layers
    assert caplog.text == "" and out.dtype == dtype
    torch.testing.assert_close(out.float(), weight + 0.5 * _change(blocks, weight), atol=0.02, rtol=0)
    assert (out.float() - weight).norm() > 0.4 * _change(blocks, weight).norm()


def test_oft_with_dora_scales_is_left_to_comfyui(monkeypatch):
    module = _load_module(monkeypatch, OFTAdapter)
    blocks, weight = _blocks(), _weight()
    patch = module._load_part({"x.oft_blocks": blocks, "x.dora_scale": torch.ones(8, 1)}, {})[KEY]
    stock = OFTAdapter(set(), (blocks, None, None, torch.ones(8, 1)))
    assert torch.equal(_apply(patch, weight, 0.5), _apply(stock, weight, 0.5))


def test_only_oft_adapters_are_replaced(monkeypatch):
    module = _load_module(monkeypatch, OFTAdapter)
    patches = module._load_part({"x.oft_blocks": _blocks()}, {})
    assert patches["bias"][0] == "diff"
    assert type(module._load_part({"x.lora_up.weight": 1}, {})[KEY]) is LoRAAdapter


# ---- KSampler Step ----

SCRIPT = r"""
let ext;
globalThis.app = { registerExtension: (e) => (ext = e), graph: { setDirtyCanvas() {} } };
await import("./ksampler_step.mjs");
class Node {}
await ext.beforeRegisterNodeDef(Node, { name: "RulZKSamplerStep" });
const n = new Node();
n.mode = 0;
n.widgets = [
  { name: "sampler_name", value: "a", options: { values: ["a", "b", "c"] } },
  { name: "sampler_after_run", value: "increment", options: {} },
  { name: "scheduler", value: "x", options: { values: ["x", "y"] } },
  { name: "scheduler_after_run", value: "fixed", options: {} },
];
n.onNodeCreated();
// What ComfyUI's page sends for a widget, and what it saves in the workflow.
const sent = async () => {
  const out = [];
  for (const [i, w] of n.widgets.entries()) out.push(w.serializeValue ? await w.serializeValue(n, i) : w.value);
  return out;
};
const out = { first: await sent(), saved: n.widgets.map((w) => w.value) };
n.widgets.forEach((w) => w.afterQueued?.({}));
out.second = await sent();
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_the_switches_are_sent_as_fixed_and_saved_as_set(tmp_path):
    with open(os.path.join(ROOT, "web", "ksampler_step.js"), encoding="utf-8") as f:
        source = f.read()
    source = source.replace('import { app } from "../../scripts/app.js";', "const app = globalThis.app;")
    (tmp_path / "ksampler_step.mjs").write_text(source, encoding="utf-8")
    (tmp_path / "run.mjs").write_text(SCRIPT, encoding="utf-8")
    done = subprocess.run(["node", "run.mjs"], cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == {
        "first": ["a", "fixed", "x", "fixed"],
        "saved": ["a", "increment", "x", "fixed"],
        "second": ["b", "fixed", "x", "fixed"],
    }
