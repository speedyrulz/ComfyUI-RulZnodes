"""oftlora_loader: the file is split by key prefix, the OFT half is added before the LoRA half, and zero
strengths skip work. ComfyUI's loader and patcher are replaced by recording stand-ins."""
import logging
import sys
import types

import pytest

import conftest  # noqa: F401  (stubs comfy, folder_paths, ...)
from conftest import load

# Stand-ins for the ComfyUI modules oftlora_loader imports beyond conftest's.
_lora = types.ModuleType("comfy.lora")
_lora.model_lora_keys_unet = lambda model, key_map: dict(key_map, **{"stem": "stem.weight"})
_lora.load_lora = lambda sd, key_map: {"patch:" + k: sd[k] for k in sd}
_convert = types.ModuleType("comfy.lora_convert")
_convert.convert_lora = lambda sd: sd
sys.modules["comfy.lora"] = _lora
sys.modules["comfy.lora_convert"] = _convert
sys.modules["comfy"].lora = _lora
sys.modules["comfy"].lora_convert = _convert

olm = load("oftlora_loader")


class FakeModel:
    """Records every add_patches call; clones share the same call list."""

    def __init__(self, calls=None, attachments=None):
        self.model = object()
        self.calls = [] if calls is None else calls
        self.attachments = {} if attachments is None else attachments
        self.cloned = False

    def clone(self):
        new = type(self)(self.calls, self.attachments)
        new.cloned = True
        return new

    def add_patches(self, patches, strength):
        self.calls.append((dict(patches), strength))
        return list(patches)

    def set_attachments(self, name, value):
        self.attachments[name] = value


@pytest.fixture
def node(monkeypatch):
    loads = []

    def fake_load(path, safe_load=False, return_metadata=False):
        loads.append(path)
        return dict(node.files[path]), {"rulztrainer_network": "oftlora"}

    node = olm.RulZOFTLoRALoader()
    node.files = {
        "a.safetensors": {
            "rz_oft.diffusion_model.x.oft_blocks": 1,
            "rz_oft.diffusion_model.x.alpha": 2,
            "rz_lora.diffusion_model.x.lora_down.weight": 3,
            "rz_lora.diffusion_model.x.lora_up.weight": 4,
        },
        "b.safetensors": {"rz_lora.diffusion_model.y.lora_A.weight": 5},
    }
    node.loads = loads
    monkeypatch.setattr(sys.modules["comfy.utils"], "load_torch_file", fake_load, raising=False)
    monkeypatch.setattr(sys.modules["folder_paths"], "get_full_path_or_raise", lambda kind, name: name, raising=False)
    return node


def test_split_strips_prefixes():
    oft, lora, stray = olm.split_oftlora({"rz_oft.a.oft_blocks": 1, "rz_lora.a.lora_up.weight": 2})
    assert oft == {"a.oft_blocks": 1} and lora == {"a.lora_up.weight": 2} and stray == []


def test_file_without_prefixes_is_refused():
    with pytest.raises(ValueError, match="normal LoRA loader"):
        olm.split_oftlora({"a.lora_up.weight": 1})


def test_stray_keys_warn_and_are_ignored(caplog):
    with caplog.at_level(logging.WARNING):
        oft, lora, stray = olm.split_oftlora({"rz_lora.a.lora_up.weight": 1, "x": 2, "y": 3})
    assert lora == {"a.lora_up.weight": 1} and oft == {} and stray == ["x", "y"]
    assert "2 key(s)" in caplog.text and "x, y" in caplog.text


def test_oft_is_added_before_lora_with_its_strengths(node):
    out, = node.load(FakeModel(), "a.safetensors", 0.5, 1.3)
    assert [s for _, s in out.calls] == [0.5, 1.3]
    assert set(out.calls[0][0]) == {"patch:diffusion_model.x.oft_blocks", "patch:diffusion_model.x.alpha"}
    assert set(out.calls[1][0]) == {
        "patch:diffusion_model.x.lora_down.weight", "patch:diffusion_model.x.lora_up.weight",
    }
    assert out.cloned
    assert out.attachments == {"lora_metadata": {"rulztrainer_network": "oftlora"}}


def test_zero_strength_skips_that_half(node):
    out, = node.load(FakeModel(), "a.safetensors", 1.0, 0)
    assert [s for _, s in out.calls] == [1.0]
    assert "oft_blocks" in next(iter(out.calls[0][0]))
    out, = node.load(FakeModel(), "a.safetensors", 0, -2.0)
    assert [s for _, s in out.calls] == [-2.0]
    assert "lora_down" in next(iter(out.calls[0][0]))


def test_both_zero_returns_model_without_loading(node):
    model = FakeModel()
    out, = node.load(model, "a.safetensors", 0, 0)
    assert out is model and node.loads == []


def test_file_with_only_a_lora_half(node, caplog):
    with caplog.at_level(logging.WARNING):
        out, = node.load(FakeModel(), "b.safetensors", 1.0, 1.0)
    assert [s for _, s in out.calls] == [1.0]
    assert "no OFT half" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING):  # its OFT strength at 0: nothing is missing, nothing to warn about
        node.load(FakeModel(), "b.safetensors", 0, 1.0)
    assert "no OFT half" not in caplog.text


def test_last_file_is_cached(node):
    node.load(FakeModel(), "a.safetensors", 1, 1)
    node.load(FakeModel(), "a.safetensors", 0.5, 1)
    assert node.loads == ["a.safetensors"]
    node.load(FakeModel(), "b.safetensors", 1, 1)
    node.load(FakeModel(), "a.safetensors", 1, 1)
    assert node.loads == ["a.safetensors", "b.safetensors", "a.safetensors"]


def test_half_that_patches_nothing_warns(node, monkeypatch, caplog):
    class NoMatch(FakeModel):
        def add_patches(self, patches, strength):
            super().add_patches(patches, strength)
            return []

    with caplog.at_level(logging.WARNING):
        node.load(NoMatch(), "a.safetensors", 1, 1)
    assert "OFT half patched no layer" in caplog.text and "LoRA half patched no layer" in caplog.text


def test_halves_on_different_layers_warn(node, caplog):
    class Odd(FakeModel):
        def add_patches(self, patches, strength):
            super().add_patches(patches, strength)
            return ["w1"] if len(self.calls) == 1 else ["w1", "w2"]

    with caplog.at_level(logging.WARNING):
        node.load(Odd(), "a.safetensors", 1, 1)
    assert "different layers" in caplog.text


def test_node_registration():
    assert olm.NODE_DISPLAY_NAME_MAPPINGS == {"RulZOFTLoRALoader": "RulZ OFT + LoRA Loader"}
    cls = olm.NODE_CLASS_MAPPINGS["RulZOFTLoRALoader"]
    required = cls.INPUT_TYPES()["required"]
    assert list(required) == ["model", "lora_name", "strength_oft", "strength_lora"]
    assert cls.CATEGORY == "RulZnodes" and cls.RETURN_TYPES == ("MODEL",)
