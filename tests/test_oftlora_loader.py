"""oftlora_loader: the file is split by key prefix, the parts are added in the order OFT, LoRA, LoKr, and zero
strengths skip work. ComfyUI's loader and patcher are replaced by recording stand-ins."""
import logging
import os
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
        return ["w1"]  # the same one layer for every part

    def set_attachments(self, name, value):
        self.attachments[name] = value


class SameLayersModel(FakeModel):
    """Every add_patches call reports the same two layers as patched."""

    def add_patches(self, patches, strength):
        super().add_patches(patches, strength)
        return ["w1", "w2"]


def _layout2(*parts):
    keys = {
        "oft": {"rz2_oft.diffusion_model.x.oft_blocks": 1, "rz2_oft.diffusion_model.x.alpha": 2},
        "lora": {
            "rz2_lora.diffusion_model.x.lora_down.weight": 3,
            "rz2_lora.diffusion_model.x.lora_up.weight": 4,
        },
        "lokr": {
            "rz2_lokr.diffusion_model.x.lokr_w1": 5,
            "rz2_lokr.diffusion_model.x.lokr_w2": 6,
            "rz2_lokr.diffusion_model.x.alpha": 7,
        },
    }
    sd = {}
    for part in parts:
        sd.update(keys[part])
    return sd


@pytest.fixture
def node(monkeypatch):
    loads = []

    def fake_load(path, safe_load=False, return_metadata=False):
        loads.append(path)
        return dict(node.files[path]), node.meta.get(path, {"rulztrainer_network": "oftlora"})

    node = olm.RulZOFTLoRALoader()
    node.files = {
        "a.safetensors": {
            "rz_oft.diffusion_model.x.oft_blocks": 1,
            "rz_oft.diffusion_model.x.alpha": 2,
            "rz_lora.diffusion_model.x.lora_down.weight": 3,
            "rz_lora.diffusion_model.x.lora_up.weight": 4,
        },
        "b.safetensors": {"rz_lora.diffusion_model.y.lora_A.weight": 5},
        "oftlokr.safetensors": _layout2("oft", "lokr"),
        "loralokr.safetensors": _layout2("lora", "lokr"),
        "oftloralokr.safetensors": _layout2("oft", "lora", "lokr"),
    }
    node.meta = {
        "oftlokr.safetensors": {"rulztrainer_network": "oftlokr", "rulztrainer_oftlora_layout": "2"},
        "loralokr.safetensors": {"rulztrainer_network": "loralokr", "rulztrainer_oftlora_layout": "2"},
        "oftloralokr.safetensors": {"rulztrainer_network": "oftloralokr", "rulztrainer_oftlora_layout": "2"},
    }
    node.loads = loads
    monkeypatch.setattr(sys.modules["comfy.utils"], "load_torch_file", fake_load, raising=False)
    monkeypatch.setattr(sys.modules["folder_paths"], "get_full_path_or_raise", lambda kind, name: name, raising=False)
    return node


def _marker(call):
    return next(iter(call[0]))


# ---- reading a file ----

def test_split_strips_prefixes_layout1():
    layout, parts, stray = olm.split_combined({"rz_oft.a.oft_blocks": 1, "rz_lora.a.lora_up.weight": 2})
    assert layout == "1" and stray == []
    assert parts == {"oft": {"a.oft_blocks": 1}, "lora": {"a.lora_up.weight": 2}}


def test_split_strips_prefixes_layout2():
    layout, parts, _ = olm.split_combined(_layout2("oft", "lora", "lokr"))
    assert layout == "2" and list(parts) == ["oft", "lora", "lokr"]
    assert parts["lokr"] == {"diffusion_model.x.lokr_w1": 5, "diffusion_model.x.lokr_w2": 6, "diffusion_model.x.alpha": 7}


def test_file_without_prefixes_is_refused():
    with pytest.raises(ValueError, match="normal LoRA loader"):
        olm.split_combined({"a.lora_up.weight": 1})


def test_layout1_stray_keys_warn_and_are_ignored(caplog):
    with caplog.at_level(logging.WARNING):
        layout, parts, stray = olm.split_combined({"rz_lora.a.lora_up.weight": 1, "x": 2, "y": 3})
    assert layout == "1" and parts == {"lora": {"a.lora_up.weight": 1}} and stray == ["x", "y"]
    assert "2 key(s)" in caplog.text and "x, y" in caplog.text


def test_unknown_prefix_is_refused():
    for key in ("rz3_oft.a.w", "rz2_xyz.a.w", "rz_lokr.a.w", "rz_foo.a.w"):
        with pytest.raises(ValueError, match="newer RulZ AI Trainer.*update ComfyUI-RulZnodes"):
            olm.split_combined({"rz2_oft.a.oft_blocks": 1, "rz2_lokr.a.lokr_w1": 1, key: 2})


def test_mixed_families_are_refused():
    with pytest.raises(ValueError, match="mixes"):
        olm.split_combined({"rz_oft.a.oft_blocks": 1, "rz2_lokr.a.lokr_w1": 2})


@pytest.mark.parametrize("value", ["3", "0", "", "x"])
def test_bad_metadata_layout_is_refused(value):
    with pytest.raises(ValueError, match="layout"):
        olm.split_combined({"rz_oft.a.oft_blocks": 1}, {"rulztrainer_oftlora_layout": value})


def test_good_metadata_layout_is_accepted():
    olm.split_combined({"rz_oft.a.oft_blocks": 1}, {"rulztrainer_oftlora_layout": "1"})
    olm.split_combined(_layout2("oft", "lokr"), {"rulztrainer_oftlora_layout": "2"})


def test_layout2_key_without_prefix_is_refused():
    sd = _layout2("oft", "lokr")
    sd["diffusion_model.z.weight"] = 9
    with pytest.raises(ValueError, match="no 'rz2_' prefix"):
        olm.split_combined(sd)


@pytest.mark.parametrize("parts", [("oft",), ("lora",), ("lokr",), ("oft", "lora")])
def test_layout2_wrong_part_set_is_refused(parts):
    with pytest.raises(ValueError, match="layout-2 file must hold"):
        olm.split_combined(_layout2(*parts))


def test_layout2_metadata_network_mismatch_warns_and_the_keys_decide(caplog):
    with caplog.at_level(logging.WARNING):
        layout, parts, _ = olm.split_combined(_layout2("lora", "lokr"), {"rulztrainer_network": "oftlokr"})
    assert layout == "2" and list(parts) == ["lora", "lokr"]
    assert "metadata says network type 'oftlokr'" in caplog.text and "keys decide" in caplog.text
    assert "applying LoRA + LoKr" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING):  # a matching name or one not in the table: no warning
        olm.split_combined(_layout2("lora", "lokr"), {"rulztrainer_network": "loralokr"})
    assert caplog.text == ""
    olm.split_combined(_layout2("lora", "lokr"), {"rulztrainer_network": "something_else"})
    olm.split_combined(_layout2("lora", "lokr"), {})


def test_layout2_layer_missing_a_part_is_refused():
    sd = _layout2("oft", "lokr")
    sd["rz2_oft.diffusion_model.y.oft_blocks"] = 1  # layer y has OFT but no LoKr keys
    with pytest.raises(ValueError, match=r"layer 'diffusion_model\.y' has no LoKr keys \(1 of 2 layers differ\)"):
        olm.split_combined(sd)
    sd = _layout2("oft", "lora", "lokr")
    sd["rz2_lora.diffusion_model.y.lora_up.weight"] = 1  # LoRA covers x and y, OFT and LoKr only x
    sd["rz2_oft.diffusion_model.y.oft_blocks"] = 1
    sd["rz2_lokr.diffusion_model.y.lokr_w1"] = 1
    del sd["rz2_lora.diffusion_model.y.lora_up.weight"]
    sd["rz2_lora.diffusion_model.z.lora_up.weight"] = 1  # LoRA has z, the others do not: OFT lacks z
    with pytest.raises(ValueError, match=r"layer 'diffusion_model\.(y|z)' has no \w+ keys"):
        olm.split_combined(sd)
    # all suffix kinds are known: folded LoRA names and the OFT alpha cap
    sd = _layout2("oft", "lokr")
    sd.update({"rz2_lora.diffusion_model.x.lora_A.weight": 1, "rz2_lora.diffusion_model.x.lora_B.weight": 2})
    olm.split_combined(sd)


def test_layout2_unknown_tensor_suffix_is_refused():
    sd = _layout2("oft", "lokr")
    sd["rz2_lokr.diffusion_model.x.lokr_t2"] = 1
    with pytest.raises(ValueError, match="Unknown tensor.*lokr_t2.*newer RulZ AI Trainer"):
        olm.split_combined(sd)


def test_layout1_layer_mismatch_is_not_refused_at_read_time():
    sd = {"rz_oft.a.oft_blocks": 1, "rz_lora.b.lora_up.weight": 2, "rz_lora.b.weird": 3}
    layout, parts, _ = olm.split_combined(sd)
    assert layout == "1" and set(parts) == {"oft", "lora"}


# ---- layout 1, as in 1.17.0 ----

def test_oft_is_added_before_lora_with_its_strengths(node):
    out, = node.load(FakeModel(), "a.safetensors", 0.5, 1.3)
    assert [s for _, s in out.calls] == [0.5, 1.3]
    assert set(out.calls[0][0]) == {"patch:diffusion_model.x.oft_blocks", "patch:diffusion_model.x.alpha"}
    assert set(out.calls[1][0]) == {
        "patch:diffusion_model.x.lora_down.weight", "patch:diffusion_model.x.lora_up.weight",
    }
    assert out.cloned
    assert out.attachments == {"lora_metadata": {"rulztrainer_network": "oftlora"}}


def test_layout1_file_ignores_strength_lokr(node):
    out, = node.load(FakeModel(), "a.safetensors", 0.5, 1.3, 9.0)
    assert [s for _, s in out.calls] == [0.5, 1.3]
    model = FakeModel()
    out, = node.load(model, "a.safetensors", 0, 0, 9.0)  # only an absent part has a strength: nothing applied
    assert out is model and out.calls == []


def test_load_runs_without_strength_lokr_and_it_is_optional(node):
    cls = olm.NODE_CLASS_MAPPINGS["RulZOFTLoRALoader"]
    types_ = cls.INPUT_TYPES()
    assert "strength_lokr" in types_["optional"] and "strength_lokr" not in types_["required"]
    spec = types_["optional"]["strength_lokr"]
    assert spec[0] == "FLOAT" and spec[1]["default"] == 1.0
    assert {k: v for k, v in spec[1].items() if k != "tooltip"} == {
        k: v for k, v in types_["required"]["strength_oft"][1].items() if k != "tooltip"
    }
    out, = node.load(FakeModel(), "a.safetensors", 1.0, 1.0)  # a 1.17.0 call
    assert [s for _, s in out.calls] == [1.0, 1.0]
    out, = node.load(model=FakeModel(), lora_name="oftloralokr.safetensors", strength_oft=1, strength_lora=1)
    assert [s for _, s in out.calls] == [1, 1, 1.0]  # LoKr at its default of 1.0


def test_zero_strength_skips_that_part(node):
    out, = node.load(FakeModel(), "a.safetensors", 1.0, 0)
    assert [s for _, s in out.calls] == [1.0]
    assert "oft_blocks" in _marker(out.calls[0])
    out, = node.load(FakeModel(), "a.safetensors", 0, -2.0)
    assert [s for _, s in out.calls] == [-2.0]
    assert "lora_down" in _marker(out.calls[0])


def test_all_zero_returns_model_without_loading(node):
    model = FakeModel()
    out, = node.load(model, "a.safetensors", 0, 0, 0)
    assert out is model and node.loads == []
    out, = node.load(model, "oftloralokr.safetensors", 0, 0, 0)
    assert out is model and node.loads == []
    out, = node.load(model, "oftloralokr.safetensors", 0, 0, 0.0)
    assert out is model and node.loads == []


def test_1_17_0_style_call_with_both_zero_does_not_read_the_file(node):
    model = FakeModel()
    out, = node.load(model, "missing.safetensors", 0, 0)
    assert out is model and node.loads == []
    out, = node.load(model, "missing.safetensors", 0, 0, None)
    assert out is model and node.loads == []
    out, = node.load(model, "missing.safetensors", 0.0, 0.0, 0.0)
    assert out is model and node.loads == []


def test_no_part_applied_returns_the_input_model_itself(node):
    model = FakeModel()
    out, = node.load(model, "a.safetensors", 0, 0, 1.0)  # layout 1 has no LoKr part
    assert out is model and model.calls == [] and not model.cloned and node.loads == ["a.safetensors"]
    out, = node.load(model, "loralokr.safetensors", 1.0, 0, 0)  # the only strength set is for an absent part
    assert out is model and model.calls == []
    out, = node.load(model, "oftlokr.safetensors", 0, 1.0, 0)
    assert out is model and model.calls == []


def test_strength_lokr_none_counts_as_one(node):
    out, = node.load(FakeModel(), "oftloralokr.safetensors", 0.5, 0.5)
    assert [s for _, s in out.calls] == [0.5, 0.5, 1.0]
    out, = node.load(FakeModel(), "oftloralokr.safetensors", 0, 0, None)
    assert out.calls == []


def test_file_with_only_a_lora_half(node, caplog):
    with caplog.at_level(logging.WARNING):
        out, = node.load(FakeModel(), "b.safetensors", 1.0, 1.0)
    assert [s for _, s in out.calls] == [1.0]
    assert "no OFT part" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING):  # its OFT strength at 0: nothing is missing, nothing to warn about
        node.load(FakeModel(), "b.safetensors", 0, 1.0)
    assert "no OFT part" not in caplog.text


def test_layout1_file_with_only_oft_warns_about_lora(node, caplog):
    node.files["c.safetensors"] = {"rz_oft.diffusion_model.x.oft_blocks": 1}
    with caplog.at_level(logging.WARNING):
        out, = node.load(FakeModel(), "c.safetensors", 1.0, 1.0)
    assert [s for _, s in out.calls] == [1.0]
    assert "no LoRA part" in caplog.text and "no LoKr part" not in caplog.text


# ---- layout 2 ----

THREE = (1.0, 0.5, 0.25)


def test_oftloralokr_adds_oft_lora_lokr_in_order_with_their_strengths(node):
    out, = node.load(FakeModel(), "oftloralokr.safetensors", *THREE)
    assert [s for _, s in out.calls] == [1.0, 0.5, 0.25]
    assert "oft_blocks" in _marker(out.calls[0])
    assert "lora_down" in _marker(out.calls[1])
    assert "lokr_w1" in _marker(out.calls[2])
    assert set(out.calls[2][0]) == {
        "patch:diffusion_model.x.lokr_w1", "patch:diffusion_model.x.lokr_w2", "patch:diffusion_model.x.alpha",
    }
    assert out.cloned
    assert out.attachments == {"lora_metadata": node.meta["oftloralokr.safetensors"]}


def test_oftlokr_adds_oft_then_lokr_and_ignores_the_lora_strength(node):
    out, = node.load(FakeModel(), "oftlokr.safetensors", *THREE)
    assert [s for _, s in out.calls] == [1.0, 0.25]
    assert "oft_blocks" in _marker(out.calls[0]) and "lokr_w1" in _marker(out.calls[1])


def test_loralokr_adds_lora_then_lokr_and_ignores_the_oft_strength(node):
    out, = node.load(FakeModel(), "loralokr.safetensors", *THREE)
    assert [s for _, s in out.calls] == [0.5, 0.25]
    assert "lora_down" in _marker(out.calls[0]) and "lokr_w1" in _marker(out.calls[1])


@pytest.mark.parametrize("name", ["oftlokr.safetensors", "loralokr.safetensors", "oftloralokr.safetensors"])
def test_absent_part_with_a_strength_is_silent(node, name, caplog):
    with caplog.at_level(logging.WARNING):
        node.load(SameLayersModel(), name, *THREE)
    assert caplog.text == ""


def test_layout2_zero_strengths_skip_parts(node):
    out, = node.load(FakeModel(), "oftloralokr.safetensors", 0, 0.5, 0.25)
    assert [s for _, s in out.calls] == [0.5, 0.25]
    out, = node.load(FakeModel(), "oftloralokr.safetensors", 1.0, 0, 0.25)
    assert [s for _, s in out.calls] == [1.0, 0.25]
    out, = node.load(FakeModel(), "oftloralokr.safetensors", 1.0, 0.5, 0)
    assert [s for _, s in out.calls] == [1.0, 0.5]
    out, = node.load(FakeModel(), "oftloralokr.safetensors", 0, 0, 0.7)
    assert [s for _, s in out.calls] == [0.7] and "lokr_w1" in _marker(out.calls[0])
    out, = node.load(FakeModel(), "oftloralokr.safetensors", 0, 0, -0.7)
    assert [s for _, s in out.calls] == [-0.7]


def test_layout2_with_all_parts_at_zero_strength_but_one_the_file_lacks(node):
    # only the LoKr strength is non-zero but the file has no LoKr part: nothing is patched
    node.files["x.safetensors"] = {}
    out, = node.load(FakeModel(), "oftlokr.safetensors", 0, 0, 0.3)
    assert [s for _, s in out.calls] == [0.3]
    out, = node.load(FakeModel(), "loralokr.safetensors", 0.7, 0, 0)
    assert out.calls == []


def test_load_refuses_bad_files_with_value_error(node):
    node.files["new.safetensors"] = {"rz2_oft.diffusion_model.x.oft_blocks": 1, "rz2_newpart.d.x": 2}
    with pytest.raises(ValueError, match="update ComfyUI-RulZnodes"):
        node.load(FakeModel(), "new.safetensors", 1, 1, 1)
    node.files["only_oft2.safetensors"] = _layout2("oft")
    with pytest.raises(ValueError, match="layout-2"):
        node.load(FakeModel(), "only_oft2.safetensors", 1, 1, 1)
    node.files["plain.safetensors"] = {"diffusion_model.x.lora_up.weight": 1}
    with pytest.raises(ValueError, match="normal LoRA loader"):
        node.load(FakeModel(), "plain.safetensors", 1, 1, 1)


# ---- cache and warnings ----

def test_last_file_is_cached(node):
    node.load(FakeModel(), "a.safetensors", 1, 1)
    node.load(FakeModel(), "a.safetensors", 0.5, 1)
    assert node.loads == ["a.safetensors"]
    node.load(FakeModel(), "b.safetensors", 1, 1)
    node.load(FakeModel(), "a.safetensors", 1, 1)
    assert node.loads == ["a.safetensors", "b.safetensors", "a.safetensors"]
    node.load(FakeModel(), "oftloralokr.safetensors", 1, 1, 1)
    node.load(FakeModel(), "oftloralokr.safetensors", 1, 1, 0.5)
    assert node.loads[-1] == "oftloralokr.safetensors" and node.loads.count("oftloralokr.safetensors") == 1


def test_part_that_patches_nothing_warns(node, caplog):
    class NoMatch(FakeModel):
        def add_patches(self, patches, strength):
            super().add_patches(patches, strength)
            return []

    with caplog.at_level(logging.WARNING):
        node.load(NoMatch(), "a.safetensors", 1, 1)
    assert "OFT part patched no layer" in caplog.text and "LoRA part patched no layer" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        node.load(NoMatch(), "oftloralokr.safetensors", 1, 1, 1)
    assert "LoKr part patched no layer" in caplog.text


def test_parts_on_different_layers_warn(node, caplog):
    class Odd(FakeModel):
        def add_patches(self, patches, strength):
            super().add_patches(patches, strength)
            return ["w1"] if len(self.calls) == 1 else ["w1", "w2"]

    with caplog.at_level(logging.WARNING):
        node.load(Odd(), "a.safetensors", 1, 1)
    assert "different layers" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING):  # same layers: no warning
        node.load(SameLayersModel(), "oftloralokr.safetensors", 1, 1, 1)
    assert caplog.text == ""


def test_layout2_parts_on_different_model_layers_raise(node):
    class Odd(FakeModel):
        def add_patches(self, patches, strength):
            super().add_patches(patches, strength)
            return ["w1"] if len(self.calls) == 1 else ["w1", "w2"]

    with pytest.raises(ValueError, match="patched different layers of this model"):
        node.load(Odd(), "oftlokr.safetensors", 1, 1, 1)
    # a part at strength 0 is not applied, so it cannot differ
    node.load(Odd(), "oftlokr.safetensors", 1, 1, 0)
    # no part patching any layer is a warning, not an error
    class NoMatch(FakeModel):
        def add_patches(self, patches, strength):
            super().add_patches(patches, strength)
            return []

    node.load(NoMatch(), "oftloralokr.safetensors", 1, 1, 1)


def test_info_line_counts_layers_per_part(node, caplog):
    with caplog.at_level(logging.INFO):
        node.load(SameLayersModel(), "oftloralokr.safetensors", 1, 1, 1)
    assert "OFT part patched 2 layers, LoRA part patched 2 layers, LoKr part patched 2 layers" in caplog.text


def test_node_registration():
    assert olm.NODE_DISPLAY_NAME_MAPPINGS == {"RulZOFTLoRALoader": "RulZ OFT + LoRA + LoKr Loader"}
    cls = olm.NODE_CLASS_MAPPINGS["RulZOFTLoRALoader"]
    required = cls.INPUT_TYPES()["required"]
    assert list(required) == ["model", "lora_name", "strength_oft", "strength_lora"]
    assert list(cls.INPUT_TYPES()["optional"]) == ["strength_lokr"]
    assert cls.CATEGORY == "RulZnodes" and cls.RETURN_TYPES == ("MODEL",)
    assert {"oft + lora", "oft lokr", "lora lokr", "oft lora lokr", "combined adapter"} <= set(cls.SEARCH_ALIASES)


def test_file_replaced_under_the_same_name_is_read_again(node, tmp_path):
    path = str(tmp_path / "retrained.safetensors")
    node.files[path] = node.files["a.safetensors"]
    with open(path, "wb") as f:
        f.write(b"first")
    node.load(FakeModel(), path, 1, 1)
    node.load(FakeModel(), path, 0.5, 1)
    assert node.loads.count(path) == 1
    with open(path, "wb") as f:
        f.write(b"retrained")  # another size, and a later time
    os.utime(path, ns=(os.stat(path).st_mtime_ns + 10**9,) * 2)
    node.load(FakeModel(), path, 1, 1)
    assert node.loads.count(path) == 2
