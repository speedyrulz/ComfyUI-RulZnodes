"""strength_sweep: the sweep gives one independent model per value with the right strengths, and the labeled grid
lays pictures out with labels under them. ComfyUI's loader and patcher are replaced by recording stand-ins."""
import os
import sys
import types

import numpy as np
import pytest
import torch

import conftest  # noqa: F401  (stubs comfy, folder_paths, ...)
from conftest import load

# comfy.lora stand-ins, as in test_oftlora_loader.py. Installed only when that file has not done it already, so
# this file works alone and in any order.
if "comfy.lora" not in sys.modules:
    _lora = types.ModuleType("comfy.lora")
    _lora.model_lora_keys_unet = lambda model, key_map: dict(key_map, **{"stem": "stem.weight"})
    _lora.load_lora = lambda sd, key_map: {"patch:" + k: sd[k] for k in sd}
    _convert = types.ModuleType("comfy.lora_convert")
    _convert.convert_lora = lambda sd: sd
    sys.modules["comfy.lora"] = _lora
    sys.modules["comfy.lora_convert"] = _convert
    sys.modules["comfy"].lora = _lora
    sys.modules["comfy"].lora_convert = _convert

ss = load("strength_sweep")


# ---- sweep ----

class IndependentModel:
    """Every clone has its OWN patch list, like a real ModelPatcher."""

    def __init__(self, patches=None, fits=("oft", "lora", "lokr")):
        self.model = object()
        self.patches = [] if patches is None else patches
        self.fits = fits  # the parts that patch a layer of this model
        self.attachments = {}

    def clone(self):
        return IndependentModel(list(self.patches), self.fits)

    def add_patches(self, patches, strength):
        text = " ".join(patches)
        if ("oft" if "oft_blocks" in text else "lokr" if "lokr" in text else "lora") not in self.fits:
            return []
        self.patches.append((sorted(patches), strength))
        return ["w1"]

    def set_attachments(self, name, value):
        self.attachments[name] = value


def _strengths(model):
    """{'oft': s, ...} from the patches a model carries."""
    out = {}
    for keys, strength in model.patches:
        text = " ".join(keys)
        part = "oft" if "oft_blocks" in text else "lokr" if "lokr" in text else "lora"
        out[part] = strength
    return out


FILES = {
    "all.safetensors": {
        "rz2_oft.diffusion_model.x.oft_blocks": 1, "rz2_oft.diffusion_model.x.alpha": 2,
        "rz2_lora.diffusion_model.x.lora_down.weight": 3, "rz2_lora.diffusion_model.x.lora_up.weight": 4,
        "rz2_lokr.diffusion_model.x.lokr_w1": 5, "rz2_lokr.diffusion_model.x.lokr_w2": 6,
    },
    "oftlora.safetensors": {
        "rz_oft.diffusion_model.x.oft_blocks": 1, "rz_lora.diffusion_model.x.lora_down.weight": 3,
        "rz_lora.diffusion_model.x.lora_up.weight": 4,
    },
    "loralokr.safetensors": {
        "rz2_lora.diffusion_model.x.lora_down.weight": 3, "rz2_lora.diffusion_model.x.lora_up.weight": 4,
        "rz2_lokr.diffusion_model.x.lokr_w1": 5, "rz2_lokr.diffusion_model.x.lokr_w2": 6,
    },
}


@pytest.fixture
def sweep(monkeypatch):
    node = ss.RulZStrengthSweep()
    node.loads = []

    def fake_load(path, safe_load=False, return_metadata=False):
        node.loads.append(path)
        return dict(FILES[path]), {}

    monkeypatch.setattr(sys.modules["comfy.utils"], "load_torch_file", fake_load, raising=False)
    monkeypatch.setattr(sys.modules["folder_paths"], "get_full_path_or_raise", lambda kind, name: name, raising=False)
    return node


def run(node, model, file="all.safetensors", oft=1.0, lora=1.0, lokr=1.0, vary="all together",
        values="0, 0.5, 0.75, 1.0"):
    return node.sweep(model, file, oft, lora, lokr, vary, values)


def test_all_together_multiplies_every_strength(sweep):
    models, labels = run(sweep, IndependentModel(), oft=2.0, lora=1.0, lokr=-1.0, values="0.5 1")
    assert [_strengths(m) for m in models] == [
        {"oft": 1.0, "lora": 0.5, "lokr": -0.5}, {"oft": 2.0, "lora": 1.0, "lokr": -1.0},
    ]
    assert labels == ["strength 0.5", "strength 1"]


@pytest.mark.parametrize("vary,part,name", [("OFT only", "oft", "OFT"), ("LoRA only", "lora", "LoRA"),
                                            ("LoKr only", "lokr", "LoKr")])
def test_x_only_replaces_that_strength_and_keeps_the_others(sweep, vary, part, name):
    base = {"oft": 0.3, "lora": 0.6, "lokr": 0.9}
    models, labels = run(sweep, IndependentModel(), oft=0.3, lora=0.6, lokr=0.9, vary=vary, values="2, 0.5")
    for model, value in zip(models, (2.0, 0.5)):
        assert _strengths(model) == dict(base, **{part: value})
    assert labels == [f"{name} 2", f"{name} 0.5"]


def test_a_file_with_two_parts_only_patches_those(sweep):
    models, _ = run(sweep, IndependentModel(), file="loralokr.safetensors", values="1")
    assert _strengths(models[0]) == {"lora": 1.0, "lokr": 1.0}


def test_layout1_file_oft_only(sweep):
    models, labels = run(sweep, IndependentModel(), file="oftlora.safetensors", vary="OFT only", values="0.5")
    assert _strengths(models[0]) == {"oft": 0.5, "lora": 1.0} and labels == ["OFT 0.5"]


def test_outputs_have_the_node_shape():
    assert ss.RulZStrengthSweep.OUTPUT_IS_LIST == (True, True)
    assert ss.RulZStrengthSweep.RETURN_TYPES == ("MODEL", "STRING")
    assert len(ss.RulZStrengthSweep.OUTPUT_TOOLTIPS) == 2
    required = ss.RulZStrengthSweep.INPUT_TYPES()["required"]
    assert list(required) == ["model", "lora_name", "strength_oft", "strength_lora", "strength_lokr", "vary", "values"]
    assert required["vary"][1]["default"] == "all together"
    assert required["values"][1]["default"] == "0, 0.5, 0.75, 1.0"


def test_small_values_keep_their_own_label():
    assert [ss.format_number(v) for v in (1e-7, 2e-7, 0.1 + 0.2)] == ["0.0000001", "0.0000002", "0.3"]


def test_number_format():
    fmt = ss.format_number
    assert [fmt(v) for v in (0.0, -0.0, 0.5, 0.75, 1.0, -0.25, 0.1 + 0.2, 100.0, 12.5)] == [
        "0", "0", "0.5", "0.75", "1", "-0.25", "0.3", "100", "12.5"]


def test_values_split_on_commas_semicolons_spaces_and_lines_and_keep_repeats(sweep):
    models, labels = run(sweep, IndependentModel(), values="0.5,1;0.5\n 2\t-0.25,,")
    assert labels == ["strength 0.5", "strength 1", "strength 0.5", "strength 2", "strength -0.25"]
    assert len(models) == 5


@pytest.mark.parametrize("values,message", [
    ("", "empty"), (" , ;", "empty"),
    ("0.5 abc", "'abc' is not a number"), ("1_0", "'1_0' is not a number"),
    ("nan", "'nan'"), ("0.5 inf", "'inf'"), ("-infinity", "'-infinity'"), ("1e999", "'1e999'"),
    ("0.5 101", "'101'"), ("-100.5", "'-100.5'"),
    (", ".join(["1"] * 33), "33 values"),
])
def test_bad_values_raise(sweep, values, message):
    with pytest.raises(ValueError, match=message):
        run(sweep, IndependentModel(), values=values)
    assert sweep.loads == []


def test_32_values_are_allowed(sweep):
    models, _ = run(sweep, IndependentModel(), values=", ".join(["1"] * 32))
    assert len(models) == 32


def test_resulting_strength_out_of_range_names_the_value(sweep):
    with pytest.raises(ValueError, match=r"'60'.*OFT strength of 120"):
        run(sweep, IndependentModel(), oft=2.0, values="1 60")


def test_x_only_for_a_part_the_file_lacks(sweep):
    with pytest.raises(ValueError, match=r"LoKr part.*holds only OFT \+ LoRA"):
        run(sweep, IndependentModel(), file="oftlora.safetensors", vary="LoKr only")
    with pytest.raises(ValueError, match=r"OFT part.*holds only LoRA \+ LoKr"):
        run(sweep, IndependentModel(), file="loralokr.safetensors", vary="OFT only")


def test_nothing_to_sweep_all_zero(sweep):
    with pytest.raises(ValueError, match="all three strengths are 0"):
        run(sweep, IndependentModel(), oft=0, lora=0, lokr=0)


def test_nothing_to_sweep_only_missing_parts_are_set(sweep):
    with pytest.raises(ValueError, match=r"\(LoKr\).*does not hold.*only OFT \+ LoRA"):
        run(sweep, IndependentModel(), file="oftlora.safetensors", oft=0, lora=0, lokr=1.0)


@pytest.mark.parametrize("fits,vary,part", [
    ((), "all together", "OFT + LoRA + LoKr"), (("lora", "lokr"), "OFT only", "OFT"), (("oft",), "LoKr only", "LoKr"),
])
def test_a_file_for_another_model_stops_the_sweep(sweep, fits, vary, part):
    model = IndependentModel(fits=fits)
    with pytest.raises(ValueError, match="fits no layer of this model") as error:
        run(sweep, model, vary=vary)
    assert f"the {part} part" in str(error.value) and model.patches == []


def test_parts_with_strength_zero_do_not_count_as_fitting(sweep):
    with pytest.raises(ValueError, match="the LoRA part of this file fits no layer"):
        run(sweep, IndependentModel(fits=("oft",)), oft=0.0, lora=1.0, lokr=0.0)


def test_a_retrained_file_changes_the_fingerprint(tmp_path, monkeypatch):
    file = tmp_path / "a.safetensors"
    file.write_bytes(b"one")
    monkeypatch.setattr(sys.modules["folder_paths"], "get_full_path_or_raise", lambda kind, name: str(tmp_path / name),
                        raising=False)
    changed = ss.RulZStrengthSweep.IS_CHANGED
    first = changed(model=None, lora_name="a.safetensors", values="1")
    assert first and first == changed(lora_name="a.safetensors")
    os.utime(file, ns=(1, 1))
    second = changed(lora_name="a.safetensors")
    file.write_bytes(b"longer")
    assert len({first, second, changed(lora_name="a.safetensors")}) == 3
    assert changed(lora_name="missing.safetensors") == ""


def test_file_is_read_once_for_all_values(sweep):
    run(sweep, IndependentModel(), values="0.25 0.5 0.75 1")
    assert sweep.loads == ["all.safetensors"]
    run(sweep, IndependentModel(), values="1")
    assert sweep.loads == ["all.safetensors"]  # and again for the next queue


def test_models_are_independent_clones_and_the_input_is_unchanged(sweep):
    source = IndependentModel()
    models, _ = run(sweep, source, values="0.5 1 2")
    assert source.patches == []
    assert len({id(m) for m in models}) == 3 and source not in models
    assert [len(m.patches) for m in models] == [3, 3, 3]  # one entry per part, none carried over
    assert [_strengths(m)["oft"] for m in models] == [0.5, 1.0, 2.0]


def test_value_zero_gives_the_input_model(sweep):
    source = IndependentModel()
    models, labels = run(sweep, source, values="0 1")
    assert models[0] is source and models[1] is not source
    assert labels == ["strength 0", "strength 1"]
    assert source.patches == []


def test_x_only_zero_keeps_the_other_parts(sweep):
    models, _ = run(sweep, IndependentModel(), vary="OFT only", values="0")
    assert _strengths(models[0]) == {"lora": 1.0, "lokr": 1.0}


def test_interrupt_is_checked_between_values(sweep, monkeypatch):
    calls = []
    monkeypatch.setattr(sys.modules["comfy.model_management"], "throw_exception_if_processing_interrupted",
                        lambda: calls.append(1))
    run(sweep, IndependentModel(), values="0.5 1 2")
    assert len(calls) == 3


def test_loader_is_held_on_the_node():
    node = ss.RulZStrengthSweep()
    assert node.loader is node.loader and node.loader is not ss.RulZStrengthSweep().loader


def test_mappings():
    assert ss.NODE_CLASS_MAPPINGS == {"RulZStrengthSweep": ss.RulZStrengthSweep, "RulZLabeledGrid": ss.RulZLabeledGrid}
    assert ss.NODE_DISPLAY_NAME_MAPPINGS == {
        "RulZStrengthSweep": "RulZ OFT + LoRA + LoKr Sweep", "RulZLabeledGrid": "RulZ Labeled Grid"}
    assert ss.RulZStrengthSweep.CATEGORY == ss.RulZLabeledGrid.CATEGORY == "RulZnodes"


# ---- labeled grid ----

F32 = np.float32


def rgb(*c):
    return torch.tensor([F32(v) / F32(255) for v in c], dtype=torch.float32)


DARK_BG, DARK_TEXT = rgb(5, 5, 5), rgb(242, 242, 243)
LIGHT_BG, LIGHT_TEXT = rgb(255, 255, 255), rgb(17, 17, 20)


def solid(h, w, colour=(0.2, 0.4, 0.6), n=1, c=3):
    t = torch.zeros((n, h, w, c))
    for i, v in enumerate(colour[:c]):
        t[..., i] = v
    return t


def grid(images, labels=None, columns=0, cell_size=1024, gap=16, theme="dark"):
    node = ss.RulZLabeledGrid()
    kwargs = {} if labels is None else {"labels": list(labels)}
    (out,) = node.build(list(images), [columns], [cell_size], [gap], [theme], **kwargs)
    return out


def region_is(canvas, y0, y1, x0, x1, colour):
    return bool((canvas[0, y0:y1, x0:x1] == colour).all())


def test_grid_node_shape():
    cls = ss.RulZLabeledGrid
    assert cls.INPUT_IS_LIST is True and cls.RETURN_TYPES == ("IMAGE",) and not hasattr(cls, "OUTPUT_IS_LIST")
    required = cls.INPUT_TYPES()["required"]
    assert list(required) == ["images", "columns", "cell_size", "gap", "theme"]
    assert required["columns"][1]["default"] == 0 and required["cell_size"][1]["default"] == 1024
    assert required["gap"][1]["default"] == 16 and required["theme"][1]["default"] == "dark"
    assert required["cell_size"][1]["max"] == 8192 and required["columns"][1]["max"] == 32
    assert cls.INPUT_TYPES()["optional"]["labels"][1]["forceInput"] is True


@pytest.mark.parametrize("n,cols", [(1, 1), (2, 2), (4, 4), (5, 3), (9, 3), (10, 4), (17, 5)])
def test_automatic_columns(n, cols):
    assert ss._auto_columns(n) == cols


def test_size_maths_without_labels():
    out = grid([solid(40, 60)] * 5, columns=0, cell_size=0, gap=10)
    # 3 columns, 2 rows, cells 60x40, no label strip, gap around and between.
    assert out.shape == (1, 10 + 2 * (40 + 10), 10 + 3 * (60 + 10), 3)
    assert out.dtype == torch.float32


def test_explicit_columns_and_never_more_than_pictures():
    assert grid([solid(10, 10)] * 6, columns=2, cell_size=0, gap=0).shape[1:3] == (30, 20)
    assert grid([solid(10, 10)] * 2, columns=9, cell_size=0, gap=0).shape[1:3] == (10, 20)


def test_picture_pixels_unchanged_at_full_size_and_background_exact():
    pic = torch.rand(1, 24, 32, 3)
    out = grid([pic], cell_size=0, gap=8)
    assert out.shape[1:3] == (40, 48)
    assert torch.equal(out[0, 8:32, 8:40], pic[0])
    assert region_is(out, 0, 8, 0, 48, DARK_BG) and region_is(out, 32, 40, 0, 48, DARK_BG)
    assert region_is(out, 0, 40, 0, 8, DARK_BG) and region_is(out, 0, 40, 40, 48, DARK_BG)


def test_mixed_sizes_are_centred_in_equal_cells_and_keep_proportions():
    wide, tall = solid(20, 60, (1, 0, 0)), solid(60, 20, (0, 1, 0))
    out = grid([wide, tall], columns=2, cell_size=0, gap=0)
    assert out.shape[1:3] == (60, 120)
    red, green = torch.tensor([1.0, 0, 0]), torch.tensor([0, 1.0, 0])
    assert region_is(out, 20, 40, 0, 60, red) and region_is(out, 0, 20, 0, 60, DARK_BG)
    assert region_is(out, 0, 60, 80, 100, green) and region_is(out, 0, 60, 60, 80, DARK_BG)


def test_cell_size_scales_down_only():
    big, small = solid(200, 100), solid(20, 10)
    out = grid([big, small], columns=2, cell_size=50, gap=0)
    # big -> 50x25 (h x w); small stays 20x10 and is centred in the 50x25 cell.
    assert out.shape[1:3] == (50, 50)
    assert region_is(out, 15, 35, 25 + 7, 25 + 7 + 10, torch.tensor([0.2, 0.4, 0.6]))
    assert region_is(out, 0, 50, 25, 25 + 7, DARK_BG)


def test_batch_items_get_a_cell_per_frame_and_labels_per_item():
    batch = solid(10, 10, n=3)
    out = grid([batch, solid(10, 10)], labels=["A", "B"], columns=4, cell_size=0, gap=0)
    assert out.shape[2] == 40
    # per-item rule: the three frames of the first item carry 'A', the last cell 'B'. Text pixels exist in all.
    strip = out[0, 10:, :]
    for c in range(4):
        assert (strip[:, c * 10:(c + 1) * 10] != DARK_BG).any()


def test_label_count_rules():
    item_of = [0, 0, 0, 1]
    assert ss._assign_labels(["A", "B"], item_of, 2) == ["A", "A", "A", "B"]          # one per item
    assert ss._assign_labels(["a", "b", "c", "d"], item_of, 2) == ["a", "b", "c", "d"]  # one per frame
    assert ss._assign_labels(["a", "b", "c"], item_of, 2) == ["a", "b", "c", ""]        # in order, rest none
    assert ss._assign_labels(["a"] * 6, item_of, 2) == ["a"] * 4                        # extras ignored
    assert ss._assign_labels([1, 2.5], [0, 1], 2) == ["1", "2.5"]
    assert ss._assign_labels(None, item_of, 2) == [""] * 4 and ss._assign_labels([], item_of, 2) == [""] * 4


def test_label_strip_has_text_pixels_and_exact_background():
    out = grid([solid(100, 200)], labels=["strength 0.5"], cell_size=0, gap=10)
    picture_bottom = 10 + 100
    strip = out[0, picture_bottom:, 10:210]
    assert strip.shape[0] > 0
    is_bg = (strip == DARK_BG).all(dim=-1)
    assert (~is_bg).any()                      # text pixels
    assert bool((strip.max(dim=-1).values >= F32(0.9)).any())  # reaches (almost) the label colour
    assert (strip <= 1.0).all()
    # the picture area is not touched, and the text is centred (left and right halves both have ink)
    assert torch.equal(out[0, 10:110, 10:210], solid(100, 200)[0])
    ink_x = (~is_bg).any(dim=0).nonzero().flatten()
    assert abs((ink_x.min().item() + ink_x.max().item()) / 2 - 100) < 6
    # corners of the strip are plain background
    assert (strip[0, 0] == DARK_BG).all()


def test_label_colour_is_reached_exactly_somewhere():
    out = grid([solid(50, 400)], labels=["WWWWWWWWWWWW"], cell_size=0, gap=0)
    strip = out[0, 50:]
    assert bool((strip == DARK_TEXT).all(dim=-1).any())


def test_no_labels_means_no_strip():
    with_none = grid([solid(40, 40)], cell_size=0, gap=0)
    with_empty = grid([solid(40, 40)], labels=[""], cell_size=0, gap=0)
    with_label = grid([solid(40, 40)], labels=["x"], cell_size=0, gap=0)
    assert with_none.shape[1] == 40 and with_empty.shape[1] == 40 and with_label.shape[1] > 40


def test_strips_in_one_row_have_equal_height_and_rows_differ():
    labels = ["a", "a\nb\nc", "z", ""]
    out = grid([solid(30, 30)] * 4, labels=labels, columns=2, cell_size=0, gap=0)
    node_h = out.shape[1]
    big = grid([solid(30, 30)] * 4, labels=["a"] * 4, columns=2, cell_size=0, gap=0).shape[1]
    # row 1 has a 3-line label (taller strip), row 2 has a 1-line one
    assert node_h > big


def test_long_and_multiline_labels_stay_inside_the_cell():
    long = "a very long label " * 30
    out = grid([solid(60, 120)] * 2, labels=[long, "one\ntwo\nthree\nfour\nfive"], columns=2, cell_size=0, gap=12)
    h, w = out.shape[1:3]
    # nothing but background in the gaps and margins: the gap columns between and around the cells.
    cell = 120
    for x0 in (0, 12 + cell, 12 + cell + 12 + cell):
        x1 = x0 + 12
        assert region_is(out, 0, h, x0, x1, DARK_BG)
    assert region_is(out, h - 12, h, 0, w, DARK_BG)
    assert region_is(out, 0, 12, 0, w, DARK_BG)
    # at most 3 lines: strip height equals pad*2 + 3 lines (a 4th line would make it taller)
    font_size = max(12, round(cell / 24))
    assert h - 12 - 60 - 12 == round(font_size * 1.3) * 3 + 2 * max(4, font_size // 3)


def test_wrap_label():
    font = ss._load_font(16)
    lines = ss.wrap_label("one two three four five six seven eight nine ten eleven twelve " * 3, font, 120)
    assert len(lines) == 3 and lines[-1].endswith("...")
    assert all(font.getlength(x) <= 120 for x in lines)
    assert ss.wrap_label("a\n\nb", font, 500) == ["a", "", "b"]
    assert ss.wrap_label("a\nb\nc\nd", font, 500) == ["a", "b", "c..."]
    assert ss.wrap_label("short", font, 500) == ["short"]
    broken = ss.wrap_label("W" * 40, font, 100)
    assert len(broken) >= 2 and all(font.getlength(x) <= 100 for x in broken)
    assert ss.wrap_label("x", font, 1) == ["x"]


def test_font_size_scales_with_cell_width():
    small = grid([solid(40, 100)], labels=["strength 0.5"], cell_size=0, gap=0).shape[1] - 40
    wide = grid([solid(40, 1200)], labels=["strength 0.5"], cell_size=0, gap=0).shape[1] - 40
    assert wide > small and small >= 2 * 4 + round(12 * 1.3)  # minimum size 12


@pytest.mark.parametrize("channels", [1, 3, 4])
def test_channel_counts(channels):
    out = grid([solid(8, 8, (0.5, 0.25, 0.75, 1.0), c=channels)], cell_size=0, gap=0)
    expect = {1: [0.5] * 3, 3: [0.5, 0.25, 0.75], 4: [0.5, 0.25, 0.75]}[channels]
    assert torch.allclose(out[0, 0, 0], torch.tensor(expect))


def test_alpha_is_composited_on_the_background():
    rgba = torch.zeros(1, 4, 4, 4)
    rgba[..., :3] = 1.0
    rgba[:, :2, :, 3] = 0.0   # top half transparent
    rgba[:, 2:, :, 3] = 1.0   # bottom half opaque white
    out = grid([rgba], cell_size=0, gap=0)
    assert torch.allclose(out[0, 0, 0], DARK_BG) and torch.allclose(out[0, 3, 0], torch.ones(3))
    light = grid([rgba], cell_size=0, gap=0, theme="light")
    assert torch.allclose(light[0, 0, 0], LIGHT_BG)


def test_bad_pixel_values_are_cleaned():
    pic = solid(4, 4)
    pic[0, 0, 0] = torch.tensor([float("nan"), float("inf"), -float("inf")])
    pic[0, 1, 1] = torch.tensor([5.0, -3.0, 0.5])
    out = grid([pic], cell_size=0, gap=0)
    assert torch.equal(out[0, 0, 0], torch.tensor([0.0, 1.0, 0.0]))
    assert torch.equal(out[0, 1, 1], torch.tensor([1.0, 0.0, 0.5]))
    assert bool(torch.isfinite(out).all()) and out.min() >= 0 and out.max() <= 1


def test_three_dim_image_and_single_image():
    out = grid([solid(10, 10)[0]], cell_size=0, gap=0)
    assert out.shape == (1, 10, 10, 3)


def test_light_theme_colours():
    out = grid([solid(20, 600)], labels=["WWWWWWWW"], cell_size=0, gap=4, theme="light")
    assert region_is(out, 0, 4, 0, out.shape[2], LIGHT_BG)
    assert bool((out[0, 24:] == LIGHT_TEXT).all(dim=-1).any())


def test_size_guard_refuses_before_allocating(monkeypatch):
    created = []
    real_empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *a, **k: created.append(a) or real_empty(*a, **k))
    big = torch.zeros(1, 8, 8, 3)
    with pytest.raises(ValueError, match="smaller cell_size"):
        monkeypatch.setattr(ss, "MAX_PIXELS", 100)
        grid([big] * 4, cell_size=0, gap=0)
    assert created == []


def test_size_guard_message_for_a_real_big_grid():
    # an expanded view is big by shape but costs no memory: only shapes are read before the guard
    huge = torch.zeros(1, 1, 1, 3).expand(1, 9000, 9000, 3)  # a view: no memory
    with pytest.raises(ValueError, match="megapixels"):
        grid([huge] * 4, cell_size=0, gap=16)


def test_bad_inputs():
    with pytest.raises(ValueError, match="no images"):
        grid([])
    with pytest.raises(ValueError, match="2 colour channels"):
        grid([torch.zeros(1, 4, 4, 2)])
    with pytest.raises(ValueError, match="empty"):
        grid([torch.zeros(1, 0, 4, 3)])


def test_empty_batch_has_a_clear_message():
    with pytest.raises(ValueError, match="there are no images"):
        ss.RulZLabeledGrid().build([torch.zeros((0, 8, 8, 3))])


def test_input_images_are_not_changed():
    image = torch.full((1, 8, 8, 3), 1.5)
    before = image.clone()
    ss.RulZLabeledGrid().build([image], cell_size=[0])
    assert torch.equal(image, before)


def test_font_fallback_when_truetype_fails(monkeypatch):
    from PIL import ImageFont
    seen = []

    real = ImageFont.truetype

    def boom(font, *a, **k):
        if isinstance(font, str):  # a named font file: not installed here. Pillow's own built-in font goes through.
            seen.append(font)
            raise OSError("no font")
        return real(font, *a, **k)

    monkeypatch.setattr(ImageFont, "truetype", boom)
    out = grid([solid(40, 200)], labels=["strength 1"], cell_size=0, gap=0)
    assert seen == ["segoeui.ttf", "DejaVuSans.ttf"]
    assert (out[0, 40:] != DARK_BG).any()


def test_interrupt_is_checked_between_pictures(monkeypatch):
    calls = []
    monkeypatch.setattr(sys.modules["comfy.model_management"], "throw_exception_if_processing_interrupted",
                        lambda: calls.append(1))
    grid([solid(8, 8)] * 3, cell_size=0)
    assert len(calls) == 3


def test_a_partial_last_row_leaves_background():
    out = grid([solid(10, 10, (1, 1, 1))] * 5, columns=3, cell_size=0, gap=0)
    assert out.shape[1:3] == (20, 30)
    assert region_is(out, 10, 20, 20, 30, DARK_BG)
    assert region_is(out, 10, 20, 0, 10, torch.ones(3))
