"""Person Select's each-detected mode and each_mask output, with SAM 3 faked out."""
import sys
import types

import pytest
import torch

from conftest import load


@pytest.fixture
def ps(monkeypatch):
    for name in ("comfy.ops", "comfy.sd"):
        if name not in sys.modules:
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    comfy = sys.modules["comfy"]
    for sub in ("ops", "sd"):
        if not hasattr(comfy, sub):
            monkeypatch.setattr(comfy, sub, sys.modules[f"comfy.{sub}"], raising=False)
    mod = load("person_select")
    monkeypatch.setattr(mod, "_image_path", lambda name: f"/in/{name}")
    monkeypatch.setattr(mod, "_target_device", lambda d: None)
    return mod


H, W = 40, 100


def _box(y0, y1, x0, x1):
    m = torch.zeros(H, W, dtype=torch.bool)
    m[y0:y1, x0:x1] = True
    return m


def _fake(ps, monkeypatch, boxes, point_labels=()):
    """_resolve returning the given masks as detections."""
    calls = []

    def resolve(image, model, device, prompt, max_det, threshold, points):
        calls.append(points)
        masks = [ps._Crop(b) for b in boxes]
        return {
            "cached": types.SimpleNamespace(height=H, width=W),
            "image": lambda: torch.zeros(1, H, W, 3),
            "masks": masks,
            "n_detected": len(masks),
            "selected": sorted({i for i in point_labels if i >= 0}),
            "point_labels": list(point_labels),
        }

    monkeypatch.setattr(ps, "_resolve", resolve)
    return calls


def _run(ps, **kw):
    args = dict(image="a.png", sam3_model="sam3", prompt="person", max_detections=20, threshold=0.5,
                selection="[]")
    args.update(kw)
    return ps.RulZPersonSelect().select(**args)


def test_outputs_keep_their_order_with_each_mask_last(ps, dirs):
    cls = ps.RulZPersonSelect
    assert cls.RETURN_NAMES == ("image", "mask", "others_mask", "filename", "each_mask")
    assert cls.OUTPUT_IS_LIST == (False, False, False, False, True)
    assert list(cls.INPUT_TYPES()["optional"]) == ["mode", "min_area_percent"]
    assert cls.INPUT_TYPES()["optional"]["mode"][1]["default"] == "clicked"


def test_each_detected_needs_no_clicks_and_sorts_left_to_right(ps, monkeypatch):
    right, left, tiny = _box(0, 30, 70, 90), _box(5, 35, 10, 30), _box(0, 2, 50, 52)  # tiny: 4 px = 0.1%
    calls = _fake(ps, monkeypatch, [right, left, tiny])
    image, mask, others, filename, each = _run(ps, mode="each detected", min_area_percent=0.5)
    assert calls == [[]]
    assert len(each) == 2
    assert torch.equal(each[0][0].bool(), left) and torch.equal(each[1][0].bool(), right)
    assert each[0].shape == (1, H, W)
    assert torch.equal(mask[0].bool(), left | right)
    assert torch.equal(others[0].bool(), tiny)  # the left-out match is in others_mask
    assert filename == "a"


def test_each_detected_with_nothing_big_enough_explains(ps, monkeypatch):
    _fake(ps, monkeypatch, [_box(0, 2, 0, 2)])
    with pytest.raises(ValueError, match="min_area_percent"):
        _run(ps, mode="each detected", min_area_percent=5.0)


def test_clicked_mode_gives_one_mask_per_clicked_person_in_click_order(ps, monkeypatch):
    a, b, c = _box(0, 10, 0, 10), _box(0, 10, 20, 30), _box(0, 10, 40, 50)
    # clicks: c, a, c again, and one point that hit nothing
    _fake(ps, monkeypatch, [a, b, c], point_labels=[2, 0, 2, -1])
    _, mask, others, _, each = _run(ps, selection="[[0.45,0.1],[0.05,0.1],[0.46,0.1],[0.9,0.9]]")
    assert len(each) == 2
    assert torch.equal(each[0][0].bool(), c) and torch.equal(each[1][0].bool(), a)
    assert torch.equal(mask[0].bool(), a | c)
    assert torch.equal(others[0].bool(), b)


def test_clicked_mode_still_needs_a_click(ps, monkeypatch):
    _fake(ps, monkeypatch, [_box(0, 10, 0, 10)])
    with pytest.raises(ValueError, match="nothing is selected"):
        _run(ps)
