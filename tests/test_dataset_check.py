"""RulZ Dataset Check: synthetic, deterministic pictures only."""
import io
import sys
import types

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from conftest import load


class FakeBlocker:
    """Stand-in for comfy_execution.graph_utils.ExecutionBlocker."""

    def __init__(self, message):
        self.message = message


@pytest.fixture
def mod(monkeypatch):
    pkg = types.ModuleType("comfy_execution")
    pkg.__path__ = []
    sub = types.ModuleType("comfy_execution.graph_utils")
    sub.ExecutionBlocker = FakeBlocker
    monkeypatch.setitem(sys.modules, "comfy_execution", pkg)
    monkeypatch.setitem(sys.modules, "comfy_execution.graph_utils", sub)
    return load("dataset_check")


# ---------- synthetic pictures ----------

def textured(h=128, w=128, seed=0, fine=True):
    """Deterministic photo-like texture [h,w,3] in 0..1: noise at several scales, with fine detail."""
    g = torch.Generator().manual_seed(seed)
    total = torch.zeros(1, 3, h, w)
    scales = [4, 8, 16, 32, 64] + ([h] if fine else [])
    for k, cells in enumerate(scales):
        grid = torch.rand(1, 3, max(2, min(cells, h) // 2 + 2), max(2, min(cells, w) // 2 + 2), generator=g)
        total += F.interpolate(grid, size=(h, w), mode="bicubic", align_corners=False) * (1.0 / (1 + 0.3 * k))
    total = (total - total.amin()) / (total.amax() - total.amin())
    return total[0].permute(1, 2, 0).contiguous()


def blur(img, sigma):
    radius = int(3 * sigma) + 1
    x = torch.arange(-radius, radius + 1, dtype=torch.float32)
    k = torch.exp(-x * x / (2 * sigma * sigma))
    k /= k.sum()
    t = img.permute(2, 0, 1).unsqueeze(0)
    c = t.shape[1]
    t = F.pad(t, (radius, radius, radius, radius), mode="reflect")
    t = F.conv2d(t, k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    t = F.conv2d(t, k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)
    return t[0].permute(1, 2, 0).contiguous()


def batch(*imgs):
    """[1,H,W,C] tensors from [H,W,C] ones."""
    return [i.unsqueeze(0) for i in imgs]


def jpeg(img, quality=60):
    arr = (img.numpy() * 255).round().astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "JPEG", quality=quality)
    buf.seek(0)
    return torch.from_numpy(np.asarray(Image.open(buf)).astype(np.float32) / 255)


def resized(img, h, w):
    return F.interpolate(img.permute(2, 0, 1).unsqueeze(0), size=(h, w), mode="bicubic",
                         align_corners=False)[0].permute(1, 2, 0).clamp(0, 1)


def run(mod, images, names=None, min_side=0, min_sharpness=0.0, duplicates=False, duplicate_distance=10):
    """Call the node the way ComfyUI does with INPUT_IS_LIST: every input is a list."""
    kwargs = {}
    if names is not None:
        kwargs["filename"] = names
    return mod.RulZDatasetCheck().check(
        images, [min_side], [min_sharpness], [duplicates], [duplicate_distance], **kwargs)


def names_of(out):
    return out[1], out[3]


# ---------- sharpness ----------

def test_sharp_passes_and_blurred_fails(mod):
    sharp = textured(128, 128, seed=1)
    out = run(mod, batch(sharp, blur(sharp, 2.5)), ["sharp", "soft"], min_sharpness=40.0)
    assert out[1] == ["sharp"] and out[3] == ["soft"]
    assert "blurry" in out[4]


def test_score_gap_between_sharp_and_blurred_is_large(mod):
    sharp = textured(128, 128, seed=2)
    assert mod.analyse(sharp, False)["score"] > 10 * mod.analyse(blur(sharp, 2.5), False)["score"]


def test_sharp_subject_on_blurred_background_passes(mod):
    base = textured(256, 256, seed=3)
    soft = blur(base, 4.0)
    mask = torch.zeros(256, 256, 1)
    mask[64:192, 64:192] = 1.0
    portrait = soft * (1 - mask) + base * mask
    blurry_all = soft
    result = run(mod, batch(portrait, blurry_all), ["portrait", "all_blurry"], min_sharpness=40.0)
    assert result[1] == ["portrait"] and result[3] == ["all_blurry"]


def test_score_is_about_the_same_at_two_resolutions(mod):
    # Sharp-edged blocks that cover the same part of the picture at every size.
    g = torch.Generator().manual_seed(4)
    grid = torch.rand(1, 3, 40, 40, generator=g)
    big = F.interpolate(grid, size=(2048, 2048), mode="nearest")
    scores = []
    for side in (2048, 1024, 768):
        small = big if side == 2048 else F.interpolate(big, size=(side, side), mode="area")
        scores.append(mod.analyse(small[0].permute(1, 2, 0).contiguous(), False)["score"])
    assert scores[0] > 5
    assert 0.6 < scores[0] / scores[1] < 1.7
    assert 0.6 < scores[1] / scores[2] < 1.7


def test_score_never_scales_up(mod):
    small = textured(100, 100, seed=5)
    assert mod.analyse(small, False)["score"] > 0
    assert mod._small(small, 512).shape[-2:] == (100, 100)
    assert mod._small(textured(1024, 512, seed=5), 512).shape[-2:] == (512, 256)


def test_alpha_channel_is_ignored(mod):
    rgb = textured(96, 96, seed=6)
    a1 = torch.cat([rgb, torch.ones(96, 96, 1)], dim=-1)
    a2 = torch.cat([rgb, torch.rand(96, 96, 1, generator=torch.Generator().manual_seed(0))], dim=-1)
    assert mod.analyse(a1, False)["score"] == pytest.approx(mod.analyse(a2, False)["score"])
    assert mod.analyse(a1, False)["score"] == pytest.approx(mod.analyse(rgb, False)["score"])


def test_sharpness_off_keeps_blurred(mod):
    flat = blur(textured(128, 128, seed=7), 4.0)
    out = run(mod, batch(flat), ["x"], min_sharpness=0.0)
    assert out[1] == ["x"]


def test_sharp_detail_at_the_right_and_bottom_edge_counts(mod):
    # 512 px: the Laplacian is 510 px wide, so old 64 px tiles stopped at 448.
    grey = torch.full((512, 512), 128.0)
    grey[448:, 448:] = textured(64, 64, seed=21)[..., 0] * 255
    assert mod.focus_score(grey) > 40
    flat = run(mod, batch(torch.full((512, 512, 3), 0.5)), ["flat"], min_sharpness=40.0)
    assert flat[3] == ["flat"]  # a flat picture is still blurry


def _scene(background, subject_share, seed):
    """512x512 picture: a sharp textured square covering `subject_share` of it on `background`."""
    side = int(512 * subject_share ** 0.5)
    img = background.clone()
    o = (512 - side) // 2
    img[o:o + side, o:o + side] = textured(side, side, seed=seed)
    return img


@pytest.mark.parametrize("share", [0.03, 0.05, 0.10])
@pytest.mark.parametrize("kind", ["smooth", "blurred"])
def test_small_sharp_subject_on_a_smooth_or_blurred_background_passes(mod, share, kind):
    if kind == "smooth":
        background = torch.linspace(0.35, 0.6, 512).view(1, 512, 1).expand(512, 512, 3).contiguous()
    else:
        background = blur(textured(512, 512, seed=30), 8.0)
    out = run(mod, batch(_scene(background, share, 31)), ["subject"], min_sharpness=40.0)
    assert out[1] == ["subject"], mod.analyse(_scene(background, share, 31), False)["score"]


# ---------- size ----------

def test_small_image_is_rejected_by_its_shorter_side(mod):
    out = run(mod, batch(textured(128, 128, seed=1), textured(100, 300, seed=2), textured(300, 100, seed=3)),
              ["ok", "wide", "tall"], min_side=120)
    assert out[1] == ["ok"] and out[3] == ["wide", "tall"]
    assert "too small" in out[4] and "100 px" in out[4] and "120 px" in out[4]


def test_size_off_keeps_small_images(mod):
    out = run(mod, batch(textured(20, 20, seed=1)), ["tiny"], min_side=0)
    assert out[1] == ["tiny"]


def test_image_can_fail_size_and_sharpness_together(mod):
    small_blurry = blur(textured(64, 64, seed=8), 3.0)
    out = run(mod, batch(small_blurry), ["x"], min_side=100, min_sharpness=40.0)
    line = out[4].splitlines()[1]
    assert "too small" in line and "blurry" in line
    assert out[4].splitlines()[0] == "1 image: 0 kept, 1 rejected (reasons: 1 blurry, 1 too small)"


# ---------- duplicates ----------

def test_jpeg_resave_resize_and_brighter_copies_are_duplicates(mod):
    base = textured(128, 128, seed=10)
    copies = {
        "jpeg": jpeg(base, 60),
        "half": resized(base, 64, 64),
        "bigger": resized(base, 160, 160),
        "brighter": (base * 1.1).clamp(0, 1),
        "darker": base * 0.92,
    }
    for label, copy in copies.items():
        out = run(mod, batch(base, copy), ["orig", label], duplicates=True)
        assert out[1] == ["orig"] or out[1] == [label], label
        assert len(out[1]) == 1 and len(out[3]) == 1, label
        assert "duplicate of" in out[4], label


def test_different_pictures_are_not_duplicates(mod):
    out = run(mod, batch(textured(128, 128, seed=1), textured(128, 128, seed=2), textured(128, 128, seed=3)),
              ["a", "b", "c"], duplicates=True)
    assert out[1] == ["a", "b", "c"]


def test_different_flat_colours_are_not_duplicates(mod):
    red = torch.zeros(64, 64, 3)
    red[..., 0] = 0.8
    blue = torch.zeros(64, 64, 3)
    blue[..., 2] = 0.8
    out = run(mod, batch(red, blue), ["red", "blue"], duplicates=True)
    assert out[1] == ["red", "blue"]


def test_equal_flat_pictures_are_duplicates(mod):
    grey = torch.full((64, 64, 3), 0.5)
    out = run(mod, batch(grey, grey.clone()), ["one", "two"], duplicates=True)
    assert out[1] == ["one"] and out[3] == ["two"]


def test_different_shape_is_not_a_duplicate(mod):
    base = textured(128, 128, seed=11)
    wide = resized(base, 128, 256)
    out = run(mod, batch(base, wide), ["square", "wide"], duplicates=True)
    assert out[1] == ["square", "wide"]


def test_duplicates_off_keeps_both(mod):
    base = textured(128, 128, seed=12)
    out = run(mod, batch(base, base.clone()), ["a", "b"], duplicates=False)
    assert out[1] == ["a", "b"] and "duplicate" not in out[4]


def test_best_of_a_group_is_kept_whatever_the_order(mod):
    base = textured(160, 160, seed=13)
    small, mid = resized(base, 80, 80), resized(base, 120, 120)
    out = run(mod, batch(small, mid, base), ["small", "mid", "big"], duplicates=True)
    assert out[1] == ["big"] and out[3] == ["small", "mid"]
    lines = out[4].splitlines()
    assert "duplicate of big" in lines[1] and "duplicate of big" in lines[2]


def test_sharper_copy_wins_at_equal_size_and_earlier_wins_a_tie(mod):
    base = textured(128, 128, seed=14)
    soft = blur(base, 1.0)
    out = run(mod, batch(soft, base), ["soft", "sharp"], duplicates=True, duplicate_distance=12)
    assert out[1] == ["sharp"] and out[3] == ["soft"]
    out = run(mod, batch(base, base.clone()), ["first", "second"], duplicates=True)
    assert out[1] == ["first"] and out[3] == ["second"]


def test_a_resaved_jpeg_does_not_replace_the_original(mod):
    """JPEG artifacts can raise the focus score, most on soft pictures; the original comes first and must stay."""
    for seed in range(60, 66):
        base = textured(160, 160, seed=seed)
        out = run(mod, batch(base, jpeg(base, 40)), ["original", "resaved"], duplicates=True)
        assert out[1] == ["original"], out[4]


def test_a_sharper_copy_takes_over_the_whole_group(mod):
    base = textured(128, 128, seed=14)
    soft = blur(base, 1.0)
    out = run(mod, batch(soft, soft.clone(), base), ["soft", "soft2", "sharp"], duplicates=True, duplicate_distance=12)
    assert out[1] == ["sharp"] and out[3] == ["soft", "soft2"]
    assert out[4].count("duplicate of sharp") == 2


def test_duplicates_do_not_chain_through_rejected_images(mod, monkeypatch):
    # A and B differ by 4 bits, B and C by 4, A and C by 8. Limit 5: C is not a copy of A.
    hashes = {40: [0] * 8, 39: [0b00001111] + [0] * 7, 38: [0b11111111] + [0] * 7}

    def fake(frame, want_hash=True):
        h = frame.shape[0]
        return {"h": h, "w": h, "score": 100.0, "hash": np.array(hashes[h], dtype=np.uint8),
                "thumb": np.zeros(192, dtype=np.float32),
                "fine": np.zeros((3, 64, 64), dtype=np.float32)}

    monkeypatch.setattr(mod, "analyse", fake)
    frames = [torch.zeros(1, h, h, 3) for h in (40, 39, 38)]
    out = run(mod, frames, ["A", "B", "C"], duplicates=True, duplicate_distance=5)
    assert out[1] == ["A", "C"] and out[3] == ["B"]
    assert "duplicate of A" in out[4]


def test_only_images_that_pass_other_checks_compete_for_duplicates(mod):
    base = textured(128, 128, seed=15)
    # the big blurry copy is rejected first, so it must not swallow the small sharp one
    big_blurry = blur(resized(base, 192, 192), 3.0)
    small_sharp = base
    out = run(mod, batch(big_blurry, small_sharp), ["big_blurry", "small"], min_sharpness=40.0,
              duplicates=True, duplicate_distance=12)
    assert out[1] == ["small"] and out[3] == ["big_blurry"]
    assert "duplicate" not in out[4]


def _plain_with_subject(seed, x=100, y=100):
    img = torch.full((256, 256, 3), 0.8)
    img[y:y + 57, x:x + 57] = textured(57, 57, seed=seed)  # about 5% of the picture
    return img


def test_same_plain_background_with_a_different_subject_is_not_a_duplicate(mod):
    out = run(mod, batch(_plain_with_subject(40), _plain_with_subject(41)), ["a", "b"], duplicates=True)
    assert out[1] == ["a", "b"]


def test_same_subject_moved_elsewhere_is_not_a_duplicate(mod):
    out = run(mod, batch(_plain_with_subject(42), _plain_with_subject(42, x=30, y=150)), ["a", "b"], duplicates=True)
    assert out[1] == ["a", "b"]


def test_plain_background_copies_with_the_same_subject_are_still_duplicates(mod):
    base = _plain_with_subject(43)
    for copy in (jpeg(base, 40), jpeg(base, 75), resized(base, 128, 128), resized(base, 384, 384),
                 base * 0.9, (base * 1.1).clamp(0, 1)):
        out = run(mod, batch(base, copy), ["a", "b"], duplicates=True)
        assert len(out[1]) == 1, copy.shape


@pytest.mark.parametrize("shift", [2, 4, 6])
def test_a_burst_shot_with_a_small_camera_shift_is_a_duplicate(mod, shift):
    view = textured(260, 260, seed=51, fine=False)
    first, second = view[:256, :256], view[shift // 2:256 + shift // 2, shift:256 + shift]
    out = run(mod, batch(first, second), ["a", "b"], duplicates=True, duplicate_distance=10)
    assert out[1] == ["a"], out[4]


def test_an_empty_image_is_an_error_that_names_it(mod):
    with pytest.raises(ValueError, match="'broken'.*empty"):
        run(mod, [torch.zeros(1, 0, 64, 3)], ["broken"])
    with pytest.raises(ValueError, match="image_002"):
        run(mod, batch(textured(32, 32, seed=1)) + [torch.zeros(1, 64, 0, 3)], ["fine"])


def test_many_images_compare_fast(mod):
    import time
    rng = np.random.default_rng(0)
    n = 2000
    frames = [torch.zeros(1, 8, 8, 3) for _ in range(n)]
    cache = {}

    def fake(frame, want_hash=True):
        i = len(cache)
        cache[i] = 1
        return {"h": 8, "w": 8, "score": 1.0, "hash": rng.integers(0, 256, 8, dtype=np.uint8),
                "thumb": rng.random(192).astype(np.float32),
                "fine": rng.random((3, 64, 64)).astype(np.float32)}

    mod_analyse = mod.analyse
    mod.analyse = fake
    try:
        start = time.time()
        out = run(mod, frames, None, duplicates=True, duplicate_distance=6)
        elapsed = time.time() - start
    finally:
        mod.analyse = mod_analyse
    assert elapsed < 5.0
    assert out[4].startswith("2000 images")


# ---------- order, batches, names ----------

def test_order_of_kept_and_rejected_follows_the_input(mod):
    pics = [textured(128, 128, seed=s) for s in (1, 2, 3, 4)]
    pics[1] = blur(pics[1], 3.0)
    pics[3] = blur(pics[3], 3.0)
    out = run(mod, batch(*pics), ["a", "b", "c", "d"], min_sharpness=40.0)
    assert out[1] == ["a", "c"] and out[3] == ["b", "d"]
    assert [t.shape for t in out[0]] == [(1, 128, 128, 3)] * 2
    assert torch.equal(out[0][1], pics[2].unsqueeze(0)) and torch.equal(out[2][0], pics[1].unsqueeze(0))


def test_batch_frames_are_checked_on_their_own_and_named(mod):
    a, b, c = textured(96, 96, seed=1), blur(textured(96, 96, seed=2), 3.0), textured(96, 96, seed=3)
    item = torch.stack([a, b, c])
    solo = textured(96, 96, seed=4).unsqueeze(0)
    out = run(mod, [item, solo], ["set", "solo"], min_sharpness=40.0)
    assert out[1] == ["set_01", "set_03", "solo"] and out[3] == ["set_02"]
    assert all(t.shape[0] == 1 for t in out[0] + out[2])
    assert "set_02: 96x96 px" in out[4]


def test_missing_names_become_image_numbers_by_position(mod):
    item = torch.stack([textured(64, 64, seed=1), textured(64, 64, seed=2)])
    solo = textured(64, 64, seed=3).unsqueeze(0)
    out = run(mod, [item, solo], names=["named"])
    assert out[1] == ["named_01", "named_02", "image_003"]
    out = run(mod, [item, solo], names=None)
    assert out[1] == ["image_001", "image_002", "image_003"]
    out = run(mod, [item, solo], names=["", "x"])
    assert out[1] == ["image_001", "image_002", "x"]


def test_extra_names_are_ignored_and_fewer_do_not_crash(mod):
    pics = batch(textured(64, 64, seed=1), textured(64, 64, seed=2))
    assert run(mod, pics, ["a", "b", "c", "d"])[1] == ["a", "b"]
    assert run(mod, pics, ["a"])[1] == ["a", "image_002"]
    assert run(mod, pics, [])[1] == ["image_001", "image_002"]


def test_four_channel_input_keeps_all_channels(mod):
    rgba = torch.cat([textured(64, 64, seed=1), torch.rand(64, 64, 1, generator=torch.Generator().manual_seed(1))], -1)
    out = run(mod, batch(rgba), ["a"], min_side=32, min_sharpness=40.0, duplicates=True)
    assert out[0][0].shape == (1, 64, 64, 4)
    assert torch.equal(out[0][0], rgba.unsqueeze(0))


def test_half_precision_input_works(mod):
    img = textured(64, 64, seed=1).half()
    out = run(mod, batch(img), ["h"], min_sharpness=40.0, duplicates=True)
    assert out[1] == ["h"] and out[0][0].dtype == torch.float16


# ---------- outputs ----------

def test_nothing_rejected_blocks_the_rejected_pair(mod):
    out = run(mod, batch(textured(64, 64, seed=1)), ["a"])
    assert out[1] == ["a"]
    assert len(out[2]) == 1 and isinstance(out[2][0], FakeBlocker) and out[2][0].message is None
    assert len(out[3]) == 1 and isinstance(out[3][0], FakeBlocker) and out[3][0].message is None


def test_everything_rejected_blocks_the_kept_pair(mod):
    out = run(mod, batch(textured(64, 64, seed=1), textured(64, 64, seed=2)), ["a", "b"], min_side=500)
    for lst in (out[0], out[1]):
        assert len(lst) == 1 and isinstance(lst[0], FakeBlocker) and lst[0].message is None
    assert out[3] == ["a", "b"] and len(out[2]) == 2


def test_no_images_at_all_blocks_both_pairs(mod):
    out = run(mod, [], None)
    assert all(isinstance(lst[0], FakeBlocker) for lst in out[:4])
    assert out[4].splitlines()[0] == "0 images: 0 kept, 0 rejected"


def test_report_text(mod, capsys):
    good = textured(128, 128, seed=1)
    small = textured(64, 64, seed=2)
    soft = blur(textured(128, 128, seed=3), 3.0)
    out = run(mod, batch(good, small, soft, good.clone()), ["good", "small", "soft", "copy"],
              min_side=100, min_sharpness=40.0, duplicates=True, duplicate_distance=6)
    lines = out[4].splitlines()
    assert lines[0] == "4 images: 1 kept, 3 rejected (reasons: 1 blurry, 1 too small, 1 duplicate)"
    assert len(lines) == 5
    assert lines[1].startswith("good: 128x128 px, sharpness ") and lines[1].endswith(", kept")
    assert "rejected - too small: shorter side is 64 px, needs at least 100 px" in lines[2]
    assert "blurry: sharpness" in lines[3] and "is below 40" in lines[3]
    assert "duplicate of good (difference 0 of 64)" in lines[4]
    printed = capsys.readouterr().out
    assert "[RulZ Dataset Check] " + lines[0] in printed


def test_returned_tensors_share_memory_with_the_input(mod):
    item = torch.stack([textured(64, 64, seed=1), textured(64, 64, seed=2)])
    solo = textured(64, 64, seed=3).unsqueeze(0)
    out = run(mod, [item, solo], ["a", "b"], min_side=200)  # all rejected
    pointers = [t.data_ptr() for t in out[2]]
    frame = item[0].numel() * item.element_size()
    assert pointers == [item.data_ptr(), item.data_ptr() + frame, solo.data_ptr()]
    assert all(t.untyped_storage().data_ptr() in (item.untyped_storage().data_ptr(), solo.untyped_storage().data_ptr())
               for t in out[2])
    kept = run(mod, [item, solo], ["a", "b"])
    assert [t.data_ptr() for t in kept[0]] == pointers


def test_nan_inf_and_out_of_range_values_do_not_crash(mod):
    img = textured(64, 64, seed=1)
    img[5:9, 5:9] = float("nan")
    img[20, :] = float("inf")
    img[30, :] = -float("inf")
    img[40:44] = 7.0
    nan_all = torch.full((64, 64, 3), float("nan"))
    out = run(mod, batch(img, nan_all), ["odd", "nan"], min_side=32, min_sharpness=40.0, duplicates=True)
    assert len(out[0]) + len(out[2]) == 2 or isinstance(out[0][0], FakeBlocker)
    assert out[4].count("\n") == 2
    info = mod.analyse(nan_all, True)
    assert np.isfinite(info["score"]) and np.isfinite(info["thumb"]).all()


def test_interrupt_is_checked_for_every_frame(mod, monkeypatch):
    import comfy.model_management as mm
    calls = []
    monkeypatch.setattr(mm, "throw_exception_if_processing_interrupted", lambda: calls.append(1))
    run(mod, [torch.stack([textured(32, 32, seed=1), textured(32, 32, seed=2)]), textured(32, 32, seed=3).unsqueeze(0)])
    assert len(calls) == 3
    monkeypatch.setattr(mm, "throw_exception_if_processing_interrupted",
                        lambda: (_ for _ in ()).throw(mm.InterruptProcessingException()))
    with pytest.raises(mm.InterruptProcessingException):
        run(mod, batch(textured(32, 32, seed=1)))


# ---------- node definition ----------

def test_mappings_and_output_tuples_agree(mod):
    cls = mod.RulZDatasetCheck
    assert mod.NODE_CLASS_MAPPINGS == {"RulZDatasetCheck": cls}
    assert mod.NODE_DISPLAY_NAME_MAPPINGS == {"RulZDatasetCheck": "RulZ Dataset Check"}
    assert cls.CATEGORY == "RulZnodes" and cls.INPUT_IS_LIST is True and cls.FUNCTION == "check"
    assert cls.RETURN_NAMES == ("images", "filename", "rejected", "rejected_filename", "report")
    assert cls.RETURN_TYPES == ("IMAGE", "STRING", "IMAGE", "STRING", "STRING")
    assert cls.OUTPUT_IS_LIST == (True, True, True, True, False)
    assert len(cls.RETURN_TYPES) == len(cls.RETURN_NAMES) == len(cls.OUTPUT_IS_LIST) == len(cls.OUTPUT_TOOLTIPS)
    assert cls.DESCRIPTION and cls.SEARCH_ALIASES


def test_inputs_and_defaults(mod):
    spec = mod.RulZDatasetCheck.INPUT_TYPES()
    req, opt = spec["required"], spec["optional"]
    assert list(req) == ["images", "min_side", "min_sharpness", "duplicates", "duplicate_distance"]
    assert req["min_side"][1]["default"] == 512 and req["min_side"][1]["min"] == 0
    assert req["min_sharpness"][1]["default"] == 40.0 and req["min_sharpness"][1]["min"] == 0.0
    assert req["duplicates"][1]["default"] is True
    assert req["duplicate_distance"][1]["default"] == 10
    assert opt["filename"][1]["forceInput"] is True
    for name, (_, options) in {**req, **opt}.items():
        assert options.get("tooltip"), name


def test_module_imports_without_comfy_execution(monkeypatch):
    monkeypatch.delitem(sys.modules, "comfy_execution", raising=False)
    monkeypatch.delitem(sys.modules, "comfy_execution.graph_utils", raising=False)
    assert load("dataset_check").RulZDatasetCheck
