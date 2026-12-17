"""Audit of 2026-12-17: work the nodes no longer repeat. Each test checks the saving and that the
result is the same as before."""
import hashlib
import os

import pytest
import torch

from conftest import load

deskin_mod = load("deskin_texture")
cache = load("llm_cache")
batch_mod = load("load_image_batch")
utils = load("image_utils")
stitch_mod = load("mask_stitch")


# ---------------------------------------------------------------- DeskinTexture
def _counting(monkeypatch, name):
    calls = []
    original = getattr(deskin_mod, name)

    def counted(*args, **kwargs):
        calls.append(args[:2])
        return original(*args, **kwargs)
    monkeypatch.setattr(deskin_mod, name, counted)
    return calls


@pytest.mark.parametrize("edge_protect", [0.0, 4.0])
def test_deskin_builds_each_filter_once_per_run(monkeypatch, edge_protect):
    torch.manual_seed(0)
    x = torch.rand(4, 3, 96, 96)
    kw = dict(period_px=6.0, grain=0.0, mask_mode="whole_image", edge_protect=edge_protect)
    whole = deskin_mod.deskin(x, **kw)[0]
    grid, band = _counting(monkeypatch, "grid_notch_filter"), _counting(monkeypatch, "band_reject_filter")
    chunked = deskin_mod.deskin(x, chunk=1, **kw)[0]
    assert len(grid) == 1 and len(band) == 1  # was once per chunk (and per pass)
    assert torch.allclose(chunked, whole, atol=1e-6)


def test_deskin_filters_without_a_cache_are_unchanged():
    torch.manual_seed(1)
    x = torch.rand(1, 3, 40, 52)
    filters = {}
    assert torch.equal(deskin_mod.apply_grid_notch(x, 0.8), deskin_mod.apply_grid_notch(x, 0.8, filters))
    assert torch.equal(deskin_mod.band_reject(x, 0.2, 0.5, 1.0), deskin_mod.band_reject(x, 0.2, 0.5, 1.0, filters))
    assert len(filters) == 2


# ---------------------------------------------------------------- answer cache
@pytest.fixture
def store(dirs, monkeypatch):
    monkeypatch.setattr(cache, "_known", None)
    return os.path.join(dirs["user"], "rulznodes", "llm_cache")


def _sizes(folder):
    return sum(os.path.getsize(os.path.join(d, n)) for d, _, names in os.walk(folder) for n in names)


def test_cache_walks_the_folder_only_when_the_limit_is_near(store, monkeypatch):
    walks = []
    original = cache._trim
    monkeypatch.setattr(cache, "_trim", lambda limit=None: walks.append(1) or original(limit))
    for seed in range(50):
        cache.put(cache.make_key("n", [], seed=seed), "x" * 100, "", "ok")
    assert len(walks) == 1  # the first answer counts the folder; the rest add their size


def test_cache_still_keeps_under_the_limit(store, monkeypatch):
    monkeypatch.setattr(cache, "MAX_BYTES", 3000)
    for seed in range(40):
        cache.put(cache.make_key("n", [], seed=seed), "x" * 200, "", "ok")
        assert _sizes(store) <= 3000
    assert os.path.exists(cache._path(cache.make_key("n", [], seed=39)))  # the newest is kept


# ---------------------------------------------------------------- Simple Load Image Batch
def test_batch_validation_does_not_list_the_whole_folder(tmp_path, monkeypatch):
    for i in range(5):
        (tmp_path / f"img{i}.png").write_bytes(b"")
    seen = []
    original = batch_mod._iter_images

    def counted(*args):
        for name in original(*args):
            seen.append(name)
            yield name
    monkeypatch.setattr(batch_mod, "_iter_images", counted)
    assert batch_mod.LoadImageBatchSimple.VALIDATE_INPUTS(str(tmp_path), False, True) is True
    assert len(seen) == 1


def test_batch_validation_still_finds_images_only_where_asked(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a.png").write_bytes(b"")
    (tmp_path / "notes.txt").write_bytes(b"")
    check = batch_mod.LoadImageBatchSimple.VALIDATE_INPUTS
    assert check(str(tmp_path), False, True, recursive=False).startswith("No images found")
    assert check(str(tmp_path), False, True, recursive=True) is True
    assert batch_mod._list_images(str(tmp_path), recursive=True) == ["sub/a.png"]


# ---------------------------------------------------------------- file hashing
def test_hash_file_matches_hashing_the_whole_file(tmp_path):
    data = os.urandom(3 * 1024 * 1024 + 17)
    path = tmp_path / "big.bin"
    path.write_bytes(data)
    assert utils.hash_file(hashlib.sha256(), str(path)).hexdigest() == hashlib.sha256(data).hexdigest()


def test_load_image_change_key_is_unchanged(dirs):
    heic = load("load_image_heic")
    data = os.urandom(5000)
    with open(os.path.join(dirs["input"], "a.png"), "wb") as f:
        f.write(data)
    # The same value as before the hashing was chunked, so no cached result is invalidated by the update.
    assert heic.LoadImageWithFilenameHEIC.IS_CHANGED("a.png") == hashlib.sha256(data).digest().hex()


# ---------------------------------------------------------------- Save Image
def test_save_image_serializes_the_workflow_once_per_batch(dirs, monkeypatch):
    mod = load("save_image")
    dumps = []
    original = mod.json.dumps
    monkeypatch.setattr(mod.json, "dumps", lambda *a, **k: dumps.append(1) or original(*a, **k))
    for fmt in ("png", "jpeg"):
        dumps.clear()
        mod.RulZSaveImage().save(torch.rand(6, 8, 8, 3), filename=f"b_{fmt}", format=fmt,
                                 prompt={"1": {}}, extra_pnginfo={"workflow": {"nodes": []}})
        assert len(dumps) == 2  # prompt + workflow, not 12


# ---------------------------------------------------------------- Mask Stitch
def _crops(n, w=80):
    torch.manual_seed(2)
    boxes = [{"x0": 5 + 12 * i, "y0": 4, "x1": 20 + 12 * i, "y1": 30, "width": w, "height": 60} for i in range(n)]
    edits = [torch.rand(1, 26, 15, 3) for _ in range(n)]
    masks = [torch.rand(1, 26, 15) for _ in range(n)]
    return boxes, edits, masks


def test_combine_list_pastes_in_place_with_the_same_result():
    original = torch.rand(1, 60, 80, 3)
    before = original.clone()
    boxes, edits, masks = _crops(5)
    images, blend = stitch_mod.RulZMaskStitch().stitch([original], edits, boxes, mask=masks, combine_list=(True,))
    expected, total = original, None
    for box, edit, mask in zip(boxes, edits, masks):
        expected, m = stitch_mod._stitch_one(expected, edit, box, mask=mask)
        total = m if total is None else torch.maximum(total, m)
    assert torch.equal(images[0], expected) and torch.equal(blend[0], total)
    assert torch.equal(original, before)  # the input image is never written to


def test_combine_list_with_a_batch_edit_after_a_single_frame():
    original = torch.rand(1, 60, 80, 3)
    boxes, edits, masks = _crops(2)
    edits[1] = torch.rand(3, 26, 15, 3)  # expands the one-frame image to three frames on the second paste
    images, _ = stitch_mod.RulZMaskStitch().stitch([original], edits, boxes, mask=masks, combine_list=(True,))
    assert images[0].shape[0] == 3
    first, _ = stitch_mod._stitch_one(original, edits[0], boxes[0], mask=masks[0])
    second, _ = stitch_mod._stitch_one(first, edits[1], boxes[1], mask=masks[1])
    assert torch.equal(images[0], second)
