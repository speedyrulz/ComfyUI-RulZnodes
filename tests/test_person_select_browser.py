"""Pure / CPU parts of person_select.py and the routes of image_browser.py.

No SAM 3 is run: person_select tests cover the helpers around it and the request
validation of the detect route (every path that answers before a model is needed).
image_browser tests call the route handlers with fake requests on real files.
"""
import asyncio
import base64
import io
import json
import os
import sys
import types
from collections import OrderedDict
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from conftest import load


def symlink(target, link):
    """os.symlink, or skip: Windows needs Developer Mode or admin rights for it."""
    try:
        os.symlink(target, link)
    except (OSError, NotImplementedError) as e:
        pytest.skip(f"cannot create symlinks here: {e}")


def run(coro):
    return asyncio.run(coro)


def body_of(resp):
    return json.loads(resp.text)


# --------------------------------------------------------------------------- person_select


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
    monkeypatch.setattr(mod, "_images", OrderedDict())
    monkeypatch.setattr(mod, "_latest", OrderedDict())
    return mod


def _png(path, w=12, h=7, value=100):
    Image.fromarray(np.full((h, w, 3), value, np.uint8)).save(path)
    return str(path)


def _fake_gpus(monkeypatch, ps, specs, main=0):
    """specs: [(name, pci bus)] for cuda:0, cuda:1, ..."""
    devices = [torch.device("cuda", i) for i in range(len(specs))]
    mm = sys.modules["comfy.model_management"]
    monkeypatch.setattr(mm, "get_all_torch_devices", lambda: devices, raising=False)
    monkeypatch.setattr(mm, "get_torch_device", lambda: devices[main])
    monkeypatch.setattr(
        torch.cuda, "get_device_properties",
        lambda i: SimpleNamespace(name=specs[i][0], pci_bus_id=specs[i][1]),
    )
    return devices


def test_request_id_valid_and_invalid(ps):
    assert ps._request_id({"client": "node-1", "seq": 5}) == ("node-1", 5)
    assert ps._request_id({"client": "node-1", "seq": "7"}) == ("node-1", 7)
    assert ps._request_id({"client": "a" * 64, "seq": 1}) == ("a" * 64, 1)
    # No seq (page from before 1.9.5), garbage seq, or a bad client id: no ordering.
    assert ps._request_id({"client": "n"}) == (None, 0)
    assert ps._request_id({"client": "n", "seq": "x"}) == (None, 0)
    assert ps._request_id({"client": "n", "seq": None}) == (None, 0)
    assert ps._request_id({"seq": 3}) == (None, 0)
    assert ps._request_id({"client": "", "seq": 3}) == (None, 0)
    assert ps._request_id({"client": "a" * 65, "seq": 3}) == (None, 0)
    assert ps._request_id({"client": 12, "seq": 3}) == (None, 0)


def test_request_id_infinite_seq_is_not_an_error(ps):
    # JSON "Infinity" is accepted by json.loads; int(inf) raises OverflowError, which
    # _request_id must treat like any other unusable seq.
    assert ps._request_id({"client": "n", "seq": float("inf")}) == (None, 0)


def test_register_request_keeps_only_newest(ps):
    assert ps._register_request("a", 5) is True
    assert ps._register_request("a", 4) is False  # older than what was seen
    assert ps._register_request("a", 5) is True  # same number is not stale
    assert ps._register_request("a", 6) is True
    assert ps._register_request("b", 1) is True  # other nodes are independent
    assert ps._register_request(None, 0) is True  # no id: always answered
    assert ps._latest["a"] == 6


def test_register_request_remembers_a_bounded_number_of_clients(ps, monkeypatch):
    monkeypatch.setattr(ps, "_CLIENTS_MAX", 3)
    for i in range(6):
        ps._register_request(f"c{i}", i)
    assert list(ps._latest) == ["c3", "c4", "c5"]  # oldest forgotten first


def test_parse_points_accepts_json_and_lists(ps):
    assert ps._parse_points("[[0.1, 0.2], [1, 0]]") == [(0.1, 0.2), (1.0, 0.0)]
    assert ps._parse_points([[0.5, 0.5]]) == [(0.5, 0.5)]
    assert ps._parse_points([("0.25", "0.75")]) == [(0.25, 0.75)]  # numeric strings


@pytest.mark.parametrize("raw", [
    "", "not json", "{", None, 5, "5", '"abc"', '{"a": 1}', "null", "[]", {"x": 1}, b"\xff",
])
def test_parse_points_malformed_input_gives_no_points(ps, raw):
    assert ps._parse_points(raw) == []


def test_parse_points_skips_bad_entries_and_out_of_range(ps):
    raw = [[0.1, 0.1], [2, 0.5], [-0.1, 0.5], [0.5], [], "ab", None, [None, 1], {"0": 1}, ["a", "b"],
           [float("nan"), 0.5], [0.5, float("inf")], [0.9, 0.9, 0.9]]
    assert ps._parse_points(raw) == [(0.1, 0.1), (0.9, 0.9)]


def test_normalize(ps):
    assert ps._normalize(torch.device("cpu")) == torch.device("cpu")
    assert ps._normalize(torch.device("cuda")) == torch.device("cuda", 0)
    assert ps._normalize(torch.device("cuda", 3)) == torch.device("cuda", 3)


def test_devices_without_a_gpu(ps):
    assert not torch.cuda.is_available()
    assert ps._gpus() == {}  # conftest's model_management has no device list: must not raise
    assert ps._device_options() == ["default"]
    for value in (None, "", "   ", "default"):
        assert ps._target_device(value) is None
    assert ps._target_device("NVIDIA Nonexistent") is None  # falls back to the main GPU


def test_gpu_labels_and_target_device(ps, monkeypatch):
    devices = _fake_gpus(monkeypatch, ps, [("RTX A", "0000:01"), ("RTX B", "0000:02")], main=0)
    assert ps._gpus() == {"RTX A": devices[0], "RTX B": devices[1]}
    assert ps._device_options() == ["default", "RTX A", "RTX B"]
    assert ps._target_device("RTX B") == devices[1]
    assert ps._target_device("RTX A") is None  # the main GPU picked by name == default
    assert ps._target_device("cuda:1 - RTX B") == devices[1]  # value saved by 1.9.0/1.9.1
    assert ps._target_device("cuda:0 - Gone") is None


def test_identical_gpus_are_told_apart_by_pci_bus(ps, monkeypatch):
    devices = _fake_gpus(monkeypatch, ps, [("RTX", "0000:09"), ("RTX", "0000:01")])
    gpus = ps._gpus()
    assert gpus == {"RTX (PCI bus 0000:01)": devices[1], "RTX (PCI bus 0000:09)": devices[0]}
    assert ps._target_device("RTX (PCI bus 0000:01)") == devices[1]


def test_prompt_text(ps):
    assert ps._prompt_text("person", 20) == "person:20"
    assert ps._prompt_text("person, dog", 5) == "person:5, dog:5"
    assert ps._prompt_text("  cat ,, ,dog:3 , bird: 7", 9) == "cat:9, dog:3, bird: 7"
    assert ps._prompt_text("", 4) == "person:4"
    assert ps._prompt_text(" , ", 4) == "person:4"
    assert ps._prompt_text("a:1.5", 4) == "a:1.5"


def test_tensor_key_depends_on_dtype_shape_and_content(ps):
    a = torch.arange(6, dtype=torch.float32)
    assert ps._tensor_key(a) == ps._tensor_key(a.clone())
    assert ps._tensor_key(a) != ps._tensor_key(a.view(2, 3))  # shape is part of the key
    assert ps._tensor_key(a) != ps._tensor_key(a.to(torch.float64))
    b = a.clone()
    b[3] += 1
    assert ps._tensor_key(a) != ps._tensor_key(b)
    assert ps._tensor_key(a, b) != ps._tensor_key(b, a)
    # A non-contiguous view hashes like the same values laid out contiguously.
    m = torch.arange(12, dtype=torch.float32).view(3, 4)
    assert ps._tensor_key(m.t()) == ps._tensor_key(m.t().contiguous())


def _random_mask(h, w, seed=0, p=0.4):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(h, w, generator=g) < p


@pytest.mark.parametrize("w", [1, 7, 8, 9, 53])
def test_crop_round_trip(ps, w):
    mask = torch.zeros(37, 60, dtype=torch.bool)
    mask[5:30, 3:3 + w] = _random_mask(25, w, seed=w)
    mask[5, 3] = mask[29, 3 + w - 1] = True  # pin the bounding box
    crop = ps._Crop(mask)
    assert crop.area == int(mask.sum())
    assert (crop.y0, crop.x0, crop.h, crop.w) == (5, 3, 25, w)
    assert crop.bits.shape == (25, (w + 7) // 8)
    assert crop.nbytes == crop.bits.nbytes + 64
    out = torch.zeros_like(mask)
    crop.paste(out)
    assert torch.equal(out, mask)
    for y in range(-1, 38):  # at() inside, outside and on the box edges
        for x in range(-1, 61):
            expected = bool(mask[y, x]) if 0 <= y < 37 and 0 <= x < 60 else False
            assert crop.at(y, x) == expected


def test_crop_paste_ors_into_existing(ps):
    a = torch.zeros(10, 10, dtype=torch.bool)
    a[2:4, 2:4] = True
    b = torch.zeros(10, 10, dtype=torch.bool)
    b[3:6, 3:6] = True
    out = torch.zeros(10, 10, dtype=torch.bool)
    ps._Crop(a).paste(out)
    ps._Crop(b).paste(out)
    assert torch.equal(out, a | b)


def test_crop_sample_matches_indexing(ps):
    mask = _random_mask(40, 70, seed=3)
    mask[:, :10] = False
    mask[:, 60:] = False
    mask[:8] = False
    crop = ps._Crop(mask)
    rows = np.array([0, 5, 8, 9, 20, 39, 20, 12])  # unsorted, repeated, outside the box
    cols = np.array([69, 0, 10, 11, 33, 59, 60, 15, 15])
    expected = mask.numpy()[np.ix_(rows, cols)]
    assert np.array_equal(crop.sample(rows, cols), expected)
    full = ps._Crop(torch.ones(4, 5, dtype=torch.bool))
    assert full.sample(np.arange(4), np.arange(5)).all()


def test_crop_empty_mask(ps):
    crop = ps._Crop(torch.zeros(6, 9, dtype=torch.bool))
    assert crop.area == 0 and crop.h == 0 and crop.w == 0
    assert crop.at(0, 0) is False
    out = torch.zeros(6, 9, dtype=torch.bool)
    crop.paste(out)
    assert not out.any()
    assert not crop.sample(np.arange(6), np.arange(9)).any()


def _candidates(ps, probs, h=10, w=20):
    n = len(probs)
    p = torch.tensor(probs, dtype=torch.float32)
    out = {
        "scores": torch.logit(p)[None],
        "boxes": torch.tensor([[0.0, 0.0, 0.5, 0.5]] * n)[None],
        "masks": torch.zeros(1, n, 3, 3),
    }
    return ps._Candidates(out, h, w)


def test_candidates_kept_threshold_max_det_and_order(ps):
    cand = _candidates(ps, [0.2, 0.9, 0.6, 0.5, 0.95, 0.7])
    assert cand.kept(0.5, 10) == [4, 1, 5, 2]  # strictly over 0.5, most confident first
    assert cand.kept(0.5, 2) == [4, 1]
    assert cand.kept(0.5, 0) == []
    assert cand.kept(0.99, 10) == []
    assert cand.kept(0.0, 10) == [4, 1, 5, 2, 3, 0]
    assert cand.nbytes > 0


def test_candidates_boxes_are_scaled_to_pixels(ps):
    cand = _candidates(ps, [0.9], h=10, w=20)
    assert cand.boxes[0].tolist() == [0.0, 0.0, 10.0, 5.0]  # x * width, y * height


def test_compact_and_from_uint8_round_trip(ps):
    pixels = torch.randint(0, 256, (1, 300, 5, 3), dtype=torch.uint8, generator=torch.Generator().manual_seed(1))
    image = ps._from_uint8(pixels[0])[None]
    assert image.dtype == torch.float32
    assert torch.equal(image, (pixels.float() / 255.0))
    compact = ps._compact(image)
    assert compact.dtype == torch.uint8 and torch.equal(compact, pixels)
    assert torch.equal(ps._from_uint8(compact[0])[None], image)  # exactly the same values back


def test_compact_keeps_float_image_when_not_8_bit(ps):
    image = torch.full((1, 4, 4, 3), 1000.0 / 65535.0)  # a 16-bit grey level
    assert ps._compact(image) is image


def test_cached_image_loads_once_and_reloads_on_change(ps, dirs):
    path = _png(os.path.join(dirs["input"], "a.png"), w=12, h=7, value=100)
    cached, loaded = ps._cached_image(path, "a.png")
    assert loaded is not None and loaded.shape == (1, 7, 12, 3)
    assert (cached.height, cached.width) == (7, 12)
    assert cached.pixels.dtype == torch.uint8
    assert torch.equal(cached.image(), loaded)
    again, loaded2 = ps._cached_image(path, "a.png")
    assert again is cached and loaded2 is None
    # The file changes: the stale entry goes away and the new image is loaded.
    _png(path, w=5, h=3, value=7)
    os.utime(path, (1_000_000_000, os.path.getmtime(path) + 10))
    new, loaded3 = ps._cached_image(path, "a.png")
    assert new is not cached and loaded3 is not None and (new.height, new.width) == (3, 5)
    assert len(ps._images) == 1


def test_trim_cache_caps_total_size_and_keeps_newest(ps, monkeypatch):
    monkeypatch.setattr(ps, "_CACHE_MAX_BYTES", 100)
    for i in range(5):
        ps._images[(f"p{i}", 0)] = SimpleNamespace(nbytes=40)
    ps._trim_cache()
    assert list(ps._images) == [("p3", 0), ("p4", 0)]  # oldest dropped until <= 100
    ps._images.clear()
    ps._images[("only", 0)] = SimpleNamespace(nbytes=10_000)
    ps._trim_cache()
    assert list(ps._images) == [("only", 0)]  # the newest one is always kept


def test_image_path_resolves_inside_known_folders(ps, dirs):
    _png(os.path.join(dirs["input"], "a.png"))
    os.makedirs(os.path.join(dirs["input"], "sub"))
    _png(os.path.join(dirs["input"], "sub", "b.png"))
    _png(os.path.join(dirs["output"], "o.png"))
    assert ps._image_path("a.png") == os.path.join(dirs["input"], "a.png")
    assert ps._image_path("sub/b.png") == os.path.join(dirs["input"], "sub", "b.png")
    assert ps._image_path("o.png [output]") == os.path.join(dirs["output"], "o.png")
    assert ps._image_path("sub/../a.png") == os.path.join(dirs["input"], "a.png")


def test_image_path_cannot_leave_the_folders(ps, dirs, tmp_path):
    secret = tmp_path / "secret.png"
    _png(secret)
    sibling = tmp_path / "input-evil"  # shares the name prefix of "input"
    sibling.mkdir()
    _png(sibling / "x.png")
    for name in ("../secret.png", "sub/../../secret.png", str(secret), "../input-evil/x.png",
                 "../secret.png [output]", str(secret) + " [input]"):
        with pytest.raises(FileNotFoundError):
            ps._image_path(name)
    for bad in (None, 5, "", "   ", [], "missing.png", "."):
        with pytest.raises(FileNotFoundError):
            ps._image_path(bad)


def test_nearest_source_matches_interpolate(ps):
    for size, out in [(10, 10), (10, 4), (1000, 333), (7, 3), (1, 1), (5, 2)]:
        got = ps._nearest_source(size, out)
        assert len(got) == out
        assert got.min() >= 0 and got.max() < size
        ramp = torch.arange(size, dtype=torch.float32).view(1, 1, size, 1)
        want = F.interpolate(ramp, size=(out, 1), mode="nearest").flatten().long().numpy()
        assert np.array_equal(got, want)
    assert np.array_equal(ps._nearest_source(6, 6), np.arange(6))


def _result(ps, masks, h, w):
    cached = SimpleNamespace(height=h, width=w, labels={})
    return {"cached": cached, "masks": [ps._Crop(m) for m in masks], "shown": ("m", (1,), ())}


def _decode_labels(url):
    assert url.startswith("data:image/png;base64,")
    rgb = np.array(Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))))
    return rgb[..., 0].astype(np.int32) | (rgb[..., 1].astype(np.int32) << 8)


def test_labels_url_smaller_mask_is_drawn_on_top(ps):
    big = torch.zeros(20, 30, dtype=torch.bool)
    big[2:18, 2:28] = True
    small = torch.zeros(20, 30, dtype=torch.bool)
    small[5:10, 5:10] = True
    result = _result(ps, [small, big], 20, 30)  # index order must not matter
    url = ps._labels_url(result)
    labels = _decode_labels(url)
    assert labels.shape == (20, 30)
    assert labels[7, 7] == 1  # the small mask, label = index + 1
    assert labels[15, 20] == 2
    assert labels[0, 0] == 0
    assert ps._labels_url(result) is url  # cached for the same masks
    assert result["cached"].labels == {result["shown"]: url}


def test_labels_url_downscales_large_images(ps):
    mask = torch.zeros(1000, 2000, dtype=torch.bool)
    mask[400:600, 800:1200] = True
    result = _result(ps, [mask], 1000, 2000)
    labels = _decode_labels(ps._labels_url(result))
    assert labels.shape == (512, 1024)  # longest side LABEL_MAX_SIDE
    assert labels[256, 512] == 1 and labels[0, 0] == 0
    assert 0.9 < (labels == 1).sum() / (200 * 400 / 4) < 1.1


def test_labels_url_uses_16_bit_labels(ps):
    masks = []
    for i in range(300):  # more than 255 labels need the green byte
        m = torch.zeros(1, 300, dtype=torch.bool)
        m[0, i] = True
        masks.append(m)
    labels = _decode_labels(ps._labels_url(_result(ps, masks, 1, 300)))
    assert labels[0].tolist() == list(range(1, 301))


def test_labels_url_without_masks(ps):
    labels = _decode_labels(ps._labels_url(_result(ps, [], 4, 6)))
    assert labels.shape == (4, 6) and not labels.any()


class _Req:
    def __init__(self, body=None, error=None):
        self._body, self._error = body, error

    async def json(self):
        if self._error:
            raise self._error
        return self._body


def _queue(monkeypatch, running):
    from server import PromptServer
    monkeypatch.setattr(PromptServer.instance, "prompt_queue", SimpleNamespace(currently_running=running))


def test_detect_rejects_unreadable_bodies(ps, monkeypatch):
    _queue(monkeypatch, {})
    for req in (_Req(error=json.JSONDecodeError("bad", "", 0)), _Req(error=ValueError("bad")),
                _Req(body=["not", "an", "object"]), _Req(body="text"), _Req(body=None)):
        resp = run(ps.detect(req))
        assert resp.status == 400
        assert "error" in body_of(resp)


def test_detect_infinite_seq_is_not_a_server_error(ps, monkeypatch):
    _queue(monkeypatch, {})
    resp = run(ps.detect(_Req({"image": "missing.png", "client": "n", "seq": float("inf")})))
    assert resp.status == 404  # treated as "no seq", then the missing image is reported


def test_detect_missing_or_escaping_image_is_404_without_loading_a_model(ps, dirs, tmp_path, monkeypatch):
    _queue(monkeypatch, {})
    monkeypatch.setattr(ps, "_get_model", lambda *a, **k: pytest.fail("model must not be loaded"))
    _png(tmp_path / "secret.png")
    for image in ("nope.png", "../secret.png", str(tmp_path / "secret.png"), None, ""):
        resp = run(ps.detect(_Req({"image": image, "sam3_model": "sam3.safetensors"})))
        assert resp.status == 404, image
        assert "error" in body_of(resp)


def test_detect_stale_request_is_409(ps, monkeypatch):
    _queue(monkeypatch, {})
    ps._register_request("node", 10)
    resp = run(ps.detect(_Req({"image": "x.png", "client": "node", "seq": 9})))
    assert resp.status == 409 and body_of(resp) == {"error": "stale"}


def test_detect_is_busy_while_a_workflow_runs_on_the_main_gpu(ps, monkeypatch):
    _queue(monkeypatch, {"prompt-id": object()})
    resp = run(ps.detect(_Req({"image": "x.png", "client": "node", "seq": 1})))
    assert resp.status == 409 and body_of(resp) == {"error": "busy"}


def test_detect_survives_bad_numeric_fields(ps, dirs, monkeypatch):
    _queue(monkeypatch, {})
    resp = run(ps.detect(_Req({"image": "x.png", "max_detections": "many"})))
    assert resp.status in (400, 500) and "error" in body_of(resp)  # never an unhandled exception


def test_checkpoint_raises_stale_and_busy(ps, monkeypatch):
    _queue(monkeypatch, {"p": 1})
    ps._tls.request = None
    ps._checkpoint()  # the node itself: never interrupted
    ps._register_request("n", 5)
    try:
        ps._tls.request = ("n", 4, False)
        with pytest.raises(ps._Stale):
            ps._checkpoint()
        ps._tls.request = ("n", 5, False)
        ps._checkpoint()  # newest request, not on the main GPU: runs
        ps._tls.request = ("n", 5, True)
        with pytest.raises(ps._Busy):
            ps._checkpoint()
    finally:
        ps._tls.request = None


def test_validate_inputs_and_is_changed(ps, dirs):
    node = ps.RulZPersonSelect
    path = _png(os.path.join(dirs["input"], "a.png"))
    assert node.VALIDATE_INPUTS("a.png") is True
    assert node.VALIDATE_INPUTS("a.png", device="anything now missing") is True  # device is never rejected
    msg = node.VALIDATE_INPUTS("gone.png")
    assert isinstance(msg, str) and "gone.png" in msg
    first = node.IS_CHANGED("a.png", prompt="x")
    assert first == node.IS_CHANGED("a.png", prompt="other")  # only the file content counts
    _png(path, value=1)
    assert node.IS_CHANGED("a.png") != first


# --------------------------------------------------------------------------- image_browser


@pytest.fixture
def ib(monkeypatch):
    mod = load("image_browser")
    monkeypatch.setattr(mod, "_thumb_cache", OrderedDict())
    return mod


class _FromThisPC:
    headers = {"Host": "127.0.0.1:8188"}
    transport = types.SimpleNamespace(get_extra_info=lambda name: ("127.0.0.1", 8188))


class _Get(_FromThisPC):
    def __init__(self, headers=None, **query):
        self.rel_url = SimpleNamespace(query=query)
        self.headers = {**_FromThisPC.headers, **(headers or {})}


def _img(path, size=(8, 8), mode="RGB", value=50):
    Image.new(mode, size, value if mode != "RGB" else (value, value, value)).save(path)
    return str(path)


def _list(ib, path):
    return run(ib.list_directory(_Get(path=path)))


def test_list_directory_filters_and_sorts_naturally(ib, tmp_path):
    root = tmp_path / "pics"
    root.mkdir()
    for name in ("img10.png", "img2.png", "Img1.JPG", "notes.txt", ".hidden.png", "$skip.png", "clip.mp4"):
        if name.endswith((".png", ".JPG")):
            _img(root / name)
        else:
            (root / name).write_text("x")
    for d in ("b", "a10", "a2", ".git", "$RECYCLE.BIN"):
        (root / d).mkdir()
    symlink(root / "missing", root / "broken.png")  # unreadable entry must not break the listing
    resp = _list(ib, str(root))
    data = body_of(resp)
    assert resp.status == 200
    assert data["path"] == str(root) and data["parent"] == str(tmp_path)
    assert [d["name"] for d in data["dirs"]] == ["a2", "a10", "b"]
    assert [i["name"] for i in data["images"]] == ["Img1.JPG", "img2.png", "img10.png"]
    first = data["images"][0]
    assert first["path"] == str(root / "Img1.JPG") and first["size"] == (root / "Img1.JPG").stat().st_size
    assert first["mtime"] == int((root / "Img1.JPG").stat().st_mtime)


def test_list_directory_errors_and_path_cleaning(ib, tmp_path, monkeypatch):
    (tmp_path / "f.png").write_bytes(b"x")
    assert _list(ib, str(tmp_path / "nope")).status == 404
    assert _list(ib, str(tmp_path / "f.png")).status == 404  # a file is not a folder
    root = tmp_path / "pics"
    root.mkdir()
    _img(root / "a.png")
    for typed in (f'"{root}"', f"'{root}'", f"  {root}/  ", f"{root}/../pics", f"{root}/sub/.."):
        assert body_of(_list(ib, typed))["path"] == str(root), typed
    monkeypatch.setenv("USERPROFILE" if os.name == "nt" else "HOME", str(tmp_path))
    assert body_of(_list(ib, "~/pics"))["path"] == str(root)


def test_list_directory_root(ib):
    data = body_of(_list(ib, ""))
    assert data["parent"] is None and "dirs" in data and "images" in data
    # Above a drive of Windows is the list of drives, which has no path.
    top = "" if os.name == "nt" else "/"
    assert body_of(_list(ib, "/"))["parent"] == ("" if os.name == "nt" else None)
    assert body_of(run(ib.list_directory(_Get())))["path"] == top  # no path given


def test_clean_path_and_is_image(ib):
    assert ib._clean_path(None) == "" and ib._clean_path('  ""  ') == ""
    assert ib._clean_path("/a/b/../c") == os.path.abspath("/a/c")
    assert ib._is_image("x.PNG") and ib._is_image("/a/b.jpeg") and ib._is_image("c.webp")
    assert not ib._is_image("x.txt") and not ib._is_image("png") and not ib._is_image("x.png.txt")


def _thumb(ib, path):
    return run(ib.thumbnail(_Get(path=path)))


def test_thumbnail_is_a_small_jpeg(ib, tmp_path):
    path = _img(tmp_path / "big.png", size=(1000, 500))
    resp = _thumb(ib, path)
    assert resp.status == 200 and resp.content_type == "image/jpeg"
    assert "max-age" in resp.headers["Cache-Control"]
    out = Image.open(io.BytesIO(resp.body))
    assert out.format == "JPEG" and out.size == (384, 192)
    small = Image.open(io.BytesIO(_thumb(ib, _img(tmp_path / "small.png", size=(40, 20))).body))
    assert small.size == (40, 20)  # never enlarged


def test_thumbnail_handles_other_modes_and_exif(ib, tmp_path):
    rgba = Image.new("RGBA", (30, 20), (255, 0, 0, 128))
    rgba.save(tmp_path / "a.png")
    pal = Image.new("P", (30, 20), 3)
    pal.save(tmp_path / "p.png")
    grey16 = Image.fromarray(np.linspace(0, 65535, 30 * 20, dtype=np.uint16).reshape(20, 30))
    grey16.save(tmp_path / "g.png")
    for name in ("a.png", "p.png", "g.png"):
        resp = _thumb(ib, str(tmp_path / name))
        assert resp.status == 200, name
        assert Image.open(io.BytesIO(resp.body)).mode == "RGB"
    # 16-bit greyscale must be scaled, not clipped to white.
    grey = np.array(Image.open(io.BytesIO(_thumb(ib, str(tmp_path / "g.png")).body)))
    assert grey.min() < 40 and grey.max() > 215 and not (grey > 250).all()
    # An EXIF "rotate 90" tag turns a 30x20 picture into a 20x30 thumbnail.
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.new("RGB", (30, 20), (9, 9, 9)).save(tmp_path / "r.jpg", exif=exif)
    assert Image.open(io.BytesIO(_thumb(ib, str(tmp_path / "r.jpg")).body)).size == (20, 30)


def test_thumbnail_refuses_what_is_not_an_image_file(ib, tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("top secret")
    symlink(secret, tmp_path / "evil.png")  # an image name pointing at a text file
    (tmp_path / "dir.png").mkdir()
    (tmp_path / "broken.png").write_bytes(b"not an image")
    for path in ("", str(secret), str(tmp_path / "missing.png"), str(tmp_path / "dir.png"),
                 str(tmp_path / "x" / ".." / "secret.txt"), "../../etc/passwd"):
        assert _thumb(ib, path).status == 404, path
    for path in (str(tmp_path / "evil.png"), str(tmp_path / "broken.png")):
        resp = _thumb(ib, path)
        assert resp.status == 500 and b"secret" not in (resp.body or b"")


def test_thumbnail_cache_hits_changes_and_cap(ib, tmp_path, monkeypatch):
    path = _img(tmp_path / "a.png", value=10)
    first = ib._make_thumb(path)
    assert ib._make_thumb(path) is first  # served from the cache
    monkeypatch.setattr(Image, "open", lambda *a, **k: pytest.fail("cache hit must not decode"))
    assert ib._make_thumb(path) is first
    monkeypatch.undo()
    os.utime(path, (1_000_000_000, os.path.getmtime(path) + 100))
    assert ib._make_thumb(path) is not first  # a new mtime is a new entry
    monkeypatch.setattr(ib, "_THUMB_CACHE_MAX", 3)
    for i in range(6):
        ib._make_thumb(_img(tmp_path / f"n{i}.png", value=i))
    assert len(ib._thumb_cache) == 3
    assert [k[0] for k in ib._thumb_cache] == [str(tmp_path / f"n{i}.png") for i in (3, 4, 5)]


class _Post(_FromThisPC):
    def __init__(self, body=None, error=None, headers=None):
        self._body, self._error = body, error
        self.headers = {**_FromThisPC.headers, **(headers or {})}

    async def json(self):
        if self._error:
            raise self._error
        return self._body


def _import(ib, body):
    return run(ib.import_images(_Post(body)))


def test_import_route_validates_the_body(ib, dirs):
    assert _import(ib, None).status == 400
    for body in ({}, {"paths": "a.png"}, {"paths": [1]}, {"paths": ["a.png", None]}, {"paths": {"a": 1}}, ["a.png"]):
        resp = run(ib.import_images(_Post(body)))
        assert resp.status == 400, body
    assert run(ib.import_images(_Post(error=ValueError("bad json")))).status == 400
    ok = _import(ib, {"paths": []})
    assert ok.status == 200 and body_of(ok) == {"files": [], "errors": []}


def test_import_route_copies_and_reports_errors(ib, dirs, tmp_path):
    src = _img(tmp_path / "cat.png")
    note = tmp_path / "note.txt"
    note.write_text("x")
    resp = _import(ib, {"paths": [src, str(note), str(tmp_path / "missing.png"), str(tmp_path)]})
    data = body_of(resp)
    assert resp.status == 200 and data["files"] == ["cat.png"]
    assert len(data["errors"]) == 3 and data["errors"][0].startswith("note.txt:")
    assert sorted(os.listdir(dirs["input"])) == ["cat.png"]
    assert (tmp_path / "note.txt").read_text() == "x"


def test_import_never_writes_outside_the_input_folder(ib, dirs, tmp_path):
    evil = tmp_path / "evil"
    (evil / "sub").mkdir(parents=True)
    src = _img(evil / "sub" / "x.png")
    tricky = f"{evil}/sub/../sub/x.png"
    result = ib._import_all([src, tricky, str(evil / "sub" / ".." / ".." / "evil" / "sub" / "x.png")])
    assert result["files"] == ["x.png", "x.png", "x.png"] and result["errors"] == []
    assert os.listdir(dirs["input"]) == ["x.png"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["evil", "input", "output", "temp", "user"]
    assert not any(n.startswith(".rulz-import-") for n in os.listdir(dirs["input"]))


def test_import_of_a_file_already_in_input_is_not_copied(ib, dirs):
    os.makedirs(os.path.join(dirs["input"], "sub"))
    inside = _img(os.path.join(dirs["input"], "sub", "a.png"))
    assert ib._import_one(inside, dirs["input"]) == "sub/a.png"
    assert ib._import_one(os.path.join(dirs["input"], "sub", "..", "sub", "a.png"), dirs["input"]) == "sub/a.png"
    assert os.listdir(dirs["input"]) == ["sub"] and os.listdir(os.path.join(dirs["input"], "sub")) == ["a.png"]


def test_import_folder_sharing_the_input_name_prefix_is_outside(ib, dirs, tmp_path):
    other = tmp_path / "input-more"
    other.mkdir()
    src = _img(other / "p.png")
    assert ib._import_one(src, dirs["input"]) == "p.png"
    assert os.path.isfile(os.path.join(dirs["input"], "p.png"))  # copied, not referenced in place


def test_import_name_collision_gets_a_number(ib, dirs, tmp_path):
    a = tmp_path / "a"
    b = tmp_path / "b"
    a.mkdir()
    b.mkdir()
    one = _img(a / "p.png", value=10)
    two = _img(b / "p.png", value=200)
    assert ib._import_all([one, two, two, one])["files"] == ["p.png", "p (1).png", "p (1).png", "p.png"]
    assert sorted(os.listdir(dirs["input"])) == ["p (1).png", "p.png"]


def test_import_refuses_non_images(ib, dirs, tmp_path):
    (tmp_path / "x.txt").write_text("hi")
    (tmp_path / "folder.png").mkdir()
    for src in ("", "   ", str(tmp_path / "x.txt"), str(tmp_path / "folder.png"), str(tmp_path / "none.png"), "/etc/passwd"):
        with pytest.raises(FileNotFoundError):
            ib._import_one(src, dirs["input"])
    assert os.listdir(dirs["input"]) == []


def test_import_does_not_copy_a_non_image_through_an_image_named_symlink(ib, dirs, tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("top secret")
    symlink(secret, tmp_path / "innocent.png")
    result = ib._import_all([str(tmp_path / "innocent.png")])
    leaked = [n for n in os.listdir(dirs["input"])
              if os.path.isfile(os.path.join(dirs["input"], n))
              and open(os.path.join(dirs["input"], n), "rb").read() == b"top secret"]
    assert not leaked, "the contents of a non-image file were copied into the input folder"
    assert result["files"] == []
