"""The image loaders and the Image Browser: progress of the folder loader, damaged and oddly named files, cancelling,
thumbnails, and the frontend's image list (run in Node.js with stand-ins for ComfyUI's page)."""
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw, ImageFile, UnidentifiedImageError

from conftest import DIRS, InterruptProcessingException, load

WEB = Path(__file__).resolve().parents[1] / "web"
WINDOWS = os.name == "nt"  # Windows drops a space at the end of a folder name
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js to run the frontend code")


class _Progress:
    """Stand-in for comfy.utils.ProgressBar."""
    bars = []

    def __init__(self, total):
        self.total, self.current = total, 0
        self.bars.append(self)

    def update(self, value):
        self.current += value


@pytest.fixture(autouse=True)
def progress(monkeypatch):
    monkeypatch.setattr(_Progress, "bars", [])
    monkeypatch.setattr(sys.modules["comfy.utils"], "ProgressBar", _Progress, raising=False)
    return _Progress.bars


def _png(path, value=50, size=(4, 4)):
    Image.fromarray(np.full((size[1], size[0], 3), value, np.uint8)).save(path)


# ---------------------------------------------------------------- Simple Load Image Batch: where to go on
@pytest.fixture
def batch(tmp_path, monkeypatch):
    mod = load("load_image_batch")
    monkeypatch.setattr(mod, "STATE_FILE", str(tmp_path / "state" / "batch_state.json"))
    monkeypatch.setattr(mod, "_LEGACY_STATE_FILE", str(tmp_path / "no-legacy.json"))
    for name in ("_unsaved", "_known", "_blind"):
        monkeypatch.setattr(mod, name, {}, raising=False)
    folder = tmp_path / "pics"
    folder.mkdir()
    for i in range(1, 11):
        _png(folder / f"img{i}.png")

    def run(n=1, loop=False, reset=False, recursive=False):
        node = mod.LoadImageBatchSimple()
        return [node.load(str(folder), reset, loop, recursive)["result"][1] for _ in range(n)]

    run.mod, run.folder, run.state = mod, folder, tmp_path / "state" / "batch_state.json"
    return run


def _names(*numbers):
    return [f"img{i}.png" for i in numbers]


def test_finished_files_taken_out_of_the_folder_skip_nothing(batch):
    assert batch(5) == _names(1, 2, 3, 4, 5)
    for name in _names(1, 2, 3):
        (batch.folder / name).unlink()
    assert batch(2) == _names(6, 7)
    for name in _names(4, 5, 6, 7):  # also when the last one is gone
        (batch.folder / name).unlink()
    assert batch(3) == _names(8, 9, 10)


def test_moving_each_file_out_after_its_run_loads_every_file_once(batch):
    seen = []
    while any(batch.folder.iterdir()):
        seen += batch(1, loop=True)
        (batch.folder / seen[-1]).unlink()
    assert seen == _names(*range(1, 11))


def test_files_added_before_the_place_do_not_repeat_an_image(batch):
    assert batch(2) == _names(1, 2)
    _png(batch.folder / "a.png")
    assert batch(1) == _names(3)


def test_a_file_added_right_after_the_last_one_is_loaded_next(batch):
    assert batch(2) == _names(1, 2)
    _png(batch.folder / "img2b.png")
    assert batch(2) == ["img2b.png", "img3.png"]


def test_renaming_finished_files_does_not_load_them_again(batch):
    # "img1_done.png" sorts right after "img1.png", so looking only at the last name would load it over and over.
    seen = []
    for _ in range(3):
        seen += batch(1)
        stem = seen[-1][:-4]
        (batch.folder / seen[-1]).rename(batch.folder / f"{stem}_done.png")
    assert seen == _names(1, 2, 3)


def test_last_and_next_file_both_gone(batch):
    assert batch(3) == _names(1, 2, 3)
    for name in _names(3, 4):
        (batch.folder / name).unlink()
    assert batch(1) == _names(5)


def test_wrapping_and_new_files_at_the_end(batch):
    assert batch(11, loop=True) == _names(*range(1, 11), 1)
    assert batch(9, loop=True)[-1] == "img10.png"
    _png(batch.folder / "img11.png")  # added after a finished pass: not seen yet, so it comes before the next pass
    assert batch(2, loop=True) == _names(11, 1)


def test_a_new_set_of_files_after_a_finished_pass_starts_at_its_first(batch):
    batch(10, loop=True)
    for name in _names(*range(1, 11)):
        (batch.folder / name).unlink()
    for name in ("a.png", "z1.png", "z2.png"):
        _png(batch.folder / name)
    assert batch(3, loop=True) == ["a.png", "z1.png", "z2.png"]


def test_the_end_without_loop_and_a_switch_of_loop(batch):
    assert batch(12)[-3:] == _names(10, 10, 10)  # stays on the last image
    _png(batch.folder / "img11.png")
    assert batch(1) == _names(11)
    assert batch(1, loop=True) == _names(1)
    # A pass that ended with loop on starts again from the first image, also with loop switched off then.
    batch(10, loop=True)
    assert batch(1, loop=False) == _names(1)


def test_reset_and_recursive_keep_working(batch):
    sub = batch.folder / "b"
    sub.mkdir()
    _png(sub / "x1.png")
    _png(sub / "x2.png")
    assert batch(3) == _names(1, 2, 3)
    assert batch(2, recursive=True) == ["b/x1.png", "b/x2.png"]
    (sub / "x1.png").unlink()
    (sub / "x2.png").unlink()
    assert batch(1, recursive=True) == _names(1)
    assert batch(2, reset=True) == _names(1, 1)
    assert batch(1) == _names(2)


def test_progress_of_older_versions_and_edited_positions(batch):
    key = os.path.abspath(batch.folder)
    batch.state.parent.mkdir()
    batch.state.write_text(json.dumps({key: 4}), encoding="utf-8")  # as older versions saved it
    assert batch(1) == _names(5)
    saved = json.loads(batch.state.read_text(encoding="utf-8"))
    assert saved[key] == 5  # an older version can go on from here
    saved[key] = 8  # an older version ran since, or somebody edited the position
    batch.state.write_text(json.dumps(saved), encoding="utf-8")
    assert batch(1) == _names(9)


@pytest.mark.parametrize("names", ["x", ["img1.png"], {}, {"index": 4}, {"index": 4, "last": 7, "next": 8}])
def test_damaged_names_fall_back_to_the_position(batch, names):
    key = os.path.abspath(batch.folder)
    batch.state.parent.mkdir()
    batch.state.write_text(json.dumps({key: 4, key + "|names": names}), encoding="utf-8")
    assert batch(1) == _names(5)


# ---------------------------------------------------------------- progress that cannot be saved
def _cannot_write(monkeypatch, mod):
    def refuse(*args, **kwargs):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(mod.tempfile, "mkstemp", refuse)


def test_a_progress_file_that_cannot_be_written_still_moves_on(batch, monkeypatch):
    with monkeypatch.context() as m:
        _cannot_write(m, batch.mod)
        assert batch(3) == _names(1, 2, 3)
        out = batch.mod.LoadImageBatchSimple().load(str(batch.folder), False, False)
        assert out["result"][1] == "img4.png"
        assert "progress is not saved" in out["ui"]["text"][0]
        assert not batch.state.exists()
    # Writing works again: the place is kept, saved, and the note is gone.
    out = batch.mod.LoadImageBatchSimple().load(str(batch.folder), False, False)
    assert out["result"][1] == "img5.png" and "not saved" not in out["ui"]["text"][0]
    assert json.loads(batch.state.read_text(encoding="utf-8"))[os.path.abspath(batch.folder)] == 5
    assert batch.mod._unsaved == {}


def test_a_progress_file_that_cannot_be_read_still_moves_on(batch, monkeypatch):
    monkeypatch.setattr(batch.mod, "_load_state", lambda: None)
    assert batch(3) == _names(1, 2, 3)
    assert not batch.state.exists()  # and it is not overwritten


@pytest.mark.parametrize("restarted", [False, True])
def test_one_failed_read_of_the_progress_file_does_not_lose_the_place(batch, monkeypatch, restarted):
    assert batch(4) == _names(1, 2, 3, 4)
    if restarted:  # nothing is remembered: this run cannot know the place, but it must not become the saved one
        batch.mod._known.clear()
    with monkeypatch.context() as m:
        m.setattr(batch.mod, "_load_state", lambda: None)
        assert batch(2) == (_names(1, 2) if restarted else _names(5, 6))
    assert batch(2) == (_names(5, 6) if restarted else _names(7, 8))


def test_other_files_without_loop_start_at_the_first(batch):
    assert batch(3) == _names(1, 2, 3)
    for i in range(1, 11):  # all of them sort before the last one that was loaded
        os.rename(batch.folder / f"img{i}.png", batch.folder / f"cat{i}.png")
    assert batch(3) == ["cat1.png", "cat2.png", "cat3.png"]


def test_the_end_without_loop_stays_when_only_a_few_files_are_deleted(batch):
    batch(10)
    for i in (1, 10):
        os.remove(batch.folder / f"img{i}.png")
    assert batch(2) == _names(9, 9)


def test_a_new_folder_goes_on_after_a_first_run_that_could_not_read_the_progress(batch, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(batch.mod, "_load_state", lambda: None)
        assert batch(1) == _names(1)
    batch.state.parent.mkdir(exist_ok=True)
    batch.state.write_text("{}", encoding="utf-8")
    assert batch(2) == _names(2, 3)


def test_a_folder_from_a_connected_node_passes_the_check(batch, tmp_path):
    node = batch.mod.LoadImageBatchSimple  # ComfyUI passes None for a connected input
    assert node.VALIDATE_INPUTS(None) is True
    (tmp_path / "outer").mkdir()
    batch.folder.rename(tmp_path / "outer" / "pics")
    assert node.VALIDATE_INPUTS(str(tmp_path / "outer"), None) is True
    assert "No images found" in node.VALIDATE_INPUTS(str(tmp_path / "outer"), False)
    with pytest.raises(FileNotFoundError, match="Directory not found: .*gone"):
        node().load(str(tmp_path / "gone"), False, False)


def test_a_damaged_image_is_passed_when_progress_cannot_be_saved(batch, monkeypatch):
    (batch.folder / "img1.png").write_bytes(b"not a png")
    _cannot_write(monkeypatch, batch.mod)
    with pytest.raises(RuntimeError, match="moves on to the next image"):
        batch(1)
    assert batch(1) == _names(2)


# ---------------------------------------------------------------- file names the console cannot print
def test_a_name_the_console_cannot_print_does_not_fail_the_run(batch, monkeypatch):
    name = "b_\u65e5\u672c\u8a9e.png"
    for i in range(1, 11):
        (batch.folder / f"img{i}.png").unlink()
    _png(batch.folder / name)
    console = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", console)
    assert batch(1) == [name]
    console.flush()
    assert b"1/1: b_\\u65e5\\u672c\\u8a9e.png" in console.buffer.getvalue()


def test_say_prints_ordinary_text_unchanged(capsys, monkeypatch):
    say = load("image_utils").say
    say("[x] 1/2: \u65e5\u672c \u00e9.png")
    assert capsys.readouterr().out == "[x] 1/2: \u65e5\u672c \u00e9.png\n"
    say("Caf\udce9.png")  # a name that is not valid UTF-8
    assert capsys.readouterr().out == "Caf\\udce9.png\n"
    monkeypatch.setattr(sys, "stdout", None)  # no console at all
    say("x")


# ---------------------------------------------------------------- HEIC files that were not copied completely
def _comfy_pillow(fn, arg):
    """ComfyUI's node_helpers.pillow: a second try in Pillow's lenient mode."""
    previous = None
    try:
        return fn(arg)
    except (OSError, UnidentifiedImageError, ValueError):
        previous = ImageFile.LOAD_TRUNCATED_IMAGES
        ImageFile.LOAD_TRUNCATED_IMAGES = True
        return fn(arg)
    finally:
        if previous is not None:
            ImageFile.LOAD_TRUNCATED_IMAGES = previous


@pytest.fixture
def heic(monkeypatch):
    pillow_heif = pytest.importorskip("pillow_heif")
    monkeypatch.setattr(sys.modules["node_helpers"], "pillow", _comfy_pillow)
    noise = Image.fromarray(np.random.default_rng(1).integers(100, 255, (64, 96, 3), dtype=np.uint8))

    def write(path, keep=1.0, pictures=1):
        heif = pillow_heif.from_pillow(noise)
        for _ in range(pictures - 1):
            heif.add_from_pillow(noise)
        heif.save(str(path))
        data = Path(path).read_bytes()
        Path(path).write_bytes(data[:int(len(data) * keep)])
        return str(path)

    return write


@pytest.mark.parametrize("keep", [0.5, 0.99])
@pytest.mark.parametrize("name", ["IMG_7.heic", "IMG_7.jpg"])  # the content decides, not the extension
def test_a_cut_off_heic_is_an_error_that_names_the_file(heic, tmp_path, keep, name):
    path = heic(tmp_path / name, keep)
    with pytest.raises(ValueError, match="not copied completely") as err:
        load("image_utils").decode_image_file(path)
    assert name in str(err.value)
    assert not ImageFile.LOAD_TRUNCATED_IMAGES


@pytest.fixture
def tiled(heic, monkeypatch):
    """HEIC files in tiles, as phones write them. libheif fills missing tiles with green and reports no error."""
    options = pytest.importorskip("pillow_heif").options
    if not hasattr(options, "GRID_TILE_SIZE"):
        pytest.skip("this pillow-heif cannot write tiles")
    monkeypatch.setattr(options, "GRID_TILE_SIZE", 32)
    return heic


@pytest.mark.parametrize("keep", [0.6, 0.9, 0.999])
def test_a_cut_off_heic_in_tiles_is_an_error(tiled, tmp_path, keep):
    with pytest.raises(ValueError, match="not copied completely"):
        load("image_utils").decode_image_file(tiled(tmp_path / "IMG_1.heic", keep))


def test_a_whole_heic_in_tiles_loads(tiled, tmp_path):
    decode, path = load("image_utils").decode_image_file, tiled(tmp_path / "IMG_1.heic")
    assert decode(path)[0].min() > 0.2
    with open(path, "ab") as f:
        f.write(b"\x00\x00\xff\xffmpvd" + b"x" * 50)  # what a phone adds after the picture
    assert decode(path)[0].min() > 0.2


def test_a_pack_that_makes_pillow_lenient_does_not_hide_a_cut_off_heic(heic, tmp_path, monkeypatch):
    monkeypatch.setattr(ImageFile, "LOAD_TRUNCATED_IMAGES", True)
    with pytest.raises(ValueError, match="not copied completely"):
        load("image_utils").decode_image_file(heic(tmp_path / "a.heic", 0.6))
    assert ImageFile.LOAD_TRUNCATED_IMAGES is True


def test_a_whole_heic_loads_and_a_cut_off_png_still_gives_a_part(heic, tmp_path):
    decode = load("image_utils").decode_image_file
    image, mask = decode(heic(tmp_path / "ok.heic"))
    assert image.shape == (1, 64, 96, 3) and image.min() > 0.2 and mask.shape == (1, 64, 96)
    noise = np.random.default_rng(2).integers(100, 255, (64, 96, 3), dtype=np.uint8)
    Image.fromarray(noise).save(tmp_path / "cut.png")
    data = (tmp_path / "cut.png").read_bytes()
    (tmp_path / "cut.png").write_bytes(data[: len(data) // 2])
    image, _ = decode(str(tmp_path / "cut.png"))
    assert torch.equal(image[0, 0], torch.from_numpy(noise[0].astype(np.float32) / 255))
    assert image[0, -1].max() == 0


def test_a_cut_off_later_heic_picture_keeps_the_first(heic, tmp_path):
    image, _ = load("image_utils").decode_image_file(heic(tmp_path / "two.heic", 0.9, pictures=2))
    assert image[0].min() > 0.2


def test_the_folder_loader_names_a_cut_off_heic_and_moves_on(heic, batch):
    heic(batch.folder / "a.heic", 0.9)
    with pytest.raises(RuntimeError, match=r"'a\.heic'.*moves on to the next image"):
        batch(1)
    assert batch(1) == _names(1)


# ---------------------------------------------------------------- list mode and the Reference node: cancel, progress
def _cancel_after(monkeypatch, n):
    left = [n]

    def check():
        if left[0] == 0:
            raise InterruptProcessingException()
        left[0] -= 1

    monkeypatch.setattr(sys.modules["comfy.model_management"], "throw_exception_if_processing_interrupted", check)


def _input_images(n):
    names = [f"i{i}.png" for i in range(n)]
    for i, name in enumerate(names):
        _png(os.path.join(DIRS["input"], name), value=10 * i)
    return names


def test_list_mode_reports_progress_and_stops_when_cancelled(dirs, monkeypatch, progress):
    mod = load("load_image_heic")
    names = _input_images(4)
    images, _, out_names = mod.LoadImageBatchHEIC().load_image(names[0], True, "\n".join(names))
    assert out_names == ["i0", "i1", "i2", "i3"] and len(images) == 4
    assert [(p.total, p.current) for p in progress] == [(4, 4)]
    _cancel_after(monkeypatch, 2)
    with pytest.raises(InterruptProcessingException):
        mod.LoadImageBatchHEIC().load_image(names[0], True, "\n".join(names))
    assert (progress[-1].total, progress[-1].current) == (4, 2)


def test_reference_node_reports_progress_and_stops_when_cancelled(dirs, monkeypatch, progress):
    node = load("load_image_reference").LoadImageReferenceHEIC()
    slots = {f"image_{i + 1}": name for i, name in enumerate(_input_images(3))}
    assert sum(o is not None for o in node.load_images(count=3, **slots)) == 3
    assert [(p.total, p.current) for p in progress] == [(3, 3)]
    _cancel_after(monkeypatch, 1)
    with pytest.raises(InterruptProcessingException):
        node.load_images(count=3, **slots)


def test_is_changed_with_a_connected_output_mode_looks_at_the_whole_list(dirs):
    # ComfyUI gives None for an input that comes from another node.
    cls = load("load_image_heic").LoadImageBatchHEIC
    a, b, c = _input_images(3)
    before = cls.IS_CHANGED(a, None, f"{a}\n{b}")
    assert cls.IS_CHANGED(a, None, f"{a}\n{b}") == before
    _png(os.path.join(dirs["input"], b), value=99)
    changed = cls.IS_CHANGED(a, None, f"{a}\n{b}")
    assert changed != before
    # With the mode off only `image` is loaded, so it counts also when it is not in the list.
    assert cls.IS_CHANGED(c, None, f"{a}\n{b}") != changed


# ---------------------------------------------------------------- Image Browser: names and thumbnails
def test_typed_folder_keeps_quotes_and_spaces_of_a_real_name(tmp_path):
    mod = load("load_image_batch")
    names = ("The Smiths'", "plain") + (() if WINDOWS else ("Trip ",))
    for name in names:
        (tmp_path / name).mkdir()
    real = str(tmp_path / "The Smiths'")
    plain = str(tmp_path / "plain")
    assert mod._resolve_dir(real) == real
    assert mod._resolve_dir(f'"{real}"') == real  # Windows "Copy as path"
    if not WINDOWS:
        assert mod._resolve_dir(str(tmp_path / "Trip ")) == str(tmp_path / "Trip ")
    for typed in (plain, f'"{plain}"', f"'{plain}'", f"  {plain}  ", f'{plain}"', f' "{plain}" ', f"{plain}/"):
        assert mod._resolve_dir(typed) == plain, typed
    assert mod._resolve_dir(' "" ') == DIRS["input"]
    assert mod._resolve_dir(str(tmp_path / "nope") + " ") == str(tmp_path / "nope")


def test_image_browser_opens_a_folder_that_ends_in_a_quote_or_space(tmp_path):
    ib = load("image_browser")
    for name in ("The Smiths'",) + (() if WINDOWS else ("Trip ",)):
        (tmp_path / name).mkdir()
        _png(tmp_path / name / "a.png")
        typed = str(tmp_path / name)
        data = ib._list(ib._clean_path(typed), typed)
        assert data["path"] == typed and [i["name"] for i in data["images"]] == ["a.png"]
    with pytest.raises(FileNotFoundError):
        ib._list(ib._clean_path(str(tmp_path / "nope ")), str(tmp_path / "nope "))


@pytest.mark.skipif(os.name == "nt" or sys.platform == "darwin", reason="these systems store names as Unicode")
def test_image_browser_leaves_out_names_that_are_not_utf8(tmp_path):
    ib = load("image_browser")
    _png(tmp_path / "ok.png")
    raw = os.fsencode(str(tmp_path))
    for name in (b"Caf\xe9.png", b"notes\xe9.txt"):
        with open(os.path.join(raw, name), "wb") as f:
            f.write(b"x")
    os.mkdir(os.path.join(raw, b"\xe9t\xe9"))
    data = ib._list(str(tmp_path))
    json.dumps(data, ensure_ascii=False).encode("utf-8")  # every name can be sent and sent back
    assert [i["name"] for i in data["images"]] == ["ok.png"] and data["dirs"] == []
    assert data["unreadable"] == 2  # the image and the folder; the .txt would not be listed anyway


def _thumb(path):
    return np.asarray(Image.open(io.BytesIO(load("image_browser")._make_thumb(str(path)))))


@pytest.mark.parametrize("mode", ["RGBA", "LA", "P"])
@pytest.mark.parametrize("ink", [0, 255])
def test_transparent_thumbnails_show_black_and_white_art(tmp_path, mode, ink):
    art = Image.new("RGBA", (800, 400), (ink, ink, ink, 0))  # the hidden colour is the same as the ink
    ImageDraw.Draw(art).rectangle((300, 100, 500, 300), fill=(ink, ink, ink, 255))
    path = tmp_path / "logo.png"
    if mode == "P":
        flat = Image.new("P", art.size, 0)
        flat.putpalette([ink] * 6)
        flat.paste(1, (300, 100, 501, 301))
        flat.save(path, transparency=0)
    else:
        art.convert(mode).save(path)
    thumb = _thumb(path)
    assert thumb.shape == (192, 384, 3)
    assert np.abs(thumb[96, 192].astype(int) - ink).max() <= 6  # the art
    assert np.abs(thumb[10, 10].astype(int) - 118).max() <= 6  # the background


def test_a_lab_tiff_is_not_taken_for_a_transparent_picture(tmp_path):
    Image.new("LAB", (800, 400), (200, 128, 128)).save(tmp_path / "lab.tif")  # its bands are L, A and B
    assert _thumb(tmp_path / "lab.tif").min() > 180


def test_a_lab_tiff_has_no_mask(tmp_path):
    Image.new("LAB", (8, 8), (200, 60, 60)).save(tmp_path / "lab.tif")
    assert load("image_utils").decode_image_file(str(tmp_path / "lab.tif"))[1].max() == 0


def test_opaque_thumbnails_are_unchanged(tmp_path):
    ib = load("image_browser")
    noise = Image.fromarray(np.random.default_rng(0).integers(0, 255, (300, 600, 3), dtype=np.uint8))
    noise.save(tmp_path / "photo.jpg", quality=95)
    with Image.open(tmp_path / "photo.jpg") as img:
        img.draft("RGB", (ib.THUMB_SIZE, ib.THUMB_SIZE))
        img.load()
        img.thumbnail((ib.THUMB_SIZE, ib.THUMB_SIZE))
        expected = io.BytesIO()
        img.convert("RGB").save(expected, format="JPEG", quality=82)
    assert ib._make_thumb(str(tmp_path / "photo.jpg")) == expected.getvalue()


# ---------------------------------------------------------------- frontend: the list of Load Image Batch (HEIC)
# A small copy of what ComfyUI's page does for a queued run: beforeQueued on every node, then the prompt from the
# nodes that are not muted, api.queuePrompt, and afterQueued on every node.
_PAGE = r"""
const toasts = [];
const api = {
  sent: [],
  queuePrompt: async function (n, data) { this.sent.push(structuredClone(data.output)); return { prompt_id: "p" }; },
  fetchApi: async (route, options) => {
    const file = options.body.get("image");
    if (file.name.startsWith("bad")) return { status: 500, statusText: "Server Error" };
    return { status: 200, json: async () => ({ name: file.name, subfolder: "" }) };
  },
};
let extension;
const app = {
  graph: { setDirtyCanvas() {} },
  registerExtension: (e) => { extension = e; },
  extensionManager: { toast: { add: (t) => toasts.push(t.detail) } },
};
globalThis.LiteGraph = { registered_node_types: { PreviewImage: { nodeData: { output_node: true } } } };
const alert = () => {};
"""
_NODE = r"""
extension.init?.();
class Batch { onNodeCreated() {} }
await extension.beforeRegisterNodeDef(Batch, { name: "LoadImageBatchHEIC" });
function makeNode(id = 1, extra = {}) {
  const node = new Batch();
  Object.assign(node, {
    id, properties: {}, inputs: [{ name: "output_mode", link: null }],
    widgets: [
      { name: "image", type: "combo", value: "first.png", options: { values: [] }, ...extra },
      { name: "output_mode", type: "toggle", value: false },
      { name: "image_list", type: "text", value: "" },
      { name: "upload", type: "button" },
    ],
    addWidget(type, name, value, callback, options) {
      const w = { type, name, value, callback, options };
      this.widgets.push(w);
      return w;
    },
  });
  node.onNodeCreated();
  return node;
}
const widget = (node, name) => node.widgets.find((w) => w.name === name);
const queue = (node) => [...node.properties.rulz_queue];
// `other` are prompt entries of other nodes. `id` is the node's id in the prompt, null when it is muted.
async function run(node, { id = String(node.id), mode, other = {}, targets } = {}) {
  for (const w of node.widgets) w.beforeQueued?.({});
  const output = structuredClone(other);
  if (id !== null) {
    const inputs = {};
    for (const w of node.widgets) {
      if (w.name === "image") inputs.image = w.value;
      if (w.name === "output_mode") inputs.output_mode = mode ?? w.value;
      if (w.name === "image_list") inputs.image_list = w.serializeValue({ id }, 0);
    }
    output[id] = { class_type: "LoadImageBatchHEIC", inputs };
  }
  await api.queuePrompt(0, { output }, targets ? { partialExecutionTargets: targets } : undefined);
  for (const w of node.widgets) w.afterQueued?.({});
  return output[id]?.inputs;
}
const preview = (from) => ({ class_type: "PreviewImage", inputs: { images: [from, 0] } });
const own = { 2: preview("1") };
const both = { 2: preview("1"), 3: { class_type: "LoadImage", inputs: { image: "x.png" } }, 4: preview("3") };
"""


def _page(tmp_path, script):
    source = (WEB / "heic_batch.js").read_text(encoding="utf-8")
    code = "\n".join(line for line in source.splitlines() if not line.startswith("import "))
    path = tmp_path / "page.mjs"
    path.write_text(_PAGE + code + _NODE + script, encoding="utf-8")
    result = subprocess.run(["node", str(path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


@needs_node
def test_the_list_moves_on_only_when_its_node_ran(tmp_path):
    out = _page(tmp_path, r"""
const res = {};
const left = async (runs) => {
  const node = makeNode();
  addImages(node, ["a", "b", "c", "d"]);
  for (const r of runs) await run(node, r);
  return queue(node).join("");
};
res.normal = await left([{ other: own }, { other: own }]);
res.muted = await left([{ id: null, other: { 9: preview("8") } }]);
res.muted_then_run = await left([{ id: null, other: { 9: preview("8") } }, { other: own }]);
res.partial_other = await left([{ other: both, targets: ["4"] }]);
res.partial_own = await left([{ other: both, targets: ["2"] }]);
res.not_connected = await left([{ other: { 3: both[3], 4: both[4] } }]);
res.in_subgraph = await left([{ id: "7:1", other: { "7:2": preview("7:1") } }]);
const blur = { class_type: "Blur", inputs: { image: ["1", 0], n: 2 } };
res.behind_other_nodes = await left([{ other: { 5: blur, 2: preview("5") } }]);
res.unknown_output_nodes = await left([{ other: { 5: { class_type: "Mystery", inputs: { image: ["1", 0] } } } }]);
console.log(JSON.stringify(res));
""")
    assert out == {
        "normal": "cd", "muted": "abcd", "muted_then_run": "bcd", "partial_other": "abcd", "partial_own": "bcd",
        "not_connected": "abcd", "in_subgraph": "bcd", "behind_other_nodes": "bcd", "unknown_output_nodes": "bcd",
    }


@needs_node
def test_a_muted_run_does_not_mark_the_list_as_used(tmp_path):
    out = _page(tmp_path, r"""
const node = makeNode();
widget(node, "output_mode").value = true;
addImages(node, ["a", "b"]);
await run(node, { id: null, other: { 9: preview("8") } });
addImages(node, ["c"]);
const muted = queue(node);
await run(node, { other: own });
addImages(node, ["d"]);
console.log(JSON.stringify([muted, queue(node)]));
""")
    assert out == [["a", "b", "c"], ["d"]]


@needs_node
def test_the_mask_editor_copy_takes_the_place_of_the_current_image(tmp_path):
    out = _page(tmp_path, r"""
const node = makeNode();
const combo = widget(node, "image");
const pick = (v) => { combo.value = v; combo.callback(v); };
addImages(node, ["a.heic", "b.png", "c.png"]);
const masked = `clipspace/clipspace-painted-masked-${Date.now()}.png`;
pick(`${masked} [input]`);
const painted = [queue(node), combo.value];
const inputs = await run(node, { other: own });
pick("d.png");  // an ordinary pick is still added at the end
const later = [queue(node), combo.value];
const empty = makeNode();
widget(empty, "image").value = masked;
widget(empty, "image").callback(masked);
const old = `clipspace/clipspace-painted-masked-${Date.now() - 100000}.png`;
pick(old);  // pasted from Clipspace: masked some time ago, on another node
const pasted = queue(node).at(-1) === old && queue(node).length === 4;
app.graph.nodes = [node, { widgets: [{ value: masked }] }];
pick(masked);  // pasted from a node that shows it
const fromOther = queue(node).at(-1) === masked && queue(node).length === 5;
console.log(JSON.stringify([masked, painted, inputs.image, later, queue(empty), pasted && fromOther]));
""")
    masked = out[0] + " [input]"
    assert out[1:] == [[[masked, "b.png", "c.png"], masked], masked, [["b.png", "c.png", "d.png"], "b.png"],
                       [out[0]], True]


@needs_node
def test_a_pack_that_sends_a_second_prompt_does_not_stop_the_list(tmp_path):
    out = _page(tmp_path, r"""
const queuePrompt = api.queuePrompt;
api.queuePrompt = async function (n, data, options) {
  const result = await queuePrompt.call(this, n, data, options);
  if (!data.extra) await api.queuePrompt(0, { output: { 9: preview("8") }, extra: true });
  return result;
};
const node = makeNode();
addImages(node, ["a", "b", "c"]);
const sent = [];
for (let i = 0; i < 3; i++) sent.push((await run(node, { other: own })).image);
await run(node, { id: null, other: own });
console.log(JSON.stringify([sent, queue(node)]));
""")
    assert out == [["a", "b", "c"], ["c"]]


@needs_node
def test_a_connected_output_mode_gets_the_whole_list(tmp_path):
    out = _page(tmp_path, r"""
const res = [];
for (const source of [
  { class_type: "PrimitiveBoolean", inputs: { value: true } },
  { class_type: "PrimitiveBoolean", inputs: { value: false } },
  { class_type: "InvertBooleanNode", inputs: { boolean: true } },
  { class_type: "Compare", inputs: { a: ["9", 0] } },
]) {
  const node = makeNode();
  node.inputs[0].link = 5;
  addImages(node, ["a", "b", "c"]);
  const inputs = await run(node, { mode: ["8", 0], other: { ...own, 8: source } });
  res.push([inputs.image_list, queue(node).join(""), node.properties.rulz_spent, widget(node, "queue").value]);
}
const node = makeNode();  // not connected: only list mode sends the list
addImages(node, ["a", "b"]);
res.push((await run(node, { other: own })).image_list);
node.inputs[0].link = 5;
node.onConnectionsChange?.(1, 0, true);
res.push(widget(node, "queue").value);
console.log(JSON.stringify(res));
""")
    assert out == [
        ["a\nb\nc", "abc", True, "3 images, output_mode is connected"],
        ["a\nb\nc", "bc", False, "2 images, output_mode is connected"],
        ["a\nb\nc", "bc", False, "2 images, output_mode is connected"],
        ["a\nb\nc", "bc", False, "2 images, output_mode is connected"],
        "",
        "1 image, output_mode is connected",
    ]


@needs_node
def test_upload_button_for_nodes_2_and_upload_count(tmp_path):
    out = _page(tmp_path, r"""
const names = (n) => n.widgets.map((w) => w.name);
const oldFrontend = makeNode();
LiteGraph.vueNodesMode = true;
const oldVue = makeNode();
LiteGraph.vueNodesMode = false;
const node = makeNode(1, { visibility: {} });
const button = node.widgets.at(-1);
const seen = [];
const status = widget(node, "queue");
let value = status.value;
Object.defineProperty(status, "value", {
  get: () => value,
  set: (v) => { if (v !== seen.at(-1)) seen.push(v); value = v; },
});
const file = (name) => new File(["x"], name, { type: "image/png" });
await uploadFiles(node, [file("p10.png"), file("bad.png"), file("p2.png")]);
console.log(JSON.stringify({
  oldFrontend: names(oldFrontend), oldVue: names(oldVue), now: names(node),
  button: [button.label, button.serialize, button.options.surfaces], seen, queue: queue(node), toasts,
}));
""")
    before = ["image", "output_mode", "image_list", "upload", "queue", "clear list"]
    assert out["oldFrontend"] == before  # one button there: the stock one
    assert out["oldVue"] == out["now"] == before + ["upload images"]  # last, so saved values keep their positions
    shown = {"canvas": "never", "vueNode": "shown", "panel": "shown"}
    assert out["button"] == ["Choose images to upload", False, shown]
    assert out["seen"] == ["uploading 1 / 3", "uploading 2 / 3", "uploading 3 / 3", "2 images available"]
    assert out["queue"] == ["p2.png", "p10.png"]
    assert out["toasts"] == ["Could not upload 1 image: bad.png: 500 Server Error"]


@needs_node
def test_image_browser_says_how_many_names_it_leaves_out():
    source = (WEB / "image_browser.js").read_text(encoding="utf-8")
    start = source.index("function showCount() {")
    helper = source[start:source.index("\n}\n", start) + 3]
    script = """
const out = [];
const setInfo = (text) => out.push(text);
const dir = "/a", subfolders = false;
let images = [1, 2], shown = [1, 2], unreadable = 0;
showCount();
unreadable = 1; showCount();
images = shown = []; showCount();
console.log(JSON.stringify(out));
"""
    result = subprocess.run(["node", "-e", helper + script], capture_output=True, text=True, check=True)
    assert json.loads(result.stdout) == [
        "2 images", "2 images (1 not shown: the name is not valid UTF-8)",
        "No images in this folder (1 not shown: the name is not valid UTF-8)"]


@needs_node
def test_the_queue_line_says_what_the_next_run_does(tmp_path):
    out = _page(tmp_path, r"""
const node = makeNode();
const line = () => widget(node, "queue").value;
const seen = [];
addImages(node, ["a", "b"]);
seen.push(line());
await run(node, { other: own }); seen.push(line());
await run(node, { other: own }); seen.push(line());
node.widgets.find((w) => w.name === "clear list").callback(); seen.push(line());
widget(node, "output_mode").value = true;
addImages(node, ["c", "d"]);
await run(node, { other: own }); seen.push(line());
widget(node, "output_mode").value = false;
updateStatus(node); seen.push(line());  // two still wait, one run each
console.log(JSON.stringify(seen));
""")
    assert out == ["2 images available", "1 image available", "done, last image stays", "empty, runs image above",
                   "2 images, already sent", "2 images available"]
