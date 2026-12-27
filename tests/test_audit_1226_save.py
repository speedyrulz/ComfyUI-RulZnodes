"""Save Image and Dataset Check: captions and names for batches, files that are never lost, exact colours."""
import errno
import os
import shutil
import stat

import numpy as np
import pytest
import torch
from PIL import Image

from conftest import DIRS, load


class Blocker:
    """Stand-in for comfy_execution.graph_utils.ExecutionBlocker."""


def comfy_run(node, lazy=True, **lists):
    """One run of a node as ComfyUI does it: every input is a list, the node gets one call per list item (shorter
    lists repeat their last entry) or, with INPUT_IS_LIST, one call with the lists. Blocked calls are left out.
    lazy=False is a ComfyUI from before check_lazy_status.
    -> (what the next node gets from each output, the ui images)"""
    def calls(func):
        if getattr(node, "INPUT_IS_LIST", False):
            items = [lists]
            blocked = [any(isinstance(v, Blocker) for values in lists.values() for v in values)]
        else:
            count = max(len(values) for values in lists.values())
            items = [{k: v[min(i, len(v) - 1)] for k, v in lists.items()} for i in range(count)]
            blocked = [any(isinstance(v, Blocker) for v in item.values()) for item in items]
        return [None if stop else getattr(node, func)(**item) for item, stop in zip(items, blocked)]

    if lazy and getattr(node, "check_lazy_status", None) is not None:
        calls("check_lazy_status")
    results = calls(node.FUNCTION)
    is_list = getattr(node, "OUTPUT_IS_LIST", (False,) * len(node.RETURN_TYPES))
    outputs = []
    for k, joined in enumerate(is_list):
        values = []
        for r in results:
            values += [Blocker()] if r is None else r["result"][k] if joined else [r["result"][k]]
        outputs.append(values)
    return outputs, [image for r in results if r is not None for image in r["ui"]["images"]]


@pytest.fixture
def mod(dirs):
    return load("save_image")


@pytest.fixture
def node(mod):
    return mod.RulZSaveImage()


def frames(*counts):
    """A list of image batches with these sizes. Frame k of them all is filled with grey level k * 10."""
    out, k = [], 0
    for count in counts:
        levels = [k + j + 1 for j in range(count)]
        out.append(torch.stack([torch.full((8, 8, 3), level * 10 / 255) for level in levels]))
        k += count
    return out


def saved():
    """{file name: grey level of the picture, or the caption text} of the output folder."""
    found = {}
    for name in sorted(os.listdir(DIRS["output"])):
        path = os.path.join(DIRS["output"], name)
        if name.endswith((".txt", ".caption")):
            with open(path, encoding="utf-8") as f:
                found[name] = f.read().rstrip("\n")
        else:
            with Image.open(path) as img:
                found[name] = img.convert("L").getpixel((4, 4))
    return found


# ---------------------------------------------------------------- one caption or name per frame
@pytest.mark.parametrize("on_exists", ["add number", "overwrite"])
def test_a_batch_with_one_caption_per_image_gets_its_own_captions(node, on_exists):
    outputs, shown = comfy_run(node, images=frames(3), filename=["sq"], on_exists=[on_exists],
                               caption=["one", "two", "three"])
    assert saved() == {"sq_01.png": 10, "sq_01.txt": "one", "sq_02.png": 20, "sq_02.txt": "two",
                       "sq_03.png": 30, "sq_03.txt": "three"}
    assert outputs == [["sq_01.png\nsq_02.png\nsq_03.png"]]  # one text for the batch, as with one caption
    assert [image["filename"] for image in shown] == ["sq_01.png", "sq_02.png", "sq_03.png"]


def test_captions_after_an_animated_image_in_a_list_stay_with_their_image(node):
    outputs, _ = comfy_run(node, images=frames(1, 3, 1), filename=["a", "b", "c"], caption=list("vwxyz"))
    assert saved() == {"a.png": 10, "a.txt": "v", "b_01.png": 20, "b_01.txt": "w", "b_02.png": 30, "b_02.txt": "x",
                       "b_03.png": 40, "b_03.txt": "y", "c.png": 50, "c.txt": "z"}
    assert outputs == [["a.png", "b_01.png\nb_02.png\nb_03.png", "c.png"]]


def test_a_batch_with_one_name_per_image_uses_the_names(node):
    comfy_run(node, images=frames(3), filename=["fox", "owl", "bear"], caption=["f", "o", "b"], suffix=["_v1"])
    assert saved() == {"fox_v1.png": 10, "fox_v1.txt": "f", "owl_v1.png": 20, "owl_v1.txt": "o",
                       "bear_v1.png": 30, "bear_v1.txt": "b"}


def test_the_workflow_is_serialized_once_for_a_batch_with_captions(node, mod, monkeypatch):
    dumps, original = [], mod.json.dumps
    monkeypatch.setattr(mod.json, "dumps", lambda *a, **k: dumps.append(1) or original(*a, **k))
    comfy_run(node, images=frames(4), caption=list("abcd"), prompt=[{"1": {}}], extra_pnginfo=[{"workflow": {}}])
    assert len(dumps) == 2 and len(saved()) == 8
    with Image.open(os.path.join(DIRS["output"], "ComfyUI_04.png")) as img:
        assert img.info["workflow"] == "{}"


def test_one_caption_still_goes_to_the_whole_batch(node):
    outputs, _ = comfy_run(node, images=frames(2), filename=["b"], caption=["same"])
    assert saved() == {"b_01.png": 10, "b_01.txt": "same", "b_02.png": 20, "b_02.txt": "same"}
    assert outputs == [["b_01.png\nb_02.png"]]


def test_lists_are_still_paired_item_by_item(node):
    outputs, _ = comfy_run(node, images=frames(2, 2), filename=["a", "b"], caption=["x", "y"])
    assert outputs == [["a_01.png\na_02.png", "b_01.png\nb_02.png"]]
    assert [saved()[f"{n}.txt"] for n in ("a_01", "a_02", "b_01", "b_02")] == ["x", "x", "y", "y"]


def test_a_list_of_qualities_still_saves_the_whole_batch_for_each(node):
    outputs, _ = comfy_run(node, images=frames(2), filename=["q"], format=["jpeg"], quality=[20, 90])
    assert outputs == [["q_01.jpg\nq_02.jpg", "q_01 (1).jpg\nq_02 (1).jpg"]]


def test_a_blocked_list_item_is_the_only_one_left_out(node):
    images = frames(1, 1, 1)
    images[1] = Blocker()
    outputs, _ = comfy_run(node, images=images, filename=["a", "b", "c"], caption=["x", "y", "z"])
    assert saved() == {"a.png": 10, "a.txt": "x", "c.png": 30, "c.txt": "z"}
    assert outputs[0][0] == "a.png" and isinstance(outputs[0][1], Blocker) and outputs[0][2] == "c.png"


def test_a_blocked_batch_does_not_change_the_next_run(node):
    comfy_run(node, images=frames(3), caption=["x", Blocker(), "z"])  # which frame is blocked cannot be told
    assert saved() == {}
    images = frames(1, 1, 1)
    images[1] = Blocker()
    comfy_run(node, images=images, filename=["a", "b", "c"])
    assert saved() == {"a.png": 10, "c.png": 30}


def test_a_run_after_a_blocked_batch_is_saved_when_it_repeats_one_image(node):
    batch, one = frames(3), frames(1)
    comfy_run(node, images=batch, caption=["x", Blocker(), "z"], prompt=[{}])
    assert saved() == {}
    for _ in range(2):  # ComfyUI keeps the node: the state of the blocked run must not reach later ones
        comfy_run(node, images=one, filename=["p"], caption=["a", Blocker(), "c"], on_exists=["overwrite"], prompt=[{}])
        assert saved() == {"p.png": 10, "p.txt": "a", "p (1).png": 10, "p (1).txt": "c"}


def test_a_blocked_name_leaves_out_only_its_own_copy_when_names_and_frames_cannot_be_paired(node):
    comfy_run(node, images=frames(2), filename=["a", "b", Blocker(), "d"])
    assert saved() == {"a_01.png": 10, "a_02.png": 20, "b_01.png": 10, "b_02.png": 20, "d_01.png": 10, "d_02.png": 20}


def test_the_temporary_name_is_not_longer_than_an_ordinary_one(node, mod, monkeypatch):
    """A folder close to the path limit has room for a short name only."""
    seen, replace = [], os.replace
    monkeypatch.setattr(mod.os, "replace", lambda part, path: (seen.append(os.path.basename(part)), replace(part, path)))
    comfy_run(node, images=frames(1), filename=["0001"], caption=["x"])
    assert len(seen) == 2 and max(map(len, seen)) <= 10
    assert saved() == {"0001.png": 10, "0001.txt": "x"}


def test_cancel_stops_between_the_frames_of_a_captioned_batch(node, mod, monkeypatch):
    class Cancelled(Exception):
        pass

    def check():
        if len(os.listdir(DIRS["output"])) >= 4:
            raise Cancelled

    monkeypatch.setattr(mod.comfy.model_management, "throw_exception_if_processing_interrupted", check)
    with pytest.raises(Cancelled):
        comfy_run(node, images=frames(5), filename=["b"], caption=list("abcde"))
    assert saved() == {"b_01.png": 10, "b_01.txt": "a", "b_02.png": 20, "b_02.txt": "b"}


# ---------------------------------------------------------------- overwrite
def test_overwrite_keeps_images_of_the_same_run_with_the_same_name(node):
    run = dict(filename=["1", "2", "1"], caption=["cat", "cat", "dog"], on_exists=["overwrite"])
    outputs, _ = comfy_run(node, images=frames(1, 1, 1), **run)
    want = {"1.png": 10, "1.txt": "cat", "2.png": 20, "2.txt": "cat", "1 (1).png": 30, "1 (1).txt": "dog"}
    assert outputs == [["1.png", "2.png", "1 (1).png"]] and saved() == want
    # The next run replaces them all: no new names.
    outputs, _ = comfy_run(node, images=[1 - image for image in frames(1, 1, 1)], **run)
    assert outputs == [["1.png", "2.png", "1 (1).png"]]
    assert saved() == {k: 255 - v if isinstance(v, int) else v for k, v in want.items()}


def test_an_older_comfyui_still_overwrites_the_files_of_the_run_before(node):
    for image in (frames(1), [1 - frames(1)[0]]):
        outputs, _ = comfy_run(node, lazy=False, images=image, filename=["a"], on_exists=["overwrite"])
        assert outputs == [["a.png"]]
    assert saved() == {"a.png": 245}


def test_overwrite_does_not_replace_a_caption_of_the_same_run(node):
    comfy_run(node, images=frames(1, 1), filename=["a"], format=["png", "jpeg"], caption=["x", "y"],
              on_exists=["overwrite"])
    assert saved()["a.txt"] == "x" and saved()["a (1).txt"] == "y"


def test_names_that_differ_only_in_case_are_one_file_where_the_disk_says_so(mod, dirs, monkeypatch):
    run = mod._Run()
    first, second = (os.path.join(dirs["output"], n) for n in ("IMG.png", "img.png"))
    for path in (first, second):
        open(path, "w").close()
    run.add(first)
    ignores_case = os.path.samefile(first, second)  # Windows and macOS
    assert run.wrote(first) and run.wrote(second) == ignores_case
    monkeypatch.setattr(mod.os.path, "samefile", lambda a, b: a.lower() == b.lower())
    assert run.wrote(second)


# ---------------------------------------------------------------- a failed save keeps the old files
def _full_disk():
    return OSError(errno.ENOSPC, "No space left on device")


@pytest.mark.parametrize("fmt, ext", [("png", ".png"), ("jpeg", ".jpg"), ("webp", ".webp")])
def test_a_failed_overwrite_keeps_the_old_image_and_caption(node, mod, dirs, monkeypatch, fmt, ext):
    keep = dict(filename="keep", format=fmt, extra_pnginfo={"workflow": {}}, caption="old")
    node.save(frames(1)[0], **keep)
    before = saved()

    def save(self, path, *args, **kwargs):
        with open(path, "wb") as f:
            f.write(b"half a file")
        raise _full_disk()

    monkeypatch.setattr(mod.Image.Image, "save", save)
    with pytest.raises(OSError, match=rf"cannot write 'keep\{ext}'.*No space left"):
        node.save(1 - frames(1)[0], on_exists="overwrite", **{**keep, "caption": "new"})
    assert saved() == before and before["keep.txt"] == "old"  # and no temporary file is left


def test_a_failed_caption_keeps_the_old_pair(node, mod, monkeypatch):
    node.save(frames(1)[0], "keep", caption="old")
    before = saved()

    def failing_open(path, mode, **kwargs):
        open(path, mode, **kwargs).close()  # the file is there, or emptied, before the first write fails
        raise _full_disk()

    monkeypatch.setattr(mod, "open", failing_open, raising=False)
    with pytest.raises(OSError, match="cannot write 'keep.txt'"):
        node.save(1 - frames(1)[0], "keep", caption="new", on_exists="overwrite")
    assert saved() == before


@pytest.mark.parametrize("fmt, ext, side", [("webp", ".webp", 16384), ("jpeg", ".jpg", 65501)])
def test_an_image_the_format_cannot_store_is_a_clear_error(node, fmt, ext, side):
    node.save(frames(1)[0], "pano", format=fmt)
    before = saved()
    with pytest.raises(ValueError, match=rf"cannot write 'pano\{ext}'.*{side}x2 px.*{fmt}.*Set format to png"):
        node.save(torch.zeros(1, 2, side, 3), "pano", format=fmt, on_exists="overwrite")
    assert saved() == before


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")
def test_permissions_are_those_of_a_normally_written_file(node, dirs):
    path = {name: os.path.join(dirs["output"], name) for name in ("a.png", "a.txt")}
    mode = lambda name: stat.S_IMODE(os.stat(path[name]).st_mode)
    old = os.umask(0o027)
    try:
        node.save(frames(1)[0], "a", caption="x")
        assert mode("a.png") == mode("a.txt") == 0o640
        os.chmod(path["a.png"], 0o664)  # writing over a file keeps its permissions
        node.save(frames(1)[0], "a", caption="y", on_exists="overwrite")
        assert mode("a.png") == 0o664 and mode("a.txt") == 0o640
    finally:
        os.umask(old)


def test_a_read_only_file_is_not_replaced(node, mod, monkeypatch):
    node.save(frames(1)[0], "a", caption="old")
    before = saved()
    monkeypatch.setattr(mod.os, "access", lambda path, how: not str(path).endswith(".txt"))  # root may write anything
    with pytest.raises(OSError, match="cannot write 'a.txt': the file is read-only"):
        node.save(1 - frames(1)[0], "a", caption="new", on_exists="overwrite")
    assert saved() == before


def test_a_file_that_windows_does_not_let_go_is_written_over(node, mod, monkeypatch):
    node.save(frames(1)[0], "a")

    def refuse(src, dst):
        raise PermissionError(errno.EACCES, "Access is denied", dst)

    monkeypatch.setattr(mod.os, "replace", refuse)
    node.save(1 - frames(1)[0], "a", on_exists="overwrite")
    assert saved() == {"a.png": 245}


def test_a_linked_file_is_written_where_the_link_points(node, dirs, tmp_path):
    node.save(frames(1)[0], "a")
    target, link = tmp_path / "elsewhere.png", os.path.join(dirs["output"], "a.png")
    shutil.move(link, target)
    try:
        os.symlink(target, link)
    except OSError:
        pytest.skip("no symlinks here")
    node.save(1 - frames(1)[0], "a", on_exists="overwrite")
    assert os.path.islink(link) and saved() == {"a.png": 245}


# ---------------------------------------------------------------- captions that UTF-8 cannot store
@pytest.mark.parametrize("caption, want", [
    ("a cat \ud83d\ude00 here", "a cat \U0001F600 here"),
    ("cut \ud83d", "cut \ufffd"),
    ("cut \ude00 off", "cut \ufffd off"),
    ("caf\u00e9 \u732b \U0001F600", "caf\u00e9 \u732b \U0001F600"),
])
def test_split_emoji_in_a_caption(node, caption, want):
    node.save(frames(1)[0], "cat", caption=caption)
    assert saved()["cat.txt"] == want


# ---------------------------------------------------------------- exact colours
def test_lossless_webp_keeps_the_colours_under_transparent_areas(node, dirs):
    levels = np.random.default_rng(3).integers(0, 256, (1, 16, 16, 4))
    levels[:, :8, :, 3] = 0
    node.save(torch.from_numpy(levels.astype(np.float32) / 255), "a", format="webp", quality=100)
    with Image.open(os.path.join(dirs["output"], "a.webp")) as img:
        assert np.array_equal(np.asarray(img), levels[0])


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_every_level_survives_in_every_precision(mod, dtype):
    ramp = torch.arange(256, dtype=torch.float32).reshape(16, 16, 1).expand(-1, -1, 3)
    assert np.array_equal(np.asarray(mod._to_pil((ramp / 255).to(dtype))), ramp.numpy().astype(np.uint8))


def test_float32_pixels_are_the_same_as_before(mod):
    frame = torch.rand(64, 64, 3, generator=torch.Generator().manual_seed(5)) * 1.2 - 0.1
    before = np.clip(255.0 * frame.numpy(), 0, 255).astype(np.uint8)
    assert np.array_equal(np.asarray(mod._to_pil(frame)), before)


# ---------------------------------------------------------------- Dataset Check
def _names(images, names):
    return [name for _, name in load("dataset_check")._flatten(images, names)]


def test_dataset_check_uses_one_name_per_frame_when_there_are_as_many():
    assert _names([torch.zeros(3, 8, 8, 3)], ["fox", "owl", "bear"]) == ["fox", "owl", "bear"]
    assert _names([torch.zeros(2, 8, 8, 3), torch.zeros(8, 8, 3)], ["a", "", "c"]) == ["a", "image_002", "c"]


def test_dataset_check_still_numbers_a_batch_with_one_name():
    assert _names([torch.zeros(2, 8, 8, 3)], ["fox"]) == ["fox_01", "fox_02"]
    assert _names([torch.zeros(2, 8, 8, 3), torch.zeros(1, 8, 8, 3)], ["a", "b"]) == ["a_01", "a_02", "b"]
    assert _names([torch.zeros(3, 8, 8, 3)], ["a", "b"]) == ["a_01", "a_02", "a_03"]
