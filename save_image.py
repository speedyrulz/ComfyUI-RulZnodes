"""
RulZ Save Image

Saves images under a name you pass in (the `filename` output of the RulZ loaders, for
example) instead of a running counter, as PNG, JPEG or WebP, and can write a caption
file next to each image for training datasets.

  * filename + suffix -> <output>/<subfolder>/<filename><suffix>.<ext>
  * a batch adds _01, _02, ... ; an existing file gets " (1)", " (2)", ... unless
    on_exists is overwrite (a file written earlier in the same run is never overwritten)
  * caption (optional) -> the same name with .txt (or .caption), UTF-8
  * as many captions (or file names) as there are frames in the batches: each frame gets its own
"""

import contextlib
import errno
import json
import os
import re
import shutil
import uuid

import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo

import comfy.model_management
import folder_paths

try:
    from comfy.cli_args import args as _comfy_args
except Exception:  # tests, or a ComfyUI without cli_args
    _comfy_args = None

FORMATS = ["png", "jpeg", "webp"]
EXTENSIONS = {"png": ".png", "jpeg": ".jpg", "webp": ".webp"}
ON_EXISTS = ["add number", "overwrite"]
CAPTION_EXTENSIONS = [".txt", ".caption"]
MAX_SIDE = {"jpeg": 65500, "webp": 16383}  # the most pixels per side libjpeg and WebP can store

# Characters Windows does not allow in file names, and control characters.
_BAD_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
# EXIF tags ComfyUI's own WebP saver uses: the prompt in Model, the workflow (and any
# other extra_pnginfo entry) from Make downwards.
_EXIF_PROMPT = 0x0110
_EXIF_FIRST_EXTRA = 0x010F


def _metadata_disabled():
    return bool(getattr(_comfy_args, "disable_metadata", False))


# Names Windows keeps for devices, with or without an extension: "CON.png" opens the console.
_RESERVED = re.compile(r"(CON|PRN|AUX|NUL|COM[0-9\u00b9\u00b2\u00b3]|LPT[0-9\u00b9\u00b2\u00b3])(\..*)?", re.IGNORECASE)


_NO_IMAGE = ("RulZ Save Image: no image arrived. The node connected to 'images' gave none: RulZ Mask Intelligent "
             "Crop, for example, gives an image only when one is connected to it.")


def _too_long(error, name, path):
    """What to say when `error` means the file name or path is too long, else None."""
    code = getattr(error, "errno", None)
    # The fallback after a failed os.replace raises without a winerror: the replace error has it.
    winerror = getattr(error, "winerror", None) or getattr(error.__context__, "winerror", None)
    long_name = len(name) > 255
    # Linux says ENAMETOOLONG. Windows says 206, or for a name over 255 characters 123 or errno 22.
    if not (code == errno.ENAMETOOLONG or winerror == 206 or (long_name and (code == errno.EINVAL or winerror == 123))):
        return None
    if long_name or len(os.fsencode(name)) > 255:  # Linux counts bytes
        return f"The file name is too long ({len(name)} characters): shorten filename or suffix."
    return f"The file path is too long ({len(path)} characters): shorten filename, suffix or subfolder."


def clean_name(name, fallback="ComfyUI"):
    """A safe file name (no folders): bad characters become _, trailing dots and spaces go, and a
    Windows device name such as CON or NUL gets a _ in front."""
    name = _BAD_CHARS.sub("_", str(name or "")).strip().rstrip(". ")
    if _RESERVED.fullmatch(name):
        name = "_" + name
    return name or fallback


def output_folder(subfolder):
    """<output>/<subfolder>, made safe: each part cleaned, no '..', never outside output."""
    base = os.path.realpath(folder_paths.get_output_directory())
    parts = [p for p in re.split(r"[\\/]+", str(subfolder or "").strip()) if p.strip()]
    if any(p.strip() in (".", "..") for p in parts) or os.path.isabs(str(subfolder or "").strip()) or (
        len(str(subfolder or "").strip()) > 1 and str(subfolder).strip()[1] == ":"
    ):
        raise ValueError(f"RulZ Save Image: subfolder must be a folder inside the output folder, not '{subfolder}'.")
    parts = [clean_name(p, "_") for p in parts]
    folder = os.path.realpath(os.path.join(base, *parts))
    if os.path.commonpath([base, folder]) != base:
        raise ValueError(f"RulZ Save Image: subfolder '{subfolder}' is outside the output folder.")
    return folder, "/".join(parts)


def join_caption(prefix, caption):
    """caption_prefix then the caption, with ", " between unless the prefix already ends in
    a space or one of , ; : ."""
    prefix = str(prefix or "")
    caption = str(caption or "").strip()
    if not prefix.strip():
        return caption
    if not caption:
        return prefix.strip()
    if prefix[-1].isspace() or prefix.rstrip()[-1] in ",;:.":
        return prefix + caption if prefix[-1].isspace() else prefix + " " + caption
    return f"{prefix}, {caption}"


def _whole_text(text):
    """`text` as UTF-8 can store it. An emoji that a server streamed in two halves is put together again, and a
    half on its own becomes the replacement character."""
    return text.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")


class _Run:
    """What the node remembers between the calls of one run (one call per list item)."""

    def __init__(self, prompt=None):
        self.prompt = prompt     # ComfyUI passes the same object for every item of a queued run
        self.saving = False
        self.last_images = None  # id of the images of the list item before this one
        self.calls = self.frames = 0
        self.metadata = {}       # (format, embed) -> _metadata; the workflow is the same for the whole run
        self.files = {}          # lower-case path -> the files written under it

    def add(self, path):
        self.files.setdefault(path.lower(), []).append(path)

    def wrote(self, path):
        """True when `path` was written in this run. On a disk that ignores case, IMG.png is img.png."""
        return any(path == other or (os.path.exists(path) and os.path.samefile(path, other))
                   for other in self.files.get(path.lower(), ()))


def _free_stem(folder, stem, ext, caption_ext, overwrite, run):
    """`stem`, or `stem (n)` when the image (or its caption) is already there. With overwrite only the
    files of this run count, so images with the same name do not replace each other."""
    taken = run.wrote if overwrite else os.path.exists
    candidate, n = stem, 0
    while taken(os.path.join(folder, candidate + ext)) or (
        caption_ext and taken(os.path.join(folder, candidate + caption_ext))
    ):
        n += 1
        candidate = f"{stem} ({n})"
    return candidate


def _to_pil(frame):
    if frame.element_size() < 4:
        # Half precision holds a level only roughly. Multiplied as it is, it rounds back to that level.
        array = (frame * 255.0).float().cpu().numpy()
    else:
        array = 255.0 * frame.float().cpu().numpy()
    array = np.clip(array, 0, 255, out=array).astype(np.uint8)
    if array.shape[-1] == 1:
        return Image.fromarray(array[..., 0], "L")
    if array.shape[-1] == 2:  # grey + alpha
        grey, alpha = array[..., :1], array[..., 1:2]
        return Image.fromarray(np.concatenate([grey, grey, grey, alpha], axis=-1), "RGBA")
    if array.shape[-1] >= 4:
        return Image.fromarray(array[..., :4], "RGBA")
    return Image.fromarray(array[..., :3], "RGB")


def _exif(prompt, extra_pnginfo):
    exif = Image.Exif()
    if prompt is not None:
        exif[_EXIF_PROMPT] = "prompt:" + json.dumps(prompt)
    tag = _EXIF_FIRST_EXTRA
    for key, value in (extra_pnginfo or {}).items():
        exif[tag] = f"{key}:{json.dumps(value)}"
        tag -= 1
    return exif


def _metadata(fmt, prompt, extra_pnginfo, embed):
    """What _save embeds: a PngInfo for PNG, EXIF bytes for JPEG and WebP, or None. Made once per
    run, not once per frame: the workflow is serialized to JSON for each, and it can be large."""
    if not embed:
        return None
    if fmt == "png":
        info = PngInfo()
        if prompt is not None:
            info.add_text("prompt", json.dumps(prompt))
        for key, value in (extra_pnginfo or {}).items():
            info.add_text(key, json.dumps(value))
        return info
    if prompt is not None or extra_pnginfo:
        return _exif(prompt, extra_pnginfo).tobytes()
    return None


def _save(img, path, fmt, quality, metadata):
    """Save one image with `metadata` from _metadata; returns a note when it could not be embedded."""
    if max(img.size) > MAX_SIDE.get(fmt, float("inf")):
        raise ValueError(f"the image is {img.width}x{img.height} px, and {fmt} can store at most {MAX_SIDE[fmt]} px "
                         "per side. Set format to png or make the image smaller.")
    if fmt == "png":
        img.save(path, format="PNG", pnginfo=metadata, compress_level=4)
        return None
    if fmt == "jpeg" and img.mode not in ("RGB", "L"):
        img = img.convert("RGB")  # JPEG has no alpha
    options = {"quality": int(quality)}
    if fmt == "webp" and int(quality) >= 100:
        options = {"lossless": True, "exact": True}  # exact: keep the colours under transparent areas
    pil_format = "JPEG" if fmt == "jpeg" else "WEBP"
    if metadata is not None:
        try:
            img.save(path, format=pil_format, exif=metadata, **options)
            return None
        except (ValueError, OSError) as e:
            # A JPEG's EXIF block holds at most 64 KB; a big workflow does not fit.
            if os.path.exists(path):
                os.remove(path)
            img.save(path, format=pil_format, **options)
            hint = ". A JPEG holds at most 64 KB; use png or webp to keep it" if fmt == "jpeg" else ""
            return f"workflow not embedded ({e}){hint}"
    img.save(path, format=pil_format, **options)
    return None


def _write_files(folder, files):
    """Write `files`, a list of (name, function that writes to the path it gets). Each one goes to a temporary
    file next to its place first, and they take their names when all of them are complete, so a full disk or
    an image the format cannot store leaves the files that were there as they were."""
    parts = []
    try:
        for name, write in files:
            path = os.path.join(folder, name)
            if os.path.islink(path):
                path = os.path.realpath(path)
            if os.path.exists(path) and not os.access(path, os.W_OK):
                raise PermissionError("the file is read-only")
            part = os.path.join(os.path.dirname(path), f".{uuid.uuid4().hex[:8]}~")
            parts.append((name, part, path))
            write(part)
        for name, part, path in parts:
            with contextlib.suppress(OSError):  # a new file has no permissions to keep
                shutil.copymode(path, part)
            try:
                os.replace(part, path)
            except OSError:
                # Windows does not replace a file that another program has open, but it can be written over.
                shutil.copyfile(part, path)
    except (OSError, ValueError) as e:
        kind = OSError if isinstance(e, OSError) else ValueError
        long = _too_long(e, name, os.path.join(folder, name))
        if long:
            shown = name[:60] + ("..." if len(name) > 60 else "")
            raise kind(f"RulZ Save Image: cannot write '{shown}'. {long}") from e
        raise kind(f"RulZ Save Image: cannot write '{name}': {e}") from e
    finally:
        for _, part, _ in parts:
            with contextlib.suppress(OSError):
                os.remove(part)


def _write_text(path, text):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text + "\n")


def _frame_count(images):
    shape = tuple(getattr(images, "shape", ()))
    return shape[0] if len(shape) == 4 else 1


def _split_lists(images, inputs):
    """The calls of save() that whole lists of inputs stand for: per entry of the output, a list of
    (images, inputs). As ComfyUI does it, that is one call per list item, and shorter lists repeat their last
    entry. But when there are as many captions (or file names) as frames in all the batches together, each
    frame gets its own."""
    def pick(values, i):
        return values[min(i, len(values) - 1)]

    calls = max([len(images), *(len(values) for values in inputs.values())])
    counts = [_frame_count(item) for item in images]
    frames = sum(counts)
    captions, names = len(inputs.get("caption", ())), len(inputs.get("filename", ()))
    if calls != frames or frames == len(images) or frames not in (captions, names):
        return [[(pick(images, i), {key: pick(values, i) for key, values in inputs.items()})] for i in range(calls)]
    split, position = [], 0
    for i, (item, count) in enumerate(zip(images, counts)):
        parts = []
        for j in range(count):
            own = {key: values[position] if len(values) == frames else pick(values, i)
                   for key, values in inputs.items()}
            if count > 1 and names != frames:
                own["number"] = _batch_number(j, count)
            parts.append((item[j:j + 1], own))
            position += 1
        split.append(parts)
    return split


def _batch_number(i, count):
    return f"_{i + 1:0{max(2, len(str(count)))}d}"


class RulZSaveImage:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The images to save."}),
                "filename": ("STRING", {
                    "default": "ComfyUI",
                    "tooltip": "File name without extension. To keep the original names, connect a loader's filename "
                               "output (on RulZ Simple Load Image Batch the name output: its filename includes the "
                               "extension). Characters Windows does not allow become _, also / and \\: use subfolder for "
                               "folders. A batch gets _01, _02, ... after the name.",
                }),
                "suffix": ("STRING", {"default": "", "tooltip": "Added after the name, e.g. _edit."}),
                "subfolder": ("STRING", {"default": "", "tooltip": "Folder inside ComfyUI's output folder, e.g. dataset/v1."}),
                "format": (FORMATS, {"default": "png", "tooltip": "File type: png, jpeg (saved as .jpg) or webp."}),
                "quality": ("INT", {
                    "default": 95, "min": 1, "max": 100,
                    "tooltip": "JPEG and WebP quality. WebP at 100 is lossless. PNG ignores it.",
                }),
                "embed_workflow": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Store the workflow in the file, as ComfyUI's Save Image does. It includes any "
                               "API key typed into a node, so turn it off for files you share. A JPEG can hold at most "
                               "64 KB of it: a larger workflow is left out, so use png or webp to keep it.",
                }),
                "on_exists": (ON_EXISTS, {
                    "default": "add number",
                    "tooltip": "add number: name (1).png, name (2).png, ... overwrite: replace the image, and "
                               "its caption file when a caption or prefix is given; without one, an existing caption file "
                               "is left as it is; "
                               "images with the same name in one run still get a number, and replace the files with those "
                               "numbered names. With overwrite and a caption, "
                               "an old caption of the same name with the other extension is deleted.",
                }),
            },
            "optional": {
                "caption": ("STRING", {
                    "forceInput": True,
                    "tooltip": "Text to save next to each image (for training datasets), e.g. from a vision node. One "
                               "caption goes to every image of a batch; a list with one per image is paired with them.",
                }),
                "caption_prefix": ("STRING", {
                    "default": "",
                    "tooltip": "Put before the caption, e.g. a trigger word. ', ' is added after it unless it ends "
                               "in a space, comma, semicolon, colon or full stop. With no caption, it is the whole "
                               "caption.",
                }),
                "caption_extension": (CAPTION_EXTENSIONS, {"default": ".txt", "tooltip": "File extension of the caption file saved next to each image. Only used when there is a caption or prefix."}),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("paths",)
    OUTPUT_TOOLTIPS = ("The saved files, relative to the output folder, one per line.",)
    FUNCTION = "save_items"
    OUTPUT_NODE = True
    CATEGORY = "RulZnodes"
    DESCRIPTION = (
        "Save images under a name you choose (a loader's filename, for example) as PNG, JPEG or WebP, "
        "optionally with a caption .txt next to each one."
    )

    # ComfyUI calls the node once per list item. check_lazy_status and save_items switch the node object to whole
    # lists only when they are needed: with them, one blocked item in a list would stop the whole node.
    INPUT_IS_LIST = False
    OUTPUT_IS_LIST = (False,)
    _run = None

    @property
    def check_lazy_status(self):
        # ComfyUI looks this up before it reads INPUT_IS_LIST for a run, so a run that was blocked or cancelled
        # does not leave the node on whole lists.
        self.INPUT_IS_LIST = False
        return self._look_at_item

    def _look_at_item(self, images=None, prompt=None, **_inputs):
        """No input is lazy, but ComfyUI calls check_lazy_status for every list item before it saves the first
        one. So this is where a new run starts, and where a batch that meets a longer list shows: the same images
        come twice in a row. Which caption belongs to which frame can then only be told from the whole lists."""
        if self._run is None or self._run.saving or self._run.prompt is not prompt:
            self._run = _Run(prompt)
        run = self._run
        again = run.last_images == id(images)
        run.calls += 1
        run.frames += 0 if again else _frame_count(images)
        self.INPUT_IS_LIST = again and run.calls <= run.frames
        run.last_images = id(images)
        return []

    def save_items(self, images, **inputs):
        """One list item, or the whole lists when check_lazy_status asked for them."""
        # Not an input of the node, but ComfyUI passes on whatever a workflow connects, and it is added to a path.
        inputs.pop("number", None)
        if self._run is not None:
            self._run.saving = True
        lists = isinstance(images, (list, tuple))
        if lists and any(item is None for item in images):
            raise ValueError(_NO_IMAGE)
        self.OUTPUT_IS_LIST = (lists,)
        if not lists:
            return self.save(images, **inputs)
        shown, paths = [], []
        for parts in _split_lists(images, inputs):
            lines = []
            for part, own in parts:
                comfy.model_management.throw_exception_if_processing_interrupted()
                saved = self.save(part, **own)
                shown += saved["ui"]["images"]
                lines.append(saved["result"][0])
            paths.append("\n".join(lines))
        return {"ui": {"images": shown}, "result": (paths,)}

    def save(self, images, filename="ComfyUI", suffix="", subfolder="", format="png", quality=95,
             embed_workflow=True, on_exists="add number", caption=None, caption_prefix="",
             caption_extension=".txt", prompt=None, extra_pnginfo=None, number=""):
        """Save one image or batch. `number` is added to the name of a frame that was taken out of a batch."""
        if format not in EXTENSIONS:
            raise ValueError(f"RulZ Save Image: unknown format '{format}'.")
        # ComfyUI does not check a choice that comes from a connected node, and this one becomes part of a path.
        if caption_extension not in CAPTION_EXTENSIONS:
            raise ValueError(f"RulZ Save Image: unknown caption_extension '{caption_extension}'. "
                             f"Use {' or '.join(CAPTION_EXTENSIONS)}.")
        if images is None:
            raise ValueError(_NO_IMAGE)
        shape = tuple(getattr(images, "shape", ()))
        if len(shape) != 4 or shape[1] < 1 or shape[2] < 1 or shape[3] < 1:
            raise ValueError(
                "RulZ Save Image: expected images shaped [batch, height, width, channels] with at least 1 channel, "
                f"got {shape}")
        if shape[0] == 0:
            print("[RulZ Save Image] no images to save")
            return {"ui": {"images": []}, "result": ("",)}
        folder, rel_folder = output_folder(subfolder)
        try:
            os.makedirs(folder, exist_ok=True)
        except OSError as e:
            made = f"the folder '{rel_folder}' in ComfyUI's output folder" if rel_folder else "ComfyUI's output folder"
            raise OSError(f"RulZ Save Image: could not make {made} "
                          f"({e.strerror or e}). Check that no file has that name and that ComfyUI may write "
                          "there.") from e
        ext = EXTENSIONS[format]
        text = _whole_text(join_caption(caption_prefix, caption))
        caption_ext = caption_extension if text else None
        embed = bool(embed_workflow) and not _metadata_disabled()
        overwrite = on_exists == "overwrite"
        base = clean_name(f"{filename}{suffix}")
        run = self._run or _Run()
        if (format, embed) not in run.metadata:
            run.metadata[format, embed] = _metadata(format, prompt, extra_pnginfo, embed)
        metadata = run.metadata[format, embed]

        count = images.shape[0]
        results, paths = [], []
        for i in range(count):
            stem = base + (number if count == 1 else _batch_number(i, count))
            stem = _free_stem(folder, stem, ext, caption_ext, overwrite, run)
            name = stem + ext
            img, notes = _to_pil(images[i]), []
            files = [(name, lambda path: notes.append(_save(img, path, format, quality, metadata)))]
            if text:
                files.append((stem + caption_ext, lambda path: _write_text(path, text)))
            _write_files(folder, files)
            for written, _ in files:
                run.add(os.path.join(folder, written))
            if notes[0]:
                print(f"[RulZ Save Image] {name}: {notes[0]}")
            if overwrite and text:
                # An old caption with the other extension next to the overwritten image would no longer match it.
                # Without a caption nothing is deleted: a .txt next to the image may be the user's own.
                for old_ext in CAPTION_EXTENSIONS:
                    old = os.path.join(folder, stem + old_ext)
                    if old_ext != caption_ext and os.path.isfile(old) and not run.wrote(old):
                        try:
                            os.remove(old)
                        except OSError as e:
                            print(f"[RulZ Save Image] could not remove old caption '{stem + old_ext}': {e}")
            results.append({"filename": name, "subfolder": rel_folder, "type": "output"})
            paths.append(f"{rel_folder}/{name}" if rel_folder else name)

        return {"ui": {"images": results}, "result": ("\n".join(paths),)}


NODE_CLASS_MAPPINGS = {"RulZSaveImage": RulZSaveImage}
NODE_DISPLAY_NAME_MAPPINGS = {"RulZSaveImage": "RulZ Save Image"}
