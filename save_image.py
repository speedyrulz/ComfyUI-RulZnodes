"""
RulZ Save Image

Saves images under a name you pass in (the `filename` output of the RulZ loaders, for
example) instead of a running counter, as PNG, JPEG or WebP, and can write a caption
file next to each image for training datasets.

  * filename + suffix -> <output>/<subfolder>/<filename><suffix>.<ext>
  * a batch adds _01, _02, ... ; an existing file gets " (1)", " (2)", ... unless
    on_exists is overwrite
  * caption (optional) -> the same name with .txt (or .caption), UTF-8
"""

import json
import os
import re

import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo

import folder_paths

try:
    from comfy.cli_args import args as _comfy_args
except Exception:  # tests, or a ComfyUI without cli_args
    _comfy_args = None

FORMATS = ["png", "jpeg", "webp"]
EXTENSIONS = {"png": ".png", "jpeg": ".jpg", "webp": ".webp"}
ON_EXISTS = ["add number", "overwrite"]
CAPTION_EXTENSIONS = [".txt", ".caption"]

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
        raise ValueError(f"Save Image: subfolder must be a folder inside the output folder, not '{subfolder}'.")
    parts = [clean_name(p, "_") for p in parts]
    folder = os.path.realpath(os.path.join(base, *parts))
    if os.path.commonpath([base, folder]) != base:
        raise ValueError(f"Save Image: subfolder '{subfolder}' is outside the output folder.")
    return folder, "/".join(parts)


def join_caption(prefix, caption):
    """caption_prefix then the caption, with ", " between unless the prefix already ends in
    a space or punctuation."""
    prefix = str(prefix or "")
    caption = str(caption or "").strip()
    if not prefix.strip():
        return caption
    if not caption:
        return prefix.strip()
    if prefix[-1].isspace() or prefix.rstrip()[-1] in ",;:.":
        return prefix + caption if prefix[-1].isspace() else prefix + " " + caption
    return f"{prefix}, {caption}"


def _free_stem(folder, stem, ext, caption_ext, overwrite):
    """`stem`, or `stem (n)` when the image (or its caption) is already there."""
    if overwrite:
        return stem
    candidate, n = stem, 0
    while os.path.exists(os.path.join(folder, candidate + ext)) or (
        caption_ext and os.path.exists(os.path.join(folder, candidate + caption_ext))
    ):
        n += 1
        candidate = f"{stem} ({n})"
    return candidate


def _to_pil(frame):
    array = np.clip(255.0 * frame.float().cpu().numpy(), 0, 255).astype(np.uint8)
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
    if fmt == "png":
        img.save(path, pnginfo=metadata, compress_level=4)
        return None
    if fmt == "jpeg" and img.mode not in ("RGB", "L"):
        img = img.convert("RGB")  # JPEG has no alpha
    options = {"quality": int(quality)}
    if fmt == "webp" and int(quality) >= 100:
        options = {"lossless": True}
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
            return f"workflow not embedded ({e})"
    img.save(path, format=pil_format, **options)
    return None


class RulZSaveImage:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The images to save."}),
                "filename": ("STRING", {
                    "default": "ComfyUI",
                    "tooltip": "File name without extension. Connect a loader's filename output to keep the "
                               "original names. Characters Windows does not allow become _.",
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
                               "API key typed into a node, so turn it off for files you share.",
                }),
                "on_exists": (ON_EXISTS, {
                    "default": "add number",
                    "tooltip": "add number: name (1).png, name (2).png, ... overwrite: replace the file (and its caption). With overwrite and a caption, an old caption of the same name with the other extension is deleted.",
                }),
            },
            "optional": {
                "caption": ("STRING", {
                    "forceInput": True,
                    "tooltip": "Text to save next to each image (for training datasets), e.g. from a vision node.",
                }),
                "caption_prefix": ("STRING", {
                    "default": "",
                    "tooltip": "Put before the caption, e.g. a trigger word. Followed by ', ' unless it ends "
                               "in a space or punctuation. With no caption, it is the whole caption.",
                }),
                "caption_extension": (CAPTION_EXTENSIONS, {"default": ".txt", "tooltip": "File extension of the caption file saved next to each image. Only used when there is a caption or prefix."}),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("paths",)
    OUTPUT_TOOLTIPS = ("The saved files, relative to the output folder, one per line.",)
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "RulZnodes"
    DESCRIPTION = (
        "Save images under a name you choose (a loader's filename, for example) as PNG, JPEG or WebP, "
        "optionally with a caption .txt next to each one."
    )

    def save(self, images, filename="ComfyUI", suffix="", subfolder="", format="png", quality=95,
             embed_workflow=True, on_exists="add number", caption=None, caption_prefix="",
             caption_extension=".txt", prompt=None, extra_pnginfo=None):
        if format not in EXTENSIONS:
            raise ValueError(f"Save Image: unknown format '{format}'.")
        shape = tuple(getattr(images, "shape", ()))
        if len(shape) != 4 or shape[1] < 1 or shape[2] < 1 or shape[3] < 1:
            raise ValueError(
                "Save Image: expected images shaped [batch, height, width, channels] with at least 1 channel, "
                f"got {shape}")
        if shape[0] == 0:
            print("[RulZ Save Image] no images to save")
            return {"ui": {"images": []}, "result": ("",)}
        folder, rel_folder = output_folder(subfolder)
        os.makedirs(folder, exist_ok=True)
        ext = EXTENSIONS[format]
        text = join_caption(caption_prefix, caption)
        caption_ext = caption_extension if text else None
        embed = bool(embed_workflow) and not _metadata_disabled()
        overwrite = on_exists == "overwrite"
        base = clean_name(f"{filename}{suffix}")
        metadata = _metadata(format, prompt, extra_pnginfo, embed)

        count = images.shape[0]
        width = max(2, len(str(count)))
        results, paths, notes = [], [], []
        for i in range(count):
            stem = base if count == 1 else f"{base}_{i + 1:0{width}d}"
            stem = _free_stem(folder, stem, ext, caption_ext, overwrite)
            name = stem + ext
            try:
                note = _save(_to_pil(images[i]), os.path.join(folder, name), format, quality, metadata)
            except OSError as e:
                raise OSError(f"Save Image: cannot write '{name}': {e}") from e
            if note:
                notes.append(f"{name}: {note}")
            if text:
                try:
                    with open(os.path.join(folder, stem + caption_ext), "w", encoding="utf-8", newline="\n") as f:
                        f.write(text + "\n")
                except OSError as e:
                    raise OSError(f"Save Image: cannot write '{stem + caption_ext}': {e}") from e
            if overwrite and text:
                # An old caption with the other extension next to the overwritten image would no longer match it.
                # Without a caption nothing is deleted: a .txt next to the image may be the user's own.
                for old_ext in CAPTION_EXTENSIONS:
                    old = os.path.join(folder, stem + old_ext)
                    if old_ext != caption_ext and os.path.isfile(old):
                        try:
                            os.remove(old)
                        except OSError as e:
                            print(f"[RulZ Save Image] could not remove old caption '{stem + old_ext}': {e}")
            results.append({"filename": name, "subfolder": rel_folder, "type": "output"})
            paths.append(f"{rel_folder}/{name}" if rel_folder else name)

        for note in notes:
            print(f"[RulZ Save Image] {note}")
        return {"ui": {"images": results}, "result": ("\n".join(paths),)}


NODE_CLASS_MAPPINGS = {"RulZSaveImage": RulZSaveImage}
NODE_DISPLAY_NAME_MAPPINGS = {"RulZSaveImage": "RulZ Save Image"}
