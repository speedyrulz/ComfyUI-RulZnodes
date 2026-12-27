import hashlib

import comfy.model_management
import comfy.utils
import folder_paths

from .image_utils import hash_file
from .load_image_heic import LoadImageWithFilenameHEIC, _list_images

MAX_SLOTS = 16
SLOT_NAMES = tuple(f"image_{i}" for i in range(1, MAX_SLOTS + 1))


def _count_of(value):
    """The slot count as an int clamped to 1..MAX_SLOTS (for use where the value is
    not validated yet)."""
    try:
        return max(1, min(MAX_SLOTS, int(value)))
    except (TypeError, ValueError):
        return 1


def _slot_tooltip(i):
    return f"Image file for output image_{i}, from ComfyUI's input folder. Used when count is {i} or more."


class LoadImageReferenceHEIC:
    """Several RulZ Load Image (HEIC) loaders in one node, for reference images.
    `count` slots are shown, validated, hashed and loaded; the frontend
    (web/heic_reference.js) hides the rest and removes their outputs."""

    @classmethod
    def INPUT_TYPES(cls):
        files = _list_images()
        # Only image_1 is required, so a workflow with fewer slots in use carries no
        # stale file names for the hidden ones.
        optional = {name: (files, {"tooltip": _slot_tooltip(i)}) for i, name in enumerate(SLOT_NAMES[1:], start=2)}
        return {
            "required": {
                "count": ("INT", {"default": 1, "min": 1, "max": MAX_SLOTS, "step": 1, "tooltip": f"How many images to load, from 1 to {MAX_SLOTS}. Slots above this number are hidden and output nothing."}),
                SLOT_NAMES[0]: (files, {"tooltip": _slot_tooltip(1)}),
            },
            "optional": optional,
        }

    CATEGORY = "RulZnodes"
    RETURN_TYPES = ("IMAGE",) * MAX_SLOTS
    RETURN_NAMES = SLOT_NAMES
    OUTPUT_TOOLTIPS = tuple(
        f"The image chosen in {name}. Outputs above count are hidden and give no image." for name in SLOT_NAMES
    )
    DESCRIPTION = (
        "Loads up to 16 images from the input folder, including HEIC and HEIF files, for use as reference images. "
        "Set count to show that many image slots."
    )
    FUNCTION = "load_images"

    def load_images(self, count=1, **slots):
        count = _count_of(count)
        loader = LoadImageWithFilenameHEIC()
        progress = comfy.utils.ProgressBar(count)
        out = []
        for i, name in enumerate(SLOT_NAMES, start=1):
            if i > count:
                out.append(None)
                continue
            comfy.model_management.throw_exception_if_processing_interrupted()
            # Same loading as the single node (frames, EXIF, MPO, 16-bit); its mask
            # and filename are not used here.
            out.append(loader.load_image(slots[name])[0])
            progress.update(1)
        return tuple(out)

    @classmethod
    def IS_CHANGED(cls, count=1, **slots):
        # A linked count arrives as None (it is known only at run time): hash every slot, so an edited file in
        # any of them is seen.
        count = MAX_SLOTS if count is None else _count_of(count)
        m = hashlib.sha256()
        m.update(str(count).encode())
        for name in SLOT_NAMES[:count]:
            value = slots.get(name)
            m.update(f"\0{name}\0{value}\0".encode("utf-8", "replace"))
            if not isinstance(value, str) or not value:
                continue  # linked (None) or empty: no file of its own to hash
            try:
                hash_file(m, folder_paths.get_annotated_filepath(value))
            except (OSError, TypeError, ValueError, KeyError):
                # Validation reports a missing file; nothing to hash here.
                m.update(b"\0missing")
        return m.hexdigest()

    # `**slots` makes ComfyUI skip its own combo check (an image that is not in the
    # list yet, or a stale file in a hidden slot, must not fail the run), so the
    # count and every visible slot are checked here instead.
    @classmethod
    def VALIDATE_INPUTS(cls, count=1, **slots):
        # A linked input arrives as None: its value is known only at run time, where loading checks it. With a
        # linked count, the slots that have a file are checked and empty ones are left to the run.
        linked_count = count is None
        try:
            n = MAX_SLOTS if linked_count else int(count)
        except (TypeError, ValueError):
            return f"Invalid count: {count}"
        if not 1 <= n <= MAX_SLOTS:
            return f"Count must be from 1 to {MAX_SLOTS}, not {n}"
        for i, name in enumerate(SLOT_NAMES[:n], start=1):
            value = slots.get(name)
            if value is None and (linked_count or name in slots):
                continue  # linked, or not known yet
            if not isinstance(value, str) or not value:
                return f"Image {i}: no image file selected. Pick or upload one, or lower count."
            if not folder_paths.exists_annotated_filepath(value):
                return f"Image {i}: '{value}' was not found in ComfyUI's input folder. Pick another file or upload it again."
        return True


NODE_CLASS_MAPPINGS = {"LoadImageReferenceHEIC": LoadImageReferenceHEIC}
NODE_DISPLAY_NAME_MAPPINGS = {
    "LoadImageReferenceHEIC": "RulZ Load Image (HEIC) - Reference"
}
