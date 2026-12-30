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


def _slot_problem(count, slots, validating=False):
    """What is wrong with the first `count` slots, or None. While `validating`, a slot that is there but None has its
    file name wired from another node: it is known only when the node runs, and load_images() checks it then."""
    for i, name in enumerate(SLOT_NAMES[:count], start=1):
        value = slots.get(name)
        if validating and value is None and name in slots:
            continue
        if not isinstance(value, str) or not value:
            return f"Image {i}: no image file selected. Pick or upload one" + (", or lower count." if i > 1 else ".")
        if not folder_paths.exists_annotated_filepath(value):
            return f"Image {i}: '{value}' was not found in ComfyUI's input folder. Pick another file or upload it again."
    return None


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
        # Again here: a count wired from another node is not known when the inputs are validated.
        problem = _slot_problem(count, slots)
        if problem:
            raise ValueError(f"RulZ Load Image (HEIC) - Reference: {problem}")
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
            loader.node_label = f"RulZ Load Image (HEIC) - Reference: Image {i}"
            out.append(loader.load_image(slots[name])[0])
            progress.update(1)
        return tuple(out)

    @classmethod
    def IS_CHANGED(cls, count=1, **slots):
        # None: count comes from a connected node, so any slot may be loaded.
        count = MAX_SLOTS if count is None else _count_of(count)
        if any(name in slots and slots[name] is None for name in SLOT_NAMES[:count]):
            # A file name wired from another node is not known yet, and the file it names may have been replaced:
            # NaN is never equal to the last run's value, so the images are loaded again.
            return float("nan")
        m = hashlib.sha256()
        m.update(str(count).encode())
        for name in SLOT_NAMES[:count]:
            value = slots.get(name)
            m.update(f"\0{name}\0{value}\0".encode("utf-8", "replace"))
            if not isinstance(value, str) or not value:
                continue  # empty: no file to hash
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
        try:
            # None: count comes from a connected node. There is always slot 1; load_images() checks the rest.
            n = 1 if count is None else int(count)
        except (TypeError, ValueError):
            return f"Invalid count: {count}"
        if not 1 <= n <= MAX_SLOTS:
            return f"Count must be from 1 to {MAX_SLOTS}, not {n}"
        return _slot_problem(n, slots, validating=True) or True


NODE_CLASS_MAPPINGS = {"LoadImageReferenceHEIC": LoadImageReferenceHEIC}
NODE_DISPLAY_NAME_MAPPINGS = {
    "LoadImageReferenceHEIC": "RulZ Load Image (HEIC) - Reference"
}
