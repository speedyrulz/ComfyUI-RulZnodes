import hashlib
import os

from . import image_utils
# Re-exported: image_browser and older code import these names from here.
from .image_utils import HEIF_AVAILABLE, HEIF_EXTENSIONS, IMAGE_EXTENSIONS, decode_image_file  # noqa: F401
from .image_utils import CutOffHeicError, ImageReadError

import comfy.model_management
import comfy.utils
import folder_paths


if HEIF_AVAILABLE:
    try:
        from . import heic_preview

        heic_preview.install()
    except Exception as e:
        print(f"[RulZ Load Image (HEIC)] HEIC preview disabled: {e}")


def _list_images():
    exts = image_utils.image_extensions()
    input_dir = folder_paths.get_input_directory()
    try:
        with os.scandir(input_dir) as entries:
            files = [
                e.name
                for e in entries
                if os.path.splitext(e.name)[1].lower() in exts and e.is_file()
            ]
    except OSError:  # no input folder yet: an empty list keeps the node registering
        return []
    return sorted(files)


NO_IMAGE = "No image is selected. Pick or upload one."


def _not_found(image):
    return f"'{image}' was not found in ComfyUI's input folder. Pick another file or upload it again."


def image_problem(image):
    """What is wrong with the picked image name, or None."""
    if not isinstance(image, str) or not image:
        return NO_IMAGE
    return None if folder_paths.exists_annotated_filepath(image) else _not_found(image)


class LoadImageWithFilenameHEIC:
    node_label = "RulZ Load Image (HEIC)"  # the name an error starts with

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"image": (_list_images(), {"image_upload": True, "tooltip": "An image file in ComfyUI's input folder. Use the upload button to add one. HEIC, HEIF and the usual formats work."})},
        }

    CATEGORY = "RulZnodes"
    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("image", "mask", "filename")
    OUTPUT_TOOLTIPS = (
        "The loaded image. An animated file gives one image per frame.",
        "The image's mask: white where the image is transparent. All black when it has no transparency.",
        "The file name without folder or extension.",
    )
    DESCRIPTION = (
        "Loads an image from the input folder, including HEIC and HEIF files, and also outputs "
        "its mask and its file name without the extension."
    )
    FUNCTION = "load_image"

    def load_image(self, image, first_frame_only=False):
        # Checked here too: a name from a connected node is not known when the inputs are validated.
        if not isinstance(image, str) or not image:
            raise ValueError(f"{self.node_label}: {NO_IMAGE}")
        image_path = folder_paths.get_annotated_filepath(image)
        if not os.path.exists(image_path):
            raise ValueError(f"{self.node_label}: {_not_found(image)}")
        try:
            output_image, output_mask = decode_image_file(image_path, first_frame_only)
        except (ImageReadError, CutOffHeicError) as e:
            raise ValueError(f"{self.node_label}: {e}") from e

        # Name of the file without directory (and annotation) or extension.
        filename = os.path.splitext(os.path.basename(image_path))[0]
        return (output_image, output_mask, filename)

    @classmethod
    def IS_CHANGED(cls, image):
        if image is None:  # from a connected node, not known yet: NaN never equals the last run's value
            return float("nan")
        image_path = folder_paths.get_annotated_filepath(image)
        return image_utils.hash_file(hashlib.sha256(), image_path).hexdigest()

    @classmethod
    def VALIDATE_INPUTS(cls, image=""):
        # None: connected, so load_image() checks it. The browser leaves an empty dropdown out of the request,
        # so without a default this would fail on the missing argument instead of saying what to do.
        return image is None or image_problem(image) or True


class LoadImageBatchHEIC(LoadImageWithFilenameHEIC):
    """Same loader as RulZ Load Image (HEIC). The list of dropped images lives in the
    frontend (web/heic_batch.js). In the default mode the frontend moves `image` on to
    the next one after each queued run, so the backend loads only the current image.
    With `output_mode` on, the frontend sends the whole list in `image_list` (one file
    name per line) and every image is loaded in the one run.

    The outputs are lists (OUTPUT_IS_LIST), so images of different sizes can follow
    each other; in the default mode they hold one item."""

    node_label = "RulZ Load Image Batch (HEIC)"
    OUTPUT_IS_LIST = (True, True, True)
    DESCRIPTION = (
        "Loads images from the input folder, including HEIC and HEIF files. Add several images "
        "to the node's list: each run loads the next one, or all of them as a list in one run."
    )

    @classmethod
    def INPUT_TYPES(cls):
        types = super().INPUT_TYPES()
        types["optional"] = {
            "output_mode": (
                "BOOLEAN",
                {
                    "tooltip": "Off: each queued run loads one image and then moves to the next in the list. "
                               "On: one run loads every image in the list and outputs them as lists.",
                    "default": False,
                    "label_off": "one image",
                    "label_on": "list",
                },
            ),
            # Filled in by the frontend at queue time; hidden there.
            "image_list": ("STRING", {"default": "", "multiline": False, "tooltip": "Set by the node when you queue: the file names of the list, one per line. It is hidden; you do not edit it."}),
        }
        return types

    @staticmethod
    def _entries(image, output_mode, image_list):
        """The files to load: the lines of `image_list` in list mode (or `image` when
        there are none, as in an API-format run), else just `image`."""
        if output_mode:
            # Names are kept exactly (a file may start or end with a space); only
            # blank lines are skipped.
            lines = [ln for ln in str(image_list or "").splitlines() if ln.strip()]
            if lines:
                return lines
        return [image]

    def load_image(self, image, output_mode=False, image_list=""):
        loader = super().load_image
        images, masks, names = [], [], []
        entries = self._entries(image, output_mode, image_list)
        progress = comfy.utils.ProgressBar(len(entries))
        for entry in entries:
            # A long list takes minutes and ComfyUI itself only looks for a cancel between nodes.
            comfy.model_management.throw_exception_if_processing_interrupted()
            img, mask, name = loader(entry)
            images.append(img)
            masks.append(mask)
            names.append(name)
            progress.update(1)
        return (images, masks, names)

    @classmethod
    def IS_CHANGED(cls, image, output_mode=False, image_list=""):
        # None: output_mode comes from a connected node and is not known yet, so look at everything either
        # mode may load.
        if output_mode is not None and not output_mode:
            return super().IS_CHANGED(image)
        m = hashlib.sha256()
        entries = cls._entries(image, True, image_list)
        if output_mode is None and image not in entries:
            entries = [image, *entries]
        if None in entries:  # the image comes from a connected node
            return float("nan")
        for entry in entries:
            m.update(super().IS_CHANGED(entry).encode())
        return m.digest().hex()

    @classmethod
    def VALIDATE_INPUTS(cls, image="", output_mode=False, image_list=""):
        # In list mode only the files that will be loaded are checked: `image` is
        # unused when the list has entries.
        for entry in cls._entries(image, output_mode, image_list):
            problem = entry is not None and image_problem(entry)  # None: connected
            if problem:
                return problem
        return True


NODE_CLASS_MAPPINGS = {
    "LoadImageWithFilenameHEIC": LoadImageWithFilenameHEIC,
    "LoadImageBatchHEIC": LoadImageBatchHEIC,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "LoadImageWithFilenameHEIC": "RulZ Load Image (HEIC)",
    "LoadImageBatchHEIC": "RulZ Load Image Batch (HEIC)",
}
