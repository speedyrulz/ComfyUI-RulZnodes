import hashlib
import os

import numpy as np
import torch
from PIL import Image, ImageOps, ImageSequence

import folder_paths
import node_helpers

from .image_utils import to_float_rgb

try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
    HEIF_AVAILABLE = True
except ImportError:
    HEIF_AVAILABLE = False
    print(
        "[ImageLoadFilenameHEIC] pillow-heif is not installed; HEIC/HEIF files "
        "cannot be loaded. Run: pip install pillow-heif"
    )

IMAGE_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff", ".jfif",
}
HEIF_EXTENSIONS = {".heic", ".heif"}


if HEIF_AVAILABLE:
    try:
        from . import heic_preview

        heic_preview.install()
    except Exception as e:
        print(f"[ImageLoadFilenameHEIC] HEIC preview disabled: {e}")


def _list_images():
    exts = IMAGE_EXTENSIONS | (HEIF_EXTENSIONS if HEIF_AVAILABLE else set())
    input_dir = folder_paths.get_input_directory()
    with os.scandir(input_dir) as entries:
        files = [
            e.name
            for e in entries
            if os.path.splitext(e.name)[1].lower() in exts and e.is_file()
        ]
    return sorted(files)


class LoadImageWithFilenameHEIC:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"image": (_list_images(), {"image_upload": True})},
        }

    CATEGORY = "RulZnodes"
    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("image", "mask", "filename")
    FUNCTION = "load_image"

    def load_image(self, image, first_frame_only=False):
        image_path = folder_paths.get_annotated_filepath(image)
        img = node_helpers.pillow(Image.open, image_path)

        output_images = []
        output_masks = []
        w, h = None, None

        # Multi-picture JPEGs (MPO, from many phones and cameras) store extras such
        # as a second stereo view or a depth map as further frames; only the first
        # one is the photo.
        frames = (img,) if img.format == "MPO" else ImageSequence.Iterator(img)
        for frame in frames:
            frame = node_helpers.pillow(ImageOps.exif_transpose, frame)

            if not output_images:
                w, h = frame.size
            if frame.size != (w, h):
                continue

            output_images.append(torch.from_numpy(to_float_rgb(frame))[None,])

            if "A" in frame.getbands():
                alpha = np.array(frame.getchannel("A")).astype(np.float32) / 255.0
                mask = 1.0 - torch.from_numpy(alpha)
            elif frame.mode in ("P", "L", "RGB") and "transparency" in frame.info:
                alpha = np.array(frame.convert("RGBA").getchannel("A")).astype(np.float32) / 255.0
                mask = 1.0 - torch.from_numpy(alpha)
            else:
                mask = torch.zeros((h, w), dtype=torch.float32)
            output_masks.append(mask.unsqueeze(0))
            if first_frame_only:
                break  # later frames of an animation are never decoded

        if len(output_images) > 1:
            output_image = torch.cat(output_images, dim=0)
            output_mask = torch.cat(output_masks, dim=0)
        else:
            output_image = output_images[0]
            output_mask = output_masks[0]

        # Name of the file without directory (and annotation) or extension.
        filename = os.path.splitext(os.path.basename(image_path))[0]
        return (output_image, output_mask, filename)

    @classmethod
    def IS_CHANGED(cls, image):
        image_path = folder_paths.get_annotated_filepath(image)
        m = hashlib.sha256()
        with open(image_path, "rb") as f:
            m.update(f.read())
        return m.digest().hex()

    @classmethod
    def VALIDATE_INPUTS(cls, image):
        if not folder_paths.exists_annotated_filepath(image):
            return f"Invalid image file: {image}"
        return True


class LoadImageBatchHEIC(LoadImageWithFilenameHEIC):
    """Same loader as RulZ Load Image (HEIC). The list of dropped images lives in the
    frontend (web/heic_batch.js). In the default mode the frontend moves `image` on to
    the next one after each queued run, so the backend loads only the current image.
    With `output_mode` on, the frontend sends the whole list in `image_list` (one file
    name per line) and every image is loaded in the one run.

    The outputs are lists (OUTPUT_IS_LIST), so images of different sizes can follow
    each other; in the default mode they hold one item."""

    OUTPUT_IS_LIST = (True, True, True)

    @classmethod
    def INPUT_TYPES(cls):
        types = super().INPUT_TYPES()
        types["optional"] = {
            "output_mode": (
                "BOOLEAN",
                {
                    "default": False,
                    "label_off": "one image per run",
                    "label_on": "all images as a list",
                },
            ),
            # Filled in by the frontend at queue time; hidden there.
            "image_list": ("STRING", {"default": "", "multiline": False}),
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
        for entry in self._entries(image, output_mode, image_list):
            img, mask, name = loader(entry)
            images.append(img)
            masks.append(mask)
            names.append(name)
        return (images, masks, names)

    @classmethod
    def IS_CHANGED(cls, image, output_mode=False, image_list=""):
        if not output_mode:
            return super().IS_CHANGED(image)
        m = hashlib.sha256()
        for entry in cls._entries(image, output_mode, image_list):
            m.update(super().IS_CHANGED(entry).encode())
        return m.digest().hex()

    @classmethod
    def VALIDATE_INPUTS(cls, image, output_mode=False, image_list=""):
        # In list mode only the files that will be loaded are checked: `image` is
        # unused when the list has entries.
        for entry in cls._entries(image, output_mode, image_list):
            if not folder_paths.exists_annotated_filepath(entry):
                return f"Invalid image file: {entry}"
        return True


NODE_CLASS_MAPPINGS = {
    "LoadImageWithFilenameHEIC": LoadImageWithFilenameHEIC,
    "LoadImageBatchHEIC": LoadImageBatchHEIC,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "LoadImageWithFilenameHEIC": "RulZ Load Image (HEIC)",
    "LoadImageBatchHEIC": "RulZ Load Image Batch (HEIC)",
}
