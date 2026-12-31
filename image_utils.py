"""Shared decoding for the RulZ image loaders: the file types, HEIC/HEIF support and the
PIL -> tensor conversion."""
import os
import struct
import sys

import numpy as np
import torch
from PIL import Image, ImageFile, ImageOps, ImageSequence, UnidentifiedImageError

import node_helpers

try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
    HEIF_AVAILABLE = True
except ImportError:
    HEIF_AVAILABLE = False
    print(
        "[RulZ Load Image (HEIC)] pillow-heif is not installed; HEIC/HEIF files "
        "cannot be loaded. Run: pip install pillow-heif"
    )

IMAGE_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff", ".jfif",
}
HEIF_EXTENSIONS = {".heic", ".heif"}
HEIF_HELP = ("HEIC/HEIF images need pillow-heif. Run: pip install pillow-heif (with ComfyUI's own Python), then restart "
             "ComfyUI.")

# EXIF orientation -> the turn that shows the picture upright, as ImageOps.exif_transpose.
EXIF_TURNS = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,
}


def exif_turn(img):
    """The Image.Transpose that stands `img` upright, or None. Reading it does not
    decode the pixels, so a preview can shrink first and turn the small copy."""
    return EXIF_TURNS.get(img.getexif().get(0x0112))


def say(message):
    """print() for a message with a file name in it. A name can hold characters the console has no
    code for (Japanese in a Windows log file, a name that is not valid UTF-8 on Linux); print() would
    raise on those and fail a run that worked, so they are written as escapes instead."""
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    print(str(message).encode(encoding, "backslashreplace").decode(encoding))


def hash_file(digest, path, chunk=1 << 20):
    """Feed a file to a hashlib object in 1 MB pieces, so a big file is never held in memory whole.
    Gives the same digest as hashing the whole content at once."""
    with open(path, "rb") as f:
        for piece in iter(lambda: f.read(chunk), b""):
            digest.update(piece)
    return digest


def image_extensions():
    """The extensions the loaders list: HEIC/HEIF only when pillow-heif is installed."""
    return IMAGE_EXTENSIONS | (HEIF_EXTENSIONS if HEIF_AVAILABLE else set())


# Greyscale modes Pillow uses for 16-bit PNG / TIFF files ("I" in older Pillow).
_HIGH_BIT_GREY_MODES = {"I", "I;16", "I;16B", "I;16L", "I;16N"}


def to_float_rgb(img: Image.Image) -> np.ndarray:
    """PIL image -> float32 [H, W, 3] array in 0..1.

    convert("RGB") clips 16-bit values at 255, so a 16-bit PNG would come out
    almost solid white. Those modes are scaled down from their full range instead.
    """
    if img.mode in _HIGH_BIT_GREY_MODES:
        grey = np.clip(np.asarray(img).astype(np.float32) / 65535.0, 0.0, 1.0)
        return np.repeat(grey[..., None], 3, axis=-1)
    if img.mode == "F":
        # 32-bit float TIFF, already 0..1; convert("RGB") would clip it to 0..255.
        grey = np.clip(np.nan_to_num(np.asarray(img, dtype=np.float32), nan=0.0), 0.0, 1.0)
        return np.repeat(grey[..., None], 3, axis=-1)
    return np.divide(np.asarray(img if img.mode == "RGB" else img.convert("RGB")), np.float32(255), dtype=np.float32)


def _invert_alpha(channel):
    """8-bit alpha channel -> float 1 - alpha, built in one float buffer (the same
    values as 1.0 - a / 255.0, without its two extra full-size float copies)."""
    return torch.from_numpy(np.array(channel)).to(torch.float32).div_(255.0).neg_().add_(1.0)


def _mask_of(frame, w, h):
    """1 - alpha, so transparent areas are white; all black without transparency."""
    if frame.mode in ("RGBA", "LA", "PA"):  # not LAB, which has a band named A too
        return _invert_alpha(frame.getchannel("A"))
    if frame.mode in ("P", "L", "RGB") and "transparency" in frame.info:
        return _invert_alpha(frame.convert("RGBA").getchannel("A"))
    return torch.zeros((h, w), dtype=torch.float32)


def _heif_cut_off(path):
    """Whether a box of the file goes on after its end. Phones store a photo as many tiles, and libheif fills the
    tiles that are missing with green instead of reporting an error."""
    with open(path, "rb") as f:
        end, pos = os.fstat(f.fileno()).st_size, 0
        while pos + 8 <= end:
            f.seek(pos)
            head = f.read(16)
            size = int.from_bytes(head[:4], "big")
            if size == 1:
                size = int.from_bytes(head[8:16], "big")
            if size < 8:  # 0: up to the end of the file
                return False
            pos += size
            if pos > end:
                return head[4:8] in (b"meta", b"mdat", b"moov")  # not data a phone adds after the last box
    return False


class ImageReadError(ValueError):
    """A file that cannot be read as an image. `detail` is what the decoder said."""

    def __init__(self, path, error):
        self.detail = str(error).strip()
        # Pillow's "cannot identify image file" says nothing new, and repeats the whole path.
        more = "" if isinstance(error, UnidentifiedImageError) else f" ({self.detail})"
        super().__init__(
            f"{os.path.basename(str(path))} could not be read as an image. The file is damaged, incomplete or not "
            f"really an image: replace it or pick another file.{more}"
        )


class CutOffHeicError(ValueError):
    """A damaged or cut-off HEIC picture. Its own message already says what to do."""


def _load_heif(frame, path):
    """Decode a HEIC picture without ComfyUI's lenient retry: in that mode pillow-heif answers a file
    whose picture data is cut off with a black picture instead of an error."""
    lenient = ImageFile.LOAD_TRUNCATED_IMAGES
    ImageFile.LOAD_TRUNCATED_IMAGES = False  # some packs turn it on for good
    try:
        if getattr(frame, "n_frames", 1) == 1 and _heif_cut_off(path):
            raise ValueError("the file ends too early")
        frame.load()
    except (OSError, EOFError, ValueError, RuntimeError, SyntaxError) as e:
        raise CutOffHeicError(
            f"{os.path.basename(str(path))} is damaged or was not copied completely, so its picture cannot be read. "
            f"Copy the file again from where it came from ({str(e).strip()})"
        ) from e
    finally:
        ImageFile.LOAD_TRUNCATED_IMAGES = lenient


def decode_image_file(path, first_frame_only=False):
    """Image file -> (image [B, H, W, 3], mask [B, H, W]).

    EXIF rotation is applied. Files with several frames (animated GIF or WebP, multi-page
    TIFF) give a batch; frames whose size differs from the first are skipped. A multi-picture
    JPEG (MPO) gives only its main photo. A cut-off JPEG or PNG gives the part that is there, as in
    ComfyUI's own loader; a cut-off HEIC with one picture is an error, because its decoder gives black or green instead.
    """
    if os.path.splitext(str(path))[1].lower() in HEIF_EXTENSIONS and not HEIF_AVAILABLE:
        raise RuntimeError(f"{os.path.basename(str(path))}: {HEIF_HELP}")
    try:
        return _decode(path, first_frame_only)
    except CutOffHeicError:
        raise
    except (OSError, EOFError, SyntaxError, ValueError, struct.error, IndexError) as e:
        # What Pillow raises for a bad file. An error with an errno (no such file, no rights, a disk that
        # cannot be read) is about the file system, not about the picture.
        if isinstance(e, OSError) and e.errno is not None:
            raise
        raise ImageReadError(path, e) from e


def _decode(path, first_frame_only):
    img = node_helpers.pillow(Image.open, path)
    try:
        output_images = []
        output_masks = []
        w, h = None, None

        # Multi-picture JPEGs (MPO, from many phones and cameras) store extras such
        # as a second stereo view or a depth map as further frames; only the first
        # one is the photo.
        frames = (img,) if img.format == "MPO" else ImageSequence.Iterator(img)
        try:
            for frame in frames:
                # Decode inside ComfyUI's wrapper, which retries a truncated file in its lenient mode
                # (exif_transpose used to be the first decode). It only copies the frame when there is
                # nothing to rotate; Pillow rotates only for orientations 2..8.
                if img.format == "HEIF" and not output_images:
                    _load_heif(frame, path)
                else:
                    node_helpers.pillow(lambda f: f.load(), frame)
                if frame.getexif().get(0x0112, 1) in (2, 3, 4, 5, 6, 7, 8):
                    frame = node_helpers.pillow(ImageOps.exif_transpose, frame)

                if not output_images:
                    w, h = frame.size
                if frame.size != (w, h):
                    continue

                output_images.append(torch.from_numpy(to_float_rgb(frame))[None,])
                output_masks.append(_mask_of(frame, w, h).unsqueeze(0))
                if first_frame_only:
                    break  # later frames of an animation are never decoded
        except (OSError, EOFError, struct.error, IndexError) as e:  # what Pillow raises for a cut-off later frame
            if not output_images:
                raise  # the first frame must decode
            say(f"[RulZ image loader] {path} is damaged after frame {len(output_images)}; "
                f"keeping the frames read so far ({e})")
    finally:
        img.close()

    if len(output_images) > 1:
        return torch.cat(output_images, dim=0), torch.cat(output_masks, dim=0)
    return output_images[0], output_masks[0]
