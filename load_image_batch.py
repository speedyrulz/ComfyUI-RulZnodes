import json
import datetime
import tempfile
import os
import re
import threading

from PIL import Image

import folder_paths

from .image_utils import decode_image_file, image_extensions

# Folders whose names start with these are not walked in recursive mode (hidden and
# Windows system folders such as $RECYCLE.BIN), as in the Image Browser.
_SKIP_PREFIXES = (".", "$")

# Progress is persisted per-directory so a batch resumes from where it left off,
# even across ComfyUI restarts. It lives in ComfyUI's user folder, which survives
# updates of this pack. Progress saved by older versions inside the pack folder is
# picked up until the new file exists.
STATE_FILE = os.path.join(folder_paths.get_user_directory(), "rulznodes", "batch_state.json")
_LEGACY_STATE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "batch_state.json")
_lock = threading.Lock()


def _load_state():
    path = STATE_FILE if os.path.exists(STATE_FILE) else _LEGACY_STATE_FILE
    try:
        with open(path, "r", encoding="utf-8") as f:
            state = json.load(f)
        if not isinstance(state, dict):
            raise ValueError("progress is not an object")
        return state
    except FileNotFoundError:
        return {}
    except (ValueError, UnicodeDecodeError) as e:
        corrupt = path + ".corrupt-" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        try:
            os.replace(path, corrupt)
            print(f"[LoadImageBatchSimple] invalid progress {path} moved to {corrupt}: {e}")
            return {}
        except OSError as move_error:
            print(f"[LoadImageBatchSimple] could not move invalid progress {path} to {corrupt}: {move_error}")
            return None
    except OSError as e:
        print(f"[LoadImageBatchSimple] could not read progress {path}; not saving progress: {e}")
        return None


def _save_state(state):
    tmp = None
    try:
        folder = os.path.dirname(STATE_FILE)
        os.makedirs(folder, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=folder, prefix="batch_state.", suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, STATE_FILE)
    except OSError as e:
        # Losing the bookmark is better than failing the run.
        print(f"[LoadImageBatchSimple] could not save progress to {STATE_FILE}: {e}")
    finally:
        if tmp is not None and os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass


def _resolve_dir(directory):
    """The directory as typed -> absolute path. Accepts ~ and surrounding quotes
    (Windows "Copy as path" adds them). Empty means ComfyUI's input folder."""
    directory = directory.strip().strip("\"'").strip()
    if not directory:
        return folder_paths.get_input_directory()
    return os.path.abspath(os.path.expanduser(directory))


def _natural_key(name):
    # "img2" sorts before "img10", as in a file browser and the HEIC batch node.
    return [int(part) if part.isdecimal() else part.lower() for part in re.split(r"(\d+)", name)]


def _path_key(relpath):
    # Natural order per folder level, so "a/img2" sorts before "a/img10".
    return [_natural_key(part) for part in relpath.split("/")]


def _iter_images(directory, recursive=False):
    """Image files in `directory` as paths relative to it (with "/" between folders), in
    listing order. Only the folder itself unless `recursive`."""
    exts = tuple(image_extensions())
    if not recursive:
        # scandir: whether an entry is a file comes with the listing (no stat per file
        # on Windows), which matters for big folders on a network share.
        with os.scandir(directory) as entries:
            for e in entries:
                if not e.name.startswith(".") and e.name.lower().endswith(exts) and e.is_file():
                    yield e.name
        return
    for folder, subdirs, names in os.walk(directory):
        subdirs[:] = [d for d in subdirs if not d.startswith(_SKIP_PREFIXES)]
        rel = os.path.relpath(folder, directory)
        prefix = "" if rel == "." else rel.replace(os.sep, "/") + "/"
        for n in names:
            # Dot files are hidden files, and macOS writes a "._IMG_1.jpg" beside every IMG_1.jpg on exFAT
            # drives and network shares: not images. The Image Browser hides them too.
            if not n.startswith(".") and n.lower().endswith(exts):
                yield prefix + n


def _list_images(directory, recursive=False):
    """Image files in `directory` as paths relative to it (with "/" between folders), in
    natural order. Only the folder itself unless `recursive`."""
    if not os.path.isdir(directory):
        return []
    return sorted(_iter_images(directory, recursive), key=_path_key if recursive else _natural_key)


def _has_images(directory, recursive=False):
    """Whether `directory` has an image file; stops at the first one instead of listing the
    whole folder (load() lists it anyway, so validation does not need to)."""
    if not os.path.isdir(directory):
        return False
    found = _iter_images(directory, recursive)
    try:
        return next(found, None) is not None
    finally:
        found.close()  # closes the folder listing now, not when the generator is collected


def _state_key(directory, recursive):
    # The plain folder for the folder alone, as older versions saved it, so their
    # progress carries over. Recursive mode keeps its own place in the same folder.
    return directory + "|recursive" if recursive else directory


def _load_image(path):
    """(image [1, H, W, 3], mask [1, H, W]): the first frame, decoded like the HEIC loaders."""
    return decode_image_file(path, first_frame_only=True)


class LoadImageBatchSimple:
    """
    Steps through every image in a directory, one image per queued run.
    Progress is remembered per directory, so queueing 5 then 5 again covers all 10.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "directory": ("STRING", {"default": "", "tooltip": "Folder to read. Empty = ComfyUI's input folder. ~ and quoted paths work."}),
                "reset": ("BOOLEAN", {"default": False, "label_on": "restart from first image", "label_off": "resume", "tooltip": "Off: continue from where the last run stopped (progress is remembered per folder). On: load the first image. While it is on, every run loads the first image, so turn it off again after one run."}),
                "loop": ("BOOLEAN", {"default": True, "label_on": "wrap around at end", "label_off": "stay on last image", "tooltip": "What happens after the last image. On: start again from the first. Off: keep loading the last image."}),
            },
            # Optional and last, so workflows saved before it existed load unchanged.
            "optional": {
                "recursive": ("BOOLEAN", {
                    "default": False, "label_on": "include subfolders", "label_off": "this folder only",
                    "tooltip": "Also read images in subfolders, in natural path order. Hidden folders and "
                               "folders starting with $ are skipped.",
                }),
            },
        }

    # mask and name last, so links in workflows saved before they existed stay in place.
    RETURN_TYPES = ("IMAGE", "STRING", "INT", "INT", "MASK", "STRING")
    RETURN_NAMES = ("image", "filename", "total_images", "current_index", "mask", "name")
    OUTPUT_TOOLTIPS = (
        "The image (the first frame for animated files).",
        "The file name with extension. With subfolders included, the path below the folder, e.g. 'trip/IMG_0042.heic'.",
        "How many images the folder has.",
        "The position of this image, from 0.",
        "1 - alpha, so transparent areas are white. All black when the image has no transparency.",
        "The file name without folder or extension, e.g. 'IMG_0042'.",
    )
    FUNCTION = "load"
    CATEGORY = "RulZnodes"
    DESCRIPTION = (
        "Loads the images of a folder one at a time, one per queued run, and remembers where it stopped. "
        "Queue it several times to go through the whole folder."
    )

    @classmethod
    def IS_CHANGED(cls, directory, reset, loop, recursive=False):
        # Always re-run so each queued prompt advances to the next image.
        return float("nan")

    @classmethod
    def VALIDATE_INPUTS(cls, directory, reset, loop, recursive=False):
        # A linked input arrives here as None (its value is only known at run time); load() checks it then.
        if directory is None:
            return True
        if recursive is None:
            recursive = True  # images in subfolders may count: do not refuse a folder that only has those
        directory = _resolve_dir(directory)
        if not os.path.isdir(directory):
            return f"Directory not found: {directory}"
        try:
            has_images = _has_images(directory, recursive)
        except OSError as e:
            return f"Cannot read {directory}: {e}"
        if not has_images:
            return f"No images found in: {directory}"
        return True

    def load(self, directory, reset, loop, recursive=False):
        directory = _resolve_dir(directory)
        try:
            files = _list_images(directory, recursive)
        except OSError as e:
            raise RuntimeError(f"Load Image Batch: cannot read the folder '{directory}': {e}") from e
        key = _state_key(directory, recursive)
        total = len(files)
        if total == 0:
            raise FileNotFoundError(f"No images found in {directory}")

        with _lock:
            state = _load_state()
            save_progress = state is not None
            if state is None:
                state = {}
            try:
                index = 0 if reset else max(0, int(state.get(key, 0)))
            except (TypeError, ValueError, OverflowError):  # a hand-edited or damaged entry: start from the first image
                index = 0

            if index >= total:
                if loop:
                    index = 0
                else:
                    index = total - 1

            filename = files[index]
            load_error = None
            try:
                image, mask = _load_image(os.path.join(directory, *filename.split("/")))
            # A file that cannot be decoded must not block the batch forever. Other errors (out of
            # memory and the like) are raised as they are, without moving on past this image.
            except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as e:
                load_error = e

            # Store the position for the *next* run, also when this image failed.
            next_index = index + 1
            if next_index >= total and loop:
                next_index = 0
            state[key] = next_index
            if save_progress:
                _save_state(state)

            if load_error is not None:
                # the index the next run will really use (without loop it stays on the last image)
                moves_on = save_progress and not reset and min(next_index, total - 1) != index
                raise RuntimeError(
                    f"Could not load image {index + 1}/{total} '{filename}': {load_error}. "
                    + ("The next run moves on to the next image." if moves_on
                       else "Remove or replace that file to go on.")
                ) from load_error

        name = os.path.splitext(filename.rsplit("/", 1)[-1])[0]
        print(f"[LoadImageBatchSimple] {index + 1}/{total}: {filename}")

        text = f"{index + 1} / {total}  —  {filename}"
        if not save_progress:
            text += "  (progress file unreadable: progress is not saved, see the console)"
        return {
            "ui": {"text": [text]},
            "result": (image, filename, total, index, mask, name),
        }


NODE_CLASS_MAPPINGS = {"LoadImageBatchSimple": LoadImageBatchSimple}
NODE_DISPLAY_NAME_MAPPINGS = {"LoadImageBatchSimple": "RulZ Simple Load Image Batch"}
