import bisect
import json
import datetime
import tempfile
import os
import re
import threading

from PIL import Image

import folder_paths

from .image_utils import ImageReadError, decode_image_file, image_extensions, say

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
# Positions that could not be written to STATE_FILE. They are used until a write works again,
# so a folder that cannot be written to does not give the same image on every run.
_unsaved = {}
# The positions as last written, for a run in which STATE_FILE cannot be read.
_known = {}
# Positions counted without knowing the saved place (STATE_FILE could not be read since the start). They are used
# only until the file can be read again: then a place in the file counts more.
_blind = {}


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
            say(f"[RulZ Simple Load Image Batch] invalid progress {path} moved to {corrupt}: {e}")
            return {}
        except OSError as move_error:
            say(f"[RulZ Simple Load Image Batch] could not move invalid progress {path} to {corrupt}: {move_error}")
            return None
    except OSError as e:
        say(f"[RulZ Simple Load Image Batch] could not read progress {path}; not saving progress: {e}")
        return None


def _save_state(state):
    """Write the progress file; returns whether that worked."""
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
        return True
    except OSError as e:
        # Losing the bookmark is better than failing the run.
        say(f"[RulZ Simple Load Image Batch] could not save progress to {STATE_FILE}: {e}")
        return False
    finally:
        if tmp is not None and os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass


def _typed_folder(text):
    """A folder path as typed or pasted -> absolute path, "" for none. ~ works, and so do quotes around
    the path (Windows "Copy as path" adds them). A folder's own name can end in a space or a quote, so
    the text is first tried as it is, then without one pair of quotes, before all of them are dropped."""
    bare = text.strip()
    plain = bare.strip("\"'").strip()
    if not plain:
        return ""
    unquoted = bare[1:-1] if bare[0] == bare[-1] and bare[0] in "\"'" else bare
    for exact in (text, unquoted):
        if exact != plain:
            path = os.path.abspath(os.path.expanduser(exact))
            if os.path.isdir(path):
                return path
    return os.path.abspath(os.path.expanduser(plain))


def _resolve_dir(directory):
    """The directory as typed -> absolute path. Empty means ComfyUI's input folder."""
    return _typed_folder(directory) or folder_paths.get_input_directory()


def _not_found(typed, resolved):
    """The message for a folder that is not there. A path that was not typed in full gets a hint."""
    plain = typed.strip().strip("\"'").strip()
    if plain and not os.path.isabs(os.path.expanduser(plain)):
        return f"Folder not found: {resolved}. Type the full path of the folder."
    return f"Folder not found: {resolved}"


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


def _start_index(files, saved, names, sort_key):
    """Position in `files` of the image to load now.

    `saved` is the position stored after the last run, `names` the file names stored with it (none in
    progress saved by older versions). A position alone points at the wrong image once finished files
    are taken out of the folder or new ones added, so the names decide when there are any: go on after
    the last image; when that one is gone (deleted, moved, renamed), with the one that was to follow it;
    when both are gone, with the first one that sorts after the last image."""
    try:
        index = max(0, int(saved))
    except (TypeError, ValueError, OverflowError):  # a hand-edited or damaged entry: start from the first image
        return 0
    # Names that belong to another position are old: an older version of the pack, or somebody editing
    # the file, has changed the position since.
    if not isinstance(names, dict) or names.get("index") != saved or not isinstance(names.get("last"), str):
        return index
    last, following = names["last"], names.get("next")
    finished = index == 0  # the last run was at the end of the list and wrapped around
    if last in files:
        after = files.index(last) + 1
        return 0 if finished and after >= len(files) else after
    if finished:
        return 0
    if following in files:
        return files.index(following)
    after = bisect.bisect_left(files, sort_key(last), key=sort_key)
    if after == len(files):
        some = names.get("some")
        if not isinstance(some, list) or not any(name in files for name in some):
            return 0  # another set of files, or all of them renamed
    return after


def _load_image(path):
    """(image [1, H, W, 3], mask [1, H, W]): the first frame, decoded like the HEIC loaders."""
    return decode_image_file(path, first_frame_only=True)


_SUBFOLDER_HINT = ". Turn on recursive to include subfolders."


class LoadImageBatchSimple:
    """
    Steps through every image in a directory, one image per queued run.
    Progress is remembered per directory, so queueing 5 then 5 again covers all 10.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "directory": ("STRING", {"default": "", "tooltip": "Folder to read, as a full path. Empty = ComfyUI's input folder. A path that is not full is looked up from the folder ComfyUI was started in (usually its program folder), not from input. ~ and quoted paths work."}),
                "reset": ("BOOLEAN", {"default": False, "label_on": "restart", "label_off": "resume", "tooltip": "Off: continue from where the last run stopped (progress is remembered per folder). On: load the first image. While it is on, every run loads the first image, so turn it off again after one run."}),
                "loop": ("BOOLEAN", {"default": True, "label_on": "wrap", "label_off": "stay", "tooltip": "What happens after the last image. On: start again from the first. Off: keep loading the last image."}),
            },
            # Optional and last, so workflows saved before it existed load unchanged.
            "optional": {
                "recursive": ("BOOLEAN", {
                    "default": False, "label_on": "subfolders", "label_off": "off",
                    "tooltip": "Also read the images in subfolders. Files and folders are sorted together by name, "
                               "with img2 before img10. Folders whose names start with . or $ are skipped.",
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
        "The image's mask: white where the image is transparent. All black when it has no transparency.",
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
    def VALIDATE_INPUTS(cls, directory, recursive=False):
        # Only what is checked here: ComfyUI repeats the message for every input this takes.
        if directory is None:  # it comes from a connected node, so load() checks it
            return True
        typed, directory = directory, _resolve_dir(directory)
        if not os.path.isdir(directory):
            return _not_found(typed, directory)
        try:
            has_images = _has_images(directory, recursive is None or recursive)  # None: connected
        except OSError as e:
            return f"Cannot read {directory}: {e}"
        if not has_images:
            return f"No images found in: {directory}{_SUBFOLDER_HINT if recursive is False else ''}"
        return True

    def load(self, directory, reset, loop, recursive=False):
        typed, directory = directory, _resolve_dir(directory)
        try:
            files = _list_images(directory, recursive)
        except OSError as e:
            raise RuntimeError(f"RulZ Simple Load Image Batch: cannot read the folder '{directory}': {e}") from e
        key = _state_key(directory, recursive)
        total = len(files)
        if total == 0:
            if not os.path.isdir(directory):
                raise FileNotFoundError(_not_found(typed, directory))
            raise FileNotFoundError(f"No images found in {directory}{'' if recursive else _SUBFOLDER_HINT}")

        names_key = key + "|names"

        with _lock:
            state = _load_state()
            save_progress = state is not None
            if state is None:
                blind = key not in _known and key not in _unsaved
                state = {**_blind, **_known, **_unsaved}
            else:
                blind = False
                state = {**_blind, **state, **_unsaved}
                _blind.clear()
            index = 0
            if not reset:
                index = _start_index(files, state.get(key, 0), state.get(names_key),
                                     _path_key if recursive else _natural_key)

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
            position = {
                key: next_index,
                names_key: {
                    "index": next_index,
                    "last": filename,
                    "some": files[::max(1, total // 16)],  # to tell another set of files from a few deleted ones
                    "next": files[next_index] if next_index < total else None,
                },
            }
            save_progress = save_progress and _save_state({**state, **position})
            if save_progress:
                _unsaved.clear()
                _known.clear()
                _known.update(state, **position)
            elif blind:
                _blind.update(position)
            else:
                _unsaved.update(position)

            if load_error is not None:
                # the index the next run will really use (without loop it stays on the last image)
                moves_on = not reset and min(next_index, total - 1) != index
                # The line below says what to do, so only the decoder's own words are taken from a read error.
                reason = load_error.detail if isinstance(load_error, ImageReadError) else load_error
                raise RuntimeError(
                    f"Could not load image {index + 1}/{total} '{filename}': {reason}. "
                    + ("The next run moves on to the next image." if moves_on
                       else "Remove or replace that file to go on.")
                ) from load_error

        name = os.path.splitext(filename.rsplit("/", 1)[-1])[0]
        say(f"[RulZ Simple Load Image Batch] {index + 1}/{total}: {filename}")

        text = f"{index + 1} / {total}  —  {filename}"
        if not save_progress:
            text += "  (progress is not saved, only kept until ComfyUI restarts; see the console)"
        return {
            "ui": {"text": [text]},
            "result": (image, filename, total, index, mask, name),
        }


NODE_CLASS_MAPPINGS = {"LoadImageBatchSimple": LoadImageBatchSimple}
NODE_DISPLAY_NAME_MAPPINGS = {"LoadImageBatchSimple": "RulZ Simple Load Image Batch"}
