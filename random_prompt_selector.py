import hashlib
import os
import random
import re

import folder_paths


def _list_text_files():
    input_dir = folder_paths.get_input_directory()
    try:
        names = os.listdir(input_dir)
    except OSError:  # no input folder (yet), or its drive is gone: an empty list, so the node still shows
        return []
    files = [f for f in names if f.lower().endswith(".txt") and os.path.isfile(os.path.join(input_dir, f))]
    return sorted(files, key=str.lower)


def _file_path(prompt_file):
    """The path of a .txt file in the input folder. Anything else is "not found": ComfyUI does not check a name that
    comes from a connected node, and a workflow must not read other files of this PC."""
    base = os.path.abspath(folder_paths.get_input_directory())
    path = os.path.abspath(os.path.join(base, str(prompt_file or "")))
    inside = os.path.normcase(path).startswith(os.path.normcase(os.path.join(base, "")))
    if not inside or not path.lower().endswith(".txt"):
        raise FileNotFoundError(prompt_file)
    return path


def _not_found(prompt_file):
    if not prompt_file:
        return "RulZ Random Prompt Selector: no prompt file is selected. Press 'Browse for text file' to add one."
    return (f"RulZ Random Prompt Selector: {prompt_file} was not found in the input folder. "
            "Pick another file, or press 'Browse for text file' to add it again.")


def _read_prompts(path):
    with open(path, "rb") as f:
        data = f.read()
    # Windows Notepad can save a BOM: UTF-8 (dropped by utf-8-sig) or UTF-16 ("Unicode"). Without one, UTF-8.
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = data.decode("utf-16", errors="replace")
    else:
        text = data.decode("utf-8-sig", errors="replace")
    # split on \n, \r\n and \r only, as reading a text file does, so an ordinary file keeps its line numbers
    lines = (line.strip() for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"))
    return [line for line in lines if line]


MODES = ["random", "sequential"]
# {a|b|c}: the innermost braces that hold a "|" (braces without one are left alone).
_CHOICE = re.compile(r"\{([^{}]*\|[^{}]*)\}")
# __name__: a line from name.txt; letters, digits, spaces, - . and / (for a subfolder).
_WILDCARD = re.compile(r"__([\w\-./](?:[\w\-. /]*?[\w\-./])?)__")
MAX_DEPTH = 10


def _wildcard_dirs():
    """Where __name__ looks, in order: input/wildcards, then input."""
    input_dir = folder_paths.get_input_directory()
    return (os.path.join(input_dir, "wildcards"), input_dir)


def _wildcard_file(name):
    for base in _wildcard_dirs():
        base = os.path.abspath(base)
        path = os.path.abspath(os.path.join(base, name.strip() + ".txt"))
        # Stay inside the folder: no "..", no absolute paths. Links that the user put in it are followed.
        try:
            inside = os.path.commonpath([base, path]) == base
        except ValueError:  # Windows: on another drive
            inside = False
        if inside and os.path.isfile(path):
            return path
    return None


def expand(text, rng):
    """Expands {a|b} choices and __name__ wildcards, left to right, with `rng`. What a
    wildcard brings in is expanded too, up to MAX_DEPTH levels."""
    cache = {}

    def choice(match):
        return rng.choice(match.group(1).split("|"))

    def wildcard(match):
        name = match.group(1)
        if name not in cache:
            path = _wildcard_file(name)
            if path is None:
                raise ValueError(
                    f"RulZ Random Prompt Selector: wildcard __{name}__ has no file {name.strip()}.txt in "
                    "input/wildcards or input. Add it, or take the wildcard out of the prompt."
                )
            cache[name] = _read_prompts(path)
            if not cache[name]:
                raise ValueError(f"RulZ Random Prompt Selector: {name.strip()}.txt for wildcard __{name}__ has no "
                                 "lines. Write one option per line in it.")
        return rng.choice(cache[name])

    for _ in range(MAX_DEPTH):
        before = text
        # Choices from the inside out, then one pass of wildcards; repeat for what they added.
        while True:
            new = _CHOICE.sub(choice, text, count=1)
            if new == text:
                break
            text = new
        text = _WILDCARD.sub(wildcard, text)
        if text == before:
            return text
    if _CHOICE.search(text) or _WILDCARD.search(text):
        raise ValueError(
            f"RulZ Random Prompt Selector: wildcards are still left after {MAX_DEPTH} levels. A wildcard file "
            f"probably names itself: {text[:200]}"
        )
    return text


def _hash_wildcard_files(m):
    """Adds every file a wildcard could read: input/wildcards (with subfolders) and the
    .txt files at the top of input. They can be edited between runs."""
    wild_dir, input_dir = _wildcard_dirs()
    paths = []
    if os.path.isdir(wild_dir):
        seen = {os.path.realpath(wild_dir)}
        for folder, dirs, files in os.walk(wild_dir, followlinks=True):
            paths += [os.path.join(folder, n) for n in sorted(files) if n.lower().endswith(".txt")]
            # A folder is read once, however many links lead to it, so links that go round in a circle end here.
            new = []
            for name in sorted(dirs):
                real = os.path.realpath(os.path.join(folder, name))
                if real in seen:
                    m.update(f"{os.path.join(folder, name)} -> {real}".encode("utf-8", "replace"))
                else:
                    seen.add(real)
                    new.append(name)
            dirs[:] = new
    if os.path.isdir(input_dir):
        paths += [os.path.join(input_dir, n) for n in _list_text_files()]
    for path in paths:
        m.update(path.encode("utf-8", "replace"))
        try:
            with open(path, "rb") as f:
                m.update(hashlib.sha256(f.read()).digest())
        except OSError:
            pass  # a dead link, say: select() names the file if the prompt needs it


class RandomPromptSelector:
    """
    Outputs one line of a text file, chosen by the seed. The file is uploaded into
    ComfyUI's input folder by the button on the node (web/random_prompt_selector.js).
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt_file": (_list_text_files(), {"tooltip": "A .txt file in the input folder with one prompt per line. Blank lines are skipped; every other line is a prompt. Press 'Browse for text file' to add one; it replaces a file with the same name in the input folder."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True, "tooltip": "Picks the prompt: the same seed and file always give the same prompt. In sequential mode it is the prompt number, counted from 0 without the blank lines."}),
            },
            # Optional and last, so workflows saved before they existed load unchanged.
            "optional": {
                "mode": (MODES, {
                    "default": "random",
                    "tooltip": "random: the seed picks a prompt at random. sequential: the seed is the prompt number, "
                               "from 0, starting over after the last one; set the seed's control after generate to "
                               "increment to take the next prompt each run.",
                }),
                "wildcards": ("BOOLEAN", {
                    "default": False, "label_on": "expand", "label_off": "off",
                    "tooltip": "Expand {a|b|c} to one of the options and __name__ to a line of name.txt "
                               "(from input/wildcards, else input), chosen by the seed.",
                }),
            },
        }

    # index and total last, so links in workflows saved before they existed stay in place.
    DESCRIPTION = (
        "Outputs one line of a text file as a prompt, picked at random or in order by the seed. "
        "Can also expand {a|b|c} choices and __name__ wildcards."
    )
    RETURN_TYPES = ("STRING", "INT", "INT")
    RETURN_NAMES = ("prompt", "index", "total")
    OUTPUT_TOOLTIPS = (
        "The chosen line (with wildcards expanded when that is on).",
        "Which prompt it was, counted from 0. Blank lines are not counted.",
        "How many prompts the file has.",
    )
    FUNCTION = "select"
    CATEGORY = "RulZnodes"

    @classmethod
    def VALIDATE_INPUTS(cls, prompt_file=""):  # "": the browser leaves an empty dropdown out of the request
        # Naming `prompt_file` here makes ComfyUI skip its dropdown check for that input only, which would list
        # every file instead of saying what is wrong. So the same check is made here, on a fresh list: nothing
        # outside the input folder passes. No **kwargs: with them ComfyUI would skip the checks of every input.
        if prompt_file is None or prompt_file in _list_text_files():  # None: connected, see _file_path
            return True
        return _not_found(prompt_file)

    @classmethod
    def IS_CHANGED(cls, prompt_file, seed, mode="random", wildcards=False):
        # The seed is already part of the cache key; this catches edits to the file.
        m = hashlib.sha256()
        try:
            with open(_file_path(prompt_file), "rb") as f:
                m.update(f.read())
        except OSError:
            return float("nan")  # select() then gives the clear "was not found" message
        if wildcards or wildcards is None:  # None: connected
            _hash_wildcard_files(m)
            if seed is not None:
                # The text itself also tells of edits to files in the other folders of input.
                for picked in MODES if mode is None else (mode,):
                    try:
                        text = cls().select(prompt_file, seed, picked, True)["result"]
                        m.update(repr(text).encode("utf-8", "replace"))
                    except Exception:
                        pass  # the run raises it again
        return m.hexdigest()

    def select(self, prompt_file, seed, mode="random", wildcards=False):
        try:
            prompts = _read_prompts(_file_path(prompt_file))
        except FileNotFoundError:
            raise ValueError(_not_found(prompt_file)) from None
        if not prompts:
            raise ValueError(f"RulZ Random Prompt Selector: no prompts found in {prompt_file}. Write one prompt per line in "
                             "it, or pick another file.")
        total = len(prompts)
        # A private generator, so the same seed and file always give the same line
        # and the global random state other nodes use is left alone.
        rng = random.Random(seed)
        if mode == "sequential":
            index = seed % total
        else:
            # randrange(n) draws exactly as choice() did in earlier versions, so a seed
            # still picks the same line.
            index = rng.randrange(total)
        prompt = prompts[index]
        if wildcards:
            prompt = expand(prompt, rng)
        return {
            "ui": {"text": [f"prompt {index + 1} of {total}"]},
            "result": (prompt, index, total),
        }


NODE_CLASS_MAPPINGS = {"RandomPromptSelector": RandomPromptSelector}
NODE_DISPLAY_NAME_MAPPINGS = {"RandomPromptSelector": "RulZ Random Prompt Selector"}
