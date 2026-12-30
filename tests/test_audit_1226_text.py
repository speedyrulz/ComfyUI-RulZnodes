"""RulZ Generate Text and RulZ Random Prompt Selector: one encoding per picture and run, pictures for
tokenizers that only read `images`, token dicts that hold more than rows, out of memory by another name,
models without stop tokens, and wildcard folders reached through links."""
import os
import types
import weakref

import pytest
import torch

from conftest import DIRS, load
# _env is the autouse fixture that puts the fake decoder in ComfyUI's place; importing it turns it on here too
from test_generate_text import OOM, OPTIONS, FakeBase, FakeClip, FakeCond, FakeTransformer, _env, answer, prompt  # noqa: F401

gt = load("generate_text")


# ---------------------------------------------------------------- a picture is encoded once

class SeeingTransformer(FakeTransformer):
    """A model with a vision encoder: a picture's encoding is its brightest value, and every call is counted."""

    takes_data = False  # True: takes the data out of the item, as Gemma 4 does

    def __init__(self, **kw):
        super().__init__(**kw)
        self.encoded = []
        self.kept = []  # how many encodings the run holds at each decode

        self.model.forward = lambda *a, **k: self.kept.append(len(getattr(self.preprocess_embed, "made", ())))

    def preprocess_embed(self, embed, device):
        data = embed.pop("data") if self.takes_data else embed["data"]
        self.encoded.append(data)
        return torch.full((1, 1, 2), float(data.max()) * embed.get("scale", 1)), None


class SeeingCond(FakeCond):
    """Encodes each item of a prompt before the decoder is called, as ComfyUI's process_tokens does. The prompt
    writes what its picture says: a picture of value 3 is the prompt 3 of the fake model."""

    def generate(self, tokens, **kw):
        ident = 0
        for value, _ in tokens[-1]:
            if isinstance(value, dict):
                ident += int(self.qw.transformer.preprocess_embed(value, device="cpu")[0][0, 0, 0])
                assert self.qw.transformer.takes_data == ("data" not in value)
        return super().generate([[(ident, 1.0)] * len(tokens[-1])], **kw)


def seeing_clip(transformer=None):
    clip = FakeClip(transformer or SeeingTransformer())
    clip.cond_stage_model = SeeingCond(clip.transformer)
    return clip


def picture(value):
    return torch.full((1, 4, 4, 3), float(value))


def about(*pictures, **settings):
    return [[({"type": "image", "data": p, **settings}, 1.0) for p in pictures] + [(5, 1.0)]]


def write(clip, tokens, batch_size=8):
    return gt.generate_rows(clip, tokens, list(range(len(tokens))), dict(OPTIONS), batch_size)


def test_variations_of_one_picture_encode_it_once():
    clip = seeing_clip()
    row = about(picture(3))
    results, report = write(clip, [row] * 4)
    assert results == [answer(3)] * 4 and report["largest"] == 4
    assert len(clip.transformer.encoded) == 1


def test_a_picture_is_encoded_once_over_several_batches_and_let_go_after_the_last():
    clip = seeing_clip()
    rows = [about(picture(3))] * 4 + [about(picture(2))] * 4
    results, _ = write(clip, rows, batch_size=2)
    assert results == [answer(3)] * 4 + [answer(2)] * 4
    assert clip.transformer.batches == [2, 2, 2, 2]
    assert [float(p.max()) for p in clip.transformer.encoded] == [3.0, 2.0]
    # never both encodings at once: they take VRAM
    assert max(clip.transformer.kept) == 1


def test_prompts_about_the_same_picture_share_its_encoding():
    # each prompt is tokenized on its own, so each holds its own view of the wired picture
    image = picture(3)
    clip = seeing_clip()
    results, _ = write(clip, [about(image[0:1]), about(image[0:1]), about(image[0:1])])
    assert results == [answer(3)] * 3 and len(clip.transformer.encoded) == 1


def test_different_pictures_and_settings_are_encoded_apart():
    images = torch.cat([picture(2), picture(3)])
    clip = seeing_clip()
    rows = [about(images[0:1]), about(images[1:2]), about(images[1:2], scale=2), about(images[0:1])]
    results, _ = write(clip, rows)
    assert results == [answer(2), answer(3), answer(6), answer(2)]
    assert len(clip.transformer.encoded) == 3


def test_a_model_that_takes_the_data_out_and_writes_one_row_at_a_time():
    class Own(SeeingTransformer):
        takes_data = True

        def generate(self, embeds=None, *a, **k):
            return SeeingTransformer.generate(self, embeds, *a, **k)

    clip = seeing_clip(Own())
    row = about(picture(3))
    results, report = write(clip, [row] * 3)
    assert results == [answer(3)] * 3 and report["largest"] == 1
    assert len(clip.transformer.encoded) == 1
    assert "data" in row[0][0][0]  # the prompt's own tokens are left as they were


def test_the_encodings_do_not_outlive_the_run():
    made = []

    class Seeing(SeeingTransformer):
        def preprocess_embed(self, embed, device):
            out = super().preprocess_embed(embed, device)
            made.append(weakref.ref(out[0]))
            return out

    clip = seeing_clip(Seeing())
    write(clip, [about(picture(3))] * 2)
    assert "preprocess_embed" not in clip.transformer.__dict__ and made[0]() is None
    clip = seeing_clip(Seeing(max_rows=0))
    with pytest.raises(OOM):
        write(clip, [about(picture(3))] * 2)
    assert "preprocess_embed" not in clip.transformer.__dict__


# ---------------------------------------------------------------- pictures the tokenizer does not find

class NodeClip:
    """A CLIP for the node: `reads` names the arguments its tokenizer looks at, as ComfyUI's tokenizers differ."""

    cond_stage_model = types.SimpleNamespace()

    def __init__(self, *reads, places=9):
        self.reads, self.places, self.calls, self.got = reads, places, [], None

    def tokenize(self, text, image=None, images=(), video=None, audio=None, **kw):
        self.calls.append(dict(image=image, images=images))
        items = []
        if "images" in self.reads:
            items += [{"type": "image", "data": p} for p in images]
        if "image" in self.reads and image is not None:
            items += [{"type": "image", "data": image[j:j + 1]} for j in range(image.shape[0])]
        if "video as pictures" in self.reads and video is not None:
            items += [{"type": "image", "data": p[None]} for p in video]
        items += [{"type": name, "data": value} for name, value in (("video", video), ("audio", audio))
                  if name in self.reads and value is not None]
        # an embedding named in the prompt is a bare tensor, and no picture
        return {"qw": [[(torch.zeros(4), 1.0)] + [(item, 1.0) for item in items[:self.places]] + [(7, 1.0)]]}

    def generate(self, tokens, **kw):
        self.got = [value["data"] for value, _ in tokens["qw"][0] if isinstance(value, dict)]
        return [1]

    def decode(self, ids):
        return "text"


def run_node(clip, **over):
    inputs = dict(clip=[clip], prompt=["what is it"], max_length=[8], sampling=["on"], temperature=[0.5], top_k=[10],
                  top_p=[0.9], min_p=[0.1], repetition_penalty=[1.1], presence_penalty=[0.2], seed=[1],
                  variations=[1], batch_size=[4])
    inputs.update(over)
    return gt.RulZGenerateText().generate(**inputs)["ui"]["text"][0]


def test_a_tokenizer_that_only_reads_images_gets_the_picture():
    both = torch.cat([picture(1), picture(2)])
    clip = NodeClip("images")
    status = run_node(clip, image=[both])
    assert [p.shape for p in clip.got] == [(1, 4, 4, 3)] * 2 and torch.equal(torch.cat(clip.got), both)
    assert "not used" not in status


def test_a_tokenizer_that_reads_image_is_called_as_before():
    clip = NodeClip("image", "images")
    status = run_node(clip, image=[picture(1)], variations=[3])
    assert len(clip.calls) == 1 and clip.calls[0]["images"] == () and len(clip.got) == 1
    assert "not used" not in status


@pytest.mark.parametrize("reads, places, wired, want", [
    ((), 9, dict(image=1), "image not used"),
    ((), 9, dict(image=1, video=2, audio=1), "image and video and audio not used"),
    (("image",), 9, dict(image=1, video=2), "video not used"),
    (("images",), 1, dict(image=3), "2 of 3 images not used"),
    (("image", "video", "audio"), 9, dict(image=1, video=2, audio=1), None),
    (("image", "video as pictures"), 9, dict(image=1, video=2), None),
    (("video as pictures",), 9, dict(video=2), None),
    ((), 9, {}, None),
])
def test_the_status_line_says_what_the_model_did_not_get(reads, places, wired, want):
    media = {name: [torch.ones(n, 4, 4, 3)] for name, n in wired.items()}
    status = run_node(NodeClip(*reads, places=places), prompt=["a", "b"], **media)
    if want is None:
        assert "not used" not in status
    else:
        assert status.endswith(f"|  {want}: this CLIP's prompt has no place for it") and status.count("not used") == 1


def test_a_picture_beside_the_rows_counts_as_used():
    # SenseNova's tokenizer lists its pictures next to the token rows
    clip = NodeClip()
    clip.tokenize = lambda text, image=None, **kw: {"qw": [[(7, 1.0)]], "prompt": text, "reference_latents": [image]}
    assert "not used" not in run_node(clip, image=[picture(1)])


# ---------------------------------------------------------------- token dicts that hold more than rows

def test_fresh_copies_token_rows_and_hands_on_the_rest():
    pictures = [picture(1), picture(2)]
    tokens = {"rows": [[({"data": pictures[0]}, 1.0), (5, 1.0)]], "prompt": "a red fox", "reference_latents": pictures,
              "prefix": [1, 2, 3], "none": [], "seed": 0, "top_p": 0.95, "keep_vision": False}
    new = gt._fresh(tokens)
    assert new["rows"] == tokens["rows"] and new["rows"][0][0][0] is not tokens["rows"][0][0][0]
    assert new["reference_latents"] is pictures
    assert {k: v for k, v in new.items() if k not in ("rows", "reference_latents")} == \
           {k: v for k, v in tokens.items() if k not in ("rows", "reference_latents")}


def test_a_model_with_flat_token_lists_writes_text():
    # YuE2: the prompt is a plain list of ids beside its settings
    tokens = {"prefix": [1, 2, 3], "abc_ids": [], "cot": "full", "seed": 0}
    clip = types.SimpleNamespace(cond_stage_model=types.SimpleNamespace(), generate=lambda t, **kw: list(t["prefix"]),
                                 tokenize=lambda text, **kw: tokens, decode=lambda ids: " ".join(map(str, ids)))
    out = gt.RulZGenerateText().generate(clip=[clip], prompt=["a"], max_length=[8], sampling=["on"], temperature=[0.5],
                                         top_k=[10], top_p=[0.9], min_p=[0.1], repetition_penalty=[1.1],
                                         presence_penalty=[0.2], seed=[1], variations=[2], batch_size=[4])
    assert out["result"][0] == ["1 2 3", "1 2 3"]


# ---------------------------------------------------------------- out of memory by another name

class AcceleratorError(RuntimeError):
    """What a newer PyTorch can raise in place of torch.cuda.OutOfMemoryError."""


def failing_clip(error, max_rows):
    """A CLIP whose model raises `error` for a batch of more than `max_rows`."""
    def forward(x, attention_mask=None):
        if x.shape[0] > max_rows:
            raise error

    clip = FakeClip()
    clip.transformer.model.forward = forward
    return clip


def test_out_of_memory_that_only_comfyui_recognises_halves_the_batch(monkeypatch):
    import comfy.model_management as mm
    monkeypatch.setattr(mm, "is_oom", lambda e: isinstance(e, OOM) or "out of memory" in str(e), raising=False)
    clip = failing_clip(AcceleratorError("CUDA error: out of memory"), 2)
    results, report = write(clip, [prompt(i) for i in (1, 2, 3, 4)])
    assert results == [answer(i) for i in (1, 2, 3, 4)]
    assert report["notes"] == ["out of VRAM at 4 rows, batches of 2 from there"]


def test_other_errors_are_not_taken_for_out_of_memory(monkeypatch):
    import comfy.model_management as mm
    monkeypatch.setattr(mm, "is_oom", lambda e: isinstance(e, OOM), raising=False)
    with pytest.raises(AcceleratorError, match="device lost"):
        write(failing_clip(AcceleratorError("device lost"), 2), [prompt(i) for i in (1, 2, 3, 4)])
    monkeypatch.delattr(mm, "is_oom")  # an older ComfyUI
    with pytest.raises(AcceleratorError, match="device lost"):
        write(failing_clip(AcceleratorError("device lost"), 2), [prompt(i) for i in (1, 2, 3, 4)])


def test_a_model_without_stop_tokens_says_so_in_plain_words():
    # Qwen 2.5 VL's config in ComfyUI has no stop_tokens at all, where other models have an empty value
    clip = FakeClip()
    del clip.transformer.model.config.stop_tokens
    clip.cond_stage_model.generate = lambda tokens, **kw: clip.transformer.generate(torch.zeros(1, 2, 2))
    with pytest.raises(ValueError, match="names no token that ends an answer"):
        write(clip, [prompt(1)])


# ---------------------------------------------------------------- a variation on its own

def test_a_variation_comes_back_with_two_variations_and_not_with_one(monkeypatch):
    monkeypatch.setattr(FakeBase, "flat", True)

    def variations(seed, count):
        options = dict(OPTIONS, do_sample=True, max_length=24, top_k=0)
        return gt.generate_rows(FakeClip(), [prompt(5)] * count, [seed + n for n in range(count)], options, 8)[0]

    fourth = variations(100, 8)[3]
    assert variations(103, 2)[0] == fourth
    assert variations(103, 1)[0] != fourth  # one answer alone draws as core Generate Text does


# ---------------------------------------------------------------- wildcard files behind links

@pytest.fixture
def rps(dirs):
    return load("random_prompt_selector")


def symlink(target, link):
    """os.symlink, or skip: Windows needs Developer Mode or admin rights for it."""
    try:
        os.symlink(target, link)
    except (OSError, NotImplementedError) as e:
        pytest.skip(f"cannot create symlinks here: {e}")


def put(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return str(path)


@pytest.fixture
def library(dirs, tmp_path):
    """input/wildcards with a linked file (animal) and a linked folder (lib) from outside."""
    put(tmp_path / "library" / "animal.txt", "fox\n")
    os.makedirs(os.path.join(dirs["input"], "wildcards"))
    symlink(tmp_path / "library" / "animal.txt", os.path.join(dirs["input"], "wildcards", "animal.txt"))
    symlink(tmp_path / "library", os.path.join(dirs["input"], "wildcards", "lib"))
    put(os.path.join(dirs["input"], "p.txt"), "a __animal__ and a __lib/animal__\n")
    return tmp_path / "library"


def select(rps):
    return rps.RandomPromptSelector().select("p.txt", 0, wildcards=True)["result"][0]


def changed(rps):
    return rps.RandomPromptSelector.IS_CHANGED("p.txt", 0, wildcards=True)


def test_linked_wildcard_files_and_folders_are_read(rps, library):
    assert select(rps) == "a fox and a fox"


def test_an_edit_in_a_linked_wildcard_folder_is_noticed(rps, library):
    put(library / "sub" / "colour.txt", "red\n")
    before = changed(rps)
    assert changed(rps) == before
    put(library / "sub" / "colour.txt", "blue\n")
    assert changed(rps) != before


@pytest.mark.parametrize("linked", [False, True])
def test_an_edit_in_another_folder_of_input_is_noticed(rps, dirs, tmp_path, linked):
    folder = tmp_path / "library" if linked else os.path.join(dirs["input"], "lib")
    put(os.path.join(folder, "colour.txt"), "red\n")
    if linked:
        symlink(folder, os.path.join(dirs["input"], "lib"))
    put(os.path.join(dirs["input"], "p.txt"), "a __lib/colour__ car\n")
    before = changed(rps)
    connected = lambda: rps.RandomPromptSelector.IS_CHANGED("p.txt", 0, None, True)  # noqa: E731
    mode_connected = connected()
    assert select(rps) == "a red car" and changed(rps) == before
    put(os.path.join(folder, "colour.txt"), "blue\n")
    assert changed(rps) != before and select(rps) == "a blue car" and connected() != mode_connected
    os.remove(os.path.join(folder, "colour.txt"))
    assert isinstance(changed(rps), str)  # the run itself says what is missing


def test_a_wildcard_on_another_drive_is_simply_not_found(rps, dirs, monkeypatch):
    def other_drive(paths):
        raise ValueError("Paths don't have the same drive")  # what Windows says

    put(os.path.join(dirs["input"], "p.txt"), "a __//server/share/x__\n")
    monkeypatch.setattr(rps.os.path, "commonpath", other_drive)
    with pytest.raises(ValueError, match="no .*x.txt in input/wildcards or input"):
        select(rps)


def test_wildcard_names_still_cannot_leave_the_folder(rps, dirs, library, tmp_path):
    put(tmp_path / "secret.txt", "secret\n")
    for name in ("../../secret", "../secret", "lib/../../../secret", str(tmp_path / "secret")):
        put(os.path.join(dirs["input"], "p.txt"), f"a __{name}__\n")
        with pytest.raises(ValueError, match="no .*secret.txt in input/wildcards"):
            select(rps)


def test_a_dead_link_does_not_make_the_node_run_every_time(rps, library):
    before = changed(rps)
    (library / "animal.txt").unlink()
    after = changed(rps)
    assert isinstance(after, str) and after != before and changed(rps) == after
    with pytest.raises(ValueError, match="no file animal.txt"):
        select(rps)


def test_links_that_go_round_in_a_circle_end(rps, dirs, library, monkeypatch):
    wildcards = os.path.join(dirs["input"], "wildcards")
    symlink(wildcards, os.path.join(wildcards, "again"))
    symlink(dirs["input"], library / "up")
    put(library / "sub" / "colour.txt", "red\n")
    reads = []
    real = open

    def counting(path, *a, **k):
        reads.append(str(path))
        return real(path, *a, **k)

    monkeypatch.setattr(rps, "open", counting, raising=False)
    assert isinstance(changed(rps), str)
    assert sum(p.endswith("colour.txt") for p in reads) == 1  # once, whichever link leads to it


def test_a_missing_input_folder_gives_an_empty_list(rps, monkeypatch, tmp_path):
    monkeypatch.setitem(DIRS, "input", str(tmp_path / "gone"))
    assert rps.RandomPromptSelector.INPUT_TYPES()["required"]["prompt_file"][0] == []
