"""2026-12-21 audit: model tools (Strength Sweep, OFT/LoRA loader, the sparse attention helpers)."""
import os
import random
import sys
import time

import pytest
import torch

import test_strength_sweep as sweep_tests  # installs the comfy.lora stand-ins and the sweep fixture
from conftest import load
from test_strength_sweep import IndependentModel, run, sweep  # noqa: F401  (sweep is a fixture)

ss = sweep_tests.ss
olm = load("oftlora_loader")


# ---------------------------------------------------------------- the sweep converts each part once
def test_sweep_converts_each_part_once_for_all_values(sweep, monkeypatch):  # noqa: F811
    converted, key_maps = [], []
    real_part, real_keys = olm._load_part, sys.modules["comfy.lora"].model_lora_keys_unet
    monkeypatch.setattr(olm, "_load_part", lambda sd, key_map: converted.append(sorted(sd)) or real_part(sd, key_map))
    monkeypatch.setattr(sys.modules["comfy.lora"], "model_lora_keys_unet",
                        lambda model, key_map: key_maps.append(1) or real_keys(model, key_map))
    models = run(sweep, IndependentModel(), values="0.25 0.5 0.75 1 1.25 1.5 1.75 2")[0]
    assert len(models) == 8
    assert len(converted) == 3 and len(key_maps) == 1  # was 3 per value (24) and one key map per value
    # and the strengths still differ per model
    strengths = [sweep_tests._strengths(m)["lora"] for m in models]
    assert strengths == [0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2]


def test_sweep_patches_are_shared_but_each_model_is_its_own(sweep):  # noqa: F811
    models = run(sweep, IndependentModel(), values="0.5 1")[0]
    assert models[0] is not models[1] and models[0].patches is not models[1].patches


# ---------------------------------------------------------------- the loader notices a retrained file
def test_loader_is_changed_follows_the_file(tmp_path, monkeypatch):
    path = tmp_path / "x.safetensors"
    path.write_bytes(b"1234")
    monkeypatch.setattr(sys.modules["folder_paths"], "get_full_path_or_raise", lambda kind, name: str(tmp_path / name),
                        raising=False)
    first = olm.RulZOFTLoRALoader.IS_CHANGED(lora_name="x.safetensors", strength_oft=1.0)
    assert first and first == olm.RulZOFTLoRALoader.IS_CHANGED(lora_name="x.safetensors")
    path.write_bytes(b"123456")  # retrained under the same name
    os.utime(path, ns=(10**18, 10**18))
    assert olm.RulZOFTLoRALoader.IS_CHANGED(lora_name="x.safetensors") != first
    assert olm.RulZOFTLoRALoader.IS_CHANGED(lora_name="missing.safetensors") == ""  # the run reports it
    assert olm.RulZOFTLoRALoader.IS_CHANGED(lora_name="x.safetensors") == ss.RulZStrengthSweep.IS_CHANGED(
        lora_name="x.safetensors")


# ---------------------------------------------------------------- label wrapping: same lines, no quadratic scan
def _old_fit_prefix(word, font, max_w):
    for end in range(len(word), 1, -1):
        if font.getlength(word[:end]) <= max_w:
            return word[:end]
    return word[:1]


def _old_wrap_label(text, font, max_w, max_lines=ss.MAX_LINES):
    """strength_sweep.wrap_label as it was before this audit."""
    text = text[:ss.MAX_LABEL_CHARS].replace("\r\n", "\n").replace("\r", "\n").rstrip()
    lines = []
    for paragraph in text.split("\n"):
        current = ""
        for word in paragraph.split():
            while font.getlength(word) > max_w and len(word) > 1:
                piece = _old_fit_prefix(word, font, max_w)
                if current:
                    lines.append(current)
                    current = ""
                lines.append(piece)
                word = word[len(piece):]
            candidate = word if not current else current + " " + word
            if not current or font.getlength(candidate) <= max_w:
                current = candidate
            else:
                lines.append(current)
                current = word
        lines.append(current)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        last = lines[-1].rstrip()
        while last and font.getlength(last + "...") > max_w:
            last = last[:-1].rstrip()
        lines[-1] = last + "..."
    return lines


def test_wrap_label_gives_the_same_lines_as_before():
    font = ss._load_font(18)
    rng = random.Random(0)
    alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJ0123456789_.-/:=,()  \n\u00e9\u4e2d"
    for _ in range(300):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 160)))
        if rng.random() < 0.2:
            text += "x" * rng.randint(20, 200)  # a long word without spaces
        max_w, max_lines = rng.randint(20, 400), rng.randint(1, 4)
        assert ss.wrap_label(text, font, max_w, max_lines) == _old_wrap_label(text, font, max_w, max_lines), text


def test_a_long_label_without_spaces_wraps_fast():
    font = ss._load_font(18)
    text = "lora_" * 400  # 2000 characters, no space: 2.9 s before, about 2 ms now
    started = time.perf_counter()
    lines = ss.wrap_label(text, font, 300)
    assert time.perf_counter() - started < 0.25
    assert len(lines) == ss.MAX_LINES and lines[-1].endswith("...")


# ---------------------------------------------------------------- sparse attention helpers (CPU, no SageAttention)
sparse = load("sparse_sage")


def test_block_mean_averages_each_block_and_counts_the_short_last_one():
    x = torch.arange(2 * 10 * 3 * 4, dtype=torch.float32).view(2, 10, 3, 4)
    means, count = sparse.block_mean(x, 4)
    assert means.shape == (2, 3, 3, 4) and count.tolist() == [4, 4, 2]
    assert torch.allclose(means[:, :, 0], x[:, 0:4].mean(1))
    assert torch.allclose(means[:, :, 2], x[:, 8:10].mean(1))  # not diluted by the padding


def test_mask_to_lut_lists_kept_blocks_in_order():
    mask = torch.tensor([[[[True, False, True, False], [False, False, False, True]]]])
    lut, count = sparse.mask_to_lut(mask)
    assert count.tolist() == [[[2, 1]]]
    assert lut.dtype == torch.int32 and lut[0, 0, 0].tolist() == [0, 2] and lut[0, 0, 1, 0].item() == 3


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_predict_keeps_the_sink_and_the_matching_block(dtype):
    torch.manual_seed(0)
    B, H, D = 1, 2, 16
    nq, nk = 256, 320  # 2 query blocks, 5 key blocks (the last one short)
    q = torch.randn(B, nq, H, D) * 0.1
    k = torch.randn(B, nk, H, D) * 0.1
    k[:, 128:192] = q[:, :1] * 40  # key block 2 matches the queries strongly
    q[:] = q[:, :1]
    mask = sparse.predict(q.to(dtype), k.to(dtype), tau=0.5, sink_blocks=[0])
    assert mask.shape == (B, H, 2, 5) and mask.dtype == torch.bool
    assert mask[..., 0].all() and mask[..., 2].all()  # the sink and the match
    assert not mask[..., 3].any()  # a block with little mass is skipped
    full = sparse.predict(q.to(dtype), k.to(dtype), tau=1.01, sink_blocks=[0])
    assert full.all()  # tau above 1 keeps everything
