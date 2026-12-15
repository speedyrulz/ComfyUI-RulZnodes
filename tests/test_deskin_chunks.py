"""DeskinTexture in chunks of frames: the result must be the one-go result.

Everything the pipeline measures over the batch (the detected band, the medians behind edge
protection, the grain's std, the mask and removed-RMS figures, the empty-mask check) has to
stay batch-wide, so the test batches below differ from frame to frame and from chunk to
chunk: a statistic taken per chunk would change the picture.
"""
import math
import sys

import pytest
import torch

from conftest import InterruptProcessingException, load

dk = load("deskin_texture")

TOL = 1e-5


def make_batch(B=5, h=40, w=56, empty=(), periods=None, seed=0):
    """Skin-coloured frames with a honeycomb whose size and strength change per frame, a real
    edge, and a mask with holes; frames in `empty` have no mask."""
    g = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    frames = []
    for b in range(B):
        period = periods[b] if periods else 6.0 + 2.0 * (b % 3)
        honey = 0.02 * (1 + 0.5 * b) * torch.cos(2 * math.pi * xx / period) * torch.cos(2 * math.pi * yy / period)
        skin = torch.tensor([0.75, 0.55, 0.45]).view(3, 1, 1)
        f = (skin * (1.0 + 0.03 * torch.randn(1, h, w, generator=g)) + honey[None]).clamp(0, 1)
        f[:, :, w // 3:] *= 0.7                                       # an edge
        frames.append(f)
    rgb = torch.stack(frames)
    mask = torch.zeros(B, 1, h, w)
    for b in range(B):
        if b not in empty:
            mask[b, :, 2:h - 2, 3:w - 3] = (torch.rand(h - 4, w - 6, generator=g) > 0.1).float()
    return rgb, mask


def band_of(info):
    return [part for part in info.split(" | ") if part.startswith("auto:")]


def assert_same(ref, got):
    for a, b in zip(ref[:3], got[:3]):
        assert a.shape == b.shape
        assert float((a - b).abs().max()) <= TOL
    assert ref[3] == got[3]


SETTINGS = {
    "auto": {},
    "manual": dict(period_px=8.0),
    "no grain": dict(period_px=8.0, grain=0.0),
    "no screen door": dict(period_px=8.0, screen_door=0.0),
    "no edge protect": dict(period_px=8.0, edge_protect=0.0),
    "plain": dict(period_px=8.0, edge_protect=0.0, screen_door=0.0, grain=0.0),
    "huge period": dict(period_px=256.0),
    "seed and band": dict(period_px=7.0, seed=9, grain=1.5, band_width=2.0, strength=0.6),
}


@pytest.mark.parametrize("name", list(SETTINGS))
@pytest.mark.parametrize("chunk", [1, 2, 3])
def test_chunked_equals_whole(name, chunk):
    rgb, mask = make_batch()
    ref = dk.deskin(rgb, mask, **SETTINGS[name])
    assert "passed through" not in ref[3]
    assert_same(ref, dk.deskin(rgb, mask, chunk=chunk, **SETTINGS[name]))


@pytest.mark.parametrize("mask_mode", ["auto_skin", "whole_image"])
@pytest.mark.parametrize("chunk", [1, 2])
def test_chunked_without_mask(mask_mode, chunk):
    rgb, _ = make_batch()
    ref = dk.deskin(rgb, None, mask_mode=mask_mode)
    assert_same(ref, dk.deskin(rgb, None, mask_mode=mask_mode, chunk=chunk))


def test_chunk_larger_than_batch_is_whole_batch():
    rgb, mask = make_batch(B=3)
    assert_same(dk.deskin(rgb, mask), dk.deskin(rgb, mask, chunk=99))
    assert_same(dk.deskin(rgb, mask), dk.deskin(rgb, mask, chunk=0))


@pytest.mark.parametrize("period_px", [None, 8.0])
def test_empty_mask_frames_and_batch_wide_empty_check(period_px):
    # Frames 0 and 1 (a whole chunk of 2) have no mask: that chunk alone would be "empty,
    # nothing done", and its detection would have nothing to go on.
    rgb, mask = make_batch(B=5, empty=(0, 1))
    ref = dk.deskin(rgb, mask, period_px=period_px)
    assert "mask is empty" not in ref[3]
    got = dk.deskin(rgb, mask, period_px=period_px, chunk=2)
    assert_same(ref, got)
    assert torch.equal(got[0][:2], rgb[:2])


def test_all_frames_empty():
    rgb, mask = make_batch(B=3, empty=(0, 1, 2))
    ref = dk.deskin(rgb, mask)
    assert "mask is empty" in ref[3]
    assert_same(ref, dk.deskin(rgb, mask, chunk=1))


def test_detected_band_is_the_median_of_all_frames():
    # Cells of 6, 6, 12, 12, 12 px: the batch median is 12 px, the median of the first chunk of
    # two is 6 px.
    rgb, mask = make_batch(B=5, periods=[6, 6, 12, 12, 12])
    ref = dk.deskin(rgb, mask)
    got = dk.deskin(rgb, mask, chunk=2)
    assert_same(ref, got)
    first_two = dk.deskin(rgb[:2], mask[:2])[3]                       # what a per-chunk detection would have found
    assert band_of(first_two) != band_of(ref[3])


def test_strided_median_over_more_than_200000_pixels():
    # 3 frames x 239 x 321 selected = 230157 > 200000: the median is taken from every 2nd value of
    # the whole batch.  A frame has an odd number of pixels, so the 2nd frame's first sample sits
    # at an odd place: a per-chunk stride would pick the other half.
    rgb, mask = make_batch(B=3, h=239, w=321)
    mask[:] = 1.0
    ref = dk.deskin(rgb, mask, period_px=8.0)
    assert mask.sum() > dk._MEDIAN_SAMPLES
    assert_same(ref, dk.deskin(rgb, mask, period_px=8.0, chunk=1))
    assert_same(ref, dk.deskin(rgb, mask, period_px=8.0, chunk=2))


def test_stride_median_equals_the_one_shot_median(monkeypatch):
    g = torch.Generator().manual_seed(1)
    values = torch.randn(7, 1, 30, 40, generator=g)
    mask = (torch.rand(7, 1, 30, 40, generator=g) > 0.3).float()
    n = int((mask > 0.5).sum())
    for samples in (10 ** 9, 500, 97):
        monkeypatch.setattr(dk, "_MEDIAN_SAMPLES", samples)
        whole = dk._StrideMedian(n)
        whole.add(values, mask)
        # the old way: one strided subsample of everything selected
        sel = values[mask > 0.5]
        step = max(1, math.ceil(n / samples))
        assert whole.median() == sel[::step].median().item()
        for chunk in (1, 2, 3, 5):
            s = dk._StrideMedian(n)
            for a in range(0, 7, chunk):
                s.add(values[a:a + chunk], mask[a:a + chunk])
            assert s.median() == whole.median()
    assert dk._StrideMedian(0).median() == 0.0


def test_running_std_matches_torch():
    x = torch.randn(1000) * 3 + 5
    s = dk._RunningStd(1000)
    for a in range(0, 1000, 300):
        s.add(x[a:a + 300])
    assert abs(float(s.value()) - float(x.std())) < 1e-4
    whole = dk._RunningStd(1000)
    whole.add(x)
    assert torch.equal(whole.value(), x.std().clamp(min=1e-6))


def test_grain_is_the_same_noise_whatever_the_chunking():
    rgb, mask = make_batch(B=4, h=31, w=47)                           # odd sizes: draws that are not multiples of 16
    ref = dk.deskin(rgb, mask, period_px=8.0, seed=3, grain=2.0)
    got = dk.deskin(rgb, mask, period_px=8.0, seed=3, grain=2.0, chunk=1)
    assert_same(ref, got)
    other = dk.deskin(rgb, mask, period_px=8.0, seed=4, grain=2.0)
    assert float((other[0] - ref[0]).abs().max()) > 1e-3


def test_device_argument_keeps_results_on_the_inputs_device():
    rgb, mask = make_batch(B=3)
    ref = dk.deskin(rgb, mask)
    got = dk.deskin(rgb, mask, device="cpu", chunk=2)
    assert got[0].device == rgb.device
    assert_same(ref, got)


# ---------------------------------------------------------------- interrupt
class FakeMM:
    """Stand-in for comfy.model_management with the calls the node makes."""

    def __init__(self, free=None, interrupt_after=None, free_error=None):
        self.free = free
        self.free_error = free_error
        self.interrupt_after = interrupt_after
        self.interrupt_calls = 0
        self.free_memory_calls = []

    def throw_exception_if_processing_interrupted(self):
        self.interrupt_calls += 1
        if self.interrupt_after is not None and self.interrupt_calls > self.interrupt_after:
            raise InterruptProcessingException()

    def free_memory(self, required, device, *a, **k):
        if self.free_error:
            raise self.free_error
        self.free_memory_calls.append((required, device))

    def get_free_memory(self, device=None, *a, **k):
        if self.free_error:
            raise self.free_error
        return self.free


def test_interrupt_between_chunks_propagates(monkeypatch):
    rgb, mask = make_batch(B=4)
    fake = FakeMM(interrupt_after=3)
    monkeypatch.setattr(dk, "mm", fake)
    with pytest.raises(InterruptProcessingException):
        dk.deskin(rgb, mask, period_px=8.0, chunk=1)
    assert fake.interrupt_calls == 4                                  # raised at the 4th chunk, nothing ran on after it


def test_interrupt_is_checked_between_chunks_in_every_stage(monkeypatch):
    rgb, mask = make_batch(B=4)
    fake = FakeMM()
    monkeypatch.setattr(dk, "mm", fake)
    dk.deskin(rgb, mask, period_px=8.0, chunk=2)
    # scan, measure and finish passes + 2 noise fields: 5 stages x 2 chunks
    assert fake.interrupt_calls == 10


def test_runs_without_a_model_manager(monkeypatch):
    monkeypatch.setattr(dk, "mm", None)
    rgb, mask = make_batch(B=3)
    dk.deskin(rgb, mask, period_px=8.0, chunk=1)


# ---------------------------------------------------------------- the node
class GpuLike:
    """Patches the node so that `_DEVICE` looks like a GPU while deskin() really runs on the CPU;
    records every call and raises an out-of-memory error where the test says it should."""

    def __init__(self, monkeypatch, oom_above=None, free=None, mm=True):
        self.calls = []
        self.exc_info_at_call = []
        self.oom_above = oom_above
        self.real = dk.deskin
        self.mm = FakeMM(free=free) if mm else None
        monkeypatch.setattr(dk, "_DEVICE", torch.device("meta"))
        monkeypatch.setattr(dk, "mm", self.mm)
        monkeypatch.setattr(dk, "deskin", self)

    def __call__(self, rgb, mask=None, device=None, chunk=None, **kw):
        device = torch.device(device)
        self.calls.append((device.type, chunk, None if mask is None else mask.device.type))
        self.exc_info_at_call.append(sys.exc_info()[0])
        if device.type != "cpu":
            if self.oom_above is not None and (chunk or 0) > self.oom_above:
                raise dk._OOM_ERROR("fake out of memory")
            device = torch.device("cpu")
        return self.real(rgb, mask, device=device, chunk=chunk, **kw)


def node_args(**over):
    args = dict(detect="manual", period_px=8.0, band_width=1.0, strength=1.0, grain=0.5,
                mask_mode="auto_skin", seed=0, auto_threshold=1.3, screen_door=1.0, edge_protect=4.0)
    args.update(over)
    return args


def node_reference(image, mask, **over):
    """The node's outputs for the whole batch in one chunk, on the real CPU."""
    return dk.DeSkinTexture().run(image, mask=mask, **node_args(**over))


def image_and_mask(B=5, alpha=False):
    rgb, mask = make_batch(B=B)
    image = rgb.permute(0, 2, 3, 1).contiguous()
    if alpha:
        image = torch.cat([image, torch.full(image.shape[:3] + (1,), 0.5)], dim=-1)
    return image, mask[:, 0]


def assert_node_same(ref, got):
    for a, b in zip(ref[:3], got[:3]):
        assert a.shape == b.shape and a.dtype == b.dtype
        assert float((a - b).abs().max()) <= TOL
    assert ref[3] == got[3]


def test_node_outputs_are_the_same_in_chunks(monkeypatch):
    image, mask = image_and_mask(alpha=True)
    ref = node_reference(image, mask)
    assert ref[0].shape == image.shape and torch.equal(ref[0][..., 3:], image[..., 3:])
    monkeypatch.setattr(dk, "_first_chunk", lambda *a, **k: 2)
    assert_node_same(ref, dk.DeSkinTexture().run(image, mask=mask, **node_args()))


def test_node_without_mask_in_chunks(monkeypatch):
    image, _ = image_and_mask()
    ref = dk.DeSkinTexture().run(image, **node_args(detect="auto", mask_mode="whole_image"))
    monkeypatch.setattr(dk, "_first_chunk", lambda *a, **k: 1)
    assert_node_same(ref, dk.DeSkinTexture().run(image, **node_args(detect="auto", mask_mode="whole_image")))


def test_first_chunk_follows_free_memory(monkeypatch):
    image, mask = image_and_mask(B=6)
    h, w = image.shape[1:3]
    need = int(dk._frame_bytes(h, w, 8.0) * dk._MEMORY_SAFETY)
    for free, expected in [(need * 100, 6), (int(need * 3.5), 3), (need * 1.2, 1), (0, 1)]:
        gpu = GpuLike(monkeypatch, free=int(free))
        dk.DeSkinTexture().run(image, mask=mask, **node_args())
        assert gpu.calls == [("meta", expected, "cpu")]
        # it asks for room for one frame, not for the batch
        assert gpu.mm.free_memory_calls == [(need, torch.device("meta"))]


def test_first_chunk_is_the_whole_batch_when_memory_cannot_be_asked(monkeypatch):
    image, mask = image_and_mask(B=4)
    gpu = GpuLike(monkeypatch, mm=False)
    dk.DeSkinTexture().run(image, mask=mask, **node_args())
    assert gpu.calls == [("meta", 4, "cpu")]
    gpu = GpuLike(monkeypatch, free=1)
    gpu.mm.free_error = RuntimeError("no such call")
    dk.DeSkinTexture().run(image, mask=mask, **node_args())
    assert gpu.calls == [("meta", 4, "cpu")]


def test_out_of_memory_halves_the_chunk_and_retries_outside_the_except(monkeypatch, capsys):
    image, mask = image_and_mask(B=5)
    ref = node_reference(image, mask)
    gpu = GpuLike(monkeypatch, oom_above=1, free=10 ** 12)
    got = dk.DeSkinTexture().run(image, mask=mask, **node_args())
    assert [c[:2] for c in gpu.calls] == [("meta", 5), ("meta", 2), ("meta", 1)]
    assert all(e is None for e in gpu.exc_info_at_call)               # no retry runs inside an except block
    assert capsys.readouterr().out.count("out of memory, using") == 2
    assert_node_same(ref, got)


def test_out_of_memory_at_one_frame_falls_back_to_the_cpu(monkeypatch, capsys):
    image, mask = image_and_mask(B=3)
    ref = node_reference(image, mask)
    gpu = GpuLike(monkeypatch, oom_above=0, free=10 ** 12)
    got = dk.DeSkinTexture().run(image, mask=mask, **node_args())
    kinds = [c[0] for c in gpu.calls]
    assert kinds[-1] == "cpu" and kinds[:-1] == ["meta"] * (len(kinds) - 1)
    assert [c[1] for c in gpu.calls if c[0] == "meta"] == [3, 1]
    out = capsys.readouterr().out
    assert out.count("running on the CPU instead") == 1
    assert_node_same(ref, got)


def test_cpu_out_of_memory_halves_and_finally_raises(monkeypatch):
    image, mask = image_and_mask(B=4)
    seen = []

    def fake(rgb, mask=None, device=None, chunk=None, **kw):
        seen.append(chunk)
        raise dk._OOM_ERROR("fake")

    monkeypatch.setattr(dk, "deskin", fake)
    monkeypatch.setattr(dk, "_DEVICE", torch.device("cpu"))
    monkeypatch.setattr(dk, "mm", None)
    with pytest.raises(dk._OOM_ERROR):
        dk.DeSkinTexture().run(image, mask=mask, **node_args())
    assert seen == [4, 2, 1]


def test_interrupt_in_the_node_is_not_swallowed(monkeypatch):
    image, mask = image_and_mask(B=4)
    fake = FakeMM(free=10 ** 12, interrupt_after=2)
    monkeypatch.setattr(dk, "mm", fake)
    monkeypatch.setattr(dk, "_DEVICE", torch.device("cpu"))
    monkeypatch.setattr(dk, "_first_chunk", lambda *a, **k: 1)
    with pytest.raises(InterruptProcessingException):
        dk.DeSkinTexture().run(image, mask=mask, **node_args())


def test_node_mask_is_not_built_on_the_gpu(monkeypatch):
    image, mask = image_and_mask(B=2)
    seen = []
    real_prep = dk._prep_mask
    monkeypatch.setattr(dk, "_prep_mask",
                        lambda m, B, h, w, device: seen.append(torch.device(device).type) or real_prep(m, B, h, w, device))
    GpuLike(monkeypatch, free=10 ** 12)
    dk.DeSkinTexture().run(image, mask=mask, **node_args())
    assert seen == ["cpu"]


def test_frame_bytes_grows_with_size_and_period():
    small = dk._frame_bytes(512, 512, 8.0)
    assert dk._frame_bytes(1024, 1024, 8.0) > 3.5 * small
    assert dk._frame_bytes(1024, 1024, 256.0) > 2 * dk._frame_bytes(1024, 1024, 8.0)
    assert dk._frame_bytes(64, 64, 256.0) > 0
    # the padding is clamped to the frame like _reflect_pad does
    assert dk._frame_bytes(64, 64, 256.0) == dk._frame_bytes(64, 64, 1000.0)


def test_median_samples_do_not_keep_the_whole_selection_alive():
    """A strided slice is a view: without a copy every chunk's full selection stays in VRAM."""
    dk = load("deskin_texture")
    total = dk._MEDIAN_SAMPLES * 10
    med = dk._StrideMedian(total)
    for _ in range(2):
        med.add(torch.rand(total // 2), torch.ones(total // 2))
    assert sum(p.untyped_storage().nbytes() for p in med.parts) <= dk._MEDIAN_SAMPLES * 4
