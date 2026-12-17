"""2026-12-17 memory audit: lower peak VRAM / RAM without changing any result.

Peak memory is measured with a dispatch mode that adds up the bytes of every tensor storage
alive during a call: the same quantity as the CUDA allocator's max_memory_allocated (without
its caching), so a CPU run here shows what a GPU run saves.
"""
import math
import sys
import types
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

from conftest import load

dk = load("deskin_texture")


class LiveBytes(TorchDispatchMode):
    """Peak bytes of live tensor storages made while active."""

    def __init__(self):
        super().__init__()
        self.cur = self.peak = 0
        self.seen = set()

    def _track(self, t):
        st = t.untyped_storage()
        key = st.data_ptr()
        if key in self.seen or st.nbytes() == 0:
            return
        self.seen.add(key)
        n = st.nbytes()
        self.cur += n
        self.peak = max(self.peak, self.cur)

        def gone(k=key, n=n):
            self.cur -= n
            self.seen.discard(k)
        weakref.finalize(st, gone)

    def __torch_dispatch__(self, func, types_, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for t in tree_flatten(out)[0]:
            if isinstance(t, torch.Tensor):
                self._track(t)
        return out


def _skin(B, S, seed=0):
    g = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(torch.arange(S), torch.arange(S), indexing="ij")
    honey = 0.03 * torch.sin(xx * 2 * math.pi / 6) * torch.sin(yy * 2 * math.pi / 6)
    base = torch.tensor([0.8, 0.55, 0.42]).view(1, 3, 1, 1)
    img = base + honey + 0.01 * torch.randn(B, 3, S, S, generator=g)
    img[:, :, S // 3:S // 2, S // 4:S // 2] = 0.1                     # a strong edge
    return img.clamp(0, 1)


# -- DeskinTexture ----------------------------------------------------------------------------

def _plain_fft_filter(x, pad, make_filter):
    """The expression _fft_filter replaces, written out."""
    h, w = x.shape[-2:]
    p, pad = dk._reflect_pad(x, pad)
    G = make_filter(*p.shape[-2:])
    out = torch.fft.irfft2(torch.fft.rfft2(p) * G, s=p.shape[-2:])
    return out[..., pad:pad + h, pad:pad + w]


def test_fft_filter_is_bit_identical_to_the_plain_expression():
    x = torch.rand(2, 3, 37, 52)
    for sigma in (0.5, 2.0, 8.0):
        build = lambda ph, pw: torch.exp(-2 * (math.pi * sigma) ** 2 * dk.freq_radius(ph, pw, x.device) ** 2)
        assert torch.equal(dk._fft_filter(x, int(3 * sigma) + 1, build), _plain_fft_filter(x, int(3 * sigma) + 1, build))
    band = lambda ph, pw: dk.band_reject_filter(ph, pw, 1 / 6, 0.5, 1.0, x.device)
    assert torch.equal(dk.band_reject(x, 1 / 6, 0.5, 1.0), _plain_fft_filter(x, 48, band))
    grid = lambda ph, pw: dk.grid_notch_filter(ph, pw, 1.0, x.device)
    assert torch.equal(dk.apply_grid_notch(x, 1.0), _plain_fft_filter(x, 32, grid))


def test_fft_filter_does_not_change_its_input():
    x = torch.rand(1, 3, 40, 40)
    before = x.clone()
    dk.gaussian_blur(x, 2.0)
    dk.band_reject(x, 0.2, 0.5, 1.0)
    assert torch.equal(x, before)


def test_deskin_does_not_change_its_inputs():
    rgb, mask = _skin(2, 64), (torch.rand(2, 1, 64, 64) > 0.3).float()
    rgb0, mask0 = rgb.clone(), mask.clone()
    for chunk in (None, 1):
        dk.deskin(rgb, mask, period_px=6.0, chunk=chunk)
        dk.deskin(rgb, None, period_px=6.0, chunk=chunk, edge_protect=0.0)
    assert torch.equal(rgb, rgb0) and torch.equal(mask, mask0)


def test_deskin_peak_memory_is_lower():
    """The last stage used to hold ~33 float planes per frame at its peak (1.0.x-1.28.2: parked
    amplitude maps, a second complex spectrum per FFT filter, and out-of-place blends). It now
    holds about 22; 26 leaves room for small changes without letting the old peak back."""
    S = 256
    rgb = _skin(1, S)
    with LiveBytes() as live:
        dk.deskin(rgb, period_px=6.0)
    planes = live.peak / (S * S * 4)
    assert planes < 26, f"deskin peaked at {planes:.1f} float planes per frame"


def test_deskin_one_chunk_measures_each_amplitude_map_once(monkeypatch):
    """With one chunk the coring is applied right after the first pass, so the amplitude maps
    are not computed a second time (that cost about 6 % on the GPU); with several chunks they are.
    Both give the same result (to float rounding, as before: the FFTs run on other batch sizes)
    and the same report."""
    rgb = _skin(2, 64)
    calls = []
    real = dk._amplitude
    monkeypatch.setattr(dk, "_amplitude", lambda c: calls.append(1) or real(c))
    one = dk.deskin(rgb, period_px=6.0)
    assert len(calls) == 2                                            # honeycomb + grid, once each
    calls.clear()
    two = dk.deskin(rgb, period_px=6.0, chunk=1)
    assert len(calls) == 8                                            # 2 frames x 2 maps x 2 passes
    for a, b in zip(one[:3], two[:3]):
        assert torch.allclose(a, b, atol=1e-6)
    assert one[3] == two[3]


# -- Resize Image Advanced --------------------------------------------------------------------

def _resize(image, mask=None, **overrides):
    mod = load("resize_image_advanced")
    args = dict(
        image_1=image, use_input_size="off", width=96, height=80, upscale_mode="disabled",
        upscale_by=1.0, total_megapixels=1.0, keep_proportion="stretch", upscale_method="bilinear",
        divisible_by=1, pad_color="0, 0, 0", crop_position="center", unique_id=None, device="cpu",
        image_2=None, mask=mask,
    )
    args.update(overrides)
    return mod.ResizeImageV2Advanced().resize(**args)["result"]


def test_resize_in_chunks_matches_one_pass_for_every_mode():
    image = torch.rand(7, 50, 70, 3)
    mask = torch.rand(7, 50, 70)
    for mode in ("stretch", "resize", "crop", "pad", "pad_edge", "pillarbox_blur"):
        for m in (None, mask, mask[:1]):
            whole = _resize(image, m, keep_proportion=mode, per_batch=0)
            chunked = _resize(image, m, keep_proportion=mode, per_batch=3)
            for a, b in zip(whole, chunked):
                if torch.is_tensor(a):
                    assert a.shape == b.shape and torch.equal(a, b), mode
                else:
                    assert a == b


def test_resize_in_chunks_does_not_hold_the_output_twice():
    """The chunks used to be collected and then concatenated: two copies of the whole output."""
    image = torch.rand(8, 32, 32, 3)
    out_bytes = 8 * 256 * 256 * 3 * 4
    with LiveBytes() as live:
        _resize(image, width=256, height=256, per_batch=2)
    assert live.peak < 1.5 * out_bytes, f"peak {live.peak / out_bytes:.2f}x the output"


class _FakeVSR:
    """nvvfx.VideoSuperRes stand-in: nearest 2x, written into ONE reused output buffer as the
    real effect does, so a frame that is not copied out would be overwritten by the next one."""

    def __init__(self, quality):
        self.buffer = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def load(self):
        pass

    def run(self, frame):
        up = frame.repeat_interleave(2, -1).repeat_interleave(2, -2)
        if self.buffer is None:
            self.buffer = torch.empty_like(up)
        self.buffer.copy_(up)
        return types.SimpleNamespace(image=self.buffer)


def test_rtx_vsr_frames_are_copied_out_one_by_one(monkeypatch):
    nvvfx = types.SimpleNamespace(
        VideoSuperRes=_FakeVSR, effects=types.SimpleNamespace(QualityLevel=types.SimpleNamespace(ULTRA=0)))
    monkeypatch.setitem(sys.modules, "nvvfx", nvvfx)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *a, **k: self, raising=False)
    image = torch.rand(5, 24, 32, 3)
    out = _resize(image, width=64, height=48, upscale_method="nvidia_rtx_vsr", keep_proportion="stretch", per_batch=0)[0]
    expected = image.repeat_interleave(2, 1).repeat_interleave(2, 2)
    assert out.shape == (5, 48, 64, 3)
    assert torch.equal(out, expected), "frames were not copied out of the effect's reused buffer"


# -- Mask Intelligent Crop --------------------------------------------------------------------

def _crop(image, mask):
    mod = load("mask_intelligent_crop")
    return mod.MaskIntelligentCrop().crop(
        padding_percent=0.0, padding_reference="mask", aspect_limit="2:3 / 3:2",
        divisible_by=1, mask_threshold=0.0, image=image, mask=mask)


def test_crop_of_a_resized_mask_does_not_keep_the_full_mask():
    mod = load("mask_intelligent_crop")
    image = torch.rand(2, 200, 200, 3)
    mask = torch.zeros(2, 50, 50)
    mask[:, 20:30, 20:30] = 1.0
    cropped_image, cropped_mask, box = _crop(image, mask)
    assert cropped_mask.untyped_storage().nbytes() == cropped_mask.numel() * 4
    x0, y0, x1, y1 = (box[k] for k in ("x0", "y0", "x1", "y1"))
    assert torch.equal(cropped_mask, mod._resize_mask(mask, 200, 200)[:, y0:y1, x0:x1])
    # the image crop is still a free view of the input
    assert cropped_image.untyped_storage().data_ptr() == image.untyped_storage().data_ptr()


def test_crop_of_a_frame_size_mask_is_still_a_view():
    image = torch.rand(1, 64, 64, 3)
    mask = torch.zeros(1, 64, 64)
    mask[:, 10:20, 10:30] = 1.0
    _, cropped_mask, _ = _crop(image, mask)
    assert cropped_mask.untyped_storage().data_ptr() == mask.untyped_storage().data_ptr()
