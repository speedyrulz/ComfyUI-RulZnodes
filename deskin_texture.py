"""
RulZ DeskinTexture: removes the honeycomb / "orange-peel" skin texture that
image-restoration models (Qwen-Image etc.) sometimes paint onto skin. Runs on
torch, on the GPU when available, with a CPU fallback on out-of-memory.

  1. detect_band()      finds the frequency band the fake texture lives in
  2. band_reject()      cuts only that band (soft annular notch, Gaussian in
                        octaves, so DC / overall tone is never touched)
  3. auto_skin_mask()   rough skin-colour mask so eyes/hair/background survive
  4. regrain()          refills the band with random (non-lattice) texture +
                        fine grain, luminance only

All image tensors here are [B, C, H, W] float32 in 0..1 unless stated.
Based on ComfyUI-DeSkin 1.4.0 (MIT).
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

try:
    import comfy.model_management as mm
except Exception:                       # running outside ComfyUI
    mm = None
try:
    _DEVICE = mm.get_torch_device()
except Exception:                       # no ComfyUI (tests)
    _DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# torch.OutOfMemoryError (torch 2.5+) also covers non-CUDA backends.
_OOM_ERROR = getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError)


def _check_interrupt():
    """Let ComfyUI's Cancel button stop a long batch between chunks (its exception is a
    BaseException, so nothing here may swallow it)."""
    if mm is not None:
        mm.throw_exception_if_processing_interrupted()


# ----------------------------------------------------------------------------
# frequency helpers (rfft2 layout: last dim is W//2+1)
# ----------------------------------------------------------------------------
def freq_radius(h, w, device):
    fy = torch.fft.fftfreq(h, device=device)[:, None]
    fx = torch.fft.rfftfreq(w, device=device)[None, :]
    return torch.sqrt(fy * fy + fx * fx)


def _reflect_pad(x, pad):
    """Reflect-pad [B,C,H,W] by `pad` on all sides (clamped to what reflect allows)."""
    h, w = x.shape[-2:]
    pad = int(min(pad, h - 1, w - 1))
    if pad <= 0:
        return x, 0
    return F.pad(x, (pad, pad, pad, pad), mode="reflect"), pad


def gaussian_blur(x, sigma):
    """Gaussian blur [B,C,H,W] via FFT with reflect padding."""
    if sigma <= 0:
        return x.clone()
    return _fft_filter(x, int(3 * sigma) + 1, lambda ph, pw: torch.exp(
        -2 * (math.pi * sigma) ** 2 * freq_radius(ph, pw, x.device) ** 2))


def _fft_filter(x, pad, make_filter):
    """irfft2(rfft2(reflect-padded x) * make_filter(ph, pw)), cropped back to x's size.

    The same numbers as the plain expression, with less memory alive at the peak: the spectrum
    is multiplied in place (no second padded-size complex spectrum) and the padded copy of x is
    let go before the inverse transform allocates its output."""
    h, w = x.shape[-2:]
    p, pad = _reflect_pad(x, pad)
    size = p.shape[-2:]
    G = make_filter(*size)
    spec = torch.fft.rfft2(p)
    del p
    out = torch.fft.irfft2(spec.mul_(G), s=size)
    del spec
    return out[..., pad:pad + h, pad:pad + w]


def band_reject_filter(h, w, f0, sigma_oct, strength, device):
    fr = freq_radius(h, w, device)
    d = torch.log2(torch.clamp(fr, min=1e-9) / f0)
    notch = torch.exp(-0.5 * (d / sigma_oct) ** 2)
    notch[fr < 1e-9] = 0.0
    return 1.0 - strength * notch


GRID_FREQS = (0.5, 0.25, 0.125)      # 2 px, 4 px, 8 px pixel-aligned lines (VAE / 8x upsampler checkerboard)


def grid_notch_filter(h, w, strength, device, sigma_f=None):
    """Narrow notches at the pixel-grid frequencies on the rfft2 grid: exact 2/4/8 px
    vertical, horizontal and diagonal lines.  Real photos have almost no energy at
    these exact points, so this kills the 'screen door' without blurring anything."""
    fy = torch.fft.fftfreq(h, device=device)[:, None]
    fx = torch.fft.rfftfreq(w, device=device)[None, :]
    keep = torch.ones(h, w // 2 + 1, device=device)
    pts = [(py, px) for py in (0.0,) + GRID_FREQS for px in (0.0,) + GRID_FREQS if (py, px) != (0.0, 0.0)]
    for py, px in pts:
        # the 2 px and 4 px lines are razor-sharp spectral spikes; the 8 px one is
        # broader (it is modulated by the image), so it gets a wider notch
        sf = sigma_f if sigma_f else (0.016 if max(py, px) <= 0.125 else 0.007)
        for sy in ((py, -py) if py else (0.0,)):
            d2 = (fy - sy) ** 2 + (fx - px) ** 2
            keep = keep * (1.0 - strength * torch.exp(-0.5 * d2 / sf ** 2))
    return keep


def _cached_filter(filters, key, build):
    """build() once per key when a `filters` dict is given (one deskin run), else every call."""
    if filters is None:
        return build()
    f = filters.get(key)
    if f is None:
        f = filters[key] = build()
    return f


def apply_grid_notch(x, strength, filters=None):
    """Remove the 2/4/8 px pixel grid from [B,C,H,W]. `filters`: a dict that keeps the
    filter between calls on chunks of the same size (it takes longer to build than the FFTs)."""
    return _fft_filter(x, 32, lambda ph, pw: _cached_filter(
        filters, ("grid", ph, pw, strength, x.device), lambda: grid_notch_filter(ph, pw, strength, x.device)))


def band_reject(x, f0, sigma_oct, strength, filters=None):
    """Band-reject every channel of [B,C,H,W]. `filters`: as for apply_grid_notch."""
    return _fft_filter(x, max(32, int(8 / f0)), lambda ph, pw: _cached_filter(
        filters, ("band", ph, pw, f0, sigma_oct, strength, x.device),
        lambda: band_reject_filter(ph, pw, f0, sigma_oct, strength, x.device)))


# ----------------------------------------------------------------------------
# detection
# ----------------------------------------------------------------------------
def radial_profile(power, h, w, nbins=100):
    """power: [H, W//2+1] real.  Returns (bin centres in cycles/px, mean power)."""
    fr = freq_radius(h, w, power.device)
    idx = torch.clamp((fr * (2 * nbins)).long(), 0, nbins - 1)      # bins of 0.5/nbins
    sums = torch.bincount(idx.flatten(), weights=power.flatten(), minlength=nbins)
    cnts = torch.bincount(idx.flatten(), minlength=nbins)
    prof = (sums / cnts.clamp(min=1)).cpu().numpy()
    prof[(cnts == 0).cpu().numpy()] = np.nan                        # no frequency falls in this bin (small images): not data
    centers = (np.arange(nbins) + 0.5) * (0.5 / nbins)
    return centers, prof


def detect_band(lum, region=None):
    """lum: [H, W] float tensor (any scale).  region: [H, W] 0..1 weight (e.g. the skin
    mask) so hair / fabric / background can't swamp the skin's spectrum.
    Returns (f0, sigma_oct, excess) for the strongest bump; excess is ln(bump / natural)."""
    h, w = lum.shape
    x = lum[None, None]
    hp = (x - gaussian_blur(x, 10.0))[0, 0]                           # drop lighting gradients
    win = torch.outer(torch.hann_window(h, periodic=False, device=lum.device),
                      torch.hann_window(w, periodic=False, device=lum.device))
    if region is not None:
        win = win * region.to(lum.device)
    power = torch.fft.rfft2(hp * win).abs() ** 2
    f, p = radial_profile(power, h, w)
    logp = np.log(p + 1e-9)
    valid = (f > 0.03) & (f < 0.48) & ~np.isnan(p)
    if valid.sum() < 4:                                               # too small an image to measure: no pattern found
        return 0.25, 0.5, -math.inf
    # Fit the natural 1/f^k baseline (straight line in log-log) to the LOWER
    # envelope of the profile; the fake texture is whatever sticks up above it.
    xs, ys = np.log(f[valid]), logp[valid]
    keep = np.ones_like(xs, bool)
    m = c = 0.0
    for _ in range(6):
        A = np.vstack([xs[keep], np.ones(keep.sum())]).T
        m, c = np.linalg.lstsq(A, ys[keep], rcond=None)[0]
        resid = ys - (m * xs + c)
        next_keep = resid < np.percentile(resid[keep], 60)
        if next_keep.sum() < 2:
            break
        keep = next_keep
    excess = np.full_like(logp, -np.inf)
    excess[valid] = ys - (m * xs + c)
    i0 = int(np.argmax(excess))
    peak = float(excess[i0])
    half = peak / 2
    lo = i0
    while lo > 0 and excess[lo] > half:
        lo -= 1
    hi = i0
    while hi < len(f) - 1 and excess[hi] > half:
        hi += 1
    fwhm_oct = max(math.log2(f[hi]) - math.log2(f[lo]), 0.3)
    return float(f[i0]), float(fwhm_oct / 2.355), peak


# ----------------------------------------------------------------------------
# mask + grain
# ----------------------------------------------------------------------------
def auto_skin_mask(rgb):
    """rgb: [B,3,H,W] in 0..1 -> [B,1,H,W] feathered skin mask.
    Colour-only, so it is only a fallback: YCrCb skin box AND a hue/saturation
    test that rejects the near-neutral stuff (cream walls, beige knitwear, grey
    floors) the plain YCrCb box lets through."""
    r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cr = (r - y) * 0.713 * 255 + 128
    cb = (b - y) * 0.564 * 255 + 128
    mx = torch.maximum(torch.maximum(r, g), b)
    mn = torch.minimum(torch.minimum(r, g), b)
    sat = (mx - mn) / mx.clamp(min=1e-6)
    # hue in degrees, only valid where r is the max (skin is always r-dominant)
    hue = 60.0 * (g - b) / (mx - mn).clamp(min=1e-6)
    m = ((cr > 135) & (cr < 175) & (cb > 80) & (cb < 125)
         & (sat > 0.22) & (sat < 0.85) & (mx > 0.2)
         & (r >= g) & (g >= b) & (hue > 2) & (hue < 30)).float()
    m = (gaussian_blur(m, 3.0) > 0.5).float()                         # despeckle
    return gaussian_blur(m, 8.0).clamp(0, 1)                          # feather


_MEDIAN_SAMPLES = 200000


class _StrideMedian:
    """Median of the values where mask > cut over a whole batch fed in chunks: an evenly
    strided subsample of at most _MEDIAN_SAMPLES of them (deterministic, and no full-size
    random permutation).  `total` is the number of selected pixels in the whole batch;
    taking the elements whose batch-wide index is a multiple of the stride gives the
    same subsample whatever the chunking."""

    def __init__(self, total, cut=0.5):
        self.total = total
        self.cut = cut
        self.step = max(1, math.ceil(total / _MEDIAN_SAMPLES))
        self.seen = 0
        self.parts = []

    def add(self, values, mask):
        sel = values[mask > self.cut]
        # clone: a strided slice is a view that would keep all of `sel` in VRAM
        self.parts.append(sel[(-self.seen) % self.step::self.step].clone())
        self.seen += sel.numel()

    def median(self):
        if self.total == 0:
            return 0.0
        return torch.cat(self.parts).median().item()


def _gradient(lum):
    """[B,1,H,W] gradient magnitude of the lightly blurred luminance."""
    g = gaussian_blur(lum, 1.0)
    gx = torch.zeros_like(g); gy = torch.zeros_like(g)
    gx[..., :, 1:-1] = (g[..., :, 2:] - g[..., :, :-2]) * 0.5
    gy[..., 1:-1, :] = (g[..., 2:, :] - g[..., :-2, :]) * 0.5
    return torch.sqrt(gx * gx + gy * gy)


def _strong_edges(grad, med, k=8.0):
    """[B,1,H,W] 0/1 map of strong edges, or None if the mask had no gradient to measure.
    'Strong' = gradient > k x the median gradient inside the mask (the honeycomb's own
    gradient is ~1/255 per px; silhouettes, hems and lips are 10-40x that)."""
    return None if med <= 0 else (grad > k * med).float()


def edge_zone(strong, radius):
    """Weight that is 0 within `radius` px of a strong edge (from strong_edges) and 1
    elsewhere.  Any linear filter rings for about its own spatial extent on either side
    of such an edge, so the fix is simply not to apply it there."""
    if strong is None or radius <= 0:
        return 1.0
    z = gaussian_blur(strong, radius / 2.0)                      # soft dilation
    return (1.0 - (z / 0.02).clamp(0, 1)) ** 2                    # 0 inside the zone, 1 outside


def _amplitude(component):
    """[B,1,H,W] local size of a removed component (what amplitude coring compares)."""
    return gaussian_blur(component.abs().mean(dim=1, keepdim=True), 1.0)


def _core_keep(amp, med, factor):
    """Soft-threshold weight for a removed component: 1 where it is pattern-sized, falling
    to 0 where it is much stronger than the typical amplitude `med` (that is an edge, not
    pattern).  Multiply the component by it."""
    return torch.exp(-(amp / (factor * med)) ** 2)


class _RunningStd:
    """torch's unbiased .std() of a tensor fed in chunks.  When one chunk is the whole
    tensor it is torch's own .std(), so the single-chunk result is unchanged."""

    def __init__(self, total):
        self.total = total
        self.whole = None
        self.n = 0
        self.s1 = self.s2 = 0.0

    def add(self, x):
        if x.numel() == self.total:
            self.whole = x.std()
            return
        x = x.cpu().double()                                          # not every GPU backend has float64
        self.n += x.numel()
        self.s1 += x.sum().item()
        self.s2 += (x * x).sum().item()

    def value(self):
        """The std as a float32 scalar tensor, clamped like the grain normalisation needs."""
        if self.whole is None:
            var = (self.s2 - self.s1 * self.s1 / self.n) / max(self.n - 1, 1)
            return torch.tensor(math.sqrt(max(var, 0.0)), dtype=torch.float32).clamp(min=1e-6)
        return self.whole.clamp(min=1e-6)


def _grain(filtered, removed, f0, pore, fine, amount):
    """Add band-limited random texture + fine grain (`pore`, `fine`: unit-std noise fields)
    to [B,C,H,W], luminance only.  Amplitude is LOCAL: proportional to how much texture
    was removed right there, so grain lands where the honeycomb was and nowhere else.
    `filtered` is changed in place and returned (one 3-channel copy fewer)."""
    local_rms = torch.sqrt(gaussian_blur(removed.mean(dim=1, keepdim=True) ** 2, 2.0 / f0).clamp(min=0))
    noise = (0.8 * pore + 0.6 * fine) * local_rms * amount
    tone = filtered.mean(dim=1, keepdim=True).clamp(0, 1)             # more grain in mid-tones
    noise = noise * (0.6 + 0.8 * (1 - (tone - 0.5).abs() * 2))
    return filtered.add_(noise)


# ----------------------------------------------------------------------------
# one-call pipeline
# ----------------------------------------------------------------------------
class _Parked:
    """Per-chunk tensors kept between stages.  With one chunk they stay on the work device;
    with several they wait on `home` (the CPU, in the node), so the work device only ever
    holds one chunk's tensors."""

    def __init__(self, one_chunk, home):
        self.one_chunk = one_chunk
        self.home = home
        self.parts = []

    def add(self, x):
        self.parts.append(x if self.one_chunk else x.to(self.home))

    def get(self, i):
        return self.parts[i]

    def pop(self, i):
        """Hand over chunk i and forget it, so its memory can go as soon as the caller is done."""
        x, self.parts[i] = self.parts[i], None
        return x

    def joined(self, home):
        """All chunks as one batch tensor on `home`, freeing each chunk as it is copied."""
        parts = self.parts
        if len(parts) == 1:
            return parts[0].to(home)
        out = torch.empty((sum(p.shape[0] for p in parts),) + tuple(parts[0].shape[1:]),
                          dtype=parts[0].dtype, device=home)
        a = 0
        for i, p in enumerate(parts):
            out[a:a + p.shape[0]] = p
            a += p.shape[0]
            parts[i] = p = None
        return out


def _noise_field(gen, B, h, w, spans, dev, transform):
    """`transform` applied to a [B,1,h,w] normal draw from the CPU generator `gen`, a chunk
    at a time.  The draw is always the whole batch (the same numbers whatever the chunking)
    and, with several chunks, is overwritten in place with the result.  Returns
    (field, its std over the whole batch, as a scalar tensor)."""
    field = torch.randn(B, 1, h, w, generator=gen)
    std = _RunningStd(field.numel())
    if len(spans) == 1:
        field = transform(field.to(dev))
        std.add(field)
        return field, std.value()
    for a, b in spans:
        _check_interrupt()
        field[a:b] = transform(field[a:b].to(dev)).to(field.device)
        std.add(field[a:b])
    return field, std.value()


def deskin(rgb, mask=None, period_px=None, band_width=1.0, strength=1.0,
           grain=0.5, seed=0, mask_mode="auto_skin", auto_threshold=1.3, edge_protect=4.0,
           screen_door=1.0, device=None, chunk=None):
    """
    rgb:  [B,3,H,W] float 0..1 (any device)
    mask: [B,1,H,W] float 0..1 or None (overrides mask_mode when given)
    auto_threshold: auto mode applies only if the bump is >= this many times the
                    natural level inside the mask; otherwise passes through.
    device: where the work happens (default: rgb's device); rgb and mask may stay elsewhere.
    chunk:  frames on `device` at a time (default: all).  The result is the same as in one
            go: everything measured over the batch (detected band, medians, std, means)
            is still measured over the whole batch, in stages over the chunks.  With
            several chunks the per-frame data between stages waits on rgb's device.
    Returns (out [B,3,H,W], removed [B,3,H,W], mask_used [B,1,H,W], info str), on rgb's device.
    """
    B, C, h, w = rgb.shape
    home = rgb.device
    dev = home if device is None else torch.device(device)
    chunk = B if not chunk else max(1, min(int(chunk), B))
    spans = [(a, min(a + chunk, B)) for a in range(0, B, chunk)]
    one = len(spans) == 1
    src, src_mask = rgb, mask
    if one:                                                           # upload once, not once per stage
        src, src_mask = rgb.to(dev), None if mask is None else mask.to(dev)

    def each():
        for i, (a, b) in enumerate(spans):
            _check_interrupt()                                        # Cancel works between chunks
            yield i, a, b

    # 1. mask (first, because detection is measured inside it) ---------------
    # Only the auto skin mask is worth keeping between stages; the others are rebuilt.
    auto_mask = mask is None and mask_mode != "whole_image"
    skin = _Parked(one, home)

    def mask_for(i, a, b):
        if mask is not None:
            return src_mask[a:b].to(dev)
        if not auto_mask:
            return torch.ones(b - a, 1, h, w, device=dev)
        return skin.get(i).to(dev)

    coverage, dets, tot = [], [], {"selected": 0, "skin": 0.0}

    def scan(i, a, b):
        x = src[a:b].to(dev)
        if auto_mask:
            m = auto_skin_mask(x)
            skin.add(m)
            tot["skin"] += m.mean().item() * (b - a)
        else:
            m = mask_for(i, a, b)
        cov = m.reshape(b - a, -1).mean(1).tolist()                   # per frame: a batch mean would hide a lone masked frame
        coverage.extend(cov)
        tot["selected"] += (m > 0.5).sum().item()
        if not period_px:
            # Frames with an empty mask have a flat spectrum (ratio 1.0) and would
            # pull the median to "no pattern"; detect on the masked frames only.
            lum = x.mean(dim=1)                                       # [b-a,H,W]
            dets.extend(detect_band(lum[j] * 255, m[j, 0]) for j in range(b - a) if cov[j] >= 0.005)

    for i, a, b in each():
        scan(i, a, b)

    def mask_used():
        if mask is not None:
            return mask.to(home)
        return skin.joined(home) if auto_mask else torch.ones(B, 1, h, w, device=home)

    if mask is not None:
        info = "input mask"
    elif not auto_mask:
        info = "whole image"
    else:
        info = f"auto skin mask {tot['skin'] / B * 100:.0f}% of frame"
    if max(coverage) < 0.005:
        return rgb.clone(), torch.zeros_like(rgb), mask_used(), info + " - mask is empty, nothing done" + (
            ". No skin colour was found: connect a mask, or set mask_mode to whole_image" if auto_mask else "")

    # 2. band -----------------------------------------------------------------
    if period_px:
        f0, sigma = 1.0 / float(period_px), 0.5
        info += f" | manual cell size {period_px:.1f}px"
    else:
        # (The check above guarantees at least one detection.)
        f0 = float(np.median([d[0] for d in dets]))
        sigma = float(np.median([d[1] for d in dets]))
        excess = float(np.median([d[2] for d in dets]))
        if not math.isfinite(excess):
            # detect_band found nothing to measure (an image of a few pixels): its
            # 4 px / 0.00x placeholder is no measurement to suggest a cell size from.
            return (rgb.clone(), torch.zeros_like(rgb), mask_used(),
                    info + " | auto: the image is too small to measure a texture - passed through. "
                           "Use manual with period_px set to the cell size")
        ratio = math.exp(excess)
        if ratio < auto_threshold:
            return (rgb.clone(), torch.zeros_like(rgb), mask_used(),
                    info + f" | auto: strongest bump is {1/f0:.1f}px at only {ratio:.2f}x natural "
                           f"(threshold {auto_threshold:.2f}) - passed through. Lower auto_threshold, "
                           f"or use manual with period_px={1/f0:.1f}")
        sigma = max(sigma, 0.5)       # model textures are ~±1 octave wide; never go narrower than manual
        info += f" | auto: cell size ~ {1/f0:.1f}px, {ratio:.1f}x natural level"
    sigma = max(sigma * band_width, 0.1)

    # 3. filter: each artefact is isolated as its own "removed" component -----
    # Every chunk has the frame size, so each filter is built once per run, not once per chunk.
    filters = {}

    def components(x):
        honeycomb = x - band_reject(x, f0, sigma, strength, filters)
        grid = x - apply_grid_notch(x, screen_door, filters) if screen_door > 0 else None
        return honeycomb, grid

    # 3b. edge protection, two layers, applied to each component separately:
    #   (a) amplitude coring - the pattern is a few /255, real edges are tens of
    #       /255, so anything much stronger than typical is an edge: put it back;
    #   (b) an edge ZONE from the original image's gradient - a filter rings for
    #       about its own spatial extent on both sides of a strong edge, and the
    #       outer ripples are small enough to slip past (a), so within that
    #       distance of a silhouette / hem / lip the filter is simply not applied.
    #       The band-reject's extent is ~1.5 cells; the razor-thin grid notches
    #       ring for ~20 px.
    # Both need a median over the whole batch, so a first pass over the chunks measures
    # (and parks the components) and the last pass applies them.  The amplitude maps are not
    # parked.  With several chunks the last pass computes them again from the parked components
    # (the same numbers), which is cheaper than sending them to `home` and back.  With one chunk
    # the medians are known as soon as the first pass ends, so the coring is applied to the
    # parked components right then and the maps go before the grain stage, without computing
    # them twice.
    hcs, grids, grads = (_Parked(one, home) for _ in range(3))
    med_grad = med_hc = med_grid = 0.0
    held = 0.0
    # The medians are taken where the mask is above 0.5. In a mask dimmed to half strength or
    # less that is nowhere, and both layers would be off: there, above half of its own maximum.
    cut = 0.5
    if edge_protect > 0 and tot["selected"] == 0:
        cut = 0.5 * max(mask_for(i, a, b).max().item() for i, a, b in each())
        tot["selected"] = sum((mask_for(i, a, b) > cut).sum().item() for i, a, b in each())

    def core(component, med, amp=None, m=None):
        """`component` x its amplitude-coring weight, in place (the same numbers as
        component * keep).  With `m`, also counts how much of the mask is held back."""
        nonlocal held
        keep = _core_keep(_amplitude(component) if amp is None else amp, med, edge_protect)
        if m is not None:
            out_of = 1 - keep[m > cut]
            if out_of.numel():                                        # a chunk may have no masked pixel
                held += out_of.mean().item() * out_of.numel()
        return component.mul_(keep)

    if edge_protect > 0:
        s_grad, s_hc, s_grid = (_StrideMedian(tot["selected"], cut) for _ in range(3))

        def measure(i, a, b):
            x = src[a:b].to(dev)
            m = mask_for(i, a, b)
            grad = _gradient(x.mean(dim=1)[:, None])
            s_grad.add(grad, m)
            grads.add(grad)
            honeycomb, grid = components(x)
            amps[0] = _amplitude(honeycomb)
            s_hc.add(amps[0], m)
            hcs.add(honeycomb)
            if grid is not None:
                amps[1] = _amplitude(grid)
                s_grid.add(amps[1], m)
                grids.add(grid)
            if not one:
                amps[:] = None, None

        amps = [None, None]
        for i, a, b in each():
            measure(i, a, b)
        med_grad, med_hc = s_grad.median(), s_hc.median()
        if screen_door > 0:
            med_grid = s_grid.median()
        if one:                                                       # core now (see above)
            if med_hc > 0:
                core(hcs.get(0), med_hc, amps[0], mask_for(0, *spans[0]))
            if screen_door > 0 and med_grid > 0:
                core(grids.get(0), med_grid, amps[1])
        del amps

    # 4. grain ----------------------------------------------------------------
    # The noise fields are drawn whole and normalised over the whole batch.
    if grain > 0:
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        band = 1.0 - band_reject_filter(h, w, f0, sigma, 1.0, dev)
        pore, pore_std = _noise_field(gen, B, h, w, spans, dev,
                                      lambda wn: torch.fft.irfft2(torch.fft.rfft2(wn).mul_(band), s=(h, w)))
        del band
        fine, fine_std = _noise_field(gen, B, h, w, spans, dev, lambda f: gaussian_blur(f, 0.5))

    outs, removeds = _Parked(one, home), _Parked(one, home)
    tot.update(rms=0.0, area=0.0)

    def finish(i, a, b):
        x = src[a:b].to(dev)
        m = mask_for(i, a, b)
        if edge_protect > 0:
            honeycomb = hcs.pop(i).to(dev)
            strong = _strong_edges(grads.pop(i).to(dev), med_grad, k=2 * edge_protect)  # shared by both zones
            if med_hc > 0 and not one:                                # (one chunk: cored already)
                honeycomb = core(honeycomb, med_hc, m=m)
            honeycomb = honeycomb * edge_zone(strong, 1.5 / f0)
            grid = None
            if screen_door > 0:
                grid = grids.pop(i).to(dev)
                if med_grid > 0 and not one:
                    grid = core(grid, med_grid)
                grid = grid * edge_zone(strong, 20.0)
        else:
            honeycomb, grid = components(x)
        # honeycomb is this chunk's own temporary: adding in place gives the same numbers as
        # honeycomb + grid, and letting go of the maps no longer needed lowers this stage's peak.
        removed = honeycomb if grid is None else honeycomb.add_(grid)
        honeycomb = grid = strong = None
        filtered = x - removed
        tot["rms"] += ((removed.mean(dim=1, keepdim=True) ** 2) * m).sum().item()
        tot["area"] += m.sum().item()
        if grain > 0:
            filtered = _grain(filtered, removed, f0,
                              pore[a:b].to(dev) / pore_std.to(dev), fine[a:b].to(dev) / fine_std.to(dev), grain)
        # In place where the operand is this chunk's own temporary: the same numbers as
        # (x * (1 - m) + filtered * m).clamp(0, 1) and removed * m, with fewer frame-sized copies.
        outs.add((x * (1 - m)).add_(filtered.mul_(m)).clamp_(0, 1))
        del filtered
        removeds.add(removed.mul_(m))

    for i, a, b in each():
        finish(i, a, b)

    if edge_protect > 0:
        info += f" | edge-protect {edge_protect:.1f}x ({(held / tot['selected'] if med_hc > 0 else 0.0)*100:.0f}% of mask held back)"
    if screen_door > 0:
        info += f" | screen-door {screen_door:.2f}"
    removed_rms = math.sqrt(tot["rms"] / max(tot["area"], 1))
    info += f" | removed RMS {removed_rms*255:.2f}/255, grain {grain:.2f}"
    return outs.joined(home), removeds.joined(home), mask_used(), info


# ----------------------------------------------------------------------------
# node
# ----------------------------------------------------------------------------
def _prep_mask(mask, B, h, w, device):
    """ComfyUI MASK ([H,W], [B,H,W] or [B,1,H,W]) -> [B,1,H,W] float matching the image."""
    if mask.dim() == 2:
        mask = mask[None]
    if mask.dim() == 4 and mask.shape[1] != 1:
        if mask.shape[-1] != 1:
            raise ValueError(f"RulZ DeskinTexture: unsupported mask shape {tuple(mask.shape)}, connect a MASK ([B,H,W])")
        mask = mask[..., 0]                                         # [B,H,W,1]
    if mask.dim() == 3:
        mask = mask[:, None]
    if mask.dim() != 4:
        raise ValueError(f"RulZ DeskinTexture: unsupported mask shape {tuple(mask.shape)}, connect a MASK ([B,H,W])")
    mask = mask.float().to(device)
    if mask.shape[0] == 0:                                          # SAM3 Detect with individual_masks on: nothing found
        return torch.zeros(B, 1, h, w, device=device)
    if mask.shape[-2:] != (h, w):
        mask = F.interpolate(mask, size=(h, w), mode="bilinear", align_corners=False)
    if mask.shape[0] != B:
        mask = mask[torch.arange(B, device=device) % mask.shape[0]]
    return mask.clamp(0, 1)


# Headroom over the estimate below (allocator fragmentation, cuFFT workspace).  Measured on an RTX 4060 Ti
# at 1024 px: 155 MiB per frame allocated, 200 reserved, for an estimate of 167.
_MEMORY_SAFETY = 1.5
_AUTO_PERIOD_MAX = 33.0     # auto mode finds cells up to about this size (px); its worst case for the padding
_CPU_CHUNK_BYTES = 2 << 30  # work memory per chunk on the CPU; bigger chunks are faster (8 x 512 px: 1 frame 1.9x, 4 frames 1.25x slower than all 8)


def _frame_bytes(h, w, period_px):
    """Estimated peak device bytes deskin() needs per frame: the worst of its stages, in
    float32 values (4 bytes) per frame.  The 3-channel FFT filters dominate: the reflect-padded
    input, its complex spectrum (same size), the spectrum times the filter, and the result are
    all alive at once (12 x the padded pixel count), plus the filter's own maps and a copy in
    the inverse transform (4 more; the 16 fits what a CPU run measured at period_px 256).
    band_reject pads by max(32, 8 x period), so a huge period_px costs a lot; the grid notch
    pads by 32.  Around them live the frame, its mask, gradient, removed component and
    amplitude maps."""
    n = h * w

    def padded(pad):
        pad = max(0, min(pad, h - 1, w - 1))
        return (h + 2 * pad) * (w + 2 * pad)

    band = 5 * n + 16 * padded(max(32, int(8 * period_px)))
    grid = 9 * n + 16 * padded(32)
    return 4 * max(band, grid, 32 * n)          # 32n: the last stage (filtered, noise, outputs ...)


def _first_chunk(device, B, h, w, period_px):
    """Frames per chunk to start with: as many as the free memory holds, never more than
    the batch (on the CPU also within _CPU_CHUNK_BYTES).  Falls back to that cap when the
    memory manager cannot say."""
    cpu = device.type == "cpu"
    need = int(_frame_bytes(h, w, period_px) * _MEMORY_SAFETY)
    cap = max(1, min(B, _CPU_CHUNK_BYTES // need)) if cpu else B
    try:
        if not cpu:
            mm.free_memory(need, device)        # room for one frame only: don't unload models just to batch more
        free = mm.get_free_memory(device)
    except Exception:                           # no ComfyUI, or an older API
        return cap
    return max(1, min(cap, int(free // need)))


def _is_oom_text(e):
    """cuFFT plan / workspace failures are plain RuntimeErrors, not OutOfMemoryError."""
    text = str(e)
    return "CUFFT_ALLOC_FAILED" in text or "out of memory" in text


class DeSkinTexture:
    """Remove honeycomb / orange-peel skin texture left by restoration models."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "The image to fix. A batch is processed frame by frame; an alpha channel is kept."}),
                "detect": (["auto", "manual"], {"default": "auto",
                           "tooltip": "auto: find the pattern's size from the image's spectrum. manual: use period_px."}),
                "period_px": ("FLOAT", {"default": 8.0, "min": 2.0, "max": 256.0, "step": 0.5,
                              "tooltip": "Pattern cell size in pixels (manual mode only)."}),
                "band_width": ("FLOAT", {"default": 1.0, "min": 0.2, "max": 3.0, "step": 0.05,
                               "tooltip": "How wide a band of detail sizes to remove. 1 is the normal width (in auto, the width that was detected, but never narrower than in manual); lower keeps more real pores."}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                             "tooltip": "How completely the band is removed."}),
                "grain": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 2.0, "step": 0.05,
                          "tooltip": "Random texture put back, as a fraction of what was removed. 0 = none (waxy), 0.7-0.9 = more skin-like."}),
                "mask_mode": (["auto_skin", "whole_image"], {"default": "auto_skin",
                              "tooltip": "Used only when no mask is connected. auto_skin = rough skin-colour mask."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff,
                         "tooltip": "Grain pattern seed."}),
                "auto_threshold": ("FLOAT", {"default": 1.3, "min": 1.0, "max": 10.0, "step": 0.05,
                                   "tooltip": "auto mode only: apply if the detected bump is at least this many times the natural level (measured inside the mask). Lower it if auto keeps passing the image through. Photos without any pattern measure about 2 to 6, so 1.3 changes nearly every image; to skip clean ones try 4 to 5 (faint patterns are then skipped too)."}),
                "screen_door": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                "tooltip": "Removes the fine 2, 4 and 8 pixel grid that a VAE can leave ('screen door') inside the mask and leaves other detail alone. 0 = off. With detect on auto it is skipped too when no pattern is found and the image is passed through."}),
                "edge_protect": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 20.0, "step": 0.5,
                                 "tooltip": "Leaves alone anything stronger than this many times the typical pattern (edges, lips, eyes, hems). 0 turns the protection off. Above 0, a lower number protects more: lower it if real edges soften or get a halo, raise it if strong pattern survives next to edges."}),
            },
            "optional": {
                "mask": ("MASK", {"tooltip": "Optional. White = apply fix. Overrides mask_mode. Use a face-parsing / SAM skin mask for best results."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("image", "texture_removed", "mask_used", "info")
    OUTPUT_TOOLTIPS = (
        "The fixed image.",
        "What was taken out, amplified (grey = nothing). Useful for tuning.",
        "The mask that was applied.",
        "What was detected and done, and why when nothing was changed.",
    )
    FUNCTION = "run"
    CATEGORY = "RulZnodes"
    DESCRIPTION = ("Removes the honeycomb / orange-peel texture that restoration models "
                   "(Qwen-Image etc.) paint onto skin, by cutting only that band of detail "
                   "sizes and refilling it with natural-looking grain.")

    def run(self, image, detect, period_px, band_width, strength, grain, mask_mode, seed,
            auto_threshold=1.3, screen_door=1.0, edge_protect=4.0, mask=None):
        B, h, w, C = image.shape
        if B == 0:
            info = "empty image batch, nothing done"
            return (image, torch.zeros(0, h, w, 3), torch.zeros(0, h, w), info)
        if C == 2:
            raise ValueError(f"RulZ DeskinTexture: the image has 2 channels (shape {tuple(image.shape)}). "
                             "Connect a 1-channel (grey), 3-channel (RGB) or 4-channel (RGBA) image.")
        # On the CPU (with --gpu-only the image arrives on the GPU): frames wait there between stages.
        rgb = (image.repeat(1, 1, 1, 3) if C == 1 else image[..., :3]).cpu().permute(0, 3, 1, 2).float()     # [B,3,H,W]
        m = _prep_mask(mask.cpu(), B, h, w, rgb.device) if mask is not None else None   # stays off the GPU

        manual = detect == "manual"
        device = _DEVICE
        chunk = _first_chunk(device, B, h, w, period_px if manual else _AUTO_PERIOD_MAX)
        result = None
        while result is None:
            try:
                result = deskin(
                    rgb, m, period_px=period_px if manual else None,
                    band_width=band_width, strength=strength, grain=grain,
                    seed=seed, mask_mode=mask_mode, auto_threshold=auto_threshold,
                    edge_protect=edge_protect, screen_door=screen_door,
                    device=device, chunk=chunk)
            except (_OOM_ERROR, RuntimeError) as e:
                if not isinstance(e, _OOM_ERROR) and not _is_oom_text(e):
                    raise                                           # some other RuntimeError: not ours to swallow
                if device.type == "cpu" and chunk <= 1:
                    raise                                           # nothing smaller left to try
            if result is None:
                # Retry outside the except block: inside it, the traceback still holds the
                # failed attempt's GPU tensors and empty_cache() could not free them.
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if chunk > 1:
                    chunk //= 2
                    print(f"[RulZ DeskinTexture] out of memory, using {chunk} frame(s) at a time")
                else:
                    device = torch.device("cpu")
                    chunk = _first_chunk(device, B, h, w, period_px if manual else _AUTO_PERIOD_MAX)
                    print("[RulZ DeskinTexture] out of GPU memory at 1 frame, running on the CPU instead")
        out, removed, m_used, info = result

        out = out.permute(0, 2, 3, 1)
        if C == 1:                                                  # grey in, grey out
            out = out[..., :1]
        if C == 4:                                                  # keep alpha
            out = torch.cat([out, image[..., 3:4].cpu()], dim=-1)
        removed_vis = removed.mul_(8).add_(0.5).clamp_(0, 1).permute(0, 2, 3, 1)   # in place: a big batch is gigabytes
        mask_out = m_used[:, 0]
        print(f"[RulZ DeskinTexture] {info}")
        return (out, removed_vis, mask_out, info)


NODE_CLASS_MAPPINGS = {"DeSkinTexture": DeSkinTexture}
NODE_DISPLAY_NAME_MAPPINGS = {"DeSkinTexture": "RulZ DeskinTexture"}
