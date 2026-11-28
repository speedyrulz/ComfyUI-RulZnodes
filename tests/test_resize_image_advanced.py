"""RulZ Resize Image Advanced: edge cases found in the 2026-11 audit."""
import torch

from conftest import load


def _resize(image, mask=None, **overrides):
    mod = load("resize_image_advanced")
    args = dict(
        image_1=image, use_input_size=False, width=128, height=128, upscale_mode="width_height",
        upscale_by=1.0, total_megapixels=1.0, keep_proportion="stretch", upscale_method="nearest-exact",
        divisible_by=1, pad_color="0, 0, 0", crop_position="center", unique_id="1", device="cpu",
        image_2=None, mask=mask,
    )
    args.update(overrides)
    out = mod.ResizeImageV2Advanced().resize(**args)
    return out["result"] if isinstance(out, dict) else out


def test_real_64x64_mask_is_not_dropped():
    image = torch.rand(1, 128, 128, 3)
    mask = torch.ones(1, 64, 64)  # a real, connected mask that happens to be 64x64
    result = _resize(image, mask)
    out_mask = result[3]
    assert out_mask.shape[-2:] == (128, 128)
    assert out_mask.min().item() == 1.0, "a real 64x64 mask was treated as ComfyUI's empty placeholder"


def test_placeholder_64x64_mask_still_means_no_mask():
    image = torch.rand(1, 128, 128, 3)
    placeholder = torch.zeros(1, 64, 64)  # what Load Image gives for an image without alpha
    with_placeholder = _resize(image, placeholder, keep_proportion="pad", width=128, height=256)
    without = _resize(image, None, keep_proportion="pad", width=128, height=256)
    assert torch.equal(with_placeholder[0], without[0])
    assert torch.equal(with_placeholder[3], without[3])


def test_crop_to_extreme_aspect_does_not_crash():
    image = torch.rand(1, 1, 1000, 3)  # 1000 x 1
    result = _resize(image, None, keep_proportion="crop", width=1, height=1000)
    assert tuple(result[0].shape) == (1, 1000, 1, 3)


def test_non_finite_pad_colour_falls_back_to_black():
    mod = load("resize_image_advanced")
    assert mod.string_to_color("1,2,inf") == [0, 0, 0]
    assert mod.string_to_color("nan, 1, 1") == [0, 0, 0]


def test_pillarbox_blur_chunks_match_single_frames(monkeypatch):
    mod = load("resize_image_advanced")
    torch.manual_seed(17)
    image = torch.rand(11, 8, 10, 3)
    original = mod.common_upscale
    calls = []
    def count_upscale(tensor, *args, **kwargs):
        calls.append(tensor.shape[0])
        return original(tensor, *args, **kwargs)
    monkeypatch.setattr(mod, "common_upscale", count_upscale)
    for padding in ((0, 0, 3, 4), (3, 4, 0, 0)):
        calls.clear()
        batched, masks = mod.pad_image(image, *padding, "0,0,0", "pillarbox_blur")
        assert calls == [8, 3]
        singles = [mod.pad_image(frame.unsqueeze(0), *padding, "0,0,0", "pillarbox_blur") for frame in image]
        assert torch.equal(batched, torch.cat([out[0] for out in singles]))
        assert torch.equal(masks, torch.cat([out[1] for out in singles]))
