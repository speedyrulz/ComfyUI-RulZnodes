"""RulZ Mask Stitch and the crop_box output of RulZ Mask Intelligent Crop."""
import pytest
import torch

from conftest import load

crop_mod = load("mask_intelligent_crop")
stitch_mod = load("mask_stitch")


def _crop(image, mask, **kw):
    args = dict(padding_percent=10.0, padding_reference="crop", aspect_limit="off", divisible_by=1,
                mask_threshold=0.0, image=image, mask=mask)
    args.update(kw)
    return crop_mod.MaskIntelligentCrop().crop(**args)


def _stitch(original, edited, box, **kw):
    # The node takes every input as a list (INPUT_IS_LIST), as ComfyUI passes them.
    images, masks = stitch_mod.RulZMaskStitch().stitch(
        [original], [edited], [box], **{k: [v] for k, v in kw.items()})
    assert len(images) == len(masks) == 1
    return images[0], masks[0]


def _scene(b=1, h=60, w=80):
    torch.manual_seed(0)
    image = torch.rand(b, h, w, 3)
    mask = torch.zeros(b, h, w)
    mask[:, 20:35, 30:50] = 1.0
    return image, mask


def test_crop_outputs_keep_their_order_with_crop_box_last():
    cls = crop_mod.MaskIntelligentCrop
    assert cls.RETURN_NAMES == ("image", "mask", "crop_box")
    assert cls.RETURN_TYPES[:2] == ("IMAGE", "MASK")
    assert cls.RETURN_TYPES[2] == stitch_mod.CROP_BOX


def test_crop_box_matches_the_crop():
    image, mask = _scene()
    cropped, cmask, box = _crop(image, mask)
    assert (box["width"], box["height"]) == (80, 60)
    assert cropped.shape[1:3] == (box["y1"] - box["y0"], box["x1"] - box["x0"])
    assert torch.equal(cropped, image[:, box["y0"]:box["y1"], box["x0"]:box["x1"]])


def test_crop_box_is_full_frame_without_a_mask_or_with_an_empty_one():
    image, mask = _scene()
    for m in (None, torch.zeros_like(mask)):
        box = _crop(image, m)[2]
        assert (box["x0"], box["y0"], box["x1"], box["y1"]) == (0, 0, 80, 60)


@pytest.mark.parametrize("blend", ["mask", "whole crop"])
def test_unedited_round_trip_is_exact(blend):
    image, mask = _scene()
    cropped, cmask, box = _crop(image, mask)
    out, blend_mask = _stitch(image, cropped, box, blend=blend, feather_px=0, mask=cmask)
    assert torch.equal(out, image)


def test_whole_crop_hard_edge_replaces_exactly_the_box():
    image, mask = _scene()
    cropped, cmask, box = _crop(image, mask)
    edited = torch.ones_like(cropped)
    out, blend_mask = _stitch(image, edited, box, blend="whole crop", feather_px=0)
    y0, y1, x0, x1 = box["y0"], box["y1"], box["x0"], box["x1"]
    assert torch.equal(out[:, y0:y1, x0:x1], edited)
    outside = torch.ones(60, 80, dtype=torch.bool)
    outside[y0:y1, x0:x1] = False
    assert torch.equal(out[0][outside], image[0][outside])
    assert blend_mask[0, y0:y1, x0:x1].min() == 1.0 and blend_mask[0][outside].max() == 0.0


def test_mask_blend_only_changes_the_masked_area():
    image, mask = _scene()
    cropped, cmask, box = _crop(image, mask)
    out, _ = _stitch(image, torch.zeros_like(cropped), box, blend="mask", feather_px=0, mask=cmask)
    assert torch.equal(out[0][mask[0] == 0], image[0][mask[0] == 0])
    assert out[0][mask[0] == 1].max() == 0.0


def test_resized_edit_lands_in_the_box():
    image, mask = _scene()
    cropped, cmask, box = _crop(image, mask)
    bigger = torch.full((1, cropped.shape[1] * 2, cropped.shape[2] * 3, 3), 0.25)
    out, _ = _stitch(image, bigger, box, blend="whole crop", feather_px=0)
    region = out[:, box["y0"]:box["y1"], box["x0"]:box["x1"]]
    assert torch.allclose(region, torch.full_like(region, 0.25), atol=1 / 255)  # lanczos works in 8 bits


def test_feather_stays_inside_the_box_and_fades_to_zero_at_inner_sides():
    image, mask = _scene()
    cropped, cmask, box = _crop(image, mask)
    _, blend_mask = _stitch(image, torch.ones_like(cropped), box, blend="whole crop", feather_px=6)
    y0, y1, x0, x1 = box["y0"], box["y1"], box["x0"], box["x1"]
    outside = torch.ones(60, 80, dtype=torch.bool)
    outside[y0:y1, x0:x1] = False
    assert blend_mask[0][outside].max() == 0.0
    assert blend_mask[0, y0, (x0 + x1) // 2] < 0.2  # soft at the top side
    assert blend_mask[0, (y0 + y1) // 2, (x0 + x1) // 2] == pytest.approx(1.0)


def test_box_sides_on_the_image_border_do_not_fade():
    image = torch.rand(1, 40, 40, 3)
    box = crop_mod.make_crop_box(0, 0, 20, 40, 40, 40)
    _, blend_mask = _stitch(image, torch.ones(1, 40, 20, 3), box, blend="whole crop", feather_px=6)
    assert blend_mask[0, 20, 0] == pytest.approx(1.0)  # left side is the image border
    assert blend_mask[0, 0, 10] == pytest.approx(1.0)  # top too
    assert blend_mask[0, 20, 19] < 0.2  # right side is inside the image


def test_grow_and_shrink():
    image, mask = _scene()
    cropped, cmask, box = _crop(image, mask)
    base = _stitch(image, cropped, box, feather_px=0, mask=cmask)[1].sum()
    grown = _stitch(image, cropped, box, feather_px=0, grow_px=3, mask=cmask)[1].sum()
    shrunk = _stitch(image, cropped, box, feather_px=0, grow_px=-3, mask=cmask)[1].sum()
    assert shrunk < base < grown


def test_single_frame_edit_goes_into_every_frame():
    image, mask = _scene(b=3)
    cropped, cmask, box = _crop(image, mask)
    out, blend_mask = _stitch(image, torch.ones_like(cropped[:1]), box, blend="whole crop", feather_px=0)
    assert out.shape == image.shape and blend_mask.shape == (3, 60, 80)
    assert torch.equal(out[:, box["y0"]:box["y1"], box["x0"]:box["x1"]], torch.ones_like(cropped))


def test_mismatched_batches_are_an_error():
    image, mask = _scene(b=2)
    cropped, cmask, box = _crop(image, mask)
    with pytest.raises(ValueError, match="frames"):
        _stitch(image, torch.ones(3, *cropped.shape[1:]), box)


def test_box_from_another_image_is_an_error():
    image, mask = _scene()
    box = _crop(image, mask)[2]
    with pytest.raises(ValueError, match="Connect the image that went into the crop node"):
        _stitch(torch.rand(1, 50, 50, 3), torch.rand(1, 10, 10, 3), box)


def test_rgba_original_keeps_its_alpha():
    image = torch.rand(1, 30, 30, 4)
    box = crop_mod.make_crop_box(5, 5, 15, 15, 30, 30)
    out, _ = _stitch(image, torch.ones(1, 10, 10, 3), box, blend="whole crop", feather_px=0)
    assert out.shape[-1] == 4
    assert torch.equal(out[..., 3], image[..., 3])
    assert torch.equal(out[0, 5:15, 5:15, :3], torch.ones(10, 10, 3))


# ---- lists (one crop per person) -------------------------------------------------

def _two_people(h=60, w=80):
    torch.manual_seed(1)
    image = torch.rand(1, h, w, 3)
    left = torch.zeros(1, h, w)
    left[:, 10:30, 5:20] = 1.0
    right = torch.zeros(1, h, w)
    right[:, 25:50, 55:75] = 1.0
    return image, left, right


def test_list_inputs_and_outputs_are_declared():
    cls = stitch_mod.RulZMaskStitch
    assert cls.INPUT_IS_LIST is True
    assert cls.OUTPUT_IS_LIST == (True, True)
    assert list(cls.INPUT_TYPES()["optional"]) == ["mask", "combine_list"]


def test_combine_list_pastes_every_crop_into_one_image():
    image, left, right = _two_people()
    crops = [_crop(image, m) for m in (left, right)]
    edits = [torch.full_like(c[0], v) for c, v in zip(crops, (0.0, 1.0))]
    node = stitch_mod.RulZMaskStitch()
    images, masks = node.stitch(
        [image], edits, [c[2] for c in crops], blend=["mask"], feather_px=[0], mask=[c[1] for c in crops],
        combine_list=[True])
    assert len(images) == len(masks) == 1
    out, total = images[0], masks[0]
    assert torch.all(out[0, 10:30, 5:20] == 0.0)
    assert torch.all(out[0, 25:50, 55:75] == 1.0)
    outside = (left + right)[0] == 0
    assert torch.equal(out[0][outside], image[0][outside])
    assert torch.equal(total[0] > 0, ~outside)


def test_without_combine_each_crop_gives_its_own_image():
    image, left, right = _two_people()
    crops = [_crop(image, m) for m in (left, right)]
    edits = [torch.zeros_like(c[0]) for c in crops]
    images, masks = stitch_mod.RulZMaskStitch().stitch(
        [image], edits, [c[2] for c in crops], blend=["mask"], feather_px=[0], mask=[c[1] for c in crops])
    assert len(images) == 2
    # The single original is reused for each crop; each result has only its own person pasted.
    assert torch.all(images[0][0, 10:30, 5:20] == 0.0)
    assert torch.equal(images[0][0, 25:50, 55:75], image[0, 25:50, 55:75])
    assert torch.all(images[1][0, 25:50, 55:75] == 0.0)
    assert torch.equal(images[1][0, 10:30, 5:20], image[0, 10:30, 5:20])


def test_combine_list_needs_one_original():
    image, left, _ = _two_people()
    cropped, cmask, box = _crop(image, left)
    with pytest.raises(ValueError, match="one original"):
        stitch_mod.RulZMaskStitch().stitch([image, image], [cropped], [box], combine_list=[True])
