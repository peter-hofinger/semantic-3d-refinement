"""E134b's crops, area-weighted vote and per-arm naming, with a stub classifier."""

import numpy as np

from experiments.scripts.e134b_siglip import GREY, SMALLEST, crop, named, vote
from src.loaders import Views
from src.segmentation.base import ID_STRIDE, NO_INSTANCE, Segmentation


def test_crop_is_a_square_of_1_5_box_sides_centred_on_the_mask() -> None:
    """A 40 x 20 box gives a 60 px square; the box's pixels sit in its middle."""
    image = np.arange(200 * 200 * 3, dtype=np.int64).reshape(200, 200, 3) % 251
    image = image.astype(np.uint8)
    mask = np.zeros((200, 200), bool)
    mask[80:120, 90:110] = True
    got = crop(image, mask, masked=False)
    assert got.shape == (60, 60, 3)
    assert (got[10:50, 20:40] == image[80:120, 90:110]).all()


def test_crop_greys_outside_the_image_and_keeps_tiny_masks_at_the_floor() -> None:
    """A 1 px mask in the corner: a SMALLEST square, grey where it leaves the image."""
    image = np.full((50, 50, 3), 7, np.uint8)
    mask = np.zeros((50, 50), bool)
    mask[0, 0] = True
    got = crop(image, mask, masked=False)
    assert got.shape == (SMALLEST, SMALLEST, 3)
    assert (got[0, 0] == GREY).all()
    assert (got[-1, -1] == 7).all()


def test_masked_crop_greys_everything_off_the_mask() -> None:
    """Only the mask's own pixels keep their colour."""
    image = np.full((100, 100, 3), 7, np.uint8)
    mask = np.zeros((100, 100), bool)
    mask[40:60, 40:60] = True
    mask[40, 40] = False
    got = crop(image, mask, masked=True)
    assert (got == 7).all(-1).sum() == mask.sum()
    assert ((got == 7) | (got == GREY)).all()


def test_vote_weights_by_area_and_sums_a_class_over_its_prompts() -> None:
    """Object 1: chair 0.6 on 10 px loses to sofa 0.9 on 20 px.

    Object 2: chair is the top prompt (0.4), but sofa + couch make sofa 0.6.
    """
    prompts = {"chair": "chair", "sofa": "sofa", "couch": "sofa"}
    p = np.array([[0.6, 0.2, 0.2], [0.1, 0.45, 0.45], [0.4, 0.3, 0.3]])
    got = vote(p, np.array([10.0, 20.0, 5.0]), [1, 1, 2], prompts)
    assert got == {1: "sofa", 2: "sofa"}


def test_named_sends_each_kept_mask_once_per_arm() -> None:
    """Two views, an object of two masks and a dropped mask; stub names by brightness.

    The bright 100 px mask outweighs the dark 25 px one in both arms.
    """
    images = np.zeros((2, 40, 40, 3), np.uint8)
    images[0, :20] = 200
    ids = np.full((2, 40, 40), NO_INSTANCE, np.int32)
    ids[0, 5:15, 5:15] = 0
    ids[1, 5:10, 5:10] = ID_STRIDE
    ids[1, 30:35, 30:35] = ID_STRIDE + 1
    masks = Segmentation(ids, {0: "a", ID_STRIDE: "a", ID_STRIDE + 1: "b"}, {})
    eye = np.eye(4, dtype=np.float32)[None].repeat(2, 0)
    views = Views("s", ["0", "1"], images, eye[:, :3, :3], eye)
    prompts = {"bright": "bright", "dark": "dark"}
    seen = []

    def stub(crops: list[np.ndarray], given: dict[str, str]) -> np.ndarray:
        assert given is prompts
        seen.append(len(crops))
        bright = np.array([c.mean() > 100 for c in crops], float)
        return np.stack([bright, 1 - bright], 1)

    got = named(views, masks, {0: 3, ID_STRIDE: 3}, prompts, stub)
    assert got == {"crop": {3: "bright"}, "masked": {3: "bright"}}
    assert seen == [1, 1, 1, 1]
