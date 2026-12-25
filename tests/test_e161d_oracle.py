"""E161d's oracles on an outline whose answer is known."""

from pathlib import Path

import pytest
import torch

RELEASE = Path("data/third_party/resdba_release").resolve()
if not RELEASE.is_dir():
    pytest.skip("EB-ResDBA's release is not there", allow_module_level=True)

from experiments.scripts.e161d_oracle import KINDS, best  # noqa: E402 - only with the release


@pytest.mark.parametrize("kind", KINDS)
def test_a_fat_outline_and_its_ramp_return_to_the_truth(kind: str) -> None:
    """A box 2 px too wide with 2 px of ramp behind it, solid to the eye of E161c."""
    true = torch.full((2, 40, 60), 4.0)
    true[:, :, 20:32] = 2.0
    given = true.clone()
    given[:, :, 32:34], given[:, :, 34], given[:, :, 35] = 2.0, 2.6, 3.4
    got, band = best(given, true, 3, kind)
    torch.testing.assert_close(got, true)
    assert torch.equal(got[~band], given[~band])
    assert band.float().mean() < 0.5


def test_a_flat_wall_has_no_band() -> None:
    """Nothing to choose, nothing moved, even if the truth is elsewhere."""
    wall = torch.full((1, 30, 30), 3.0)
    got, band = best(wall, wall * 1.5, 4, "two")
    assert not band.any()
    assert torch.equal(got, wall)
