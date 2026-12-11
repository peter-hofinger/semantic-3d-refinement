"""The octave prior's square root and its transpose are adjoint; its fit is exact."""

from pathlib import Path

import pytest
import torch

if not Path("data/third_party/resdba/resdba").is_dir():
    pytest.skip("needs the ResDBA clone", allow_module_level=True)

from experiments.scripts.e102ag_prior import Octaves, correlated

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="runs on the GPU")


def test_the_transpose_is_adjoint() -> None:
    """<A z, x> equals <z, A^T x>."""
    torch.manual_seed(0)
    octaves = Octaves([1.0, 0.5, 0.2, 2.0], (30, 43))
    z = [torch.randn_like(t) for t in octaves.white(2)]
    x = torch.randn(2, 30, 43, device="cuda")
    left = (octaves.forward(z) * x).sum()
    right = sum((a * b).sum() for a, b in zip(z, octaves.adjoint(x), strict=True))
    assert torch.isclose(left, right, rtol=1e-4)


def test_a_constant_error_is_carried_across_a_hole() -> None:
    """Half a view observed at one value predicts that value next to it."""
    y = torch.full((1, 129, 129), 0.01, device="cuda")
    seen = torch.ones_like(y)
    seen[:, 50:70, 50:70] = 0
    found = correlated(y, seen, [0.001, 0.001, 0.002, 0.003, 0.004, 0.006, 0.008, 0.01])
    assert (found[0, 50:70, 50:70] - 0.01).abs().max() < 1e-3
