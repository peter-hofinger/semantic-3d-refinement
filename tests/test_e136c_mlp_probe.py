"""E136c's network, on a problem no linear probe can solve."""

import numpy as np

from experiments.scripts.e136a_pooled import accuracy, fit
from experiments.scripts.e136c_mlp_probe import Mlp, hit


def test_network_learns_xor_and_the_linear_probe_cannot() -> None:
    """The class is the sign of x0 x1: a line gets at most 3 of 4 corners."""
    x = np.array([[1, 1], [-1, -1], [1, -1], [-1, 1]] * 10, float)
    y = ["same" if a * b > 0 else "other" for a, b in x]
    w = np.ones(len(y))
    net = Mlp(x, y, w, seed=0).train(0.0, 1e-5, 200)
    assert hit(net.predict(x), y, w) == 1.0
    assert accuracy(fit(x, y, w, 1e-5), x, y, w) <= 0.75


def test_training_in_parts_equals_training_at_once() -> None:
    """The held-out curve stops every 20 steps; that must not change the fit."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(30, 4))
    y = ["a" if v > 0 else "b" for v in x[:, 0]]
    w = rng.uniform(1, 2, 30)
    once = Mlp(x, y, w, seed=1).train(0.0, 1e-3, 40)
    parts = Mlp(x, y, w, seed=1).train(0.0, 1e-3, 20).train(0.0, 1e-3, 20)
    assert np.allclose(once.last.weight.detach(), parts.last.weight.detach())
