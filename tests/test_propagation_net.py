"""Learned propagation (issue #110): the untrained net is the carried mask, the loss."""

import numpy as np
import torch

from src.segmentation.propagation_net import (
    CHANNELS,
    PropagationNet,
    features,
    loss,
    segment_channels,
)


def inputs(h: int, w: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Random features of one view and its carried mask."""
    rng = np.random.default_rng(seed)
    carried = rng.random((h, w)) > 0.6
    x = features(
        rng.integers(0, 256, (h, w, 3), dtype=np.uint8),
        carried,
        rng.random((h, w)) > 0.9,
        rng.uniform(0.5, 6.0, (h, w)),
        rng.uniform(0.0, 3.0, (h, w)),
    )
    return x, carried


def test_features_stack_the_inputs() -> None:
    x, carried = inputs(10, 14)
    assert x.shape == (CHANNELS, 10, 14)
    assert x.dtype == np.float32
    assert np.isfinite(x).all()
    np.testing.assert_array_equal(x[3] > 0.5, carried)
    assert np.abs(x[:3]).max() <= 1.0


def test_untrained_net_returns_the_carried_mask_at_any_size() -> None:
    torch.manual_seed(0)
    net = PropagationNet(width=8).eval()
    for h, w in ((37, 51), (40, 64)):
        x, carried = inputs(h, w)
        with torch.no_grad():
            logits = net(torch.from_numpy(x)[None])[0]
        assert logits.shape == (h, w)
        np.testing.assert_array_equal(logits.numpy() > 0, carried)


def test_loss_is_low_for_a_confident_right_answer_and_trains() -> None:
    target = torch.zeros(1, 8, 8, dtype=torch.bool)
    target[:, 2:6, 2:6] = True
    valid = torch.ones_like(target)
    right = torch.where(target, 20.0, -20.0)
    assert loss(right, target, valid) < 1e-3
    assert loss(-right, target, valid) > 1.0
    torch.manual_seed(0)
    net = PropagationNet(width=8)
    x = torch.from_numpy(inputs(8, 8)[0])[None]
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    first = loss(net(x), target, valid).item()
    for _ in range(30):
        value = loss(net(x), target, valid)
        opt.zero_grad()
        value.backward()
        opt.step()
    assert value.item() < 0.5 * first


def test_sam3_channels_fill_segments_by_their_carried_share() -> None:
    seg = np.full((4, 6), -1)
    seg[:, :3] = 7
    carried = np.zeros((4, 6), dtype=bool)
    carried[:2, :3] = True  # half of segment 7
    share, edge = segment_channels(seg, carried)
    np.testing.assert_allclose(share[:, :3], 0.5)
    np.testing.assert_allclose(share[:, 3:], 0.0)  # no segment
    assert edge[:, 2:4].all()
    assert not edge[:, 0].any()
    torch.manual_seed(0)
    net = PropagationNet(width=8, sam3=True).eval()
    x, carried = inputs(20, 28)
    rng = np.random.default_rng(1)
    extra = segment_channels(rng.integers(-1, 4, (20, 28)), carried)
    with torch.no_grad():
        logits = net(torch.from_numpy(np.concatenate([x, extra]))[None])[0]
    np.testing.assert_array_equal(logits.numpy() > 0, carried)
