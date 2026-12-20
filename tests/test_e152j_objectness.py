"""E152j's readouts recover known answers on synthetic scenes (CPU, seconds)."""

import numpy as np
import torch

from experiments.scripts.e152j_objectness import (
    SPECIAL,
    affinities,
    coverage,
    head_mass,
    main_objects,
    r0,
    ranking,
    rings,
    token_readouts,
)

PATCH, H, W, V = 2, 4, 6, 2


def room() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two views of a host (0) with a fragment (1) and a separate object (2) on it."""
    ids = np.full((V, H * PATCH, W * PATCH), -1, np.int32)
    ids[:, :, : 4 * PATCH] = 0
    ids[:, :PATCH, :PATCH] = 1
    ids[:, 2 * PATCH : 3 * PATCH, 2 * PATCH : 3 * PATCH] = 2
    ids[1, :, 3 * PATCH :] = -1
    return ids, np.array([1, 2]), np.array([0, 0])


def test_coverage_counts_pixels_per_patch() -> None:
    """Each patch's share of an object equals its pixel fraction."""
    ids, _, _ = room()
    ids[0, 0, 0] = 2
    cov = coverage(ids, [0, 1, 2], PATCH)
    assert cov.shape == (3, V, H * W)
    assert cov[1, 0, 0] == 0.75
    assert cov[2, 0, 0] == 0.25
    assert np.allclose(cov.sum(0)[0, :4], 1.0)


def test_uniform_attention_gives_known_mass_and_unit_lift() -> None:
    """With q = 0 every key gets 1 / N: mass is coverage / N, every lift is 1."""
    ids, child, host = room()
    objects = [0, 1, 2]
    cov = torch.from_numpy(coverage(ids, objects, PATCH))
    per = SPECIAL + H * W
    n = V * per
    q, k = torch.zeros(3, n, 8), torch.randn(3, n, 8)
    member = torch.zeros(n, 3)
    for v in range(V):
        member[v * per + SPECIAL : (v + 1) * per] = cov[:, v].T
    total, same = head_mass(q, k, member, slice(0, per), slice(0, per))
    assert torch.allclose(total[0, 0], cov.sum((1, 2)) / n, atol=1e-6)
    assert torch.allclose(same[0, 0], cov[:, 0].sum(1) / n, atol=1e-6)
    out = affinities(q, k, cov, torch.from_numpy(child), torch.from_numpy(host))
    assert out.shape == (3, 4, 2)
    assert np.allclose(out, 0.0, atol=1e-4), out


def test_block_attention_lift_by_hand() -> None:
    """Keys that copy one object's query get all its mass: lift N / coverage."""
    ids, child, host = room()
    cov = torch.from_numpy(coverage(ids, [0, 1, 2], PATCH))
    per = SPECIAL + H * W
    n = V * per
    q, k = torch.zeros(1, n, 4), torch.zeros(1, n, 4)
    host_tokens = [
        v * per + SPECIAL + j
        for v in range(V)
        for j in range(H * W)
        if cov[0, v, j] == 1
    ]
    q[0, :, 0] = 1e3
    k[0, host_tokens, 0] = 1.0
    out = affinities(q, k, cov, torch.from_numpy(child), torch.from_numpy(host))
    total_host = float(cov[0].sum())
    expected = np.log(n / total_host)
    assert np.allclose(out[0, 0], expected, atol=1e-3), (out[0, 0], expected)


def test_tokens_separate_objects_from_fragments() -> None:
    """A fragment copies its host's token, an object does not: both scores rank."""
    rng = np.random.default_rng(0)
    ys, cos, contrast = [], [], []
    for _ in range(20):
        ids, child, host = room()
        cov = coverage(ids, [0, 1, 2], PATCH)
        u, w = rng.normal(size=16), rng.normal(size=16)
        w -= w @ u / (u @ u) * u
        tokens = np.zeros((V, H * W, 16), np.float32)
        tokens[cov[0] > 0] = u
        tokens[cov[1] > 0] = u + 0.01 * rng.normal(size=16)
        tokens[cov[2] > 0] = w
        ring = rings(cov, child, host, (H, W))
        assert ring.sum() > 0
        _, stats = token_readouts(
            torch.from_numpy(tokens), torch.from_numpy(cov),
            torch.from_numpy(child), torch.from_numpy(host), torch.from_numpy(ring),
        )  # fmt: skip
        ys += [0, 1]
        cos += stats[0].tolist()
        contrast += stats[2].tolist()
    y = np.array(ys)
    assert ranking(y, -np.array(cos))[0] == 1.0
    assert ranking(y, np.array(contrast))[0] == 1.0
    j, sign, auc = r0(np.stack([rng.normal(size=len(y)), np.array(cos)], 1), y)
    assert (j, sign, auc) == (1, -1.0, 1.0)


def test_main_objects_takes_the_majority() -> None:
    """Each predicted id maps to the true instance under most of its pixels."""
    ids = np.array([0, 0, 0, 1, 1, -1])
    truth = np.array([5, 5, 7, -1, -1, 5])
    assert main_objects(ids, truth) == {0: 5, 1: -1}
