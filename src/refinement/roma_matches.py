"""Dense correspondences of RoMa v2 (Edstedt et al., arXiv 2511.15706) for BA.

Each pair is matched once in both directions (`precise` setting: 800 then 1280 px,
bidirectional). Every `stride`-th pixel u of view i keeps its match v = W_ij(u) if v is
inside view j, the overlap is at least `overlap_min` at u and, the other way, at v, and
|u - W_ji(v)| <= `cycle_px`. RoMa's 2x2 precision is in pixels of its 1280 px stage
(checked against ground truth, E102h); it is converted to pixels of the input images
and its eigenvalues are clamped.

RoMa (MIT) lives in `data/third_party/romav2` at a pinned commit
(`experiments/scripts/e102h_setup.sh`). Without its compiled extension the local
correlation needs 3.6 GB at once, so it is computed in strips of `STRIP` rows here,
which gives the same values.

`cached_dense_matches` instead keeps every pixel's warp and overlap, unfiltered, which
is what `refinement.dmap` reads. It takes RoMa v2 or RoMa-Omega (Nordstrom et al., arXiv
2609.09507; MIT, in `data/third_party/romaomega` at 24c693a), whose encoder is
VGGT-Omega (FAIR Noncommercial), in its default `precise` setting.
"""

import contextlib
import importlib
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F  # noqa: N812

ROMA_SOURCE = Path("data/third_party/romav2/src")
OMEGA = Path("data/third_party/romaomega")
MATCHERS = {"romav2": "romadense", "romaomega": "romaomegadense"}  # name: cache stem
STRIP = 40  # rows of the local correlation computed at once


def clamped(precision: Tensor, low: float, high: float) -> Tensor:
    """Clamp the eigenvalues of symmetric (M, 2, 2) matrices to [low, high].

    With eigenvalues a <= b, f(L) = f(a) I + (f(b) - f(a)) / (b - a) (L - a I), in
    closed form: cuSOLVER's batched `eigh` needs 50 GB for the 3 M matches.
    """
    wide = precision.double()
    mid = (wide[:, 0, 0] + wide[:, 1, 1]) / 2
    half = torch.hypot((wide[:, 0, 0] - wide[:, 1, 1]) / 2, wide[:, 0, 1])
    a, b = mid - half, mid + half
    fa, fb = a.clamp(low, high), b.clamp(low, high)
    tiny = torch.finfo(wide.dtype).eps
    slope = torch.where(half > tiny, (fb - fa) / (2 * half).clamp_min(tiny), 0.0)
    eye = torch.eye(2, dtype=wide.dtype, device=wide.device)
    out = fa[:, None, None] * eye + slope[:, None, None] * (
        wide - a[:, None, None] * eye
    )
    return out.to(precision.dtype)


def in_strips(correlation: Callable) -> Callable:
    """Return RoMa's native local correlation, applied to STRIP rows at a time."""

    def strips(f0: Tensor, f1: Tensor, warp: Tensor, window: Tensor, *rest) -> Tensor:  # noqa: ANN002 - third-party signature
        batch, k, c, r, h, *tail = rest
        return torch.cat(
            [
                correlation(
                    f0[:, :, top : top + STRIP],
                    f1,
                    warp[:, top : top + STRIP],
                    window,
                    batch,
                    k,
                    c,
                    r,
                    min(STRIP, h - top),
                    *tail,
                )
                for top in range(0, h, STRIP)
            ],
            dim=2,
        )

    return strips


def load_roma() -> torch.nn.Module:
    """Return the pretrained RoMa v2 on the GPU."""
    assert ROMA_SOURCE.is_dir(), (
        f"run experiments/scripts/e102h_setup.sh: {ROMA_SOURCE}"
    )
    sys.path.insert(0, str(ROMA_SOURCE))
    from romav2 import RoMaV2, local_correlation  # noqa: PLC0415 - third party

    local_correlation.native_torch_local_corr = in_strips(
        local_correlation.native_torch_local_corr
    )
    return RoMaV2()


def load_roma_omega() -> torch.nn.Module:
    """Return the released RoMa-Omega on the GPU, local correlation in strips."""
    assert (OMEGA / "vggtomega.pt").is_file(), f"link VGGT-Omega's weights in {OMEGA}"
    os.environ["COMPILE"] = "0"  # torch.compile changes only the speed
    sys.path.insert(0, str(OMEGA.resolve() / "src"))
    with contextlib.chdir(OMEGA):  # its encoder's code and weights are relative paths
        correlation = importlib.import_module("romaomega.local_correlation")
        correlation.native_torch_local_corr = in_strips(
            correlation.native_torch_local_corr
        )
        return importlib.import_module("romaomega.vggtroma").VGGTRoMa()


def normalized_grid(height: int, width: int, device: torch.device) -> Tensor:
    """Return the pixel centres (H, W, 2) in [-1, 1], x then y (align_corners=False)."""
    y = (torch.arange(height, device=device) + 0.5) / height * 2 - 1
    x = (torch.arange(width, device=device) + 0.5) / width * 2 - 1
    return torch.stack(torch.meshgrid(x, y, indexing="xy"), dim=-1)


def sampled(values: Tensor, at: Tensor) -> Tensor:
    """Sample (H, W, C) bilinearly at (H', W', 2) normalized points."""
    out = F.grid_sample(
        values.permute(2, 0, 1)[None],
        at[None],
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )
    return out[0].permute(1, 2, 0)


def passes(  # noqa: PLR0913, PLR0917 - the two directions' maps and two thresholds
    grid: Tensor,
    warp: Tensor,
    back: Tensor,
    overlap: Tensor,
    overlap_back: Tensor,
    size: tuple[int, int],
    *,
    overlap_min: float,
    cycle_px: float,
) -> Tensor:
    """Test points `grid` with their matches `warp` and overlap there, both (H', W', .).

    `back` and `overlap_back` are the other direction's whole maps.
    """
    half = torch.tensor([size[1] / 2, size[0] / 2], device=warp.device)
    cycle = ((sampled(back, warp) - grid) * half).norm(dim=-1)
    return (
        (warp.abs() <= 1).all(-1)
        & (overlap[..., 0] >= overlap_min)
        & (sampled(overlap_back, warp)[..., 0] >= overlap_min)
        & (cycle <= cycle_px)
    )


class GridMatches(NamedTuple):
    """Matches of regular-grid pixels, stored pair after pair of directed views."""

    pairs: Tensor  # (P, 2) int64, source and target view
    counts: Tensor  # (P,) int64, matches of each pair
    source: Tensor  # (M,) int32, flat pixel index in the source view
    u_j: Tensor  # (M, 2) float16, normalized target point
    precision: Tensor  # (M, 3) float16: p00, p01, p11 in image pixels, clamped

    def check(self, views: int, pixels: int) -> "GridMatches":
        """Assert shapes, ranges and finiteness; return self."""
        m = len(self.source)
        assert m > 0 and int(self.counts.sum()) == m, (m, self.counts.sum())
        assert self.pairs.shape == (len(self.counts), 2), self.pairs.shape
        assert int(self.pairs.min()) >= 0 and int(self.pairs.max()) < views
        assert int(self.source.min()) >= 0 and int(self.source.max()) < pixels
        assert self.u_j.shape == (m, 2) and self.precision.shape == (m, 3)
        assert (self.u_j.abs() <= 1).all() and self.precision.isfinite().all()
        return self


def grid_match_scene(  # noqa: PLR0913 - the matcher's settings, by name
    model: torch.nn.Module,
    images: np.ndarray,
    pairs: list[tuple[int, int]],
    *,
    stride: int,
    overlap_min: float,
    cycle_px: float,
    precision_min: float,
    precision_max: float,
) -> GridMatches:
    """Match every `stride`-th pixel of both views of every pair, keep what passes."""
    assert images.ndim == 4 and images.dtype == np.uint8, (images.shape, images.dtype)  # noqa: PLR2004
    size = images.shape[1:3]
    parts, directed = [], []
    for i, j in pairs:
        out = model.match(images[i], images[j])
        ab, ba = (
            (out[f"warp_{d}"][0], out[f"overlap_{d}"][0], out[f"precision_{d}"][0])
            for d in ("AB", "BA")
        )
        for views, (warp, overlap, precision), (back, overlap_back, _) in (
            ((i, j), ab, ba),
            ((j, i), ba, ab),
        ):
            grid = normalized_grid(*size, warp.device)[::stride, ::stride]
            there = sampled(warp, grid)
            keep = passes(
                grid,
                there,
                back,
                sampled(overlap, grid),
                overlap_back,
                size,
                overlap_min=overlap_min,
                cycle_px=cycle_px,
            )
            index = torch.arange(size[0] * size[1], device=warp.device)
            index = index.reshape(size)[::stride, ::stride][keep]
            if not len(index):
                continue
            h, w = warp.shape[:2]
            at_grid = sampled(precision.reshape(h, w, 4), grid)[keep].reshape(-1, 2, 2)
            in_image = model.prec_map_coordinates(
                at_grid, H_in=h, W_in=w, H_out=size[0], W_out=size[1]
            )
            in_image = clamped(
                (in_image + in_image.mT) / 2, precision_min, precision_max
            )
            directed.append((views, len(index)))
            parts.append(
                (
                    index.int().cpu(),
                    there[keep].half().cpu(),
                    in_image.flatten(1)[:, [0, 1, 3]].half().cpu(),
                )
            )
    source, u_j, precision = (torch.cat(field) for field in zip(*parts, strict=True))
    return GridMatches(
        torch.tensor([views for views, _ in directed]),
        torch.tensor([count for _, count in directed]),
        source,
        u_j,
        precision,
    )


def cached_grid_matches(
    cache: Path,
    images: np.ndarray,
    pairs: list[tuple[int, int]],
    settings: dict,
) -> tuple[GridMatches, float]:
    """Return `grid_match_scene`'s result for these settings and the seconds it took.

    Read from `cache` if its stamp (settings and pairs) is the same, else matched and
    saved there. The time excludes loading the model.
    """
    stamp = repr((sorted(settings.items()), pairs))
    pixels = images.shape[1] * images.shape[2]
    if cache.is_file():
        with np.load(cache) as f:
            if f["stamp"] == np.array(stamp):
                fields = (torch.from_numpy(f[name]) for name in GridMatches._fields)
                matches = GridMatches(*fields).check(len(images), pixels)
                return matches, float(f["seconds"])
    model = load_roma()
    start = time.perf_counter()
    matches = grid_match_scene(model, images, pairs, **settings)
    seconds = time.perf_counter() - start
    np.savez(
        cache,
        stamp=np.array(stamp),
        seconds=seconds,
        **{name: getattr(matches, name).numpy() for name in GridMatches._fields},
    )
    del model
    torch.cuda.empty_cache()
    return matches.check(len(images), pixels), seconds


def cached_dense_matches(
    cache: Path, images: np.ndarray, matcher: str
) -> tuple[tuple[Tensor, Tensor, Tensor], float]:
    """Return every directed pair's per-pixel match and the seconds matching took.

    Pairs (P, 2), targets (P, H, W, 2) as pixel indices of view j, centres at integers,
    and the matcher's overlap (P, H, W) in [0, 1], zero where the target leaves the
    image. `matcher` is a key of `MATCHERS`.
    """
    assert images.ndim == 4 and images.dtype == np.uint8, (images.shape, images.dtype)  # noqa: PLR2004
    views, height, width = images.shape[:3]
    pairs = torch.tensor([(i, j) for i in range(views) for j in range(views) if i != j])
    if cache.is_file():
        with np.load(cache) as f:
            if f["images"] == np.array(images.sum(dtype=np.int64)):
                target = torch.from_numpy(f["target"])
                overlap = torch.from_numpy(f["overlap"]).float()
                return (pairs, target, overlap), float(f["seconds"])
    assert matcher in MATCHERS, matcher
    model = load_roma() if matcher == "romav2" else load_roma_omega()
    target = torch.zeros(len(pairs), height, width, 2)
    overlap = torch.zeros(len(pairs), height, width)
    position = {tuple(p): n for n, p in enumerate(pairs.tolist())}
    size = torch.tensor([width, height], dtype=torch.float32)
    start = time.perf_counter()
    for i in range(views):
        for j in range(i + 1, views):
            out = model.match(images[i], images[j])
            for d, key in (("AB", (i, j)), ("BA", (j, i))):
                warp = out[f"warp_{d}"][0]
                grid = normalized_grid(height, width, warp.device)
                there = sampled(warp, grid).float().cpu()
                sure = sampled(out[f"overlap_{d}"][0], grid)[..., 0].float().cpu()
                n = position[key]
                target[n] = (there + 1) / 2 * size - 0.5
                overlap[n] = sure * (there.abs() <= 1).all(-1)
    seconds = time.perf_counter() - start
    assert target.isfinite().all() and (overlap >= 0).all() and (overlap <= 1).all()
    np.savez(
        cache,
        images=np.array(images.sum(dtype=np.int64)),
        seconds=seconds,
        target=target.numpy(),
        overlap=overlap.half().numpy(),
    )
    del model
    torch.cuda.empty_cache()
    return (pairs, target, overlap), seconds
