"""LoopMap (facebookresearch/loopmap) as a Backbone, plus a command to run it on views.

LoopMap (Pan, Rota Bulò, Keetha, Zauss, Zhang, Lopez-Antequera, Hedman, Kontschieder,
Schönberger, "Structure-from-Motion by Looping a Feedforward Transformer", 2026) loops
VGGT-Omega's aggregator on its own latent state with the image tokens re-injected,
A(k) = W_x X + W_z Z(k-1) + b, and stops once the latent settles (released defaults:
cutoff 0.2, at most 32 passes). It predicts a pinhole camera and z-depth per view and
no confidence, so the Geometry's confidence is one everywhere and its rays are the
pinhole's.

It runs on 512 x 384 images (a 4:3 grid of 16 px patches). The depth is read back at
the input pixels' centres by nearest neighbour, which invents no depth between the two
sides of an edge, and the intrinsics are scaled with the grid.

Code and weights are under the FAIR Noncommercial Research License: the code is a clone
at 55eeb37 in data/third_party/loopmap (put it on PYTHONPATH), the weights are gated and
live in the Hugging Face cache.

  PYTHONPATH=data/third_party/loopmap uv run python -m src.backbone.loopmap <views.npz>
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional

from src.geometry import Geometry
from src.loaders import Views

log = logging.getLogger(__name__)

CHECKPOINT = "facebook/loopmap"
REVISION = "d589868d43a94fa8fa4a319ecc423726b85bea34"
GRID = (384, 512)  # height, width LoopMap runs on


def to_geometry(
    depth: np.ndarray,
    intrinsics: np.ndarray,
    cam_to_world: np.ndarray,
    size: tuple[int, int],
    confidence: np.ndarray | None = None,
) -> Geometry:
    """Return LoopMap's (V, h, w) z-depth and pinholes as Geometry at `size` (H, W).

    LoopMap's intrinsics put the first pixel's centre at (0, 0), Geometry's at
    (0.5, 0.5): the principal point moves by half a pixel before the grid is scaled.
    """
    views, h, w = depth.shape
    height, width = size
    assert intrinsics.shape == (views, 3, 3), intrinsics.shape
    assert cam_to_world.shape == (views, 4, 4), cam_to_world.shape
    assert np.isfinite(depth).all(), "depth is not finite"
    assert (depth > 0).all(), "depth is not positive"
    k = intrinsics.astype(np.float64).copy()
    k[:, :2, 2] += 0.5
    k[:, 0] *= width / w
    k[:, 1] *= height / h
    sure = np.ones_like(depth) if confidence is None else confidence
    assert sure.shape == depth.shape and (sure >= 0).all(), "bad confidence"
    resized, sure = functional.interpolate(
        torch.from_numpy(np.stack([depth, sure], 1).astype(np.float32)),
        size,
        mode="nearest-exact",
    ).unbind(1)
    u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    camera = np.stack([u, v, np.ones_like(u)], axis=-1)
    camera = np.einsum("nij,hwj->nhwi", np.linalg.inv(k), camera)
    directions = np.einsum("nij,nhwj->nhwi", cam_to_world[:, :3, :3], camera)
    origins = np.broadcast_to(cam_to_world[:, None, None, :3, 3], directions.shape)
    return Geometry(
        depth=resized.numpy(),
        confidence=sure.numpy(),
        intrinsics=k.astype(np.float32),
        cam_to_world=cam_to_world.astype(np.float32),
        ray_origins=origins.astype(np.float32),
        ray_directions=directions.astype(np.float32),
    )


@dataclass
class LoopMapBackbone:
    """Runs the released LoopMap weights; they load on first use."""

    passes: int = field(default=0, init=False)  # loop passes of the last call
    _mapper: Any = field(default=None, init=False, repr=False)

    def predict(self, views: Views) -> Geometry:
        """Predict depth and cameras for every view at the views' resolution."""
        height, width = views.images.shape[1:3]
        assert height * GRID[1] == width * GRID[0], f"not 4:3: {width}x{height}"
        if self._mapper is None:
            from loopmap import LoopMapper  # noqa: PLC0415 - optional third party
            from loopmap.models.memory_efficient_inference import (  # noqa: PLC0415
                MemoryEfficientInference,
            )

            self._mapper = LoopMapper.from_pretrained(
                CHECKPOINT, revision=REVISION, device="cuda"
            )
            self._mapper.model.memory_efficient_inference = MemoryEfficientInference()
        images = torch.from_numpy(views.images).permute(0, 3, 1, 2).float() / 255.0
        images = functional.interpolate(
            images, GRID, mode="bicubic", align_corners=False, antialias=True
        ).clamp(0, 1)
        result = self._mapper.loop(images)
        self.passes = result.stop_step
        out = result.stop_result.to_numpy()
        return to_geometry(
            out["depth"], out["intrinsics"], out["camera_to_world"], (height, width)
        )


def main() -> None:
    """Run LoopMap on prepared views and save the geometry next to them."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("views", type=Path, nargs="+", help="prepared views (.npz)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    backbone = LoopMapBackbone()
    for path in args.views:
        views = Views.load(path)
        geometry = backbone.predict(views)
        out = path.with_name(f"loopmap_{path.stem}.npz")
        geometry.save(out)
        log.info("%s: %d passes -> %s", views.scene_id, backbone.passes, out)


if __name__ == "__main__":
    main()
