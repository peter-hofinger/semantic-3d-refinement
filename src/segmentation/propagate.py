"""Carry one view's object mask into the other views through the backbone's depth.

Every pixel p of a target view t is lifted with t's depth,
X = T_t^-1 (D_t(p) K_t^-1 p~), and projected into the source view s,
(u, z) = pi_s(X). The pixel shows the object if it lands inside the source mask M_s
and on the surface the source view sees there, |z - D_s(u)| <= tau D_s(u)
(`carry_mask`). A pixel that lands inside M_s at another
depth sees something in front of or behind the object (`conflict`): it lies on the
object's line of sight from s, so it is an occluder of the object in t or a surface
the object hides from s. Warping backwards, from every target pixel, gives a dense
mask that leaves out what t's depth shows to be in front, without the holes of
splatting the source pixels forwards. tau is the association's relative depth
tolerance (`Associator.depth_tolerance`, 0.05).

The carried mask can be handed to SAM 3's interactive model (`Sam3Tracker`, the
`facebook/sam3` checkpoint's SAM 2-style point / box decoder) to re-cut it on the
target image: positive points from its interior, optionally its box, optionally
negative points on the conflict pixels (`prompt_points`). The idea of using the
geometry to carry identity follows issue #106; the decoder is SAM 3's (Carion et al.,
2025), the prompt types SAM's (Kirillov et al., 2023).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from scipy import ndimage
from transformers import Sam3TrackerModel, Sam3TrackerProcessor

from src.device import best_device
from src.geometry import Geometry

CHECKPOINT = "facebook/sam3"


def carry_mask(
    mask: np.ndarray, source: int, geometry: Geometry, tolerance: float = 0.05
) -> tuple[np.ndarray, np.ndarray]:
    """Source view's mask (H, W) -> (carried, conflict) masks (N, H, W), every view."""
    num, height, width = geometry.depth.shape
    assert mask.shape == (height, width), (mask.shape, geometry.depth.shape)  # noqa: S101
    assert mask.dtype == np.bool_, mask.dtype  # noqa: S101
    assert 0 <= source < num, (source, num)  # noqa: S101
    assert np.isfinite(geometry.depth).all(), "depth must be finite"  # noqa: S101
    points = geometry.world_points().astype(np.float64)  # (N, H, W, 3)
    world_to_cam = np.linalg.inv(geometry.cam_to_world[source].astype(np.float64))
    cam = points @ world_to_cam[:3, :3].T + world_to_cam[:3, 3]
    z = cam[..., 2]
    k = geometry.intrinsics[source].astype(np.float64)
    safe = np.where(z > 0, z, 1.0)
    u = np.floor(k[0, 0] * cam[..., 0] / safe + k[0, 2])
    v = np.floor(k[1, 1] * cam[..., 1] / safe + k[1, 2])
    inside = (z > 0) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    ui = np.where(inside, u, 0).astype(np.int64)
    vi = np.where(inside, v, 0).astype(np.int64)
    seen = geometry.depth[source].astype(np.float64)[vi, ui]
    hits = inside & mask[vi, ui] & (seen > 0)
    consistent = np.abs(z - seen) <= tolerance * seen
    carried, conflict = hits & consistent, hits & ~consistent
    assert carried.shape == (num, height, width)  # noqa: S101
    return carried, conflict


def interior(mask: np.ndarray) -> np.ndarray:
    """Pixels of `mask` at least half its largest distance to the background."""
    dist = ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    return mask & (dist >= 0.5 * dist.max()) if mask.any() else mask


def prompt_points(
    pixels: np.ndarray, count: int, rng: np.random.Generator
) -> np.ndarray:
    """Up to `count` distinct (x, y) pixel centres drawn from a mask, seeded."""
    v, u = np.nonzero(pixels)
    take = rng.choice(len(u), size=min(count, len(u)), replace=False)
    out = np.stack([u[take] + 0.5, v[take] + 0.5], axis=-1).astype(np.float32)
    assert out.shape[1:] == (2,)  # noqa: S101
    return out


def box(mask: np.ndarray) -> np.ndarray:
    """Pixel box (x0, y0, x1, y1) around a non-empty mask, corners on pixel edges."""
    v, u = np.nonzero(mask)
    assert u.size, "empty mask has no box"  # noqa: S101
    return np.array([u.min(), v.min(), u.max() + 1, v.max() + 1], np.float32)


@dataclass(frozen=True)
class Prompt:
    """One object's prompt in one image: labelled points (1 in, 0 out), maybe a box."""

    points: np.ndarray  # (P, 2) float32 pixel (x, y)
    labels: np.ndarray  # (P,) int64
    box: np.ndarray | None = None  # (4,) float32 x0, y0, x1, y1


@dataclass
class Sam3Tracker:
    """SAM 3's interactive decoder: one image encoded once, any number of prompts."""

    checkpoint: str = CHECKPOINT
    batch: int = 32  # prompts per decoder pass
    _model: Any = field(default=None, init=False, repr=False)
    _processor: Any = field(default=None, init=False, repr=False)

    def _load(self) -> tuple[Any, Any]:
        if self._model is None:
            model = Sam3TrackerModel.from_pretrained(
                self.checkpoint, dtype=torch.bfloat16
            )
            self._model = model.to(best_device()).eval()
            self._processor = Sam3TrackerProcessor.from_pretrained(self.checkpoint)
        return self._model, self._processor

    @torch.no_grad()
    def segment(self, image: np.ndarray, prompts: list[Prompt]) -> np.ndarray:
        """Image (H, W, 3) uint8 and prompts -> masks (len(prompts), H, W) bool."""
        assert image.shape[2:] == (3,), image.shape  # noqa: S101
        assert image.dtype == np.uint8, image.dtype  # noqa: S101
        height, width = image.shape[:2]
        out = np.zeros((len(prompts), height, width), dtype=bool)
        if not prompts:
            return out
        model, processor = self._load()
        inputs = processor(images=image, return_tensors="pt").to(model.device)
        embeddings = model.get_image_embeddings(inputs["pixel_values"].to(model.dtype))
        sizes = inputs["original_sizes"]
        with_box = [p.box is not None for p in prompts]
        assert all(with_box) or not any(with_box), "boxes for all prompts or none"  # noqa: S101
        for start in range(0, len(prompts), self.batch):
            chunk = prompts[start : start + self.batch]
            encoded = processor(
                original_sizes=sizes,
                input_points=[[p.points.tolist() for p in chunk]],
                input_labels=[[p.labels.tolist() for p in chunk]],
                input_boxes=[[p.box.tolist() for p in chunk]] if with_box[0] else None,
                return_tensors="pt",
            ).to(model.device)
            result = model(
                image_embeddings=embeddings,
                input_points=encoded["input_points"].to(model.dtype),
                input_labels=encoded["input_labels"],
                input_boxes=(
                    encoded["input_boxes"].to(model.dtype) if with_box[0] else None
                ),
                multimask_output=False,
            )
            masks = processor.post_process_masks(result.pred_masks.float().cpu(), sizes)
            out[start : start + len(chunk)] = masks[0][:, 0].numpy().astype(bool)
        return out
