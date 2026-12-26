"""Name finished segments by a linear probe on DINOv3 features of all their pixels.

SAM 3 names a mask from one view; a finished segment is seen by many. Its vector is the
mean over its pixels in all views of the DINOv3 ViT-L/16 token t_v of the pixel's patch
(Siméoni et al. 2025, arXiv:2508.10104; pooled as in LUDVIG, Marrie et al., ICCV 2025),

    f(o) = sum_v sum_{p in o_v} t_v(patch(p)) / |o|,

next to SAM 3's class as a one-hot. A multinomial logistic regression on the
standardized vector gives the name. It learns how a dataset uses its names, so it needs
labelled train scenes of that dataset (E136a, E136d, E145a); points never move between
things, only their names change. DINOv3's weights are under the DINOv3 License and are
fetched, not redistributed.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModel

from src.segmentation.base import Segmentation
from src.segmentation.surface_labels import STUFF

DINO = "facebook/dinov3-vitl16-pretrain-lvd1689m"
DINO_REVISION = "ea8dc2863c51be0a264bab82070e3e8836b02d51"
PATCH = 16
SIZE = (384, 512)  # every view is resized to 24 x 32 whole patches
Tokens = Callable[[np.ndarray], np.ndarray]  # (H, W, 3) uint8 -> (h, w, D), as `Dino`


def patch_pooled(
    tokens: np.ndarray, ids: np.ndarray, objects: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    """Per object, the sum of its pixels' patch tokens and its pixel count, one view."""
    h, w, d = tokens.shape
    rows, cols = ids.shape
    assert rows >= h and cols >= w, (ids.shape, tokens.shape)
    patch = (np.arange(rows)[:, None] * h // rows) * w + np.arange(cols)[
        None
    ] * w // cols
    index = {o: k for k, o in enumerate(objects)}
    inside = np.isin(ids, objects)
    which = np.array([index[o] for o in ids[inside].tolist()], np.int64)
    coverage = np.zeros((len(objects), h * w))
    np.add.at(coverage, (which, patch[inside]), 1)
    sums = coverage @ tokens.reshape(h * w, d).astype(np.float64)
    return sums, coverage.sum(1)


class Dino:
    """DINOv3 ViT-L/16's last-layer patch tokens of a whole view."""

    def __init__(self) -> None:
        """Load the pinned checkpoint in bf16 on the GPU."""
        assert torch.cuda.is_available(), "DINOv3 runs on a GPU"
        model = AutoModel.from_pretrained(
            DINO, revision=DINO_REVISION, dtype=torch.bfloat16
        )
        self.model = model.to("cuda").eval()
        processor = AutoImageProcessor.from_pretrained(DINO, revision=DINO_REVISION)
        self.mean = torch.tensor(processor.image_mean, device="cuda")[:, None, None]
        self.std = torch.tensor(processor.image_std, device="cuda")[:, None, None]
        self.skip = 1 + self.model.config.num_register_tokens
        self.seconds = 0.0

    @torch.inference_mode()
    def __call__(self, image: np.ndarray) -> np.ndarray:
        """(24, 32, 1024) float32 patch tokens of one (H, W, 3) uint8 view."""
        assert image.dtype == np.uint8, image.dtype
        start = time.perf_counter()
        x = torch.from_numpy(image).to("cuda").permute(2, 0, 1)[None].float() / 255
        x = torch.nn.functional.interpolate(
            x, SIZE, mode="bilinear", antialias=True, align_corners=False
        )
        x = ((x - self.mean) / self.std).to(torch.bfloat16)
        hidden = self.model(pixel_values=x).last_hidden_state[0, self.skip :]
        h, w = SIZE[0] // PATCH, SIZE[1] // PATCH
        assert hidden.shape[0] == h * w, hidden.shape
        tokens = hidden.float().reshape(h, w, -1).cpu().numpy()
        self.seconds += time.perf_counter() - start
        assert np.isfinite(tokens).all(), "non-finite tokens"
        return tokens


@dataclass(frozen=True)
class Probe:
    """A fitted multinomial logistic regression on standardized inputs."""

    classes: tuple[str, ...]
    mean: np.ndarray
    scale: np.ndarray
    weight: np.ndarray  # (dim, classes)
    bias: np.ndarray  # (classes,)


def predict(probe: Probe, x: np.ndarray) -> list[str]:
    """Each row's most probable class."""
    assert x.shape[1] == probe.weight.shape[0], (x.shape, probe.weight.shape)
    logits = ((x - probe.mean) / probe.scale) @ probe.weight + probe.bias
    return [probe.classes[k] for k in logits.argmax(1).tolist()]


def pooled(
    ids: np.ndarray, images: np.ndarray, dino: Tokens, segments: list[int]
) -> np.ndarray:
    """Average the tokens (K, D) of each segment's pixels over all views."""
    sums, counts = 0.0, 0.0
    for image, own in zip(images, ids, strict=True):
        s, c = patch_pooled(dino(image), own, segments)
        sums, counts = sums + s, counts + c
    assert (counts > 0).all(), "a segment without pixels"
    return sums / counts[:, None]


def relabelled(seg: Segmentation, names: dict[int, str]) -> Segmentation:
    """Give segments new names; those named alike floor, wall or ceiling become one."""
    assert names.keys() == seg.classes.keys(), "a segment without a new name"
    first: dict[str, int] = {}
    to = {
        i: first.setdefault(c, i) if c in STUFF else i for i, c in sorted(names.items())
    }
    ids = seg.instance_ids.copy()
    for old, new in to.items():
        if old != new:
            ids[seg.instance_ids == old] = new
    stay = sorted(set(to.values()))
    scores = {i: seg.scores[i] for i in stay} if seg.scores else {}
    return Segmentation(ids, {i: names[i] for i in stay}, scores)


@dataclass(frozen=True)
class Namer:
    """A probe with the reading of SAM 3's classes it was fit on."""

    probe: Probe
    vocabulary: tuple[str, ...]  # the classes of the one-hot, after `alias`
    alias: dict[str, str]  # a prompt's class -> its class in the vocabulary

    def __post_init__(self) -> None:
        """Check that the inputs add up."""
        width = self.probe.weight.shape[0]
        assert width > len(self.vocabulary), (width, len(self.vocabulary))
        assert set(self.alias.values()) <= set(self.vocabulary), "unknown alias"

    def save(self, path: Path) -> None:
        """Write to a .npz file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            vocabulary=np.array(self.vocabulary),
            alias=np.array(sorted(self.alias.items()), str).reshape(-1, 2),
            **vars(self.probe),
        )

    @classmethod
    def load(cls, path: Path) -> "Namer":
        """Read a namer written by `save`."""
        with np.load(path) as f:
            probe = Probe(
                tuple(f["classes"].tolist()),
                *(f[k] for k in ("mean", "scale", "weight", "bias")),
            )
            return cls(
                probe, tuple(f["vocabulary"].tolist()), dict(f["alias"].tolist())
            )

    def named(self, features: np.ndarray, current: list[str]) -> list[str]:
        """Names of segments from their vectors (K, D) and SAM 3's classes."""
        assert len(features) == len(current), (features.shape, len(current))
        read = [self.alias.get(c, c) for c in current]
        hot = np.array([[c == k for k in self.vocabulary] for c in read], float)
        return predict(self.probe, np.concatenate([features, hot], 1))

    def __call__(
        self, seg: Segmentation, images: np.ndarray, dino: Tokens
    ) -> Segmentation:
        """Rename the things; floor, wall and ceiling keep their names (E145a)."""
        assert images.shape == (*seg.instance_ids.shape, 3), images.shape
        things = sorted(i for i, c in seg.classes.items() if c not in STUFF)
        if not things:
            return seg
        features = pooled(seg.instance_ids, images, dino, things)
        names = self.named(features, [seg.classes[i] for i in things])
        return relabelled(seg, seg.classes | dict(zip(things, names, strict=True)))
