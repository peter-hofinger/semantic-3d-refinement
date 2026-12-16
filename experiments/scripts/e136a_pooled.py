"""E136a: a linear probe names objects from image features pooled over all their views.

E134b/c: zero-shot SigLIP 2 names worse than SAM 3, gated or not. Here a classifier is
trained on our own objects instead. Each object o of the working labels (E134a) gets one
vector per feature, the area-weighted mean of image features over its pixels in all
views (the pooling of LUDVIG, Marrie et al., ICCV 2025, as in the DescripTok 3D demo):

- siglip: f(o) = sum_m |m| e_m / sum_m |m|, e_m the unit SigLIP 2 embedding of mask m's
  masked crop (E134b's checkpoint and crop), m over the object's SAM 3 masks.
- dino: f(o) = sum_v sum_{p in o_v} t_v(patch(p)) / |o|, t_v the last-layer DINOv3
  ViT-L/16 patch tokens of view v (Siméoni et al. 2025, arXiv:2508.10104; DINOv3
  License, weights fetched by id, not redistributed), each pixel taking its patch's token.

A multinomial logistic regression maps the standardized vector (with SAM 3's class as a
one-hot in the +sam arms) to the class of the object's main true object, the E134a
oracle's target. Each object is weighted by its pixel count, since mIoU counts points:

    min_{W, b}  sum_i w_i CE(W x_i + b, y_i) / sum_i w_i + lambda ||W||^2

Only the class changes; objects and pixels stay as E134a.

`uv run python -m experiments.scripts.e136a_pooled extract <folder> ...` caches each
scene's vectors in runs/e136a_features (a scene without SAM 3 masks has no objects and
is skipped); `... score --train=<f1,f2,...>
[--lambda=<l>] [--out=<dir>] <folder> ...` fits the probes on the train caches (lambda
chosen on every 5th train scene unless given) and scores E134a's arms plus the probes;
`... figure` draws runs/e136a_{dev,val}.
"""

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModel

from experiments.scripts import e134a_naming
from experiments.scripts.e130a_label_errors import SEGMENTS, STEM, mains
from experiments.scripts.e134b_siglip import BATCH, Siglip, crop
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.segmentation.base import NO_INSTANCE, Segmentation
from src.segmentation.sam3 import load_prompts

OUT = Path("runs/e136a_pooled")
CACHE = Path("runs/e136a_features")
DINO = "facebook/dinov3-vitl16-pretrain-lvd1689m"
DINO_REVISION = "ea8dc2863c51be0a264bab82070e3e8836b02d51"
PATCH = 16
SIZE = (384, 512)  # DV's 378 x 504 views resized to whole patches, 24 x 32
FEATURES = ("siglip", "dino")
LAMBDAS = (1e-4, 1e-3, 1e-2, 1e-1)  # fixed before the run
HELD_OUT = 5  # every 5th train scene chooses lambda
NONE = ""  # target of an object over no true object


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


def mask_pooled(
    embeddings: np.ndarray, areas: np.ndarray, owner: list[int]
) -> dict[int, np.ndarray]:
    """Each object's area-weighted mean of its masks' embeddings."""
    assert embeddings.shape[0] == len(owner) == len(areas), (embeddings.shape, owner)
    assert (areas > 0).all(), "empty mask"
    objects = np.array(owner)
    return {
        o: (areas[objects == o, None] * embeddings[objects == o]).sum(0)
        / areas[objects == o].sum()
        for o in np.unique(objects).tolist()
    }


@torch.inference_mode()
def embedded(siglip: Siglip, crops: list[np.ndarray]) -> np.ndarray:
    """(crops, dim) unit SigLIP 2 image embeddings, float32."""
    out = []
    for i in range(0, len(crops), BATCH):
        pixels = siglip.processor(images=crops[i : i + BATCH], return_tensors="pt")
        f = siglip.model.get_image_features(
            pixel_values=pixels.pixel_values.to("cuda", torch.bfloat16)
        ).pooler_output.float()
        out.append(torch.nn.functional.normalize(f, dim=-1).cpu().numpy())
    got = np.concatenate(out)
    assert np.isfinite(got).all(), "non-finite embeddings"
    return got


class Dino:
    """DINOv3 ViT-L/16's last-layer patch tokens of a whole view."""

    def __init__(self) -> None:
        """Load the pinned checkpoint in bf16 on the GPU."""
        assert torch.cuda.is_available(), "E136a extracts on a GPU"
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


def extract(folder: Path, siglip: Siglip, dino: Dino) -> dict[str, np.ndarray]:
    """One scene's objects with their pooled vectors, SAM 3 class, target and area."""
    views = Views.load(folder / f"{STEM}.npz")
    gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
    dv = Geometry.load(folder / f"dejaview_k16_{STEM}.npz")
    masks, final = e134a_naming.labelled(folder, dv, SEGMENTS)
    owner = e134a_naming.owners(masks.instance_ids, final.instance_ids)
    objects = sorted(final.classes)
    ids = final.instance_ids
    kept, areas, crops = [], [], []
    sums, counts = 0.0, 0.0
    for v in range(len(views)):
        for m in np.unique(masks.instance_ids[v]).tolist():
            if m in owner:
                inside = masks.instance_ids[v] == m
                kept.append(owner[m])
                areas.append(float(inside.sum()))
                crops.append(crop(views.images[v], inside, masked=True))
        s, c = patch_pooled(dino(views.images[v]), ids[v], objects)
        sums, counts = sums + s, counts + c
    pooled = mask_pooled(embedded(siglip, crops), np.array(areas), kept)
    assert set(pooled) == set(objects), "objects without a mask"
    assert (counts > 0).all(), "objects without pixels"
    main = mains(ids, gt.instance_ids, gt.depth > 0)
    target = [gt.classes.get(main.get(o, NO_INSTANCE), NONE) for o in objects]
    return {
        "objects": np.array(objects),
        "siglip": np.stack([pooled[o] for o in objects]).astype(np.float32),
        "dino": (sums / counts[:, None]).astype(np.float32),
        "current": np.array([final.classes[o] for o in objects]),
        "target": np.array(target),
        "area": counts,
    }


@dataclass(frozen=True)
class Probe:
    """A fitted multinomial logistic regression on standardized inputs."""

    classes: tuple[str, ...]
    mean: np.ndarray
    scale: np.ndarray
    weight: np.ndarray  # (dim, classes)
    bias: np.ndarray  # (classes,)


def fit(x: np.ndarray, y: list[str], w: np.ndarray, lam: float) -> Probe:
    """The area-weighted, L2-regularized multinomial logistic regression (module)."""
    assert x.ndim == 2, x.shape
    assert x.shape[0] == len(y) == len(w), (x.shape, len(y), w.shape)
    assert np.isfinite(x).all(), "non-finite inputs"
    assert (w > 0).all(), w.min()
    assert lam >= 0, lam
    classes = tuple(sorted(set(y)))
    mean = x.mean(0)
    sd = x.std(0)
    scale = np.where(sd > 0, sd, 1.0)
    z = torch.from_numpy((x - mean) / scale)
    target = torch.tensor([classes.index(c) for c in y])
    weight = torch.from_numpy(w / w.mean())
    matrix = torch.zeros(
        x.shape[1], len(classes), dtype=torch.float64, requires_grad=True
    )
    b = torch.zeros(len(classes), dtype=torch.float64, requires_grad=True)
    solver = torch.optim.LBFGS(
        [matrix, b], max_iter=500, tolerance_grad=1e-9, line_search_fn="strong_wolfe"
    )

    def loss() -> torch.Tensor:
        solver.zero_grad()
        ce = torch.nn.functional.cross_entropy(z @ matrix + b, target, reduction="none")
        out = (weight * ce).sum() / weight.sum() + lam * (matrix**2).sum()
        out.backward()
        return out

    solver.step(loss)
    probe = Probe(classes, mean, scale, matrix.detach().numpy(), b.detach().numpy())
    assert np.isfinite(probe.weight).all(), "non-finite weights"
    return probe


def predict(probe: Probe, x: np.ndarray) -> list[str]:
    """Each row's most probable class."""
    assert x.shape[1] == probe.weight.shape[0], (x.shape, probe.weight.shape)
    logits = ((x - probe.mean) / probe.scale) @ probe.weight + probe.bias
    return [probe.classes[k] for k in logits.argmax(1).tolist()]


def inputs(
    cache: dict[str, np.ndarray], feature: str, vocabulary: list[str] | None
) -> np.ndarray:
    """The objects' pooled vectors, with SAM 3's class one-hot if a vocabulary is given."""
    assert feature in FEATURES, feature
    x = cache[feature].astype(np.float64)
    if vocabulary is None:
        return x
    hot = np.array([[c == k for k in vocabulary] for c in cache["current"]], float)
    return np.concatenate([x, hot], 1)


def stacked(
    caches: list[dict[str, np.ndarray]], arm: str, vocabulary: list[str]
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """One arm's inputs, targets and areas over scenes, objects with a target only."""
    feature, _, sam = arm.partition("+")
    xs, ys, ws = [], [], []
    for c in caches:
        known = c["target"] != NONE
        xs.append(inputs(c, feature, vocabulary if sam else None)[known])
        ys += c["target"][known].tolist()
        ws.append(c["area"][known])
    return np.concatenate(xs), ys, np.concatenate(ws)


def accuracy(probe: Probe, x: np.ndarray, y: list[str], w: np.ndarray) -> float:
    """Area-weighted share of objects named as their target."""
    hit = np.array([a == b for a, b in zip(predict(probe, x), y, strict=True)])
    return float((w * hit).sum() / w.sum())


def chosen(
    caches: list[dict[str, np.ndarray]], arm: str, vocabulary: list[str]
) -> float:
    """The lambda with the best held-out accuracy, fitting on the other train scenes."""
    held = caches[::HELD_OUT]
    rest = [c for i, c in enumerate(caches) if i % HELD_OUT]
    assert held and rest, len(caches)
    train, test = stacked(rest, arm, vocabulary), stacked(held, arm, vocabulary)
    got = {lam: accuracy(fit(*train, lam), *test) for lam in LAMBDAS}
    print(arm, {k: round(v, 4) for k, v in got.items()}, flush=True)
    return max(got, key=got.__getitem__)


def load(folder: Path) -> dict[str, np.ndarray]:
    """One scene's cached vectors."""
    with np.load(CACHE / f"{folder.name}.npz") as f:
        return dict(f)


def main() -> None:
    """Extract the caches, or fit the probes and score E134a's arms plus theirs."""
    command, rest = sys.argv[1], sys.argv[2:]
    if command == "figure":
        e134a_naming.figure(
            "e136a",
            "E136a: object classes by a linear probe on pooled SigLIP 2 / DINOv3 "
            "features (+sam: with SAM 3's class), trained on 152 train scenes",
            Path("experiments/figures/e136a_pooled.jpg"),
            ("hypersim",),
        )
        return
    flags = dict(a[2:].split("=", 1) for a in rest if a.startswith("--"))
    scenes = [Path(a) for a in rest if not a.startswith("--")]
    if command == "extract":
        CACHE.mkdir(parents=True, exist_ok=True)
        siglip, dino = Siglip(), Dino()
        for folder in scenes:
            if (CACHE / f"{folder.name}.npz").exists():
                continue
            if not Segmentation.load(folder / SEGMENTS).classes:
                print(f"{folder.name}: SAM 3 found no masks, skipped", flush=True)
                continue
            start = time.perf_counter()
            np.savez_compressed(CACHE / folder.name, **extract(folder, siglip, dino))
            print(
                f"{folder.name}: {time.perf_counter() - start:.0f} s, DINOv3 "
                f"{dino.seconds:.0f} s in all",
                flush=True,
            )
        peak = torch.cuda.max_memory_allocated() / 1e9
        print(f"peak {peak:.1f} GB", flush=True)
        return
    assert command == "score", command
    given = [Path(p) for p in flags["train"].split(",")]
    cached = [p for p in given if (CACHE / f"{p.name}.npz").exists()]
    print(f"train: {len(cached)} of {len(given)} scenes cached", flush=True)
    train = [load(p) for p in cached]
    vocabulary = sorted(set(load_prompts([e134a_naming.NYU40_PROMPTS]).values()))
    arms = [f + s for f in FEATURES for s in ("", "+sam")]
    probes = {}
    for arm in arms:
        lam = (
            float(flags["lambda"])
            if "lambda" in flags
            else chosen(train, arm, vocabulary)
        )
        probes[arm] = fit(*stacked(train, arm, vocabulary), lam)
        print(f"{arm}: lambda {lam}, {len(probes[arm].classes)} classes", flush=True)

    def rename(
        views: Views,
        _masks: Segmentation,
        _owner: dict[int, int],
        current: dict[int, str],
        _prompts: dict[str, str],
    ) -> dict[str, dict[int, str]]:
        cache = load(Path(views.scene_id))
        objects = cache["objects"].tolist()
        assert set(objects) == set(current), "cache from other labels"
        assert [current[o] for o in objects] == cache["current"].tolist()
        out = {}
        for arm, probe in probes.items():
            feature, _, sam = arm.partition("+")
            x = inputs(cache, feature, vocabulary if sam else None)
            out[arm] = dict(zip(objects, predict(probe, x), strict=True))
        return out

    e134a_naming.run(scenes, Path(flags.get("out", OUT)), rename, "e136a")


if __name__ == "__main__":
    main()
