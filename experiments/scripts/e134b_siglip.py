"""E134b: SigLIP 2 names each object from its crops in all views.

E134a: true names would add 0.27 pooled mIoU on ScanNet++ val, and no vote over SAM 3's
own mask classes moves it, so the masks' classes are wrong themselves. Here an image-text
model looks at each SAM 3 mask inside an object, and the object takes the class with the
most probability over its masks, weighted by their area:

    c(o) = argmax_c sum_{m in o} |m| p_m(c),
    p_m(c) = sum_{k of class c} softmax_k(s cos(f(crop_m), g("a photo of a {k}.")) + b)

with f, g SigLIP 2's image and text towers (Tschannen et al. 2025, "SigLIP 2"; so400m,
patch 16, 384 px, Apache-2.0, revision pinned) and k over the prompts SAM 3 was given
(ScanNet++ top100, Hypersim NYU40), so the classifier names into SAM 3's vocabulary and
the benchmark map treats both alike. The softmax over a closed list ignores SigLIP's
bias b; its scale s sets how sharp each mask's vote is.

Arms, added to E134a's current and oracle (same objects, only their class changes):
- crop: a square around the mask's box, side 1.5x its longer side and at least 32 px,
  grey outside the image, context kept.
- masked: the same crop, every pixel outside the mask grey.

`uv run python -m experiments.scripts.e134b_siglip [--figure] [--out=<dir>] <folder> ...`
(--figure: draw `runs/e134b_{dev,val}` into one figure)
"""

import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoProcessor

from experiments.scripts import e134a_naming
from src.loaders import Views
from src.segmentation.base import Segmentation

OUT = Path("runs/e134b_siglip")
CHECKPOINT = "google/siglip2-so400m-patch16-384"
REVISION = "dd658faac399427308559e2c3ac1e99cbe43845d"
TEMPLATE = "a photo of a {}."
MARGIN = 1.5  # crop side over the mask box's longer side
SMALLEST = 32  # px, crop side for tiny masks
GREY = 128
BATCH = 64
ARMS = ("crop", "masked")
# crops (S, S, 3) uint8, prompt -> class: (crops, prompts) probabilities, rows sum to 1
Classifier = Callable[[list[np.ndarray], dict[str, str]], np.ndarray]


def crop(image: np.ndarray, mask: np.ndarray, *, masked: bool) -> np.ndarray:
    """The square around the mask's box (see module), grey outside the image."""
    assert image.ndim == 3, image.shape
    assert image.dtype == np.uint8, image.dtype
    assert mask.shape == image.shape[:2], (mask.shape, image.shape)
    assert mask.any(), "empty mask"
    rows, cols = np.nonzero(mask)
    side = max(SMALLEST, round(MARGIN * max(np.ptp(rows) + 1, np.ptp(cols) + 1)))
    r0 = (rows.min() + rows.max() + 1 - side) // 2
    c0 = (cols.min() + cols.max() + 1 - side) // 2
    if masked:
        image = np.where(mask[..., None], image, np.uint8(GREY))
    padded = np.pad(image, ((side, side), (side, side), (0, 0)), constant_values=GREY)
    out = padded[r0 + side : r0 + 2 * side, c0 + side : c0 + 2 * side]
    assert out.shape == (side, side, 3), out.shape
    return out


def shares(
    probabilities: np.ndarray,
    areas: np.ndarray,
    owner: list[int],
    prompts: dict[str, str],
) -> dict[int, dict[str, float]]:
    """Each object's area-weighted class probability over its masks; sums to 1."""
    assert probabilities.shape == (len(owner), len(prompts)), probabilities.shape
    assert areas.shape == (len(owner),), areas.shape
    assert (areas > 0).all(), "empty mask"
    assert np.allclose(probabilities.sum(1), 1, atol=1e-3), "rows are not distributions"
    classes = sorted(set(prompts.values()))
    member = np.array([[prompts[k] == c for c in classes] for k in prompts], float)
    per_class = probabilities @ member
    objects = np.array(owner)
    out = {}
    for o in np.unique(objects).tolist():
        mass = (areas[objects == o, None] * per_class[objects == o]).sum(0)
        out[o] = dict(zip(classes, (mass / mass.sum()).tolist(), strict=True))
    return out


def vote(
    probabilities: np.ndarray,
    areas: np.ndarray,
    owner: list[int],
    prompts: dict[str, str],
) -> dict[int, str]:
    """Each object's class with the largest area-weighted probability of its masks."""
    return {
        o: max(s, key=s.__getitem__)
        for o, s in shares(probabilities, areas, owner, prompts).items()
    }


def classified(
    views: Views,
    masks: Segmentation,
    owner: dict[int, int],
    prompts: dict[str, str],
    classify: Classifier,
    arms: tuple[str, ...] = ARMS,
) -> dict[str, dict[int, dict[str, float]]]:
    """Each object's class shares from the crops of its masks, per arm; view by view."""
    assert set(arms) <= set(ARMS), arms
    ids = masks.instance_ids
    assert ids.shape == views.images.shape[:3], (ids.shape, views.images.shape)
    kept, areas = [], []
    probabilities: dict[str, list[np.ndarray]] = {a: [] for a in arms}
    for v in range(len(views)):
        inside = [m for m in np.unique(ids[v]).tolist() if m in owner]
        if not inside:
            continue
        for m in inside:
            kept.append(owner[m])
            areas.append(int((ids[v] == m).sum()))
        for a in arms:
            crops = [
                crop(views.images[v], ids[v] == m, masked=a == "masked") for m in inside
            ]
            probabilities[a].append(classify(crops, prompts))
    area = np.array(areas, float)
    return {
        a: shares(np.concatenate(probabilities[a]), area, kept, prompts) for a in arms
    }


def named(
    views: Views,
    masks: Segmentation,
    owner: dict[int, int],
    prompts: dict[str, str],
    classify: Classifier,
) -> dict[str, dict[int, str]]:
    """Each object's class from the crops of its masks, per arm (E134b's arms)."""
    return {
        a: {o: max(s, key=s.__getitem__) for o, s in got.items()}
        for a, got in classified(views, masks, owner, prompts, classify).items()
    }


class Siglip:
    """SigLIP 2's prompt probabilities for crops; text features cached per prompt list."""

    def __init__(self) -> None:
        """Load the pinned checkpoint in bf16 on the GPU."""
        assert torch.cuda.is_available(), "E134b runs on a GPU"
        self.model = AutoModel.from_pretrained(
            CHECKPOINT, revision=REVISION, dtype=torch.bfloat16
        )
        self.model = self.model.to("cuda").eval()
        self.processor = AutoProcessor.from_pretrained(CHECKPOINT, revision=REVISION)
        self.texts: dict[tuple[str, ...], torch.Tensor] = {}
        self.seconds = 0.0

    @torch.inference_mode()
    def text(self, prompts: tuple[str, ...]) -> torch.Tensor:
        """Unit text features of the prompts, (prompts, dim) float32."""
        if prompts not in self.texts:
            tokens = self.processor(
                text=[TEMPLATE.format(k) for k in prompts],
                padding="max_length",
                max_length=64,
                return_tensors="pt",
            ).to("cuda")
            g = self.model.get_text_features(**tokens).pooler_output.float()
            self.texts[prompts] = torch.nn.functional.normalize(g, dim=-1)
        return self.texts[prompts]

    @torch.inference_mode()
    def __call__(self, crops: list[np.ndarray], prompts: dict[str, str]) -> np.ndarray:
        """(crops, prompts) softmax of SigLIP's scaled cosine, in the prompts' order."""
        start = time.perf_counter()
        g = self.text(tuple(prompts))
        scale = self.model.logit_scale.exp().float()
        out = []
        for i in range(0, len(crops), BATCH):
            pixels = self.processor(images=crops[i : i + BATCH], return_tensors="pt")
            f = self.model.get_image_features(
                pixel_values=pixels.pixel_values.to("cuda", torch.bfloat16)
            ).pooler_output.float()
            logits = scale * torch.nn.functional.normalize(f, dim=-1) @ g.T
            out.append(logits.softmax(-1).cpu().numpy())
        self.seconds += time.perf_counter() - start
        probabilities = np.concatenate(out) if out else np.zeros((0, len(prompts)))
        assert np.isfinite(probabilities).all(), "non-finite probabilities"
        return probabilities


def main() -> None:
    """Run E134a's arms plus SigLIP 2's on the given scenes, or draw the figure."""
    if "--figure" in sys.argv:
        e134a_naming.figure(
            "e134b",
            "E134b: object classes by SigLIP 2 on each mask's crop (crop: with "
            "context, masked: grey outside the mask) and by the truth (oracle)",
            Path("experiments/figures/e134b_siglip.jpg"),
        )
        return
    flags = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--out="))
    scenes = [Path(a) for a in sys.argv[1:] if not a.startswith("--")]
    siglip = Siglip()

    def rename(
        views: Views,
        masks: Segmentation,
        owner: dict[int, int],
        _current: dict[int, str],
        prompts: dict[str, str],
    ) -> dict[str, dict[int, str]]:
        before = siglip.seconds
        out = named(views, masks, owner, prompts, siglip)
        print(f"{views.scene_id}: SigLIP {siglip.seconds - before:.1f} s", flush=True)
        return out

    e134a_naming.run(scenes, Path(flags.get("out", OUT)), rename, "e134b")
    peak = torch.cuda.max_memory_allocated() / 1e9
    print(f"SigLIP {siglip.seconds:.0f} s in all, peak {peak:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
