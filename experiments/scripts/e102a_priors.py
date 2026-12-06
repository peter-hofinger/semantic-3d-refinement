"""E102a: the two predicted priors of the photometric bundle adjustment, cached per scene.

DepthPro (Bochkovskii et al. 2024, `apple/DepthPro-hf`, bf16) gives a monocular depth
per view; the adjustment only reads its local log-depth differences, so it is neither
aligned to Déjà View nor to metres. SAM 2.1 (`facebook/sam2.1-hiera-small`, fp32,
automatic mask generation, 64 points per batch) gives each view an instance map: masks
sorted by area, largest first, painted in that order so smaller masks overwrite larger
ones; masks under 16 px are skipped; ids are 1, 2, ..., and 0 is no mask. Both follow
the protocol of issue #102 (autoresearch `prepare.py`) step for step.

  uv run python -m experiments.scripts.e102a_priors data/processed/hypersim/<scene> ...

writes `depthpro_<views>.npz` (`depth`, (V, H, W) float16, bilinearly resized to the
view) and `sam2_<views>.npz` (`instance_ids`, (V, H, W) int32) next to the views.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from PIL import Image
from transformers import (
    AutoImageProcessor,
    AutoModelForDepthEstimation,
    Pipeline,
    pipeline,
)

DEPTHPRO = "apple/DepthPro-hf"
SAM2 = "facebook/sam2.1-hiera-small"
MIN_MASK_PX = 16


def depthpro_depth(
    images: np.ndarray,
    processor: AutoImageProcessor,
    model: AutoModelForDepthEstimation,
) -> np.ndarray:
    """Return DepthPro's depth (V, H, W) float16 of uint8 images (V, H, W, 3)."""
    out = []
    height, width = images.shape[1:3]
    with torch.no_grad():
        for image in images:
            inputs = processor(images=Image.fromarray(image), return_tensors="pt")
            inputs = inputs.to("cuda")
            inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
            depth = model(**inputs).predicted_depth
            while depth.ndim < 4:
                depth = depth.unsqueeze(0)
            depth = F.interpolate(
                depth.float(),
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            )[0, 0]
            assert torch.isfinite(depth).all(), "DepthPro returned a non-finite depth"
            out.append(depth.cpu().to(torch.float16).numpy())
    return np.stack(out)


def sam2_instances(images: np.ndarray, generator: Pipeline) -> np.ndarray:
    """Return SAM 2.1's instance maps (V, H, W) int32: big masks first, small on top."""
    out = np.zeros(images.shape[:3], np.int32)
    for view, image in enumerate(images):
        masks = generator(Image.fromarray(image), points_per_batch=64)["masks"]
        masks = [np.asarray(m, dtype=bool) for m in masks]
        order = sorted(range(len(masks)), key=lambda i: (-int(masks[i].sum()), i))
        for new_id, i in enumerate(order, 1):
            if masks[i].sum() >= MIN_MASK_PX:
                out[view][masks[i]] = new_id
    return out


def main() -> None:
    """Cache both priors for every scene folder given."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenes", type=Path, nargs="+", help="scene folders")
    parser.add_argument("--views", default="views_n20_uniform_504")
    args = parser.parse_args()
    images = {
        s: np.load(s / f"{args.views}.npz")["images"].astype(np.uint8)
        for s in args.scenes
    }
    processor = AutoImageProcessor.from_pretrained(DEPTHPRO)
    model = AutoModelForDepthEstimation.from_pretrained(
        DEPTHPRO, torch_dtype=torch.bfloat16
    )
    model = model.to("cuda").eval()
    for scene, views in images.items():
        t0 = time.perf_counter()
        depth = depthpro_depth(views, processor, model)
        np.savez_compressed(scene / f"depthpro_{args.views}.npz", depth=depth)
        print(f"{scene.name}: DepthPro {time.perf_counter() - t0:.1f} s")
    del model, processor
    torch.cuda.empty_cache()
    generator = pipeline("mask-generation", model=SAM2, device=0, dtype=torch.float32)
    for scene, views in images.items():
        t0 = time.perf_counter()
        ids = sam2_instances(views, generator)
        np.savez_compressed(scene / f"sam2_{args.views}.npz", instance_ids=ids)
        print(f"{scene.name}: SAM 2.1 {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
