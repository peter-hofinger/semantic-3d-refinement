"""E102ae: RoMa v2 in one refinement pass, encoding every image once instead of per pair.

Upstream's `precise` setting runs 800 px and then 1280 px, and encodes both images anew
for every pair. Here every image is resized to one size and encoded once; only the cross
attention and the warp refiners run per pair. Matches go to
`runs/e102ae_rethink/matches/`, seconds per pair beside them.

`uv run python -m experiments.scripts.e102ae_matching <size> ... [val]`
"""

import sys
import time
from collections.abc import Callable
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F  # noqa: N812 - the usual name

from experiments.scripts.e102ae_joint_map import ResDBAConfig  # puts resdba on the path
from experiments.scripts.e102r_diagnostics import open_run
from experiments.scripts.e102t_snap_dev import RUN_S_DV, RUN_S_LM
from experiments.scripts.e102w_val_eval import RUN_VAL_DV, RUN_VAL_LM
from src.analysis.scene_eval import load_inputs
from src.refinement.cameras import Cameras as RepoCameras
from src.refinement.roma_matches import load_roma

from resdba.cameras import Cameras, covisibility  # isort: skip - needs the path above
from resdba.matches import (  # isort: skip
    DirectedWarp,
    Matches,
    grid_correspondences,
)

OUT = Path("runs/e102ae_rethink/matches")
RUNS = {"dev": (RUN_S_DV, RUN_S_LM), "val": (RUN_VAL_DV, RUN_VAL_LM)}


def remembered(encode: Callable, memo: dict) -> Callable:
    """Encode each image tensor once; hand out copies since RoMa edits its lists."""

    def wrapped(image: Tensor) -> list | dict:
        key = id(image)
        if key not in memo:
            memo[key] = encode(image)
        return memo[key].copy()

    return wrapped


def ranked_pairs(fractions: Tensor, neighbours: int, least: float = 0.10) -> list:
    """Unordered pairs among either view's `neighbours` most covisible, above `least`."""
    both = fractions.maximum(fractions.T).clone()
    both.fill_diagonal_(0)
    top = both.topk(min(neighbours, len(both) - 1), 1)
    keep = torch.zeros_like(both, dtype=torch.bool)
    keep.scatter_(1, top.indices, value=True)
    keep = (keep | keep.T) & (both >= least)
    return [tuple(p) for p in keep.triu(1).nonzero().tolist()]


@torch.inference_mode()
def match(
    model: torch.nn.Module, images: Tensor, pairs: list, size: int, cfg: ResDBAConfig
) -> Matches:
    """Match `pairs` of (V, H, W, 3) images in [0, 1], both ways, at `size` px."""
    height, width = images.shape[1:3]
    square = F.interpolate(
        images.permute(0, 3, 1, 2), (size, size), mode="bicubic", antialias=True
    ).split(1)
    encoders, memo = (model.f, model.refiner_features), ({}, {})
    model.bidirectional = True
    forwards = [remembered(e, m) for e, m in zip(encoders, memo, strict=True)]
    model.__dict__["_modules"].pop("f")
    model.__dict__["_modules"].pop("refiner_features")
    model.f, model.refiner_features = forwards
    parts = []
    for i, j in pairs:
        out = model(square[i], square[j])
        warps = []
        for way in ("AB", "BA"):
            raw = out[f"confidence_{way}"][0]
            overlap, precision = map_confidence(raw)
            warps.append(DirectedWarp(out[f"warp_{way}"][0], overlap, precision))
        for a, b, (fwd, back) in ((i, j, warps), (j, i, warps[::-1])):
            uv_i, uv_j, precision = grid_correspondences(
                fwd, back, (height, width), cfg
            )
            n = len(uv_i)
            parts.append(
                (
                    torch.full((n,), a),
                    torch.full((n,), b),
                    uv_i.cpu(),
                    uv_j.cpu(),
                    precision.cpu(),
                )
            )
    del model.f, model.refiner_features
    model.f, model.refiner_features = encoders
    return Matches(*(torch.cat(p) for p in zip(*parts, strict=True)))


def map_confidence(confidence: Tensor) -> tuple[Tensor, Tensor]:
    """Overlap (H, W) and pixel precision (H, W, 2, 2) of RoMa's raw head output."""
    from romav2.romav2 import _map_confidence  # noqa: PLC0415 - after load_roma sets the path

    overlap, precision = _map_confidence(confidence=confidence[None], threshold=None)
    return overlap[0, ..., 0], precision[0]


def main() -> None:
    """Match every covisible pair of the split at every size."""
    split = "val" if "val" in sys.argv else "dev"
    limit = 8 if split == "val" else 19
    sizes = [int(a) for a in sys.argv[1:] if a.isdigit()]
    OUT.mkdir(parents=True, exist_ok=True)
    model, cfg = load_roma(), ResDBAConfig()
    for backbone, run_dir in zip(("DV", "LM"), RUNS[split], strict=True):
        run = open_run(run_dir)[0]
        for name in run["splits"][split]["scenes"]:
            inputs = load_inputs(run["config"], name, torch.device("cuda"))
            scene = inputs.scene
            rig = RepoCameras.from_centres(scene.k, scene.rotation, scene.center)
            cameras = Cameras(scene.k.cuda().float(), rig.world_to_cam.cuda().float())
            fractions = covisibility(
                scene.depth.cuda().float(), cameras, cfg.covis_depth
            )
            pairs = ranked_pairs(fractions.cpu(), limit)
            images = torch.from_numpy(inputs.views.images).cuda().float() / 255
            for size in sizes:
                torch.cuda.synchronize()
                begin = time.perf_counter()
                found = match(model, images, pairs, size, cfg)
                seconds = time.perf_counter() - begin
                torch.save(
                    {
                        "matches": {
                            f: getattr(found, f) for f in Matches.__dataclass_fields__
                        },
                        "pairs": pairs,
                        "fractions": fractions.cpu(),
                        "seconds": seconds,
                    },
                    OUT / f"{backbone}_{name}_{size}.pt",
                )
                print(
                    f"{backbone} {name} {size} px: {len(pairs)} pairs, "
                    f"{len(found.view_i)} matches, {seconds:.1f} s, "
                    f"{seconds / len(pairs):.3f} s a pair",
                    flush=True,
                )


if __name__ == "__main__":
    main()
