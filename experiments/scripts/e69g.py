"""E69g (issue #69): the chain coarse (E69f) -> fine (E69e), one post-hoc generator.

The coarse stage's U-Net predicts the voxels that hold surface (logit > its threshold);
the fine stage places points in the children of exactly those voxels (child logit > its
threshold, at least `min_per_parent` per voxel). Nothing sees the ground truth at test
time; the oracle chain (fine stage on the GT's voxels) is its upper bound.

`calibrate <cfg> <split>`  sweeps both thresholds and `min_per_parent` on a split (dev):
                           mean Chamfer (cm) against the 20 views' full-size GT
`clouds <cfg> <split>`     writes the chain's (named after the coarse rung) and the oracle
                           chain's clouds per scene (`cloud_eval`'s `cloud` files) at the
                           calibrated setting
`confidence <cfg> <split>` writes Deja View's pixels cut to the top fraction `keep` by
                           its confidence (E57c's "confidence only"), the baseline a
                           post-hoc cut needs no training for
"""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from experiments.scripts import e69e, e69f
from src.refinement.voxel_children import (
    CHILDREN,
    ChildScene,
    batch_of,
    build_scene,
    chamfer_cm,
    child_keys,
    points_of,
    to_device,
    window_batches,
)
from src.refinement.voxel_parents import dense_inputs

DEVICE = e69e.DEVICE


def load_models(cfg: dict) -> tuple:
    """Load the trained fine and coarse stages and both stages' configs."""
    fine_cfg = yaml.safe_load(Path(cfg["fine_cfg"]).read_text())
    fine_cfg |= fine_cfg["rungs"][cfg["fine_rung"]]
    fine = e69e.build_model(fine_cfg, 0.5)
    out = Path(cfg.get("fine_dir") or fine_cfg["output_dir"]) / cfg["fine_rung"]
    fine.load_state_dict(torch.load(out / "best_model.pt", map_location=DEVICE))
    coarse_cfg = yaml.safe_load(Path(cfg["coarse_cfg"]).read_text())
    coarse_cfg |= coarse_cfg["rungs"][cfg["coarse_rung"]]
    coarse = e69f.build_model(coarse_cfg, 0.5)
    out = Path(coarse_cfg["output_dir"]) / cfg["coarse_rung"]
    coarse.load_state_dict(torch.load(out / "best_model.pt", map_location=DEVICE))
    return fine.eval(), coarse.eval(), fine_cfg, coarse_cfg


@torch.no_grad()
def coarse_logits(coarse: torch.nn.Module, coarse_cfg: dict, name: str) -> np.ndarray:
    """Return the coarse stage's logit (X Y Z,) of every voxel of a scene's grid."""
    s = e69f.load(coarse_cfg, name)
    with torch.autocast("cuda", torch.bfloat16, enabled=DEVICE.type == "cuda"):
        return coarse(dense_inputs(s, DEVICE)).reshape(-1).float().cpu().numpy()


@torch.no_grad()
def children(fine: torch.nn.Module, scene: ChildScene, budget: int) -> tuple:
    """Logits (G, 64), points (G * 64, 3, Deja View's frame) of every child."""
    s = to_device(scene, DEVICE)
    logits, points = [], []
    for sel in window_batches(s, budget):
        b = batch_of(s, sel.to(DEVICE))
        logit, local = fine(s, b)
        logits.append(logit.float())
        keys = child_keys(s, b.parent).reshape(-1)
        points.append(points_of(s, keys, local.reshape(-1, 3)))
    return torch.cat(logits), torch.cat(points)


def select(
    logit: torch.Tensor, points: torch.Tensor, threshold: float, mpp: int
) -> torch.Tensor:
    """Points of the children above threshold, at least `mpp` per parent."""
    keep = logit > threshold
    if mpp > 0:
        top = logit.topk(mpp, dim=1).indices
        keep = keep.scatter(1, top, value=True)
    return points[keep.reshape(-1)]


def chain_scene(
    arrays: dict, logit: np.ndarray, threshold: float, resolution: int
) -> ChildScene:
    """Build the fine stage's scene on the voxels whose coarse logit exceeds threshold."""
    parents = np.flatnonzero(logit > threshold)
    return build_scene(**arrays, resolution=resolution, parents=parents)


def calibrate(cfg: dict, names: list[str]) -> None:
    """Mean Chamfer (cm) of every setting over the scenes; print the table and best."""
    fine, coarse, fine_cfg, coarse_cfg = load_models(cfg)
    rng = np.random.default_rng(0)
    table: dict[tuple, list[float]] = {}
    for name in names:
        arrays = e69e.scene_arrays(fine_cfg, name)
        gt = arrays["gt"][rng.permutation(len(arrays["gt"]))[: cfg["gt_sample"]]]
        logit = coarse_logits(coarse, coarse_cfg, name)
        for ct in cfg["coarse_thresholds"]:
            scene = chain_scene(arrays, logit, ct, fine_cfg["resolution"])
            scale = e69e.scale_of(scene)
            logits, points = children(fine, scene, cfg["budget"])
            for ft, mpp in itertools.product(
                cfg["fine_thresholds"], cfg["min_per_parent"]
            ):
                cloud = select(logits, points, ft, mpp).cpu().numpy()
                r = chamfer_cm(cloud, gt, scale)
                table.setdefault((ct, ft, mpp), []).append(r["chamfer_cm"])
                print(
                    json.dumps(
                        {"scene": name, "coarse": ct, "fine": ft, "mpp": mpp}
                        | r
                        | {"points": len(cloud)}
                    ),
                    flush=True,
                )
    means = {k: float(np.mean(v)) for k, v in table.items()}
    for k, v in sorted(means.items(), key=lambda kv: kv[1]):
        print(f"coarse {k[0]} fine {k[1]} mpp {k[2]}: {v:.3f} cm")
    print("best", min(means, key=means.get))


def clouds(cfg: dict, names: list[str]) -> None:
    """Write the chain's and the oracle chain's clouds at the calibrated setting."""
    fine, coarse, fine_cfg, coarse_cfg = load_models(cfg)
    ct, ft, mpp = cfg["coarse_threshold"], cfg["fine_threshold"], cfg["mpp"]
    for name in names:
        arrays = e69e.scene_arrays(fine_cfg, name)
        logit = coarse_logits(coarse, coarse_cfg, name)
        scenes = {
            f"chain-{cfg['coarse_rung']}": chain_scene(
                arrays, logit, ct, fine_cfg["resolution"]
            ),
            "oracle": build_scene(**arrays, resolution=fine_cfg["resolution"]),
        }
        row = {"scene": name}
        for tag, scene in scenes.items():
            logits, points = children(fine, scene, cfg["budget"])
            cloud = select(logits, points, ft, mpp).cpu().numpy()
            np.savez(
                Path(fine_cfg["root"])
                / name
                / f"e69g-{tag}_{fine_cfg['views']}_cloud.npz",
                points=cloud.astype(np.float32),
            )
            row[tag] = {"parents": len(scene.parents), "points": len(cloud)}
            row[tag]["children_max"] = CHILDREN * len(scene.parents)
        print(json.dumps(row), flush=True)


def confidence(cfg: dict, names: list[str]) -> None:
    """Write Deja View's pixels above its confidence quantile 1 - keep, per scene."""
    fine_cfg = yaml.safe_load(Path(cfg["fine_cfg"]).read_text())
    q = cfg["keep"]
    for name in names:
        arrays = e69e.scene_arrays(fine_cfg, name)
        log_conf = arrays["log_conf"]
        kept = arrays["points"][log_conf >= np.quantile(log_conf, 1 - q)]
        np.savez(
            Path(fine_cfg["root"])
            / name
            / f"dv-confidence-q{q}_{fine_cfg['views']}_cloud.npz",
            points=kept.astype(np.float32),
        )
        print(json.dumps({"scene": name, "points": len(kept)}), flush=True)


def main() -> None:
    """Dispatch a command; see the module docstring."""
    command, cfg_path, *rest = sys.argv[1:]
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    args = [a for a in rest if "=" not in a]
    cfg |= {
        k: yaml.safe_load(v) for k, v in (a.split("=", 1) for a in rest if "=" in a)
    }
    names = e69e.scenes_of(cfg | {"split_file": "configs/hypersim.yaml"}, args)
    if command == "calibrate":
        calibrate(cfg, names)
    elif command == "clouds":
        clouds(cfg, names)
    elif command == "confidence":
        confidence(cfg, names)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
