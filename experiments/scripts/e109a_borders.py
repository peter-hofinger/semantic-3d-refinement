"""E109a: tighten SAM 3's mask borders with the other views (issue #109).

Labels: E83b's best, SAM 3 with the fallback catch-all prompts, linked, merged (0.3) and
absorbed (0.5:0.1 into things). Arms: those labels as they are; `vote r:m`, border pixels
within r px relabelled by the other views (`src/segmentation/borders.py`, at least m
views agreeing, 4 neighbour views as the refiner matches them); and E59a's oracle that
leaves 2 px around every GT or predicted border out of the score (what sharp borders
could give at most). Scores: `label_metrics` at the GT pixels as the evaluation does,
and a boundary F-score: a predicted border pixel counts if a GT border lies within
`TOL` px, a GT border pixel if a predicted one does (borders of GT-labelled pixels only).

uv run python experiments/scripts/e109a_borders.py --splits dev
uv run python experiments/scripts/e109a_borders.py --splits val --arms 2:2
"""

import argparse
import time
from pathlib import Path

import numpy as np
import yaml
from scipy.ndimage import maximum_filter

import experiments.scripts.e59a_pq_loss as e59
from src.analysis.filters import pixel_footprint
from src.analysis.scene_eval import git_hash
from src.evaluation.labeled import BACKGROUND, NONE
from src.loaders.hypersim.config import load_config
from src.refinement.multiview import find_matches, scene_from_geometry
from src.segmentation.associate import absorb_parts, merge_touching
from src.segmentation.base import Segmentation
from src.segmentation.borders import border_band, vote_borders

SEGMENTATION = "sam3image-nyu40+fb-catchall-t0.3"
MERGE, ABSORB = 0.3, (0.5, 0.1)  # E83b
NEIGHBORS = 4  # configs/refine.yaml
TOL = 2  # px, boundary F-score tolerance
GRID = [f"{r}:{m}" for r in (0, 1, 2, 3) for m in (1, 2, 3)]
RESULTS = Path("experiments/results")


def boundary_f(gt_full: np.ndarray, pred_full: np.ndarray, valid: np.ndarray) -> dict:
    """Boundary precision, recall and F within TOL px, over the GT-labelled pixels."""
    gt_edge = border_band(gt_full, 0) & valid
    pred_edge = border_band(np.where(valid, pred_full, NONE), 0) & valid
    near_gt = maximum_filter(gt_edge, size=(1, 2 * TOL + 1, 2 * TOL + 1))
    near_pred = maximum_filter(pred_edge, size=(1, 2 * TOL + 1, 2 * TOL + 1))
    p = (pred_edge & near_gt).sum() / max(pred_edge.sum(), 1)
    r = (gt_edge & near_pred).sum() / max(gt_edge.sum(), 1)
    return {"bp": float(p), "br": float(r), "bf": float(2 * p * r / max(p + r, 1e-12))}


def run_scene(name: str, arms: list[str]) -> dict:
    """Scores of every arm on one scene."""
    _, truth, _, linked, geometry = e59.scene_inputs(name)
    side = e59.MERGE_SIDE * pixel_footprint(geometry.depth, geometry.intrinsics)
    things = {c for c in e59.EVALUATED if c not in BACKGROUND}
    best = absorb_parts(
        merge_touching(linked, geometry, side, MERGE), geometry, side, ABSORB, things
    )
    gt_seg, _ = e59.segments(truth.instance, truth.classes, e59.EVALUATED)
    gt_full = np.full(truth.pixels.shape, NONE, dtype=np.int64)
    gt_full[truth.pixels] = gt_seg
    scene = scene_from_geometry(geometry)
    scale = scene.depth.median()
    matches = find_matches(scene, scale / scene.depth, scale, NEIGHBORS)
    out = {}
    labels = {"labels": (best, 0.0)}
    for arm in arms:
        r, m = map(int, arm.split(":"))
        t0 = time.perf_counter()
        ids = vote_borders(best.instance_ids, scene, matches, r, m)
        labels[f"vote {arm}"] = (
            Segmentation(ids.astype(np.int32), best.classes, best.scores),
            time.perf_counter() - t0,
        )
    for key, (seg, seconds) in labels.items():
        pred_full = np.where(seg.instance_ids >= 0, seg.instance_ids, NONE)
        out[key] = e59.scores(truth, seg) | boundary_f(gt_full, pred_full, truth.pixels)
        out[key] |= {
            "changed_pct": float(100 * (seg.instance_ids != best.instance_ids).mean()),
            "seconds": seconds,
        }
    void = e59.band(
        gt_full, np.where(best.instance_ids >= 0, best.instance_ids, NONE), 2
    )
    out["oracle: 2 px borders void"] = e59.scores(truth, best, ~void[truth.pixels])
    return out


def table(results: dict) -> str:
    """Mean over scenes per split and arm."""
    lines = []
    for split, scenes in results.items():
        header = "| arm | PQ | AP | mIoU | boundary P / R / F | changed % |"
        lines += [f"{split} ({len(scenes)} scenes), mean", header, "|---" * 6 + "|"]
        for arm in next(iter(scenes.values())):
            rows = [s[arm] for s in scenes.values()]
            mean = {k: np.mean([r[k] for r in rows]) for k in rows[0]}
            border = (
                f"{mean['bp']:.3f} / {mean['br']:.3f} / {mean['bf']:.3f}"
                if "bf" in mean else "-"
            )  # fmt: skip
            changed = f"{mean['changed_pct']:.2f}" if "changed_pct" in mean else "-"
            lines.append(f"| {arm} | {mean['pq']:.3f} | {mean['ap']:.3f} | "
                         f"{mean['miou']:.3f} | {border} | {changed} |")  # fmt: skip
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    """Score the arms on the splits and write the tables."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", nargs="+", default=["dev"])
    parser.add_argument(
        "--arms", nargs="+", default=GRID, help="r:m, see the docstring"
    )
    args = parser.parse_args()
    e59.SEGMENTATION[0] = SEGMENTATION
    e59.UNPROMPTED.clear()  # the fallback prompts ask for the catch-alls
    config = load_config(Path("configs/hypersim.yaml"))
    results = {}
    for split in args.splits:
        results[split] = {}
        for s, c in config.scenes([split]).items():
            name = f"{s}_{c}"
            t0 = time.perf_counter()
            results[split][name] = run_scene(name, args.arms)
            print(f"{split} {name}: {time.perf_counter() - t0:.0f} s", flush=True)
    arms = "" if args.arms == GRID else "_" + "_".join(args.arms).replace(":", "-")
    tag = "_".join(args.splits) + arms
    RESULTS.mkdir(parents=True, exist_ok=True)
    text = f"E109a (issue #109), git {git_hash()}\n\n{table(results)}"
    (RESULTS / f"e109a_{tag}.txt").write_text(text)
    (RESULTS / f"e109a_{tag}.yaml").write_text(yaml.safe_dump(results))
    print(text)


if __name__ == "__main__":
    main()
