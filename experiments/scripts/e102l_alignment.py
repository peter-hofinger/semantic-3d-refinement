"""E102l diagnostic, not the evaluation: does the alignment set LoopMap's val mean.

The evaluation fits one Umeyama Sim(3) on all pixel pairs, so a region predicted far
from the GT (a window, a mirror) drags the whole cloud. Here each val scene's Déjà View
and LoopMap clouds are scored twice: with that fit, and with a trimmed fit (10 rounds,
each refitting on the 80 % of pairs with the smallest residual). Accuracy and
completeness are measured on 400 000 pixels drawn once per scene (seed 0).

  uv run python -m experiments.scripts.e102l_alignment
"""

from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from src.evaluation.labeled import ground_truth_cloud, umeyama
from src.geometry import Geometry
from src.loaders.ground_truth import GroundTruth
from src.loaders.views import Views
from src.refinement.multiview import points_from_rays, scene_from_geometry

ROOT = Path("data/processed/hypersim_val")
VIEWS = "views_n20_uniform_504"


def chamfer(pred: np.ndarray, truth: np.ndarray, keep: float) -> float:
    """Chamfer in cm after a Sim(3) fitted on the `keep` share of closest pairs."""
    used = np.ones(len(pred), dtype=bool)
    for _ in range(1 if keep == 1 else 10):
        s, rotation, t = umeyama(pred[used], truth[used])
        aligned = s * pred @ rotation.T + t
        residual = np.linalg.norm(aligned - truth, axis=1)
        used = residual <= np.quantile(residual, keep)
    accuracy = cKDTree(truth).query(aligned, workers=-1)[0].mean()
    completeness = cKDTree(aligned).query(truth, workers=-1)[0].mean()
    return 50 * float(accuracy + completeness)


def main() -> None:
    """Print each scene's four Chamfer values and their means."""
    rows = []
    print("scene | DV | LoopMap | DV trimmed | LoopMap trimmed")
    for folder in sorted(ROOT.iterdir()):
        gt = GroundTruth.load(folder / f"gt_{VIEWS}.npz")
        views = Views.load(folder / f"{VIEWS}.npz")
        truth = ground_truth_cloud(
            gt.depth, gt.instance_ids, gt.classes, views.intrinsics, views.cam_to_world
        )
        values = {}
        for name in ("dejaview_k16", "loopmap"):
            geometry = Geometry.load(folder / f"{name}_{VIEWS}.npz")
            scene = scene_from_geometry(geometry)
            points = points_from_rays(scene.depth, scene.rays).numpy()
            picked = np.random.default_rng(0).choice(
                len(truth.points), 400_000, replace=False
            )
            pred = points[truth.pixels][picked].astype(np.float64)
            values[name] = [chamfer(pred, truth.points[picked], k) for k in (1, 0.8)]
        row = [values[n][i] for i in (0, 1) for n in ("dejaview_k16", "loopmap")]
        rows.append(row)
        print(folder.name[:10], " | ".join(f"{x:.2f}" for x in row), flush=True)
    for label, f in (("mean", np.mean), ("median", np.median)):
        print(label, " | ".join(f"{x:.2f}" for x in f(rows, axis=0)))
    lower = sum(r[3] < r[2] for r in rows)
    print(f"LoopMap below DV under the trimmed fit on {lower} of {len(rows)}")


if __name__ == "__main__":
    main()
