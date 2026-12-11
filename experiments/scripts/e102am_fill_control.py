"""E102am: matches against the nearest mask for filling unlabeled pixels.

`uv run python -m experiments.scripts.e102am_fill_control`
"""

import json
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

from experiments.scripts.e59a_pq_loss import scores as pq_scores
from experiments.scripts.e102af_train import STEM
from experiments.scripts.e102al_match_links import STUFF, filled
from src.analysis.filters import pixel_footprint
from src.evaluation.labeled import ground_truth_cloud
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.segmentation.associate import absorb_parts, merge_touching
from src.segmentation.base import Segmentation
from src.segmentation.linked import working_associator


def main() -> None:
    """Score every arm on every scene and print the split means."""
    log: dict = {}
    for path in sorted(
        Path("data/processed").glob(
            f"hypersim*/*_cam_*/sam3image-nyu40-t0.3_{STEM}.npz"
        ),
        reverse=True,
    ):
        folder = path.parent
        m = {
            k: x.numpy()
            for k, x in torch.load(
                f"runs/e102af_final/{folder.name}_dejaview_k16.pt"
            ).items()
        }
        views, gt = (
            Views.load(folder / f"{STEM}.npz"),
            GroundTruth.load(folder / f"gt_{STEM}.npz"),
        )
        g = Geometry.load(folder / f"dejaview_k16_{STEM}.npz")
        truth = ground_truth_cloud(
            gt.depth, gt.instance_ids, gt.classes, views.intrinsics, views.cam_to_world
        )
        linked = working_associator().associate(Segmentation.load(path), g)
        side = 4 * pixel_footprint(g.depth, g.intrinsics)
        merged = absorb_parts(
            merge_touching(linked, g, side, 0.3),
            g,
            side,
            (0.5, 0.1),
            set(linked.classes.values()) - STUFF,
        )
        full = filled(merged, m)
        near = merged.instance_ids.copy()
        for v, ids in enumerate(merged.instance_ids):
            if (ids >= 0).any():
                y, x = distance_transform_edt(
                    ids < 0, return_indices=True, return_distances=False
                )
                take = (ids < 0) & (full.instance_ids[v] >= 0)
                near[v][take] = ids[y, x][take]
        row = {
            "merged": merged,
            "filled by matches": full,
            "same pixels, nearest mask": Segmentation(
                near, merged.classes, merged.scores
            ),
        }
        new = (merged.instance_ids < 0) & (full.instance_ids >= 0)
        out = {
            n: {
                k: float(v)
                for k, v in pq_scores(truth, s).items()
                if k in ("pq", "pq_th", "ap", "miou")
            }
            for n, s in row.items()
        }
        out["share"] = {
            "filled": float(new.mean()),
            "empty before": float((merged.instance_ids < 0).mean()),
        }
        log[f"{folder.parent.name}/{folder.name}"] = out
        print(
            folder.name,
            {k: round(v.get("pq", v.get("filled", 0)), 3) for k, v in out.items()},
            flush=True,
        )
        Path("runs/e102am_fill_control.json").write_text(json.dumps(log, indent=1))
    for split in ("hypersim/", "hypersim_val/"):
        rows = [s for n, s in log.items() if n.startswith(split)]
        for name in rows[0]:
            print(
                "am",
                split,
                f"{name:26s}",
                {
                    k: round(float(np.mean([r[name][k] for r in rows])), 3)
                    for k in rows[0][name]
                },
                flush=True,
            )


if __name__ == "__main__":
    main()
