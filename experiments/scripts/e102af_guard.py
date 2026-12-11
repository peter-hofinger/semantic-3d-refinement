"""E102af: a prior on the backbone's cameras, or a gate on view pairs, on train.

`uv run python -m experiments.scripts.e102af_guard`
"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from experiments.scripts.e102ae_joint_map import JointConfig, solve
from experiments.scripts.e102af_pairs import residuals
from experiments.scripts.e102af_sweep import scorer
from experiments.scripts.e102af_train import ROOT, SCENES, SIZE, STEM, rig_of
from src.evaluation.labeled import umeyama
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth

from resdba.cameras import Cameras  # isort: skip
from resdba.matches import Matches  # isort: skip

OUT = Path("runs/e102af_guard.json")
INF = float("inf")
ARMS = {
    "unguarded": (INF, INF),
    **{f"gate {g} px": (g, INF) for g in (5.0, 15.0, 30.0)},
    **{f"pose prior {s}": (INF, s) for s in (0.003, 0.01, 0.03)},
    "gate 15 px, prior 0.01": (15.0, 0.01),
}


def gated(m: Matches, cams: Cameras, depth: torch.Tensor, bound: float) -> Matches:
    """Drop the pairs whose median reprojection error in pixels exceeds `bound`."""
    codes = m.view_i.cuda() * len(depth) + m.view_j.cuda()
    error, keep = (
        residuals(m, cams, depth),
        torch.ones(len(codes), dtype=torch.bool, device="cuda"),
    )
    for code in codes.unique():
        rows = codes == code
        if error[rows].median() > bound:
            keep[rows] = False
    return Matches(
        *(
            getattr(m, f)[keep]
            for f in ("view_i", "view_j", "uv_i", "uv_j", "precision")
        )
    )


def pose_error(cams: Cameras, views: Views, depth: torch.Tensor) -> tuple[float, float]:
    """Median rotation (rad) and position error (median depths) after one similarity."""
    to_world = torch.linalg.inv(cams.world_to_cam.double()).cpu().numpy()
    truth = views.cam_to_world.astype(np.float64)
    unit = float(depth.median())
    s, r, t = umeyama(to_world[:, :3, 3], truth[:, :3, 3])
    gap = np.linalg.norm(s * to_world[:, :3, 3] @ r.T + t - truth[:, :3, 3], axis=1) / (
        s * unit
    )
    turn = r @ to_world[:, :3, :3]
    cosine = (np.einsum("vij,vij->v", turn, truth[:, :3, :3]) - 1) / 2
    return float(np.median(np.arccos(cosine.clip(-1, 1)))), float(np.median(gap))


def main() -> None:
    """Score every arm on every calibration scene."""
    log: dict = {}
    for name in ("dejaview_k16", "loopmap768"):
        rows = []
        for scene in SCENES:
            folder = next(ROOT.glob(f"{scene}_cam_*"))
            views = Views.load(folder / f"{STEM}.npz")
            score = scorer(views, GroundTruth.load(folder / f"gt_{STEM}.npz"))
            depth, rig = rig_of(Geometry.load(folder / f"{name}_{STEM}.npz"))
            images = torch.from_numpy(views.images).cuda().float() / 255
            saved = torch.load(folder / f"matches{SIZE}_{name}_{STEM}.pt")["matches"]
            m = Matches(**{f: t.cuda() for f, t in saved.items()})
            turn, shift = pose_error(rig, views, depth)
            row = {
                "scene": scene,
                "rotation": turn,
                "position": shift,
                "backbone": score(rig, depth),
            }
            for arm, (bound, sigma) in ARMS.items():
                kept = gated(m, rig, depth, bound) if bound < INF else m
                cfg = replace(JointConfig(), sigma_pose=sigma)
                row[arm] = score(
                    *solve(images, rig, depth, kept, cfg, iters=5, cg=30)[:2]
                )
            rows.append(row)
            print(
                name,
                {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()},
                flush=True,
            )
            del m, saved
            torch.cuda.empty_cache()
        log[name] = rows
        for label, chosen in (
            ("all 12", rows),
            ("without ai_006_006", [r for r in rows if r["scene"] != "ai_006_006"]),
        ):
            print(
                name,
                label,
                {
                    k: round(float(np.mean([r[k] for r in chosen])), 4)
                    for k in rows[0]
                    if k != "scene"
                },
                flush=True,
            )
    OUT.write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
