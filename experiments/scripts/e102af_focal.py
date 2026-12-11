"""E102af: does the backbone's focal length limit the solve.

`uv run python -m experiments.scripts.e102af_focal`
"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from experiments.scripts.e102ae_joint_map import JointConfig, solve
from experiments.scripts.e102af_oracle import targets
from experiments.scripts.e102af_train import ROOT, SCENES, SIZE, STEM, rig_of
from src.evaluation.labeled import ground_truth_cloud, umeyama
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.refinement.cameras import Cameras as RepoCameras
from src.refinement.cameras import lift

from resdba.matches import Matches  # isort: skip

OUT = Path("runs/e102af_focal.json")
LOOSE = {"sigma_anchor": 1.0, "sigma_smooth": 0.1}
ARMS = {
    "RoMa": ("roma", {}, {}),
    "RoMa, true intrinsics": ("roma", {}, {"true": True}),
    "exact, weak both": ("exact", LOOSE, {}),
    "exact, weak both, true intrinsics": ("exact", LOOSE, {"true": True}),
}


def main() -> None:
    """Score Chamfer and the error of well-matched pixels for every arm."""
    log: dict = {}
    for name in ("dejaview_k16", "loopmap768"):
        rows = []
        for scene in SCENES:
            folder = next(ROOT.glob(f"{scene}_cam_*"))
            views = Views.load(folder / f"{STEM}.npz")
            gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
            cloud = ground_truth_cloud(
                gt.depth,
                gt.instance_ids,
                gt.classes,
                views.intrinsics,
                views.cam_to_world,
            )
            pick = np.random.default_rng(0).permutation(len(cloud.points))[:200000]
            tree, target = cKDTree(cloud.points[pick]), cloud.points[pick]
            depth, rig = rig_of(Geometry.load(folder / f"{name}_{STEM}.npz"))
            images = torch.from_numpy(views.images).cuda().float() / 255
            saved = torch.load(folder / f"matches{SIZE}_{name}_{STEM}.pt")["matches"]
            m = Matches(**{f: t.cuda() for f, t in saved.items()})
            at, seen = targets(m, views, torch.from_numpy(gt.depth).cuda())
            exact = Matches(
                m.view_i[seen],
                m.view_j[seen],
                m.uv_i[seen],
                at[seen].to(m.uv_j.dtype),
                m.precision[seen],
            )
            _, height, width = depth.shape
            flat = (exact.view_i * height + exact.uv_i[:, 1]) * width + exact.uv_i[:, 0]
            count = torch.zeros(depth.numel(), device="cuda")
            count.index_add_(0, flat, torch.ones(len(flat), device="cuda"))
            count = count.view_as(depth).cpu().numpy()[cloud.pixels]
            row: dict = {"scene": scene}
            focal = (rig.k[:, 0, 0].cpu().numpy() / views.intrinsics[:, 0, 0] - 1) * 100
            row["focal error, %"] = [float(np.median(focal)), float(focal.std()), 0.0]
            for arm, (kind, change, kw) in ARMS.items():
                k = torch.from_numpy(views.intrinsics).cuda().float()
                k[:, :2, 2] -= 0.5
                given = replace(rig, k=k.to(rig.k.dtype)) if kw.get("true") else rig
                cfg = replace(JointConfig(sigma_pose=0.003), **change)
                used = exact if kind == "exact" else m
                try:
                    cams, found = solve(
                        images, given, depth, used, cfg, iters=5, cg=30
                    )[:2]
                except (RuntimeError, AssertionError) as fault:
                    print(scene, arm, "failed:", str(fault)[:80], flush=True)
                    torch.cuda.empty_cache()
                    row[arm] = [float("nan")] * 3
                    continue
                p = lift(
                    found.float(),
                    RepoCameras(cams.k.float(), cams.world_to_cam.float()),
                )
                p = p.double().cpu().numpy()[cloud.pixels]
                many = count >= 4
                whole = umeyama(p, cloud.points)
                q = whole[0] * p @ whole[1].T + whole[2]
                back = cKDTree(q[pick]).query(target, workers=-1)[0].mean()
                own = umeyama(p[many], cloud.points[many])
                gap = np.linalg.norm(
                    own[0] * p[many] @ own[1].T + own[2] - cloud.points[many], axis=1
                )
                row[arm] = [
                    50 * float(tree.query(q[pick], workers=-1)[0].mean() + back),
                    100 * float(gap.mean()),
                    100 * float(np.median(gap)),
                ]
            rows.append(row)
            print(
                name,
                {
                    k: [round(x, 2) for x in v] if isinstance(v, list) else v
                    for k, v in row.items()
                },
                flush=True,
            )
            del m, exact, at, seen, saved
            torch.cuda.empty_cache()
        log[name] = rows
        for arm in ("focal error, %", *ARMS):
            x = np.array([r[arm] for r in rows])
            print(
                f"{name} {arm:34s} Chamfer mean {np.nanmean(x[:, 0]):.3f} median {np.nanmedian(x[:, 0]):.3f} | matched pixels, to their own point: mean {np.nanmedian(x[:, 1]):.2f}, median {np.nanmedian(x[:, 2]):.2f} cm (median scene)",
                flush=True,
            )
    OUT.write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
