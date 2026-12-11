"""E102af: where the remaining error sits after the joint solve, on train.

Oracles: true cameras under the solved depth, true depth under the solved cameras. Pixels:
the distance to the ground truth and its share of the sum, by the number of matches that
read the pixel's 2 x 2 block and by whether it lies within 4 px of a depth edge.

`uv run python -m experiments.scripts.e102af_where`
"""

import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.nn import functional as F  # noqa: N812 - the usual name

from experiments.scripts.e102ae_joint_map import JointConfig, solve
from experiments.scripts.e102af_sweep import scorer
from experiments.scripts.e102af_train import ROOT, SCENES, SIZE, STEM, rig_of
from src.evaluation.labeled import ground_truth_cloud, umeyama
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.refinement.cameras import Cameras as RepoCameras
from src.refinement.cameras import lift

from resdba.cameras import Cameras  # isort: skip
from resdba.edge_snap import log_range  # isort: skip
from resdba.matches import Matches  # isort: skip

OUT = Path("runs/e102af_where.json")


def main() -> None:
    """Print the oracles and the shares per backbone."""
    log: dict = {}
    for name in ("dejaview_k16", "loopmap768"):
        rows = []
        for scene in SCENES:
            folder = next(ROOT.glob(f"{scene}_cam_*"))
            views = Views.load(folder / f"{STEM}.npz")
            gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
            score = scorer(views, gt)
            depth, rig = rig_of(Geometry.load(folder / f"{name}_{STEM}.npz"))
            images = torch.from_numpy(views.images).cuda().float() / 255
            saved = torch.load(folder / f"matches{SIZE}_{name}_{STEM}.pt")["matches"]
            m = Matches(**{f: t.cuda() for f, t in saved.items()})
            cfg = JointConfig(sigma_pose=0.003)
            cams, found = solve(images, rig, depth, m, cfg, iters=5, cg=30)[:2]
            truth = torch.from_numpy(gt.depth).cuda().float()
            valid = truth > 0
            k = torch.from_numpy(views.intrinsics).cuda().float()
            k[:, :2, 2] -= 0.5
            to_world = torch.from_numpy(views.cam_to_world).cuda().double()
            real = Cameras(k, torch.linalg.inv(to_world))
            ratio = (truth / found.float()).masked_fill(~valid, torch.nan)
            scale = ratio.flatten(1).nanmedian(1).values[:, None, None]
            filled = torch.where(valid, truth, found.float())
            row = {
                "scene": scene,
                "backbone": score(rig, depth),
                "solved": score(cams, found),
                "solved depth, true cameras": score(real, scale * found),
                "true depth, solved cameras": score(
                    cams, torch.where(valid, filled / scale, found.float())
                ),
            }
            cloud = ground_truth_cloud(
                gt.depth,
                gt.instance_ids,
                gt.classes,
                views.intrinsics,
                views.cam_to_world,
            )
            rig_out = RepoCameras(cams.k.float(), cams.world_to_cam.float())
            p = lift(found.float(), rig_out).double().cpu().numpy()[cloud.pixels]
            s, r, t = umeyama(p, cloud.points)
            gap = 100 * cKDTree(cloud.points).query(s * p @ r.T + t, workers=-1)[0]
            _, height, width = depth.shape
            count = torch.zeros(depth.numel(), device="cuda")
            at = (m.view_i * height + m.uv_i[:, 1]) * width + m.uv_i[:, 0]
            count.index_add_(0, at, torch.ones(len(at), device="cuda"))
            count = F.max_pool2d(count.view_as(depth), 3, 1, 1)
            edge = (log_range(truth.clamp_min(1e-3).log()) > 0.05).float()
            edge = F.max_pool2d(edge, 9, 1, 4) > 0
            pick = torch.from_numpy(cloud.pixels).cuda()
            n, e = count[pick].cpu().numpy(), edge[pick].cpu().numpy()
            groups = {
                "no match": n == 0, "1 to 3 matches": (n > 0) & (n < 4), "4 and more": n >= 4,
                "near an edge": e, "away from edges": ~e,
                "edge, matched": e & (n > 0), "flat, matched": ~e & (n > 0),
                "edge, no match": e & (n == 0), "flat, no match": ~e & (n == 0),
            }  # fmt: skip
            row["groups"] = {
                g: (
                    float(x.mean()),
                    float(gap[x].sum() / gap.sum()),
                    float(gap[x].mean()),
                )
                for g, x in groups.items()
            }
            rows.append(row)
            print(
                name,
                {a: round(b, 2) for a, b in row.items() if isinstance(b, float)},
                scene,
                flush=True,
            )
            del m, saved
            torch.cuda.empty_cache()
        log[name] = rows
        for a in rows[0]:
            if a not in ("scene", "groups"):
                x = [r[a] for r in rows]
                print(f"{name} {a:28s} mean {np.mean(x):.3f} median {np.median(x):.3f}")
        for g in rows[0]["groups"]:
            a = np.median([r["groups"][g] for r in rows], axis=0)
            print(
                f"{name} {g:18s} {100 * a[0]:.0f} % of pixels, {100 * a[1]:.0f} % of the error, {a[2]:.2f} cm (medians)",
                flush=True,
            )
    OUT.write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
