"""E102af: where the wrong matches sit: per view pair, beside what a gate could observe.

`uv run python -m experiments.scripts.e102af_pairs`
"""

import json
from pathlib import Path

import numpy as np
import torch

from experiments.scripts.e102ae_joint_map import JointConfig, solve
from experiments.scripts.e102af_oracle import targets
from experiments.scripts.e102af_train import ROOT, SCENES, SIZE, STEM, rig_of
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth

from resdba.cameras import Cameras, lift, project  # isort: skip
from resdba.matches import Matches  # isort: skip

OUT = Path("runs/e102af_pairs.json")


def residuals(m: Matches, cams: Cameras, depth: torch.Tensor) -> torch.Tensor:
    """Reprojection error in pixels of every match, 1e3 behind a camera."""
    to_cam = cams.world_to_cam.double()
    to_world, k, out = torch.linalg.inv(to_cam), cams.k.double(), []
    for rows in torch.arange(len(m.view_i), device="cuda").split(1 << 20):
        i, j = m.view_i[rows].long(), m.view_j[rows].long()
        u, v = m.uv_i[rows].long().unbind(-1)
        point = lift(k[i], depth[i, v, u].double(), torch.stack((u, v), -1).double())
        relative = to_cam[j] @ to_world[i]
        point = (relative[:, :3, :3] @ point[..., None])[..., 0] + relative[:, :3, 3]
        error = (m.uv_j[rows].double() - project(k[j], point)).norm(dim=-1)
        out.append(torch.where(point[:, 2] > 0.01, error, 1e3))
    return torch.cat(out)


def main() -> None:
    """Print each scene's share of wrong matches by pair."""
    log = []
    for name in ("dejaview_k16", "loopmap768"):
        for scene in SCENES:
            folder = next(ROOT.glob(f"{scene}_cam_*"))
            views = Views.load(folder / f"{STEM}.npz")
            truth = torch.from_numpy(
                GroundTruth.load(folder / f"gt_{STEM}.npz").depth
            ).cuda()
            depth, rig = rig_of(Geometry.load(folder / f"{name}_{STEM}.npz"))
            images = torch.from_numpy(views.images).cuda().float() / 255
            saved = torch.load(folder / f"matches{SIZE}_{name}_{STEM}.pt")["matches"]
            m = Matches(**{f: t.cuda() for f, t in saved.items()})
            at, seen = targets(m, views, truth)
            wrong = ~(seen & ((m.uv_j.double() - at).norm(dim=-1) < 3))
            cams, solved = solve(images, rig, depth, m, JointConfig(), iters=5, cg=30)[
                :2
            ]
            before, after = residuals(m, rig, depth), residuals(m, cams, solved)
            codes, rows = m.view_i * len(truth) + m.view_j, []
            for code in codes.unique().tolist():
                x = codes == code
                rows.append({
                    "i": code // len(truth), "j": code % len(truth), "n": int(x.sum()),
                    "wrong": float(wrong[x].double().mean()),
                    "before": float(before[x].median()), "after": float(after[x].median()),
                    "after p90": float(after[x].quantile(0.9)) if x.sum() < 1 << 23 else 0.0,
                })  # fmt: skip
            log.append({"backbone": name, "scene": scene, "pairs": rows})
            n, bad = (
                np.array([r["n"] for r in rows]),
                np.array([r["wrong"] for r in rows]),
            )
            worst = bad > 0.5
            print(
                f"{name} {scene} wrong {(n * bad).sum() / n.sum():.3f}, pairs mostly wrong {worst.sum()} of {len(rows)} hold {(n * bad)[worst].sum() / (n * bad).sum():.2f} of it",
                flush=True,
            )
            for r in sorted(rows, key=lambda r: -r["n"] * r["wrong"])[:4]:
                print("   ", {k: round(v, 2) for k, v in r.items()}, flush=True)
            del m, at, seen, wrong, saved
            torch.cuda.empty_cache()
    OUT.write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
