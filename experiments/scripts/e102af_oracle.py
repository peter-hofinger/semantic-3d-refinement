"""E102af: whether wrong matches explain the scenes that the joint solve makes worse.

Replaces RoMa's matches by oracle ones on the calibration scenes: only those whose true
target is visible and within 3 px, and those with the true target itself.

`uv run python -m experiments.scripts.e102af_oracle`
"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from experiments.scripts.e102ae_joint_map import JointConfig, solve
from experiments.scripts.e102af_sweep import scorer
from experiments.scripts.e102af_train import ROOT, SCENES, SIZE, STEM, rig_of
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth

from resdba.cameras import lift, project  # isort: skip
from resdba.matches import Matches  # isort: skip

OUT = Path("runs/e102af_oracle.json")


def targets(m: Matches, views: Views, truth: Tensor) -> tuple[Tensor, Tensor]:
    """The true target of every match and whether it is visible within 2 % of the depth."""
    _, height, width = truth.shape
    k = torch.from_numpy(views.intrinsics).cuda().double()
    k[:, :2, 2] -= 0.5
    to_world = torch.from_numpy(views.cam_to_world).cuda().double()
    to_cam = torch.linalg.inv(to_world)
    d, at, seen = truth.double(), [], []
    for rows in torch.arange(len(m.view_i), device="cuda").split(1 << 20):
        i, j = m.view_i[rows].long(), m.view_j[rows].long()
        u, v = m.uv_i[rows].long().unbind(-1)
        z = d[i, v, u]
        relative = to_cam[j] @ to_world[i]
        point = lift(k[i], z, torch.stack((u, v), -1).double())
        point = (relative[:, :3, :3] @ point[..., None])[..., 0] + relative[:, :3, 3]
        p = project(k[j], point)
        col, row = p.nan_to_num(-1).clamp(-1e6, 1e6).round().long().unbind(-1)
        ok = (
            (z > 0)
            & (point[:, 2] > 0.01)
            & (col >= 0)
            & (col < width)
            & (row >= 0)
            & (row < height)
        )
        there = torch.where(
            ok, d[j, row.clamp(0, height - 1), col.clamp(0, width - 1)], 0.0
        )
        ok &= (there / point[:, 2].clamp_min(0.01)).clamp_min(1e-6).log().abs() < 0.02
        at.append(p)
        seen.append(ok)
    return torch.cat(at), torch.cat(seen)


def main() -> None:
    """Score every arm on every calibration scene."""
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
            at, seen = targets(m, views, torch.from_numpy(gt.depth).cuda())
            near = seen & ((m.uv_j.double() - at).norm(dim=-1) < 3)

            def kept(mask: Tensor, m: Matches = m) -> Matches:
                return Matches(
                    m.view_i[mask],
                    m.view_j[mask],
                    m.uv_i[mask],
                    m.uv_j[mask],
                    m.precision[mask],
                )

            exact = replace(kept(seen), uv_j=at[seen].to(m.uv_j.dtype))
            row = {
                "scene": scene,
                "wrong": 1 - float(near.double().mean()),
                "backbone": score(rig, depth),
            }
            for arm, matches, move in (
                ("RoMa", m, True), ("RoMa, cameras fixed", m, False),
                ("right within 3 px", kept(near), True), ("exact", exact, True),
            ):  # fmt: skip
                row[arm] = score(
                    *solve(
                        images,
                        rig,
                        depth,
                        matches,
                        JointConfig(),
                        iters=5,
                        cg=30,
                        move=move,
                    )[:2]
                )
            rows.append(row)
            print(
                name,
                {k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()},
                flush=True,
            )
            del m, at, seen, near, exact, saved
            torch.cuda.empty_cache()
        log[name] = rows
        print(
            name,
            "mean",
            {
                k: round(float(np.mean([r[k] for r in rows])), 3)
                for k in rows[0]
                if k != "scene"
            },
            flush=True,
        )
    OUT.write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
