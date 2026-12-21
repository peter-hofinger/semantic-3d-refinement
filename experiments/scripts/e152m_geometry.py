"""E152m, stage 1: ResDBA v2 on Déjà View for the ScanNet++ dev scenes, with its matches.

ResDBA v2 (release 774fa91, peter-hofinger/resdba, E128) refines Déjà View's depth and
cameras from RoMa v2 matches on a sparse view graph. Its matches are kept, and each is
marked an *inlier* if its reprojection error after the solve, in the precision L RoMa
predicts, satisfies

    s = r^T L r <= c_reproj^2,   r = pi(K_j T_j T_i^-1 (D_i(u) K_i^-1 u)) - v,

ResDBA's final Cauchy cutoff, where a match's IRLS weight 1 / (1 + s / c^2) falls to
one half. D_i is the solved depth before the last edge snapping, the one the energy saw.
Chamfer distance of both geometries follows E128's `scorer` (protocol Sim(3), every
ground-truth pixel).

`uv run python -m experiments.scripts.e152m_geometry <scene> ...` writes
runs/e152m/geometry/<scene>.npz; ResDBA and RoMa v2 are read from data/third_party
(pinned 774fa91 and 95c9968), never installed into the repo's environment.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = [
    str(Path("data/third_party/resdba_release").resolve()),
    str(Path("data/third_party/romav2/src").resolve()),
]

from resdba.cameras import Cameras
from resdba.config import ResDBAConfig
from resdba.pipeline import match_views, one_camera, refine
from resdba.roma import load_roma

from experiments.scripts.e128_helpers import fast_rig, scorer
from src.analysis.scene_eval import git_hash
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth

ROOT = Path("data/processed/scannetpp")
STEM = "views_n20_uniform_504"
OUT = Path("runs/e152m/geometry")


def residuals(
    depth: torch.Tensor, k: torch.Tensor, to_cam: torch.Tensor, m: dict
) -> torch.Tensor:
    """S = r^T L r of every match (float64), integer pixel centres as in ResDBA."""
    i, j = m["view_i"], m["view_j"]
    uv = m["uv_i"].double()
    d = depth[i, m["uv_i"][:, 1], m["uv_i"][:, 0]].double()
    one = torch.ones_like(uv[:, :1])
    ray = torch.linalg.solve(k[i], torch.cat((uv, one), 1)[..., None])[..., 0]
    cam_i = d[:, None] * ray
    rel = to_cam[j] @ torch.linalg.inv(to_cam[i])
    cam_j = (rel[:, :3, :3] @ cam_i[..., None])[..., 0] + rel[:, :3, 3]
    proj = (k[j, :2, :2] @ (cam_j[:, :2] / cam_j[:, 2:].clamp_min(1e-6))[..., None])[
        ..., 0
    ] + k[j, :2, 2]
    r = proj - m["uv_j"].double()
    p00, p01, p11 = m["precision"].double().unbind(-1)
    s = p00 * r[:, 0] ** 2 + 2 * p01 * r[:, 0] * r[:, 1] + p11 * r[:, 1] ** 2
    behind = cam_j[:, 2] <= 0
    s = torch.where(behind, torch.full_like(s, torch.inf), s)
    assert s.shape == i.shape, s.shape
    return s


def run(scene: str, model: torch.nn.Module) -> dict:
    """Refine one scene, store geometry and matches, return timing and Chamfer."""
    folder = ROOT / scene
    views = Views.load(folder / f"{STEM}.npz")
    gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
    dv = Geometry.load(folder / f"dejaview_k16_{STEM}.npz")
    cfg = ResDBAConfig()
    depth, k, to_cam = fast_rig(dv)
    images = torch.from_numpy(views.images).cuda().float() / 255
    torch.cuda.synchronize()
    start = time.perf_counter()
    shared = one_camera(k.double(), *depth.shape[1:])
    matches = match_views(
        images, depth.double(), Cameras(shared, to_cam.double()), cfg, model
    )
    torch.cuda.synchronize()
    matched = time.perf_counter() - start
    out = refine(images, depth, k, to_cam, cfg, matches=matches)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    m = {f: getattr(matches, f) for f in ("view_i", "view_j", "uv_i", "uv_j")}
    m["precision"] = matches.precision
    s = residuals(
        out.depth_unsnapped.cuda(),
        out.k.cuda().double(),
        out.world_to_cam.cuda().double(),
        {key: v.cuda() for key, v in m.items()},
    )
    inlier = (s <= cfg.c_reproj**2).cpu().numpy()
    score = scorer(views, gt)
    chamfer = {
        "dv": score(Cameras(k.double(), to_cam.double()), depth),
        "resdba": score(Cameras(out.k.double(), out.world_to_cam.double()), out.depth),
    }
    colmap_k = out.k.double().cpu().numpy().copy()
    colmap_k[:, :2, 2] += 0.5
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT / f"{scene}.npz",
        depth=out.depth.float().cpu().numpy(),
        intrinsics=colmap_k.astype(np.float32),
        cam_to_world=np.linalg.inv(out.world_to_cam.double().cpu().numpy()).astype(
            np.float32
        ),
        inlier=inlier,
        **{key: v.cpu().numpy() for key, v in m.items()},
    )
    row = {
        "seconds": seconds,
        "matching seconds": matched,
        "matches": len(inlier),
        "inlier share": float(inlier.mean()),
        "chamfer_cm": chamfer,
        "energy": list(out.energy),
    }
    print(scene, json.dumps(row))
    return row


def main() -> None:
    """Refine every scene given on the command line."""
    model = load_roma()
    log = {"git": git_hash(), "scenes": {s: run(s, model) for s in sys.argv[1:]}}
    path = OUT / "log.json"
    old = json.loads(path.read_text()) if path.is_file() else {"scenes": {}}
    log["scenes"] = old["scenes"] | log["scenes"]
    path.write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
