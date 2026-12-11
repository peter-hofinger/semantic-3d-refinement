"""E102af: the rethought method beside ResDBA on dev or val, under the same matches.

One energy over cameras and dense depth with a prior on both, one-pass RoMa v2 at 512 px
and an edge snap by matches and colour, without DepthPro.

`uv run python -m experiments.scripts.e102af_final dev|val`
"""

import json
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from experiments.scripts.e102ae_joint_map import JointConfig, solve
from experiments.scripts.e102ae_matching import match, ranked_pairs
from experiments.scripts.e102ae_rethink import (
    FIELDS,
    Case,
    evidence_snap,
    stage1,
    stage2,
    stage3,
    timed,
)
from experiments.scripts.e102af_train import SIZE, STEM, rig_of
from experiments.scripts.e102r_diagnostics import open_run
from experiments.scripts.e102t_snap_dev import RUN_S_DV
from experiments.scripts.e102u_boil_snap import SceneCache
from experiments.scripts.e102w_val_eval import RUN_VAL_DV
from src.analysis.scene_eval import load_inputs
from src.geometry import Geometry
from src.refinement.cameras import Cameras as RepoCameras
from src.refinement.roma_matches import load_roma

from resdba.cameras import Cameras, covisibility  # isort: skip
from resdba.matches import Matches  # isort: skip

OUT = Path("runs/e102af_final")
CFG = JointConfig(sigma_pose=0.003)
RUNS = {"dev": RUN_S_DV, "val": RUN_VAL_DV}
State = tuple[Cameras, torch.Tensor]


def loaded(config: dict, scene: str, name: str, *, prior: bool) -> Case:
    """One scene with a backbone's geometry; its matches if they are on disk."""
    folder = Path(config["root"]) / scene
    inputs = load_inputs(config, scene, torch.device("cpu"))
    depth, rig = rig_of(Geometry.load(folder / f"{name}_{STEM}.npz"))
    path = OUT / f"{scene}_{name}.pt"
    stored = Matches(**torch.load(path)) if path.is_file() else None
    far = torch.from_numpy(
        np.load(folder / f"depthpro_{STEM}.npz")["depth"].astype(np.float32)
    )
    repo = RepoCameras(rig.k.float(), rig.world_to_cam.float())
    tree = cKDTree(inputs.truth.points) if prior else None
    cache = SceneCache(scene, inputs, repo, depth, far.cuda().clamp_min(1e-3), tree)
    images = torch.from_numpy(inputs.views.images).cuda().float() / 255
    return Case(name, cache, images, depth.float(), rig, stored)


def jointly(case: Case, cfg: JointConfig) -> State:
    """Minimize the one energy from the backbone."""
    return solve(
        case.images, case.cameras, case.depth, case.matches, cfg, iters=5, cg=30
    )[:2]


def main() -> None:
    """Match, then score every arm on every scene of the split."""
    split = sys.argv[1]
    OUT.mkdir(parents=True, exist_ok=True)
    run = open_run(RUNS[split])[0]
    config, scenes = run["config"], list(run["splits"][split]["scenes"])
    todo = [(s, b) for b in ("dejaview_k16", "loopmap768") for s in scenes]
    model = load_roma()
    for scene, name in todo:
        path = OUT / f"{scene}_{name}.pt"
        if not path.is_file():
            case = loaded(config, scene, name, prior=False)
            fractions = covisibility(case.depth, case.cameras, CFG.covis_depth).cpu()
            pairs = ranked_pairs(fractions, len(case.depth) - 1)
            found, seconds = timed(match, model, case.images, pairs, SIZE, CFG)
            torch.save({f: getattr(found, f) for f in FIELDS}, path)
            print(scene, name, len(pairs), "pairs", f"{seconds:.1f} s", flush=True)
    del model
    torch.cuda.empty_cache()
    log: dict = {}
    for scene, name in todo:
        case = loaded(config, scene, name, prior=True)
        row: dict = {
            "scene": scene,
            "backbone": [case.chamfer(case.cameras, case.depth), 0.0],
        }

        def arm(
            label: str,
            fn: Callable[..., State],
            *args: object,
            row: dict = row,
            case: Case = case,
        ) -> State:
            state, seconds = timed(fn, *args)
            row[label] = [case.chamfer(*state), seconds]
            return state

        first = arm(
            "ResDBA 1+2", lambda c: stage2(c, *stage1(c, c.cameras, c.depth)), case
        )
        arm("ResDBA 1+2+3", stage3, case, *first)
        arm("joint", jointly, case, replace(CFG, sigma_pose=float("inf")))
        cams, depth = arm("joint, camera prior", jointly, case, CFG)
        arm(
            "rethought",
            lambda c, k, d: (k, evidence_snap(c, k, d, mask="near", rounds=2)),
            case,
            cams,
            depth,
        )
        arm("rethought, DepthPro snap", stage3, case, cams, depth)
        log.setdefault(name, []).append(row)
        print(
            name,
            {k: v if isinstance(v, str) else round(v[0], 2) for k, v in row.items()},
            flush=True,
        )
        del case
        torch.cuda.empty_cache()
    for name, rows in log.items():
        for label in [k for k in rows[0] if k != "scene"]:
            x = np.array([r[label][0] for r in rows])
            base = np.array([r["backbone"][0] for r in rows])
            print(
                f"{split} {name:12s} {label:26s} mean {x.mean():.3f} median {np.median(x):.3f} better than raw {(x < base).sum()} of {len(x)}, {np.mean([r[label][1] for r in rows]):.1f} s",
                flush=True,
            )
    (OUT / f"{split}.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
