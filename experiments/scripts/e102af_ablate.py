"""E102af: the final method with one part left out at a time, on dev or val.

`uv run python -m experiments.scripts.e102af_ablate dev|val`
"""

import json
import sys
from dataclasses import replace
from functools import partial

import numpy as np
import torch

from experiments.scripts.e102ae_joint_map import JointConfig, solve
from experiments.scripts.e102ae_matching import ranked_pairs
from experiments.scripts.e102ae_rethink import (
    FIELDS,
    Case,
    evidence_snap,
    stage1,
    stage2,
    stage3,
)
from experiments.scripts.e102af_final import CFG, OUT, RUNS, loaded
from experiments.scripts.e102af_resolution import match
from experiments.scripts.e102af_selfcal import shared
from experiments.scripts.e102r_diagnostics import open_run
from src.refinement.roma_matches import load_roma

from resdba.cameras import Cameras, covisibility  # isort: skip

ARMS: dict[str, dict] = {
    "final": {},
    "no robust cost": {"c_reproj": 1e3},
    "no anchor": {"sigma_anchor": 10.0},
    "no smoothness": {"sigma_smooth": 10.0},
    "no image edges in the smoothness": {"sigma_image": 10.0},
    "no camera prior": {"sigma_pose": float("inf")},
}


def solved(
    case: Case, cfg: JointConfig, *, move: bool = True
) -> tuple[Cameras, torch.Tensor]:
    """The joint loop at its frozen budget."""
    return solve(
        case.images,
        case.cameras,
        case.depth,
        case.matches,
        cfg,
        iters=10,
        cg=30,
        tol=0.0,
        move=move,
    )[:2]


def main() -> None:
    """Score every arm on every scene and print the means."""
    split = sys.argv[1]
    run = open_run(RUNS[split])[0]
    model, log = load_roma(), {}
    model.refiners.pop("1")
    for name in ("dejaview_k16", "loopmap768"):
        for scene in run["splits"][split]["scenes"]:
            own = loaded(run["config"], scene, name, prior=True)
            case = replace(own, cameras=shared(own.cameras))
            path = OUT / f"{scene}_{name}_800.pt"
            if not path.is_file():
                fractions = covisibility(
                    case.depth, case.cameras, CFG.covis_depth
                ).cpu()
                pairs = ranked_pairs(fractions, len(case.depth) - 1)
                model.cuda()
                found = match(
                    model, case.images, pairs, (800, 0), tuple(case.images.shape[1:3])
                )
                model.cpu()
                torch.cuda.empty_cache()
                torch.save({f: getattr(found, f) for f in FIELDS}, path)
            stored = type(own.stored)(**torch.load(path))
            case, own = replace(case, stored=stored), replace(own, stored=stored)
            one = torch.tensor([1.0, 0.0, 1.0]).to(stored.precision)
            flat = replace(stored, precision=one.expand_as(stored.precision).clone())
            row: dict = {
                "scene": scene,
                "backbone": case.chamfer(case.cameras, case.depth),
            }
            arms = {
                k: partial(solved, case, replace(CFG, **v)) for k, v in ARMS.items()
            }
            arms |= {
                "no precision": partial(solved, replace(case, stored=flat), CFG),
                "no shared focal length": partial(solved, own, CFG),
                "cameras fixed": partial(solved, case, CFG, move=False),
                "ResDBA's two stages": lambda c=case: stage2(
                    c, *stage1(c, c.cameras, c.depth)
                ),
                "no camera prior, flat smoothness, no precision": partial(
                    solved,
                    replace(case, stored=flat),
                    replace(CFG, sigma_pose=float("inf"), sigma_image=10.0),
                ),
            }
            for label, fn in arms.items():
                state = fn()
                row[label] = case.chamfer(*stage3(case, *state))
                if label == "final":
                    row["no snap"] = case.chamfer(*state)
                    snapped = evidence_snap(case, *state, mask="near", rounds=2)
                    row["own snap"] = case.chamfer(state[0], snapped)
                del state
            log.setdefault(name, []).append(row)
            print(
                name,
                {k: v if isinstance(v, str) else round(v, 3) for k, v in row.items()},
                flush=True,
            )
            del case, own, stored, flat, arms
            torch.cuda.empty_cache()
        base = np.array([r["final"] for r in log[name]])
        for label in [k for k in log[name][0] if k != "scene"]:
            x = np.array([r[label] for r in log[name]])
            print(
                f"{split} {name:12s} {label:46s} mean {x.mean():.3f} median {np.median(x):.3f} "
                f"change {(x - base).mean():+.3f} se {(x - base).std(ddof=1) / len(x) ** 0.5:.3f} worse on {(x > base + 1e-3).sum()}",
                flush=True,
            )
    (OUT / f"{split}4.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
