"""E102af: the frozen fast and accurate settings on dev or val, with seconds per stage.

Shared focal length, one RoMa v2 pass without the stride-1 refiner at 512 or 800 px, the
joint energy with the camera prior, then ResDBA's edge snap with DepthPro or the snap by
matches and colour. `[iterations] [CG iterations]` come from E102af H15.

`uv run python -m experiments.scripts.e102af_frontier dev|val <iterations> <CG>`
"""

import json
import sys
from dataclasses import replace

import numpy as np
import torch

from experiments.scripts.e102ae_joint_map import solve
from experiments.scripts.e102ae_matching import ranked_pairs
from experiments.scripts.e102ae_rethink import evidence_snap, stage3, timed
from experiments.scripts.e102af_final import CFG, OUT, RUNS, loaded
from experiments.scripts.e102af_resolution import match
from experiments.scripts.e102af_selfcal import shared
from experiments.scripts.e102r_diagnostics import open_run
from src.refinement.roma_matches import load_roma

from resdba.cameras import covisibility  # isort: skip


def main() -> None:
    """Score and time every scene and print the means."""
    split, iters, cg = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    run = open_run(RUNS[split])[0]
    model, log = load_roma(), {}
    model.refiners.pop("1")
    for name in ("dejaview_k16", "loopmap768"):
        for scene in run["splits"][split]["scenes"]:
            case = loaded(run["config"], scene, name, prior=True)
            case = replace(case, cameras=shared(case.cameras))
            fractions = covisibility(case.depth, case.cameras, CFG.covis_depth).cpu()
            pairs = ranked_pairs(fractions, len(case.depth) - 1)
            row: dict = {"scene": scene, "pairs": len(pairs)}
            row["backbone"] = case.chamfer(case.cameras, case.depth)
            for size in (512, 800):
                model.cuda()
                found, row[f"{size}: matching, s"] = timed(
                    match,
                    model,
                    case.images,
                    pairs,
                    (size, 0),
                    tuple(case.images.shape[1:3]),
                )
                model.cpu()
                torch.cuda.empty_cache()
                c = replace(case, stored=found)
                state, row[f"{size}: solve, s"] = timed(
                    lambda c=c: solve(
                        c.images,
                        c.cameras,
                        c.depth,
                        c.matches,
                        CFG,
                        iters=iters,
                        cg=cg,
                        tol=0.0,
                    )[:2]
                )
                snapped, row[f"{size}: own snap, s"] = timed(
                    evidence_snap, c, *state, mask="near", rounds=2
                )
                row[f"{size}: joint"] = c.chamfer(*state)
                row[f"{size}: + own snap"] = c.chamfer(state[0], snapped)
                row[f"{size}: + DepthPro snap"] = c.chamfer(*stage3(c, *state))
            log.setdefault(name, []).append(row)
            print(
                name,
                {k: v if isinstance(v, str) else round(v, 3) for k, v in row.items()},
                flush=True,
            )
            del case, c, found, state, snapped
            torch.cuda.empty_cache()
        for label in [k for k in log[name][0] if k != "scene"]:
            x = [r[label] for r in log[name]]
            print(
                f"{split} {name:12s} {label:26s} mean {np.mean(x):.3f} median {np.median(x):.3f}",
                flush=True,
            )
    (OUT / f"{split}3.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
