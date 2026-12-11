"""E102af: whether the joint loop trails ResDBA's stages because it stops early.

Compares one energy at three solutions from the same start: stages 1 and 2, the joint
loop as frozen, the joint loop run long. A diagnosis; nothing is chosen from it.

`uv run python -m experiments.scripts.e102af_converged`
"""

import json
from dataclasses import replace
from pathlib import Path

import torch

from experiments.scripts.e102ae_joint_map import Joint, JointConfig, solve
from experiments.scripts.e102ae_rethink import stage1, stage2
from experiments.scripts.e102af_final import RUNS, loaded
from experiments.scripts.e102af_selfcal import shared
from experiments.scripts.e102r_diagnostics import open_run

OUT = Path("runs/e102af_converged.json")
CFG = JointConfig()


def main() -> None:
    """Print energy and Chamfer of the solutions of every val scene."""
    run, log = open_run(RUNS["val"])[0], []
    for scene in run["splits"]["val"]["scenes"]:
        case = loaded(run["config"], scene, "dejaview_k16", prior=True)
        case = replace(case, cameras=shared(case.cameras))
        problem = Joint.build(case.images, case.cameras, case.depth, case.matches, CFG)
        arms = {
            "stages 1 and 2": lambda c=case: stage2(c, *stage1(c, c.cameras, c.depth)),
            **{
                f"joint {n} x {cg}": lambda c=case, n=n, cg=cg: solve(
                    c.images,
                    c.cameras,
                    c.depth,
                    c.matches,
                    CFG,
                    iters=n,
                    cg=cg,
                    tol=0.0,
                )[:2]
                for n, cg in ((5, 30), (30, 200))
            },
        }
        row: dict = {"scene": scene}
        for name, fn in arms.items():
            with torch.no_grad():
                cams, depth = fn()
                delta = depth.float().log() - problem.start
                row[name] = (
                    problem.energy(cams.world_to_cam.double(), delta) / 1e6,
                    case.chamfer(cams, depth),
                )
        log.append(row)
        print(
            {
                k: v if isinstance(v, str) else [round(x, 4) for x in v]
                for k, v in row.items()
            },
            flush=True,
        )
        del case, problem
        torch.cuda.empty_cache()
    OUT.write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
