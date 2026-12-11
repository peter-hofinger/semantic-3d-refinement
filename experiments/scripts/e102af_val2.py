"""E102af: one shared focal length, on dev or val, under fast and precise matches.

`uv run python -m experiments.scripts.e102af_val2 dev|val`
"""

import json
import sys
from dataclasses import replace

import numpy as np
import torch

from experiments.scripts.e102ae_rethink import evidence_snap, stage1, stage2, stage3
from experiments.scripts.e102af_final import CFG, OUT, RUNS, jointly, loaded
from experiments.scripts.e102af_selfcal import shared
from experiments.scripts.e102r_diagnostics import open_run
from experiments.scripts.e102x_verify_resdba import grid_matches_to_resdba
from src.analysis.scene_eval import load_inputs, schur_scene


def main() -> None:
    """Score every combination on every scene and print the means."""
    split = sys.argv[1]
    run = open_run(RUNS[split])[0]
    config, log = run["config"], {}
    for name in ("dejaview_k16", "loopmap768"):
        for scene in run["splits"][split]["scenes"]:
            case = loaded(config, scene, name, prior=True)
            row: dict = {"scene": scene}
            kinds = {"fast": case.stored}
            if name == "dejaview_k16":
                inputs = load_inputs(config, scene, torch.device("cuda"))
                found = schur_scene(config, scene, inputs)
                assert found is not None
                size = case.depth.shape[1:]
                kinds["precise"] = grid_matches_to_resdba(
                    found.matches, *size, torch.device("cpu")
                )
                del inputs, found
                torch.cuda.empty_cache()
            for kind, stored in kinds.items():
                for lens, rig in (
                    ("own", case.cameras),
                    ("shared", shared(case.cameras)),
                ):
                    c = replace(case, stored=stored, cameras=rig)
                    tag = f"{kind}, {lens}"
                    state = stage2(c, *stage1(c, c.cameras, c.depth))
                    row[f"{tag}: ResDBA 1+2"] = c.chamfer(*state)
                    row[f"{tag}: ResDBA 1+2+3"] = c.chamfer(*stage3(c, *state))
                    cams, depth = jointly(c, CFG)
                    row[f"{tag}: joint"] = c.chamfer(cams, depth)
                    row[f"{tag}: joint + DepthPro snap"] = c.chamfer(
                        *stage3(c, cams, depth)
                    )
                    snapped = evidence_snap(c, cams, depth, mask="near", rounds=2)
                    row[f"{tag}: joint + own snap"] = c.chamfer(cams, snapped)
            log.setdefault(name, []).append(row)
            print(
                name,
                {k: v if isinstance(v, str) else round(v, 2) for k, v in row.items()},
                flush=True,
            )
            del case
            torch.cuda.empty_cache()
        for label in [k for k in log[name][0] if k != "scene"]:
            x = [r[label] for r in log[name]]
            print(
                f"{split} {name:12s} {label:44s} mean {np.mean(x):.3f} median {np.median(x):.3f}",
                flush=True,
            )
    (OUT / f"{split}2.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
