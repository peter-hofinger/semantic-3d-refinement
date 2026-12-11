"""E102af: wall-clock of the fast variants of ResDBA on the living room, after warm-up.

Everything runs three times with the weights loaded; the median is reported. One-pass
RoMa v2 at 512 px on every covisible pair, one shared focal length.

`uv run python -m experiments.scripts.e102af_timing`
"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from experiments.scripts.e102ae_matching import match, ranked_pairs
from experiments.scripts.e102ae_rethink import evidence_snap, stage1, stage2, timed
from experiments.scripts.e102af_final import CFG, jointly, loaded
from experiments.scripts.e102af_selfcal import shared
from experiments.scripts.e102r_diagnostics import open_run
from experiments.scripts.e102t_snap_dev import RUN_S_DV
from src.backbone.dejaview import DejaViewBackbone
from src.loaders import Views
from src.refinement.multiview import scene_from_geometry
from src.refinement.roma_matches import load_roma

from resdba.cameras import covisibility  # isort: skip
from resdba.edge_snap import snap_edges  # isort: skip
from resdba.priors import DepthProPredictor  # isort: skip

OUT = Path("runs/e102af_timing.json")
SCENE = "ai_010_007_cam_00"
REPEATS = 3


def main() -> None:
    """Time every stage and score the variants."""
    config = open_run(RUN_S_DV)[0]["config"]
    views = Views.load(Path(config["root"]) / SCENE / f"{config['views']}.npz")
    rows: list[dict] = [{} for _ in range(REPEATS)]
    backbone = DejaViewBackbone()
    backbone.predict(views)
    for row in rows:
        geometry, row["Déjà View"] = timed(backbone.predict, views)
        _, row["pinhole cameras"] = timed(scene_from_geometry, geometry)
    backbone._model = None  # noqa: SLF001 - frees the GPU
    torch.cuda.empty_cache()
    case = loaded(config, SCENE, "dejaview_k16", prior=True)
    case = replace(case, cameras=shared(case.cameras))
    model, chamfer = load_roma(), {"backbone": case.chamfer(case.cameras, case.depth)}
    match(model, case.images, [(0, 1)], 512, CFG)
    for row in rows:
        fractions, row["covisible pairs"] = timed(
            lambda: covisibility(case.depth, case.cameras, CFG.covis_depth).cpu()
        )
        pairs = ranked_pairs(fractions, 19)
        found, row["RoMa v2, one pass"] = timed(
            match, model, case.images, pairs, 512, CFG
        )
    del model
    torch.cuda.empty_cache()
    case = replace(case, stored=found)
    for row in rows:
        state, row["joint solve"] = timed(jointly, case, CFG)
        snapped, row["own edge snap"] = timed(
            evidence_snap, case, *state, mask="near", rounds=2
        )
        first, row["Stage 1"] = timed(stage1, case, case.cameras, case.depth)
        second, row["Stage 2"] = timed(stage2, case, *first)
    chamfer["joint"] = case.chamfer(*state)
    chamfer["joint + own snap"] = case.chamfer(state[0], snapped)
    chamfer["Stage 1 + 2"] = case.chamfer(*second)
    predictor = DepthProPredictor(torch.device("cuda"))
    predict = lambda: torch.stack(  # noqa: E731 - called below only
        [torch.as_tensor(predictor(i)) for i in case.images]
    )
    predict()
    for row in rows:
        far, row["DepthPro"] = timed(predict)
        prior = far.cuda().to(state[1])
        out, row["DepthPro snap"] = timed(
            snap_edges, state[1], prior, radius=CFG.snap_radius, tau=CFG.snap_tau
        )
    chamfer["joint + DepthPro snap"] = case.chamfer(state[0], out)
    seconds = {k: float(np.median([r[k] for r in rows])) for k in rows[0]}
    OUT.write_text(
        json.dumps(
            {"pairs": len(pairs), "seconds": seconds, "runs": rows, "chamfer": chamfer},
            indent=1,
        )
    )
    print(
        json.dumps(
            {"pairs": len(pairs), "seconds": seconds, "chamfer": chamfer}, indent=1
        )
    )


if __name__ == "__main__":
    main()
