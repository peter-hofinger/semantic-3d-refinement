"""E102af: the Chamfer distance per step of the overshooting and of the full Gauss-Newton step.

`uv run python -m experiments.scripts.e102af_overshoot`
"""

from dataclasses import replace

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import torch

from experiments.scripts.e102ae_joint_map import solve
from experiments.scripts.e102ae_rethink import load_cases
from experiments.scripts.e102af_final import CFG
from experiments.scripts.e102af_selfcal import shared
from experiments.scripts.e102af_visuals import BLUE, NAMES, ORANGE, OUT, styled

from resdba.matches import Matches  # isort: skip


def main() -> None:
    """Draw one panel per dev scene."""
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.4), layout="constrained")
    for axis, (key, scene) in zip(axes, NAMES.items(), strict=True):
        case = next(
            c for c in load_cases() if c.split == "DV" and scene in c.cache.name
        )
        stored = Matches(
            **torch.load(f"runs/e102af_final/{case.cache.name}_dejaview_k16.pt")
        )
        case = replace(case, cameras=shared(case.cameras), stored=stored)
        for full, colour, label in (
            (False, ORANGE, "smoothness left out"),
            (True, BLUE, "full step"),
        ):
            frames: list = []
            with torch.no_grad():
                solve(
                    case.images, case.cameras, case.depth, case.matches, CFG, iters=12, cg=30, tol=0.0, full=full,
                    watch=lambda p, d, f=frames: f.append((p.clone(), d.cpu())),
                )  # fmt: skip
            x = [
                case.chamfer(
                    replace(case.cameras, world_to_cam=p),
                    (case.depth.log() + d.cuda()).exp(),
                )
                for p, d in frames
            ]
            print(key, label, [round(v, 3) for v in x], flush=True)
            axis.plot(
                range(1, len(x) + 1), x, "o-", lw=2, ms=5, color=colour, label=label
            )
        axis.set(
            title=f"{key}, Déjà View",
            xlabel="Gauss-Newton step",
            ylabel="Chamfer distance, cm",
        )
        styled(axis)
        del case, frames, stored
        torch.cuda.empty_cache()
    axes[0].legend(frameon=False, title="camera step")
    figure.savefig(OUT / "overshoot.png", dpi=150)


if __name__ == "__main__":
    main()
