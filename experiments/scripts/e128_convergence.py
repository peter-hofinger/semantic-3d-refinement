"""E128: whether the coarse solver converges, and whether its energy has one minimum.

The anchor ties the correction to the depth it starts from, so two backbones have two
energies and may end apart even if both solves converge. Within one backbone's energy this
compares the shipped 4 steps with up to 60, and with 60 that start at the true cameras and
depth, moved into the prediction's frame and scale. A lower energy from there means that
the prediction starts in the basin of a worse local minimum; the same energy means that
the minimum itself, and with it the matches or the anchor, is what is wrong.

`uv run python -m experiments.scripts.e128_convergence <split> ...`
"""

import json
import sys
from dataclasses import replace
from pathlib import Path

import torch

from experiments.scripts.e128_accuracy import CONFIG, edges, prior_of, subset
from experiments.scripts.e128_common import (
    BACKBONES,
    STEM,
    GridProblem,
    GroundTruth,
    SceneMatcher,
    Views,
    chosen_pairs,
    folders,
    grid_bundle_adjust,
    lattice,
    load_case,
    matched,
    roma,
    settings,
    similarity,
    snap_edges,
)
from experiments.scripts.e128_helpers import arms

OUT = Path("runs/e128/convergence")
LIMIT = 2.0  # largest log-depth correction, the solver's own


def true_start(
    problem: GridProblem, depth: torch.Tensor, folder: Path
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the true poses and knot values in the prediction's frame and scale."""
    world = Views.load(folder / f"{STEM}.npz").cam_to_world
    poses = torch.linalg.inv(torch.from_numpy(world).cuda().double())
    truth = torch.from_numpy(GroundTruth.load(folder / f"gt_{STEM}.npz").depth)
    valid = truth.cuda() > 0
    ratio = truth.cuda().double().clamp_min(1e-6).log() - depth.double().log()
    scale = ratio[valid].median()
    relative = poses @ torch.linalg.inv(poses[0])
    relative[:, :3, 3] *= torch.exp(-scale)
    v, u = (
        torch.linspace(0, n - 1, count).round().long().cuda()
        for n, count in zip(depth.shape[1:], problem.knots.shape, strict=True)
    )
    x = torch.where(valid, ratio - scale, 0.0)[:, v][:, :, u].flatten(1)
    return relative @ problem.home[0], x.clamp(-LIMIT, LIMIT)


@torch.no_grad()
def compare(folder: Path) -> dict:
    """Energies, steps and Chamfer distances of the three solves on both backbones."""
    arm = arms(CONFIG, ["fine_32"])["fine_32"]
    case, row = load_case(folder), {"scene": folder.name}
    far = edges(arm.snap, case)
    cfg, model = settings(arm), roma().cuda()
    lattice(on=True)
    scene = SceneMatcher(model, size=arm.size, stride=arm.last, batch=arm.batch)
    similar = similarity(scene.encode(case.images))
    pairs = {b: chosen_pairs(arm, *case.geometry[b], similar) for b in BACKBONES}
    found = matched(arm, case.images, sorted(set().union(*pairs.values())), scene)
    del scene
    model.cpu()
    torch.cuda.empty_cache()
    for backbone, (depth, cameras) in case.geometry.items():
        mine = subset(found.to("cpu"), pairs[backbone], len(depth)).to("cuda")
        problem = GridProblem(case.images, cameras, depth, mine, cfg)
        behind = problem.energy(problem.home, torch.zeros_like(problem.knots.at_knot))
        row[f"{backbone}|behind"] = behind[1]
        starts = {
            "4": None,
            "60": None,
            "60 from truth": true_start(problem, depth, folder),
        }
        prior = prior_of(far, arm.snap, depth)
        for name, start in starts.items():
            steps = replace(cfg, gn_iters=int(name.split()[0]))
            out = grid_bundle_adjust(case.images, cameras, depth, mine, steps, start)
            sharp = snap_edges(
                out.depth.float(),
                prior.float(),
                radius=cfg.snap_radius,
                tau=cfg.snap_tau,
            )
            row[f"{backbone}|{name}"] = {
                "energy": [out.energy[0], out.energy[-1]],
                "steps": len(out.energy) - 1,
                "cm": case.score(out.cameras, sharp),
            }
    return row


def main() -> None:
    """Compare the solves on every scene of the splits; finished scenes are skipped."""
    OUT.mkdir(parents=True, exist_ok=True)
    for folder in (f for split in sys.argv[1:] for f in folders(split)):
        path = OUT / f"{folder.name}.json"
        if not path.is_file():
            path.write_text(json.dumps(compare(folder), indent=1))
        print(path.read_text(), flush=True)


if __name__ == "__main__":
    main()
