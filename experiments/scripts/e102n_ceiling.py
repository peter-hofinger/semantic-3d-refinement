"""E102n: what any silhouette pruning could reach, without an optimizer.

  uv run python -m experiments.scripts.e102n_ceiling --splits dev
  uv run python -m experiments.scripts.e102n_ceiling --splits val \
      --root data/processed/hypersim_val

A pixel violates the silhouettes in a view if its point is within `TOLERANCE` of the
nearest point of the pixel it falls in and that pixel carries another instance id.
Removes from Deja View the pixels violating at least n views (SAM 3 or ground-truth ids)
and scores them as `scene_eval`, next to the density cut without ids keeping as many.
Per cut it prints the mean Chamfer and on how many scenes it beats Deja View and the
density cut; and, of Deja View's bad (> 5 cm from the ground truth) and good (< 2 cm)
pixels, the share that violates any view at all.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.spatial import cKDTree

from src.analysis.filters import instance_voxel_density, keep_top, ranks
from src.analysis.scene_eval import VOCABULARIES, load_inputs, split_scenes
from src.evaluation.labeled import score_output
from src.refinement import silhouette as sil
from src.refinement.cameras import Cameras, lift

TOLERANCE = 0.02
VIEWS_NEEDED = (1, 3)
BAD, GOOD = 0.05, 0.02  # m


def violations(
    depth: torch.Tensor, cameras: Cameras, ids: torch.Tensor
) -> torch.Tensor:
    """Return per pixel (V, H, W) the number of views whose mask its point violates."""
    world = lift(depth, cameras).reshape(-1, 3)
    own, size = ids.flatten(), tuple(depth.shape[1:])
    count = torch.zeros_like(own)
    for pose, k, mask in zip(cameras.world_to_cam, cameras.k, ids, strict=True):
        pixel, z, inside = sil.landing(world, pose, k, size)
        near = sil.z_buffer(pixel, z, inside, size[0] * size[1])
        seen = inside & (z <= near[pixel] * (1 + TOLERANCE))
        count += (seen & (mask.flatten()[pixel] != own)).long()
    return count.reshape(depth.shape)


def main() -> None:
    """Print the mean Chamfer, kept share and scene wins of every cut."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="+", default=["dev"])
    parser.add_argument("--root", help="folder of the cached inputs")
    args = parser.parse_args()
    splits = args.splits
    raw = yaml.safe_load(Path("configs/eval_hypersim.yaml").read_text())
    raw["root"] = args.root or raw["root"]
    device = torch.device("cuda")
    evaluated = list(VOCABULARIES[raw["vocabulary"]])
    rows: dict[str, list[tuple[float, float]]] = {}
    seen: dict[str, list[tuple[float, float]]] = {}
    for name in [n for s in split_scenes(raw, splits).values() for n in s]:
        inputs = load_inputs(raw, name, device)
        scene = inputs.scene
        cameras = Cameras.from_centres(scene.k, scene.rotation, scene.center)
        points = lift(scene.depth, cameras).double().cpu().numpy()
        density = instance_voxel_density(
            points,
            scene.depth.cpu().numpy(),
            scene.k.cpu().numpy(),
            np.full_like(inputs.labels.instance_ids, sil.NONE),
        )
        cuts = {"Deja View": np.ones(points.shape[:3], dtype=bool)}
        align = score_output(inputs.truth, points, inputs.labels, evaluated)["align"]
        pixels = inputs.truth.pixels
        aligned = points[pixels] @ align[:3, :3].T + align[:3, 3]
        error = cKDTree(inputs.truth.points).query(aligned, workers=-1)[0]
        for label, found in (
            ("SAM 3", inputs.labels.instance_ids),
            ("GT ids", inputs.gt.instance_ids),
        ):
            ids = np.where(found < 0, sil.NONE, found).astype(np.int64)
            count = violations(scene.depth, cameras, torch.from_numpy(ids).to(device))
            any_view = (count > 0).cpu().numpy()[pixels]
            seen.setdefault(label, []).append(
                (any_view[error > BAD].mean(), any_view[error < GOOD].mean())
            )
            for needed in VIEWS_NEEDED:
                keep = (count < needed).cpu().numpy()
                cuts[f"{label}, violates >= {needed}"] = keep
                cuts[f"density, same share ({label} >= {needed})"] = keep_top(
                    ranks(density), float(keep.mean())
                )
        for label, keep in cuts.items():
            cut = np.where(keep[..., None], points, np.nan)
            scores = score_output(inputs.truth, cut, inputs.labels, evaluated)
            rows.setdefault(label, []).append((scores["chamfer_cm"], keep.mean()))
    table(rows)
    print("| ids | bad violating % | good violating % |\n|---|---|---|")
    for label, values in seen.items():
        bad, good = 100 * np.mean(values, 0)
        print(f"| {label} | {bad:.1f} | {good:.1f} |")


def table(rows: dict[str, list[tuple[float, float]]]) -> None:
    """Print every cut's mean Chamfer, kept share and the scenes it wins."""
    head = "| cut | Chamfer cm | kept % | beats Deja View | beats density |"
    print(head + "\n|---|---|---|---|---|")
    base = np.array(rows["Deja View"])[:, 0]
    for label, values in rows.items():
        chamfer, kept = np.array(values).T
        wins = f"{(chamfer < base).sum()}/{len(base)}"
        other = "-"
        if "violates" in label:
            ids, needed = label.split(", violates >= ")
            density = np.array(rows[f"density, same share ({ids} >= {needed})"])[:, 0]
            other = f"{(chamfer < density).sum()}/{len(base)}"
        print(
            f"| {label} | {chamfer.mean():.3f} | {100 * kept.mean():.0f} | {wins} "
            f"| {other} |"
        )


if __name__ == "__main__":
    main()
