"""E102a: two checks behind the result, on one scene (default the bedroom).

1. Energy at the truth. The photometric energy of the ground truth's depth and cameras
   against Déjà View's, on the same source views: if the energy does not separate the
   two, minimising it has no reason to move towards the truth.
2. Reference. `--reference DIR` runs the autoresearch repo's `train_cd.py::photo_ba` at
   commit ce70e8b (the code the protocol says wins over its text) and our `refine` on
   the same tensors and compares the share of snapped pixels, the photometric energy
   before and after, the segment table, depth, poses and focal. DIR holds `train.py`,
   `prepare.py` and `train_cd.py` of that commit (`git show ce70e8b:<file>`); only the
   inputs the reference reads from its own caches (DepthPro, MoGe-3, SAM 2.1) are
   replaced by ours.

  PYTHONPATH=. uv run python -m experiments.scripts.e102a_checks --reference DIR
"""

import argparse
import dataclasses
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from experiments.scripts.e102a_run import (
    BEDROOM,
    load_scene,
    method_config,
    segment_ids,
)
from src.loaders.ground_truth import GroundTruth
from src.loaders.views import Views
from src.refinement.photo_ba import (
    photometric_energy,
    refine,
    segment_table,
    source_views,
)

PROTOCOL = {
    "depth": "seg", "grid": 2, "steps": 150, "levels": "2,1", "cost": "l1",
    "tex_sigma": 0.0, "lr_K": 0.001, "lr_d": 0.001, "w_prior": 100.0,
    "dense_add": True, "w_tan": 1.0, "normal_src": "moge3", "edge": "target",
    "w_edge": 0.3,
}  # fmt: skip


def energy_at_truth(raw: dict, name: str, device: torch.device) -> None:
    """Print the photometric energy of Déjà View and of the ground truth."""
    folder = Path(raw["root"]) / name
    gt = GroundTruth.load(folder / f"gt_{raw['views']}.npz")
    views = Views.load(folder / f"{raw['views']}.npz")
    inputs, _ = load_scene(raw, name, device)
    depth = torch.from_numpy(gt.depth).to(device)
    depth = torch.where(depth > 0, depth, inputs.depth)  # the few pixels without a hit
    k = torch.from_numpy(views.intrinsics).float().to(device)
    k[:, :2, 2] -= 0.5  # COLMAP's pixel centres at +0.5 to ours at integers
    poses = torch.from_numpy(views.cam_to_world).float().to(device)
    src = source_views(inputs.depth, inputs.k, inputs.cam_to_world, 4)
    energies = {
        "Déjà View": (inputs.depth, inputs.k, inputs.cam_to_world),
        "ground truth": (depth, k, poses),
    }
    for label, (d, kk, pp) in energies.items():
        e = photometric_energy(d, kk, pp, inputs.gray, src, 0.5)
        print(f"{name}: photometric energy at {label}: {float(e):.4f}")


def against_reference(
    raw: dict, name: str, device: torch.device, directory: Path
) -> None:
    """Run the reference photo_ba and ours on the same tensors and print the differences."""
    sys.path.insert(0, str(directory))
    import train_cd as reference  # noqa: PLC0415 - the reference lives in `directory`

    folder = Path(raw["root"]) / name
    inputs, _ = load_scene(raw, name, device)
    segments = segment_ids(raw, folder, "sam2", tuple(inputs.depth.shape)).to(device)
    inputs = dataclasses.replace(inputs, segments=segments)
    images = np.load(folder / f"{raw['views']}.npz")["images"]
    rgb = torch.from_numpy(images).float().div(255).permute(0, 3, 1, 2).to(device)
    scene = {
        "depth": inputs.depth, "poses": inputs.cam_to_world, "intrinsics": inputs.k,
        "conf": inputs.confidence, "rgb": rgb, "scene_id": name,
    }  # fmt: skip
    reference.depthpro = lambda _scene: inputs.prior_depth
    reference.moge_normals = lambda _scene: inputs.normals
    reference._segments = lambda _scene, _seg: segments  # noqa: SLF001
    torch.manual_seed(0)
    theirs = reference.photo_ba(scene, **PROTOCOL)
    stats = reference.STATS
    torch.manual_seed(0)
    ours = refine(inputs, method_config(raw, raw["arms"][3]))
    print(
        f"snapped share: reference {stats['edge_frac']:.5f}, ours {ours.log['edge_share']:.5f}"
    )
    print(
        f"energy raw: reference {stats['E_full_raw']:.5f}, ours {ours.log['photo_raw']:.5f}"
    )
    print(
        f"energy final: reference {stats['E_full_ba']:.5f}, ours {ours.log['photo_final']:.5f}"
    )
    table = reference._seg_table_ids(scene, "sam2", 200)  # noqa: SLF001
    print("segment table equal:", bool((table == segment_table(segments, 200)).all()))
    relative = (ours.depth - theirs["depth"]).abs() / theirs["depth"]
    print(
        f"depth relative difference: mean {float(relative.mean()):.4f}, max {float(relative.max()):.3f}"
    )
    print(
        f"depth change against Déjà View, reference {float(((theirs['depth'] - inputs.depth).abs() / inputs.depth).mean()):.4f}, "
        f"ours {float(((ours.depth - inputs.depth).abs() / inputs.depth).mean()):.4f}"
    )
    print(
        f"pose max abs difference {float((ours.cam_to_world - theirs['poses']).abs().max()):.4f} m, "
        f"intrinsics {float((ours.k - theirs['K']).abs().max()):.3f} px"
    )


def main() -> None:
    """Run the checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cfg", type=Path, default=Path("configs/e102a_photo_ba.yaml"))
    parser.add_argument("--scene", default=BEDROOM)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    raw = yaml.safe_load(args.cfg.read_text())
    torch.set_float32_matmul_precision(raw["matmul_precision"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    energy_at_truth(raw, args.scene, device)
    if args.reference is not None:
        against_reference(raw, args.scene, device, args.reference)


if __name__ == "__main__":
    main()
