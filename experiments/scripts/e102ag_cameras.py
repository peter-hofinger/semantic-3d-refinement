"""E102ag: which of Déjà View's cameras is best: ray fit, its own RANSAC, or camera head.

Per train scene and camera source: focal error, pairwise rotation and translation-direction
error against the ground truth, and the Chamfer distance of the same depth lifted with it.

`uv run python -m experiments.scripts.e102ag_cameras`
"""

import json
from pathlib import Path

import numpy as np
import torch
from dvlt.common.constants import DataField
from dvlt.model_components import pose_enc_to_extri_intri
from torch import Tensor

from experiments.scripts.e102af_sweep import scorer
from experiments.scripts.e102af_train import ROOT, SCENES, STEM, rig_of
from src.backbone.dejaview import DejaViewBackbone
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth

from resdba.cameras import Cameras  # isort: skip


def head_cameras(
    backbone: DejaViewBackbone, views: Views, *, inverse: bool = False
) -> Cameras:
    """Cameras of the camera head, read as world to camera or `inverse`, integer pixel centres."""
    model, accelerator = backbone._load()  # noqa: SLF001 - the head's output is not exposed
    images = torch.from_numpy(views.images).permute(0, 3, 1, 2).float() / 255
    with torch.no_grad(), accelerator.autocast():
        raw = model.model({DataField.IMAGES: images[None].cuda()})
    pose, k = pose_enc_to_extri_intri(raw["pose_enc"].float(), images.shape[-2:])
    k = k[0].clone()
    k[:, :2, 2] -= 0.5
    last = torch.eye(4, device="cuda")[3].expand(len(k), 1, 4)
    pose = torch.cat((pose[0], last), 1).double()
    return Cameras(k, torch.linalg.inv(pose) if inverse else pose)


def angles(guess: Tensor, real: Tensor) -> tuple[float, float]:
    """Median pairwise rotation and translation-direction error in degrees."""
    relative = [
        (w[:, None] @ torch.linalg.inv(w)[None])[~torch.eye(len(w), dtype=torch.bool)]
        for w in (guess, real)
    ]
    turn = relative[0][:, :3, :3].mT @ relative[1][:, :3, :3]
    cos = (turn.diagonal(dim1=1, dim2=2).sum(-1) - 1) / 2
    ways = [torch.nn.functional.normalize(r[:, :3, 3], dim=-1) for r in relative]
    way = (ways[0] * ways[1]).sum(-1)
    return tuple(float(c.clamp(-1, 1).arccos().rad2deg().median()) for c in (cos, way))


def main() -> None:
    """Print every scene and the medians."""
    backbone, rows = DejaViewBackbone(), []
    for scene in SCENES:
        folder = next(ROOT.glob(f"{scene}_cam_*"))
        views = Views.load(folder / f"{STEM}.npz")
        score = scorer(views, GroundTruth.load(folder / f"gt_{STEM}.npz"))
        geometry = Geometry.load(folder / f"dejaview_k16_{STEM}.npz")
        depth, fit = rig_of(geometry)
        k = torch.from_numpy(geometry.intrinsics).cuda().clone()
        k[:, :2, 2] -= 0.5
        ransac = Cameras(
            k, torch.linalg.inv(torch.from_numpy(geometry.cam_to_world).cuda().double())
        )
        real = torch.linalg.inv(torch.from_numpy(views.cam_to_world).double())
        focal = views.intrinsics[:, [0, 1], [0, 1]]
        row: dict = {"scene": scene}
        for name, rig in (
            ("ray fit", fit),
            ("RANSAC", ransac),
            ("head", head_cameras(backbone, views)),
            ("head inverted", head_cameras(backbone, views, inverse=True)),
        ):
            off = 100 * np.abs(rig.k[:, [0, 1], [0, 1]].cpu().numpy() / focal - 1)
            row[name] = [
                float(np.median(off)),
                *angles(rig.world_to_cam.cpu().double(), real),
                score(rig, depth),
            ]
        rows.append(row)
        print(
            scene,
            {n: [round(x, 3) for x in v] for n, v in row.items() if n != "scene"},
            flush=True,
        )
    for name in ("ray fit", "RANSAC", "head", "head inverted"):
        x = np.array([r[name] for r in rows])
        print(
            name,
            "focal %, rotation deg, direction deg, Chamfer cm: median",
            np.median(x, 0).round(3),
            "mean",
            x.mean(0).round(3),
        )
    Path("runs/e102ag_cameras.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
