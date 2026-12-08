"""VGGT-Omega (facebookresearch/vggt-omega) as a Backbone, plus a command to run it.

VGGT-Omega (Wang et al., arXiv 2605.15195) predicts per view a z-depth, its confidence
and a camera (pose and fields of view, principal point at the image centre) in one
forward pass. It is DMap's default start (E102m).

It runs at its "balanced" 512 setting, 448 x 592 for 4:3 images, resized by PIL's
bicubic filter as its own loader does. Depth and confidence are read back at the input
pixels' centres by nearest neighbour (`loopmap.to_geometry`).

Code and weights are under the FAIR Noncommercial Research License: the code is the
submodule (39a0cb8) of data/third_party/romaomega, the weights are gated and live in the
Hugging Face cache.

  PYTHONPATH=data/third_party/romaomega/third_party/vggtomega \
      uv run python -m src.backbone.vggt_omega <views.npz>
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image

from src.backbone.loopmap import to_geometry
from src.geometry import Geometry
from src.loaders import Views

log = logging.getLogger(__name__)

CHECKPOINT = "facebook/VGGT-Omega"
REVISION = "1041e80fc0e911235d3426b0a3d9a81075111a53"
FILE = "vggt_omega_1b_512.pt"
GRID = (448, 592)  # height, width: 28 x 37 patches of 16 px


@dataclass
class VGGTOmegaBackbone:
    """Runs the released VGGT-Omega weights; they load on first use."""

    _model: Any = field(default=None, init=False, repr=False)

    def predict(self, views: Views) -> Geometry:
        """Predict depth, confidence and cameras at the views' resolution."""
        height, width = views.images.shape[1:3]
        assert height * 4 == width * 3, f"not 4:3: {width}x{height}"
        from vggt_omega.models import VGGTOmega  # noqa: PLC0415 - optional third party
        from vggt_omega.utils.pose_enc import encoding_to_camera  # noqa: PLC0415

        if self._model is None:
            path = hf_hub_download(CHECKPOINT, FILE, revision=REVISION)
            model = VGGTOmega()
            model.load_state_dict(torch.load(path, map_location="cpu"))
            self._model = model.cuda().eval()
        images = np.stack(
            [
                Image.fromarray(image).resize(GRID[::-1], Image.Resampling.BICUBIC)
                for image in views.images
            ]
        )
        images = torch.from_numpy(images).permute(0, 3, 1, 2).float().cuda() / 255
        with torch.inference_mode():
            out = self._model(images)
            extrinsics, intrinsics = encoding_to_camera(out["pose_enc"], GRID)
        world_to_cam = np.tile(np.eye(4), (len(images), 1, 1))
        world_to_cam[:, :3] = extrinsics[0].double().cpu().numpy()
        k = intrinsics[0].double().cpu().numpy()
        k[:, :2, 2] -= 0.5  # the principal point is the image centre, W / 2 and H / 2
        return to_geometry(
            out["depth"][0, ..., 0].cpu().numpy(),
            k,
            np.linalg.inv(world_to_cam),
            (height, width),
            out["depth_conf"][0].cpu().numpy(),
        )


def main() -> None:
    """Run VGGT-Omega on prepared views and save the geometry next to them."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("views", type=Path, nargs="+", help="prepared views (.npz)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    backbone = VGGTOmegaBackbone()
    for path in args.views:
        views = Views.load(path)
        geometry = backbone.predict(views)
        out = path.with_name(f"vggtomega_{path.stem}.npz")
        geometry.save(out)
        log.info("%s -> %s", views.scene_id, out)


if __name__ == "__main__":
    main()
