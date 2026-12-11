"""E102af: LoopMap at its best dev setting: original images, 768 x 576, 8 passes.

Saves `loopmap768_views_n20_uniform_504.npz` beside the views of dev, val and the
calibration scenes and scores dev and val. The setting is E102ae's dev choice; 768 px is
above the 255,000 pixels an image LoopMap was trained on.

`PYTHONPATH=data/third_party/loopmap uv run python -m experiments.scripts.e102af_loopmap_hq`
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.spatial import cKDTree
from torch.nn import functional as F  # noqa: N812 - the usual name

from experiments.scripts.e102ae_loopmap import RAW, scored
from experiments.scripts.e102r_diagnostics import open_run
from experiments.scripts.e102t_snap_dev import RUN_S_LM
from experiments.scripts.e102u_boil_snap import SceneCache
from experiments.scripts.e102w_val_eval import RUN_VAL_LM
from src.analysis.scene_eval import load_inputs
from src.backbone.loopmap import CHECKPOINT, REVISION, to_geometry
from src.geometry import Geometry
from src.loaders import Views

STEM = "views_n20_uniform_504"
NAME = "loopmap768"
WIDE, PASSES = 768, 8


def frames(views: Views, scene: str) -> np.ndarray:
    """The views' images at 1024 x 768."""
    out = []
    for name in views.names:
        camera, frame = name.split("/")
        folder = RAW / scene / "images" / f"scene_{camera}_final_preview"
        out.append(
            np.asarray(Image.open(folder / f"{frame}.tonemap.jpg").convert("RGB"))
        )
    return np.stack(out)


class Best:
    """LoopMap at that setting."""

    def __init__(self) -> None:
        """Load the weights."""
        from loopmap import LoopMapper  # noqa: PLC0415 - optional third party
        from loopmap.models.memory_efficient_inference import (  # noqa: PLC0415
            MemoryEfficientInference,
        )

        self.mapper = LoopMapper.from_pretrained(
            CHECKPOINT, revision=REVISION, device="cuda"
        )
        self.mapper.model.memory_efficient_inference = MemoryEfficientInference()

    def predict(self, views: Views, scene: str) -> Geometry:
        """Geometry at the views' 504 x 378 pixels."""
        images = (
            torch.from_numpy(frames(views, scene)).permute(0, 3, 1, 2).float() / 255
        )
        images = F.interpolate(
            images, (WIDE * 3 // 4, WIDE), mode="bicubic", antialias=True
        )
        result = self.mapper.loop(
            images.clamp(0, 1), max_steps=PASSES, adaptive_stopping=False
        )
        out = result.primary.to_numpy()
        size = views.images.shape[1:3]
        return to_geometry(
            out["depth"], out["intrinsics"], out["camera_to_world"], size
        )


def main() -> None:
    """Predict dev and val and score them."""
    best, log = Best(), {}
    half = np.array([[0, 0, 0.5], [0, 0, 0.5], [0, 0, 0]], dtype=np.float32)
    for split, run_dir in (("dev", RUN_S_LM), ("val", RUN_VAL_LM)):
        run = open_run(run_dir)[0]
        rows = []
        for name in run["splits"][split]["scenes"]:
            inputs = load_inputs(run["config"], name, torch.device("cpu"))
            path = Path(run["config"]["root"]) / name / f"{NAME}_{STEM}.npz"
            if not path.is_file():
                best.predict(inputs.views, name.split("_cam_")[0]).save(path)
            new, old = (
                Geometry.load(path),
                Geometry.load(path.with_name(f"loopmap_{STEM}.npz")),
            )
            cache = SceneCache(
                name, inputs, None, None, None, cKDTree(inputs.truth.points)
            )
            row = {
                key: scored(cache, g.depth, g.intrinsics - half, g.cam_to_world)[
                    "chamfer_cm"
                ]
                for key, g in (("old", old), ("new", new))
            }
            rows.append({"scene": name, **row})
            print(split, name, {k: round(v, 2) for k, v in row.items()}, flush=True)
        log[split] = rows
        print(
            split,
            "mean",
            {k: round(float(np.mean([r[k] for r in rows])), 3) for k in ("old", "new")},
            "median",
            {
                k: round(float(np.median([r[k] for r in rows])), 3)
                for k in ("old", "new")
            },
            flush=True,
        )
    Path("runs/e102ae_rethink/loopmap_hq.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    sys.exit(main())
