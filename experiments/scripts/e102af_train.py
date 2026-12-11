"""E102af: prepare the calibration scenes: views, backbone geometry and RoMa v2 matches.

`PYTHONPATH=data/third_party/loopmap uv run python -m experiments.scripts.e102af_train`
"""

import time
from pathlib import Path

import torch

from experiments.scripts.e102ae_matching import match, ranked_pairs
from experiments.scripts.e102af_loopmap_hq import Best
from src.backbone.dejaview import DejaViewBackbone
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.hypersim.config import load_config
from src.loaders.hypersim.prepare import build
from src.loaders.hypersim.scene import HypersimScene
from src.refinement.cameras import Cameras as RepoCameras
from src.refinement.multiview import scene_from_geometry
from src.refinement.roma_matches import load_roma

from resdba import ResDBAConfig  # isort: skip - on the path after the imports above
from resdba.cameras import Cameras, covisibility
from resdba.matches import Matches

ROOT = Path("data/processed/hypersim_train")
STEM = "views_n20_uniform_504"
SCENES = (
    "ai_001_005", "ai_004_002", "ai_006_006", "ai_008_002", "ai_010_006", "ai_013_007",
    "ai_017_003", "ai_023_007", "ai_027_008", "ai_032_005", "ai_037_008", "ai_047_008",
)  # fmt: skip
SIZE = 512


def rig_of(geometry: Geometry) -> tuple[torch.Tensor, Cameras]:
    """Depth and pinhole cameras of a backbone's geometry, on the GPU."""
    scene = scene_from_geometry(geometry)
    rig = RepoCameras.from_centres(scene.k, scene.rotation, scene.center)
    return scene.depth.cuda(), Cameras(scene.k.cuda(), rig.world_to_cam.cuda())


def main() -> None:
    """Write whatever is missing."""
    cfg = load_config(Path("configs/hypersim.yaml"))
    train = cfg.scenes(["train"])
    folders = {s: ROOT / f"{s}_{train[s]}" for s in SCENES}
    for scene, folder in folders.items():
        path = folder / f"{STEM}.npz"
        if not path.is_file():
            raw = HypersimScene(cfg.data_root, cfg.metadata_root, scene, train[scene])
            views, truth = build(raw, cfg.prepare)
            views.save(path)
            truth.save(path.with_name(f"gt_{STEM}.npz"))
    for make, name in ((DejaViewBackbone, "dejaview_k16"), (Best, "loopmap768")):
        missing = [
            f for f in folders.items() if not (f[1] / f"{name}_{STEM}.npz").is_file()
        ]
        backbone = make() if missing else None
        for scene, folder in missing:
            extra = (scene,) if name == "loopmap768" else ()
            views = Views.load(folder / f"{STEM}.npz")
            backbone.predict(views, *extra).save(folder / f"{name}_{STEM}.npz")
            print(folder, name, flush=True)
        del backbone
        torch.cuda.empty_cache()
    model, settings = load_roma(), ResDBAConfig()
    for folder in folders.values():
        images = (
            torch.from_numpy(Views.load(folder / f"{STEM}.npz").images).cuda().float()
            / 255
        )
        for name in ("dejaview_k16", "loopmap768"):
            path = folder / f"matches{SIZE}_{name}_{STEM}.pt"
            if path.is_file():
                continue
            depth, rig = rig_of(Geometry.load(folder / f"{name}_{STEM}.npz"))
            pairs = ranked_pairs(
                covisibility(depth, rig, settings.covis_depth).cpu(), 19
            )
            begin = time.perf_counter()
            found = match(model, images, pairs, SIZE, settings)
            seconds = time.perf_counter() - begin
            fields = {f: getattr(found, f) for f in Matches.__dataclass_fields__}
            torch.save({"matches": fields, "pairs": pairs, "seconds": seconds}, path)
            print(path, len(pairs), len(found), f"{seconds:.1f} s", flush=True)


if __name__ == "__main__":
    main()
