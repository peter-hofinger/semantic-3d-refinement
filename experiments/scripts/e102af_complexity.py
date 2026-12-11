"""E102af: time and memory of every stage against the number of views.

The living room's 100-frame trajectory, uniformly subsampled, so that more views cover
the same room more densely and nearly every pair overlaps: the worst case.

`uv run python -m experiments.scripts.e102af_complexity`
"""

import dataclasses
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from experiments.scripts.e102ae_matching import match, ranked_pairs
from experiments.scripts.e102ae_rethink import CFG, FIELDS, joint
from src.backbone.dejaview import DejaViewBackbone
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.hypersim.config import load_config
from src.loaders.hypersim.prepare import build
from src.loaders.hypersim.scene import HypersimScene
from src.refinement.cameras import Cameras as RepoCameras
from src.refinement.multiview import scene_from_geometry
from src.refinement.roma_matches import load_roma

from resdba.cameras import Cameras, covisibility  # isort: skip
from resdba.dense_gn import dense_gauss_newton  # isort: skip
from resdba.matches import Matches  # isort: skip
from resdba.schur_ba import sparse_bundle_adjust  # isort: skip

OUT = Path("runs/e102af_complexity")
COUNTS = (5, 10, 20, 30, 40, 60, 80, 100)
MATCH_LIMIT = 60  # all pairs of more views do not fit the main memory


@dataclasses.dataclass
class Loaded:
    """What the joint solver reads of a scene."""

    images: torch.Tensor
    matches: Matches


def measured(fn: Callable[[], Any]) -> tuple[Any, dict]:
    """Return fn's result, seconds and peak GPU gigabytes; None if memory ran out."""
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    begin = time.perf_counter()
    try:
        out = fn()
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        return None, {"seconds": None, "gb": None}
    torch.cuda.synchronize()
    seconds = time.perf_counter() - begin
    return out, {"seconds": seconds, "gb": torch.cuda.max_memory_allocated() / 1e9}


def main() -> None:
    """Measure every view count, smallest first."""
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config(Path("configs/hypersim.yaml"))
    raw = HypersimScene(cfg.data_root, cfg.metadata_root, "ai_010_007", "cam_00")
    log: dict = {}
    backbone = DejaViewBackbone()
    for count in COUNTS:
        path = OUT / f"dejaview_{count}.npz"
        views, _ = build(raw, dataclasses.replace(cfg.prepare, num_frames=count))
        views.save(OUT / f"views_{count}.npz")
        if count == COUNTS[0]:
            backbone.predict(views)
        geometry, row = measured(lambda v=views: backbone.predict(v))
        log[count] = {"Déjà View": row}
        print(count, "Déjà View", row, flush=True)
        if geometry is None:
            break
        geometry.save(path)
    backbone._model = None  # noqa: SLF001 - frees the GPU
    torch.cuda.empty_cache()
    model = load_roma()
    for count in [c for c in log if (OUT / f"dejaview_{c}.npz").is_file()]:
        if count > MATCH_LIMIT:
            continue
        scene = scene_from_geometry(Geometry.load(OUT / f"dejaview_{count}.npz"))
        given = RepoCameras.from_centres(scene.k, scene.rotation, scene.center)
        depth = scene.depth.cuda()
        pose = given.world_to_cam.cuda().double()
        u, _, vt = torch.linalg.svd(pose[:, :3, :3])
        pose[:, :3, :3] = u @ vt
        rig = Cameras(scene.k.cuda().float(), pose)
        loaded = Views.load(OUT / f"views_{count}.npz").images
        images = torch.from_numpy(loaded).cuda().float() / 255
        fractions, log[count]["covisibility"] = measured(
            lambda d=depth, r=rig: covisibility(d, r, CFG.covis_depth).cpu()
        )
        pairs = ranked_pairs(fractions, count - 1)
        found, log[count]["matching"] = measured(
            lambda i=images, p=pairs: match(model, i, p, 512, CFG)
        )
        log[count]["pairs"], log[count]["matches"] = len(pairs), len(found)
        model.cpu()
        stages = {
            "stage 1": lambda: sparse_bundle_adjust(rig, depth, gpu(found), CFG),
            "stage 2": lambda: dense_gauss_newton(images, rig, depth, gpu(found), CFG),
            "joint": lambda: joint(Loaded(images, gpu(found)), rig, depth),
        }
        for name, fn in stages.items():
            if any(r.get(name, {}).get("seconds", 0) is None for r in log.values()):
                continue
            _, log[count][name] = measured(fn)
        model.cuda()
        print(count, log[count], flush=True)
        (OUT / "complexity.json").write_text(json.dumps(log, indent=1))


def gpu(found: Matches) -> Matches:
    """Copy matches to the GPU."""
    return Matches(*(getattr(found, f).cuda() for f in FIELDS))


if __name__ == "__main__":
    main()
