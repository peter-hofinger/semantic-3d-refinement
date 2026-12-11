"""E102ae: LoopMap's input size, source images and passes on dev, and what limits it.

`PYTHONPATH=data/third_party/loopmap uv run python -m experiments.scripts.e102ae_loopmap`
"""

import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F  # noqa: N812 - the usual name

from experiments.scripts.e102t_snap_dev import RUN_S_LM
from experiments.scripts.e102u_boil_snap import SceneCache, eval_cached, load_split
from src.backbone.loopmap import CHECKPOINT, REVISION, to_geometry
from src.refinement.cameras import Cameras

RAW = Path("data/hypersim/raw")
OUT = Path("runs/e102ae_rethink")
SETTINGS = {
    "512, from 504 px": (512, False),
    "512": (512, True),
    "576": (576, True),
    "640": (640, True),
    "768": (768, True),
    "896": (896, True),
}
PASSES = (2, 4, 8, 16, 32)


def originals(cache: SceneCache) -> np.ndarray:
    """The scene's frames at 1024 x 768."""
    scene = cache.name.split("_cam_")[0]
    frames = []
    for name in cache.inp.views.names:
        camera, frame = name.split("/")
        folder = RAW / scene / "images" / f"scene_{camera}_final_preview"
        frames.append(
            np.asarray(Image.open(folder / f"{frame}.tonemap.jpg").convert("RGB"))
        )
    return np.stack(frames)


def scored(
    cache: SceneCache, depth: np.ndarray, k: np.ndarray, pose: np.ndarray
) -> dict:
    """Aligned scores of depth under camera-to-world poses."""
    cuda = torch.device("cuda")
    world_to_cam = torch.from_numpy(np.linalg.inv(pose)).to(cuda).float()
    rig = Cameras(torch.from_numpy(k).to(cuda).float(), world_to_cam)
    found = torch.from_numpy(depth).to(cuda).float()
    scores = eval_cached(
        found, SceneCache(cache.name, cache.inp, rig, found, found, cache.gt_tree)
    )[0]
    return {key: float(value) for key, value in scores.items()}


def main() -> None:
    """Score every setting, then LoopMap's depth under true scale and true cameras."""
    from loopmap import LoopMapper  # noqa: PLC0415 - optional third party
    from loopmap.models.memory_efficient_inference import (  # noqa: PLC0415
        MemoryEfficientInference,
    )

    caches = load_split(RUN_S_LM, torch.device("cuda"))
    mapper = LoopMapper.from_pretrained(CHECKPOINT, revision=REVISION, device="cuda")
    mapper.model.memory_efficient_inference = MemoryEfficientInference()
    log: dict = {}
    for name, (wide, full) in SETTINGS.items():
        rows: dict[str, list] = {}
        for cache in caches:
            source = originals(cache) if full else cache.inp.views.images
            images = torch.from_numpy(source.copy()).permute(0, 3, 1, 2).float() / 255
            images = F.interpolate(
                images, (wide * 3 // 4, wide), mode="bicubic", antialias=True
            ).clamp(0, 1)
            views, size = cache.inp.views, cache.inp.views.images.shape[1:3]
            half = np.array([[0, 0, 0.5], [0, 0, 0.5], [0, 0, 0]], dtype=np.float32)
            torch.cuda.synchronize()
            begin = time.perf_counter()
            try:
                stop = mapper.loop(images).stop_step
                torch.cuda.synchronize()
                seconds = time.perf_counter() - begin
                result = mapper.loop(
                    images,
                    max_steps=32,
                    adaptive_stopping=False,
                    decode_steps=sorted({*PASSES, stop}),
                )
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                print(f"{name}: out of memory", flush=True)
                break
            for step, found in result.reconstructions.items():
                out = found.to_numpy()
                geometry = to_geometry(
                    out["depth"], out["intrinsics"], out["camera_to_world"], size
                )
                row = scored(
                    cache,
                    geometry.depth,
                    geometry.intrinsics - half,
                    geometry.cam_to_world,
                )
                truth = cache.inp.gt.depth
                valid = truth > 0
                ratio = np.where(valid, truth / geometry.depth, np.nan)
                scale = np.nanmedian(ratio, axis=(1, 2), keepdims=True).astype(
                    np.float32
                )
                row["true rig"] = scored(
                    cache,
                    geometry.depth * scale,
                    views.intrinsics - half,
                    views.cam_to_world,
                )["chamfer_cm"]
                row["truth"] = scored(
                    cache,
                    np.where(valid, truth, 1.0).astype(np.float32),
                    views.intrinsics - half,
                    views.cam_to_world,
                )["chamfer_cm"]
                labels = [f"{step} passes"] if step in PASSES else []
                if step == stop:
                    row |= {"stop": stop, "seconds": seconds}
                    labels.append("adaptive")
                for label in labels:
                    rows.setdefault(label, []).append({"scene": cache.name, **row})
            del result
        log[name] = rows
        for label, found in rows.items():
            print(
                f"{name:18s} {label:10s} {np.mean([r['chamfer_cm'] for r in found]):.3f} "
                f"{[round(r['chamfer_cm'], 2) for r in found]} median error "
                f"{np.mean([r['med_cm'] for r in found]):.2f} | true cameras, view scales "
                f"{np.mean([r['true rig'] for r in found]):.3f} | truth {np.mean([r['truth'] for r in found]):.3f} "
                f"{[(r['stop'], round(r['seconds'], 1)) for r in found if label == 'adaptive']}",
                flush=True,
            )
    (OUT / "loopmap.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
