"""E102n: run `refinement.silhouette` with gsplat on prepared scenes.

Runs in `data/third_party/gsplat/.venv` (Python 3.10, torch 2.4.1, gsplat 1.5.3), called
by `e102n_run`; it loads `src/refinement/silhouette.py` by path, so the solver is the
tested one. Before any scene it checks gsplat's pixel convention and that its gradient
to the camera poses matches finite differences.
"""

import argparse
import importlib.util
import json
import time
from pathlib import Path
from types import ModuleType

import numpy as np
import torch

DEVICE = "cuda"


def load_module(path: Path) -> ModuleType:
    """Import one source file without its package."""
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check(sil: ModuleType, render: object) -> dict:
    """Assert the pixel convention and the pose gradient on a few Gaussians."""
    h, w, f, z = 63, 84, 70.0, 2.0
    k = torch.tensor([[f, 0, 41.5], [0, f, 31.0], [0, 0, 1.0]], device=DEVICE)[None]
    u, v = 57, 21
    mean = torch.tensor([[(u - 41.5) / f * z, (v - 31.0) / f * z, z]], device=DEVICE)
    radius = torch.full((1,), z / f, device=DEVICE)
    opacity = torch.full((1,), 0.9, device=DEVICE)
    colour = torch.tensor([[[0.0, 1.0]]], device=DEVICE)
    pose = torch.eye(4, device=DEVICE)[None]

    def column(shift: torch.Tensor) -> torch.Tensor:
        moved = pose.clone()
        moved[0, 0, 3] = shift
        cameras = sil.stack_cameras(moved, k)
        image = render(mean, radius, opacity, colour, cameras, (h, w))[0, ..., 1]
        grid = torch.arange(w, device=DEVICE, dtype=image.dtype)
        return (image * grid).sum() / image.sum()

    cameras = sil.stack_cameras(pose, k)
    image = render(mean, radius, opacity, colour, cameras, (h, w))[0, ..., 1]
    row, col = divmod(int(image.argmax()), w)
    assert (row, col) == (v, u), f"Gaussian of pixel {(u, v)} renders at {(col, row)}"
    shift = torch.zeros((), device=DEVICE, requires_grad=True)
    column(shift).backward()
    step = torch.tensor(2e-3, device=DEVICE)
    with torch.no_grad():
        numeric = (column(step) - column(-step)) / (2 * step)
    analytic = float(shift.grad)
    assert abs(analytic - float(numeric)) < 0.1 * abs(float(numeric)), (
        f"pose gradient {analytic} vs finite differences {float(numeric)}"
    )
    return {"pose_gradient": analytic, "finite_difference": float(numeric)}


def main() -> None:
    """Refine every `--inputs` file into `--out`, with times and peak memory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module", type=Path, required=True)
    parser.add_argument("--settings", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sil = load_module(args.module)
    cfg = sil.Settings(**json.loads(args.settings.read_text()))
    render = sil.gsplat_renderer(cfg)
    record = {"check": check(sil, render), "scenes": {}}
    print(record["check"], flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    for path in args.inputs:
        data = np.load(path)
        depth, k, poses, masks = (
            torch.from_numpy(data[name]).to(DEVICE)
            for name in ("depth", "k", "world_to_cam", "masks")
        )
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        out = sil.refine(depth, k, poses, masks, render, cfg)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        arrays = {name: value.cpu().numpy() for name, value in out.items()}
        np.savez_compressed(args.out / path.name, seconds=seconds, **arrays)
        history = arrays["history"]
        record["scenes"][path.stem] = {
            "seconds": seconds,
            "peak_gb": torch.cuda.max_memory_allocated() / 2**30,
            "kept": float(arrays["keep"].mean()),
            "loss": [
                float(history[0]),
                float(history[cfg.pose_steps - 1]),
                float(history[-1]),
            ],
        }
        print(path.stem, record["scenes"][path.stem], flush=True)
    (args.out / "fit.json").write_text(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
