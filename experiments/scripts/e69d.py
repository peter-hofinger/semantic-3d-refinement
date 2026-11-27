"""E69d (issue #69): data, timing, training and output of the coarse-to-fine generator.

`prep <cfg> <split|scene>...`  caches every scene's grid, inputs and all-view targets (CPU)
`profile <cfg> <scene>`        times loading and a training step, separately (rung 2)
`train <cfg> <rung>`           trains one rung; TensorBoard events, losses, scores, model
                               and the generated clouds go to runs/e69d/<rung>/
`clouds <cfg> <rung> <split>`  writes a rung's clouds for `cloud_eval`, in Deja View's frame

Inputs are Deja View's pixels of the 20 views, lifted along its pinhole fit (`rays:
pinhole`) and mapped into the world by the evaluation's alignment (Umeyama of its
pixels onto the 20-view GT pixels, `labeled.align_output`); the targets come from all
frames of the trajectory (`coarse_fine.all_view_gt`).
"""

import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.tensorboard import SummaryWriter

from src.analysis.scene_eval import git_hash
from src.evaluation.labeled import align_output, ground_truth_cloud
from src.geometry import Geometry
from src.loaders.ground_truth import GroundTruth
from src.loaders.hypersim.config import load_config
from src.loaders.hypersim.scene import HypersimScene
from src.loaders.views import Views
from src.refinement.coarse_fine import (
    CHILDREN,
    CoarseFine,
    GridScene,
    all_view_gt,
    build_scene,
    chamfer_cm,
    generate,
    init_bias,
    load_scene,
    losses,
    save_scene,
    to_device,
)
from src.refinement.multiview import points_from_rays, scene_from_geometry

DEVICE = torch.device("cuda")


def scenes_of(cfg: dict, items: list[str]) -> list[str]:
    """Scene folders of split names or scene folders."""
    hs = load_config(Path(cfg["split_file"]))
    out = []
    for item in items:
        if item in hs.splits:
            out += [f"{s}_{c}" for s, c in hs.scenes([item]).items()]
        else:
            out.append(item)
    return out


def prep_scene(cfg: dict, name: str) -> dict:
    """Cache one scene; return its counts."""
    folder = Path(cfg["root"]) / name
    views = Views.load(folder / f"{cfg['views']}.npz")
    gt20 = GroundTruth.load(folder / f"gt_{cfg['views']}.npz")
    geometry = Geometry.load(folder / f"{cfg['backbone']}_{cfg['views']}.npz")
    scene = scene_from_geometry(geometry)
    pixels = points_from_rays(scene.depth.double(), scene.rays.double()).numpy()
    truth = ground_truth_cloud(
        gt20.depth,
        gt20.instance_ids,
        gt20.classes,
        views.intrinsics,
        views.cam_to_world,
    )
    align = align_output(truth, pixels)[2]
    sr = align[:3, :3]
    world = pixels.reshape(-1, 3) @ sr.T + align[:3, 3]
    rays = scene.rays[..., 3:].double().numpy().reshape(-1, 3) @ sr.T
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    hs_cfg = load_config(Path(cfg["split_file"]))
    base, camera = name.rsplit("_cam_", 1)
    hs = HypersimScene(hs_cfg.data_root, hs_cfg.metadata_root, base, f"cam_{camera}")
    t0 = time.perf_counter()
    gt = all_view_gt(hs, cfg["gt_cell"])
    t_gt = time.perf_counter() - t0
    grid = build_scene(
        world,
        views.images.reshape(-1, 3) / 255.0,
        np.log(geometry.confidence.reshape(-1).astype(np.float64)),
        rays,
        gt,
        resolution=cfg["resolution"],
    )
    save_scene(grid, folder / f"{cfg['cache']}.npz")
    np.save(folder / f"{cfg['cache']}_align.npy", align)
    n_vox = int(np.prod(grid.dims))
    return {
        "scene": name,
        "dims": list(grid.dims),
        "cell_cm": 100 * grid.cell,
        "points_in": len(grid.feats),
        "points_total": len(world),
        "voxels_in": len(grid.voxels),
        "gt_points": len(gt),
        "gt_in_grid": len(grid.gt),
        "gt_voxels": len(grid.gt_voxels),
        "gt_children": len(grid.gt_children),
        "coarse_rate": len(grid.gt_voxels) / n_vox,
        "child_rate": len(grid.gt_children) / (CHILDREN * len(grid.gt_voxels)),
        "max_points_per_voxel": int((grid.cu[1:] - grid.cu[:-1]).max()),
        "gt_seconds": t_gt,
    }


def build_model(cfg: dict, rates: tuple[float, float]) -> CoarseFine:
    """Return the rung-0 model, biases at the base rates of the training scenes."""
    torch.manual_seed(cfg["seed"])
    model = CoarseFine(cfg["width"], tuple(cfg["widths"]), cfg["heads"])
    init_bias(model, *rates)
    return model.to(DEVICE)


def base_rates(scenes: list[GridScene]) -> tuple[float, float]:
    """Mean coarse and child occupancy rate of scenes."""
    coarse = np.mean([len(s.gt_voxels) / np.prod(s.dims) for s in scenes])
    child = np.mean(
        [len(s.gt_children) / (CHILDREN * len(s.gt_voxels)) for s in scenes]
    )
    return float(coarse), float(child)


def profile(cfg: dict, name: str) -> None:
    """Print load, transfer, forward+backward and optimizer times of one scene."""
    path = Path(cfg["root"]) / name / f"{cfg['cache']}.npz"
    t0 = time.perf_counter()
    scene = load_scene(path)
    t_load = time.perf_counter() - t0
    t0 = time.perf_counter()
    dev = to_device(scene, DEVICE)
    torch.cuda.synchronize()
    t_move = time.perf_counter() - t0
    model = build_model(cfg, base_rates([scene]))
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    params = sum(p.numel() for p in model.parameters())
    times = []
    for _ in range(12):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss = losses(model, dev)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        loss["total"].backward()
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        opt.step()
        torch.cuda.synchronize()
        times.append((t1 - t0, t2 - t1, time.perf_counter() - t2))
    fwd, bwd, step = np.median(np.array(times[2:]), 0) * 1000
    peak = torch.cuda.max_memory_allocated() / 2**30
    print(
        f"{name}: {params} parameters, grid {scene.dims}, {len(scene.feats)} points; "
        f"load {t_load * 1000:.0f} ms (from disk, once per scene), to GPU "
        f"{t_move * 1000:.0f} ms; forward {fwd:.0f} ms, backward {bwd:.0f} ms, "
        f"Adam {step:.1f} ms, step {fwd + bwd + step:.0f} ms; peak {peak:.2f} GiB"
    )


def score(model: CoarseFine, scene: GridScene) -> dict[str, float]:
    """Chamfer of the generated cloud against the all-view GT, and its size."""
    model.eval()
    points = generate(model, scene).cpu().numpy()
    model.train()
    return chamfer_cm(points, scene.gt.cpu().numpy()) | {"points": len(points)}


def rung_scenes(cfg: dict, rung: dict) -> tuple[list[str], list[str]]:
    """Train and val scene folders of a rung (only scenes with a cache)."""
    root = Path(cfg["root"])
    cached = [
        n
        for n in scenes_of(cfg, ["train"])
        if (root / n / f"{cfg['cache']}.npz").is_file()
    ]
    train = rung["train"]
    if isinstance(train, int):
        train = (
            cached
            if train == 0
            else [cached[round(i * len(cached) / train)] for i in range(train)]
        )
    val = scenes_of(cfg, ["val"]) if rung["val"] else []
    return train, val


def train(cfg: dict, rung_name: str) -> None:
    """Train one rung; log every step; save scores, model and clouds."""
    rung = cfg["rungs"][rung_name]
    out = Path(cfg["output_dir"]) / rung_name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(
        yaml.safe_dump({"config": cfg, "rung": rung_name, "git": git_hash()})
    )
    names, val_names = rung_scenes(cfg, rung)
    root = Path(cfg["root"])
    load = lambda n: to_device(load_scene(root / n / f"{cfg['cache']}.npz"), DEVICE)  # noqa: E731
    scenes = [load(n) for n in names]
    vals = [load_scene(root / n / f"{cfg['cache']}.npz") for n in val_names]
    model = build_model(cfg, base_rates(scenes))
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    writer = SummaryWriter(out)
    rng = random.Random(cfg["seed"])  # noqa: S311 - picks a val scene, not a secret
    log = []
    print(
        f"{rung_name}: {len(names)} train, {len(val_names)} val scenes, "
        f"{sum(p.numel() for p in model.parameters())} parameters"
    )
    t_start = time.perf_counter()
    for step in range(rung["steps"] + 1):
        i = step % len(scenes)
        if step % cfg["eval_every"] == 0:
            row = {"step": step, "seconds": time.perf_counter() - t_start}
            for n, s in zip(names[:3], scenes[:3], strict=False):
                row[n] = score(model, s)
                writer.add_scalar(f"chamfer_cm/{n}", row[n]["chamfer_cm"], step)
            log.append(row)
            print(json.dumps(row))
        if step == rung["steps"]:
            break
        opt.zero_grad(set_to_none=True)
        terms = losses(model, scenes[i])
        terms["total"].backward()
        opt.step()
        for k, v in terms.items():
            writer.add_scalar(f"train/{k}", float(v), step)
        if vals:
            with torch.no_grad():
                vterms = losses(model, to_device(rng.choice(vals), DEVICE))
            for k, v in vterms.items():
                writer.add_scalar(f"val/{k}", float(v), step)
    writer.close()
    torch.save(model.state_dict(), out / "model.pt")
    (out / "scores.json").write_text(json.dumps(log, indent=1))


def main() -> None:
    """Dispatch a command; see the module docstring."""
    command, cfg_path, *args = sys.argv[1:]
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    if command == "prep":
        for name in scenes_of(cfg, args):
            print(json.dumps(prep_scene(cfg, name)), flush=True)
    elif command == "profile":
        profile(cfg, args[0])
    elif command == "train":
        train(cfg, args[0])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
