"""E69e (issue #69): the fine stage on oracle parents, `src/refinement/voxel_children.py`.

Any argument key=value overrides that setting of the config.
`prep <cfg> <split|scene>...`  caches every scene's tokens and targets (CPU)
`profile <cfg> <scene>`        times loading, packing, forward, backward and Adam (rung 2)
`train <cfg> <rung>`           trains one rung; TensorBoard events, scores, config and
                               model go to <output_dir>/<rung>/

Inputs are Deja View's pixels of the 20 views lifted by its raw ray map in its own
frame; the GT (the 20 views' depth at full size, every pixel) is mapped into that frame
by the inverse of the evaluation's Umeyama Sim(3) on the pixels (`align_output`).
"""

import json
import random
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.tensorboard import SummaryWriter

from src.analysis.scene_eval import git_hash
from src.evaluation.labeled import align_output, ground_truth_cloud, lift
from src.geometry import Geometry
from src.loaders.ground_truth import GroundTruth
from src.loaders.hypersim.config import load_config
from src.loaders.hypersim.prepare import frame_ground_truth
from src.loaders.hypersim.scene import HypersimScene
from src.loaders.views import Views
from src.refinement.voxel_children import (
    CHILDREN,
    ChildScene,
    FineStage,
    batch_of,
    build_scene,
    chamfer_cm,
    eval_losses,
    generate,
    init_bias,
    load_scene,
    losses,
    oracle_points,
    random_windows,
    save_scene,
    subset,
    to_device,
    zero_inputs,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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


def frame_points(scene: HypersimScene, names: list[str]) -> Iterator[np.ndarray]:
    """World points of each named frame's GT pixels at full size."""
    k, _ = scene.intrinsics()
    for frame in scene.frames():
        if frame.name in names:
            _, depth, _ = frame_ground_truth(scene.load_labels(frame.frame_id), k)
            yield lift(depth.astype(np.float64), k, frame.cam_to_world)[depth > 0]


def prep_scene(cfg: dict, name: str) -> dict:
    """Cache one scene; return its counts and timings."""
    t0 = time.perf_counter()
    folder = Path(cfg["root"]) / name
    views = Views.load(folder / f"{cfg['views']}.npz")
    gt504 = GroundTruth.load(folder / f"gt_{cfg['views']}.npz")
    geo = Geometry.load(folder / f"{cfg['backbone']}_{cfg['views']}.npz")
    assert geo.ray_origins is not None
    assert geo.ray_directions is not None
    raw = geo.ray_origins + geo.depth[..., None] * geo.ray_directions
    raw = raw.astype(np.float64)
    assert np.isfinite(raw).all()
    truth = ground_truth_cloud(
        gt504.depth,
        gt504.instance_ids,
        gt504.classes,
        views.intrinsics,
        views.cam_to_world,
    )
    align = align_output(truth, raw)[2]
    back = np.linalg.inv(align)
    hs_cfg = load_config(Path(cfg["split_file"]))
    base, camera = name.rsplit("_cam_", 1)
    hs = HypersimScene(hs_cfg.data_root, hs_cfg.metadata_root, base, f"cam_{camera}")
    gt = np.concatenate(list(frame_points(hs, list(views.names))))
    gt = gt @ back[:3, :3].T + back[:3, 3]
    v, h, w = geo.depth.shape
    rays = geo.ray_directions.reshape(-1, 3).astype(np.float64)
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    t_load = time.perf_counter() - t0
    scene = build_scene(
        raw.reshape(-1, 3),
        np.repeat(np.arange(v), h * w),
        views.images.reshape(-1, 3) / 255.0,
        np.log(geo.confidence.reshape(-1).astype(np.float64)),
        rays,
        gt,
        align,
        resolution=cfg["resolution"],
    )
    save_scene(scene, folder / f"{cfg['cache']}.npz")
    parents = len(scene.parents)
    return {
        "scene": name,
        "dims": list(scene.dims),
        "cell_cm": 100 * scene.cell * scale_of(scene),
        "points": len(raw.reshape(-1, 3)),
        "points_in_windows": len(scene.points),
        "gt_pixels": len(gt),
        "parents": parents,
        "windows": len(scene.windows),
        "children_occupied": len(scene.keys),
        "child_rate": len(scene.keys) / (CHILDREN * parents),
        "tokens": int(CHILDREN * parents + len(scene.points)),
        "parents_without_points": float((scene.stats[:, 1] > 0).float().mean()),
        "seconds_load": t_load,
        "seconds_total": time.perf_counter() - t0,
    }


def scale_of(scene: ChildScene) -> float:
    """Metres per unit of Deja View's frame: the alignment's scale."""
    return float(torch.linalg.det(scene.align[:3, :3]) ** (1 / 3))


def build_model(cfg: dict, rate: float) -> FineStage:
    """Build a config's fine stage, its child logit at the base rate."""
    torch.manual_seed(cfg["seed"])
    model = FineStage(
        cfg["width"],
        cfg["heads"],
        cfg["layers"],
        cfg["wavelengths"],
        recompute=cfg["recompute"],
    )
    init_bias(model, rate)
    return model.to(DEVICE)


def score(model: FineStage, scene: ChildScene, budget: int) -> dict[str, float]:
    """Chamfer (cm) of the generated cloud against the oracle cloud, and its size."""
    model.eval()
    points = generate(model, scene, budget).cpu().numpy()
    model.train()
    oracle = oracle_points(scene).cpu().numpy()
    return chamfer_cm(points, oracle, scale_of(scene)) | {"points": len(points)}


def profile(cfg: dict, name: str, steps: int = 12) -> None:
    """Print the median time of each stage of a training step, and the peak memory."""
    t0 = time.perf_counter()
    cpu = load_scene(Path(cfg["root"]) / name / f"{cfg['cache']}.npz")
    t_load = time.perf_counter() - t0
    model = build_model(cfg, 0.2)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    gen = torch.Generator().manual_seed(0)
    times = {k: [] for k in ("transfer", "pack", "forward", "backward", "adam")}

    def lap(key: str, t: float) -> float:
        torch.cuda.synchronize()
        now = time.perf_counter()
        times[key].append(now - t)
        return now

    for _ in range(steps):
        t = time.perf_counter()
        scene = to_device(cpu, DEVICE)
        t = lap("transfer", t)
        b = batch_of(scene, random_windows(scene, cfg["budget"], gen).to(DEVICE))
        t = lap("pack", t)
        opt.zero_grad(set_to_none=True)
        terms = losses(*model(scene, b), scene, b)
        t = lap("forward", t)
        terms["total"].backward()
        t = lap("backward", t)
        opt.step()
        lap("adam", t)
    ms = {k: 1000 * float(np.median(v[2:])) for k, v in times.items()}
    print(
        json.dumps(
            {"load_s": t_load, "tokens": int(b.cu[-1])}
            | {f"{k}_ms": v for k, v in ms.items()}
            | {"step_ms": sum(ms.values()) - ms["transfer"]}
            | {"peak_gib": torch.cuda.max_memory_allocated() / 2**30}
        )
    )


def train(cfg: dict, rung_name: str, overrides: dict | None = None) -> None:
    """Train one rung on random windows of one scene per step; log every step."""
    rung = cfg["rungs"][rung_name]
    cfg = (
        cfg
        | {k: v for k, v in rung.items() if k in cfg or k in {"steps", "windows"}}
        | (overrides or {})
    )
    out = Path(cfg["output_dir"]) / rung_name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(
        yaml.safe_dump({"config": cfg, "rung": rung_name, "git": git_hash()})
    )
    root = Path(cfg["root"])
    names = rung["train"]
    scenes = [load_scene(root / n / f"{cfg['cache']}.npz") for n in names]
    if "windows" in cfg:  # a fixed random subset of each scene's windows (diagnostic)
        pick = torch.Generator().manual_seed(cfg["seed"])
        scenes = [
            subset(
                s,
                torch.randperm(len(s.windows), generator=pick)[: int(cfg["windows"])]
                .sort()
                .values,
            )
            for s in scenes
        ]
    rate = float(np.mean([len(s.keys) / (CHILDREN * len(s.parents)) for s in scenes]))
    model = build_model(cfg, rate)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    writer = SummaryWriter(out)
    gen = torch.Generator().manual_seed(cfg["seed"])
    rng = random.Random(cfg["seed"])  # noqa: S311 - picks a scene, not a secret
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{rung_name}: {len(names)} scenes, {n_params} parameters, rate {rate:.4f}")
    log, t_start = [], time.perf_counter()
    steps = int(cfg["steps"])
    for step in range(steps + 1):
        if step % cfg["eval_every"] == 0 or step == steps:
            row = {"step": step, "seconds": time.perf_counter() - t_start}
            for n, s in zip(names[:3], scenes[:3], strict=False):
                s_dev = to_device(s, DEVICE)
                row[n] = score(model, s_dev, cfg["budget"])
                if step == steps:
                    row[n]["loss"] = eval_losses(model, s_dev, cfg["budget"])
                writer.add_scalar(f"chamfer_cm/{n}", row[n]["chamfer_cm"], step)
            log.append(row)
            print(json.dumps(row), flush=True)
        if step == steps:
            break
        scene_name = rng.choice(names)
        scene = to_device(scenes[names.index(scene_name)], DEVICE)
        b = batch_of(scene, random_windows(scene, cfg["budget"], gen).to(DEVICE))
        opt.zero_grad(set_to_none=True)
        terms = losses(*model(scene, b), scene, b)
        terms["total"].backward()
        opt.step()
        for k, v in terms.items():
            writer.add_scalar(f"train/{k}", float(v.detach()), step)
        writer.add_scalar(
            f"train_scene/{scene_name}", float(terms["total"].detach()), step
        )
    writer.close()
    torch.save(model.state_dict(), out / "model.pt")
    (out / "scores.json").write_text(json.dumps(log, indent=1))


def ablate(cfg: dict, rung_name: str, overrides: dict | None = None) -> None:
    """Measure full-scene loss before and after removing point tokens and parent stats."""
    rung = cfg["rungs"][rung_name]
    cfg = (
        cfg
        | {k: v for k, v in rung.items() if k in cfg or k in {"steps", "windows"}}
        | (overrides or {})
    )
    out = Path(cfg["output_dir"]) / rung_name
    root = Path(cfg["root"])
    names = rung["train"]
    scenes = [load_scene(root / n / f"{cfg['cache']}.npz") for n in names]
    rate = float(np.mean([len(s.keys) / (CHILDREN * len(s.parents)) for s in scenes]))
    model = build_model(cfg, rate)
    model.load_state_dict(torch.load(out / "model.pt", map_location=DEVICE))
    results = {}
    for n, s in zip(names, scenes, strict=True):
        s_dev = to_device(s, DEVICE)
        base = eval_losses(model, s_dev, cfg["budget"])
        ablated = eval_losses(model, zero_inputs(s_dev), cfg["budget"])
        rel = 100.0 * (ablated["total"] - base["total"]) / base["total"]
        results[n] = {"base": base, "ablated": ablated, "rel_increase_pct": rel}
    (out / "ablation.json").write_text(json.dumps(results, indent=1))
    print(json.dumps(results, indent=1), flush=True)


def main() -> None:
    """Dispatch a command; see the module docstring."""
    command, cfg_path, *rest = sys.argv[1:]
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    args = [a for a in rest if "=" not in a]
    overrides = {}
    for item in (a for a in rest if "=" in a):  # key=value overrides a setting
        key, value = item.split("=", 1)
        overrides[key] = yaml.safe_load(value)
    cfg = cfg | overrides
    if command == "prep":
        for name in scenes_of(cfg, args):
            print(json.dumps(prep_scene(cfg, name)), flush=True)
    elif command == "profile":
        profile(cfg, args[0])
    elif command == "train":
        train(cfg, args[0], overrides=overrides)
    elif command == "ablate":
        ablate(cfg, args[0], overrides=overrides)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
