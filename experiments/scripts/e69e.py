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
import math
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
    SIDE,
    ChildScene,
    FineStage,
    batch_of,
    build_scene,
    chamfer_cm,
    child_keys,
    color_jitter_batch,
    dv_child_means_in_parents,
    dv_points_of,
    eval_losses,
    generate,
    init_bias,
    load_scene,
    losses,
    member,
    octahedral_transform,
    oracle_points,
    points_of,
    random_octahedral,
    random_windows,
    save_scene,
    subset,
    to_device,
    trivial_losses,
    window_batches,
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


def resolve_scenes(
    cfg: dict,
    spec: list[str],
    count: int | None = None,
    exclude: list[str] | None = None,
) -> list[str]:
    """Expand splits, drop any excluded scenes, and optionally take the first `count`."""
    drop = set(exclude or ())
    names = [n for n in scenes_of(cfg, spec) if n not in drop]
    return names[: int(count)] if count is not None else names


def frame_points(scene: HypersimScene, names: list[str]) -> Iterator[np.ndarray]:
    """World points of each named frame's GT pixels at full size."""
    k, _ = scene.intrinsics()
    for frame in scene.frames():
        if frame.name in names:
            _, depth, _ = frame_ground_truth(scene.load_labels(frame.frame_id), k)
            yield lift(depth.astype(np.float64), k, frame.cam_to_world)[depth > 0]


def scene_arrays(cfg: dict, name: str) -> dict[str, np.ndarray]:
    """Deja View's points, views, colours, log confidences, rays; GT in its frame."""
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
    return {
        "points": raw.reshape(-1, 3),
        "view": np.repeat(np.arange(v), h * w),
        "color": views.images.reshape(-1, 3) / 255.0,
        "log_conf": np.log(geo.confidence.reshape(-1).astype(np.float64)),
        "rays": rays,
        "gt": gt,
        "align": align,
    }


def prep_scene(cfg: dict, name: str) -> dict:
    """Cache one scene; return its counts and timings."""
    t0 = time.perf_counter()
    folder = Path(cfg["root"]) / name
    arrays = scene_arrays(cfg, name)
    raw, gt = arrays["points"], arrays["gt"]
    t_load = time.perf_counter() - t0
    scene = build_scene(**arrays, resolution=cfg["resolution"])
    save_scene(scene, folder / f"{cfg['cache']}.npz")
    parents = len(scene.parents)
    return {
        "scene": name,
        "dims": list(scene.dims),
        "cell_cm": 100 * scene.cell * scale_of(scene),
        "points": len(raw),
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
        dropout=float(cfg.get("dropout", 0.0)),
        use_child_stats=bool(cfg.get("child_stats", False)),
    )
    init_bias(model, rate)
    return model.to(DEVICE)


def score(
    model: FineStage,
    scene: ChildScene,
    budget: int,
    *,
    threshold: float = 0.0,
    min_per_parent: int = 0,
) -> dict[str, float]:
    """Chamfer (cm & child units) of the generated cloud vs oracle, and its size."""
    model.eval()
    points = (
        generate(
            model, scene, budget, threshold=threshold, min_per_parent=min_per_parent
        )
        .cpu()
        .numpy()
    )
    model.train()
    oracle = oracle_points(scene).cpu().numpy()
    scale = scale_of(scene)
    res = chamfer_cm(points, oracle, scale)
    child_cm = 100.0 * scene.cell * scale / SIDE
    return res | {
        "chamfer_child": res["chamfer_cm"] / child_cm,
        "cell_cm": 100.0 * scene.cell * scale,
        "points": len(points),
    }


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
        | {
            k: v
            for k, v in rung.items()
            if k in cfg
            or k in {"steps", "windows", "val", "val_every", "train_count", "exclude"}
        }
        | (overrides or {})
    )
    out = Path(cfg["output_dir"]) / rung_name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(
        yaml.safe_dump({"config": cfg, "rung": rung_name, "git": git_hash()})
    )
    root = Path(cfg["root"])
    names = resolve_scenes(
        cfg, rung["train"], rung.get("train_count"), rung.get("exclude")
    )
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
    val_names = resolve_scenes(cfg, rung["val"]) if "val" in rung else []
    val_scenes = [load_scene(root / n / f"{cfg['cache']}.npz") for n in val_names]
    rate = float(np.mean([len(s.keys) / (CHILDREN * len(s.parents)) for s in scenes]))
    model = build_model(cfg, rate)
    lr_base = float(cfg["lr"])
    lr_schedule = str(cfg.get("lr_schedule", "constant"))
    warmup = int(cfg.get("warmup_steps", 200))
    min_ratio = float(cfg.get("min_lr_ratio", 0.01))
    opt = torch.optim.AdamW(
        model.parameters(), lr=lr_base, weight_decay=float(cfg.get("weight_decay", 0.0))
    )
    writer = SummaryWriter(out)
    gen = torch.Generator().manual_seed(cfg["seed"])
    rng = random.Random(cfg["seed"])  # noqa: S311 - picks a scene, not a secret
    val_gen = torch.Generator().manual_seed(cfg["seed"] + 1)
    val_rng = random.Random(cfg["seed"] + 1)  # noqa: S311 - picks a val scene
    aug_gen = torch.Generator().manual_seed(cfg["seed"] + 2)
    augment = bool(cfg.get("augment", False))
    jitter = float(cfg.get("color_jitter", 0.0))
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"{rung_name}: {len(names)} train, {len(val_names)} val, {n_params} params, rate {rate:.4f}"
    )
    log, t_start, best_val = [], time.perf_counter(), math.inf
    steps = int(cfg["steps"])
    val_every = int(cfg.get("val_every", 10))
    for step in range(steps + 1):
        if step % cfg["eval_every"] == 0 or step == steps:
            row: dict = {"step": step, "seconds": time.perf_counter() - t_start}
            for n, s in zip(names[:3], scenes[:3], strict=False):
                s_dev = to_device(s, DEVICE)
                row[n] = score(model, s_dev, cfg["budget"])
                if step == steps:
                    row[n]["loss"] = eval_losses(model, s_dev, cfg["budget"])
                writer.add_scalar(f"chamfer_cm/{n}", row[n]["chamfer_cm"], step)
            if val_scenes:
                val_rows = {}
                for vn, vs in zip(val_names, val_scenes, strict=True):
                    s_dev = to_device(vs, DEVICE)
                    val_rows[vn] = score(model, s_dev, cfg["budget"]) | {
                        "loss": eval_losses(model, s_dev, cfg["budget"])
                    }
                finite_ch = [
                    r["chamfer_cm"]
                    for r in val_rows.values()
                    if math.isfinite(r["chamfer_cm"])
                ]
                finite_cc = [
                    r["chamfer_child"]
                    for r in val_rows.values()
                    if math.isfinite(r["chamfer_child"])
                ]
                val_summary = {
                    "total": float(
                        np.mean([r["loss"]["total"] for r in val_rows.values()])
                    ),
                    "child": float(
                        np.mean([r["loss"]["child"] for r in val_rows.values()])
                    ),
                    "dist": float(
                        np.mean([r["loss"]["dist"] for r in val_rows.values()])
                    ),
                    "chamfer_cm_mean": (
                        float(np.mean(finite_ch))
                        if len(finite_ch) == len(val_names)
                        else math.inf
                    ),
                    "chamfer_cm_median": (
                        float(np.median(finite_ch))
                        if len(finite_ch) == len(val_names)
                        else math.inf
                    ),
                    "chamfer_child_mean": (
                        float(np.mean(finite_cc))
                        if len(finite_cc) == len(val_names)
                        else math.inf
                    ),
                    "finite_scenes": len(finite_ch),
                }
                row["val"], row["val_summary"] = val_rows, val_summary
                for k in ("total", "child", "dist"):
                    writer.add_scalar(f"val_full/{k}", val_summary[k], step)
                if math.isfinite(val_summary["chamfer_cm_mean"]):
                    writer.add_scalar(
                        "val_full/chamfer_cm_mean", val_summary["chamfer_cm_mean"], step
                    )
                    writer.add_scalar(
                        "val_full/chamfer_child_mean",
                        val_summary["chamfer_child_mean"],
                        step,
                    )
                if val_summary["total"] < best_val:
                    best_val = val_summary["total"]
                    torch.save(model.state_dict(), out / "best_model.pt")
            log.append(row)
            summary_print = {k: v for k, v in row.items() if k != "val"}
            print(json.dumps(summary_print), flush=True)
        if step == steps:
            break
        if lr_schedule == "cosine":
            if step < warmup:
                lr_now = lr_base * (step + 1) / max(warmup, 1)
            else:
                prog = min(1.0, (step - warmup) / max(steps - warmup, 1))
                lr_now = lr_base * (
                    min_ratio
                    + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))
                )
            for pg in opt.param_groups:
                pg["lr"] = lr_now
        scene_name = rng.choice(names)
        scene = to_device(scenes[names.index(scene_name)], DEVICE)
        b = batch_of(scene, random_windows(scene, cfg["budget"], gen).to(DEVICE))
        opt.zero_grad(set_to_none=True)
        if augment:
            occ, where = member(child_keys(scene, b.parent).reshape(-1), scene.keys)
            perm, sign = random_octahedral(aug_gen)
            st, pt, ps, tgt_aug = octahedral_transform(
                scene.stats[b.parent],
                scene.points[b.point],
                b.pos,
                scene.targets[where[occ]],
                perm,
                sign,
            )
            st, pt = color_jitter_batch(st, pt, jitter, aug_gen)
            terms = losses(
                *model(scene, b, stats=st, points=pt, pos=ps),
                scene,
                b,
                targets=tgt_aug,
            )
        else:
            terms = losses(*model(scene, b), scene, b)
        terms["total"].backward()
        opt.step()
        for k, v in terms.items():
            writer.add_scalar(f"train/{k}", float(v.detach()), step)
        writer.add_scalar(
            f"train_scene/{scene_name}", float(terms["total"].detach()), step
        )
        if val_scenes and step % val_every == 0:
            vn = val_rng.choice(val_names)
            vs = to_device(val_scenes[val_names.index(vn)], DEVICE)
            vb = batch_of(vs, random_windows(vs, cfg["budget"], val_gen).to(DEVICE))
            model.eval()
            with torch.no_grad():
                vterms = losses(*model(vs, vb), vs, vb)
            model.train()
            for k, v in vterms.items():
                writer.add_scalar(f"val/{k}", float(v), step)
    writer.close()
    torch.save(model.state_dict(), out / "model.pt")
    (out / "scores.json").write_text(json.dumps(log, indent=1))


def ablate(cfg: dict, rung_name: str, overrides: dict | None = None) -> None:
    """Measure full-scene loss before and after removing point tokens and parent stats."""
    rung = cfg["rungs"][rung_name]
    cfg = (
        cfg
        | {
            k: v
            for k, v in rung.items()
            if k in cfg
            or k in {"steps", "windows", "val", "val_every", "train_count", "exclude"}
        }
        | (overrides or {})
    )
    out = Path(cfg["output_dir"]) / rung_name
    root = Path(cfg["root"])
    names = resolve_scenes(
        cfg, rung["train"], rung.get("train_count"), rung.get("exclude")
    )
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


def _mean_se_med(vals: list[float]) -> dict[str, float]:
    """Mean, standard error of the mean, and median of finite float values."""
    arr = np.asarray(vals, dtype=np.float64)
    se = float(arr.std(ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
    return {
        "mean": float(arr.mean()),
        "se": se,
        "median": float(np.median(arr)),
    }


def baselines(cfg: dict, items: list[str]) -> None:
    """Compute trivial constant loss and raw Deja View baselines on `items`."""
    root = Path(cfg["root"])
    names = scenes_of(cfg, items)
    if "rate" in cfg:
        rate = float(cfg["rate"])
    else:
        train_names = scenes_of(cfg, ["train"])
        train_paths = [root / n / f"{cfg['cache']}.npz" for n in train_names]
        if all(p.exists() for p in train_paths):
            rate = float(
                np.mean(
                    [
                        len(s.keys) / (CHILDREN * len(s.parents))
                        for p in train_paths
                        for s in [load_scene(p)]
                    ]
                )
            )
        else:
            rate = 0.23
    per_scene = {}
    for n in names:
        s = load_scene(root / n / f"{cfg['cache']}.npz")
        scale = scale_of(s)
        cell_cm = 100.0 * s.cell * scale
        child_cm = cell_cm / SIDE
        oracle = oracle_points(s).numpy()
        triv = trivial_losses(s, rate)
        dv_win = chamfer_cm(dv_points_of(s, parents_only=False).numpy(), oracle, scale)
        dv_par = chamfer_cm(dv_points_of(s, parents_only=True).numpy(), oracle, scale)
        dv_mean = chamfer_cm(dv_child_means_in_parents(s).numpy(), oracle, scale)
        for d in (dv_win, dv_par, dv_mean):
            d["chamfer_child"] = d["chamfer_cm"] / child_cm
        per_scene[n] = {
            "cell_cm": cell_cm,
            "parents": len(s.parents),
            "parents_without_points": float((s.stats[:, 1] > 0).float().mean()),
            "trivial": triv,
            "dv_in_windows": dv_win,
            "dv_in_parents": dv_par,
            "dv_child_means": dv_mean,
        }
    summary = {
        "rate": rate,
        "n_scenes": len(names),
        "trivial_total": _mean_se_med(
            [r["trivial"]["total"] for r in per_scene.values()]
        ),
        "trivial_child": _mean_se_med(
            [r["trivial"]["child"] for r in per_scene.values()]
        ),
        "trivial_dist": _mean_se_med(
            [r["trivial"]["dist"] for r in per_scene.values()]
        ),
        "dv_in_windows_cm": _mean_se_med(
            [r["dv_in_windows"]["chamfer_cm"] for r in per_scene.values()]
        ),
        "dv_in_parents_cm": _mean_se_med(
            [r["dv_in_parents"]["chamfer_cm"] for r in per_scene.values()]
        ),
        "dv_in_parents_child": _mean_se_med(
            [r["dv_in_parents"]["chamfer_child"] for r in per_scene.values()]
        ),
        "dv_child_means_cm": _mean_se_med(
            [r["dv_child_means"]["chamfer_cm"] for r in per_scene.values()]
        ),
        "dv_child_means_child": _mean_se_med(
            [r["dv_child_means"]["chamfer_child"] for r in per_scene.values()]
        ),
    }
    print(json.dumps({"summary": summary, "scenes": per_scene}, indent=1), flush=True)


def eval_cmd(
    cfg: dict, rung_name: str, items: list[str], overrides: dict | None = None
) -> None:
    """Evaluate a trained checkpoint (loss, Chamfer, zero-input ablation) on `items`."""
    rung = cfg["rungs"][rung_name]
    cfg = (
        cfg
        | {
            k: v
            for k, v in rung.items()
            if k in cfg
            or k in {"steps", "windows", "val", "val_every", "train_count", "exclude"}
        }
        | (overrides or {})
    )
    out = Path(cfg["output_dir"]) / rung_name
    root = Path(cfg["root"])
    train_names = resolve_scenes(
        cfg, rung["train"], rung.get("train_count"), rung.get("exclude")
    )
    rate = float(
        np.mean(
            [
                len(s.keys) / (CHILDREN * len(s.parents))
                for n in train_names
                for s in [load_scene(root / n / f"{cfg['cache']}.npz")]
            ]
        )
    )
    ckpt = str(cfg.get("ckpt", "model.pt"))
    threshold = float(cfg.get("threshold", 0.0))
    min_per_parent = int(cfg.get("min_per_parent", 0))
    model = build_model(cfg, rate)
    model.load_state_dict(torch.load(out / ckpt, map_location=DEVICE))
    eval_names = scenes_of(cfg, items)
    per_scene = {}
    for n in eval_names:
        s_dev = to_device(load_scene(root / n / f"{cfg['cache']}.npz"), DEVICE)
        zeroed = zero_inputs(s_dev)
        base_loss = eval_losses(model, s_dev, cfg["budget"])
        abl_loss = eval_losses(model, zeroed, cfg["budget"])
        sc = score(
            model,
            s_dev,
            cfg["budget"],
            threshold=threshold,
            min_per_parent=min_per_parent,
        )
        abl_sc = score(
            model,
            zeroed,
            cfg["budget"],
            threshold=threshold,
            min_per_parent=min_per_parent,
        )
        rel = 100.0 * (abl_loss["total"] - base_loss["total"]) / base_loss["total"]
        per_scene[n] = sc | {
            "loss": base_loss,
            "ablated": abl_loss,
            "ablated_chamfer_cm": abl_sc["chamfer_cm"],
            "rel_increase_pct": rel,
        }
    summary = {
        "rung": rung_name,
        "ckpt": ckpt,
        "threshold": threshold,
        "min_per_parent": min_per_parent,
        "n_scenes": len(eval_names),
        "total": _mean_se_med([r["loss"]["total"] for r in per_scene.values()]),
        "child": _mean_se_med([r["loss"]["child"] for r in per_scene.values()]),
        "dist": _mean_se_med([r["loss"]["dist"] for r in per_scene.values()]),
        "chamfer_cm": _mean_se_med([r["chamfer_cm"] for r in per_scene.values()]),
        "chamfer_child": _mean_se_med([r["chamfer_child"] for r in per_scene.values()]),
        "rel_increase_pct": _mean_se_med(
            [r["rel_increase_pct"] for r in per_scene.values()]
        ),
    }
    print(json.dumps({"summary": summary, "scenes": per_scene}, indent=1), flush=True)


@torch.no_grad()
def calibrate(
    cfg: dict, rung_name: str, items: list[str], overrides: dict | None = None
) -> None:
    """Sweep generation (threshold, min_per_parent) on `items` (e.g. `dev`)."""
    rung = cfg["rungs"][rung_name]
    cfg = (
        cfg
        | {
            k: v
            for k, v in rung.items()
            if k in cfg
            or k in {"steps", "windows", "val", "val_every", "train_count", "exclude"}
        }
        | (overrides or {})
    )
    out = Path(cfg["output_dir"]) / rung_name
    root = Path(cfg["root"])
    train_names = resolve_scenes(
        cfg, rung["train"], rung.get("train_count"), rung.get("exclude")
    )
    rate = float(
        np.mean(
            [
                len(s.keys) / (CHILDREN * len(s.parents))
                for n in train_names
                for s in [load_scene(root / n / f"{cfg['cache']}.npz")]
            ]
        )
    )
    ckpt = str(cfg.get("ckpt", "best_model.pt"))
    if not (out / ckpt).exists():
        ckpt = "model.pt"
    model = build_model(cfg, rate)
    model.load_state_dict(torch.load(out / ckpt, map_location=DEVICE))
    model.eval()
    cal_names = scenes_of(cfg, items)
    cached = []
    for n in cal_names:
        s_dev = to_device(load_scene(root / n / f"{cfg['cache']}.npz"), DEVICE)
        logits, pts, keys = [], [], []
        for sel in window_batches(s_dev, cfg["budget"]):
            b = batch_of(s_dev, sel.to(s_dev.parents.device))
            lg, pt = model(s_dev, b)
            logits.append(lg.cpu())
            pts.append(pt.cpu())
            keys.append(child_keys(s_dev, b.parent).cpu())
        cached.append(
            (
                n,
                load_scene(root / n / f"{cfg['cache']}.npz"),
                torch.cat(logits),
                torch.cat(pts),
                torch.cat(keys),
                oracle_points(s_dev).cpu().numpy(),
                scale_of(s_dev),
            )
        )
    sweep = []
    for mpp in (0, 1):
        for thr in (-1.5, -1.2, -1.0, -0.8, -0.6, -0.4, -0.2, 0.0):
            ch_cm, ch_child = [], []
            for _n, sc_cpu, lg, pt, ky, oracle, scale in cached:
                keep = lg > thr
                if mpp > 0 and len(lg) > 0:
                    need = keep.sum(1) < mpp
                    if need.any():
                        idx = lg.topk(mpp, dim=1).indices
                        top = torch.zeros_like(keep).scatter_(
                            1, idx, torch.ones_like(idx, dtype=torch.bool)
                        )
                        keep = keep | (top & need[:, None])
                cloud = points_of(sc_cpu, ky[keep], pt[keep]).numpy()
                res = chamfer_cm(cloud, oracle, scale)
                child_cm = 100.0 * sc_cpu.cell * scale / SIDE
                ch_cm.append(res["chamfer_cm"])
                ch_child.append(res["chamfer_cm"] / child_cm)
            sweep.append(
                {
                    "threshold": thr,
                    "min_per_parent": mpp,
                    "chamfer_cm_mean": float(np.mean(ch_cm)),
                    "chamfer_cm_median": float(np.median(ch_cm)),
                    "chamfer_child_mean": float(np.mean(ch_child)),
                }
            )
    best = min(sweep, key=lambda r: r["chamfer_cm_mean"])
    print(
        json.dumps(
            {
                "rung": rung_name,
                "ckpt": ckpt,
                "items": items,
                "best": best,
                "sweep": sweep,
            },
            indent=1,
        ),
        flush=True,
    )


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
    elif command == "baselines":
        baselines(cfg, args)
    elif command == "eval":
        eval_cmd(cfg, args[0], args[1:], overrides=overrides)
    elif command == "calibrate":
        calibrate(cfg, args[0], args[1:], overrides=overrides)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
