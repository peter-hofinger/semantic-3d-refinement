"""E69f (issue #69): the coarse stage, `src/refinement/voxel_parents.py`.

Any argument key=value overrides that setting of the config.
`prep <cfg> <split|scene>...`  caches every scene's voxel inputs and occupied voxels (CPU)
`baseline <cfg> <split|scene>...`  scores Deja View's own voxels as the prediction
`profile <cfg> <scene>`        times input assembly, forward, backward and Adam (rung 2)
`train <cfg> <rung>`           trains one rung; TensorBoard events, scores, config and
                               model go to <output_dir>/<rung>/
`clouds <cfg> <rung> <split|scene>...`  writes per scene the clouds of the coarse stage
                               alone (`cloud_eval`'s `cloud` files): Deja View's points in the
                               predicted voxels, and those plus the centre of every predicted
                               voxel without a point
`ablate <cfg> <rung>`          scores a trained rung on its scenes as is, with every input
                               empty, and Deja View's own voxels (rung 4's input test)

Same frame, grid and GT as E69e (`experiments/scripts/e69e.py`, `scene_arrays`).
With `dino` > 0 (E69h) the inputs gain that many whitened DINOv2 PCA channels (twice as
many with `dino_spread`: mean and std over the views) and the fraction of views seeing
the voxel (`voxel_parents.project_features`), computed on the
GPU per step from the cached patch features; the 48 symmetries move them as scalars.
"""

import dataclasses
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.nn import functional as F  # noqa: N812
from torch.utils.tensorboard import SummaryWriter

from experiments.scripts.e69e import scale_of, scene_arrays, scenes_of
from src.analysis.scene_eval import git_hash
from src.backbone.dinov2 import Pca, load_patches, pca_path
from src.geometry import Geometry
from src.refinement.voxel_children import STATS, flat, unflat, voxel_of
from src.refinement.voxel_parents import (
    ParentScene,
    UNet3d,
    build_parents,
    dense_inputs,
    dense_target,
    init_bias,
    load_parents,
    octahedral,
    project_features,
    save_parents,
    scores,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def prep_scene(cfg: dict, name: str) -> dict:
    """Cache one scene; return its counts and timings."""
    t0 = time.perf_counter()
    scene = build_parents(**scene_arrays(cfg, name), resolution=cfg["resolution"])
    save_parents(scene, Path(cfg["root"]) / name / f"{cfg['cache']}.npz")
    voxels = int(np.prod(scene.dims))
    return {
        "scene": name,
        "dims": list(scene.dims),
        "cell_cm": 100 * scene.cell * scale_of(scene),
        "dv_voxels": len(scene.voxels),
        "gt_voxels": len(scene.parents),
        "gt_rate": len(scene.parents) / voxels,
        "seconds": time.perf_counter() - t0,
    }


@dataclasses.dataclass(frozen=True)
class Grid:
    """A cached scene and, with `dino`, its projected image features (float16, CPU).

    The features depend on nothing trained, so they are projected once per scene at load
    (100 ms on the GPU, two thirds of a step) and kept in pinned memory.
    """

    scene: ParentScene
    features: torch.Tensor | None  # (1, dino + 1, X, Y, Z)

    def inputs(self, device: torch.device) -> torch.Tensor:
        """Return the inputs (1, C, X, Y, Z): statistics, then image features if any."""
        x = dense_inputs(self.scene, device)
        if self.features is None:
            return x
        f = self.features.to(device, non_blocking=True).float()
        return torch.cat([x, f], 1)


def load(cfg: dict, name: str) -> Grid:
    """Load a cached scene; with `dino`, project its whitened DINOv2 PCA features."""
    folder = Path(cfg["root"]) / name
    s = load_parents(folder / f"{cfg['cache']}.npz")
    if not cfg.get("dino"):
        return Grid(s, None)
    pca = Pca.load(pca_path(Path(cfg["root"]), cfg["dino_cache"], cfg["dino_pca"]))
    patches = load_patches(
        Path(cfg["root"]), name, cfg["dino_cache"], cfg["views"], pca
    ).to(DEVICE)
    std = torch.from_numpy(pca.std).to(DEVICE)[:, None, None]
    patches = (patches.float() / std)[:, : cfg["dino"]]  # the leading components
    geo = Geometry.load(folder / f"{cfg['backbone']}_{cfg['views']}.npz")
    k, c2w = torch.from_numpy(geo.intrinsics), torch.from_numpy(geo.cam_to_world)
    f = project_features(
        s.lo, s.cell, s.dims, patches, k, c2w, geo.depth.shape[1:],
        spread=cfg["dino_spread"],
    )  # fmt: skip
    pinned = DEVICE.type == "cuda"
    return Grid(s, f.half().cpu().pin_memory() if pinned else f.half().cpu())


def baseline(cfg: dict, names: list[str]) -> None:
    """Score 'occupied iff Deja View has a point in the voxel' on each scene."""
    for name in names:
        s = load(cfg, name).scene
        y = dense_target(s, DEVICE)
        rate = float(y.mean())
        x = dense_inputs(s, DEVICE)
        logit = torch.where(x[:, 1:2] > 0, -1.0, 1.0)
        entropy = -(rate * np.log(rate) + (1 - rate) * np.log(1 - rate))
        r = scores(logit, y) | {"bce": entropy}  # the constant predictor's loss
        print(json.dumps({"scene": name, "rate": rate} | r), flush=True)


def build_model(cfg: dict, rate: float) -> UNet3d:
    """Build a config's U-Net, its logit at the occupancy rate."""
    torch.manual_seed(cfg["seed"])
    per = 2 if cfg.get("dino_spread") else 1
    inputs = STATS + (per * cfg["dino"] + 1 if cfg.get("dino") else 0)
    model = UNet3d(
        cfg["width"], cfg["levels"], recompute=cfg["recompute"], inputs=inputs
    )
    init_bias(model, rate)
    return model.to(DEVICE)


def step_loss(model: UNet3d, scene: Grid, sym: tuple | None = None) -> torch.Tensor:
    """BCE of one scene's full grid, moved by the cube symmetry (perm, sign) if given."""
    x, y = scene.inputs(DEVICE), dense_target(scene.scene, DEVICE)
    if sym is not None:
        x, y = octahedral(x, y, *sym)
    with torch.autocast("cuda", torch.bfloat16, enabled=DEVICE.type == "cuda"):
        logit = model(x)
    return F.binary_cross_entropy_with_logits(logit, y)


@torch.no_grad()
def evaluate(model: UNet3d, scene: Grid, *, empty: bool = False) -> dict[str, float]:
    """BCE, precision, recall and F1 at logit 0 on one scene's full grid.

    `empty` gives every voxel the inputs of empty space (empty flag 1, the rest 0).
    """
    x = scene.inputs(DEVICE)
    if empty:
        x.zero_()
        x[:, 1] = 1
    model.eval()
    with torch.autocast("cuda", torch.bfloat16, enabled=DEVICE.type == "cuda"):
        logit = model(x)
    model.train()
    return scores(logit, dense_target(scene.scene, DEVICE))


def ablate(cfg: dict, rung_name: str, overrides: dict) -> None:
    """Score a trained rung's model on its scenes: as is, empty inputs, Deja View."""
    cfg = cfg | cfg["rungs"][rung_name] | overrides
    out = Path(cfg["output_dir"]) / rung_name
    model = build_model(cfg, 0.5)
    model.load_state_dict(torch.load(out / "model.pt", map_location=DEVICE))
    rows = []
    for name in scenes_of(cfg, cfg["train"]):
        s = load(cfg, name)
        dv = torch.where(dense_inputs(s.scene, DEVICE)[:, 1:2] > 0, -1.0, 1.0)
        rows.append(
            {
                "scene": name,
                "model": evaluate(model, s),
                "empty_inputs": evaluate(model, s, empty=True),
                "deja_view_voxels": scores(dv, dense_target(s.scene, DEVICE)),
            }
        )
        print(json.dumps(rows[-1]), flush=True)
    (out / "ablate.json").write_text(json.dumps(rows, indent=1))


def profile(cfg: dict, name: str, steps: int = 12) -> None:
    """Print the median time of each stage of a training step, and the peak memory."""
    scene = load(cfg, name)
    model = build_model(cfg, 0.03)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["lr"],
        betas=cfg["betas"],
        weight_decay=cfg["weight_decay"],
    )
    times = {k: [] for k in ("inputs", "forward", "backward", "adam")}

    def lap(key: str, t: float) -> float:
        torch.cuda.synchronize()
        now = time.perf_counter()
        times[key].append(now - t)
        return now

    for _ in range(steps):
        t = time.perf_counter()
        x, y = scene.inputs(DEVICE), dense_target(scene.scene, DEVICE)
        t = lap("inputs", t)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            logit = model(x)
        loss = F.binary_cross_entropy_with_logits(logit, y)
        t = lap("forward", t)
        loss.backward()
        t = lap("backward", t)
        opt.step()
        lap("adam", t)
    ms = {k: 1000 * float(np.median(v[2:])) for k, v in times.items()}
    print(
        json.dumps(
            {"voxels": int(np.prod(scene.scene.dims))}
            | {f"{k}_ms": v for k, v in ms.items()}
            | {"step_ms": sum(ms.values())}
            | {"peak_gib": torch.cuda.max_memory_allocated() / 2**30}
            | {"parameters": sum(p.numel() for p in model.parameters())}
        )
    )


def val_baselines(grids: list[Grid], rate: float) -> dict[str, float]:
    """Mean over scenes of the constant predictor's BCE (train rate) and Deja View's F1."""
    bce, f1 = [], []
    for s in (g.scene for g in grids):
        r = len(s.parents) / np.prod(s.dims)
        bce.append(-(r * np.log(rate) + (1 - r) * np.log(1 - rate)))
        dv = torch.where(dense_inputs(s, DEVICE)[:, 1:2] > 0, -1.0, 1.0)
        f1.append(scores(dv, dense_target(s, DEVICE))["f1"])
    return {"const_bce": float(np.mean(bce)), "deja_view_f1": float(np.mean(f1))}


def train(cfg: dict, rung_name: str, overrides: dict) -> None:
    """Train one rung, one scene's full grid per step; log every step.

    With `val`, every `val_every` steps one random val scene's BCE is logged, and at
    every evaluation all val scenes are scored; `best_model.pt` has the lowest mean val
    BCE. `count` keeps the first scenes of `train`.
    """
    cfg = cfg | cfg["rungs"][rung_name] | overrides  # command line wins
    out = Path(cfg["output_dir"]) / rung_name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(
        yaml.safe_dump({"config": cfg, "rung": rung_name, "git": git_hash()})
    )
    names = scenes_of(cfg, cfg["train"])[: cfg.get("count")]
    scenes = [load(cfg, n) for n in names]
    val = [load(cfg, n) for n in scenes_of(cfg, cfg.get("val", []))]
    rate = float(
        np.mean([len(g.scene.parents) / np.prod(g.scene.dims) for g in scenes]),
    )
    model = build_model(cfg, rate)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["lr"],
        betas=cfg["betas"],
        weight_decay=cfg["weight_decay"],
    )
    schedule = torch.optim.lr_scheduler.LambdaLR(
        opt,
        {
            "constant": lambda _: 1.0,
            "cosine": lambda t: 0.5 * (1 + np.cos(np.pi * t / cfg["steps"])),
        }[cfg["lr_schedule"]],
    )
    writer = SummaryWriter(out)
    rng = random.Random(cfg["seed"])  # noqa: S311 - picks a scene, not a secret
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{rung_name}: {len(names)} scenes, {n_params} parameters, rate {rate:.4f}")
    log, t_start, best = [], time.perf_counter(), float("inf")
    base = val_baselines(val, rate) if val else {}
    for step in range(cfg["steps"] + 1):
        if step % cfg["eval_every"] == 0 or step == cfg["steps"]:
            row = {"step": step, "seconds": time.perf_counter() - t_start}
            for n, s in zip(names[:3], scenes[:3], strict=False):
                row[n] = evaluate(model, s)
                for k, v in row[n].items():
                    writer.add_scalar(f"{k}/{n}", v, step)
            if val:
                each = [evaluate(model, s) for s in val]
                row["val"] = {k: float(np.mean([e[k] for e in each])) for k in each[0]}
                row["val"] |= base
                for k, v in row["val"].items():
                    writer.add_scalar(f"val_full/{k}", v, step)
                if row["val"]["bce"] < best:
                    best = row["val"]["bce"]
                    torch.save(model.state_dict(), out / "best_model.pt")
            log.append(row)
            print(json.dumps(row), flush=True)
        if step == cfg["steps"]:
            break
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for _ in range(cfg["batch"]):  # the step's gradient is the mean over scenes
            sym = None
            if cfg["augment"]:  # one of the cube's 48 symmetries; val never is
                perm = tuple(rng.sample(range(3), 3))
                sym = (perm, tuple(rng.choice((-1, 1)) for _ in range(3)))
            loss = step_loss(model, rng.choice(scenes), sym) / cfg["batch"]
            loss.backward()
            total += float(loss.detach())
        opt.step()
        schedule.step()
        writer.add_scalar("train/bce", total, step)
        writer.add_scalar("train/lr", schedule.get_last_lr()[0], step)
        if val and step % cfg["val_every"] == 0:
            writer.add_scalar("val/bce", evaluate(model, rng.choice(val))["bce"], step)
    writer.close()
    torch.save(model.state_dict(), out / "model.pt")
    (out / "scores.json").write_text(json.dumps(log, indent=1))


@torch.no_grad()
def clouds(cfg: dict, rung_name: str, names: list[str]) -> None:
    """Write the coarse stage's two clouds per scene, in Deja View's frame."""
    cfg = cfg | cfg["rungs"][rung_name]
    out = Path(cfg["output_dir"]) / rung_name
    model = build_model(cfg, 0.5)
    model.load_state_dict(torch.load(out / "best_model.pt", map_location=DEVICE))
    model.eval()
    for name in names:
        grid = load(cfg, name)
        s = grid.scene
        folder = Path(cfg["root"]) / name
        geo = Geometry.load(folder / f"{cfg['backbone']}_{cfg['views']}.npz")
        assert geo.ray_origins is not None
        assert geo.ray_directions is not None
        raw = geo.ray_origins + geo.depth[..., None] * geo.ray_directions
        raw = raw.reshape(-1, 3).astype(np.float64)
        with torch.autocast("cuda", torch.bfloat16, enabled=DEVICE.type == "cuda"):
            logit = model(grid.inputs(DEVICE))
        kept = (logit.reshape(-1) > 0).cpu().numpy()
        g = (raw - s.lo.numpy()) / s.cell
        index = flat(voxel_of(g, s.dims), s.dims)
        inside = raw[kept[index]]
        empty = np.setdiff1d(np.flatnonzero(kept), s.voxels.numpy())
        centres = s.lo.numpy() + s.cell * (unflat(empty, s.dims) + 0.5)
        both = np.concatenate([inside, centres])
        for tag, cloud in (("kept", inside), ("filled", both)):
            np.savez(
                folder / f"e69f-{rung_name}-{tag}_{cfg['views']}_cloud.npz",
                points=cloud.astype(np.float32),
            )
        print(
            json.dumps(
                {"scene": name, "pixels": len(raw), "kept": len(inside)}
                | {"centres": len(centres), "voxels": int(kept.sum())}
            ),
            flush=True,
        )


def main() -> None:
    """Dispatch a command; see the module docstring."""
    command, cfg_path, *rest = sys.argv[1:]
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    args = [a for a in rest if "=" not in a]
    overrides = {  # key=value overrides a setting
        k: yaml.safe_load(v) for k, v in (a.split("=", 1) for a in rest if "=" in a)
    }
    cfg |= overrides
    if command == "prep":
        for name in scenes_of(cfg, args):
            print(json.dumps(prep_scene(cfg, name)), flush=True)
    elif command == "baseline":
        baseline(cfg, scenes_of(cfg, args))
    elif command == "profile":
        profile(cfg, args[0])
    elif command == "train":
        train(cfg, args[0], overrides)
    elif command == "clouds":
        clouds(cfg, args[0], scenes_of(cfg, args[1:]))
    elif command == "ablate":
        ablate(cfg, args[0], overrides)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
