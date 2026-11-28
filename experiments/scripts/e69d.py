"""E69d (issue #69): data, timing, training and output of the coarse-to-fine generator.

Any argument key=value overrides that setting of the config.
`prep <cfg> <split|scene>...`  caches every scene's grid, inputs and all-view targets (CPU)
`profile <cfg> <scene>`        times loading and a training step, separately (rung 2)
`train <cfg> <rung>`           trains one rung; TensorBoard events, losses, scores, model
                               and the generated clouds go to runs/e69d/<rung>/
`clouds <cfg> <rung> <split>...` writes a rung's clouds (and the oracle's) for `cloud_eval`,
                               in Deja View's frame, and runs/e69d/<rung>_eval.yaml
`trivial <cfg> <split>...`     the loss of the base-rate model (rung 5's trivial baseline)

Inputs are Deja View's pixels of the 20 views, lifted along its pinhole fit (`rays:
pinhole`) and mapped into the world by the evaluation's alignment (Umeyama of its
pixels onto the 20-view GT pixels, `labeled.align_output`); the targets come from all
input views at full size (`coarse_fine.full_res_gt`, `gt_views` in the config).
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
    build_scene,
    chamfer_cm,
    conv,
    full_res_gt,
    generate,
    init_bias,
    load_scene,
    losses,
    oracle_points,
    save_scene,
    to_device,
    voxel_mean,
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
    t0 = time.perf_counter()
    fine = None
    if cfg["gt_views"] == "input_504":
        gt = voxel_mean(truth.points, cfg["gt_cell"])
    else:
        hs_cfg = load_config(Path(cfg["split_file"]))
        base, camera = name.rsplit("_cam_", 1)
        hs = HypersimScene(
            hs_cfg.data_root, hs_cfg.metadata_root, base, f"cam_{camera}"
        )
        names = None if cfg["gt_views"] == "all" else list(views.names)
        if cfg["child_targets"] == "raw":
            fine = full_res_gt(hs, None, names)
            gt = voxel_mean(fine, cfg["gt_cell"])
        else:
            gt = full_res_gt(hs, cfg["gt_cell"], names)
    t_gt = time.perf_counter() - t0
    grid = build_scene(
        world,
        views.images.reshape(-1, 3) / 255.0,
        np.log(geometry.confidence.reshape(-1).astype(np.float64)),
        rays,
        gt,
        resolution=cfg["resolution"],
        fine=fine,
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


class Latent(CoarseFine):
    """Diagnostic (rung 3): a free latent per voxel of one scene replaces encoder and U-Net.

    The auto-decoder of DeepSDF (Park et al. 2019): if the same coarse and fine heads
    fit the targets from free codes, they can carry them, and a failure of the full
    model lies in the features the U-Net computes from the inputs.
    """

    def __init__(self, cfg: dict, voxels: int) -> None:
        """Build the full model's heads and a free code of width widths[0] per voxel."""
        super().__init__(cfg["width"], tuple(cfg["widths"]), cfg["heads"], cfg["depth"])
        self.codes = torch.nn.Parameter(0.1 * torch.randn(voxels, cfg["widths"][0]))

    def forward(self, _scene: GridScene) -> tuple[torch.Tensor, torch.Tensor]:
        """Coarse logits (V,) and the codes (V, w0) as the decoder features."""
        logit = self.codes @ self.coarse.weight.view(-1) + self.coarse.bias
        assert logit.shape == (len(self.codes),)
        return logit, self.codes


class Positional(CoarseFine):
    """Diagnostic (rung 3): the full model plus Fourier features of each voxel's position.

    NeRF's positional encoding (Mildenhall et al. 2020), sin and cos of 2^k pi c for
    k < `bands` per normalised axis c. Voxels whose inputs are identical (empty space far
    from every input point) become distinguishable, so the net can memorise a scene. At
    about 0 loss, the input-only model's floor is information the inputs lack, not a
    bug in targets, loss or optimizer (E98a closed its rung 3 the same way).
    """

    def __init__(self, cfg: dict) -> None:
        """Build the configured model with `6 bands` more input channels."""
        super().__init__(cfg["width"], tuple(cfg["widths"]), cfg["heads"], cfg["depth"])
        self.bands = cfg["bands"]
        self.enc0 = conv(
            cfg["width"] + 1 + 6 * self.bands, cfg["widths"][0], 1, cfg["depth"]
        )

    def grid(self, scene: GridScene) -> torch.Tensor:
        """Input grid with the position channels appended."""
        g = super().grid(scene)
        axes = [(torch.arange(n, device=g.device) + 0.5) / n for n in scene.dims]
        c = torch.stack(torch.meshgrid(*axes, indexing="ij"))
        freq = (2.0 ** torch.arange(self.bands, device=g.device)) * torch.pi
        arg = (c[:, None] * freq[None, :, None, None, None]).flatten(0, 1)
        return torch.cat(
            [g, torch.sin(arg)[None].to(g.dtype), torch.cos(arg)[None].to(g.dtype)], 1
        )


def build_model(cfg: dict, rates: tuple[float, float], voxels: int = 0) -> CoarseFine:
    """Return the configured model, biases at the base rates of the training scenes."""
    torch.manual_seed(cfg["seed"])
    if cfg.get("model") == "latent":
        model = Latent(cfg, voxels)
    elif cfg.get("model") == "positional":
        model = Positional(cfg)
    else:
        model = CoarseFine(
            cfg["width"], tuple(cfg["widths"]), cfg["heads"], cfg["depth"]
        )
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
    """Train one rung; log every step; save scores and model; scenes wait on the CPU (39 exceed the GPU)."""
    rung = cfg["rungs"][rung_name]
    cfg = cfg | {k: v for k, v in rung.items() if k in cfg or k in {"model", "bands"}}
    out = Path(cfg["output_dir"]) / rung_name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(
        yaml.safe_dump({"config": cfg, "rung": rung_name, "git": git_hash()})
    )
    names, val_names = rung_scenes(cfg, rung)
    root = Path(cfg["root"])
    scenes = [load_scene(root / n / f"{cfg['cache']}.npz") for n in names]
    vals = [load_scene(root / n / f"{cfg['cache']}.npz") for n in val_names]
    model = build_model(cfg, base_rates(scenes), int(np.prod(scenes[0].dims)))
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
                row[n] = score(model, to_device(s, DEVICE))
                writer.add_scalar(f"chamfer_cm/{n}", row[n]["chamfer_cm"], step)
            log.append(row)
            print(json.dumps(row))
        if step == rung["steps"]:
            break
        opt.zero_grad(set_to_none=True)
        terms = losses(model, to_device(scenes[i], DEVICE))
        terms["total"].backward()
        opt.step()
        for k, v in terms.items():
            writer.add_scalar(f"train/{k}", float(v.detach()), step)
        if vals:
            with torch.no_grad():
                vterms = losses(model, to_device(rng.choice(vals), DEVICE))
            for k, v in vterms.items():
                writer.add_scalar(f"val/{k}", float(v), step)
    writer.close()
    torch.save(model.state_dict(), out / "model.pt")
    (out / "scores.json").write_text(json.dumps(log, indent=1))


def write_clouds(cfg: dict, rung: str, splits: list[str]) -> None:
    """Write a rung's (or with rung `oracle` only the oracle's) clouds; an eval config.

    Clouds go to Deja View's frame for `cloud_eval`; every cloud and Deja View's pixels
    are also scored against the all-view GT, in the world, as a second table.
    """
    root = Path(cfg["root"])
    out = Path(cfg["output_dir"]) / rung
    out.mkdir(parents=True, exist_ok=True)
    model = None
    if rung != "oracle":
        rcfg = cfg | {
            k: v
            for k, v in cfg["rungs"][rung].items()
            if k in cfg or k in {"model", "bands"}
        }
        model = build_model(rcfg, (0.5, 0.5))
        model.load_state_dict(torch.load(out / "model.pt", map_location=DEVICE))
        model.eval()
    scores = {}
    for name in scenes_of(cfg, splits):
        device = DEVICE if model is not None else torch.device("cpu")
        scene = to_device(load_scene(root / name / f"{cfg['cache']}.npz"), device)
        align = np.load(root / name / f"{cfg['cache']}_align.npy")
        to_dv = np.linalg.inv(align)
        gt = scene.gt.cpu().numpy()
        geometry = Geometry.load(root / name / f"{cfg['backbone']}_{cfg['views']}.npz")
        g = scene_from_geometry(geometry)
        pixels = (
            points_from_rays(g.depth.double(), g.rays.double()).numpy().reshape(-1, 3)
        )
        clouds = {"dejaview": pixels @ align[:3, :3].T + align[:3, 3]}
        clouds["e69d-oracle"] = oracle_points(scene).cpu().numpy()
        if model is not None:
            clouds[f"e69d-{rung}"] = generate(model, scene).cpu().numpy()
        for tag, pts in clouds.items():
            if tag != "dejaview":
                dv = pts.astype(np.float64) @ to_dv[:3, :3].T + to_dv[:3, 3]
                np.savez(root / name / f"{tag}_{cfg['views']}_cloud.npz", points=dv)
            scores.setdefault(name, {})[tag] = chamfer_cm(pts, gt) | {
                "points": len(pts)
            }
        print(json.dumps({name: scores[name]}), flush=True)
    (out / f"allview_{'_'.join(splits)}.json").write_text(json.dumps(scores, indent=1))
    variants = [
        {"name": "Déjà View", "kind": "pixels"},
        {"name": "density q0.7", "kind": "cloud", "file": "e69c-density-q0.7"},
        {"name": "oracle", "kind": "cloud", "file": "e69d-oracle"},
    ] + (
        [{"name": rung, "kind": "cloud", "file": f"e69d-{rung}"}]
        if model is not None
        else []
    )
    eval_cfg = {
        "output_dir": cfg["output_dir"],
        "root": cfg["root"],
        "dataset": cfg["split_file"],
        "views": cfg["views"],
        "backbone": cfg["backbone"],
        "segmentation": "sam3image-nyu40-t0.3",
        "vocabulary": "hypersim",
        "variants": variants,
    }
    Path(cfg["output_dir"], f"{rung}_eval.yaml").write_text(
        yaml.safe_dump(eval_cfg, sort_keys=False, allow_unicode=True)
    )


def trivial(cfg: dict, splits: list[str]) -> None:
    """Print the loss of constant base-rate logits and centred points per scene."""
    root = Path(cfg["root"])
    names = scenes_of(cfg, splits)
    rows = {}
    for name in names:
        scene = load_scene(root / name / f"{cfg['cache']}.npz")
        rows[name] = trivial_loss(scene, base_rates([scene]))
        print(name, json.dumps(rows[name]))
    print(
        "mean",
        json.dumps(
            {k: float(np.mean([r[k] for r in rows.values()])) for k in rows[names[0]]}
        ),
    )


def trivial_loss(scene: GridScene, rates: tuple[float, float]) -> dict[str, float]:
    """Loss terms of the model that outputs the base rates and child centres."""

    def bce(p: float, rate: float) -> float:
        return float(-(p * np.log(rate) + (1 - p) * np.log(1 - rate)))

    n = float(np.prod(scene.dims))
    coarse = bce(len(scene.gt_voxels) / n, rates[0])
    child = bce(len(scene.gt_children) / (CHILDREN * len(scene.gt_voxels)), rates[1])
    l1 = float((scene.gt_offsets - 0.5).abs().mean())
    return {"coarse": coarse, "child": child, "l1": l1, "total": coarse + child + l1}


def main() -> None:
    """Dispatch a command; see the module docstring."""
    command, cfg_path, *rest = sys.argv[1:]
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    args = [a for a in rest if "=" not in a]
    for item in (a for a in rest if "=" in a):  # key=value overrides a setting
        key, value = item.split("=", 1)
        cfg[key] = yaml.safe_load(value)
    if command == "prep":
        for name in scenes_of(cfg, args):
            print(json.dumps(prep_scene(cfg, name)), flush=True)
    elif command == "profile":
        profile(cfg, args[0])
    elif command == "train":
        train(cfg, args[0])
    elif command == "clouds":
        write_clouds(cfg, args[0], args[1:])
    elif command == "trivial":
        trivial(cfg, args)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
