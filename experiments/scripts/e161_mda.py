"""E161: test whether a mixture-density depth head removes flying points at the source.

MDA (Bian, Xu, Gao, "Modeling Depth Ambiguity for Flying-Point-Free Depth Estimation",
ICLR 2027, arXiv 2606.02552; Apache-2.0) finetunes Depth Anything 3 Giant to predict K = 4
depths per pixel with scales and weights, a Gaussian mixture in x = log(d + 0.1),

    p(x) = sum_k pi_k N(x; mu_k, alpha / c_k),   alpha = 0.2,

and returns its mode instead of its mean, so that a pixel on an edge gets one of the two
surfaces. Here the released weights are frozen, every pixel is kept, and the cloud goes
through the shipped surface labels like every baseline.

`uv run python -m experiments.scripts.e161_mda <command> [scene ...]`, dev only:

- `predict [--native]`: MDA on the prepared 504 px views (a grid of its 14 px patches, so
  nothing is resampled): geometry, the mixture, seconds and peak memory. `--native` is the
  released path (weights in single precision, LBFGS mode search), else its own fast path.
- `refine`: EB-ResDBA on MDA's geometry, as on the other backbones, and a third arm of
  MDA's own depth in the refined cameras, a fourth of it in LoopMap's.
- `checks [--native]`: is it the fast path, or the first view, that makes the cameras bad?
- `edges`: what each depth map does at true depth edges, apart from any camera.
- `where`: whether the flying points sit at true depth edges or elsewhere.
- `label`: linked SAM 3 masks and surface labels v0.2 on every arm, scored in workers.
- `table`: means over the rooms.

The clone is `data/third_party/MDA` at 69334f6, the weights `sy000/MDA`,
DA3_MOG_Sky_normalL.ckpt. Sky is not cut: indoors its few pixels keep their surface mode.
"""

import json
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf.base import ContainerMetadata, Metadata
from omegaconf.listconfig import ListConfig
from omegaconf.nodes import AnyNode
from torch import Tensor

from experiments.scripts import e158_surface as e
from experiments.scripts import e158l_protocols as p
from src.evaluation.labeled import NONE, align_output, grid_normals, nearest
from src.geometry import Geometry
from src.loaders import Views
from src.panoptic_surface import Settings, panoptic_surface, pinholes
from src.segmentation.base import NO_INSTANCE, Segmentation
from src.segmentation.linked import working_associator

CLONE = Path("data/third_party/MDA")
WEIGHTS = CLONE / "checkpoints/MDA/DA3_MOG_Sky_normalL.ckpt"
CONFIG = CLONE / "src/depth_anything_3/configs/da3-giant-cam-mog-sky.yaml"
OUT = Path("runs/e161_mda")
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # ImageNet's
UNUSED = ("head", "gs_head", "gs_adapter", "cam_enc")  # DA3's parts MDA never calls
HARMLESS = [  # what the training run pickled beside the weights: optimizer settings
    partial, defaultdict, list, dict, int, Any, torch.optim.AdamW, ListConfig, AnyNode,
    ContainerMetadata, Metadata,
    (dict, "pl_bolts.optimizers.lr_scheduler.LinearWarmupCosineAnnealingLR"),
]  # fmt: skip
BASELINES = ("Déjà View", "LoopMap", "LoopMap + EB")
MDA, REFINED, POSED = "MDA", "MDA + EB", "MDA in EB's cameras"
CEILING, HOSTED = "MDA nearest of K", "MDA in LoopMap's cameras"
JUMP = 0.1  # relative depth step of an edge
CHUNK = 4  # views a mode search holds; the released 16 needs over 10 GB with LBFGS
WORKERS = 5


# --- MDA ------------------------------------------------------------------------------


def load(*, native: bool) -> torch.nn.Module:
    """MDA with its released weights on the GPU."""
    sys.path.insert(0, str((CLONE / "src").resolve()))
    from depth_anything_3.cfg import create_object, load_config  # noqa: PLC0415 - third party
    from depth_anything_3.model import mda_accel  # noqa: PLC0415

    net = create_object(load_config(str(CONFIG)))
    with torch.serialization.safe_globals(HARMLESS):
        state = torch.load(WEIGHTS, map_location="cpu", weights_only=True, mmap=True)
    state = {
        re.sub(r"^(net\.)+", "", k): x
        for k, x in state.get("state_dict", state).items()
    }
    missing, _ = net.load_state_dict(state, strict=False)
    missing = [k for k in missing if k.split(".")[0] not in UNUSED]
    assert not missing, missing[:5]
    for name in UNUSED:
        setattr(net, name, None)
    net = net.eval().requires_grad_(requires_grad=False).cuda()
    if not native:
        mda_accel.enable(net)  # after the move: it keeps its fused head outside the net
        torch.cuda.empty_cache()
    return net


def to_geometry(depth: Tensor, k: Tensor, to_cam: Tensor, weight: Tensor) -> Geometry:
    """MDA's z-depth (V, H, W) and cameras as Geometry; confidence is max_k pi_k.

    Both put pixel corners at integers and the principal point at the image centre.
    """
    views = len(depth)
    assert (depth > 0).all() and depth.isfinite().all(), "bad depth"
    assert k.shape == (views, 3, 3), k.shape
    pose = torch.eye(4, dtype=torch.float64).repeat(views, 1, 1)
    pose[:, :3] = to_cam[:, :3].double().cpu()
    return Geometry(
        depth.float().cpu().numpy(), weight.float().cpu().numpy(),
        k.float().cpu().numpy(), torch.linalg.inv(pose).float().numpy(),
    )  # fmt: skip


@torch.no_grad()
def predict(net: torch.nn.Module, images: np.ndarray) -> tuple[Geometry, dict]:
    """The mode's geometry and the mixture (K, V, H, W): depth, conf, log weight."""
    from depth_anything_3.model.mog_inference import (  # noqa: PLC0415 - third party
        find_gmm_mode_gpu_chunk,
    )

    assert (
        images.dtype == np.uint8 and images.shape[1] % 14 == images.shape[2] % 14 == 0
    )
    x = torch.from_numpy(images).cuda().float() / 255
    x = ((x - x.new_tensor(MEAN)) / x.new_tensor(STD)).permute(0, 3, 1, 2)
    out = net(x[None])
    with torch.enable_grad():  # the native mode search is an LBFGS over depth
        depth, _ = find_gmm_mode_gpu_chunk(out, loss_type="logl2", chunk_size=CHUNK)
    logw = out["mog_weight"][0].permute(3, 0, 1, 2)
    mixture = {
        "depth": torch.cat(out["depth"]), "conf": torch.cat(out["depth_conf"]),
        "logw": logw, "sky": out["sky_mask"][0] > 0,
    }  # fmt: skip
    got = to_geometry(
        depth[0].detach(),
        out["intrinsics"][0],
        out["extrinsics"][0],
        logw.amax(0).exp(),
    )
    return got, {k: x.cpu().numpy() for k, x in mixture.items()}


def views_of(scene: str) -> Views:
    """A dev room's prepared views."""
    return Views.load(e.folder_of(scene, "dev") / f"{e.STEM}.npz")


def run(scenes: list[str], *, native: bool) -> None:
    """Predict every room, the first twice so that no timing holds a warm-up."""
    arm, start = f"{MDA} native" if native else MDA, time.perf_counter()
    net = load(native=native)
    print(f"loaded in {time.perf_counter() - start:.0f} s, "
          f"{torch.cuda.memory_allocated() / 1e9:.2f} GB", flush=True)  # fmt: skip
    for turn, scene in enumerate(scenes[:1] + scenes):
        images = views_of(scene).images
        (geometry, mixture), seconds, peak = e.t1.timed(
            lambda i=images: predict(net, i)
        )
        torch.cuda.empty_cache()
        if not turn:
            continue
        geometry.save(geometry_path(scene, arm))
        if not native:
            np.savez(OUT / "mixture" / f"{scene}.npz", **mixture)
        row = {"seconds": seconds, "peak GB": peak, "sky": float(mixture["sky"].mean())}
        e.write(OUT / "seconds" / f"{scene}__{arm}.json", row)
        print(arm, scene, {k: round(v, 3) for k, v in row.items()}, flush=True)


def refine(scenes: list[str]) -> None:
    """EB-ResDBA on MDA, the first room twice so that no timing holds a warm-up."""
    from src.refinement.calibrated_ba import refined_geometry  # noqa: PLC0415 - path set by t1

    for turn, scene in enumerate(scenes[:1] + scenes):
        images = views_of(scene).images
        given = pinholes(geometry_of(scene, MDA))
        out, seconds, peak = e.t1.timed(
            lambda i=images, g=given: refined_geometry(i, *g)
        )
        if turn:
            out.save(geometry_path(scene, REFINED))
            row = {"seconds": seconds, "peak GB": peak}
            e.write(OUT / "seconds" / f"{scene}__{REFINED}.json", row)
            print(REFINED, scene, row, flush=True)
            for arm, host in ((POSED, REFINED), (HOSTED, "LoopMap")):
                posed(scene, host).save(geometry_path(scene, arm))


def posed(scene: str, host: str) -> Geometry:
    """MDA's own depth, one scale per view, in the cameras of another arm."""
    raw, new = geometry_of(scene, MDA), geometry_of(scene, host)
    scale = np.median(new.depth / raw.depth, (1, 2), keepdims=True).astype(np.float32)
    return Geometry(raw.depth * scale, raw.confidence, new.intrinsics, new.cam_to_world)


def checks(scenes: list[str], *, native: bool) -> None:
    """Print pose AUC@3 / @30 and focal ratio with the first or a middle view put first.

    MDA places every camera relative to its first view, which might be a poor one.
    """
    net = load(native=native)
    for scene in scenes:
        views = views_of(scene)
        for first in (0, len(views) // 2):
            order = [first, *(i for i in range(len(views)) if i != first)]
            got, _ = predict(net, views.images[order])
            auc = e.pose_auc(got.cam_to_world, views.cam_to_world[order])
            focal = got.intrinsics[:, 0, 0] / views.intrinsics[order, 0, 0]
            print(f"{scene} native {native} first {first}: "
                  f"{auc['pose_auc_3']:.3f} / {auc['pose_auc_30']:.3f}, "
                  f"focal x {focal.mean():.3f}", flush=True)  # fmt: skip


def ceiling(scene: str, true: np.ndarray) -> np.ndarray:
    """Per pixel the hypothesis nearest to any true surface of its window.

    No choice among the K and the mode can leave fewer pixels in the air.
    """
    mode = geometry_of(scene, MDA).depth
    with np.load(OUT / "mixture" / f"{scene}.npz") as f:
        every = np.concatenate((mode[None], f["depth"])).astype(np.float64)
    ratio = np.where(true > 0, true / mode, np.nan)
    scale = np.nanmedian(ratio, (1, 2), keepdims=True)
    window = windows(true)
    flat = (every * scale).reshape(len(every), len(true), 1, -1)
    far = np.stack([np.abs(window - d).min(1) for d in flat])
    best = far.argmin(0).reshape(mode.shape)
    return np.take_along_axis(every, best[None], 0)[0]


# --- edges, without cameras -----------------------------------------------------------


def windows(true: np.ndarray) -> np.ndarray:
    """The 5 x 5 pixels around each one, (V, 25, H W), 0 beyond the image."""
    images = torch.from_numpy(true).double()[:, None]
    return torch.nn.functional.unfold(images, 5, padding=2).numpy()


def steps(window: np.ndarray) -> np.ndarray:
    """Where a window (V, 25, N) without a hole spans over `JUMP` and over 4 `FRONT`."""
    low, high = window.min(1), window.max(1)
    return (low > 0) & (high - low > np.maximum(JUMP * low, 4 * e.FRONT))


def where(scenes: list[str], arms: list[str]) -> None:
    """Print which share of all points flies, split into true edges and the rest."""
    for arm in arms:
        rows = []
        for s in scenes:
            ctx = e.context(s, "dev")
            truth, gt = ctx["sc"].cloud, ctx["gt"].depth
            with np.load(OUT / "clouds" / f"{s}__{arm}" / "cloud.npz") as f:
                at = align_output(truth, f["points"])[0]
            edge = steps(windows(gt)).reshape(gt.shape)[truth.pixels]
            rows.append([
                e.flying(at[some], ctx["views"], gt) * some.mean() for some in (edge, ~edge)
            ])  # fmt: skip
        print(arm, "edges / elsewhere, % of all:", 100 * np.mean(rows, 0).round(4))


def between(depth: np.ndarray, true: np.ndarray) -> dict[str, float]:
    """Shares in % of the pixels at true depth edges, one median scale per view.

    An edge pixel's 5 x 5 window of true depth spans over `JUMP` of its least depth, and
    over 4 `FRONT`. It is `between` if its depth is over `FRONT` behind the nearest and
    before the farthest true surface of the window and over `FRONT` from every one in it:
    a point in the air whatever the cameras are. `edge` is the edges' share of the image.
    depth, true: (V, H, W); 0 in true is a hole, and a window with one is left out.
    """
    known = true > 0
    ratio = np.where(known, true / depth, np.nan)
    fitted = depth * np.nanmedian(ratio, (1, 2), keepdims=True)
    window = windows(true)
    d, edge = fitted.reshape(len(depth), 1, -1), steps(window)
    low, high = window.min(1), window.max(1)
    in_range = (d[:, 0] > low + e.FRONT) & (d[:, 0] < high - e.FRONT)
    free = (np.abs(window - d) > e.FRONT).all(1)
    return {
        "between": 100 * float((in_range & free)[edge].mean()),
        "edge": 100 * float(edge.mean()),
    }


def edges(scenes: list[str], arms: list[str]) -> None:
    """Print `between` of every arm, a mean over the rooms, and store the rooms."""
    for arm in arms:
        rows = {}
        for s in scenes:
            gt = e.GroundTruth.load(e.folder_of(s, "dev") / f"gt_{e.STEM}.npz")
            depth = (
                ceiling(s, gt.depth) if arm == CEILING else geometry_of(s, arm).depth
            )
            rows[s] = between(depth.astype(np.float64), gt.depth)
            e.write(OUT / "edges" / arm / f"{s}.json", rows[s])
        each = [r["between"] for r in rows.values()]
        print(
            f"{arm}: {np.mean(each):.2f} % of edge pixels in the air", np.round(each, 1)
        )


# --- labels and scores ----------------------------------------------------------------


def geometry_path(scene: str, arm: str) -> Path:
    """Where this experiment keeps a geometry of its own."""
    return OUT / "geometry" / f"{scene}__{arm}.npz"


def geometry_of(scene: str, arm: str) -> Geometry:
    """A cached baseline or one of ours."""
    if arm in BASELINES:
        return e.geometry_of(scene, "dev", arm)
    return Geometry.load(geometry_path(scene, arm))


def on_surface(
    ctx: dict, points: np.ndarray, seg: Segmentation, keep: np.ndarray
) -> dict:
    """E158l's two rules that ask where a point is: `surface` and `strict`, within 5 cm."""
    truth, data, evaluated = ctx["sc"].cloud, ctx["data"], ctx["sc"].evaluated
    at = align_output(truth, points)[0]
    at = np.where(np.isfinite(at).all(1)[:, None], at, p.FAR)
    kept, names = keep[truth.pixels], data.names(seg.classes)
    ids = seg.instance_ids[truth.pixels]
    ids = np.where(np.isin(ids, list(names)) & kept, ids, NONE).astype(np.int64)
    off = nearest(truth.points, at)[0] > p.NEAR
    away, which = nearest(at[kept], truth.points)
    onto = np.where(away < p.NEAR, ids[np.flatnonzero(kept)[which]], NONE)
    rest = truth, names, seg.scores, evaluated
    got = {
        "surface": p.scores(rest[0], onto, *rest[1:]),
        "strict": p.scores(rest[0], ids, *rest[1:], off),
    }
    return {f"{k} {rule}": x for rule, row in got.items() for k, x in row.items()}


def judged(scene: str, arm: str, files: Path) -> str:
    """Every score of one room and arm, for the full cloud and the filtered one."""
    torch.set_num_threads(3)
    ctx, seg = e.context(scene, "dev"), Segmentation.load(files / "labels.npz")
    with np.load(files / "cloud.npz") as f:
        points, normals, keep = f["points"], f["normals"], f["keep"]
    _, rig = pinholes(geometry_of(scene, arm))
    auc = e.pose_scores(torch.linalg.inv(rig.world_to_cam).numpy(), ctx)
    for row, shown, turned in (
        (arm, np.ones_like(keep), grid_normals(points)), (f"{arm}, filtered", keep, normals),
    ):  # fmt: skip
        ids = np.where(shown, seg.instance_ids, NO_INSTANCE).astype(np.int32)
        some = Segmentation(ids, seg.classes, seg.scores)
        got = (
            e.cloud_scores(ctx, points, turned, shown) | auc | e.label_scores(some, ctx)
        )
        got |= on_surface(ctx, points, some, shown)
        e.write(score_path(row, scene), got)
    return f"{scene} {arm}"


def score_path(row: str, scene: str) -> Path:
    """Where one room's scores of a row are."""
    return OUT / "scores" / row / f"{scene}.json"


def rival(scene: str) -> str:
    """PanSt3R v2, its labels on its own points."""
    torch.set_num_threads(3)
    ctx, path = e.context(scene, "dev"), e.panst3r_path(scene)
    seg = Segmentation.load(path)
    with np.load(path) as f:
        points, poses = f["points"].astype(np.float64), f["cam_to_world"]
    everywhere = np.ones(points.shape[:3], bool)
    got = e.cloud_scores(ctx, points, grid_normals(points), everywhere)
    got |= e.pose_scores(poses, ctx) | e.label_scores(seg, ctx)
    e.write(
        score_path(e.PANST3R, scene), got | on_surface(ctx, points, seg, everywhere)
    )
    return f"{scene} {e.PANST3R}"


def label(scenes: list[str], arms: list[str]) -> None:
    """Link and label on the GPU, score in workers; what has scores is skipped."""
    cfg, jobs = Settings.load(), []
    with ProcessPoolExecutor(WORKERS, mp_context=get_context("spawn")) as pool:
        jobs += [
            pool.submit(rival, s) for s in scenes
            if e.panst3r_path(s).is_file() and not score_path(e.PANST3R, s).is_file()
        ]  # fmt: skip
        for scene, arm in product(scenes, arms):
            if score_path(f"{arm}, filtered", scene).is_file():
                continue
            data, files = e.data_of(scene), OUT / "clouds" / f"{scene}__{arm}"
            files.mkdir(parents=True, exist_ok=True)
            masks = Segmentation.load(e.folder_of(scene, "dev") / data.segments)
            geometry = geometry_of(scene, arm)
            linked = working_associator().associate(masks, geometry)
            linked.classes = data.names(linked.classes)
            got = panoptic_surface(
                views_of(scene).images, geometry, linked, cfg, filter_visible=True
            )
            torch.cuda.empty_cache()
            got.segmentation.save(files / "labels.npz")
            arrays = {"points": got.points, "normals": got.normals, "keep": got.keep}
            np.savez(files / "cloud.npz", **arrays)
            jobs.append(pool.submit(judged, scene, arm, files))
        for job in jobs:
            print(job.result(), flush=True)


COLUMNS = {
    "chamfer": 2, "f2": 1, "auc3": 3, "auc30": 3, "normal": 1, "flying": 2, "kept": 1,
    "miou": 3, "pq": 3, "pq_th": 3, "pq_agnostic": 3, "floor right": 3,
    "pq_th surface": 3, "pq_th strict": 3,
}  # fmt: skip


def table(scenes: list[str]) -> None:
    """Means over the rooms of every row that has them all, and the median Chamfer."""
    print(f"| {len(scenes)} rooms | median | {' | '.join(COLUMNS)} |")
    print("|---" * (len(COLUMNS) + 2) + "|")
    for folder in sorted((OUT / "scores").iterdir()):
        paths = [folder / f"{s}.json" for s in scenes]
        if not all(x.is_file() for x in paths):
            continue
        rows = [json.loads(x.read_text()) for x in paths]
        cells = [
            f"{np.nanmean([r[k] for r in rows]):.{d}f}" for k, d in COLUMNS.items()
        ]
        middle = np.median([r["chamfer"] for r in rows])
        print(f"| {folder.name} | {middle:.2f} | {' | '.join(cells)} |")


def scenes_of(name: str) -> list[str]:
    """The dev rooms of a dataset."""
    return e.t1.scenes_of(e.t1.dataset(name), "dev")


def main() -> None:
    """Run one command; without scenes, on the ScanNet++ dev rooms."""
    command, *rest = sys.argv[1:]
    flags = [x for x in rest if x.startswith("--")]
    scenes = [x for x in rest if not x.startswith("--")] or scenes_of("scannetpp")
    assert set(scenes) <= {*scenes_of("scannetpp"), *scenes_of("hypersim")}, "dev only"
    (OUT / "mixture").mkdir(parents=True, exist_ok=True)
    arms = next((x[7:].split(",") for x in flags if x.startswith("--arms=")), None)
    if command == "predict":
        run(scenes, native="--native" in flags)
    elif command == "refine":
        refine(scenes)
    elif command == "checks":
        checks(scenes, native="--native" in flags)
    elif command == "edges":
        edges(scenes, arms or [*BASELINES, MDA, REFINED, POSED, HOSTED, CEILING])
    elif command == "where":
        where(scenes, arms or ["LoopMap", HOSTED])
    elif command == "label":
        label(scenes, arms or [*BASELINES, MDA, REFINED, POSED, HOSTED])
    else:
        table(scenes)


if __name__ == "__main__":
    main()
