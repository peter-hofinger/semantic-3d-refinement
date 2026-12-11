"""E102ad: wall-clock of the whole ResDBA pipeline on the living room, models loaded cold.

Hypothesis H0 (stated before the run): end to end, 20 views at 504x378 on the RTX 3080,
takes between 150 and 300 s with RoMa v2 over 70 % of it. It is refuted if the total is
outside that range or another stage exceeds RoMa v2's time.

Stages, each bracketed by `cuda.synchronize`: Déjà View (weights load, first forward,
second forward), the pinhole fit, `resdba.refine()`'s body in its own order (covisible
pairs, RoMa v2 load, matching, Stage 1, Stage 2, DepthPro load, prior, Stage 3) with a
fresh empty cache, so no cached match or prior is read. Accuracy of what was timed is
scored afterwards, outside the clock, by one Sim(3) onto the GT as in E102aa. The weights
come from the disk and Hugging Face caches, not the network.
"""

import json
import sys
import tempfile
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import TypeVar

import torch

RESDBA_DIR = Path("data/third_party/resdba").resolve()
ROMA_SOURCE = Path("data/third_party/romav2/src").resolve()
for entry in (ROMA_SOURCE, RESDBA_DIR):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from resdba import ResDBAConfig
from resdba.cameras import Cameras as ResCameras
from resdba.cameras import covisible_pairs
from resdba.dense_gn import dense_gauss_newton
from resdba.edge_snap import snap_edges
from resdba.matches import RoMaV2Matcher, match_views
from resdba.priors import DepthProPredictor, prior_depths
from resdba.schur_ba import sparse_bundle_adjust

from experiments.scripts.e102r_diagnostics import open_run
from experiments.scripts.e102t_snap_dev import RUN_S_DV
from src.analysis.scene_eval import git_hash, load_inputs
from src.backbone.dejaview import DejaViewBackbone
from src.evaluation.labeled import (
    LabeledCloud,
    nearest_distances,
    surface_scores,
    umeyama,
)
from src.loaders import Views
from src.refinement.cameras import Cameras, lift
from src.refinement.multiview import scene_from_geometry

SCENE = "ai_010_007_cam_00"
OUT = Path("runs/e102ad_end_to_end_timing")
STAGES: list[tuple[str, float]] = []
T = TypeVar("T")


def chamfer_cm(depth: torch.Tensor, cams: Cameras, truth: LabeledCloud) -> float:
    """Chamfer distance in cm after one Sim(3) alignment of the lifted depth."""
    world = lift(depth, cams).double().cpu().numpy()
    scale, rot, trans = umeyama(world[truth.pixels], truth.points)
    points = (scale * (world @ rot.T) + trans)[truth.pixels]
    acc = nearest_distances(truth.points, points)
    comp = nearest_distances(points, truth.points)
    return surface_scores(acc, comp)["chamfer_cm"]


def timed(label: str, fn: Callable[[], T]) -> T:
    """Run `fn`, record its synchronized seconds under `label`, return its result."""
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = fn()
    torch.cuda.synchronize()
    STAGES.append((label, time.perf_counter() - start))
    print(f"{label:34s} {STAGES[-1][1]:8.2f} s", flush=True)
    return result


def main() -> None:
    """Time every stage once and write the table."""
    assert torch.cuda.is_available(), "this measurement is for the GPU"
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    run, _ = open_run(RUN_S_DV)
    cfg_raw = run["config"]
    views_path = Path(cfg_raw["root"]) / SCENE / f"{cfg_raw['views']}.npz"
    views = Views.load(views_path)
    n, h, w = views.images.shape[:3]
    assert (n, h, w) == (20, 378, 504), views.images.shape
    peak: dict[str, float] = {}

    torch.cuda.reset_peak_memory_stats()
    total_start = time.perf_counter()
    backbone = DejaViewBackbone()
    predict = partial(backbone.predict, views)
    timed("Déjà View: weights load", backbone._load)  # noqa: SLF001
    timed("Déjà View: first forward", predict)
    geometry = timed("Déjà View: second forward", predict)
    peak["dejaview_gb"] = torch.cuda.max_memory_allocated() / 2**30
    scene = timed("pinhole fit", lambda: scene_from_geometry(geometry).to(device))
    del backbone, predict
    torch.cuda.empty_cache()

    images = torch.from_numpy(views.images).to(device).float() / 255.0
    depth = scene.depth.to(device).double()
    cams0 = Cameras.from_centres(
        scene.k.to(device), scene.rotation.to(device), scene.center.to(device)
    )
    cameras = ResCameras(cams0.k.double(), cams0.world_to_cam.double())
    cfg = ResDBAConfig()
    cache = tempfile.mkdtemp(prefix="e102ad_cache_", dir=OUT)
    assert not any(Path(cache).iterdir()), "the cache must start empty"

    torch.cuda.reset_peak_memory_stats()
    pairs = timed(
        "covisible pairs",
        lambda: covisible_pairs(depth, cameras, cfg.covis_depth, cfg.covis_min),
    )
    matcher = RoMaV2Matcher()
    timed("RoMa v2: weights load", partial(getattr, matcher, "model"))
    matches = timed(
        "RoMa v2: matching",
        partial(match_views, images, pairs, cfg, matcher, cache),
    )
    del matcher
    matches = matches.to(device)
    peak["roma_gb"] = torch.cuda.max_memory_allocated() / 2**30
    torch.cuda.reset_peak_memory_stats()
    sparse = timed(
        "Stage 1: sparse BA", lambda: sparse_bundle_adjust(cameras, depth, matches, cfg)
    )
    refined = ResCameras(cameras.k, sparse.world_to_cam)
    dense = timed(
        "Stage 2: dense residual",
        lambda: dense_gauss_newton(images, refined, depth, matches, cfg),
    )
    peak["refine_gb"] = torch.cuda.max_memory_allocated() / 2**30
    predictor = DepthProPredictor(device)
    timed("DepthPro: weights load", lambda: predictor.components)
    torch.cuda.reset_peak_memory_stats()
    prior = timed("DepthPro: prior", lambda: prior_depths(images, predictor, cache))
    peak["depthpro_gb"] = torch.cuda.max_memory_allocated() / 2**30
    final = timed(
        "Stage 3: edge snap",
        lambda: snap_edges(
            dense.depth,
            prior.to(device, torch.float64),
            radius=cfg.snap_radius,
            tau=cfg.snap_tau,
        ),
    )
    total = time.perf_counter() - total_start
    seconds = dict(STAGES)
    cold_s = total - seconds["Déjà View: second forward"]
    print(f"{'total, cold (loads + first forward)':34s} {cold_s:8.2f} s")

    inp = load_inputs(cfg_raw, SCENE, device)
    chamfer = {}
    for name, d, cams in (
        ("dejaview", depth.float(), cams0),
        ("stage2", dense.depth.float(), Cameras(cams0.k, sparse.world_to_cam.float())),
        ("resdba", final.float(), Cameras(cams0.k, sparse.world_to_cam.float())),
    ):
        chamfer[name] = chamfer_cm(d, cams, inp.truth)

    loads = [k for k in seconds if "weights load" in k]
    warm_s = sum(
        v
        for k, v in seconds.items()
        if k not in loads and k != "Déjà View: first forward"
    )
    report = {
        "scene": SCENE,
        "views": [n, h, w],
        "pairs_matched": len({tuple(sorted(p)) for p in pairs}),
        "pairs_covisible_directed": len(pairs),
        "matches": len(matches),
        "gpu": torch.cuda.get_device_name(),
        "git": git_hash(),
        "seconds": seconds,
        "cold_total_s": cold_s,
        "warm_total_s": warm_s,
        "weights_load_s": sum(seconds[k] for k in loads),
        "peak_gpu_gb": peak,
        "chamfer_cm": chamfer,
    }
    (OUT / "timing.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
