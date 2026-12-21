"""E152n: Table 1 on ScanNet++, one frozen pipeline over any backbone, and PanSt3R v2.

The pipeline is what E152m left standing, nothing else:

    views -> backbone (Déjà View or LoopMap) -> [ResDBA v2] -> SAM 3, ScanNet++ top-100
    prompts (benchmark mode, cached) -> greedy reprojection linking (Link-A, E17)
    -> `merge_touching` -> absorb only children under 500 px (E152l's size only)
    -> per-point panoptic .ply + 2nd-98th percentile boxes (E152h)

Match linking, the multicut, voting, pruning and the 3D-extent rule were refuted in
E152m and are not here. The open vocabulary (V_scene) stays in `e152m_unified`; this
runner never calls an API.

Backbones are cached beside the views: Déjà View (`dejaview_k16`, cached since E130d),
LoopMap at E102af's setting (`loopmap768`: plain weights, 8 fixed passes, long side 768,
here 768 x 512 since ScanNet++ is 3:2; LoopMap takes any grid of 16 px patches) and the
accelerated fork's defaults (`loopmapaccel768`: W8A16 trunk weights, adaptive stopping,
same grid), the last as a side readout. Each LoopMap variant runs in its own process,
since both are imported as `loopmap`. ResDBA v2 (release 774fa91, E128) runs on each
backbone exactly as `e152m_geometry` calls it. PanSt3R v2 (`e144a_panst3r_predict`, its
own environment) is scored on the same pixels with the same code.

Every arm is scored as in E152m: Chamfer distance (cm) by E128's `scorer` (one Sim(3)
on every GT pixel), pose AUC@3 / @30 (VGGT's protocol, the evaluator's `AUC_DEG`) against ScanNet++'s poses, PQ all /
things / stuff and mIoU on the true cloud, and the exact (strict) reader's count score
on the arm's own aligned points. Stage times are wall-clock with the GPU synchronized,
peaks are `torch.cuda.max_memory_allocated` reset per scene; the first scene of a stage
is run once untimed to warm the kernels.

E152p runs the same arms on Hypersim (`--dataset=hypersim`): NYU40 classes as
`scene_eval` reads them, no synonym groups (E144a), SAM 3's NYU40 masks (E130a), and
PanSt3R twice, with the NYU40 prompts SAM 3 gets and with its own top-100 list mapped
to NYU40 by ScanNet v2's `raw_category -> nyu40class` table (`to_nyu40`).

Next to E152n's scores every arm gets the exact reader's size, distance and overall,
class-agnostic PQ things (every evaluated object class read as one, `agnostic`) and
`label_metrics`' class-agnostic AP; each scene's object lists and E152h's questions are
written for Gemini (`e152o_gemini`). `.ply` clouds only for the scenes in `--ply=`.

`uv run python -m experiments.scripts.e152n_table1 <command> --split=dev
[--dataset=scannetpp|hypersim] [--scenes=<id>,...] [--ply=<id>,...]`, with command
`backbone <name>` (LoopMap needs PYTHONPATH=data/third_party/<loopmap|loopmap_accel>),
`resdba <name>`, `sam3`, `score`, `table`; `sweep` runs every stage in order, each in
its own process, and `--dry` prints the commands without running them.
"""

import json
import os
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

sys.path[:0] = [
    str(Path("data/third_party/resdba_release").resolve()),
    str(Path("data/third_party/romav2/src").resolve()),
]

from experiments.scripts import e152m_unified as m
from experiments.scripts.e128_helpers import fast_rig
from experiments.scripts.e130a_label_errors import SEGMENTS as NYU40_SEGMENTS
from experiments.scripts.e130a_label_errors import STEM, STUFF
from experiments.scripts.e130c_scannetpp import SEGMENTS, benchmark, vocabulary
from experiments.scripts.e130e_vocabulary import nyu40
from experiments.scripts.e152e_alignment import scene_of
from experiments.scripts.e152h_frontier import boxes, questions
from src.analysis.scene_eval import VOCABULARIES, git_hash
from src.evaluation.labeled import (
    BACKGROUND,
    NONE,
    LabeledCloud,
    align_output,
    ground_truth_cloud,
    label_metrics,
    nearest_distances,
    pose_auc,
    surface_scores,
    umeyama,
)
from src.evaluation.reader import LEAST
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.refinement.cameras import Cameras, lift
from src.segmentation.base import Segmentation
from src.segmentation.sam3 import Sam3ImageSegmenter, load_prompts

ROOT = Path("data/processed/scannetpp")
PROMPTS = Path("data/scannetpp/metadata/semantic_benchmark/top100.txt")
NYU40_PROMPTS = Path("configs/prompts/nyu40.txt")
THRESHOLD = 0.3  # SAM 3's detection score, as the cached top-100 masks
BACKBONES = {  # name: cached file prefix, third-party path (None: repo environment)
    "dv": ("dejaview_k16", None),
    "loopmap768": ("loopmap768", "data/third_party/loopmap"),
    "loopmapaccel768": ("loopmapaccel768", "data/third_party/loopmap_accel"),
}
WIDE, PASSES = 768, 8  # E102af's LoopMap setting (long side, fixed passes)
ARMS = {  # Table 1 row: backbone, refined by ResDBA
    "1 dv raw": ("dv", False),
    "2 dv resdba": ("dv", True),
    "3 loopmap raw": ("loopmap768", False),
    "4 loopmap resdba": ("loopmap768", True),
    "3x loopmap-accel raw": ("loopmapaccel768", False),
    "4x loopmap-accel resdba": ("loopmapaccel768", True),
}
SIDE = ("loopmapaccel768",)  # side readouts, run on ScanNet++ dev only (E152n)
E152M = {"1 dv raw": "2 dv A size", "2 dv resdba": "3 resdba A size"}
KEYS = (
    *("chamfer", "auc3", "auc30", "pq", "pq_th", "pq_st", "miou", "strict count"),
    *("strict size", "strict distance", "strict overall", "pq_agnostic", "ap_agnostic"),
)
KINDS = ("count", "size", "distance")


@dataclass(frozen=True)
class Data:
    """One dataset as the runner reads it: where, which classes, which PanSt3R arms."""

    name: str
    out: Path
    prompts: Path
    segments: str
    evaluated: tuple[str, ...]
    things: frozenset[str]
    remap: dict[str, str] | None  # ScanNet++'s raw -> benchmark map; None: as given
    panst3r: dict[str, tuple[Path, Path]]  # arm: (cache, prompts)
    renamed: dict[str, str]  # backbone: cached file prefix where not `BACKBONES`'

    def cache(self, name: str, folder: Path) -> Path:
        """A backbone's cached geometry of the scene in `folder`."""
        prefix = self.renamed.get(name, BACKBONES[name][0])
        return folder / f"{prefix}_{STEM}.npz"

    def names(self, classes: dict[int, str], arm: str = "") -> dict[int, str]:
        """Each id's evaluated class (ScanNet++'s benchmark, Hypersim's NYU40)."""
        if self.remap is not None:
            return benchmark(classes, self.remap, self.things)
        if arm.startswith("5b"):
            return {i: to_nyu40(c, nyu40(), self.evaluated) for i, c in classes.items()}
        return dict(classes)

    def folder(self, split: str, scene: str) -> Path:
        """Where a scene's views, ground truth and caches are."""
        if self.name == "scannetpp":
            return ROOT / scene
        return (
            Path("data/processed")
            / ("hypersim_val" if split == "val" else "hypersim")
            / scene
        )


def to_nyu40(cls: str, table: dict[str, str], evaluated: tuple[str, ...]) -> str:
    """A ScanNet(++) class name's NYU40 class by ScanNet's table; *otherprop* if none."""
    out = table.get(cls, "otherprop")
    return out if out in evaluated else "otherprop"


def dataset(name: str) -> Data:
    """ScanNet++ (E152n, E152o) or Hypersim (E152p)."""
    if name == "scannetpp":
        remap, things = vocabulary()
        out = Path("runs/e152n")
        return Data(
            name, out, PROMPTS, SEGMENTS, tuple(sorted(things | STUFF)), things, remap,
            {"5 panst3r": (out / "panst3r", PROMPTS)}, {},
        )  # fmt: skip
    assert name == "hypersim", name
    evaluated = tuple(VOCABULARIES["hypersim"])
    out = Path("runs/e152p")
    return Data(
        name, out, NYU40_PROMPTS, NYU40_SEGMENTS, evaluated,
        frozenset(evaluated) - STUFF, None,
        {
            "5 panst3r": (out / "panst3r", NYU40_PROMPTS),
            "5b panst3r top100": (out / "panst3r_top100", PROMPTS),
        },
        {"loopmap768": "loopmap768v504"},
    )  # fmt: skip


def scenes_of(data: Data, split: str) -> list[str]:
    """The split's scene ids (ScanNet++ as strings: YAML reads 5942004064 as an int)."""
    assert split in ("dev", "val"), f"{split}: E152n reads dev, E152o-p val once"
    if data.name == "hypersim":
        cfg = yaml.safe_load(Path("configs/hypersim.yaml").read_text())["splits"]
        return [f"{s}_{cam}" for s, cam in cfg[split].items()]
    cfg = yaml.safe_load(Path("configs/scannetpp.yaml").read_text())
    scenes = [str(s) for s in cfg["splits"][split]]
    assert all(len(s) == 10 for s in scenes), scenes
    return scenes


def timed(fn: Callable[[], Any]) -> tuple[Any, float, float]:
    """Fn's result, its wall-clock seconds (GPU synchronized) and peak GPU GB."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, time.perf_counter() - start, torch.cuda.max_memory_allocated() / 1e9


def stage_log(out: Path, stage: str, name: str, scene: str, row: dict) -> None:
    """Write one stage's timing and checks of one scene."""
    path = out / "stages" / stage / name / f"{scene}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"git": git_hash(), **row}, indent=1))


def stage_read(out: Path, stage: str, name: str, scene: str) -> dict:
    """Read what `stage_log` wrote."""
    return json.loads((out / "stages" / stage / name / f"{scene}.json").read_text())


# --- backbones ------------------------------------------------------------------------


def loopmap_predictor(name: str, passes: list[int]) -> Callable[[Views], Geometry]:
    """LoopMap at 768 px wide, plain (8 fixed passes) or accelerated (its defaults).

    Each call appends the passes the loop ran (`stop_step`) to `passes`.
    """
    from loopmap import LoopMapper  # noqa: PLC0415 - third party, per-process path

    from src.backbone.loopmap import CHECKPOINT, REVISION, to_geometry  # noqa: PLC0415

    mapper = LoopMapper.from_pretrained(CHECKPOINT, revision=REVISION, device="cuda")
    if name == "loopmap768":
        from loopmap.models.memory_efficient_inference import (  # noqa: PLC0415
            MemoryEfficientInference,
        )

        mapper.model.memory_efficient_inference = MemoryEfficientInference()

    def predict(views: Views) -> Geometry:
        height, width = views.images.shape[1:3]
        grid = (round(WIDE * height / width / 16) * 16, WIDE)
        assert abs(grid[0] / grid[1] - height / width) < 0.01, (grid, height, width)
        images = torch.from_numpy(views.images).permute(0, 3, 1, 2).float() / 255
        images = torch.nn.functional.interpolate(
            images, grid, mode="bicubic", antialias=True
        ).clamp(0, 1)
        if name == "loopmap768":
            result = mapper.loop(images, max_steps=PASSES, adaptive_stopping=False)
        else:
            result = mapper.loop(images)
        passes.append(int(result.stop_step))
        out = result.primary.to_numpy()
        return to_geometry(
            out["depth"], out["intrinsics"], out["camera_to_world"], (height, width)
        )

    return predict


def dejaview_predictor() -> Callable[[Views], Geometry]:
    """Déjà View as cached since E130d (K = 16)."""
    from src.backbone.dejaview import DejaViewBackbone  # noqa: PLC0415 - heavy import

    return DejaViewBackbone().predict


def backbone(name: str, folders: list[Path], data: Data) -> None:
    """Predict (or, if cached, re-predict for timing and compare) every scene."""
    passes: list[int] = []
    predict = dejaview_predictor() if name == "dv" else loopmap_predictor(name, passes)
    warm = Views.load(folders[0] / f"{STEM}.npz")
    predict(warm)
    for folder in folders:
        views = Views.load(folder / f"{STEM}.npz")
        geo, seconds, peak = timed(lambda v=views: predict(v))
        path = data.cache(name, folder)
        row: dict = {"seconds": seconds, "peak_gb": peak}
        if passes:
            row["passes"] = passes[-1]
        if path.is_file():
            cached = Geometry.load(path)
            change = np.abs(np.log(geo.depth / cached.depth))
            row["cached log-depth change"] = {
                "median": float(np.median(change)),
                "max": float(change.max()),
            }
        else:
            geo.save(path)
        stage_log(data.out, "backbone", name, folder.name, row)
        print(name, folder.name, json.dumps(row), flush=True)


def raw_geometry(name: str, folder: Path, data: Data) -> Geometry:
    """A backbone's cached geometry of one scene."""
    return Geometry.load(data.cache(name, folder))


# --- ResDBA v2 ------------------------------------------------------------------------


def resdba(name: str, folders: list[Path], data: Data) -> None:
    """ResDBA v2 on a backbone, as `e152m_geometry.run` calls it; geometry cached."""
    from resdba.cameras import Cameras as RigCameras  # noqa: PLC0415 - third party
    from resdba.config import ResDBAConfig  # noqa: PLC0415
    from resdba.pipeline import match_views, one_camera, refine  # noqa: PLC0415
    from resdba.roma import load_roma  # noqa: PLC0415

    model, cfg = load_roma(), ResDBAConfig()

    def run(views: Views, geo: Geometry) -> Any:  # noqa: ANN401 - resdba's result
        depth, k, to_cam = fast_rig(geo)
        images = torch.from_numpy(views.images).cuda().float() / 255
        shared = one_camera(k.double(), *depth.shape[1:])
        found = match_views(
            images, depth.double(), RigCameras(shared, to_cam.double()), cfg, model
        )
        return refine(images, depth, k, to_cam, cfg, matches=found)

    first = folders[0]
    run(Views.load(first / f"{STEM}.npz"), raw_geometry(name, first, data))
    for folder in folders:
        views = Views.load(folder / f"{STEM}.npz")
        got, seconds, peak = timed(
            lambda v=views, f=folder: run(v, raw_geometry(name, f, data))
        )
        k = got.k.double().cpu().numpy().copy()
        k[:, :2, 2] += 0.5
        path = data.out / "geometry" / name / f"{folder.name}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            depth=got.depth.float().cpu().numpy(),
            intrinsics=k.astype(np.float32),
            cam_to_world=np.linalg.inv(got.world_to_cam.double().cpu().numpy()).astype(
                np.float32
            ),
        )
        row = {"seconds": seconds, "peak_gb": peak}
        stage_log(data.out, "resdba", name, folder.name, row)
        print("resdba", name, folder.name, json.dumps(row), flush=True)


def refined_geometry(name: str, scene: str, out: Path) -> Geometry:
    """ResDBA's cached geometry on a backbone, a pinhole per view."""
    with np.load(out / "geometry" / name / f"{scene}.npz") as f:
        depth, k, pose = f["depth"], f["intrinsics"], f["cam_to_world"]
    assert np.isfinite(depth).all() and (depth > 0).all(), scene
    return Geometry(depth, np.ones_like(depth), k, pose)


# --- SAM 3 ----------------------------------------------------------------------------


def sam3(folders: list[Path], data: Data) -> None:
    """Time SAM 3 with the dataset's prompts and check it against the cached masks."""
    synonyms = load_prompts([data.prompts])
    segmenter = Sam3ImageSegmenter(
        prompts=tuple(synonyms), synonyms=synonyms, threshold=THRESHOLD
    )
    segmenter.segment(Views.load(folders[0] / f"{STEM}.npz"))
    for folder in folders:
        views = Views.load(folder / f"{STEM}.npz")
        seg, seconds, peak = timed(lambda v=views: segmenter.segment(v))
        cached = Segmentation.load(folder / data.segments)
        same = float((seg.instance_ids == cached.instance_ids).mean())
        row = {"seconds": seconds, "peak_gb": peak, "pixels as cached": same}
        stage_log(data.out, "sam3", data.prompts.stem, folder.name, row)
        print("sam3", folder.name, json.dumps(row), flush=True)


# --- scoring --------------------------------------------------------------------------


def lifted(masks: Path, geo: Geometry, valid: np.ndarray) -> Segmentation:
    """Cached SAM 3 masks -> Link-A -> merge_touching -> absorb children under 500 px."""
    bench = Segmentation.load(masks)
    touching, pairs, px, _ = m.fragments(
        m.linked(bench, geo, "A", {}), geo, valid, STUFF
    )
    return m.absorbed(touching, pairs, px < LEAST)


def rig_of(geo: Geometry, *, refined: bool) -> tuple[Cameras, torch.Tensor]:
    """The pinhole rig and depth E128's `scorer` lifts: ResDBA's, or fitted to rays."""
    if refined:
        k = torch.from_numpy(geo.intrinsics).double()
        k[:, :2, 2] -= 0.5
        to_cam = torch.linalg.inv(torch.from_numpy(geo.cam_to_world).double())
        return Cameras(k.float(), to_cam.float()), torch.from_numpy(geo.depth)
    depth, k, to_cam = fast_rig(geo, device="cpu")
    return Cameras(k, to_cam), depth


def chamfer(points: np.ndarray, target: LabeledCloud) -> float:
    """E128 `scorer`'s Chamfer distance (cm) of (V, H, W, 3) points: Sim(3), both ways."""
    aligned = align_output(target, points.astype(np.float64))[0]
    there = nearest_distances(target.points, aligned)
    back = nearest_distances(aligned, target.points)
    return float(surface_scores(there, back)["chamfer_cm"])


def onto_truth(points: np.ndarray, truth: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """(V, H, W, 3) points moved by the Sim(3) that fits their valid pixels to truth's."""
    raw = points.astype(np.float64)
    s, r, t = umeyama(raw[valid], truth[valid])
    return s * raw @ r.T + t


def export(scene: str, arm: str, seg: Segmentation, names: dict, ctx: dict) -> list:
    """The arm's percentile list (and .ply of valid pixels if asked); the list."""
    valid, points, out = ctx["valid"], ctx["aligned"], ctx["data"].out
    labels = (seg.instance_ids, names)
    listed = boxes(labels, points, valid, pct=True)
    order = sorted(set(names.values()))
    tag = f"{scene}__{arm.replace(' ', '_')}"
    if ctx["ply"]:
        ids = seg.instance_ids[valid]
        cls = np.array(
            [order.index(names[i]) if i in names else -1 for i in ids.tolist()]
        )
        m.ply(out / "ply" / f"{tag}.ply", points[valid], ctx["image"][valid], ids, cls)
    (out / "lists" / f"{tag}.json").parent.mkdir(parents=True, exist_ok=True)
    (out / "lists" / f"{tag}.json").write_text(
        json.dumps({"classes": order, "objects": listed}, indent=1)
    )
    return listed


def agnostic(
    cloud: LabeledCloud,
    evaluated: list[str],
    ids: np.ndarray,
    names: dict,
    scores: dict,
) -> float:
    """PQ things with every evaluated object class read as one (wall etc. kept)."""

    def one(c: dict[int, str]) -> dict[int, str]:
        return {
            i: "object" if n in evaluated and n not in BACKGROUND else n
            for i, n in c.items()
        }

    truth = LabeledCloud(cloud.points, cloud.instance, one(cloud.classes), cloud.pixels)
    kept = ["object", *(c for c in evaluated if c in BACKGROUND)]
    at = ids[cloud.pixels].astype(np.int64)
    got = label_metrics(truth, np.where(at >= 0, at, NONE), one(names), scores, kept)
    return float(got["pq_th"])


def reader_means(strict: dict[str, list[float]]) -> dict[str, float]:
    """The exact reader's mean per kind (percent) and their mean; nan if none asked."""
    out = {
        f"strict {k}": 100 * float(np.mean(strict[k])) if strict[k] else float("nan")
        for k in KINDS
    }
    out["strict overall"] = float(np.nanmean(list(out.values())))
    return out


def measured(seg: Segmentation, ctx: dict, arm: str = "") -> dict:
    """E152m's PQ / mIoU / exact reader / split counts, class-agnostic PQ / AP."""
    data, sc = ctx["data"], ctx["sc"]
    names = data.names(seg.classes, arm)
    row = m.measured(
        (seg.instance_ids, names), seg.scores, sc, ctx["aligned"], data.things
    )
    row |= reader_means(row.pop("strict"))
    row["pq_agnostic"] = agnostic(
        sc.cloud, sc.evaluated, seg.instance_ids, names, seg.scores
    )
    return row | {"names": names}


def score_scene(folder: Path, data: Data, *, ply: bool) -> dict:
    """Every Table 1 arm of one scene with the truth as a sanity arm."""
    scene = folder.name
    views = Views.load(folder / f"{STEM}.npz")
    gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
    if data.remap is None:
        sc = scene_of(gt, views, data.names(gt.classes), {}, list(data.evaluated))
    else:
        sc = scene_of(gt, views, data.names(gt.classes))
    valid = sc.truth[2]
    target = ground_truth_cloud(
        gt.depth, gt.instance_ids, gt.classes, views.intrinsics, views.cam_to_world
    )
    base = {"sc": sc, "valid": valid, "image": views.images, "data": data, "ply": ply}
    out: dict = {"arms": {}, "questions": questions(sc)}
    truth = Segmentation(gt.instance_ids, dict(gt.classes))
    ctx = base | {"aligned": sc.points}
    row = measured(truth, ctx)
    true_list = boxes((gt.instance_ids, row.pop("names")), sc.points, valid, pct=False)
    (data.out / "lists" / f"{scene}__0_truth.json").parent.mkdir(
        parents=True, exist_ok=True
    )
    (data.out / "lists" / f"{scene}__0_truth.json").write_text(
        json.dumps({"objects": true_list}, indent=1)
    )
    own = pose_auc(views.cam_to_world, views.cam_to_world)
    sanity = {
        "chamfer": chamfer(sc.points, target),
        "auc3": own["pose_auc_3"],
        "auc30": own["pose_auc_30"],
        **row,
    }
    assert sanity["pq"] == sanity["miou"] == sanity["auc3"] == 1.0, sanity
    assert sanity["pq_agnostic"] == 1.0, sanity
    assert sanity["chamfer"] < 1e-6, sanity["chamfer"]
    out["arms"]["0 truth"] = sanity
    masks = folder / data.segments
    for arm, (name, refined) in ARMS.items():
        if not data.cache(name, folder).is_file():
            continue
        geo = (
            refined_geometry(name, scene, data.out)
            if refined
            else raw_geometry(name, folder, data)
        )
        rig, depth = rig_of(geo, refined=refined)
        lifted_points = lift(depth.float(), rig).double().numpy()
        poses = torch.linalg.inv(rig.world_to_cam.double()).numpy()
        ctx = base | {"aligned": onto_truth(geo.world_points(), sc.points, valid)}
        seg, seconds, _ = timed(lambda c=ctx, g=geo: lifted(masks, g, c["valid"]))
        row = measured(seg, ctx)
        export(scene, arm, seg, row.pop("names"), ctx)
        out["arms"][arm] = {
            "chamfer": chamfer(lifted_points, target),
            "auc3": pose_auc(poses, views.cam_to_world)["pose_auc_3"],
            "auc30": pose_auc(poses, views.cam_to_world)["pose_auc_30"],
            "lift seconds": seconds,
            **row,
        }
    for arm, (cache, _) in data.panst3r.items():
        path = cache / f"{scene}.npz"
        if not path.is_file():
            continue
        seg = Segmentation.load(path)
        with np.load(path) as f:
            points, poses, meta = f["points"], f["cam_to_world"], str(f["meta"])
        ctx = base | {"aligned": onto_truth(points, sc.points, valid)}
        row = measured(seg, ctx, arm)
        export(scene, arm, seg, row.pop("names"), ctx)
        out["arms"][arm] = {
            "chamfer": chamfer(points, target),
            "auc3": pose_auc(poses, views.cam_to_world)["pose_auc_3"],
            "auc30": pose_auc(poses, views.cam_to_world)["pose_auc_30"],
            **row,
            "meta": json.loads(meta),
        }
    if data.name == "scannetpp" and Path(f"runs/e152m/score/{scene}.json").is_file():
        reproduced(scene, out["arms"], data.out)
    print(
        scene,
        json.dumps({a: round(r["pq_th"], 3) for a, r in out["arms"].items()}),
        flush=True,
    )
    return out


def reproduced(scene: str, arms: dict, out: Path) -> None:
    """Arms 1 and 2 against E152m's arms 2 and 3 (dev): identical, or how far off."""
    e152m = json.loads(Path(f"runs/e152m/score/{scene}.json").read_text())["arms"]
    geometry = json.loads(Path("runs/e152m/geometry/log.json").read_text())["scenes"]
    for arm, old in E152M.items():
        new, was = arms[arm], e152m[old]
        same = all(new[k] == was[k] for k in ("pq", "pq_th", "pq_st", "miou"))
        cm = geometry[scene]["chamfer_cm"]["resdba" if "resdba" in arm else "dv"]
        new["e152m"] = {"labels identical": same, "chamfer change": new["chamfer"] - cm}
        if arm == "1 dv raw":
            assert same, f"{scene}: arm 1 does not reproduce E152m's labels"
            assert abs(new["chamfer"] - cm) < 1e-4, (scene, new["chamfer"], cm)
        if arm == "2 dv resdba" and same_geometry(scene, out):
            assert same, f"{scene}: same ResDBA geometry, other labels"


def same_geometry(scene: str, out: Path) -> bool:
    """Whether this run's ResDBA on Déjà View equals E152m's to the last bit."""
    with (
        np.load(out / "geometry" / "dv" / f"{scene}.npz") as a,
        np.load(Path("runs/e152m/geometry") / f"{scene}.npz") as b,
    ):
        return bool(np.array_equal(a["depth"], b["depth"]))


def score(folders: list[Path], split: str, data: Data, ply: set[str]) -> None:
    """Score every scene into <out>/score/<split>/<scene>.json."""
    for folder in folders:
        row = {"git": git_hash(), **score_scene(folder, data, ply=folder.name in ply)}
        path = data.out / "score" / split / f"{folder.name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(row, indent=1))


# --- table ----------------------------------------------------------------------------


def seconds_of(arm: str, scene: str, row: dict, data: Data) -> dict[str, float]:
    """Wall-clock per stage of one arm and scene, and the stage peak GB."""
    if arm in data.panst3r:
        meta = row["meta"]
        return {"total": meta["seconds"], "peak_gb": meta["peak_gb"]}
    name, refined = ARMS[arm]
    stages = {
        "backbone": stage_read(data.out, "backbone", name, scene),
        "sam3": stage_read(data.out, "sam3", data.prompts.stem, scene),
    }
    if refined:
        stages["resdba"] = stage_read(data.out, "resdba", name, scene)
    out = {k: v["seconds"] for k, v in stages.items()} | {"lift": row["lift seconds"]}
    out["total"] = sum(out.values())
    out["peak_gb"] = max(v["peak_gb"] for v in stages.values())
    return out


def contrast(a: np.ndarray, b: np.ndarray) -> dict:
    """Mean, sd, scenes up / down of a - b, over scenes where both have a value."""
    d = (a - b)[np.isfinite(a - b)]
    return {
        "mean": float(d.mean()),
        "sd": float(d.std(ddof=1)),
        "up": int((d > 0).sum()),
        "down": int((d < 0).sum()),
    }


CONTRASTS = (
    ("4 loopmap resdba", "2 dv resdba"),
    ("3 loopmap raw", "1 dv raw"),
    ("2 dv resdba", "1 dv raw"),
    ("4 loopmap resdba", "3 loopmap raw"),
    ("4x loopmap-accel resdba", "4 loopmap resdba"),
    ("2 dv resdba", "5 panst3r"),
    ("4 loopmap resdba", "5 panst3r"),
    ("3 loopmap raw", "5 panst3r"),
    ("5 panst3r", "5b panst3r top100"),
)


def table(scenes: list[str], split: str, data: Data) -> dict:
    """Means per arm (over scenes that have the value), medians of time, peak GB."""
    rows = {
        s: json.loads((data.out / "score" / split / f"{s}.json").read_text())["arms"]
        for s in scenes
    }
    arms = [a for a in rows[scenes[0]] if all(a in r for r in rows.values())]
    per = {
        a: {k: np.array([rows[s][a].get(k, np.nan) for s in scenes]) for k in KEYS}
        for a in arms
    }
    time = {
        a: [seconds_of(a, s, rows[s][a], data) for s in scenes]
        for a in arms
        if a[0] != "0"
    }
    summary = {
        "git": git_hash(),
        "dataset": data.name,
        "split": split,
        "scenes": scenes,
        "means": {
            a: {k: float(np.nanmean(v)) for k, v in per[a].items()} for a in arms
        },
        "time": {
            a: {
                k: float(np.median([t[k] for t in ts])) for k in ts[0] if k != "peak_gb"
            }
            | {"peak_gb": max(t["peak_gb"] for t in ts)}
            for a, ts in time.items()
        },
        "contrasts": {
            f"{a} - {b} | {k}": contrast(per[a][k], per[b][k])
            for a, b in CONTRASTS
            if a in per and b in per
            for k in KEYS
        },
    }
    path = data.out / f"table1_{split}.json"
    path.write_text(json.dumps(summary, indent=1))
    head = "| arm | " + " | ".join(KEYS) + " | median s | peak GB |"
    print(head, "\n|" + "---|" * (len(KEYS) + 3), sep="")
    for a in arms:
        t = summary["time"].get(a, {"total": float("nan"), "peak_gb": float("nan")})
        cells = " | ".join(f"{summary['means'][a][k]:.3f}" for k in KEYS)
        print(f"| {a} | {cells} | {t['total']:.1f} | {t['peak_gb']:.2f} |")
    return summary


# --- sweep ----------------------------------------------------------------------------


def sweep(data: Data, split: str, flags: list[str], *, dry: bool) -> None:
    """Every stage of a table on a split, each in its own process, in order."""
    me = [sys.executable, "-m", "experiments.scripts.e152n_table1"]
    folders = [str(data.folder(split, s)) for s in chosen(data, split, flags)]
    run = {
        n: p
        for n, (_, p) in BACKBONES.items()
        if n not in SIDE or (data.name, split) == ("scannetpp", "dev")
    }
    steps: list[tuple[list[str], dict[str, str]]] = [
        ([*me, "backbone", name, *flags], {"PYTHONPATH": path} if path else {})
        for name, path in run.items()
    ]
    steps += [([*me, "resdba", name, *flags], {}) for name in run]
    steps += [([*me, "sam3", *flags], {})]
    steps += [
        (
            [
                "data/third_party/panst3r/.venv/bin/python",
                "experiments/scripts/e144a_panst3r_predict.py",
                f"--prompts={prompts}",
                f"--out={cache}",
                *folders,
            ],
            {},
        )
        for cache, prompts in data.panst3r.values()
    ]
    steps += [([*me, "score", *flags], {}), ([*me, "table", *flags], {})]
    for cmd, env in steps:
        print(" ".join(f"{k}={v}" for k, v in env.items()), *cmd, flush=True)
        if not dry:
            subprocess.run(cmd, env=os.environ | env, check=True)  # noqa: S603 - own commands


def chosen(data: Data, split: str, flags: list[str]) -> list[str]:
    """The split's scenes, or those of it named by `--scenes=`."""
    every = scenes_of(data, split)
    named = [f[9:].split(",") for f in flags if f.startswith("--scenes=")]
    if not named:
        return every
    assert set(named[0]) <= set(every), f"{named[0]} not all in {split}"
    return [s for s in every if s in named[0]]


def main() -> None:
    """Dispatch one command (see the module docstring)."""
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    given = [a for a in sys.argv[1:] if a.startswith("--") and a != "--dry"]
    flags = dict([*a[2:].split("=", 1), ""][:2] for a in sys.argv[1:] if a[:2] == "--")
    split = flags.get("split", "dev")
    data = dataset(flags.get("dataset", "scannetpp"))
    command, rest = args[0], args[1:]
    if command == "sweep":
        sweep(data, split, given, dry="dry" in flags)
        return
    scenes = chosen(data, split, given)
    folders = [data.folder(split, s) for s in scenes]
    if command == "backbone":
        backbone(rest[0], folders, data)
    elif command == "resdba":
        resdba(rest[0], folders, data)
    elif command == "sam3":
        sam3(folders, data)
    elif command == "score":
        ply = set(flags["ply"].split(",")) if flags.get("ply") else set()
        score(folders, split, data, ply)
    elif command == "table":
        table(scenes, split, data)
    else:
        sys.exit(f"unknown command {command}")


if __name__ == "__main__":
    main()
