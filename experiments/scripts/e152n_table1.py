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

`uv run python -m experiments.scripts.e152n_table1 <command> --split=dev`, with command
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
from experiments.scripts.e130a_label_errors import STEM, STUFF
from experiments.scripts.e130c_scannetpp import SEGMENTS, benchmark, vocabulary
from experiments.scripts.e152e_alignment import scene_of
from experiments.scripts.e152h_frontier import boxes
from src.analysis.scene_eval import git_hash
from src.evaluation.labeled import (
    LabeledCloud,
    align_output,
    ground_truth_cloud,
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
OUT = Path("runs/e152n")
PANST3R = OUT / "panst3r"
PROMPTS = Path("data/scannetpp/metadata/semantic_benchmark/top100.txt")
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
E152M = {"1 dv raw": "2 dv A size", "2 dv resdba": "3 resdba A size"}
KEYS = ("chamfer", "auc3", "auc30", "pq", "pq_th", "pq_st", "miou", "strict count")


def scenes_of(split: str) -> list[str]:
    """The split's scene ids as strings (YAML reads 5942004064 as an int); no test."""
    assert split in ("dev", "val"), f"{split}: E152n reads dev, and val once"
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


def stage_log(stage: str, name: str, scene: str, row: dict) -> None:
    """Write one stage's timing and checks of one scene."""
    path = OUT / "stages" / stage / name / f"{scene}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"git": git_hash(), **row}, indent=1))


def stage_read(stage: str, name: str, scene: str) -> dict:
    """Read what `stage_log` wrote."""
    return json.loads((OUT / "stages" / stage / name / f"{scene}.json").read_text())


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


def backbone(name: str, scenes: list[str]) -> None:
    """Predict (or, if cached, re-predict for timing and compare) every scene."""
    prefix, _ = BACKBONES[name]
    passes: list[int] = []
    predict = dejaview_predictor() if name == "dv" else loopmap_predictor(name, passes)
    warm = Views.load(ROOT / scenes[0] / f"{STEM}.npz")
    predict(warm)
    for scene in scenes:
        views = Views.load(ROOT / scene / f"{STEM}.npz")
        geo, seconds, peak = timed(lambda v=views: predict(v))
        path = ROOT / scene / f"{prefix}_{STEM}.npz"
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
        stage_log("backbone", name, scene, row)
        print(name, scene, json.dumps(row), flush=True)


def raw_geometry(name: str, scene: str) -> Geometry:
    """A backbone's cached geometry of one scene."""
    return Geometry.load(ROOT / scene / f"{BACKBONES[name][0]}_{STEM}.npz")


# --- ResDBA v2 ------------------------------------------------------------------------


def resdba(name: str, scenes: list[str]) -> None:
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

    first = scenes[0]
    run(Views.load(ROOT / first / f"{STEM}.npz"), raw_geometry(name, first))
    for scene in scenes:
        views = Views.load(ROOT / scene / f"{STEM}.npz")
        out, seconds, peak = timed(
            lambda v=views, s=scene: run(v, raw_geometry(name, s))
        )
        k = out.k.double().cpu().numpy().copy()
        k[:, :2, 2] += 0.5
        path = OUT / "geometry" / name / f"{scene}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            depth=out.depth.float().cpu().numpy(),
            intrinsics=k.astype(np.float32),
            cam_to_world=np.linalg.inv(out.world_to_cam.double().cpu().numpy()).astype(
                np.float32
            ),
        )
        row = {"seconds": seconds, "peak_gb": peak}
        stage_log("resdba", name, scene, row)
        print("resdba", name, scene, json.dumps(row), flush=True)


def refined_geometry(name: str, scene: str) -> Geometry:
    """ResDBA's cached geometry on a backbone, a pinhole per view."""
    with np.load(OUT / "geometry" / name / f"{scene}.npz") as f:
        depth, k, pose = f["depth"], f["intrinsics"], f["cam_to_world"]
    assert np.isfinite(depth).all() and (depth > 0).all(), scene
    return Geometry(depth, np.ones_like(depth), k, pose)


# --- SAM 3 ----------------------------------------------------------------------------


def sam3(scenes: list[str]) -> None:
    """Time SAM 3 with the top-100 prompts and check it against the cached masks."""
    synonyms = load_prompts([PROMPTS])
    segmenter = Sam3ImageSegmenter(
        prompts=tuple(synonyms), synonyms=synonyms, threshold=THRESHOLD
    )
    segmenter.segment(Views.load(ROOT / scenes[0] / f"{STEM}.npz"))
    for scene in scenes:
        views = Views.load(ROOT / scene / f"{STEM}.npz")
        seg, seconds, peak = timed(lambda v=views: segmenter.segment(v))
        cached = Segmentation.load(ROOT / scene / SEGMENTS)
        same = float((seg.instance_ids == cached.instance_ids).mean())
        row = {"seconds": seconds, "peak_gb": peak, "pixels as cached": same}
        stage_log("sam3", "top100", scene, row)
        print("sam3", scene, json.dumps(row), flush=True)


# --- scoring --------------------------------------------------------------------------


def lifted(scene: str, geo: Geometry, valid: np.ndarray) -> Segmentation:
    """Cached SAM 3 masks -> Link-A -> merge_touching -> absorb children under 500 px."""
    bench = Segmentation.load(ROOT / scene / SEGMENTS)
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
    """The arm's labelled cloud (.ply, valid pixels) and percentile list; the list."""
    valid, points = ctx["valid"], ctx["aligned"]
    labels = (seg.instance_ids, names)
    listed = boxes(labels, points, valid, pct=True)
    order = sorted(set(names.values()))
    ids = seg.instance_ids[valid]
    cls = np.array([order.index(names[i]) if i in names else -1 for i in ids.tolist()])
    tag = f"{scene}__{arm.replace(' ', '_')}"
    m.ply(OUT / "ply" / f"{tag}.ply", points[valid], ctx["image"][valid], ids, cls)
    (OUT / "lists" / f"{tag}.json").parent.mkdir(parents=True, exist_ok=True)
    (OUT / "lists" / f"{tag}.json").write_text(
        json.dumps({"classes": order, "objects": listed}, indent=1)
    )
    return listed


def measured(seg: Segmentation, ctx: dict) -> dict:
    """E152m's PQ / mIoU / exact reader / split counts with the benchmark names."""
    names = benchmark(seg.classes, *ctx["vocab"])
    row = m.measured((seg.instance_ids, names), seg.scores, ctx["sc"], ctx["aligned"])
    row["strict count"] = 100 * float(np.mean(row.pop("strict")["count"]))
    return row | {"names": names}


def score_scene(scene: str) -> dict:
    """Every Table 1 arm of one scene with the truth as a sanity arm."""
    folder = ROOT / scene
    views = Views.load(folder / f"{STEM}.npz")
    gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
    remap, things = vocabulary()
    sc = scene_of(gt, views, benchmark(gt.classes, remap, things))
    valid = sc.truth[2]
    target = ground_truth_cloud(
        gt.depth, gt.instance_ids, gt.classes, views.intrinsics, views.cam_to_world
    )
    base = {"sc": sc, "valid": valid, "image": views.images, "vocab": (remap, things)}
    out: dict = {"arms": {}}
    truth = Segmentation(gt.instance_ids, dict(gt.classes))
    ctx = base | {"aligned": sc.points}
    row = measured(truth, ctx)
    row.pop("names")
    own = pose_auc(views.cam_to_world, views.cam_to_world)
    sanity = {
        "chamfer": chamfer(sc.points, target),
        "auc3": own["pose_auc_3"],
        "auc30": own["pose_auc_30"],
        **row,
    }
    assert sanity["pq"] == sanity["miou"] == sanity["auc3"] == 1.0, sanity
    assert sanity["chamfer"] < 1e-6, sanity["chamfer"]
    out["arms"]["0 truth"] = sanity
    for arm, (name, refined) in ARMS.items():
        if not (folder / f"{BACKBONES[name][0]}_{STEM}.npz").is_file():
            continue
        geo = refined_geometry(name, scene) if refined else raw_geometry(name, scene)
        rig, depth = rig_of(geo, refined=refined)
        lifted_points = lift(depth.float(), rig).double().numpy()
        poses = torch.linalg.inv(rig.world_to_cam.double()).numpy()
        ctx = base | {"aligned": onto_truth(geo.world_points(), sc.points, valid)}
        seg, seconds, _ = timed(lambda c=ctx, g=geo: lifted(scene, g, c["valid"]))
        row = measured(seg, ctx)
        export(scene, arm, seg, row.pop("names"), ctx)
        out["arms"][arm] = {
            "chamfer": chamfer(lifted_points, target),
            "auc3": pose_auc(poses, views.cam_to_world)["pose_auc_3"],
            "auc30": pose_auc(poses, views.cam_to_world)["pose_auc_30"],
            "lift seconds": seconds,
            **row,
        }
    path = PANST3R / f"{scene}.npz"
    if path.is_file():
        seg = Segmentation.load(path)
        with np.load(path) as f:
            points, poses, meta = f["points"], f["cam_to_world"], str(f["meta"])
        ctx = base | {"aligned": onto_truth(points, sc.points, valid)}
        row = measured(seg, ctx)
        export(scene, "5 panst3r", seg, row.pop("names"), ctx)
        out["arms"]["5 panst3r"] = {
            "chamfer": chamfer(points, target),
            "auc3": pose_auc(poses, views.cam_to_world)["pose_auc_3"],
            "auc30": pose_auc(poses, views.cam_to_world)["pose_auc_30"],
            **row,
            "meta": json.loads(meta),
        }
    reproduced(scene, out["arms"])
    print(
        scene,
        json.dumps({a: round(r["pq_th"], 3) for a, r in out["arms"].items()}),
        flush=True,
    )
    return out


def reproduced(scene: str, arms: dict) -> None:
    """Arms 1 and 2 against E152m's arms 2 and 3: identical, or how far off and why."""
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
        if arm == "2 dv resdba" and same_geometry(scene):
            assert same, f"{scene}: same ResDBA geometry, other labels"


def same_geometry(scene: str) -> bool:
    """Whether this run's ResDBA on Déjà View equals E152m's to the last bit."""
    with (
        np.load(OUT / "geometry" / "dv" / f"{scene}.npz") as a,
        np.load(Path("runs/e152m/geometry") / f"{scene}.npz") as b,
    ):
        return bool(np.array_equal(a["depth"], b["depth"]))


def score(scenes: list[str], split: str) -> None:
    """Score every scene of a split into runs/e152n/score/<split>/<scene>.json."""
    for scene in scenes:
        row = {"git": git_hash(), **score_scene(scene)}
        path = OUT / "score" / split / f"{scene}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(row, indent=1))


# --- table ----------------------------------------------------------------------------


def seconds_of(arm: str, scene: str, row: dict) -> dict[str, float]:
    """Wall-clock per stage of one arm and scene, and the stage peak GB."""
    if arm == "5 panst3r":
        meta = row["meta"]
        return {"total": meta["seconds"], "peak_gb": meta["peak_gb"]}
    name, refined = ARMS[arm]
    stages = {
        "backbone": stage_read("backbone", name, scene),
        "sam3": stage_read("sam3", "top100", scene),
    }
    if refined:
        stages["resdba"] = stage_read("resdba", name, scene)
    out = {k: v["seconds"] for k, v in stages.items()} | {"lift": row["lift seconds"]}
    out["total"] = sum(out.values())
    out["peak_gb"] = max(v["peak_gb"] for v in stages.values())
    return out


def contrast(a: np.ndarray, b: np.ndarray) -> dict:
    """Mean, sd, scenes up / down of a - b."""
    d = a - b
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
)


def table(scenes: list[str], split: str) -> dict:
    """Means per arm, medians of time, max of peak GB, the contrasts; printed."""
    rows = {
        s: json.loads((OUT / "score" / split / f"{s}.json").read_text())["arms"]
        for s in scenes
    }
    arms = [a for a in rows[scenes[0]] if all(a in r for r in rows.values())]
    per = {
        a: {k: np.array([rows[s][a].get(k, np.nan) for s in scenes]) for k in KEYS}
        for a in arms
    }
    time = {
        a: [seconds_of(a, s, rows[s][a]) for s in scenes] for a in arms if a[0] != "0"
    }
    summary = {
        "git": git_hash(),
        "split": split,
        "scenes": scenes,
        "means": {a: {k: float(v.mean()) for k, v in per[a].items()} for a in arms},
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
    path = OUT / f"table1_{split}.json"
    path.write_text(json.dumps(summary, indent=1))
    head = "| arm | " + " | ".join(KEYS) + " | median s | peak GB |"
    print(head, "\n|" + "---|" * (len(KEYS) + 3), sep="")
    for a in arms:
        t = summary["time"].get(a, {"total": float("nan"), "peak_gb": float("nan")})
        cells = " | ".join(f"{summary['means'][a][k]:.3f}" for k in KEYS)
        print(f"| {a} | {cells} | {t['total']:.1f} | {t['peak_gb']:.2f} |")
    return summary


# --- sweep ----------------------------------------------------------------------------


def sweep(split: str, *, dry: bool) -> None:
    """Every stage of Table 1 on a split, each in its own process, in order."""
    me = [sys.executable, "-m", "experiments.scripts.e152n_table1"]
    flag = f"--split={split}"
    folders = [str(ROOT / s) for s in scenes_of(split)]
    steps: list[tuple[list[str], dict[str, str]]] = [
        ([*me, "backbone", name, flag], {"PYTHONPATH": path} if path else {})
        for name, (_, path) in BACKBONES.items()
    ]
    steps += [([*me, "resdba", name, flag], {}) for name in BACKBONES]
    steps += [
        ([*me, "sam3", flag], {}),
        (
            [
                "data/third_party/panst3r/.venv/bin/python",
                "experiments/scripts/e144a_panst3r_predict.py",
                f"--prompts={PROMPTS}",
                f"--out={PANST3R}",
                *folders,
            ],
            {},
        ),
        ([*me, "score", flag], {}),
        ([*me, "table", flag], {}),
    ]
    for cmd, env in steps:
        print(" ".join(f"{k}={v}" for k, v in env.items()), *cmd, flush=True)
        if not dry:
            subprocess.run(cmd, env=os.environ | env, check=True)  # noqa: S603 - own commands


def main() -> None:
    """Dispatch one command (see the module docstring)."""
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = dict(
        [*a[2:].split("=", 1), ""][:2] for a in sys.argv[1:] if a.startswith("--")
    )
    split = flags.get("split", "dev")
    command, rest = args[0], args[1:]
    if command == "sweep":
        sweep(split, dry="dry" in flags)
        return
    scenes = scenes_of(split)
    if command == "backbone":
        backbone(rest[0], scenes)
    elif command == "resdba":
        resdba(rest[0], scenes)
    elif command == "sam3":
        sam3(scenes)
    elif command == "score":
        score(scenes, split)
    elif command == "table":
        table(scenes, split)
    else:
        sys.exit(f"unknown command {command}")


if __name__ == "__main__":
    main()
