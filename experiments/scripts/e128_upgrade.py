"""E128v2: variants of the linear solver on the tuning scenes, with matches kept on disk.

Matches, the edge network's output and the true cloud of a scene are stored once, so a
variant costs a solve, a snap and a score. Scores are for choosing, not for latency. The
Chamfer distance queries every 8th pixel of each cloud against all pixels of the other,
which is an unbiased sample of the full protocol; the splits in `FINAL` are scored in full,
with normal consistency. `agree` is the same distance between the
refined Deja View and LoopMap clouds, each aligned to the truth.

`uv run python -m experiments.scripts.e128_upgrade <split>[,<split>] <arm> ...`
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.spatial import cKDTree

from experiments.scripts.e128_accuracy import edges, subset
from experiments.scripts.e128_common import (
    ROOTS,
    STEM,
    Cameras,
    Case,
    GroundTruth,
    Matches,
    SceneMatcher,
    Views,
    chosen_pairs,
    folders,
    lattice,
    matched,
    refined,
    rig_of,
    roma,
    shared,
    similarity,
    start_cameras,
)
from experiments.scripts.e128_helpers import Arm, arms, sharp_prior
from src.evaluation.labeled import (
    LabeledCloud,
    ground_truth_cloud,
    pose_auc,
    surface_metrics,
    umeyama,
)
from src.geometry import Geometry
from src.refinement.cameras import Cameras as RepoCameras
from src.refinement.cameras import lift

CONFIG = Path("configs/e128.yaml")
OUT = Path("runs/e128/upgrade")
REAL = Path("data/processed/scannetpp")  # a link to E130d's prepared scenes
EVERY = 8
ORACLE_PX = 2.0
FINAL = ("val", "fresh", "real-val")
BOTH = ("dejaview_k16", "loopmap768")


@dataclass
class Scene:
    """Everything a variant needs; tensors stay on the GPU."""

    name: str
    images: torch.Tensor
    starts: dict[str, tuple[torch.Tensor, Cameras]]
    matches: dict[str, Matches]
    inverse: torch.Tensor  # the edge network's inverse depth
    true_k: torch.Tensor
    world: np.ndarray
    cloud: LabeledCloud
    truth: np.ndarray
    pixels: np.ndarray
    tree: cKDTree


def scene_folders(split: str) -> list[Path]:
    """Folders of a Hypersim split, or of ScanNet++'s as `real-dev` and `real-val`."""
    if split in ROOTS:
        return folders(split)
    names = yaml.safe_load(Path("configs/scannetpp.yaml").read_text())["splits"]
    return [REAL / str(n) for n in names[split.removeprefix("real-")]]


def found(
    folder: Path, images: torch.Tensor, starts: dict
) -> tuple[dict, torch.Tensor]:
    """Matches of `fine_32` per backbone and the edge network's output, from disk."""
    path = OUT / "cache" / f"{folder.name}.pt"
    if not path.is_file():
        arm = arms(CONFIG, ["fine_32"])["fine_32"]
        case = Case(folder.name, images, starts, {}, folder, None)
        inverse = edges(arm.snap, case)
        model = roma().cuda()
        lattice(on=True)
        scene = SceneMatcher(model, size=arm.size, stride=arm.last, batch=arm.batch)
        similar = similarity(scene.encode(images))
        pairs = {b: chosen_pairs(arm, *s, similar) for b, s in starts.items()}
        every = sorted(set().union(*pairs.values()))
        shown = matched(arm, images, every, scene).to("cpu")
        kept = {b: vars(subset(shown, p, len(images))) for b, p in pairs.items()}
        del scene
        model.cpu()
        torch.cuda.empty_cache()
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"matches": kept, "inverse": inverse.cpu()}, path)
    data = torch.load(path)
    return (
        {b: Matches(**m).to("cuda") for b, m in data["matches"].items()},
        data["inverse"].cuda(),
    )


@cache
def load(folder: Path) -> Scene:
    """Read one scene; ScanNet++ has Deja View only."""
    views = Views.load(folder / f"{STEM}.npz")
    gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
    images = torch.from_numpy(views.images).cuda().float() / 255
    starts = {}
    for name in BOTH:
        path = folder / f"{name}_{STEM}.npz"
        if path.is_file():
            depth, rig = rig_of(Geometry.load(path))
            starts[name] = (depth.float(), rig)
    matches, inverse = found(
        folder, images, {b: (d, shared(r)) for b, (d, r) in starts.items()}
    )
    cloud = ground_truth_cloud(
        gt.depth, gt.instance_ids, gt.classes, views.intrinsics, views.cam_to_world
    )
    k = torch.from_numpy(views.intrinsics.astype(np.float64)).cuda()
    k[:, :2, 2] -= 0.5
    return Scene(
        folder.name, images, starts, matches, inverse, k, views.cam_to_world, cloud,
        cloud.points, cloud.pixels, cKDTree(cloud.points),
    )  # fmt: skip


def corrected(scene: Scene, matches: Matches, *, exact: bool) -> Matches:
    """Keep the matches within 2 px of the truth; with `exact`, move them onto it."""
    valid = torch.from_numpy(scene.pixels).cuda()
    points = torch.zeros((*valid.shape, 3), dtype=torch.float64, device="cuda")
    points[valid] = torch.from_numpy(scene.truth).cuda().double()
    to_cam = torch.linalg.inv(torch.from_numpy(scene.world).cuda().double())
    i, j, (u, v) = matches.view_i, matches.view_j, matches.uv_i.unbind(-1)
    pose = to_cam[j]
    seen = (pose[:, :3, :3] @ points[i, v, u][..., None])[..., 0] + pose[:, :3, 3]
    pixel = (scene.true_k[j] @ seen[..., None])[..., 0]
    pixel = pixel[:, :2] / pixel[:, 2:]
    near = (pixel - matches.uv_j).norm(dim=-1) < ORACLE_PX
    ok = near & valid[i, v, u] & (seen[:, 2] > 0)
    height, width = valid.shape[1:]
    x, y = pixel.nan_to_num(-1).clamp(-1, 1e6).round().long().unbind(-1)
    ok &= (x >= 0) & (x < width) & (y >= 0) & (y < height)
    x, y = x.clamp(0, width - 1), y.clamp(0, height - 1)
    hit = (pose[:, :3, :3] @ points[j, y, x][..., None])[..., 0] + pose[:, :3, 3]
    ok &= valid[j, y, x] & (hit[:, 2] > 0.95 * seen[:, 2])
    target = pixel.to(matches.uv_j) if exact else matches.uv_j
    inside = (target >= 0).all(-1) & (target[:, 0] <= width - 1)
    ok &= inside & (target[:, 1] <= height - 1)
    return Matches(i[ok], j[ok], matches.uv_i[ok], target[ok], matches.precision[ok])


def solved(
    scene: Scene, name: str, arm: Arm, *, true_k: bool
) -> tuple[Cameras, torch.Tensor]:
    """Refine one backbone's output with one variant."""
    depth, rig = scene.starts[name]
    matches = scene.matches[name]
    if arm.oracle != "none":
        matches = corrected(scene, matches, exact=arm.oracle == "exact")
    given = replace(rig, k=scene.true_k.to(rig.k))
    start = given if true_k else start_cameras(arm, rig, depth.shape[1:])
    prior = sharp_prior(scene.inverse, depth)
    return refined(arm, scene.images, depth, start, matches, prior)[:2]


def aligned(scene: Scene, cameras: Cameras, depth: torch.Tensor) -> np.ndarray:
    """Points of the true pixels after one Sim(3) onto the truth."""
    rig = RepoCameras(cameras.k.float(), cameras.world_to_cam.float())
    points = lift(depth.float(), rig).double().cpu().numpy()[scene.pixels]
    s, rotation, t = umeyama(points, scene.truth)
    return s * points @ rotation.T + t


def chamfer(a: np.ndarray, tree_a: cKDTree, b: np.ndarray, tree_b: cKDTree) -> dict:
    """Mean of both directions' mean, and of their medians, in cm; F1 at 5 cm."""
    there, back = tree_a.query(b[::EVERY])[0], tree_b.query(a[::EVERY])[0]
    p, r = (there < 0.05).mean(), (back < 0.05).mean()
    return {
        "cm": 50 * float(there.mean() + back.mean()),
        "median cm": 50 * float(np.median(there) + np.median(back)),
        "f1": float(2 * p * r / (p + r)),
    }


def score(scene: Scene, outputs: dict[str, tuple[Cameras, torch.Tensor]]) -> dict:
    """Chamfer distance and pose AUC per backbone, and how far the two end apart."""
    row, clouds = {}, {}
    full = any(scene.name in {f.name for f in scene_folders(s)} for s in FINAL)
    for name, (cameras, depth) in outputs.items():
        points = aligned(scene, cameras, depth)
        clouds[name] = points, cKDTree(points)
        if full:
            found = surface_metrics(points, scene.cloud, [])
            row[name] = {
                "cm": found["chamfer_cm"],
                "median cm": found["chamfer_median_cm"],
                "f1": found["fscore_5cm"],
                "nc": found["normal_consistency"],
            }
        else:
            row[name] = chamfer(scene.truth, scene.tree, *clouds[name])
        poses = torch.linalg.inv(cameras.world_to_cam.double()).cpu().numpy()
        row[name] |= pose_auc(poses, scene.world)
        k = cameras.k[0].tolist()
        row[name]["k"] = [k[0][0], k[0][2], k[1][2]]
    if len(clouds) == len(BOTH):
        (a, tree_a), (b, tree_b) = clouds.values()
        row["agree"] = chamfer(a, tree_a, b, tree_b)["cm"]
    return row


def report(split: str, rows: dict[str, dict[str, dict]]) -> None:
    """Print each variant's means, and its paired change against the first."""
    first = rows["fine_32"]
    for arm, table in rows.items():
        text = []
        for name in BOTH:
            if not all(name in r for r in table.values()):
                continue
            cm = np.array([r[name]["cm"] for r in table.values()])
            gap = cm - np.array([first[s][name]["cm"] for s in table])
            auc, f1 = (
                np.mean([r[name][m] for r in table.values()])
                for m in ("pose_auc_3", "f1")
            )
            text.append(
                f"{name[:4]} {cm.mean():.3f}/{np.median(cm):.3f} ({gap.mean():+.3f}/"
                f"{np.median(gap):+.3f}, {(gap < 0).sum()}-{(gap > 0).sum()}) auc {auc:.3f} f1 {f1:.3f}"
            )
        if all("agree" in r for r in table.values()):
            far = [r["agree"] for r in table.values()]
            text.append(f"agree {np.mean(far):.3f}/{np.median(far):.3f}")
        print(f"{split:9s}{arm:18s}", " | ".join(text), flush=True)


def main() -> None:
    """Solve every variant on the GPU and score them on the CPU in parallel."""
    splits, names = sys.argv[1].split(","), sys.argv[2:]
    plain = [n.removesuffix("+k") for n in names if n != "raw"]
    table = arms(CONFIG, sorted({"fine_32", *plain}))
    for split in splits:
        with ThreadPoolExecutor(12) as pool:
            jobs = {}
            for folder in scene_folders(split):
                path = OUT / split / f"{folder.name}.json"
                known = json.loads(path.read_text()) if path.is_file() else {}
                for name in dict.fromkeys(("raw", "fine_32", *names)):
                    setting = (
                        "raw" if name == "raw" else repr(table[name.removesuffix("+k")])
                    )
                    if known.get(name, {}).get("arm") == setting:
                        continue
                    scene = load(folder)
                    with torch.no_grad():
                        outputs = {
                            b: (scene.starts[b][1], scene.starts[b][0])
                            if name == "raw"
                            else solved(
                                scene,
                                b,
                                table[name.removesuffix("+k")],
                                true_k=name.endswith("+k"),
                            )
                            for b in scene.starts
                        }
                    cpu = {b: (c, d.cpu()) for b, (c, d) in outputs.items()}
                    jobs[path, name, setting] = pool.submit(
                        score,
                        scene,
                        {
                            b: (Cameras(c.k.cpu(), c.world_to_cam.cpu()), d)
                            for b, (c, d) in cpu.items()
                        },
                    )
                load.cache_clear()
            for (path, name, setting), job in jobs.items():
                known = json.loads(path.read_text()) if path.is_file() else {}
                known[name] = job.result() | {"arm": setting}
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(known, indent=1))
        rows = {
            n: {
                f.name: json.loads((OUT / split / f"{f.name}.json").read_text())[n]
                for f in scene_folders(split)
            }
            for n in dict.fromkeys(("raw", "fine_32", *names))
        }
        report(split, rows)


if __name__ == "__main__":
    main()
