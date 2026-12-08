"""E102n: silhouette consistency on Hypersim, fit and scored.

  uv run python -m experiments.scripts.e102n_run --cfg configs/silhouette.yaml \
      --splits dev --masks sam3 gt

Writes `runs/e102n-<time>/`: per scene the fit's inputs, `e102n_fit`'s outputs per kind
of instance ids, and the `scene_eval` run over them against Deja View, Deja View on the
working grid, the non-semantic density cut keeping as many pixels, and the pose warm-up
alone. `--set name=value` overrides one setting and is recorded.

`--oracle` is the known answer: ground-truth depth, cameras and instance ids, 1 % of the
pixels moved 15 % towards their camera. It prints the share of those floaters pruned,
how many leave their instance's mask in some view at all, and the share of untouched
pixels pruned.
"""

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from src.analysis.scene_eval import (
    SceneInputs,
    git_hash,
    load_inputs,
    split_scenes,
)
from src.loaders.ground_truth import GroundTruth
from src.refinement import silhouette as sil
from src.refinement.cameras import Cameras, lift
from src.refinement.multiview import points_from_rays

VENV = Path("data/third_party/gsplat/.venv/bin/python")
LABELS = {"sam3": "SAM 3", "gt": "GT ids"}
FLOATERS, LIFT, SEED = 0.01, 0.15, 0
SURFACE = 0.02  # a floater moved back to within this of the true depth is repaired


def prepare(inputs: SceneInputs, masks: str) -> dict[str, np.ndarray]:
    """Return the fit's inputs: Deja View's depth and pinholes and instance ids."""
    scene = inputs.scene
    cameras = Cameras.from_centres(scene.k, scene.rotation, scene.center)
    theirs = points_from_rays(scene.depth, scene.rays)
    assert (lift(scene.depth, cameras) - theirs).norm(dim=-1).max() < 1e-3
    ids = inputs.labels.instance_ids if masks == "sam3" else inputs.gt.instance_ids
    return {
        "depth": scene.depth.cpu().numpy(),
        "k": scene.k.cpu().numpy(),
        "world_to_cam": cameras.world_to_cam.cpu().numpy(),
        "masks": np.where(ids < 0, sil.NONE, ids).astype(np.int64),
    }


def oracle_scene(inputs: SceneInputs) -> tuple[dict, np.ndarray, np.ndarray]:
    """Return ground-truth inputs with floaters, the true depth and where they are."""
    gt: GroundTruth = inputs.gt
    truth = gt.depth.astype(np.float32)
    hit = truth > 0
    truth = np.where(hit, truth, np.median(truth[hit])).astype(np.float32)
    k = inputs.views.intrinsics.astype(np.float32).copy()
    k[:, :2, 2] -= 0.5  # the ground truth counts pixel centres from 0.5
    pose = np.linalg.inv(inputs.views.cam_to_world.astype(np.float64))
    rng = np.random.default_rng(SEED)
    floaters = (rng.random(truth.shape) < FLOATERS) & hit
    depth = np.where(floaters, truth * (1 - LIFT), truth).astype(np.float32)
    ids = np.where((gt.instance_ids < 0) | ~hit, sil.NONE, gt.instance_ids)
    data = {
        "depth": depth,
        "k": k,
        "world_to_cam": pose.astype(np.float32),
        "masks": ids.astype(np.int64),
    }
    return data, truth, floaters


def visible_floaters(data: dict, floaters: np.ndarray) -> np.ndarray:
    """Return the floaters that fall on another instance's mask in some view."""
    depth, k, pose, ids = (
        torch.from_numpy(data[n]) for n in ("depth", "k", "world_to_cam", "masks")
    )
    chosen = torch.from_numpy(floaters)
    view = torch.arange(len(depth))[:, None, None].expand_as(depth)[chosen]
    local = sil.camera_points(depth, k)[chosen]
    world = sil.to_world(local, view, pose)
    own = ids[chosen]
    out = torch.zeros(len(world), dtype=torch.bool)
    for v in range(len(depth)):
        pixel, _, inside = sil.landing(world, pose[v], k[v], tuple(depth.shape[1:]))
        out |= inside & (ids[v].flatten()[pixel] != own)
    result = np.zeros_like(floaters)
    result[floaters] = out.numpy()
    return result


def fit(settings: dict, inputs: list[Path], out: Path) -> None:
    """Run `e102n_fit` in the gsplat environment."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "settings.json").write_text(json.dumps(settings))
    command = [
        str(VENV),
        "experiments/scripts/e102n_fit.py",
        "--module=src/refinement/silhouette.py",
        f"--settings={out / 'settings.json'}",
        f"--out={out}",
        "--inputs",
        *map(str, inputs),
    ]
    subprocess.run(command, check=True)  # noqa: S603 - our own script


def report_oracle(
    result_file: Path, data: dict, truth: np.ndarray, floaters: np.ndarray
) -> dict:
    """Return the known answer's shares, on all pixels and on the Gaussians."""
    result = np.load(result_file)
    seen = visible_floaters(data, floaters)
    keep, depth = result["keep"], result["depth"]
    repaired = np.abs(depth / truth - 1) < SURFACE
    grid = result["sampled"]
    record = {}
    for label, where in (("all pixels", np.ones_like(grid)), ("Gaussians", grid)):
        f, s = floaters & where, seen & where
        record[label] = {
            "floaters": int(f.sum()),
            "off_mask_somewhere": float(s.sum() / f.sum()),
            "pruned": float((~keep[f]).mean()),
            "pruned_or_repaired": float((~keep[f] | repaired[f]).mean()),
            "pruned_of_off_mask": float((~keep[s]).mean()),
            "untouched_pruned": float((~keep[~floaters & where]).mean()),
        }
    return record


def evaluate(raw: dict, out: Path, masks: list[str], splits: list[str]) -> None:
    """Score the outputs with `scene_eval` against the baselines."""
    first = f"{out}/{masks[0]}/{{scene}}.npz"
    variants = [{"name": "Déjà View", "refiner": "none"}]
    rows = [
        ("DV, working grid", first, "working"),
        ("DV + density cut", first, "density"),
        ("Silhouette, poses only", first, "warm"),
    ] + [
        (f"Silhouette, {LABELS[m]}", f"{out}/{m}/{{scene}}.npz", "refined")
        for m in masks
    ]
    variants += [
        {
            "name": name,
            "refiner": "file",
            "file": file,
            "output": output,
            "certain": True,
        }
        for name, file, output in rows
    ]
    config = raw | {"output_dir": str(out), "variants": variants}
    (out / "eval.yaml").write_text(yaml.safe_dump(config, allow_unicode=True))
    command = ["uv", "run", "--no-sync", "python", "-m", "src.analysis.scene_eval"]
    command += [f"--cfg={out / 'eval.yaml'}", "--splits", *splits]
    subprocess.run(command, check=True)  # noqa: S603 - this repo's evaluation


def main() -> None:
    """Prepare, fit and score; see the module docstring."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cfg", type=Path, default=Path("configs/silhouette.yaml"))
    parser.add_argument("--splits", nargs="+", default=["dev"])
    parser.add_argument("--masks", nargs="+", default=["sam3"], choices=list(LABELS))
    parser.add_argument("--set", nargs="*", default=[], dest="overrides")
    parser.add_argument("--oracle", action="store_true")
    parser.add_argument("--no-eval", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.cfg.read_text())
    overrides = {
        k: yaml.safe_load(v) for k, v in (o.split("=", 1) for o in args.overrides)
    }
    assert set(overrides) <= set(config["silhouette"]), overrides
    settings = config["silhouette"] | overrides
    raw = yaml.safe_load(Path(config["eval"]).read_text())
    names = [n for s in split_scenes(raw, args.splits).values() for n in s]
    out = Path("runs") / f"e102n-{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True)
    kinds = ["oracle"] if args.oracle else args.masks
    answers = {}
    for kind in kinds:
        (out / f"inputs_{kind}").mkdir()
    for name in names:
        inputs = load_inputs(raw, name, torch.device("cpu"))
        for kind in kinds:
            if args.oracle:
                data, truth, floaters = oracle_scene(inputs)
                answers[name] = (data, truth, floaters)
            else:
                data = prepare(inputs, kind)
            np.savez(out / f"inputs_{kind}" / f"{name}.npz", **data)
    for kind in kinds:
        files = [out / f"inputs_{kind}" / f"{n}.npz" for n in names]
        fit(settings, files, out / kind)
    record = {
        "config": config,
        "overrides": overrides,
        "git": git_hash(),
        "fits": {k: json.loads((out / k / "fit.json").read_text()) for k in kinds},
    }
    if args.oracle:
        record["oracle"] = {
            name: report_oracle(out / "oracle" / f"{name}.npz", *answer)
            for name, answer in answers.items()
        }
        print(yaml.safe_dump(record["oracle"]))
    (out / "e102n.yaml").write_text(yaml.safe_dump(record, allow_unicode=True))
    if not (args.oracle or args.no_eval):
        evaluate(raw, out, args.masks, args.splits)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
