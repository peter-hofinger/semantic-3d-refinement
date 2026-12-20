"""E152d: handoff pack for an external dual-mode optical prior, and its one-command table.

`export` writes `runs/optical_handoff/`: every view of the chosen tuning scenes as PNG,
`manifest.json` (scenes, frames, resolution, the expected .npz names and schema of
`src.refinement.optical.DualModePrediction`) and `README.md`. The external model writes
`runs/optical_handoff/predictions/<scene>.npz`.

`evaluate` reads them and compares, per scene and backbone (Déjà View, LoopMap), on the
same metrics:
  Raw backbone; ResDBA v0.2 (`data/third_party/resdba_release`, cached per scene);
  T1 provenance (E152b's π_R0, Déjà View only) and density, each dropping the 10 % of
  pixels it ranks lowest; T9 local optical (E152c: SAM 3 regions judged mirror or glass
  snapped to their frame plane); Dual-mode prior (`optical.repair`).
Metrics: optical AP / AUROC of each method's failure score against L1 (mirror or window
pixels more than 5 % of GT depth off); mean 3D error on GT mirror and window pixels (cm);
the protocol's Chamfer over all pixels (cm); relative extent error and 3D IoU of the
gravity boxes of the room and of every GT mirror or window. Side-by-side PNGs per scene.
`--oracle` builds the prior from GT (mode A = GT depth, mode B = the backbone's depth on
GT mirror and window pixels): a plumbing check and the repair's ceiling, not a result.

`uv run python -m experiments.scripts.e152d_handoff export`
`uv run python -m experiments.scripts.e152d_handoff evaluate [--oracle]`
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np
from PIL import Image

from experiments.scripts.e152_common import (
    BACKBONES,
    STEM,
    Aligned,
    aligned,
    folder,
    lift_gt,
    load,
    optical_masks,
)
from experiments.scripts.e152c_optical import (
    H0,
    answers,
    box_scores,
    geometry,
    gravity_box,
    judge,
    regions_of,
)
from src.analysis.filters import keep_top, ranks, voxel_counts
from src.analysis.scene_eval import git_hash
from src.evaluation.labeled import ground_truth_cloud, surface_metrics
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.refinement.optical import CachedPrior, DualModePrediction, repair, snap_depth

mpl.use("Agg")
from matplotlib import pyplot as plt

ROOT = Path("runs/optical_handoff")
SCENES = {
    "ai_006_007": "clean mirror (dev bedroom)",
    "ai_010_006": "large wall mirror",
    "ai_017_003": "mirror wall, Déjà View rebuilds the mirrored room",
    "ai_004_002": "labeled window seen through, and an unlabeled glass wall",
    "ai_001_005": "windows",
    "ai_008_002": "windows",
    "ai_044_001": "diffuse control (dev)",
    "ai_013_007": "diffuse control",
}
REPAIR = {"log_tol": 0.10, "angle_deg": 20.0, "log_jump": 0.5}
KEEP, CELL, OFF = 0.9, 0.02, 0.05


def export() -> None:
    """Write the frames, the manifest and the README of the pack."""
    frames = {}
    for scene, why in SCENES.items():
        views = Views.load(folder(scene) / f"{STEM}.npz")
        out = ROOT / "images" / scene
        out.mkdir(parents=True, exist_ok=True)
        names = []
        for i, (image, name) in enumerate(zip(views.images, views.names, strict=True)):
            path = out / f"{i:02d}_{name.replace('/', '_')}.png"
            Image.fromarray(image).save(path)
            names.append(str(path.relative_to(ROOT)))
        frames[scene] = {
            "why": why,
            "frames": names,
            "intrinsics": views.intrinsics.tolist(),
            "cam_to_world": views.cam_to_world.tolist(),
        }
    v, h, w = views.images.shape[:3]
    manifest = {
        "issue": 152,
        "git": git_hash(),
        "resolution": {"width": w, "height": h, "views_per_scene": v},
        "scenes": frames,
        "prediction_file": "predictions/<scene>.npz",
        "schema": {
            "depth_surface": f"float32 ({v}, {h}, {w}), > 0 where valid, any scale shared "
            "by the two modes of a view: mirrors and glass as flat physical surfaces",
            "normal_surface": f"float32 ({v}, {h}, {w}, 3), unit, camera frame (OpenCV)",
            "depth_reflected": f"float32 ({v}, {h}, {w}): the surface seen in the mirror or "
            "through the glass; equal to depth_surface elsewhere",
            "normal_reflected": f"float32 ({v}, {h}, {w}, 3), unit, camera frame",
            "valid": f"optional bool ({v}, {h}, {w})",
            "confidence_surface": f"optional float32 ({v}, {h}, {w}) in [0, 1]",
            "confidence_reflected": f"optional float32 ({v}, {h}, {w}) in [0, 1]",
        },
        "command": "uv run python -m experiments.scripts.e152d_handoff evaluate",
    }
    (ROOT / "predictions").mkdir(parents=True, exist_ok=True)
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    (ROOT / "README.md").write_text(
        "# Optical handoff (issue #152, E152d)\n\n"
        f"{len(SCENES)} Hypersim tuning scenes (dev and calibration train), {v} views each, "
        f"{w} x {h}. Frames: `images/<scene>/`. For every scene write "
        "`predictions/<scene>.npz` with the arrays in `manifest.json` (schema of "
        "`src.refinement.optical.DualModePrediction`), then from the repo root run\n\n"
        "    uv run python -m experiments.scripts.e152d_handoff evaluate\n\n"
        "Table: `table.json` and `table.md`; figures: `figures/`. GT caveats (E152a): "
        "Hypersim's mirror GT is the mirror plane; labeled windows are the pane, but some "
        "glass is unlabeled and its GT is the room behind it (ai_004_002).\n"
    )
    print(
        f"{ROOT}: {len(SCENES)} scenes, {sum(len(f['frames']) for f in frames.values())} frames"
    )


def oracle(gt: GroundTruth, pred: Aligned) -> DualModePrediction:
    """Mode A = GT depth, mode B = the backbone's depth on GT mirrors and windows."""
    masks = optical_masks(gt)
    optical = masks["mirror"] | masks["glass"]
    surface = np.where(gt.depth > 0, gt.depth, gt.depth[gt.depth > 0].max()).astype(
        np.float32
    )
    reflected = np.where(optical, pred.depth.clip(1e-3), surface).astype(np.float32)
    up = np.zeros((*surface.shape, 3), dtype=np.float32)
    up[..., 2] = -1
    return DualModePrediction(surface, up, reflected, up.copy())


def resdba(scene: str, backbone: str) -> Geometry:
    """ResDBA v0.2 on a backbone's cached output, cached in the pack."""
    path = ROOT / "resdba" / f"{scene}_{BACKBONES[backbone]}.npz"
    raw = Geometry.load(folder(scene) / f"{BACKBONES[backbone]}_{STEM}.npz")
    if not path.is_file():
        for tree in ("romav2/src", "resdba_release"):
            sys.path.insert(0, str(Path("data/third_party", tree).resolve()))
        import torch  # noqa: PLC0415 - the GPU only for this
        from resdba import refine  # noqa: PLC0415

        views = Views.load(folder(scene) / f"{STEM}.npz")
        w2c = torch.linalg.inv(torch.from_numpy(raw.cam_to_world).double())
        out = refine(
            torch.from_numpy(views.images).float() / 255,
            torch.from_numpy(raw.depth).double().cuda(),
            torch.from_numpy(raw.intrinsics).double(),
            w2c,
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            depth=out.depth.cpu().numpy(),
            k=out.k.cpu().numpy(),
            world_to_cam=out.world_to_cam.cpu().numpy(),
        )
    z = np.load(path)
    c2w = np.linalg.inv(z["world_to_cam"]).astype(np.float32)
    _, h, w = z["depth"].shape
    yy, xx = np.mgrid[0:h, 0:w] + 0.5
    pix = np.stack([xx, yy, np.ones_like(xx)], -1)
    cam = np.einsum("vij,hwj->vhwi", np.linalg.inv(z["k"]), pix)
    dirs = np.einsum("vij,vhwj->vhwi", c2w[:, :3, :3], cam).astype(np.float32)
    origins = np.broadcast_to(c2w[:, None, None, :3, 3], dirs.shape).astype(np.float32)
    return Geometry(
        z["depth"].astype(np.float32),
        raw.confidence,
        z["k"].astype(np.float32),
        c2w,
        np.ascontiguousarray(origins),
        dirs,
    )


def score(points: np.ndarray, gt: GroundTruth, views: Views, truth) -> dict:  # noqa: ANN001
    """Region error, full Chamfer and boxes of per-pixel world points (NaN = dropped)."""
    true = lift_gt(gt, views)
    masks = optical_masks(gt)
    optical = (masks["mirror"] | masks["glass"]) & (gt.depth > 0)
    found = optical & np.isfinite(points).all(-1)
    out = {
        "optical_err_cm": 100
        * float(np.linalg.norm(points[found] - true[found], axis=1).mean())
        if found.any()
        else float("nan"),
        "chamfer_cm": float(
            surface_metrics(points[truth.pixels], truth, [])["chamfer_cm"]
        ),
    }
    valid = (gt.depth > 0) & np.isfinite(points).all(-1)
    sub = (slice(None), slice(None, None, 2), slice(None, None, 2))
    out["room_extent_err"], out["room_iou"] = box_scores(
        gravity_box(points[sub][valid[sub]]),
        gravity_box(true[sub][(gt.depth > 0)[sub]]),
    )
    objs = []
    for iid, name in gt.classes.items():
        m = (gt.instance_ids == iid) & valid
        if name in {"mirror", "window"} and m.sum() >= 500:
            objs.append(box_scores(gravity_box(points[m]), gravity_box(true[m])))
    if objs:
        out["object_extent_err"] = float(np.median([o[0] for o in objs]))
        out["object_iou"] = float(np.median([o[1] for o in objs]))
    return out


def ranking(score_map: np.ndarray, label: np.ndarray, valid: np.ndarray) -> dict:
    """AP and AUROC of a per-pixel failure score on valid pixels."""
    from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: PLC0415

    y, s = label[valid], score_map[valid]
    if not y.any() or y.all():
        return {"AP": None, "AUROC": None}
    return {
        "AP": float(average_precision_score(y, s)),
        "AUROC": float(roc_auc_score(y, s)),
    }


def evaluate(args: argparse.Namespace) -> None:
    """The head-to-head table and figures."""
    rng = np.random.default_rng(152)
    table, figs = {}, ROOT / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    for scene in SCENES:
        views, gt, preds = load(scene)
        truth = ground_truth_cloud(
            gt.depth, gt.instance_ids, gt.classes, views.intrinsics, views.cam_to_world
        )
        true = lift_gt(gt, views)
        masks = optical_masks(gt)
        optical = masks["mirror"] | masks["glass"]
        valid = gt.depth > 0
        eyes = views.cam_to_world[:, :3, 3].astype(np.float64)
        provenance = Path("runs/e152/b") / f"{scene}.npz"
        sam_regions = regions_of(scene, "SAM 3", gt, views, rng)
        for backbone, pred in preds.items():
            err = np.linalg.norm(pred.points - true, axis=-1)
            label = optical & valid & (err > OFF * np.where(valid, gt.depth, 1))
            rows, maps = {}, {}
            rows["Raw backbone"] = score(pred.points, gt, views, truth) | ranking(
                -pred.confidence, label, valid
            )
            maps["Raw backbone"] = pred.points
            rd = aligned(resdba(scene, backbone), gt, views)
            rows["ResDBA"] = score(rd.points, gt, views, truth)
            maps["ResDBA"] = rd.points
            density = voxel_counts(pred.points.reshape(-1, 3), CELL).reshape(
                valid.shape
            )
            cuts = {"Density cut": density.astype(np.float64)}
            if backbone == "Déjà View" and provenance.is_file():
                pi = np.load(provenance)["f_pi_r0"]
                cuts["T1 provenance cut"] = np.repeat(np.repeat(pi, 2, 1), 2, 2)
            for name, keep_score in cuts.items():
                drop = np.ones(valid.shape, dtype=bool)
                drop[valid] = ~keep_top(
                    ranks(keep_score[valid]), KEEP
                )  # ties: fixed order
                pts = np.where(drop[..., None], np.nan, pred.points)
                rows[name] = score(pts, gt, views, truth) | ranking(
                    -keep_score, label, valid
                )
                maps[name] = pts
            regions = [dict(r) for r in sam_regions]
            judge(regions, pred, views, None)
            answers(regions, None)
            t9 = geometry(regions, pred, gt, views)
            flagged = np.zeros(valid.shape)
            for r in regions:
                if r["T9"] != H0:
                    flagged[r["view"]][r["mask"]] = 1
            snapped = pred.points.copy()
            for r in regions:
                if r["T9"] == H0:
                    continue
                v, m = r["view"], r["mask"]
                rays = snapped[v][m] - eyes[v]
                rays /= np.linalg.norm(rays, axis=1, keepdims=True)
                t = snap_depth(rays, *r["plane"], eyes[v])
                ok = np.isfinite(t)
                new = snapped[v][m]
                new[ok] = eyes[v] + t[ok, None] * rays[ok]
                snapped[v][m] = new
            rows["T9 local optical"] = score(snapped, gt, views, truth) | ranking(
                flagged, label, valid
            )
            rows["T9 local optical"]["snapped_px"] = t9["snapped_px"]
            maps["T9 local optical"] = snapped
            path = ROOT / "predictions" / f"{scene}.npz"
            prior = oracle(gt, pred) if args.oracle else None
            if prior is None and path.is_file():
                prior = CachedPrior(ROOT / "predictions", scene).predict(views.images)
            if prior is not None:
                fixed, keep, flag = repair(pred.depth.clip(1e-3), prior, **REPAIR)
                cam = views.cam_to_world[:, None, None, :3, 3]
                pts = (
                    cam
                    + (pred.points - cam) * (fixed / pred.depth.clip(1e-3))[..., None]
                )
                pts = np.where(keep[..., None], pts, np.nan)
                gap = np.abs(
                    np.log(
                        prior.depth_reflected.clip(1e-6)
                        / prior.depth_surface.clip(1e-6)
                    )
                )
                name = "Dual-mode prior" + (" (GT oracle)" if args.oracle else "")
                rows[name] = score(pts, gt, views, truth) | ranking(gap, label, valid)
                rows[name]["flagged_px"] = int(flag.sum())
                maps[name] = pts
            table[f"{scene} | {backbone}"] = rows
            draw(scene, backbone, views, gt, true, optical, maps)
            print(
                scene,
                backbone,
                {m: round(r["chamfer_cm"], 3) for m, r in rows.items()},
                flush=True,
            )
    write(table, args)


def write(table: dict, args: argparse.Namespace) -> None:
    """table.json and a mean-over-scenes table.md."""
    (ROOT / "table.json").write_text(
        json.dumps({"git": git_hash(), "oracle": args.oracle, "table": table}, indent=1)
    )
    keys = (
        "AP",
        "AUROC",
        "optical_err_cm",
        "chamfer_cm",
        "room_extent_err",
        "room_iou",
        "object_extent_err",
        "object_iou",
    )
    lines = []
    for backbone in BACKBONES:
        rows = {k: v for k, v in table.items() if k.endswith(backbone)}
        methods = list(dict.fromkeys(m for r in rows.values() for m in r))
        lines += [
            f"\n### {backbone}, mean over {len(rows)} scenes\n",
            "| method | " + " | ".join(keys) + " |",
            "|---" * (len(keys) + 1) + "|",
        ]
        for m in methods:
            cells = []
            for k in keys:
                vals = [
                    r[m][k] for r in rows.values() if m in r and r[m].get(k) is not None
                ]
                vals = [v for v in vals if np.isfinite(v)]
                cells.append(f"{np.mean(vals):.3f}" if vals else "-")
            lines.append(f"| {m} | " + " | ".join(cells) + " |")
    (ROOT / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def draw(scene, backbone, views, gt, true, optical, maps) -> None:  # noqa: ANN001
    """The view with most optical pixels: RGB and each method's 3D error on one scale."""
    v = int(optical.reshape(len(optical), -1).sum(1).argmax())
    fig, axes = plt.subplots(1, len(maps) + 1, figsize=(3.4 * (len(maps) + 1), 3.2))
    axes[0].imshow(views.images[v])
    axes[0].contour(optical[v], levels=[0.5], colors="#00FFFF", linewidths=0.8)
    axes[0].set_title(f"{scene} v{v}", fontsize=9)
    for ax, (name, pts) in zip(axes[1:], maps.items(), strict=True):
        e = np.linalg.norm(pts[v] - true[v], axis=-1)
        im = ax.imshow(
            np.where(gt.depth[v] > 0, e, np.nan), cmap="magma", vmin=0, vmax=0.5
        )
        ax.set_title(name, fontsize=9)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(
        im, ax=list(axes), fraction=0.012, label="3D error (m), white = dropped"
    )
    fig.suptitle(
        f"E152d head-to-head, {backbone} (cyan: GT mirror / window)", fontsize=10
    )
    fig.savefig(
        ROOT / "figures" / f"{scene}_{BACKBONES[backbone]}.png",
        dpi=90,
        bbox_inches="tight",
    )
    plt.close(fig)


def main() -> None:
    """Export | evaluate [--oracle]."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("export", "evaluate"))
    parser.add_argument(
        "--oracle", action="store_true", help="the prior from GT (check)"
    )
    args = parser.parse_args()
    export() if args.command == "export" else evaluate(args)


if __name__ == "__main__":
    main()
