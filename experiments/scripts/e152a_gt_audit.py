"""E152a: what the ground truth holds on glass and mirrors, Hypersim against ScanNet++.

Per optical GT instance and view with at least `MIN_PIXELS` pixels: the share with GT
depth; the RMS of a least-squares plane through its GT points (a pane is flat); the
share of its outline (the mask with holes filled) that is not the pane, i.e. has no GT
or GT more than `BEHIND` m behind the plane along the ray; and for each backbone the
share of its pixels whose aligned depth is more than 5 % behind or in front of GT.
Hypersim: the 15 tuning scenes. ScanNet++: dev with Déjà View; the GT columns also over
the processed scenes outside dev, val and test (GT only, nothing is chosen there).

`uv run python -m experiments.scripts.e152a_gt_audit`
"""

import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
import yaml
from scipy import ndimage

from experiments.scripts.e152_common import (
    SCANNETPP_DEV,
    STEM,
    folder,
    lift_gt,
    load,
    optical_kind,
    tuning,
)
from src.analysis.scene_eval import git_hash
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth

mpl.use("Agg")
from matplotlib import pyplot as plt

MIN_PIXELS, BEHIND, OFF = 500, 0.10, 0.05  # px, m, relative depth
OUT = Path("runs/e152/e152a.json")
FIGURE = Path("experiments/figures/e152a_gt_audit.png")


def plane(points: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Least-squares plane n x = o through (N, 3) points, and its RMS residual in m."""
    centre = points.mean(0)
    normal = np.linalg.svd(points - centre, full_matrices=False)[2][2]
    residual = (points - centre) @ normal
    return normal, float(normal @ centre), float(np.sqrt((residual**2).mean()))


def outside_scannetpp() -> list[str]:
    """Processed ScanNet++ scenes in none of the config's dev, val and test lists."""
    splits = yaml.safe_load(Path("configs/scannetpp.yaml").read_text())["splits"]
    listed = {s for names in splits.values() for s in names}
    return sorted(
        p.name
        for p in Path("data/processed/scannetpp").iterdir()
        if p.name not in listed and (p / f"gt_{STEM}.npz").is_file()
    )


def audit(scene: str, *, predict: bool) -> list[dict]:
    """One record per optical instance-view of a scene."""
    if predict:
        views, gt, preds = load(scene)
    else:
        root = folder(scene)
        views = Views.load(root / f"{STEM}.npz")
        gt, preds = GroundTruth.load(root / f"gt_{STEM}.npz"), {}
    world = lift_gt(gt, views)
    k_inv = np.linalg.inv(views.intrinsics.astype(np.float64))
    h, w = gt.depth.shape[1:]
    v, u = np.mgrid[0:h, 0:w] + 0.5
    pix = np.stack([u, v, np.ones_like(u)], -1)
    records = []
    for iid, name in gt.classes.items():
        kind = optical_kind(name)
        if kind is None:
            continue
        for view in range(len(gt.depth)):
            mask = gt.instance_ids[view] == iid
            if mask.sum() < MIN_PIXELS:
                continue
            valid = mask & (gt.depth[view] > 0)
            rec = {
                "scene": scene,
                "view": view,
                "instance": int(iid),
                "class": name,
                "kind": kind,
                "pixels": int(mask.sum()),
                "valid": float(valid.sum() / mask.sum()),
            }
            if valid.sum() >= MIN_PIXELS:
                c2w = views.cam_to_world[view].astype(np.float64)
                cam = (world[view][valid] - c2w[:3, 3]) @ c2w[:3, :3]
                normal, offset, rms = plane(cam)
                rays = pix @ k_inv[view].T
                along = rays @ normal
                plane_z = np.where(np.abs(along) > 1e-6, offset / along, np.inf)
                outline = ndimage.binary_fill_holes(mask) & ~mask
                if outline.sum():
                    gz = gt.depth[view][outline]
                    missing, behind = gz <= 0, gz > plane_z[outline] + BEHIND
                    rec["outline_px"] = int(outline.sum())
                    rec["not_pane"] = float((missing | behind).mean())
                    rec["outline_missing"] = float(missing.mean())
                    rec["outline_behind"] = float((behind & ~missing).mean())
                    rec["filled_share"] = float(
                        mask.sum() / (mask.sum() + outline.sum())
                    )
                rec["plane_rms_cm"] = 100 * rms
                for b, pred in preds.items():
                    ratio = pred.depth[view][valid] / gt.depth[view][valid]
                    rec[f"{b} behind"] = float((ratio > 1 + OFF).mean())
                    rec[f"{b} in front"] = float((ratio < 1 - OFF).mean())
            records.append(rec)
    return records


def summary(records: list[dict]) -> dict:
    """Per dataset and kind: counts and the pre-registered shares."""
    out = {}
    for rec in records:
        key = f"{'Hypersim' if rec['scene'].startswith('ai_') else 'ScanNet++'} {rec['kind']}"
        out.setdefault(key, []).append(rec)
    table = {}
    for key, recs in out.items():
        planar = [r for r in recs if "plane_rms_cm" in r]
        outline = [r for r in recs if "not_pane" in r]
        row = {
            "scenes": len({r["scene"] for r in recs}),
            "instance_views": len(recs),
            "valid_pooled": sum(r["valid"] * r["pixels"] for r in recs)
            / sum(r["pixels"] for r in recs),
            "planar_share_rms_lt_1cm": float(
                np.mean([r["plane_rms_cm"] < 1 for r in planar])
            ),
            "plane_rms_cm_median": float(
                np.median([r["plane_rms_cm"] for r in planar])
            ),
            "not_pane_pooled": sum(r["not_pane"] * r["outline_px"] for r in outline)
            / max(sum(r["outline_px"] for r in outline), 1),
            "outline_px": sum(r["outline_px"] for r in outline),
            "outline_missing_pooled": sum(
                r["outline_missing"] * r["outline_px"] for r in outline
            )
            / max(sum(r["outline_px"] for r in outline), 1),
            "outline_behind_pooled": sum(
                r["outline_behind"] * r["outline_px"] for r in outline
            )
            / max(sum(r["outline_px"] for r in outline), 1),
            "label_covers_outline_median": float(
                np.median([r["filled_share"] for r in outline])
            )
            if outline
            else float("nan"),
        }
        for b in ("Déjà View", "LoopMap"):
            have = [r for r in recs if f"{b} behind" in r]
            if have:
                px = sum(r["pixels"] * r["valid"] for r in have)
                for side in ("behind", "in front"):
                    row[f"{b} {side}"] = (
                        sum(r[f"{b} {side}"] * r["pixels"] * r["valid"] for r in have)
                        / px
                    )
        table[key] = row
    return table


def figure(records: list[dict]) -> None:
    """One row per dataset and kind: the instance-view Déjà View puts most behind."""
    rows = []
    for key in (
        "Hypersim mirror",
        "Hypersim glass",
        "ScanNet++ glass",
        "ScanNet++ mirror",
    ):
        recs = [
            r
            for r in records
            if f"{'Hypersim' if r['scene'].startswith('ai_') else 'ScanNet++'} {r['kind']}"
            == key
            and "Déjà View behind" in r
            and r["pixels"] > 2000
        ]
        if recs:
            rows.append((key, max(recs, key=lambda r: r["Déjà View behind"])))
    cols = (
        "RGB + mask",
        "GT depth",
        "Déjà View",
        "LoopMap",
        "Déjà View - GT",
        "LoopMap - GT",
    )
    fig, axes = plt.subplots(len(rows), 6, figsize=(18, 2.9 * len(rows)), squeeze=False)
    for ax_row, (key, rec) in zip(axes, rows, strict=True):
        views, gt, preds = load(rec["scene"])
        v = rec["view"]
        mask = gt.instance_ids[v] == rec["instance"]
        top = float(np.percentile(gt.depth[v][gt.depth[v] > 0], 99)) * 1.5
        ax_row[0].imshow(views.images[v])
        ax_row[0].contour(mask, levels=[0.5], colors="#00FFFF", linewidths=1.2)
        filled = ndimage.binary_fill_holes(mask) & ~mask
        if filled.any():
            ax_row[0].contour(filled, levels=[0.5], colors="#FF00FF", linewidths=1.2)
        im = ax_row[1].imshow(
            np.where(gt.depth[v] > 0, gt.depth[v], np.nan),
            cmap="viridis",
            vmin=0,
            vmax=top,
        )
        for i, b in enumerate(("Déjà View", "LoopMap")):
            if b in preds:
                ax_row[2 + i].imshow(
                    preds[b].depth[v], cmap="viridis", vmin=0, vmax=top
                )
                d = np.where(gt.depth[v] > 0, preds[b].depth[v] - gt.depth[v], np.nan)
                em = ax_row[4 + i].imshow(d, cmap="RdBu_r", vmin=-1, vmax=1)
                ax_row[4 + i].contour(mask, levels=[0.5], colors="k", linewidths=0.8)
            else:
                ax_row[2 + i].text(
                    0.5,
                    0.5,
                    "not cached",
                    ha="center",
                    transform=ax_row[2 + i].transAxes,
                )
                ax_row[4 + i].text(
                    0.5,
                    0.5,
                    "not cached",
                    ha="center",
                    transform=ax_row[4 + i].transAxes,
                )
        fig.colorbar(im, ax=list(ax_row[1:4]), fraction=0.015, label="depth (m)")
        fig.colorbar(
            em, ax=list(ax_row[4:]), fraction=0.02, label="aligned depth - GT (m)"
        )
        behind = rec["Déjà View behind"]
        ax_row[0].set_ylabel(
            f"{key}\n{rec['scene']} v{rec['view']}\nDV behind {behind:.0%}", fontsize=9
        )
    for ax, c in zip(axes[0], cols, strict=True):
        ax.set_title(c)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(
        "E152a: GT on glass and mirrors (cyan / black: the GT optical instance; magenta: holes inside it). White = no GT. "
        "Red = prediction behind GT. Depth aligned by the protocol's one Sim(3) per scene."
    )
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Audit, print and save the table, draw the figure."""
    records = []
    for scene in tuning():
        records += audit(scene, predict=True)
    for scene in SCANNETPP_DEV:
        records += audit(scene, predict=True)
    extra = []
    for scene in outside_scannetpp():
        extra += audit(scene, predict=False)
    table = summary(records)
    table |= {f"{k} (GT only, outside splits)": v for k, v in summary(extra).items()}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps({"git": git_hash(), "summary": table, "records": records}, indent=1)
    )
    for key, row in table.items():
        print(
            key, {k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}
        )
    figure(records)


if __name__ == "__main__":
    main()
