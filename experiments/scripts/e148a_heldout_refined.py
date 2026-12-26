"""E148a: EB-ResDBA, the pipeline's `--refine`, on rooms no backbone lists as training.

Hypersim and ScanNet++ are in Déjà View's and RoMa v2's training data. HiRoom (30 rooms),
NRGBD (9) and SAGE-10k's val rooms (10) are in no published list, but were only read with
the older map refiner (E121a, E122a, E122b). Same rooms, up to 20
views, caches and scorer here:

- *Déjà View*: its depth on a pinhole per view, as the pipeline reads it;
- *+ ResDBA v0.2*: the release 774fa91 as shipped;
- *+ EB-ResDBA*: `refinement/calibrated_ba.py` as shipped.

Nothing is tuned. One Sim(3) per arm on the pixel pairs, then Chamfer, F-scores, normal
consistency and AUC@3.

`uv run python -m experiments.scripts.e148a_heldout_refined run` (GPU; ResDBA and RoMa v2
on the path) writes runs/e148a/<dataset>/<room>.json, `table` reads them, `figure` draws
every room before and after.
"""

import json
import sys
import time
from pathlib import Path

import matplotlib as mpl
import numpy as np
import torch
import yaml
from scipy.stats import binomtest

from src.analysis.scene_eval import git_hash
from src.evaluation.labeled import (
    align_output,
    ground_truth_cloud,
    pose_auc,
    surface_metrics,
)
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.panoptic_surface import pinholes, surface

OUT, ROOT = Path("runs/e148a"), Path("data/processed")
FIGURE = Path("experiments/figures/e148a_heldout_refined.jpg")
STEM = "views_n20_uniform_504"
DATASETS = ("hiroom", "nrgbd", "sage")
RAW, V02, EB = "Déjà View", "Déjà View + ResDBA v0.2", "Déjà View + EB-ResDBA"
KEYS = (
    "chamfer_cm",
    "accuracy_cm",
    "completeness_cm",
    "fscore_2cm",
    "fscore_5cm",
    "normal_consistency",
    "pose_auc_3",
)


def rooms(dataset: str) -> list[str]:
    """The val rooms of a dataset; HiRoom and NRGBD have no other split."""
    return yaml.safe_load((ROOT / dataset / "splits.yaml").read_text())["val"]


def released(images: np.ndarray, raw: Geometry) -> Geometry:
    """ResDBA v0.2 on a backbone's geometry, with its own matches."""
    from resdba.pipeline import refine  # noqa: PLC0415 - only `run` needs the release

    device, (depth, rig) = torch.device("cuda"), pinholes(raw)
    shown = torch.from_numpy(images).to(device).float() / 255
    out = refine(shown, *(x.to(device).float() for x in (depth, *rig)))
    k = out.k.double().cpu()
    k[:, :2, 2] += 0.5
    return Geometry(
        out.depth.float().cpu().numpy(), np.ones(depth.shape, np.float32), k.numpy(),
        torch.linalg.inv(out.world_to_cam.double()).cpu().numpy(),
    )  # fmt: skip


def calibrated(images: np.ndarray, raw: Geometry) -> Geometry:
    """EB-ResDBA as `src.panoptic_surface --refine` runs it."""
    from src.refinement.calibrated_ba import refined_geometry  # noqa: PLC0415 - see above

    return refined_geometry(images, *pinholes(raw))


def scored(geometry: Geometry, views: Views, gt: GroundTruth) -> dict[str, float]:
    """The scores of one arm in one room."""
    truth = ground_truth_cloud(
        gt.depth, gt.instance_ids, gt.classes, views.intrinsics, views.cam_to_world
    )
    points = surface(*pinholes(geometry))[0].numpy()
    got = surface_metrics(align_output(truth, points)[0], truth, [])
    poses = geometry.cam_to_world.astype(np.float64)
    got |= pose_auc(poses, views.cam_to_world.astype(np.float64))
    assert all(np.isfinite(got[k]) for k in KEYS), got
    return {k: float(got[k]) for k in KEYS}


def run() -> None:
    """Every room without a result."""
    for dataset in DATASETS:
        for name in rooms(dataset):
            path, folder = OUT / dataset / f"{name}.json", ROOT / dataset / name
            if path.is_file():
                continue
            views = Views.load(folder / f"{STEM}.npz")
            gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
            raw = Geometry.load(folder / f"dejaview_k16_{STEM}.npz")
            arms, seconds = {RAW: scored(raw, views, gt)}, {}
            for arm, work in ((V02, released), (EB, calibrated)):
                start = time.perf_counter()
                refined = work(views.images, raw)
                seconds[arm] = time.perf_counter() - start
                arms[arm] = scored(refined, views, gt)
            path.parent.mkdir(parents=True, exist_ok=True)
            row = {
                "git": git_hash(),
                "views": len(views),
                "seconds": seconds,
                "arms": arms,
            }
            path.write_text(json.dumps(row, indent=1))
            shown = {a: round(s["chamfer_cm"], 2) for a, s in arms.items()}
            print(dataset, name, shown, flush=True)


def paired(new: np.ndarray, old: np.ndarray, *, lower: bool) -> str:
    """Mean difference (standard error), rooms better / worse and the sign test."""
    d = new - old
    better = int((d < 0).sum() if lower else (d > 0).sum())
    worse = int((d != 0).sum()) - better
    p = binomtest(better, better + worse).pvalue if better + worse else 1.0
    error = d.std(ddof=1) / len(d) ** 0.5
    return f"{d.mean():+.3f} ({error:.3f}) {better}/{worse} p {p:.4f}"


def table() -> None:
    """Means over rooms, median Chamfer, and the differences to Déjà View."""
    for dataset in DATASETS:
        rows = [
            json.loads((OUT / dataset / f"{r}.json").read_text())
            for r in rooms(dataset)
        ]
        got = {
            a: np.array([[r["arms"][a][k] for k in KEYS] for r in rows])
            for a in rows[0]["arms"]
        }
        print(f"\n{dataset} ({len(rows)} rooms) | {' | '.join(KEYS)} | median | s")
        for arm, x in got.items():
            cells = [f"{v:.3f}" for v in (*x.mean(0), np.median(x[:, 0]))]
            spent = np.median([r["seconds"].get(arm, 0) for r in rows])
            print(f"{arm} | {' | '.join(cells)} | {spent:.1f}")
        for arm in (V02, EB):
            for k in ("chamfer_cm", "fscore_5cm", "normal_consistency", "pose_auc_3"):
                i = KEYS.index(k)
                lower = k == "chamfer_cm"
                print(
                    f"  {arm}, {k}: {paired(got[arm][:, i], got[RAW][:, i], lower=lower)}"
                )
        worst = got[EB][:, 0] - got[RAW][:, 0]
        order = np.argsort(worst)
        for i in (*order[:2], *order[-3:]):
            print(f"  {rooms(dataset)[i]}: {got[RAW][i, 0]:.2f} -> {got[EB][i, 0]:.2f}")


def figure() -> None:
    """Chamfer and AUC@3 of every room, raw against refined by EB-ResDBA."""
    mpl.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415 - after the backend is set

    names = {"hiroom": "HiRoom", "nrgbd": "NRGBD", "sage": "SAGE-10k val"}
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.7))
    for dataset in DATASETS:
        rows = [
            json.loads((OUT / dataset / f"{r}.json").read_text())["arms"]
            for r in rooms(dataset)
        ]
        for ax, key in zip(axes, ("chamfer_cm", "pose_auc_3"), strict=True):
            x, y = (np.array([r[a][key] for r in rows]) for a in (RAW, EB))
            label = f"{names[dataset]}, {len(rows)} rooms"
            ax.scatter(x, y, s=22, label=label, alpha=0.8)
    axes[0].set(
        xscale="log", yscale="log", title="Chamfer (cm), below the line is better"
    )
    axes[1].set(title="Pose AUC@3, above the line is better")
    for ax, ends in zip(axes, ((0.3, 12), (0, 1.02)), strict=True):
        ax.plot(ends, ends, color="0.6", lw=1, zorder=0)
        ax.set(xlim=ends, ylim=ends, xlabel=RAW, aspect="equal")
    axes[0].set_ylabel(EB)
    axes[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURE, dpi=130)


def main() -> None:
    """Run the rooms, print the table or draw the figure."""
    {"run": run, "table": table, "figure": figure}[sys.argv[1]]()


if __name__ == "__main__":
    main()
