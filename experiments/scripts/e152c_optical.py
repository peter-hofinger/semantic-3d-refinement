"""E152c: local optical hypotheses per planar region (T9), SAM 3 masks against superpixels.

Regions: SAM 3's per-view masks (nyu40 prompts, threshold 0.3) or colour superpixels
(k-means on RGB and position per view, `SUPERPIXELS` clusters, split into connected
parts; the class-free control). A region of at least `MIN_PIXELS` pixels gets the GT
instance covering at least half of it; truth H1 for a mirror, H2 for a window, H0 for
any other instance that is planar in that view (GT plane RMS < 2 cm). Per scene all
optical regions are kept and as many H0 regions (at least `MIN_DIFFUSE`) are drawn with
a fixed seed, so a constant answer cannot pass.

`src.refinement.optical.judge_region` decides on the backbone's points after the
protocol's Sim(3): the region, a `RING_PX` ring around it (the frame), and the room (every
fourth pixel of all views). Tolerances are fixed a priori: plane 2 cm, behind 10 cm,
reflection 10 cm. Baselines on the same regions: (i) the region's median RoMa-vs-Déjà
View disagreement (E152b) above a threshold chosen for best accuracy on these regions
(optimistic for the baseline) -> H2, else H0; (ii) SAM 3's class: mirror -> H1, window ->
H2, else H0 (majority vote of SAM 3 pixels for superpixels); (iii) the majority class.
A second target scores what the backbone did: H0 where its median error on the region
is under 5 % of GT depth (nothing to repair), else the region's class.

Geometry: every region judged H1 or H2 is snapped to its frame plane along the camera
rays. Scored before and after: mean 3D error on the snapped pixels; the gravity box
(world axes, 1st to 99th percentile) of the room and of each GT mirror or window
instance, by relative extent error and 3D IoU.

`uv run python -m experiments.scripts.e152c_optical`
"""

import json
import sys
from dataclasses import asdict
from pathlib import Path

import matplotlib as mpl
import numpy as np
from scipy import ndimage
from sklearn.cluster import MiniBatchKMeans

from experiments.scripts.e152_common import (
    STEM,
    folder,
    lift_gt,
    load,
    optical_kind,
    tuning,
)
from src.analysis.scene_eval import git_hash
from src.refinement.optical import H0, H1, H2, judge_region, snap_depth

mpl.use("Agg")
from matplotlib import pyplot as plt

MIN_PIXELS, RING_PX, PURITY, PLANAR_CM, MIN_DIFFUSE = 500, 6, 0.5, 2.0, 5
TOL = {"plane_tol": 0.02, "behind_m": 0.10, "mirror_m": 0.10}
SUPERPIXELS, ROOM_STRIDE, OFF = 150, 4, 0.05
THICK = 0.10  # m: a pane's box is flat, so every box is at least this thick
KIND = {"mirror": H1, "glass": H2}
LABELS = (H0, H1, H2)
OUT = Path("runs/e152/e152c.json")
FIGURE = Path("experiments/figures/e152c_optical.png")


def superpixels(image: np.ndarray, seed: int) -> np.ndarray:
    """Colour superpixels (H, W) int: k-means on RGB and position, connected parts."""
    h, w = image.shape[:2]
    y, x = np.mgrid[0:h, 0:w]
    step = np.sqrt(h * w / SUPERPIXELS)
    feats = np.column_stack(
        [image.reshape(-1, 3) / 255 * 4, y.ravel() / step, x.ravel() / step]
    )
    km = MiniBatchKMeans(SUPERPIXELS, random_state=seed, n_init=1, batch_size=4096)
    cluster = km.fit_predict(feats).reshape(h, w)
    out, base = np.zeros((h, w), dtype=np.int64), 0
    for c in range(SUPERPIXELS):
        parts, n = ndimage.label(cluster == c)
        out[parts > 0] = parts[parts > 0] + base
        base += n
    return out


def sam3_regions(scene: str) -> tuple[np.ndarray, dict[int, str]]:
    """SAM 3's per-view instance ids (V, H, W) and their classes."""
    with np.load(folder(scene) / f"sam3image-nyu40-t0.3_{STEM}.npz") as z:
        names = dict(
            zip(z["class_ids"].tolist(), z["class_names"].tolist(), strict=True)
        )
        return z["instance_ids"], names


def sam3_says(ids: np.ndarray, names: dict[int, str], mask: np.ndarray) -> str:
    """SAM 3's answer for a region: the class of the majority of its labelled pixels."""
    inside = ids[mask]
    inside = inside[inside >= 0]
    if not len(inside):
        return H0
    kind = optical_kind(names.get(int(np.bincount(inside).argmax()), ""))
    return KIND.get(kind, H0) if kind else H0


def plane_rms_cm(points: np.ndarray) -> float:
    """RMS distance in cm of points (N, 3) to their least-squares plane."""
    c = points - points.mean(0)
    return 100 * float(np.linalg.svd(c, compute_uv=False)[2] / np.sqrt(len(c)))


def regions_of(scene: str, arm: str, gt, views, rng) -> list[dict]:  # noqa: ANN001
    """Candidate regions of one arm with their truth (see module), balanced per scene."""
    sam_ids, sam_names = sam3_regions(scene)
    truth_points = lift_gt(gt, views)
    out = []
    for v in range(len(views)):
        if arm == "GT instances":
            ids = gt.instance_ids[v]
        else:
            ids = sam_ids[v] if arm == "SAM 3" else superpixels(views.images[v], int(v))
        for rid in np.unique(ids[ids >= 0]):
            mask = (ids == rid) & (gt.depth[v] > 0)
            if mask.sum() < MIN_PIXELS:
                continue
            inst = gt.instance_ids[v][mask]
            top = int(np.bincount(inst - inst.min()).argmax() + inst.min())
            if (inst == top).mean() < PURITY or top < 0:
                continue
            kind = optical_kind(gt.classes.get(top, ""))
            if kind is None and plane_rms_cm(truth_points[v][mask]) > PLANAR_CM:
                continue
            out.append(
                {
                    "view": v,
                    "mask": mask,
                    "instance": top,
                    "truth": KIND[kind] if kind else H0,
                    "sam3": sam3_says(sam_ids[v], sam_names, mask),
                }
            )
    optical = [r for r in out if r["truth"] != H0]
    diffuse = [r for r in out if r["truth"] == H0]
    take = min(len(diffuse), max(len(optical), MIN_DIFFUSE))
    picked = [diffuse[i] for i in rng.choice(len(diffuse), take, replace=False)]
    return optical + picked


def judge(regions: list[dict], pred, views, roma: np.ndarray | None) -> None:  # noqa: ANN001
    """Fill each region's verdict, its baseline statistic and the backbone's error."""
    room = pred.points[:, ::ROOM_STRIDE, ::ROOM_STRIDE].reshape(-1, 3)
    for r in regions:
        v, mask = r["view"], r["mask"]
        ring = ndimage.binary_dilation(mask, iterations=RING_PX) & ~mask
        eye = views.cam_to_world[v][:3, 3].astype(np.float64)
        verdict, (normal, offset) = judge_region(
            pred.points[v][mask], pred.points[v][ring], room, eye, **TOL
        )
        r["verdict"] = asdict(verdict)
        r["plane"] = (normal, offset)
        r["roma"] = (
            float(np.median(roma[v][mask[::2, ::2]])) if roma is not None else None
        )


def accuracy(regions: list[dict], key: str, truth: str = "truth") -> dict:
    """Top-1, balanced accuracy and per-class recall of an answer."""
    y = np.array([r[truth] for r in regions])
    p = np.array([r[key] for r in regions])
    recall = {c: float((p[y == c] == c).mean()) for c in LABELS if (y == c).any()}
    return {
        "top1": float((p == y).mean()),
        "balanced": float(np.mean(list(recall.values()))),
        "recall": recall,
        "n": {c: int((y == c).sum()) for c in LABELS},
    }


def answers(regions: list[dict], threshold: float | None) -> None:
    """Write every method's answer into each region."""
    for r in regions:
        r["T9"] = r["verdict"]["label"]
        r["majority"] = H0
        if threshold is not None:
            r["RoMa threshold"] = H2 if r["roma"] > threshold else H0


def best_threshold(regions: list[dict]) -> float:
    """RoMa disagreement threshold with the best top-1 on these regions (optimistic)."""
    values = sorted({r["roma"] for r in regions})
    y = np.array([r["truth"] for r in regions])
    s = np.array([r["roma"] for r in regions])
    acc = [((np.where(s > t, H2, H0)) == y).mean() for t in values]
    return float(values[int(np.argmax(acc))])


def gravity_box(points: np.ndarray) -> np.ndarray:
    """(2, 3) 1st and 99th percentile of points (N, 3) along the world axes."""
    return np.percentile(points, [1, 99], axis=0)


def thick(box: np.ndarray) -> np.ndarray:
    """The (2, 3) box grown about its centre to at least THICK along every axis."""
    centre, half = box.mean(0), np.maximum(box[1] - box[0], THICK) / 2
    return np.stack([centre - half, centre + half])


def box_scores(pred: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    """Mean relative extent error and 3D IoU of two (2, 3) boxes."""
    pred, truth = thick(pred), thick(truth)
    ext_p, ext_t = pred[1] - pred[0], truth[1] - truth[0]
    lo, hi = np.maximum(pred[0], truth[0]), np.minimum(pred[1], truth[1])
    inter = np.prod(np.clip(hi - lo, 0, None))
    union = np.prod(ext_p) + np.prod(ext_t) - inter
    return float(np.mean(np.abs(ext_p - ext_t) / ext_t)), float(inter / union)


def geometry(regions: list[dict], pred, gt, views) -> dict:  # noqa: ANN001
    """Snap regions judged H1/H2 to their frame plane; region error and boxes."""
    truth = lift_gt(gt, views)
    points = pred.points.copy()
    snapped = np.zeros(gt.depth.shape, dtype=bool)
    for r in regions:
        if r["T9"] == H0:
            continue
        v, mask = r["view"], r["mask"]
        eye = views.cam_to_world[v][:3, 3].astype(np.float64)
        rays = points[v][mask] - eye
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        t = snap_depth(rays, *r["plane"], eye)
        ok = np.isfinite(t)
        new = points[v][mask]
        new[ok] = eye + t[ok, None] * rays[ok]
        points[v][mask] = new
        snapped[v] |= mask
    valid = gt.depth > 0
    out = {"snapped_px": int(snapped.sum())}
    if snapped.any():
        for name, p in (("before", pred.points), ("after", points)):
            out[f"region_err_cm_{name}"] = 100 * float(
                np.linalg.norm(p[snapped] - truth[snapped], axis=1).mean()
            )
    sub = (slice(None), slice(None, None, 2), slice(None, None, 2))
    gt_box = gravity_box(truth[sub][valid[sub]])
    for name, p in (("before", pred.points), ("after", points)):
        ext, iou = box_scores(gravity_box(p[sub][valid[sub]]), gt_box)
        out[f"room_extent_err_{name}"], out[f"room_iou_{name}"] = ext, iou
    objects = []
    for iid, cname in gt.classes.items():
        if optical_kind(cname) is None:
            continue
        m = (gt.instance_ids == iid) & valid
        if m.sum() < MIN_PIXELS:
            continue
        gt_obj = gravity_box(truth[m])
        rec = {"instance": int(iid), "class": cname}
        for name, p in (("before", pred.points), ("after", points)):
            rec[f"extent_err_{name}"], rec[f"iou_{name}"] = box_scores(
                gravity_box(p[m]), gt_obj
            )
        objects.append(rec)
    out["objects"] = objects
    return out


def main() -> None:
    """All arms, or with `oracle` the GT instances as regions (the known-answer check)."""
    oracle = sys.argv[1:] == ["oracle"]
    run(
        ("GT instances",) if oracle else ("SAM 3", "superpixels"),
        "_oracle" if oracle else "",
    )


def run(arms: tuple[str, ...], tag: str) -> None:
    """Judge, score and draw."""
    rng = np.random.default_rng(152)
    all_regions: dict = {}
    geometry_out: dict = {}
    keep_for_figure = []
    for scene in tuning():
        views, gt, preds = load(scene)
        roma_path = Path("runs/e152/b") / f"{scene}.npz"
        roma = np.load(roma_path)["f_roma"] if roma_path.is_file() else None
        truth = lift_gt(gt, views)
        for arm in arms:
            base = regions_of(scene, arm, gt, views, rng)
            for backbone, pred in preds.items():
                regions = [dict(r) for r in base]
                judge(regions, pred, views, roma if backbone == "Déjà View" else None)
                for r in regions:
                    err = np.linalg.norm(
                        pred.points[r["view"]][r["mask"]] - truth[r["view"]][r["mask"]],
                        axis=1,
                    )
                    rel = np.median(err / gt.depth[r["view"]][r["mask"]])
                    r["layer"] = H0 if rel < OFF else r["truth"]
                    r["scene"] = scene
                all_regions.setdefault((arm, backbone), []).extend(regions)
                if arm == arms[0]:
                    answers(regions, None)
                    geometry_out[f"{scene} {backbone}"] = geometry(
                        regions, pred, gt, views
                    )
                    if backbone == "Déjà View":
                        keep_for_figure += [
                            (scene, r) for r in regions if r["truth"] != H0
                        ]
        print(scene, {k: len(v) for k, v in all_regions.items()}, flush=True)
    table = {}
    for (arm, backbone), regions in all_regions.items():
        dv = backbone == "Déjà View"
        threshold = best_threshold(regions) if dv else None
        answers(regions, threshold)
        methods = ["T9", "sam3", "majority"] + (["RoMa threshold"] if dv else [])
        table[f"{arm} | {backbone}"] = {
            "threshold_px": threshold,
            **{m: accuracy(regions, m) for m in methods},
            **{f"{m} (backbone layer)": accuracy(regions, m, "layer") for m in methods},
        }
    OUT.with_stem(OUT.stem + tag).write_text(
        json.dumps(
            {
                "git": git_hash(),
                "tolerances": TOL,
                "table": table,
                "geometry": geometry_out,
            },
            indent=1,
        )
    )
    for key, row in table.items():
        print(key)
        for m, a in row.items():
            if isinstance(a, dict):
                rec = " ".join(f"{c}:{v:.2f}" for c, v in a["recall"].items())
                print(
                    f"  {m:<32} top1 {a['top1']:.3f} bal {a['balanced']:.3f}  {rec}  n {a['n']}"
                )
    for key, g in geometry_out.items():
        if g["snapped_px"]:
            print(
                key,
                {
                    k: round(v, 3) if isinstance(v, float) else v
                    for k, v in g.items()
                    if k != "objects"
                },
            )
            for o in g["objects"]:
                print(
                    "   ",
                    {
                        k: round(v, 3) if isinstance(v, float) else v
                        for k, v in o.items()
                    },
                )
    draw(keep_for_figure, FIGURE.with_stem(FIGURE.stem + tag))


def draw(regions: list, path: Path) -> None:
    """Mirror and window regions: RGB with the region, the frame plane test, the answer."""
    picks = []
    for truth in (H1, H2):
        cands = [(s, r) for s, r in regions if r["truth"] == truth]
        cands.sort(key=lambda x: -x[1]["verdict"]["behind_m"])
        picks += cands[:2] + cands[len(cands) // 2 : len(cands) // 2 + 1]
    if not picks:
        return
    fig, axes = plt.subplots(len(picks), 3, figsize=(13, 3 * len(picks)), squeeze=False)
    for ax, (scene, r) in zip(axes, picks, strict=True):
        views, gt, preds = load(scene, ("Déjà View",))
        v, mask = r["view"], r["mask"]
        ax[0].imshow(views.images[v])
        ax[0].contour(mask, levels=[0.5], colors="#00FFFF")
        ring = ndimage.binary_dilation(mask, iterations=RING_PX) & ~mask
        ax[0].contour(ring, levels=[0.5], colors="#FF00FF", linewidths=0.6)
        normal, offset = r["plane"]
        d = -(preds["Déjà View"].points[v] @ normal - offset)
        im = ax[1].imshow(
            np.where(mask | ring, d, np.nan), cmap="RdBu_r", vmin=-2, vmax=2
        )
        fig.colorbar(im, ax=ax[1], fraction=0.035, label="behind frame plane (m)")
        ax[2].imshow(gt.depth[v], cmap="viridis")
        ax[2].contour(mask, levels=[0.5], colors="w")
        vd = r["verdict"]
        ax[0].set_ylabel(f"{scene} v{v}\ntruth {r['truth']}", fontsize=9)
        ax[1].set_title(
            f"T9 {vd['label']}: behind {vd['behind_m']:.2f} m, reflection gap {vd['mirror_m']:.2f} m",
            fontsize=9,
        )
        ax[2].set_title(f"GT depth (m), SAM 3 says {r['sam3']}", fontsize=9)
    for a in axes.flat:
        a.set_xticks([])
        a.set_yticks([])
    fig.suptitle(
        "E152c: T9 on Déjà View, regions (cyan) and their frame ring (magenta)"
    )
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
