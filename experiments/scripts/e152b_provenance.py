"""E152b: provenance from Déjà View's correspondence head h0, against the virtual camera.

Déjà View's looped block alternates frame and global attention; head h0 of its global
attention does most of the cross-view correspondence search (hit@1 79.8 % MegaDepth,
Déjà View, Tables 8, 9). A forward hook keeps h0's queries and keys after their norms
(global attention has no RoPE) at loop steps 8 and 16. Per patch p of view i and other
view j, with A_i = softmax(q_p K^T / sqrt(d)) over all tokens:
  peak m_ij = max over j's patches of A_i / A_i's mass on j's patches,
  argmax a_ij, reciprocity r_ij = [a_ji(a_ij) within one patch of p],
  agreement g_ij = Chebyshev distance in patches from a_ij to p reprojected through
  Déjà View's own depth and cameras (inf where the reprojection leaves view j),
  stability = [step 8's argmax within one patch of step 16's].
π_R0(p) = mean_j m_ij r_ij [g_ij <= 1]; support = sum_j r_ij [g_ij <= 1].

Physics objection: a planar mirror is an exact virtual camera and clear glass shows a
real room with parallax, so h0 can find reciprocal, geometry-consistent matches on the
reflection; then π is high where the depth is wrong.

Baselines per pixel: Déjà View's confidence; voxel density of the aligned fused cloud
(2 cm cells, E86a); RoMa v2's disagreement with Déjà View (median px distance between
RoMa's match in a neighbour view and Déjà View's point projected there, over the 4
nearest views by camera centre; unmatched pixels get the scene's largest value);
image gradient and distance to a Déjà View depth edge (inputs of the tuned logistic).

Labels from GT after the protocol's one Sim(3): L1m mirror / L1g glass pixels whose
point is more than 5 % of GT depth off, L3 flying points (more than 5 cm from the GT
cloud of all views and within 3 px of a GT depth edge), L4 views whose median error is
over 3x the scene's. Everything is stored on every second pixel.

`uv run python -m experiments.scripts.e152b_provenance readout [scenes]` (GPU)
`uv run python -m experiments.scripts.e152b_provenance score` (CPU)
"""

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

from experiments.scripts.e152_common import (
    STEM,
    Aligned,
    aligned,
    fresh,
    lift_gt,
    optical_masks,
    tuning,
)
from experiments.scripts.e152_common import folder as scene_folder
from src.analysis.filters import depth_edge, voxel_counts
from src.analysis.scene_eval import git_hash
from src.backbone.dejaview import PATCH_SIZE, DejaViewBackbone
from src.evaluation.labeled import nearest_distances
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth

HEAD, STEPS, SPECIAL = 0, (7, 15), 5  # h0; loop steps 8 and 16; camera + 4 registers
STRIDE, CELL, NEIGHBOURS = 2, 0.02, 4  # px, m, views matched per view
OFF, FLY, EDGE_PX, EDGE_LOG = 0.05, 0.05, 3, float(np.log(1.1))
HEAVY = 3.0
ROMA = {
    "stride": 4,
    "overlap_min": 0.5,
    "cycle_px": 1.5,
    "precision_min": 0.1,
    "precision_max": 10.0,
}  # E102p's matcher settings
OUT = Path("runs/e152/b")


@dataclass
class Capture:
    """Keeps h0's normed queries and keys of the global attention at STEPS."""

    q: dict
    k: dict
    calls: int = 0

    def on_q(self, _module: torch.nn.Module, _inputs: tuple, out: torch.Tensor) -> None:
        """Store the query of this step if wanted."""
        if self.calls in STEPS:
            self.q[self.calls] = out[0, HEAD].half()

    def on_k(self, _module: torch.nn.Module, _inputs: tuple, out: torch.Tensor) -> None:
        """Store the key of this step if wanted; the key ends a step."""
        if self.calls in STEPS:
            self.k[self.calls] = out[0, HEAD].half()
        self.calls += 1


def head_maps(q: torch.Tensor, k: torch.Tensor, views: int) -> tuple:
    """Argmax (S, S, P) int, peak share and mass (S, S, P) of h0's rows per view pair."""
    n, d = q.shape
    per = n // views
    patches = per - SPECIAL
    arg = torch.zeros(views, views, patches, dtype=torch.long, device=q.device)
    peak = torch.zeros(views, views, patches, device=q.device)
    mass = torch.zeros(views, views, patches, device=q.device)
    kf = k.float()
    for i in range(views):
        rows = q[i * per + SPECIAL : (i + 1) * per].float()
        prob = (rows @ kf.T / d**0.5).softmax(-1).reshape(patches, views, per)
        block = prob[:, :, SPECIAL:].permute(1, 0, 2)  # (S, P, P) to j's patches
        m = block.sum(-1)
        top, where = block.max(-1)
        arg[i], peak[i], mass[i] = where, top / m.clamp_min(1e-12), m
    return arg.cpu().numpy(), peak.cpu().numpy(), mass.cpu().numpy()


def project(points: np.ndarray, geometry: Geometry) -> np.ndarray:
    """Pixel (x, y) (S_from, S_to, P, 2) of world points (S_from, P, 3) in each view."""
    assert points.ndim == 3 and points.shape[-1] == 3, points.shape
    w2c = np.linalg.inv(geometry.cam_to_world.astype(np.float64))
    cam = np.einsum("tij,s...j->st...i", w2c[:, :3, :3], points)
    cam = cam + w2c[None, :, None, :3, 3]
    k = geometry.intrinsics.astype(np.float64)
    pix = np.einsum("tij,st...j->st...i", k, cam)
    z = pix[..., 2:]
    return np.where(z > 1e-6, pix[..., :2] / np.maximum(z, 1e-6), np.nan)


def patch_points(geometry: Geometry) -> np.ndarray:
    """World point (S, P, 3) at each patch centre through Déjà View's depth and camera."""
    s, h, w = geometry.depth.shape
    rows, cols = h // PATCH_SIZE, w // PATCH_SIZE
    r, c = np.mgrid[0:rows, 0:cols] * PATCH_SIZE + PATCH_SIZE // 2
    z = geometry.depth[:, r, c].astype(np.float64)  # (S, rows, cols)
    pix = np.stack([c + 0.5, r + 0.5, np.ones_like(r, dtype=float)], -1)
    rays = np.einsum(
        "sij,hwj->shwi", np.linalg.inv(geometry.intrinsics.astype(np.float64)), pix
    )
    c2w = geometry.cam_to_world.astype(np.float64)
    world = np.einsum("sij,shwj->shwi", c2w[:, :3, :3], rays * z[..., None])
    return (world + c2w[:, None, None, :3, 3]).reshape(s, rows * cols, 3)


def provenance(maps: dict, geometry: Geometry) -> dict[str, np.ndarray]:
    """π_R0, support and stability (S, rows, cols) from the head maps (see module)."""
    s, h, w = geometry.depth.shape
    rows, cols = h // PATCH_SIZE, w // PATCH_SIZE
    arg, peak, _ = maps[STEPS[1]]
    arg8 = maps[STEPS[0]][0]
    p = np.arange(rows * cols)
    pr, pc = p // cols, p % cols
    ar, ac = arg // cols, arg % cols
    back = np.take_along_axis(arg.transpose(1, 0, 2), arg, axis=2)  # a_ji(a_ij)
    recip = np.maximum(np.abs(back // cols - pr), np.abs(back % cols - pc)) <= 1
    pix = project(patch_points(geometry), geometry)  # (S_i, S_j, P, 2)
    tr = np.floor(pix[..., 1] / PATCH_SIZE)
    tc = np.floor(pix[..., 0] / PATCH_SIZE)
    inside = (tr >= 0) & (tr < rows) & (tc >= 0) & (tc < cols)
    g = np.where(inside, np.maximum(np.abs(tr - ar), np.abs(tc - ac)), np.inf)
    good = recip & (g <= 1)
    other = ~np.eye(s, dtype=bool)[..., None].repeat(rows * cols, 2)
    r0 = (peak * good * other).sum(1) / (s - 1)
    support = (good & other).sum(1).astype(np.float32)
    stable = np.maximum(np.abs(arg8 // cols - ar), np.abs(arg8 % cols - ac)) <= 1
    stability = (stable & other).sum(1) / (s - 1)
    return {
        "pi_r0": r0.reshape(s, rows, cols),
        "support": support.reshape(s, rows, cols),
        "stability": stability.reshape(s, rows, cols),
    }


def roma_disagreement(views: Views, geometry: Geometry) -> np.ndarray:
    """Median px distance (S, H, W) of RoMa's matches from Déjà View's reprojection."""
    from src.refinement.roma_matches import grid_match_scene, load_roma  # noqa: PLC0415 - GPU

    s, h, w = geometry.depth.shape
    centre = geometry.cam_to_world[:, :3, 3]
    dist = np.linalg.norm(centre[:, None] - centre[None], axis=-1)
    np.fill_diagonal(dist, np.inf)
    pairs = sorted(
        {
            tuple(sorted((i, int(j))))
            for i in range(s)
            for j in np.argsort(dist[i])[:NEIGHBOURS]
        }
    )
    with torch.no_grad():
        m = grid_match_scene(load_roma(), views.images, pairs, **ROMA)
    world = (
        np.einsum(
            "sij,shwj->shwi",
            geometry.cam_to_world[:, :3, :3].astype(np.float64),
            np.einsum(
                "sij,hwj->shwi",
                np.linalg.inv(geometry.intrinsics.astype(np.float64)),
                np.stack(
                    [
                        *np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5),
                        np.ones((h, w)),
                    ],
                    -1,
                ),
            )
            * geometry.depth[..., None],
        )
        + geometry.cam_to_world[:, None, None, :3, 3]
    )
    keys, values = [], []
    start = 0
    for (i, j), count in zip(m.pairs.tolist(), m.counts.tolist(), strict=True):
        src = m.source[start : start + count].numpy().astype(np.int64)
        uv = m.u_j[start : start + count].float().numpy().astype(np.float64)
        start += count
        target = np.stack([(uv[:, 0] + 1) / 2 * w, (uv[:, 1] + 1) / 2 * h], -1)
        pts = world[i].reshape(-1, 3)[src]
        w2c = np.linalg.inv(geometry.cam_to_world[j].astype(np.float64))
        cam = pts @ w2c[:3, :3].T + w2c[:3, 3]
        pix = cam @ geometry.intrinsics[j].astype(np.float64).T
        proj = pix[:, :2] / np.maximum(pix[:, 2:], 1e-6)
        e = np.where(cam[:, 2] > 0, np.linalg.norm(proj - target, axis=1), 1e3)
        keys.append(i * h * w + src)
        values.append(e)
    unique, inverse = np.unique(np.concatenate(keys), return_inverse=True)
    out = np.full(s * h * w, np.nan)
    out[unique] = ndimage.median(
        np.concatenate(values), inverse, np.arange(len(unique))
    )
    out = out.reshape(s, h, w)
    grid = out[:, :: ROMA["stride"], :: ROMA["stride"]]
    up = np.repeat(np.repeat(grid, ROMA["stride"], 1), ROMA["stride"], 2)[:, :h, :w]
    return np.where(np.isfinite(up), up, np.nanmax(up)).astype(np.float32)


def labels(pred: Aligned, gt: GroundTruth, views: Views) -> dict[str, np.ndarray]:
    """L1m, L1g, L3 per pixel and L4 per view (see module); 3D error in m."""
    truth = lift_gt(gt, views)
    valid = gt.depth > 0
    err = np.linalg.norm(pred.points - truth, axis=-1)
    off = valid & (err > OFF * gt.depth)
    masks = optical_masks(gt)
    sub = (slice(None), slice(None, None, STRIDE), slice(None, None, STRIDE))
    far = np.zeros(gt.depth.shape, dtype=bool)
    q = pred.points[sub][valid[sub]]
    far_sub = np.zeros(valid[sub].shape, dtype=bool)
    far_sub[valid[sub]] = nearest_distances(truth[valid], q) > FLY
    far[sub] = far_sub
    gt_depth = np.where(valid, gt.depth, gt.depth.max())
    edge = depth_edge(gt_depth) > EDGE_LOG
    near_edge = np.stack([ndimage.distance_transform_edt(~e) <= EDGE_PX for e in edge])
    view_err = np.array([np.median(e[v]) for e, v in zip(err, valid, strict=True)])
    return {
        "valid": valid,
        "err": np.where(valid, err, np.nan).astype(np.float32),
        "L1m": off & masks["mirror"],
        "L1g": off & masks["glass"],
        "L3": far & near_edge & valid,
        "L4_view": view_err > HEAVY * np.median(err[valid]),
    }


def readout(scene: str, backbone: DejaViewBackbone) -> None:
    """Run Déjà View with the hook on a scene; store features and labels."""
    root = scene_folder(scene)
    views = Views.load(root / f"{STEM}.npz")
    gt = GroundTruth.load(root / f"gt_{STEM}.npz")
    model = backbone._load()[0].model  # noqa: SLF001 - the hook needs the module
    attn = model.recurrent_blocks[0].global_attn.attn
    cap = Capture({}, {})
    hooks = [
        attn.q_norm.register_forward_hook(cap.on_q),
        attn.k_norm.register_forward_hook(cap.on_k),
    ]
    t0 = time.perf_counter()
    try:
        geometry = backbone.predict(views)
    finally:
        for hook in hooks:
            hook.remove()
    seconds = time.perf_counter() - t0
    s = len(views)
    assert cap.calls == 16 and set(cap.q) == set(STEPS), (cap.calls, cap.q.keys())
    assert cap.q[STEPS[1]].shape[0] == s * (
        SPECIAL + geometry.depth[0].size // PATCH_SIZE**2
    )
    maps = {t: head_maps(cap.q[t], cap.k[t], s) for t in STEPS}
    pi = provenance(maps, geometry)
    cached = Geometry.load(root / f"dejaview_k16_{STEM}.npz")
    rel = float(np.median(np.abs(geometry.depth / cached.depth - 1)))
    pred = aligned(geometry, gt, views)
    disagree = roma_disagreement(views, geometry)
    gray = views.images.astype(np.float32).mean(-1)
    gradient = np.hypot(*np.gradient(gray, axis=(1, 2)))
    dv_edge = depth_edge(geometry.depth) > EDGE_LOG
    edge_distance = np.stack([ndimage.distance_transform_edt(~e) for e in dv_edge])
    density = voxel_counts(pred.points.reshape(-1, 3), CELL).reshape(pred.depth.shape)
    lab = labels(pred, gt, views)
    up = {
        k: np.repeat(np.repeat(v, PATCH_SIZE, 1), PATCH_SIZE, 2) for k, v in pi.items()
    }
    sub = (slice(None), slice(None, None, STRIDE), slice(None, None, STRIDE))
    masks = optical_masks(gt)
    features = {
        **{k: v[sub] for k, v in up.items()},
        "confidence": geometry.confidence[sub],
        "density": density[sub].astype(np.float32),
        "roma": disagree[sub],
        "gradient": gradient[sub],
        "edge_distance": edge_distance[sub].astype(np.float32),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT / f"{scene}.npz",
        **{f"f_{k}": v.astype(np.float32) for k, v in features.items()},
        **{k: v[sub] for k, v in lab.items() if k != "L4_view"},
        L4_view=lab["L4_view"],
        mirror=masks["mirror"][sub],
        glass=masks["glass"][sub],
        depth=geometry.depth[sub],
        gt_depth=gt.depth[sub],
        image=views.images[sub],
    )
    print(
        f"{scene}: {seconds:.1f} s, depth vs cache {100 * rel:.2f} % median, "
        f"L1m {int(lab['L1m'].sum())} L1g {int(lab['L1g'].sum())} L3 {int(lab['L3'].sum())} "
        f"L4 {int(lab['L4_view'].sum())} views, π_R0 median {np.median(pi['pi_r0']):.3f}",
        flush=True,
    )


SUBTYPES = ("L1m", "L1g", "L3")
R1_INPUTS = ("pi_r0", "support", "stability", "confidence")
LOGISTIC_INPUTS = ("confidence", "density", "roma", "gradient", "edge_distance")
SINGLE = {  # failure score: larger = more likely a failure
    "π_R0": lambda f: -f["pi_r0"],
    "confidence": lambda f: -f["confidence"],
    "density": lambda f: -f["density"],
    "RoMa disagreement": lambda f: f["roma"],
}
MIN_POSITIVES, FIT_PIXELS = 100, 50_000
FIGURE = Path("experiments/figures/e152b_provenance.png")


def design(f: dict, inputs: tuple[str, ...]) -> np.ndarray:
    """Log-scaled feature columns (N, len(inputs))."""
    cols = [np.log1p(np.maximum(f[k], 0)) if k != "pi_r0" else f[k] for k in inputs]
    return np.stack(cols, -1).astype(np.float64)


def loso(scenes: dict, inputs: tuple[str, ...], target: str) -> dict[str, np.ndarray]:
    """Leave-one-scene-out balanced logistic on `inputs`; failure score per held-out scene."""
    from sklearn.linear_model import LogisticRegression  # noqa: PLC0415
    from sklearn.pipeline import make_pipeline  # noqa: PLC0415
    from sklearn.preprocessing import StandardScaler  # noqa: PLC0415

    rng = np.random.default_rng(152)
    out = {}
    for held in scenes:
        xs, ys = [], []
        for name, sc in scenes.items():
            if name == held:
                continue
            pos = np.flatnonzero(sc[target])
            neg = rng.choice(np.flatnonzero(~sc[target]), FIT_PIXELS, replace=False)
            idx = np.concatenate([pos[:FIT_PIXELS], neg])
            xs.append(design({k: v[idx] for k, v in sc["f"].items()}, inputs))
            ys.append(sc[target][idx])
        y = np.concatenate(ys)
        if y.sum() < MIN_POSITIVES:
            out[held] = np.zeros(len(scenes[held][target]))
            continue
        model = make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=500)
        ).fit(np.concatenate(xs), y)
        out[held] = model.decision_function(design(scenes[held]["f"], inputs))
    return out


def ranking(score: np.ndarray, label: np.ndarray) -> tuple[float, float]:
    """Average precision and AUROC of a failure score."""
    from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: PLC0415

    return float(average_precision_score(label, score)), float(
        roc_auc_score(label, score)
    )


def gather(names: list[str]) -> dict:
    """Valid pixels of each scene: features, labels, view index, optical masks."""
    scenes = {}
    for name in names:
        z = np.load(OUT / f"{name}.npz")
        valid = z["valid"]
        view = np.broadcast_to(np.arange(len(valid))[:, None, None], valid.shape)[valid]
        scenes[name] = {
            "f": {k[2:]: z[k][valid] for k in z.files if k.startswith("f_")},
            **{t: z[t][valid] for t in SUBTYPES},
            "mirror": z["mirror"][valid],
            "glass": z["glass"][valid],
            "view": view,
            "L4_view": z["L4_view"],
        }
    return scenes


def score() -> None:
    """AP and AUROC per subtype, pooled and per scene; the trap test; the figure."""
    names = [n for n in tuning() if (OUT / f"{n}.npz").is_file()]
    scenes = gather(names)
    counts = {
        t: {
            "pixels": int(sum(sc[t].sum() for sc in scenes.values())),
            "scenes": sum(int(sc[t].sum() >= MIN_POSITIVES) for sc in scenes.values()),
        }
        for t in SUBTYPES
    }
    counts["L4"] = {"views": int(sum(sc["L4_view"].sum() for sc in scenes.values()))}
    print("positives:", counts)
    results: dict = {"scenes": names, "counts": counts, "pixel": {}, "view": {}}
    for target in SUBTYPES:
        scores = {
            m: {n: fn(sc["f"]) for n, sc in scenes.items()} for m, fn in SINGLE.items()
        }
        scores["π_R1"] = loso(scenes, R1_INPUTS, target)
        scores["tuned logistic"] = loso(scenes, LOGISTIC_INPUTS, target)
        label = np.concatenate([scenes[n][target] for n in names])
        row = {}
        for method, per in scores.items():
            ap, auc = ranking(np.concatenate([per[n] for n in names]), label)
            per_scene = [
                ranking(per[n], scenes[n][target])[1]
                for n in names
                if scenes[n][target].sum() >= MIN_POSITIVES
            ]
            row[method] = {
                "AP": ap,
                "AUROC": auc,
                "prevalence": float(label.mean()),
                "scene_AUROC_mean": float(np.mean(per_scene)) if per_scene else None,
                "scene_AUROC_se": float(
                    np.std(per_scene, ddof=1) / np.sqrt(len(per_scene))
                )
                if len(per_scene) > 1
                else None,
                "n_scenes": len(per_scene),
            }
        results["pixel"][target] = row
    view_label = np.concatenate([scenes[n]["L4_view"] for n in names])
    if view_label.sum():
        for method, fn in SINGLE.items():
            per_view = np.concatenate(
                [
                    [
                        fn(sc["f"])[sc["view"] == v].mean()
                        for v in range(len(sc["L4_view"]))
                    ]
                    for sc in scenes.values()
                ]
            )
            ap, auc = ranking(per_view, view_label)
            results["view"][method] = {"AP": ap, "AUROC": auc}
    trap = {}
    for kind, target in (("mirror", "L1m"), ("glass", "L1g")):
        pi = np.concatenate([sc["f"]["pi_r0"] for sc in scenes.values()])
        opt = np.concatenate([sc[kind] for sc in scenes.values()])
        wrong = np.concatenate([sc[target] for sc in scenes.values()])
        trap[kind] = {
            "pi_r0_median_wrong": float(np.median(pi[wrong])) if wrong.any() else None,
            "pi_r0_median_right": float(np.median(pi[opt & ~wrong]))
            if (opt & ~wrong).any()
            else None,
            "pi_r0_median_not_optical": float(np.median(pi[~opt])),
            "pi_r0_share_zero_wrong": float((pi[wrong] == 0).mean())
            if wrong.any()
            else None,
            "pi_r0_share_zero_not_optical": float((pi[~opt] == 0).mean()),
        }
    results["trap"] = trap
    results["git"] = git_hash()
    (OUT.parent / "e152b.json").write_text(json.dumps(results, indent=1))
    for target, row in results["pixel"].items():
        print(target)
        for m, r in row.items():
            se = f" ± {r['scene_AUROC_se']:.3f}" if r["scene_AUROC_se"] else ""
            mean = f"{r['scene_AUROC_mean']:.3f}" if r["scene_AUROC_mean"] else "-"
            print(
                f"  {m:<18} AP {r['AP']:.3f}  AUROC {r['AUROC']:.3f}  scenes {mean}{se} (n={r['n_scenes']})"
            )
    print("L4 views", results["view"])
    print("trap", trap)
    draw(names)


def draw(names: list[str]) -> None:
    """Rows: the views with most L1m, most L1g and most L3; shared scales per column."""
    import matplotlib as mpl  # noqa: PLC0415

    mpl.use("Agg")
    from matplotlib import pyplot as plt  # noqa: PLC0415

    picks = []
    for target in SUBTYPES:
        best = max(
            (
                (n, v, int(np.load(OUT / f"{n}.npz")[target][v].sum()))
                for n in names
                for v in range(len(np.load(OUT / f"{n}.npz")["valid"]))
            ),
            key=lambda x: x[2],
        )
        picks.append((target, best))
    cols = (
        "RGB",
        "|error| (m)",
        "confidence",
        "π_R0",
        "RoMa disagreement (px)",
        "labels",
    )
    fig, axes = plt.subplots(
        len(picks), 6, figsize=(19, 2.9 * len(picks)), squeeze=False
    )
    for ax, (target, (n, v, count)) in zip(axes, picks, strict=True):
        z = np.load(OUT / f"{n}.npz")
        ax[0].imshow(z["image"][v])
        ax[0].set_ylabel(f"{target}: {n} v{v}\n{count} px (stride 2)", fontsize=9)
        ims = [
            ax[1].imshow(z["err"][v], cmap="magma", vmin=0, vmax=1),
            ax[2].imshow(
                z["f_confidence"][v],
                cmap="viridis",
                vmin=0,
                vmax=np.percentile(z["f_confidence"], 99),
            ),
            ax[3].imshow(z["f_pi_r0"][v], cmap="viridis", vmin=0, vmax=0.3),
            ax[4].imshow(z["f_roma"][v], cmap="magma", vmin=0, vmax=20),
        ]
        for a, im in zip(ax[1:5], ims, strict=True):
            fig.colorbar(im, ax=a, fraction=0.035)
        lab = np.zeros((*z["valid"][v].shape, 3))
        lab[z["mirror"][v]] = (0.6, 0.85, 1.0)
        lab[z["glass"][v]] = (0.75, 1.0, 0.75)
        lab[z["L1m"][v]] = (0.0, 0.3, 1.0)
        lab[z["L1g"][v]] = (0.0, 0.6, 0.0)
        lab[z["L3"][v]] = (1.0, 0.2, 0.2)
        ax[5].imshow(lab)
    for a, c in zip(axes[0], cols, strict=True):
        a.set_title(c)
    for a in axes.flat:
        a.set_xticks([])
        a.set_yticks([])
    fig.suptitle(
        "E152b: Déjà View h0 provenance π_R0 (step 16) vs baselines. Labels: light blue mirror, "
        "blue mirror > 5 % off (L1m), light green window, green window off (L1g), red flying (L3)."
    )
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=100, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Readout [scenes] | score."""
    if sys.argv[1] == "score":
        score()
        return
    if sys.argv[1] == "readout":
        backbone = DejaViewBackbone(steps=16)
        names = sys.argv[2:] or tuning()
        if names == ["fresh"]:
            names = fresh()
        for scene in names:
            if not (OUT / f"{scene}.npz").is_file():
                readout(scene, backbone)
        (OUT / "git.json").write_text(json.dumps({"git": git_hash()}))


if __name__ == "__main__":
    main()
