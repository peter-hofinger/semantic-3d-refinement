"""E102u: Ruthless leave-one-out ablation & distillation of Stage-3 edge snapping (dev)."""

import contextlib
import io
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from matplotlib.colors import TwoSlopeNorm
from scipy.spatial import cKDTree
from torch import Tensor

from experiments.scripts.e102r_diagnostics import BEDROOM, open_run, save_figure
from experiments.scripts.e102t_snap_dev import RUN_S_DV, RUN_S_LM, run_depthpro_scaled
from src.analysis.render import splat
from src.analysis.scene_eval import load_inputs
from src.analysis.scene_figures import (
    DIVERGING,
    ground_truth_points,
    render_cameras,
)
from src.evaluation.labeled import surface_scores, umeyama
from src.refinement.cameras import Cameras, lift
from src.refinement.photo_ba import PhotoBAConfig

REPORT_PATH = Path("runs/e102u_boil_snap.txt")


@dataclass
class SceneCache:
    """Preloaded scene inputs, BA result, cached DepthPro prior, and GT KDTree."""

    name: str
    inp: Any
    cams: Cameras
    d0: Tensor
    prior: Tensor
    gt_tree: cKDTree


@torch.no_grad()
def snap_ablate(
    depth: Tensor,
    prior: Tensor,
    *,
    radius: int = 7,
    sigma_space: float = 4.0,
    use_spatial: bool = True,
    use_plane: bool = True,
    agg: str = "coherent",
    coherent_tol: float = 0.03,
    clean_mode: str = "both",
    ramp_mode: str = "3clause",
    sigma_prior: float = 0.025,
    use_prior_sim: bool = True,
) -> tuple[Tensor, Tensor]:
    """Scale-invariant configurable Stage-3 edge snapper (no metric clamps)."""
    n, h, w = depth.shape
    eps = 1e-6
    log_d = depth.clamp_min(eps).log()
    log_p = prior.clamp_min(eps).log()
    own = (
        F.max_pool2d(log_d[:, None], 3, 1, 1) + F.max_pool2d(-log_d[:, None], 3, 1, 1)
    )[:, 0]
    rng_p = (
        F.max_pool2d(log_p[:, None], 3, 1, 1) + F.max_pool2d(-log_p[:, None], 3, 1, 1)
    )[:, 0]
    ring = F.max_pool2d((rng_p > 0.08).float()[:, None], 5, 1, 2)[:, 0].bool()

    if ramp_mode == "3clause":
        ramp = (own > 0.03) | (ring & (own > 0.018)) | (rng_p > 0.12)
    elif ramp_mode == "own_only":
        ramp = own > 0.03
    elif ramp_mode == "prior_only":
        ramp = rng_p > 0.08
    elif ramp_mode == "or_simple":
        ramp = (own > 0.03) | (rng_p > 0.08)
    elif ramp_mode == "or_03":
        ramp = (own > 0.03) | (rng_p > 0.03)
    elif ramp_mode == "ring_only":
        ramp = ring
    elif ramp_mode == "all":
        ramp = torch.ones_like(own, dtype=torch.bool)
    else:
        message = f"Unknown ramp_mode: {ramp_mode}"
        raise ValueError(message)

    if clean_mode == "both":
        clean = torch.exp(-own / 0.015) * torch.exp(-(rng_p - 0.03).clamp_min(0) / 0.03)
    elif clean_mode == "own_only":
        clean = torch.exp(-own / 0.015)
    elif clean_mode == "prior_only":
        clean = torch.exp(-rng_p / 0.03)
    elif clean_mode == "binary":
        clean = (~ramp).float()
    elif clean_mode == "none":
        clean = torch.ones_like(own)
    else:
        message = f"Unknown clean_mode: {clean_mode}"
        raise ValueError(message)

    rho_map = 1.0 / depth.clamp_min(eps)
    if use_plane:
        su = 0.5 * F.pad(
            rho_map[:, :, 2:] - rho_map[:, :, :-2], (1, 1, 0, 0), mode="replicate"
        )
        sv = 0.5 * F.pad(
            rho_map[:, 2:, :] - rho_map[:, :-2, :], (0, 0, 1, 1), mode="replicate"
        )
        planes = torch.stack([su, sv, rho_map], dim=1)

    size, pad = 2 * radius + 1, (radius,) * 4
    offsets = torch.arange(-radius, radius + 1, device=depth.device, dtype=depth.dtype)
    dv, du = torch.meshgrid(offsets, offsets, indexing="ij")
    spatial = (
        torch.exp(-(du**2 + dv**2) / (2.0 * sigma_space**2)).reshape(-1, 1)
        if use_spatial
        else None
    )

    out = depth.clone()
    for v in range(n):
        if not ramp[v].any():
            continue
        aff = F.unfold(F.pad(clean[v : v + 1, None], pad, mode="replicate"), size)[0]
        if spatial is not None:
            aff = spatial * aff
        if use_prior_sim:
            centre = log_p[v : v + 1, None]
            around = F.unfold(F.pad(centre, pad, mode="replicate"), size)[0]
            aff = aff * torch.exp(-(around - centre.view(1, -1)).abs() / sigma_prior)

        if use_plane:
            p = F.unfold(F.pad(planes[v : v + 1], pad, mode="replicate"), size).view(
                3, size * size, h * w
            )
            rho = p[2] - p[0] * du.reshape(-1, 1) - p[1] * dv.reshape(-1, 1)
            rho_lo = p[2].min(0).values
            rho_hi = p[2].max(0).values
            valid = torch.isfinite(rho) & (rho >= rho_lo) & (rho <= rho_hi)
        else:
            rho = F.unfold(
                F.pad(rho_map[v : v + 1, None], pad, mode="replicate"), size
            )[0]
            valid = torch.isfinite(rho) & (rho > 0)

        aff = aff * valid
        if agg == "argmax":
            best_idx = aff.argmax(0, keepdim=True)
            mean = torch.gather(rho, 0, best_idx)[0]
            valid_out = torch.gather(aff, 0, best_idx)[0] > 1e-6
        elif agg == "coherent":
            best = torch.gather(rho, 0, aff.argmax(0, keepdim=True))
            near = ((rho - best).abs() / best.clamp_min(1e-6)) < coherent_tol
            weight = aff * near
            total = weight.sum(0)
            cand = torch.where(valid, rho, torch.zeros_like(rho))
            mean = (weight * cand).sum(0) / total.clamp_min(1e-8)
            valid_out = total > 1e-6
        elif agg == "mean":
            total = aff.sum(0)
            cand = torch.where(valid, rho, torch.zeros_like(rho))
            mean = (aff * cand).sum(0) / total.clamp_min(1e-8)
            valid_out = total > 1e-6
        else:
            message = f"Unknown agg: {agg}"
            raise ValueError(message)

        snapped = (1.0 / mean.clamp_min(1e-6)).view(h, w)
        out[v] = torch.where(valid_out.view(h, w) & ramp[v], snapped, depth[v])

    mask = (out / depth - 1.0).abs() > 1e-5
    return out, mask


@torch.no_grad()
def load_split(run_dir: str, device: torch.device) -> list[SceneCache]:
    """Load dev split inputs, saved e102s_a004 outputs, DepthPro priors, and GT trees."""
    run, arrays = open_run(run_dir)
    scenes = list(run["splits"]["dev"]["scenes"].keys())
    idx = [v["name"] for v in run["config"]["variants"]].index("e102s_a004")
    out: list[SceneCache] = []
    for s in scenes:
        inp = load_inputs(run["config"], s, device)
        log = run["splits"]["dev"]["scenes"][s]["variants"]["e102s_a004"]["log"]
        d0 = torch.from_numpy(arrays[f"{s}/{idx}"]).to(device).float()
        rot = (
            torch.tensor(log["rotation"], device=device, dtype=torch.float32)
            if "rotation" in log
            else inp.scene.rotation.to(device)
        )
        cen = (
            torch.tensor(log["center"], device=device, dtype=torch.float32)
            if "center" in log
            else inp.scene.center.to(device)
        )
        k = (
            torch.tensor(log["k"], device=device, dtype=torch.float32)
            if "k" in log
            else inp.scene.k.to(device)
        )
        cams = Cameras.from_centres(k, rot, cen)
        prior_path = (
            Path(run["config"]["root"]) / s / f"depthpro_{run['config']['views']}.npz"
        )
        assert prior_path.is_file(), f"Missing cached DepthPro: {prior_path}"
        prior = (
            torch.from_numpy(np.load(prior_path)["depth"].astype(np.float32))
            .to(device)
            .clamp_min(1e-3)
        )
        out.append(SceneCache(s, inp, cams, d0, prior, cKDTree(inp.truth.points)))
    return out


def eval_cached(
    depth: Tensor, sc_obj: SceneCache
) -> tuple[dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate surface metrics fast using prebuilt GT KDTree."""
    world = lift(depth, sc_obj.cams).double().cpu().numpy()
    truth = sc_obj.inp.truth
    scale, rot, trans = umeyama(world[truth.pixels], truth.points)
    pts = scale * (world @ rot.T) + trans
    pred_pts = pts[truth.pixels]
    acc = sc_obj.gt_tree.query(pred_pts, workers=-1)[0]
    comp = cKDTree(pred_pts).query(truth.points, workers=-1)[0]
    scores = surface_scores(acc, comp)
    scores["med_cm"] = 100.0 * float(np.median(acc))
    scores["gt10_pct"] = 100.0 * float((100.0 * acc > 10.0).mean())
    cen_al = (
        scale * (sc_obj.cams.rotation_centre()[1].double().cpu().numpy() @ rot.T)
        + trans
    )
    return scores, pts, cen_al, acc


def run_variant(
    splits: dict[str, list[SceneCache]],
    fn: Callable[[SceneCache], tuple[Tensor, Tensor]],
) -> dict[str, dict[str, Any]]:
    """Run one variant over DV dev and LoopMap dev."""
    res: dict[str, dict[str, Any]] = {}
    for sname, cache_list in splits.items():
        rows: list[dict[str, float]] = []
        extra: dict[str, Any] = {}
        for sc in cache_list:
            t0 = time.perf_counter()
            d_out, mask = fn(sc)
            if sc.d0.device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            metrics, pts, cen, _ = eval_cached(d_out, sc)
            metrics["snap_pct"] = 100.0 * float(mask.float().mean())
            metrics["t_s"] = dt
            rows.append(metrics)
            if sname == "DV dev" and sc.name == BEDROOM:
                extra = {
                    "depth": d_out,
                    "pts": pts,
                    "cen": cen,
                    "chamfer": metrics["chamfer_cm"],
                }
        res[sname] = {
            "rows": rows,
            "cham": float(np.mean([r["chamfer_cm"] for r in rows])),
            "acc": float(np.mean([r["accuracy_cm"] for r in rows])),
            "comp": float(np.mean([r["completeness_cm"] for r in rows])),
            "med": float(np.mean([r["med_cm"] for r in rows])),
            "gt10": float(np.mean([r["gt10_pct"] for r in rows])),
            "snap": float(np.mean([r["snap_pct"] for r in rows])),
            "t_s": float(np.mean([r["t_s"] for r in rows])),
            "bedroom": extra,
        }
    return res


def format_row(
    name: str, dv: dict[str, Any], lm: dict[str, Any], ref_dv: float, ref_lm: float
) -> str:
    """Format one compact comparison row across DV dev and LoopMap dev."""
    d_dv = dv["cham"] - ref_dv
    d_lm = lm["cham"] - ref_lm
    return (
        f"{name:18s} | {dv['cham']:5.3f} ({d_dv:+6.3f}) {dv['gt10']:5.2f} | "
        f"{lm['cham']:5.3f} ({d_lm:+6.3f}) {lm['gt10']:5.2f} | "
        f"{dv['snap']:5.2f}% {dv['t_s']:4.2f}s"
    )


def plot_summary(
    bed_sc: SceneCache,
    a004_res: dict[str, Any],
    ref_res: dict[str, Any],
    best_name: str,
    best_res: dict[str, Any],
    phase_a: list[tuple[str, dict[str, dict[str, Any]]]],
    ref_dv: float,
    ref_lm: float,
    device: torch.device,
) -> None:
    """Create 2-row summary figure: bedroom v0 pulled-back renders + ablation deltas + diff."""
    fig = plt.figure(figsize=(19.5, 10.0), layout="constrained")
    gs = fig.add_gridspec(2, 4, height_ratios=[1.1, 1.0])

    # Row 0: 4 color renders (GT, e102s_a004, ref_orig, best_min)
    truth_pts = ground_truth_points(bed_sc.inp)
    clouds = [
        (
            "Ground Truth",
            truth_pts,
            bed_sc.inp.gt.depth > 0,
            bed_sc.inp.views.cam_to_world[:, :3, 3],
        ),
        (
            f"e102s_a004 ({a004_res['chamfer']:.2f} cm)",
            a004_res["pts"],
            np.isfinite(a004_res["pts"]).all(-1),
            a004_res["cen"],
        ),
        (
            f"ref_orig ({ref_res['chamfer']:.2f} cm)",
            ref_res["pts"],
            np.isfinite(ref_res["pts"]).all(-1),
            ref_res["cen"],
        ),
        (
            f"{best_name} ({best_res['chamfer']:.2f} cm)",
            best_res["pts"],
            np.isfinite(best_res["pts"]).all(-1),
            best_res["cen"],
        ),
    ]
    cam, _eye = render_cameras(bed_sc.inp, (18, 0))["view 0, pulled back"]
    focal = bed_sc.inp.views.intrinsics[:, None, None, 0, 0]
    cols_rgb = bed_sc.inp.views.images / 255.0

    for idx, (title, p, valid, cen) in enumerate(clouds):
        ax = fig.add_subplot(gs[0, idx])
        radii = 0.5 * np.linalg.norm(p - cen[:, None, None, :], axis=-1) / focal
        xyz = torch.from_numpy(np.ascontiguousarray(p[valid])).float().to(device)
        col = torch.from_numpy(np.ascontiguousarray(cols_rgb[valid])).float().to(device)
        rad = torch.from_numpy(np.ascontiguousarray(radii[valid])).float().to(device)
        ax.imshow(splat(xyz, col, rad, cam))
        ax.set_title(f"{title}\nview 0, pulled back", fontsize=9.5)
        ax.set_xticks([])
        ax.set_yticks([])

    # Row 1 left (cols 0..2): Phase A leave-one-out delta Chamfer vs base_rel
    ax_bar = fig.add_subplot(gs[1, :3])
    names = [n for n, _ in phase_a]
    dv_deltas = [r["DV dev"]["cham"] - ref_dv for _, r in phase_a]
    lm_deltas = [r["LoopMap dev"]["cham"] - ref_lm for _, r in phase_a]
    x = np.arange(len(names))
    w_bar = 0.38
    ax_bar.bar(
        x - w_bar / 2, dv_deltas, w_bar, label="DV dev vs base_rel", color="#2b6cb0"
    )
    ax_bar.bar(
        x + w_bar / 2,
        lm_deltas,
        w_bar,
        label="LoopMap dev vs base_rel",
        color="#dd6b20",
    )
    ax_bar.axhline(0.0, color="black", linewidth=0.8)
    ax_bar.axhline(
        0.015,
        color="#c53030",
        linestyle="--",
        linewidth=1.1,
        label="+0.015 cm threshold",
    )
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(names, rotation=38, ha="right", fontsize=8)
    ax_bar.set_ylabel("ΔChamfer vs base_rel (cm)")
    ax_bar.set_title(
        "Phase A: Leave-One-Out Stage-3 Ablations (lower = harmless removal)",
        fontsize=10,
    )
    ax_bar.legend(fontsize=8, loc="upper left")
    ax_bar.grid(axis="y", alpha=0.25)

    # Row 1 right (col 3): v0 error diff (best_min - ref_orig)
    ax_diff = fig.add_subplot(gs[1, 3])
    e_ref = 100.0 * bed_sc.gt_tree.query(ref_res["pts"][0].reshape(-1, 3), workers=-1)[
        0
    ].reshape(bed_sc.d0.shape[1:3])
    e_best = 100.0 * bed_sc.gt_tree.query(
        best_res["pts"][0].reshape(-1, 3), workers=-1
    )[0].reshape(bed_sc.d0.shape[1:3])
    im = ax_diff.imshow(e_best - e_ref, cmap=DIVERGING, norm=TwoSlopeNorm(0, -5, 5))
    ax_diff.set_title(f"v0 error: {best_name} - ref_orig (cm)", fontsize=9.5)
    ax_diff.set_xticks([])
    ax_diff.set_yticks([])
    fig.colorbar(im, ax=ax_diff, location="bottom", shrink=0.9)

    fig.suptitle(
        f"E102u Ruthless Stage-3 Ablation — Winner: {best_name}",
        fontsize=12.5,
        fontweight="bold",
    )
    save_figure(fig, "e102u_boil_snap.png")


def main() -> None:
    """Run E102u Phase A, Phase B minimal distillation, cache check, and summary plot."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    photo_cfg = PhotoBAConfig()
    splits = {
        "DV dev": load_split(RUN_S_DV, device),
        "LoopMap dev": load_split(RUN_S_LM, device),
    }

    # Exact float64 (power-of-2) + practical float32 (7.3, 0.29) scale-invariance check
    sc0 = splits["DV dev"][0]
    out_64a, _ = snap_ablate(sc0.d0[:1].double(), sc0.prior[:1].double())
    out_64b, _ = snap_ablate(sc0.d0[:1].double() * 8.0, sc0.prior[:1].double() * 0.25)
    max_diff_64 = float((out_64b / 8.0 - out_64a).abs().max().item())
    assert max_diff_64 < 1e-10, (
        f"Float64 scale invariance failed: max_diff={max_diff_64}"
    )
    out_a, _ = snap_ablate(sc0.d0, sc0.prior)
    out_b, _ = snap_ablate(sc0.d0 * 7.3, sc0.prior * 0.29)
    diff_32 = (out_b / 7.3 - out_a).abs()
    frac_32 = float((diff_32 > 1e-4).float().mean().item())
    mean_32 = float(diff_32.mean().item())
    max_diff_32 = float(diff_32.max().item())
    assert frac_32 < 1e-4, f"Float32 scale invariance frac(>1e-4) too high: {frac_32}"

    buf = io.StringIO()
    orig = sys.stdout

    class _Tee:
        def write(self, s: str) -> int:
            orig.write(s)
            orig.flush()
            return buf.write(s)

        def flush(self) -> None:
            orig.flush()

    with contextlib.redirect_stdout(_Tee()):
        print(
            f"Scale-invariance: f64(8,0.25)_max={max_diff_64:.2e} | "
            f"f32(7.3,0.29): mean={mean_32:.2e}, frac(>1e-4)={frac_32:.2e}, max={max_diff_32:.2e}"
        )

        phase_a_specs: list[
            tuple[str, Callable[[SceneCache], tuple[Tensor, Tensor]]]
        ] = [
            (
                "e102s_a004",
                lambda sc: (sc.d0, torch.zeros_like(sc.d0, dtype=torch.bool)),
            ),
            (
                "ref_orig",
                lambda sc: run_depthpro_scaled(
                    sc.d0, sc.prior, torch.full_like(sc.d0, 100.0), photo_cfg
                ),
            ),
            ("base_rel", lambda sc: snap_ablate(sc.d0, sc.prior)),
            ("no_plane", lambda sc: snap_ablate(sc.d0, sc.prior, use_plane=False)),
            ("no_coherent", lambda sc: snap_ablate(sc.d0, sc.prior, agg="argmax")),
            ("no_argmax", lambda sc: snap_ablate(sc.d0, sc.prior, agg="mean")),
            ("no_spatial", lambda sc: snap_ablate(sc.d0, sc.prior, use_spatial=False)),
            (
                "clean_own_only",
                lambda sc: snap_ablate(sc.d0, sc.prior, clean_mode="own_only"),
            ),
            (
                "clean_prior_only",
                lambda sc: snap_ablate(sc.d0, sc.prior, clean_mode="prior_only"),
            ),
            (
                "clean_binary",
                lambda sc: snap_ablate(sc.d0, sc.prior, clean_mode="binary"),
            ),
            ("no_clean", lambda sc: snap_ablate(sc.d0, sc.prior, clean_mode="none")),
            (
                "ramp_own_only",
                lambda sc: snap_ablate(sc.d0, sc.prior, ramp_mode="own_only"),
            ),
            (
                "ramp_prior_only",
                lambda sc: snap_ablate(sc.d0, sc.prior, ramp_mode="prior_only"),
            ),
            (
                "ramp_or_simple",
                lambda sc: snap_ablate(sc.d0, sc.prior, ramp_mode="or_simple"),
            ),
            ("ramp_or_03", lambda sc: snap_ablate(sc.d0, sc.prior, ramp_mode="or_03")),
            (
                "ramp_ring_only",
                lambda sc: snap_ablate(sc.d0, sc.prior, ramp_mode="ring_only"),
            ),
            ("ramp_all", lambda sc: snap_ablate(sc.d0, sc.prior, ramp_mode="all")),
            (
                "no_prior_sim",
                lambda sc: snap_ablate(sc.d0, sc.prior, use_prior_sim=False),
            ),
            ("radius_3", lambda sc: snap_ablate(sc.d0, sc.prior, radius=3)),
            ("radius_5", lambda sc: snap_ablate(sc.d0, sc.prior, radius=5)),
            ("radius_9", lambda sc: snap_ablate(sc.d0, sc.prior, radius=9)),
            ("sig_p_01", lambda sc: snap_ablate(sc.d0, sc.prior, sigma_prior=0.01)),
            ("sig_p_05", lambda sc: snap_ablate(sc.d0, sc.prior, sigma_prior=0.05)),
            ("sig_p_10", lambda sc: snap_ablate(sc.d0, sc.prior, sigma_prior=0.10)),
        ]

        results_a: dict[str, dict[str, dict[str, Any]]] = {}
        for name, fn in phase_a_specs:
            results_a[name] = run_variant(splits, fn)

        ref_orig_dv = results_a["ref_orig"]["DV dev"]["cham"]
        ref_orig_lm = results_a["ref_orig"]["LoopMap dev"]["cham"]
        assert abs(ref_orig_dv - 2.074) <= 0.002, f"ref_orig DV mismatch: {ref_orig_dv}"
        assert abs(ref_orig_lm - 1.884) <= 0.002, f"ref_orig LM mismatch: {ref_orig_lm}"

        base_dv = results_a["base_rel"]["DV dev"]["cham"]
        base_lm = results_a["base_rel"]["LoopMap dev"]["cham"]

        print("\n=== E102u Phase A: Leave-One-Out Stage-3 Ablations (vs base_rel) ===")
        print(
            f"{'variant':18s} | {'DV Cham (dlt) >10%':18s} | {'LM Cham (dlt) >10%':18s} | {'snap%  t_s':11s}"
        )
        for name, _ in phase_a_specs:
            r = results_a[name]
            print(format_row(name, r["DV dev"], r["LoopMap dev"], base_dv, base_lm))

        # Auto-select simplifications whose max(dDV, dLM) <= +0.015 vs base_rel
        def passes(vname: str) -> bool:
            r = results_a[vname]
            return (
                max(r["DV dev"]["cham"] - base_dv, r["LoopMap dev"]["cham"] - base_lm)
                <= 0.015
            )

        min_use_plane = not passes("no_plane")
        min_agg = "argmax" if passes("no_coherent") else "coherent"
        min_use_spatial = not passes("no_spatial")
        min_use_prior_sim = not passes("no_prior_sim")
        min_ramp = next(
            (
                m
                for vn, m in [
                    ("ramp_all", "all"),
                    ("ramp_own_only", "own_only"),
                    ("ramp_prior_only", "prior_only"),
                    ("ramp_or_03", "or_03"),
                    ("ramp_or_simple", "or_simple"),
                    ("ramp_ring_only", "ring_only"),
                ]
                if passes(vn)
            ),
            "3clause",
        )
        min_clean = next(
            (
                m
                for vn, m in [
                    ("no_clean", "none"),
                    ("clean_binary", "binary"),
                    ("clean_own_only", "own_only"),
                    ("clean_prior_only", "prior_only"),
                ]
                if passes(vn)
            ),
            "both",
        )
        if min_ramp == "all" and min_clean == "binary":
            min_clean = "own_only" if passes("clean_own_only") else "both"
        min_radius = next(
            (rad for vn, rad in [("radius_3", 3), ("radius_5", 5)] if passes(vn)), 7
        )

        auto_cfg = {
            "radius": min_radius,
            "use_spatial": min_use_spatial,
            "use_plane": min_use_plane,
            "agg": min_agg,
            "clean_mode": min_clean,
            "ramp_mode": min_ramp,
            "use_prior_sim": min_use_prior_sim,
            "sigma_prior": 0.025,
        }
        print(f"\nAuto-distilled config from <= +0.015 cm rule: {auto_cfg}")

        phase_b_configs: list[tuple[str, dict[str, Any], int]] = [
            (
                "min_3p_all_const",
                {
                    "radius": 5,
                    "sigma_prior": 0.025,
                    "ramp_mode": "all",
                    "clean_mode": "own_only",
                    "use_plane": False,
                    "agg": "argmax",
                    "use_spatial": False,
                },
                3,
            ),
            (
                "min_3p_all_plane",
                {
                    "radius": 5,
                    "sigma_prior": 0.025,
                    "ramp_mode": "all",
                    "clean_mode": "own_only",
                    "use_plane": True,
                    "agg": "argmax",
                    "use_spatial": False,
                },
                3,
            ),
            (
                "min_3p_bin_const",
                {
                    "radius": 5,
                    "sigma_prior": 0.025,
                    "ramp_mode": "or_simple",
                    "clean_mode": "binary",
                    "use_plane": False,
                    "agg": "argmax",
                    "use_spatial": False,
                },
                4,
            ),
            (
                "min_3p_bin_plane",
                {
                    "radius": 5,
                    "sigma_prior": 0.025,
                    "ramp_mode": "or_simple",
                    "clean_mode": "binary",
                    "use_plane": True,
                    "agg": "argmax",
                    "use_spatial": False,
                },
                4,
            ),
            (
                "min_4p_own_plane",
                {
                    "radius": 5,
                    "sigma_prior": 0.025,
                    "ramp_mode": "or_simple",
                    "clean_mode": "own_only",
                    "use_plane": True,
                    "agg": "argmax",
                    "use_spatial": False,
                },
                5,
            ),
            (
                "min_4p_r7_plane",
                {
                    "radius": 7,
                    "sigma_prior": 0.025,
                    "ramp_mode": "or_simple",
                    "clean_mode": "own_only",
                    "use_plane": True,
                    "agg": "argmax",
                    "use_spatial": False,
                },
                5,
            ),
            ("min_auto", auto_cfg, -1),
        ]

        results_b: dict[str, dict[str, dict[str, Any]]] = {}
        print("\n=== E102u Phase B: Minimal Combinations (vs base_rel) ===")
        print(
            f"{'variant':18s} | {'DV Cham (dlt) >10%':18s} | {'LM Cham (dlt) >10%':18s} | {'snap%  t_s':11s}"
        )
        for name, kw, _ in phase_b_configs:
            results_b[name] = run_variant(
                splits, lambda sc, k=kw: snap_ablate(sc.d0, sc.prior, **k)
            )
            print(
                format_row(
                    name,
                    results_b[name]["DV dev"],
                    results_b[name]["LoopMap dev"],
                    base_dv,
                    base_lm,
                )
            )

        # Select winning minimal candidate with max(dDV, dLM) <= +0.020 vs base_rel
        eligible = [
            (
                pcount,
                max(
                    results_b[n]["DV dev"]["cham"] - base_dv,
                    results_b[n]["LoopMap dev"]["cham"] - base_lm,
                ),
                n,
                kw,
            )
            for n, kw, pcount in phase_b_configs
            if max(
                results_b[n]["DV dev"]["cham"] - base_dv,
                results_b[n]["LoopMap dev"]["cham"] - base_lm,
            )
            <= 0.020
        ]
        if eligible:
            # Prefer smallest parameter count > 0, breaking ties by lowest worst-case delta
            eligible_fixed = [e for e in eligible if e[0] > 0]
            best_tuple = min(eligible_fixed or eligible, key=lambda t: (t[0], t[1]))
            best_name, best_kw = best_tuple[2], best_tuple[3]
        else:
            best_name = min(
                phase_b_configs,
                key=lambda x: max(
                    results_b[x[0]]["DV dev"]["cham"] - base_dv,
                    results_b[x[0]]["LoopMap dev"]["cham"] - base_lm,
                ),
            )[0]
            best_kw = next(kw for n, kw, _ in phase_b_configs if n == best_name)

        print(f"\nSelected minimal winner: {best_name} | cfg={best_kw}")
        print("\n=== E102u Sensitivity Sweep on Winner (sigma_prior) ===")
        for sp in (0.01, 0.025, 0.05):
            kw = {**best_kw, "sigma_prior": sp}
            rs = run_variant(splits, lambda sc, k=kw: snap_ablate(sc.d0, sc.prior, **k))
            print(
                format_row(
                    f"{best_name}_sp{sp}",
                    rs["DV dev"],
                    rs["LoopMap dev"],
                    base_dv,
                    base_lm,
                )
            )

        # Check DepthPro disk caches for hypersim (dev) and hypersim_val (val)
        dev_caches = list(Path("data/processed/hypersim").glob("*/depthpro_*.npz"))
        val_dir = Path("data/processed/hypersim_val")
        val_scenes = (
            sorted([p for p in val_dir.iterdir() if p.is_dir()])
            if val_dir.is_dir()
            else []
        )
        val_caches = list(val_dir.glob("*/depthpro_*.npz")) if val_dir.is_dir() else []
        print(
            f"\nDepthPro disk cache check: hypersim dev={len(dev_caches)} npz | "
            f"hypersim_val scenes={len(val_scenes)}, depthpro_npz={len(val_caches)}"
        )

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(buf.getvalue())
    print(f"Saved report to {REPORT_PATH}", flush=True)

    bed_sc = next(sc for sc in splits["DV dev"] if sc.name == BEDROOM)
    phase_a_plot = [
        (n, results_a[n])
        for n, _ in phase_a_specs
        if n not in ("e102s_a004", "base_rel")
    ]
    plot_summary(
        bed_sc,
        results_a["e102s_a004"]["DV dev"]["bedroom"],
        results_a["ref_orig"]["DV dev"]["bedroom"],
        best_name,
        results_b[best_name]["DV dev"]["bedroom"],
        phase_a_plot,
        base_dv,
        base_lm,
        device,
    )
    print("Saved figure e102u_boil_snap.png", flush=True)


if __name__ == "__main__":
    main()
