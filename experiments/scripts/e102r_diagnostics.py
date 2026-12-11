"""Comprehensive diagnostic metrics and visualizations for E102p/q/r (Phase 1).

Computes ground-truth camera pose errors (ATE / ARE under both eval Sim(3) and
camera-only Umeyama Sim(3)), RoMa match degree / triangulation stiffness / cross-view
depth disagreement on failure and regression views, and writes 5 summary/diagnostic
figures to both `experiments/figures/` and the active artifact directory.
"""

import contextlib
import io
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from matplotlib.colors import Normalize, TwoSlopeNorm
from scipy.spatial import cKDTree

from src.analysis.render import headlight, splat
from src.analysis.scene_eval import SceneInputs, load_inputs
from src.analysis.scene_figures import (
    DIVERGING,
    SEQUENTIAL,
    ground_truth_points,
    render_cameras,
    unit_normals,
)
from src.refinement.cameras import Cameras, covisibility, covisible_pairs, lift, sample
from src.refinement.roma_matches import cached_grid_matches
from src.refinement.schur_ba import (
    SchurBAConfig,
    group_matches,
    precision_weighted_terms,
    reproj_residuals_and_jacs,
)

RUN_P_DEV = "runs/e102p_dev-20261208-145214"
RUN_Q_DEV = "runs/e102q_dev-20261208-170718"
RUN_P_VAL = "runs/e102p_val-20261208-151929"
RUN_R_VAL = "runs/e102r_val-20261208-175819"
RUN_Q_LM_DEV = "runs/e102q_loopmap_dev-20261208-173235"
RUN_R_LM_DEV = "runs/e102r_loopmap_dev-20261208-180443"
RUN_Q_LM_VAL = "runs/e102q_loopmap_val-20261208-173424"
RUN_R_LM_VAL = "runs/e102r_loopmap_val-20261208-180633"

FIG_DIRS = (
    Path("experiments/figures"),
    Path(
        "/home/student/.gemini/antigravity/brain/d86f4bb1-7475-4316-a4ca-0fb0e84daf14"
    ),
)
OUT_REPORT = Path("runs/e102r_diagnostics.txt")
BEDROOM = "ai_006_007_cam_00"
VIEWS_PRESENTATION = (18, 0, 12, 6)


def save_figure(fig: plt.Figure, filename: str) -> None:
    """Save figure to all target directories and close it."""
    for folder in FIG_DIRS:
        folder.mkdir(parents=True, exist_ok=True)
        fig.savefig(folder / filename, dpi=120, bbox_inches="tight")
    plt.close(fig)


def umeyama_sim3(
    src: np.ndarray, dst: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    """Closed-form Umeyama Sim(3) aligning src (V, 3) -> dst (V, 3): dst ~ s*R@src + t."""
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    xs = src - mu_s
    yd = dst - mu_d
    cov = (yd.T @ xs) / len(src)
    u, d, vt = np.linalg.svd(cov)
    sign = 1.0 if np.linalg.det(u) * np.linalg.det(vt) >= 0 else -1.0
    s_mat = np.diag([1.0, 1.0, sign])
    r = u @ s_mat @ vt
    var_s = float((xs * xs).sum() / len(src))
    scale = float(np.trace(np.diag(d) @ s_mat) / max(var_s, 1e-12))
    t = mu_d - scale * (r @ mu_s)
    return scale, r, t


def pose_errors(
    rot_c2w: np.ndarray,
    centre: np.ndarray,
    align: np.ndarray,
    gt_c2w: np.ndarray,
) -> dict[str, Any]:
    """Compute eval-frame Sim(3) and camera-only Umeyama Sim(3) ATE (cm) and ARE (deg)."""
    gt_rot = gt_c2w[:, :3, :3].astype(np.float64)
    gt_cen = gt_c2w[:, :3, 3].astype(np.float64)
    rot_64 = rot_c2w.astype(np.float64)
    cen_64 = centre.astype(np.float64)

    # Eval-frame Sim(3)
    a_mat = align[:3, :3].astype(np.float64)
    t_a = align[:3, 3].astype(np.float64)
    s_a = float(np.cbrt(np.linalg.det(a_mat)))
    r_a = a_mat / s_a
    c_eval = cen_64 @ a_mat.T + t_a
    r_eval = np.einsum("ab,vbc->vac", r_a, rot_64)
    ate_eval = 100.0 * np.linalg.norm(c_eval - gt_cen, axis=-1)
    tr_eval = np.einsum("vij,vij->v", gt_rot, r_eval)
    are_eval = np.degrees(np.arccos(np.clip((tr_eval - 1.0) / 2.0, -1.0, 1.0)))

    # Camera-only Umeyama Sim(3)
    s_u, r_u, t_u = umeyama_sim3(cen_64, gt_cen)
    c_cam = s_u * (cen_64 @ r_u.T) + t_u
    r_cam = np.einsum("ab,vbc->vac", r_u, rot_64)
    ate_cam = 100.0 * np.linalg.norm(c_cam - gt_cen, axis=-1)
    tr_cam = np.einsum("vij,vij->v", gt_rot, r_cam)
    are_cam = np.degrees(np.arccos(np.clip((tr_cam - 1.0) / 2.0, -1.0, 1.0)))

    return {
        "eval_ate_cm": float(ate_eval.mean()),
        "eval_are_deg": float(are_eval.mean()),
        "cam_ate_cm": float(ate_cam.mean()),
        "cam_are_deg": float(are_cam.mean()),
        "eval_ate_pv": ate_eval,
        "eval_are_pv": are_eval,
        "cam_ate_pv": ate_cam,
        "cam_are_pv": are_cam,
        "c_eval": c_eval,
        "c_cam": c_cam,
        "gt_cen": gt_cen,
    }


def open_run(run_dir: str) -> tuple[dict, Any]:
    """Load run.yaml and results.npz (read-only)."""
    run = yaml.safe_load((Path(run_dir) / "run.yaml").read_text())
    arrays = np.load(Path(run_dir) / "results.npz")
    return run, arrays


def load_variant(
    run_obj: tuple[dict, Any],
    split: str,
    scene: str,
    vname: str,
    inputs: SceneInputs,
    tree: cKDTree,
) -> dict[str, Any]:
    """Load variant depth, cameras, aligned points, GT error map, and pose errors."""
    run, arrays = run_obj
    names = [v["name"] for v in run["config"]["variants"]]
    idx = names.index(vname)
    rec = run["splits"][split]["scenes"][scene]["variants"][vname]
    log, base = rec["log"], inputs.scene

    depth = torch.from_numpy(arrays[f"{scene}/{idx}"]).to(base.depth)
    moved = "rotation" in log
    rot = torch.tensor(log["rotation"]).to(base.depth) if moved else base.rotation
    cen = torch.tensor(log["center"]).to(base.depth) if moved else base.center
    k = torch.tensor(log["k"]).to(base.depth) if "k" in log else base.k

    cams = Cameras.from_centres(k, rot, cen)
    world = lift(depth, cams)
    align = arrays[f"{scene}/{idx}/align"]
    pts = world.double().cpu().numpy() @ align[:3, :3].T + align[:3, 3]
    dist = 100.0 * tree.query(pts.reshape(-1, 3), workers=-1)[0].reshape(pts.shape[:3])
    gt_c2w = inputs.views.cam_to_world
    pe = pose_errors(
        rot.detach().cpu().numpy(),
        cen.detach().cpu().numpy(),
        align,
        gt_c2w,
    )
    return {
        "depth": depth.detach().cpu().numpy(),
        "rot_c2w": rot.detach().cpu().numpy(),
        "centre": cen.detach().cpu().numpy(),
        "k": k.detach().cpu().numpy(),
        "cameras": cams,
        "align": align,
        "pts": pts,
        "error": dist,
        "headline": rec["headline"],
        "pose": pe,
        "valid_mask": inputs.truth.pixels,
    }


def load_cached_matches_for_scene(
    cfg_dict: dict, scene: str, inputs: SceneInputs
) -> tuple[Any, SchurBAConfig]:
    """Assert stride-2 RoMa cache hit and return GridMatches + SchurBAConfig."""
    cfg = SchurBAConfig()
    s = inputs.scene
    cams = Cameras.from_centres(s.k, s.rotation, s.center)
    pairs = covisible_pairs(covisibility(s.depth, cams, cfg.covis_depth), cfg.covis_min)
    settings = {
        k: getattr(cfg, k)
        for k in (
            "stride",
            "overlap_min",
            "cycle_px",
            "precision_min",
            "precision_max",
        )
    }
    stamp = repr((sorted(settings.items()), pairs))
    cache = (
        Path(cfg_dict["root"])
        / scene
        / f"romagrid_{cfg_dict['backbone']}_{cfg_dict['views']}.npz"
    )
    assert cache.is_file(), f"Missing cache: {cache}"
    with np.load(cache) as f:
        hit = bool(f["stamp"] == np.array(stamp))
    assert hit, f"Cache stamp mismatch for {cache}"
    matches, _ = cached_grid_matches(cache, inputs.views.images, pairs, settings)
    return matches, cfg


@torch.no_grad()
def view_match_diagnostics(
    grouped: list,
    view_idx: int,
    depth_np: np.ndarray,
    rot_c2w: np.ndarray,
    centre: np.ndarray,
    k_np: np.ndarray,
    cfg: SchurBAConfig,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Compute stride-2 per-pixel match stats for one view at the given geometry."""
    _, height, width = depth_np.shape
    sh, sw = height // cfg.stride, width // cfg.stride
    depth_t = torch.from_numpy(depth_np).float().to(device)
    d_log = depth_t.log()
    cams = Cameras.from_centres(
        torch.from_numpy(k_np).float().to(device),
        torch.from_numpy(rot_c2w).float().to(device),
        torch.from_numpy(centre).float().to(device),
    )

    deg = np.zeros((sh, sw), dtype=np.int32)
    best_prec_trace = np.full((sh, sw), -1.0, dtype=np.float32)
    dom_target = np.full((sh, sw), -1, dtype=np.int32)
    hdd_grid = np.zeros((sh, sw), dtype=np.float64)
    reproj_sum = np.zeros((sh, sw), dtype=np.float64)
    disagree_sum = np.zeros((sh, sw), dtype=np.float64)
    cnt_grid = np.zeros((sh, sw), dtype=np.int32)

    vm = grouped[view_idx]
    if len(vm.unique_src) == 0:
        return {
            "deg": deg,
            "dom_target": dom_target,
            "hdd": hdd_grid,
            "log10_hdd": np.log10(hdd_grid + 1e-6),
            "reproj_px": reproj_sum,
            "depth_disagree_pct": disagree_sum,
        }

    src_all = vm.unique_src[vm.local_idx]
    d_all = d_log[view_idx].flatten()[src_all]
    for j, (a, b) in zip(vm.target_views, vm.slices, strict=True):
        pix = src_all[a:b]
        r, j_d, _, _, _ = reproj_residuals_and_jacs(
            cams,
            view_idx,
            j,
            pix,
            d_all[a:b],
            vm.u_j[a:b],
            height,
            width,
        )
        _, wl = precision_weighted_terms(r, vm.precision[a:b], cfg.c_reproj)
        wl_jd = torch.einsum("mab,mb->ma", wl, j_d)
        hdd_m = (wl_jd * j_d).sum(-1)
        r_norm = r.norm(dim=-1)

        # Cross-view depth gap at target pixel
        rays_i_u = (pix % width).float()
        rays_i_v = (pix // width).float()
        fx_i, fy_i = cams.k[view_idx, 0, 0], cams.k[view_idx, 1, 1]
        cx_i, cy_i = cams.k[view_idx, 0, 2], cams.k[view_idx, 1, 2]
        rays_i = torch.stack(
            (
                (rays_i_u - cx_i) / fx_i,
                (rays_i_v - cy_i) / fy_i,
                torch.ones_like(rays_i_u),
            ),
            -1,
        )
        p_cam = rays_i * d_all[a:b].exp()[:, None]
        pose_i, pose_j = cams.world_to_cam[view_idx], cams.world_to_cam[j]
        r_ij = pose_j[:3, :3] @ pose_i[:3, :3].T
        t_ij = pose_j[:3, 3] - r_ij @ pose_i[:3, 3]
        p_z = (p_cam @ r_ij.T + t_ij)[:, 2].clamp_min(1e-3)
        j_views = torch.full((b - a,), j, dtype=torch.int64, device=device)
        d_j = sample(d_log, j_views, vm.u_j[a:b])
        disagree_m = 100.0 * (p_z.log() - d_j).abs()

        prec = vm.precision[a:b]
        ptrace = (prec[:, 0] + prec[:, 2]).detach().cpu().numpy()
        pix_np = pix.detach().cpu().numpy()
        gy = (pix_np // width) // cfg.stride
        gx = (pix_np % width) // cfg.stride

        np.add.at(deg, (gy, gx), 1)
        np.add.at(cnt_grid, (gy, gx), 1)
        np.add.at(hdd_grid, (gy, gx), hdd_m.detach().cpu().numpy())
        np.add.at(reproj_sum, (gy, gx), r_norm.detach().cpu().numpy())
        np.add.at(disagree_sum, (gy, gx), disagree_m.detach().cpu().numpy())

        better = ptrace > best_prec_trace[gy, gx]
        if better.any():
            best_prec_trace[gy[better], gx[better]] = ptrace[better]
            dom_target[gy[better], gx[better]] = j

    nonzero = cnt_grid > 0
    reproj_mean = np.zeros_like(reproj_sum)
    disagree_mean = np.zeros_like(disagree_sum)
    reproj_mean[nonzero] = reproj_sum[nonzero] / cnt_grid[nonzero]
    disagree_mean[nonzero] = disagree_sum[nonzero] / cnt_grid[nonzero]
    return {
        "deg": deg,
        "dom_target": dom_target,
        "hdd": hdd_grid,
        "log10_hdd": np.log10(hdd_grid + 1e-6),
        "reproj_px": reproj_mean,
        "depth_disagree_pct": disagree_mean,
    }


def upsample_s2(arr: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    """Nearest-neighbor 2x upsample from stride-2 grid to full image resolution."""
    h, w = target_hw
    return np.repeat(np.repeat(arr, 2, axis=0), 2, axis=1)[:h, :w]


def print_pose_table(
    title: str,
    scenes: list[str],
    variants_data: dict[str, dict[str, dict[str, Any]]],
) -> None:
    """Print per-scene and mean Chamfer + camera pose errors."""
    print(f"\n=== {title} ===")
    print(
        f"{'variant':18s} | {'Cham':>5s} | {'evalATE':>7s} {'evalARE':>7s} | "
        f"{'camATE':>7s} {'camARE':>7s}"
    )
    for vlabel, by_scene in variants_data.items():
        ch = [by_scene[s]["headline"]["chamfer_cm"] for s in scenes]
        ea = [by_scene[s]["pose"]["eval_ate_cm"] for s in scenes]
        er = [by_scene[s]["pose"]["eval_are_deg"] for s in scenes]
        ca = [by_scene[s]["pose"]["cam_ate_cm"] for s in scenes]
        cr = [by_scene[s]["pose"]["cam_are_deg"] for s in scenes]
        print(
            f"{vlabel:18s} | {np.mean(ch):5.2f} | {np.mean(ea):7.2f} {np.mean(er):7.3f} | "
            f"{np.mean(ca):7.2f} {np.mean(cr):7.3f}"
        )

    vlabels = list(variants_data.keys())
    print("\nPer-scene camATE (cm) / camARE (deg):")
    head = "scene      | " + " | ".join(f"{v:>15s}" for v in vlabels)
    print(head)
    for s in scenes:
        cells = " | ".join(
            f"{variants_data[v][s]['pose']['cam_ate_cm']:6.2f}/{variants_data[v][s]['pose']['cam_are_deg']:6.2f}°"
            for v in vlabels
        )
        print(f"{s[:10]:10s} | {cells}")


def plot_overview_bars(
    dv_scenes: list[str],
    dv_data: dict[str, dict[str, dict[str, Any]]],
    lm_scenes: list[str],
    lm_data: dict[str, dict[str, dict[str, Any]]],
) -> None:
    """Plot Fig 1: 2x2 dashboard of DV val and LoopMap val Chamfer & camera pose errors."""
    fig = plt.figure(figsize=(18, 10.5), layout="constrained")
    outer = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0])

    # Row 0: Chamfer bars
    dv_labels = ["Déjà View", "E102i", "schur_s2_g005"]
    lm_labels = ["LoopMap raw", "schur_s2_g050", "schur_s2_g005"]
    colors_dv = ["#7f8c8d", "#2980b9", "#e67e22"]
    colors_lm = ["#7f8c8d", "#8e44ad", "#e67e22"]

    for col_idx, (title, scenes, data, labels, colors) in enumerate(
        [
            ("Déjà View val: Chamfer (cm)", dv_scenes, dv_data, dv_labels, colors_dv),
            ("LoopMap val: Chamfer (cm)", lm_scenes, lm_data, lm_labels, colors_lm),
        ]
    ):
        ax = fig.add_subplot(outer[0, col_idx])
        names = [s[3:10] for s in scenes] + ["MEAN"]
        x = np.arange(len(names))
        w = 0.25
        for i, (lbl, col) in enumerate(zip(labels, colors, strict=True)):
            vals = [data[lbl][s]["headline"]["chamfer_cm"] for s in scenes]
            vals.append(float(np.mean(vals)))
            ax.bar(x + (i - 1) * w, vals, w, label=lbl, color=col)
            ax.text(
                x[-1] + (i - 1) * w,
                vals[-1] + 0.15,
                f"{vals[-1]:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
            )
        if col_idx == 1:
            # Cap y-axis slightly so ai_005_005 raw=28.74 doesn't squash all bars, annotate exact value
            ax.set_ylim(0, 12.0)
            raw_005 = data["LoopMap raw"]["ai_005_005_cam_00"]["headline"]["chamfer_cm"]
            idx_005 = lm_scenes.index("ai_005_005_cam_00")
            ax.text(
                idx_005 - w,
                11.6,
                f"{raw_005:.1f}↑",
                ha="center",
                va="top",
                fontsize=8,
                fontweight="bold",
                color="#333333",
                bbox={"facecolor": "white", "alpha": 0.8, "pad": 1.5},
            )
        ax.axvline(len(scenes) - 0.5, color="black", ls=":", lw=1)
        ax.set_xticks(x, names, rotation=25, ha="right", fontsize=8.5)
        ax.set_ylabel("Chamfer (cm)")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.legend(loc="upper right", fontsize=8.5)
        ax.grid(axis="y", alpha=0.3)

    # Row 1: Camera-only ATE (top sub-axis) and ARE (bottom sub-axis)
    for col_idx, (title, scenes, data, labels, colors) in enumerate(
        [
            (
                "Déjà View val: Camera Pose Error (Umeyama Sim(3))",
                dv_scenes,
                dv_data,
                dv_labels,
                colors_dv,
            ),
            (
                "LoopMap val: Camera Pose Error (Umeyama Sim(3))",
                lm_scenes,
                lm_data,
                lm_labels,
                colors_lm,
            ),
        ]
    ):
        sub = outer[1, col_idx].subgridspec(2, 1, hspace=0.18)
        ax_ate = fig.add_subplot(sub[0, 0])
        ax_are = fig.add_subplot(sub[1, 0])
        names = [s[3:10] for s in scenes] + ["MEAN"]
        x = np.arange(len(names))
        w = 0.25
        for i, (lbl, col) in enumerate(zip(labels, colors, strict=True)):
            ates = [data[lbl][s]["pose"]["cam_ate_cm"] for s in scenes]
            ates.append(float(np.mean(ates)))
            ares = [data[lbl][s]["pose"]["cam_are_deg"] for s in scenes]
            ares.append(float(np.mean(ares)))
            ax_ate.bar(x + (i - 1) * w, ates, w, label=lbl, color=col)
            ax_are.bar(x + (i - 1) * w, ares, w, label=lbl, color=col)
            ax_ate.text(
                x[-1] + (i - 1) * w,
                ates[-1] + 0.05,
                f"{ates[-1]:.2f}",
                ha="center",
                va="bottom",
                fontsize=7,
            )
            ax_are.text(
                x[-1] + (i - 1) * w,
                ares[-1] + 0.02,
                f"{ares[-1]:.2f}°",
                ha="center",
                va="bottom",
                fontsize=7,
            )
        ax_ate.axvline(len(scenes) - 0.5, color="black", ls=":", lw=1)
        ax_are.axvline(len(scenes) - 0.5, color="black", ls=":", lw=1)
        ax_ate.set_xticks(x, [])
        ax_are.set_xticks(x, names, rotation=25, ha="right", fontsize=8.5)
        ax_ate.set_ylabel("ATE (cm)")
        ax_are.set_ylabel("ARE (deg)")
        ax_ate.set_title(title, fontsize=11, fontweight="bold")
        ax_ate.grid(axis="y", alpha=0.3)
        ax_are.grid(axis="y", alpha=0.3)

    fig.suptitle(
        "E102r Overview: Geometry (Chamfer) & GT Camera Pose Error (ATE / ARE) on val",
        fontsize=13,
        fontweight="bold",
    )
    save_figure(fig, "e102r_overview_bars.png")


def plot_view0_anatomy(
    inputs: SceneInputs,
    v0_variants: dict[str, dict[str, Any]],
    diag_s1: dict[str, np.ndarray],
) -> None:
    """Plot Fig 2: 2x5 bedroom view-0 failure anatomy."""
    v = 0
    rgb = inputs.views.images[v]
    h, w = rgb.shape[:2]
    fig, axes = plt.subplots(2, 5, figsize=(21, 8.5), layout="constrained")

    def gt10(vkey: str) -> float:
        err = v0_variants[vkey]["error"][v]
        mask = v0_variants[vkey]["valid_mask"][v]
        return 100.0 * float((err[mask] > 10.0).mean())

    # Row 1: RGB + 4 error maps
    axes[0, 0].imshow(rgb)
    axes[0, 0].set_title(
        f"{BEDROOM} view 0 RGB\n(>10cm on valid GT pixels)", fontsize=9.5
    )
    for ax, vkey, title in [
        (axes[0, 1], "E102i", "E102i"),
        (axes[0, 2], "no_depth", "E102i no_depth"),
        (axes[0, 3], "schur_stage1", "schur_stage1 (poses only)"),
        (axes[0, 4], "schur_s2_g005", "schur_s2_g005"),
    ]:
        im_err = ax.imshow(
            v0_variants[vkey]["error"][v], cmap="inferno", vmin=0, vmax=10
        )
        ax.set_title(f"{title} err (cm)\nview 0 >10cm: {gt10(vkey):.2f}%", fontsize=9.5)
    fig.colorbar(
        im_err, ax=axes[0, 1:], location="right", shrink=0.85, label="GT dist (cm)"
    )

    # Row 2: Match geometry & Stage-2 shift
    deg_up = upsample_s2(diag_s1["deg"], (h, w))
    im_deg = axes[1, 0].imshow(deg_up, cmap="viridis", vmin=0, vmax=8)
    axes[1, 0].set_title("RoMa match target count deg\n(0 = unmatched)", fontsize=9.5)
    fig.colorbar(im_deg, ax=axes[1, 0], location="bottom", shrink=0.9)

    dom_only1 = np.where(diag_s1["deg"] == 1, diag_s1["dom_target"], -1)
    dom_up = upsample_s2(dom_only1, (h, w)).astype(float)
    masked_dom = np.ma.masked_where(dom_up < 0, dom_up)
    cmap_tab = plt.get_cmap("tab20").copy()
    cmap_tab.set_bad("black")
    im_dom = axes[1, 1].imshow(masked_dom, cmap=cmap_tab, vmin=0, vmax=19)
    axes[1, 1].set_title("Target view ID where deg == 1\n(black: deg!=1)", fontsize=9.5)
    fig.colorbar(
        im_dom, ax=axes[1, 1], location="bottom", shrink=0.9, label="target view"
    )

    hdd_up = upsample_s2(diag_s1["log10_hdd"], (h, w))
    im_hdd = axes[1, 2].imshow(hdd_up, cmap="magma", vmin=-1, vmax=5)
    axes[1, 2].set_title(
        "Triangulation stiffness\nlog10(h_dd) @ Stage-1 poses", fontsize=9.5
    )
    fig.colorbar(im_hdd, ax=axes[1, 2], location="bottom", shrink=0.9)

    d_s2 = np.log(v0_variants["schur_s2_g005"]["depth"][v])
    d_raw = np.log(v0_variants["Déjà View"]["depth"][v])
    delta_pct = 100.0 * (d_s2 - d_raw)
    im_del = axes[1, 3].imshow(delta_pct, cmap=DIVERGING, norm=TwoSlopeNorm(0, -10, 10))
    axes[1, 3].set_title(
        "schur_s2_g005 log-depth shift\n100*(d_s2 - d_raw) % (blue: closer)",
        fontsize=9.5,
    )
    fig.colorbar(im_del, ax=axes[1, 3], location="bottom", shrink=0.9)

    dis_up = upsample_s2(diag_s1["depth_disagree_pct"], (h, w))
    im_dis = axes[1, 4].imshow(dis_up, cmap="inferno", vmin=0, vmax=15)
    axes[1, 4].set_title(
        "Cross-view depth disagreement\nmean |log p_z - d_j| % @ Stage-1", fontsize=9.5
    )
    fig.colorbar(im_dis, ax=axes[1, 4], location="bottom", shrink=0.9)

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        "Bedroom View-0 Wall Artefact Anatomy (ai_006_007_cam_00, view 0)",
        fontsize=13,
        fontweight="bold",
    )
    save_figure(fig, "e102r_view0_anatomy.png")


def _topdown_panel(
    ax: plt.Axes,
    title: str,
    truth_pts: np.ndarray,
    pts: np.ndarray | None,
    pose_info: dict[str, Any] | None,
    error_pts: np.ndarray | None,
    lo: np.ndarray,
    hi: np.ndarray,
) -> object:
    """Draw a top-down XY slab scatter plot with camera trajectory overlay."""
    rng = np.random.default_rng(0)
    floor = np.percentile(truth_pts[:, 2], 2)
    margin = 0.05 * (hi - lo)

    def slab(p: np.ndarray) -> np.ndarray:
        h = p[:, 2] - floor
        return (h > 0.05) & (h < 1.5)

    sc = None
    if pts is None:
        keep = slab(truth_pts)
        p = truth_pts[keep]
        pick = rng.choice(len(p), min(100_000, len(p)), replace=False)
        ax.scatter(p[pick, 0], p[pick, 1], s=0.8, c=p[pick, 2], cmap="Greys", lw=0)
    else:
        assert error_pts is not None
        flat_p = pts.reshape(-1, 3)
        flat_e = error_pts.reshape(-1)
        keep = slab(flat_p) & np.isfinite(flat_p).all(-1)
        p = flat_p[keep]
        e = flat_e[keep]
        pick = rng.choice(len(p), min(100_000, len(p)), replace=False)
        sc = ax.scatter(
            p[pick, 0],
            p[pick, 1],
            s=0.8,
            c=e[pick],
            cmap=SEQUENTIAL,
            norm=Normalize(0, 30.0),
            lw=0,
        )
    if pose_info is not None:
        gt_c = pose_info["gt_cen"]
        ax.plot(
            gt_c[:, 0], gt_c[:, 1], "o-", color="#2ecc71", ms=3, lw=1.2, label="GT cams"
        )
        if pts is not None:
            pr_c = pose_info["c_eval"]
            ax.plot(
                pr_c[:, 0],
                pr_c[:, 1],
                "x--",
                color="#e74c3c",
                ms=4,
                lw=1.2,
                label="Pred cams",
            )
            ax.legend(loc="upper right", fontsize=7)
    ax.set_xlim(lo[0] - margin[0], hi[0] + margin[0])
    ax.set_ylim(lo[1] - margin[1], hi[1] + margin[1])
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=9)
    return sc


def plot_val_wins_3d(
    dv_inputs: SceneInputs,
    dv_variants: dict[str, dict[str, Any]],
    lm_inputs: SceneInputs,
    lm_variants: dict[str, dict[str, Any]],
) -> None:
    """Plot Fig 3: Big val wins on DV ai_009_009 and LoopMap ai_005_005."""
    fig, axes = plt.subplots(6, 4, figsize=(18, 22), layout="constrained")

    # Pick 2 views with largest Chamfer/mean error reduction
    dv_diff = (
        dv_variants["E102i"]["error"] - dv_variants["schur_s2_g005"]["error"]
    ).mean((1, 2))
    dv_top2 = np.argsort(dv_diff)[::-1][:2]
    for row_i, v in enumerate(dv_top2):
        axes[row_i, 0].imshow(dv_inputs.views.images[v])
        axes[row_i, 0].set_title(f"ai_009_009 view {v} RGB", fontsize=9)
        for c_i, key in enumerate(["Déjà View", "E102i", "schur_s2_g005"], start=1):
            err = dv_variants[key]["error"][v]
            im_v = axes[row_i, c_i].imshow(err, cmap="inferno", vmin=0, vmax=20)
            axes[row_i, c_i].set_title(
                f"{key} err (mean {err.mean():.1f} cm)", fontsize=9
            )

    # Row 2: Top-down 3D cloud for ai_009_009
    lo_dv, hi_dv = np.percentile(dv_inputs.truth.points[:, :2], [1, 99], axis=0)
    _topdown_panel(
        axes[2, 0],
        "ai_009_009 GT cloud + cams",
        dv_inputs.truth.points,
        None,
        dv_variants["Déjà View"]["pose"],
        None,
        lo_dv,
        hi_dv,
    )
    for c_i, key in enumerate(["Déjà View", "E102i", "schur_s2_g005"], start=1):
        ch = dv_variants[key]["headline"]["chamfer_cm"]
        ate = dv_variants[key]["pose"]["cam_ate_cm"]
        _topdown_panel(
            axes[2, c_i],
            f"{key} ({ch:.2f} cm, ATE {ate:.2f} cm)",
            dv_inputs.truth.points,
            dv_variants[key]["pts"],
            dv_variants[key]["pose"],
            dv_variants[key]["error"],
            lo_dv,
            hi_dv,
        )

    # Bottom 3 rows: LoopMap ai_005_005
    lm_diff = (
        lm_variants["LoopMap raw"]["error"] - lm_variants["schur_s2_g005"]["error"]
    ).mean((1, 2))
    lm_top2 = np.argsort(lm_diff)[::-1][:2]
    for idx_r, v in enumerate(lm_top2):
        row_i = 3 + idx_r
        axes[row_i, 0].imshow(lm_inputs.views.images[v])
        axes[row_i, 0].set_title(f"ai_005_005 view {v} RGB", fontsize=9)
        raw_e = lm_variants["LoopMap raw"]["error"][v]
        sch_e = lm_variants["schur_s2_g005"]["error"][v]
        axes[row_i, 1].imshow(raw_e, cmap="inferno", vmin=0, vmax=25)
        axes[row_i, 1].set_title(
            f"LoopMap raw (mean {raw_e.mean():.1f} cm)", fontsize=9
        )
        axes[row_i, 2].imshow(sch_e, cmap="inferno", vmin=0, vmax=25)
        axes[row_i, 2].set_title(
            f"schur_s2_g005 (mean {sch_e.mean():.1f} cm)", fontsize=9
        )
        im_df = axes[row_i, 3].imshow(
            sch_e - raw_e, cmap=DIVERGING, norm=TwoSlopeNorm(0, -25, 25)
        )
        axes[row_i, 3].set_title("err diff (blue: schur improved)", fontsize=9)

    lo_lm, hi_lm = np.percentile(lm_inputs.truth.points[:, :2], [1, 99], axis=0)
    _topdown_panel(
        axes[5, 0],
        "ai_005_005 GT cloud + cams",
        lm_inputs.truth.points,
        None,
        lm_variants["LoopMap raw"]["pose"],
        None,
        lo_lm,
        hi_lm,
    )
    for c_i, key in enumerate(
        ["LoopMap raw", "schur_s2_g050", "schur_s2_g005"], start=1
    ):
        ch = lm_variants[key]["headline"]["chamfer_cm"]
        ate = lm_variants[key]["pose"]["cam_ate_cm"]
        sc2 = _topdown_panel(
            axes[5, c_i],
            f"{key} ({ch:.2f} cm, ATE {ate:.2f} cm)",
            lm_inputs.truth.points,
            lm_variants[key]["pts"],
            lm_variants[key]["pose"],
            lm_variants[key]["error"],
            lo_lm,
            hi_lm,
        )

    for ax in axes.ravel():
        if ax not in (
            axes[2, 0],
            axes[2, 1],
            axes[2, 2],
            axes[2, 3],
            axes[5, 0],
            axes[5, 1],
            axes[5, 2],
            axes[5, 3],
        ):
            ax.set_xticks([])
            ax.set_yticks([])

    fig.colorbar(
        im_v, ax=axes[:2, 1:], location="right", shrink=0.8, label="DV error (cm, 0-20)"
    )
    fig.colorbar(
        im_df, ax=axes[3:5, 3], location="right", shrink=0.8, label="err diff (cm)"
    )
    fig.colorbar(
        sc2,
        ax=axes[5, 1:],
        location="bottom",
        shrink=0.5,
        label="top-down GT dist (cm, 0-30)",
    )
    fig.suptitle(
        "E102r Largest Val Gains: DV ai_009_009 (16.36 -> 7.98 cm) & LoopMap ai_005_005 (28.74 -> 5.49 cm)",
        fontsize=13,
        fontweight="bold",
    )
    save_figure(fig, "e102r_val_wins_3d.png")


def plot_val_regressions(
    dv_inputs: SceneInputs,
    dv_variants: dict[str, dict[str, Any]],
    dv_diags: dict[int, dict[str, np.ndarray]],
    dv_views: list[int],
    lm_inputs: SceneInputs,
    lm_variants: dict[str, dict[str, Any]],
    lm_diags: dict[int, dict[str, np.ndarray]],
    lm_views: list[int],
) -> None:
    """Plot Fig 4: 4x6 diagnostic on DV ai_044_003 and LoopMap ai_050_002 regressions."""
    fig, axes = plt.subplots(4, 6, figsize=(23, 14.5), layout="constrained")

    rows_spec = [
        (
            "ai_044_003 (DV)",
            dv_inputs,
            dv_variants["E102i"],
            dv_variants["schur_s2_g005"],
            dv_diags,
            "E102i",
            dv_views[0],
            0,
        ),
        (
            "ai_044_003 (DV)",
            dv_inputs,
            dv_variants["E102i"],
            dv_variants["schur_s2_g005"],
            dv_diags,
            "E102i",
            dv_views[1],
            1,
        ),
        (
            "ai_050_002 (LM)",
            lm_inputs,
            lm_variants["LoopMap raw"],
            lm_variants["schur_s2_g005"],
            lm_diags,
            "LM raw",
            lm_views[0],
            2,
        ),
        (
            "ai_050_002 (LM)",
            lm_inputs,
            lm_variants["LoopMap raw"],
            lm_variants["schur_s2_g005"],
            lm_diags,
            "LM raw",
            lm_views[1],
            3,
        ),
    ]
    for sname, inp, base_v, sch_v, diags, base_lbl, v, r_idx in rows_spec:
        rgb = inp.views.images[v]
        h, w = rgb.shape[:2]
        e_base = base_v["error"][v]
        e_sch = sch_v["error"][v]
        diff = e_sch - e_base
        deg_up = upsample_s2(diags[v]["deg"], (h, w))
        dis_up = upsample_s2(diags[v]["depth_disagree_pct"], (h, w))

        axes[r_idx, 0].imshow(rgb)
        axes[r_idx, 0].set_title(f"{sname} v{v} RGB", fontsize=8.5)
        im_e = axes[r_idx, 1].imshow(e_base, cmap="inferno", vmin=0, vmax=12)
        axes[r_idx, 1].set_title(
            f"{base_lbl} err ({e_base.mean():.2f} cm)", fontsize=8.5
        )
        axes[r_idx, 2].imshow(e_sch, cmap="inferno", vmin=0, vmax=12)
        axes[r_idx, 2].set_title(f"schur_s2_g005 ({e_sch.mean():.2f} cm)", fontsize=8.5)
        im_df = axes[r_idx, 3].imshow(diff, cmap=DIVERGING, norm=TwoSlopeNorm(0, -6, 6))
        axes[r_idx, 3].set_title(
            f"diff (+{diff.mean():.2f} cm; red: worse)", fontsize=8.5
        )
        im_dg = axes[r_idx, 4].imshow(deg_up, cmap="viridis", vmin=0, vmax=8)
        axes[r_idx, 4].set_title("match deg (0=unmatched)", fontsize=8.5)
        im_ds = axes[r_idx, 5].imshow(dis_up, cmap="inferno", vmin=0, vmax=15)
        axes[r_idx, 5].set_title("cross-view depth disagree %", fontsize=8.5)

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])

    fig.colorbar(
        im_e, ax=axes[:, 1:3], location="bottom", shrink=0.5, label="GT err (cm, 0-12)"
    )
    fig.colorbar(
        im_df, ax=axes[:, 3], location="bottom", shrink=0.85, label="diff (cm, -6..6)"
    )
    fig.colorbar(
        im_dg, ax=axes[:, 4], location="bottom", shrink=0.85, label="match deg"
    )
    fig.colorbar(
        im_ds, ax=axes[:, 5], location="bottom", shrink=0.85, label="disagree %"
    )
    fig.suptitle(
        "E102r Worst Regression Views: DV val ai_044_003 (3.71 -> 4.28 cm) & LoopMap val ai_050_002 (1.79 -> 2.64 cm)",
        fontsize=13,
        fontweight="bold",
    )
    save_figure(fig, "e102r_val_regressions.png")


@torch.no_grad()
def plot_bedroom_3d_render(
    inputs: SceneInputs,
    variants: dict[str, dict[str, Any]],
    device: torch.device,
) -> None:
    """Plot Fig 5: 3D splatted renders of bedroom (ai_006_007_cam_00)."""
    truth_pts = ground_truth_points(inputs)
    clouds: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = [
        (
            "Ground Truth",
            truth_pts,
            inputs.gt.depth > 0,
            inputs.views.cam_to_world[:, :3, 3],
        )
    ]
    for label in ("Déjà View", "E102i", "schur_s2_g005"):
        pts = variants[label]["pts"]
        clouds.append(
            (
                label,
                pts,
                np.isfinite(pts).all(-1),
                variants[label]["pose"]["c_eval"],
            )
        )

    cams = render_cameras(inputs, VIEWS_PRESENTATION)
    rows_spec = [
        ("dollhouse", "shaded"),
        ("view 0, pulled back", "colors"),
        ("view 0, pulled back", "shaded"),
        ("view 18, pulled back", "shaded"),
    ]
    focal = inputs.views.intrinsics[:, None, None, 0, 0]
    ceiling = np.percentile(inputs.truth.points[:, 2], 98) - 0.3

    fig, axes = plt.subplots(4, 4, figsize=(20, 15.5), layout="constrained")
    for col_i, (label, p, valid, centres) in enumerate(clouds):
        radii = 0.5 * np.linalg.norm(p - centres[:, None, None, :], axis=-1) / focal
        normals = unit_normals(p)

        def to_gpu(a: np.ndarray, keep: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(np.ascontiguousarray(a[keep])).float().to(device)

        for row_i, (view_key, mode) in enumerate(rows_spec):
            cam, eye = cams[view_key]
            keep = valid & ((p[..., 2] < ceiling) | (view_key != "dollhouse"))
            xyz = to_gpu(p, keep)
            if mode == "colors":
                col = to_gpu(inputs.views.images / 255.0, keep)
            else:
                col = headlight(to_gpu(normals, keep), xyz, eye)
            img = splat(xyz, col, to_gpu(radii, keep), cam)
            axes[row_i, col_i].imshow(img)
            axes[row_i, col_i].set_title(f"{label}: {view_key} ({mode})", fontsize=8.5)
            axes[row_i, col_i].set_xticks([])
            axes[row_i, col_i].set_yticks([])

    fig.suptitle(
        "Bedroom 3D Splatted Renders (ai_006_007_cam_00): Wall Blister & Cloud Geometry",
        fontsize=13,
        fontweight="bold",
    )
    save_figure(fig, "e102r_bedroom_3d_render.png")


def run_diagnostics() -> None:
    """Execute full E102r diagnostics and save figures + report."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    r_p_dev = open_run(RUN_P_DEV)
    r_q_dev = open_run(RUN_Q_DEV)
    r_p_val = open_run(RUN_P_VAL)
    r_r_val = open_run(RUN_R_VAL)
    r_q_lm_dev = open_run(RUN_Q_LM_DEV)
    r_r_lm_dev = open_run(RUN_R_LM_DEV)
    r_q_lm_val = open_run(RUN_Q_LM_VAL)
    r_r_lm_val = open_run(RUN_R_LM_VAL)

    # 1. DV dev (3 scenes) + bedroom anatomy data
    dv_dev_scenes = list(r_p_dev[0]["splits"]["dev"]["scenes"].keys())
    dv_dev_data: dict[str, dict[str, Any]] = {
        k: {}
        for k in (
            "Déjà View",
            "E102i",
            "no_prior",
            "no_depth",
            "schur_stage1",
            "schur_s2_g005",
            "schur_s2_g050",
        )
    }
    bedroom_inputs: SceneInputs | None = None
    bedroom_tree: cKDTree | None = None
    for s in dv_dev_scenes:
        inp = load_inputs(r_p_dev[0]["config"], s, device)
        tree = cKDTree(inp.truth.points)
        if s == BEDROOM:
            bedroom_inputs, bedroom_tree = inp, tree
        dv_dev_data["Déjà View"][s] = load_variant(
            r_p_dev, "dev", s, "Déjà View (all pixels)", inp, tree
        )
        dv_dev_data["E102i"][s] = load_variant(
            r_p_dev, "dev", s, "E102i (baseline)", inp, tree
        )
        dv_dev_data["no_prior"][s] = load_variant(
            r_p_dev, "dev", s, "no_prior", inp, tree
        )
        dv_dev_data["no_depth"][s] = load_variant(
            r_p_dev, "dev", s, "no_depth", inp, tree
        )
        dv_dev_data["schur_stage1"][s] = load_variant(
            r_q_dev, "dev", s, "schur_stage1", inp, tree
        )
        dv_dev_data["schur_s2_g005"][s] = load_variant(
            r_q_dev, "dev", s, "schur_s2_g005", inp, tree
        )
        dv_dev_data["schur_s2_g050"][s] = load_variant(
            r_q_dev, "dev", s, "schur_s2_g050", inp, tree
        )
    print_pose_table("DV dev (3 scenes)", dv_dev_scenes, dv_dev_data)

    # Bedroom per-view >10 cm % and view-0 anatomy stats
    assert bedroom_inputs is not None and bedroom_tree is not None
    print("\n=== Bedroom (ai_006_007) per-view >10 cm % (views 18, 0, 12, 6) ===")
    for vlabel, by_s in dv_dev_data.items():
        vd = by_s[BEDROOM]
        shares = [
            100.0 * float((vd["error"][v][vd["valid_mask"][v]] > 10.0).mean())
            for v in VIEWS_PRESENTATION
        ]
        print(
            f"{vlabel:16s} | "
            + " | ".join(
                f"v{v}:{sh:5.2f}%"
                for v, sh in zip(VIEWS_PRESENTATION, shares, strict=True)
            )
        )

    print("\n=== Bedroom view-0 per-view pose errors (camATE cm / camARE deg) ===")
    for vlabel in ("Déjà View", "E102i", "no_depth", "schur_stage1", "schur_s2_g005"):
        pe = dv_dev_data[vlabel][BEDROOM]["pose"]
        print(
            f"{vlabel:16s} | view 0: {pe['cam_ate_pv'][0]:5.2f} cm / {pe['cam_are_pv'][0]:5.2f}° "
            f"| mean: {pe['cam_ate_cm']:5.2f} cm / {pe['cam_are_deg']:5.2f}°"
        )

    bm_matches, bm_cfg = load_cached_matches_for_scene(
        r_q_dev[0]["config"], BEDROOM, bedroom_inputs
    )
    bm_grouped = group_matches(bm_matches, len(bedroom_inputs.views.images), device)
    s1_bed = dv_dev_data["schur_stage1"][BEDROOM]
    s2_bed = dv_dev_data["schur_s2_g005"][BEDROOM]
    diag_bed_s1 = view_match_diagnostics(
        bm_grouped,
        0,
        s1_bed["depth"],
        s1_bed["rot_c2w"],
        s1_bed["centre"],
        s1_bed["k"],
        bm_cfg,
        device,
    )
    diag_bed_s2 = view_match_diagnostics(
        bm_grouped,
        0,
        s2_bed["depth"],
        s2_bed["rot_c2w"],
        s2_bed["centre"],
        s2_bed["k"],
        bm_cfg,
        device,
    )

    h, w = bedroom_inputs.views.images[0].shape[:2]
    v0_err_s2 = s2_bed["error"][0]
    v0_mask = s2_bed["valid_mask"][0]
    deg_full = upsample_s2(diag_bed_s1["deg"], (h, w))
    dom_full = upsample_s2(diag_bed_s1["dom_target"], (h, w))
    hdd_full = upsample_s2(diag_bed_s1["hdd"], (h, w))
    dis_s1_full = upsample_s2(diag_bed_s1["depth_disagree_pct"], (h, w))
    dis_s2_full = upsample_s2(diag_bed_s2["depth_disagree_pct"], (h, w))
    delta_full = 100.0 * (np.log(s2_bed["depth"][0]) - np.log(s1_bed["depth"][0]))

    bad = v0_mask & (v0_err_s2 > 10.0)
    good = v0_mask & (v0_err_s2 <= 10.0)
    print("\n=== Bedroom view-0 pixels with schur_s2_g005 > 10 cm vs <= 10 cm ===")
    for name, m in [
        (f"bad >10cm (n={int(bad.sum())})", bad),
        (f"good <=10cm (n={int(good.sum())})", good),
    ]:
        d_m = deg_full[m]
        share0 = 100.0 * float((d_m == 0).mean())
        share1 = 100.0 * float((d_m == 1).mean())
        targets_deg1 = dom_full[m & (deg_full == 1)]
        vals_t, cnts_t = np.unique(targets_deg1, return_counts=True)
        order = np.argsort(cnts_t)[::-1][:5]
        top_t = ", ".join(f"v{int(vals_t[k])}:{cnts_t[k]}" for k in order)
        print(
            f"{name:24s} | deg mean/med {d_m.mean():.2f}/{np.median(d_m):.1f} | "
            f"deg==0: {share0:5.1f}% | deg==1: {share1:5.1f}% (top: {top_t}) | "
            f"med h_dd: {np.median(hdd_full[m]):.2f} | "
            f"med disagree S1/S2: {np.median(dis_s1_full[m]):.2f}% / {np.median(dis_s2_full[m]):.2f}% | "
            f"med delta: {np.median(delta_full[m]):+.2f}%"
        )

    bed_v0_variants = {
        k: dv_dev_data[k][BEDROOM]
        for k in ("Déjà View", "E102i", "no_depth", "schur_stage1", "schur_s2_g005")
    }
    plot_view0_anatomy(bedroom_inputs, bed_v0_variants, diag_bed_s1)
    plot_bedroom_3d_render(bedroom_inputs, bed_v0_variants, device)

    # 2. DV val (11 scenes) + win/regression scenes
    dv_val_scenes = list(r_r_val[0]["splits"]["val"]["scenes"].keys())
    dv_val_data: dict[str, dict[str, Any]] = {
        k: {} for k in ("Déjà View", "E102i", "schur_s2_g005")
    }
    dv_009_inp: SceneInputs | None = None
    dv_044_inp: SceneInputs | None = None
    for s in dv_val_scenes:
        inp = load_inputs(r_r_val[0]["config"], s, device)
        tree = cKDTree(inp.truth.points)
        if s == "ai_009_009_cam_00":
            dv_009_inp = inp
        if s == "ai_044_003_cam_01":
            dv_044_inp = inp
        dv_val_data["Déjà View"][s] = load_variant(
            r_r_val, "val", s, "Déjà View (all pixels)", inp, tree
        )
        dv_val_data["E102i"][s] = load_variant(
            r_p_val, "val", s, "E102i (baseline)", inp, tree
        )
        dv_val_data["schur_s2_g005"][s] = load_variant(
            r_r_val, "val", s, "schur_s2_g005", inp, tree
        )
    print_pose_table("DV val (11 scenes)", dv_val_scenes, dv_val_data)

    # 3. LoopMap dev (3 scenes)
    lm_dev_scenes = list(r_r_lm_dev[0]["splits"]["dev"]["scenes"].keys())
    lm_dev_data: dict[str, dict[str, Any]] = {
        k: {} for k in ("LoopMap raw", "schur_s2_g050", "schur_s2_g005")
    }
    for s in lm_dev_scenes:
        inp = load_inputs(r_r_lm_dev[0]["config"], s, device)
        tree = cKDTree(inp.truth.points)
        lm_dev_data["LoopMap raw"][s] = load_variant(
            r_r_lm_dev, "dev", s, "LoopMap (all pixels)", inp, tree
        )
        lm_dev_data["schur_s2_g050"][s] = load_variant(
            r_q_lm_dev, "dev", s, "schur_s2_g050", inp, tree
        )
        lm_dev_data["schur_s2_g005"][s] = load_variant(
            r_r_lm_dev, "dev", s, "schur_s2_g005", inp, tree
        )
    print_pose_table("LoopMap dev (3 scenes)", lm_dev_scenes, lm_dev_data)

    # 4. LoopMap val (11 scenes)
    lm_val_scenes = list(r_r_lm_val[0]["splits"]["val"]["scenes"].keys())
    lm_val_data: dict[str, dict[str, Any]] = {
        k: {} for k in ("LoopMap raw", "schur_s2_g050", "schur_s2_g005")
    }
    lm_005_inp: SceneInputs | None = None
    lm_050_inp: SceneInputs | None = None
    for s in lm_val_scenes:
        inp = load_inputs(r_r_lm_val[0]["config"], s, device)
        tree = cKDTree(inp.truth.points)
        if s == "ai_005_005_cam_00":
            lm_005_inp = inp
        if s == "ai_050_002_cam_00":
            lm_050_inp = inp
        lm_val_data["LoopMap raw"][s] = load_variant(
            r_r_lm_val, "val", s, "LoopMap (all pixels)", inp, tree
        )
        lm_val_data["schur_s2_g050"][s] = load_variant(
            r_q_lm_val, "val", s, "schur_s2_g050", inp, tree
        )
        lm_val_data["schur_s2_g005"][s] = load_variant(
            r_r_lm_val, "val", s, "schur_s2_g005", inp, tree
        )
    print_pose_table("LoopMap val (11 scenes)", lm_val_scenes, lm_val_data)

    # Render Fig 1: Overview dashboard
    plot_overview_bars(dv_val_scenes, dv_val_data, lm_val_scenes, lm_val_data)

    # Render Fig 3: Big wins showcase
    assert dv_009_inp is not None and lm_005_inp is not None
    plot_val_wins_3d(
        dv_009_inp,
        {
            k: dv_val_data[k]["ai_009_009_cam_00"]
            for k in ("Déjà View", "E102i", "schur_s2_g005")
        },
        lm_005_inp,
        {
            k: lm_val_data[k]["ai_005_005_cam_00"]
            for k in ("LoopMap raw", "schur_s2_g050", "schur_s2_g005")
        },
    )

    # Regression diagnosis: DV ai_044_003 & LoopMap ai_050_002
    assert dv_044_inp is not None and lm_050_inp is not None
    dv_044_e102i = dv_val_data["E102i"]["ai_044_003_cam_01"]
    dv_044_schur = dv_val_data["schur_s2_g005"]["ai_044_003_cam_01"]
    dv_044_reg = (dv_044_schur["error"] - dv_044_e102i["error"]).mean((1, 2))
    dv_044_top2 = np.argsort(dv_044_reg)[::-1][:2].tolist()
    m_044, cfg_044 = load_cached_matches_for_scene(
        r_r_val[0]["config"], "ai_044_003_cam_01", dv_044_inp
    )
    g_044 = group_matches(m_044, len(dv_044_inp.views.images), device)
    diags_044 = {
        v: view_match_diagnostics(
            g_044,
            v,
            dv_044_schur["depth"],
            dv_044_schur["rot_c2w"],
            dv_044_schur["centre"],
            dv_044_schur["k"],
            cfg_044,
            device,
        )
        for v in dv_044_top2
    }

    lm_050_raw = lm_val_data["LoopMap raw"]["ai_050_002_cam_00"]
    lm_050_schur = lm_val_data["schur_s2_g005"]["ai_050_002_cam_00"]
    lm_050_reg = (lm_050_schur["error"] - lm_050_raw["error"]).mean((1, 2))
    lm_050_top2 = np.argsort(lm_050_reg)[::-1][:2].tolist()
    m_050, cfg_050 = load_cached_matches_for_scene(
        r_r_lm_val[0]["config"], "ai_050_002_cam_00", lm_050_inp
    )
    g_050 = group_matches(m_050, len(lm_050_inp.views.images), device)
    diags_050 = {
        v: view_match_diagnostics(
            g_050,
            v,
            lm_050_schur["depth"],
            lm_050_schur["rot_c2w"],
            lm_050_schur["centre"],
            lm_050_schur["k"],
            cfg_050,
            device,
        )
        for v in lm_050_top2
    }

    print("\n=== Worst Regression Views Pose & Error Breakdown ===")
    for label, sdata_a, sdata_b, top2 in [
        (
            "ai_044_003 (DV: E102i vs schur_s2_g005)",
            dv_044_e102i,
            dv_044_schur,
            dv_044_top2,
        ),
        (
            "ai_050_002 (LM: raw vs schur_s2_g005)",
            lm_050_raw,
            lm_050_schur,
            lm_050_top2,
        ),
    ]:
        print(
            f"{label} | camATE {sdata_a['pose']['cam_ate_cm']:.2f}->{sdata_b['pose']['cam_ate_cm']:.2f} cm | "
            f"camARE {sdata_a['pose']['cam_are_deg']:.2f}->{sdata_b['pose']['cam_are_deg']:.2f}° | "
            f"worst views {top2}"
        )
        for v in top2:
            print(
                f"  view {v}: err {sdata_a['error'][v].mean():.2f}->{sdata_b['error'][v].mean():.2f} cm | "
                f"camATE {sdata_a['pose']['cam_ate_pv'][v]:.2f}->{sdata_b['pose']['cam_ate_pv'][v]:.2f} cm | "
                f"camARE {sdata_a['pose']['cam_are_pv'][v]:.2f}->{sdata_b['pose']['cam_are_pv'][v]:.2f}°"
            )

    plot_val_regressions(
        dv_044_inp,
        {k: dv_val_data[k]["ai_044_003_cam_01"] for k in ("E102i", "schur_s2_g005")},
        diags_044,
        dv_044_top2,
        lm_050_inp,
        {
            k: lm_val_data[k]["ai_050_002_cam_00"]
            for k in ("LoopMap raw", "schur_s2_g005")
        },
        diags_050,
        lm_050_top2,
    )
    print("\nWrote all 5 figures to experiments/figures/ and artifact directory.")


def main() -> None:
    """Run diagnostics, printing to stdout and saving to `runs/e102r_diagnostics.txt`."""
    import sys  # noqa: PLC0415

    buf = io.StringIO()
    orig_stdout = sys.stdout

    class _Multi:
        def write(self, s: str) -> int:
            orig_stdout.write(s)
            orig_stdout.flush()
            return buf.write(s)

        def flush(self) -> None:
            orig_stdout.flush()

    with contextlib.redirect_stdout(_Multi()):
        run_diagnostics()
    OUT_REPORT.write_text(buf.getvalue())
    print(f"Saved diagnostic report to {OUT_REPORT}", flush=True)


if __name__ == "__main__":
    main()
