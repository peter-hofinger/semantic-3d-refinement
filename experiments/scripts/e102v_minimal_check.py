"""E102v: Validate 2/3-param argmin Stage-3 snap & 0-param Stage 1->2 warm-start (dev)."""

import contextlib
import dataclasses
import io
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor

from experiments.scripts.e102r_diagnostics import BEDROOM, open_run, save_figure
from experiments.scripts.e102t_snap_dev import RUN_S_DV, RUN_S_LM
from experiments.scripts.e102u_boil_snap import (
    SceneCache,
    eval_cached,
    load_split,
    run_variant,
)
from src.analysis.render import splat
from src.analysis.scene_eval import schur_scene
from src.analysis.scene_figures import ground_truth_points, render_cameras
from src.refinement.cameras import Cameras
from src.refinement.schur_ba import (
    BEHIND_MAX,
    REL_TOL,
    SchurBAConfig,
    ViewMatches,
    _cg_solve,
    _stage2_data_terms,
    laplacian_diag,
    laplacian_mv,
    schur_pose_ba,
    smooth_energy,
)

REPORT_PATH = Path("runs/e102v_minimal_check.txt")
BASE_DV, BASE_LM = 2.053, 1.996


@torch.no_grad()
def snap_minimal(
    depth: Tensor,
    prior: Tensor,
    *,
    radius: int = 7,
    tau_own: float = 0.03,
    tau_prior: float = 0.03,
    max_prior_gap: float | None = None,
) -> tuple[Tensor, Tensor]:
    """Bare-truth scale-invariant edge snapper: argmin |log p_q - log p_p| over clean planes."""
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
    ramp = (own > tau_own) | (rng_p > tau_prior)
    clean = (~ramp).float()

    rho_map = 1.0 / depth.clamp_min(eps)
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

    out = depth.clone()
    for v in range(n):
        if not ramp[v].any():
            continue
        cl_w = (
            F.unfold(F.pad(clean[v : v + 1, None], pad, mode="replicate"), size)[0]
            > 0.5
        )
        centre = log_p[v : v + 1, None]
        around = F.unfold(F.pad(centre, pad, mode="replicate"), size)[0]
        gap = (around - centre.view(1, -1)).abs()

        p = F.unfold(F.pad(planes[v : v + 1], pad, mode="replicate"), size).view(
            3, size * size, h * w
        )
        rho = p[2] - p[0] * du.reshape(-1, 1) - p[1] * dv.reshape(-1, 1)
        valid = (
            cl_w
            & torch.isfinite(rho)
            & (rho >= p[2].min(0).values)
            & (rho <= p[2].max(0).values)
        )
        if max_prior_gap is not None:
            valid = valid & (gap < max_prior_gap)

        cost = torch.where(valid, gap, torch.full_like(gap, torch.inf))
        best_gap, best_idx = cost.min(0)
        best_rho = torch.gather(rho, 0, best_idx[None])[0]
        snapped = (1.0 / best_rho.clamp_min(eps)).view(h, w)
        out[v] = torch.where(
            torch.isfinite(best_gap).view(h, w) & ramp[v], snapped, depth[v]
        )

    mask = (out / depth - 1.0).abs() > 1e-5
    return out, mask


@torch.no_grad()
def dense_depth_gn_init(
    cameras: Cameras,
    d0: Tensor,
    images: Tensor,
    grouped: list[ViewMatches],
    cfg: SchurBAConfig,
    init_mode: str,
    depths_s1: list[Tensor],
) -> tuple[Tensor, dict[str, Any]]:
    """Mirror `schur_ba.dense_depth_gn` with selectable Stage-1 -> Stage-2 init."""
    views, height, width = d0.shape
    if not cfg.use_smooth:
        weight_x = d0.new_zeros(views, height, width - 1, dtype=torch.float64)
        weight_y = d0.new_zeros(views, height - 1, width, dtype=torch.float64)
    else:
        inv_s2 = 1.0 / (cfg.sigma_smooth**2)
        if not cfg.use_edge_weight:
            weight_x = d0.new_full(
                (views, height, width - 1), inv_s2, dtype=torch.float64
            )
            weight_y = d0.new_full(
                (views, height - 1, width), inv_s2, dtype=torch.float64
            )
        else:
            twice = 2.0 * cfg.sigma_image**2
            across = ((images[:, :, 1:] - images[:, :, :-1]) ** 2).sum(-1)
            down = ((images[:, 1:] - images[:, :-1]) ** 2).sum(-1)
            weight_x = (torch.exp(-across / twice) * inv_s2).double()
            weight_y = (torch.exp(-down / twice) * inv_s2).double()
    lap_diag = laplacian_diag(weight_x, weight_y)

    delta = torch.zeros_like(d0)
    if init_mode in ("warm_scatter", "warm_harmonic"):
        delta_s1 = torch.zeros_like(d0)
        mask = torch.zeros_like(d0, dtype=torch.float64)
        for i, (vm, ds1) in enumerate(zip(grouped, depths_s1, strict=True)):
            if len(vm.unique_src) == 0:
                continue
            diff = (ds1 - d0[i].reshape(-1)[vm.unique_src]).clamp(
                -cfg.delta_max, cfg.delta_max
            )
            delta_s1[i].reshape(-1)[vm.unique_src] = diff
            mask[i].reshape(-1)[vm.unique_src] = 1.0
        if init_mode == "warm_scatter":
            delta = delta_s1
        else:
            delta = (
                _cg_solve(
                    mask * 1e6,
                    weight_x,
                    weight_y,
                    lap_diag,
                    mask * 1e6 * delta_s1.double(),
                    cfg.cg_iters,
                    cfg.cg_tol,
                )
                .to(d0.dtype)
                .clamp(-cfg.delta_max, cfg.delta_max)
            )
    elif init_mode != "cold_zero":
        message = f"Unknown init_mode: {init_mode}"
        raise ValueError(message)

    data_cost, _, g_data, h_data = _stage2_data_terms(
        cameras, d0, delta, grouped, cfg, need_grad=True
    )
    cost = data_cost + float(smooth_energy(delta, weight_x, weight_y))
    cost_start = cost
    accepted = 0

    for _ in range(cfg.gn_iters):
        grad = g_data + laplacian_mv(delta.double(), weight_x, weight_y)
        step = _cg_solve(
            h_data, weight_x, weight_y, lap_diag, -grad, cfg.cg_iters, cfg.cg_tol
        )
        step = step.to(delta.dtype).clamp(-cfg.step_max, cfg.step_max)
        improved = False
        for alpha in (1.0, 0.5, 0.25, 0.125):
            trial = (delta + alpha * step).clamp(-cfg.delta_max, cfg.delta_max)
            d_cost, behind, _, _ = _stage2_data_terms(
                cameras, d0, trial, grouped, cfg, need_grad=False
            )
            new_cost = d_cost + float(smooth_energy(trial, weight_x, weight_y))
            if np.isfinite(new_cost) and behind <= BEHIND_MAX and new_cost < cost:
                rel_drop = (cost - new_cost) / max(abs(cost), 1e-12)
                delta, cost = trial, new_cost
                accepted += 1
                improved = True
                if rel_drop < REL_TOL:
                    return (d0 + delta).exp(), {
                        "stage2_accepted": accepted,
                        "stage2_cost_start": cost_start,
                        "stage2_cost_end": cost,
                    }
                break
        if not improved:
            break
        _, _, g_data, h_data = _stage2_data_terms(
            cameras, d0, delta, grouped, cfg, need_grad=True
        )

    return (d0 + delta).exp(), {
        "stage2_accepted": accepted,
        "stage2_cost_start": cost_start,
        "stage2_cost_end": cost,
    }


def bed_v0_gt10(sc: SceneCache, pts: np.ndarray) -> float:
    """Percentage of bedroom view-0 GT pixels with >10 cm alignment error."""
    mask0 = sc.inp.truth.pixels[0]
    err0 = 100.0 * sc.gt_tree.query(pts[0][mask0], workers=-1)[0]
    return 100.0 * float((err0 > 10.0).mean())


def plot_bedroom_v(
    bed_sc: SceneCache,
    panels: list[tuple[str, np.ndarray, np.ndarray]],
    device: torch.device,
) -> None:
    """Render 1x4 bedroom view 0 pulled-back (colors) comparison."""
    truth_pts = ground_truth_points(bed_sc.inp)
    clouds = [
        (
            "Ground Truth",
            truth_pts,
            bed_sc.inp.gt.depth > 0,
            bed_sc.inp.views.cam_to_world[:, :3, 3],
        ),
        *[(lbl, p, np.isfinite(p).all(-1), c) for lbl, p, c in panels],
    ]
    cam, _ = render_cameras(bed_sc.inp, (18, 0))["view 0, pulled back"]
    focal = bed_sc.inp.views.intrinsics[:, None, None, 0, 0]
    cols_rgb = bed_sc.inp.views.images / 255.0

    fig, axes = plt.subplots(1, 4, figsize=(19.5, 5.2), layout="constrained")
    for ax, (title, p, valid, cen) in zip(axes, clouds, strict=True):
        radii = 0.5 * np.linalg.norm(p - cen[:, None, None, :], axis=-1) / focal
        xyz = torch.from_numpy(np.ascontiguousarray(p[valid])).float().to(device)
        col = torch.from_numpy(np.ascontiguousarray(cols_rgb[valid])).float().to(device)
        rad = torch.from_numpy(np.ascontiguousarray(radii[valid])).float().to(device)
        ax.imshow(splat(xyz, col, rad, cam))
        ax.set_title(title, fontsize=9.5)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        "E102v: Bare-Truth Stage-3 Argmin Snap + Stage 1->2 Warm-Start (Bedroom v0 pulled back)",
        fontsize=12.0,
        fontweight="bold",
    )
    save_figure(fig, "e102v_minimal_bedroom.png")


def main() -> None:
    """Run E102v Part 1 (2/3-param argmin snap) and Part 2 (Stage 1->2 warm-start)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = {
        "DV dev": load_split(RUN_S_DV, device),
        "LoopMap dev": load_split(RUN_S_LM, device),
    }

    sc0 = splits["DV dev"][0]
    o64_a, _ = snap_minimal(sc0.d0[:1].double(), sc0.prior[:1].double())
    o64_b, _ = snap_minimal(sc0.d0[:1].double() * 8.0, sc0.prior[:1].double() * 0.25)
    diff64 = float((o64_b / 8.0 - o64_a).abs().max().item())
    assert diff64 < 1e-12, f"Float64 scale invariance failed: {diff64}"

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
        print(f"Scale-invariance float64 (8x, 0.25x): max_abs_diff = {diff64:.2e}")

        p1_specs: list[tuple[str, dict[str, Any] | None]] = [
            ("e102s_a004", None),
            ("min2p_r7_t03", {"radius": 7, "tau_own": 0.03, "tau_prior": 0.03}),
            ("min2p_r7_t04", {"radius": 7, "tau_own": 0.04, "tau_prior": 0.04}),
            ("min2p_r7_t05", {"radius": 7, "tau_own": 0.05, "tau_prior": 0.05}),
            ("min2p_r5_t03", {"radius": 5, "tau_own": 0.03, "tau_prior": 0.03}),
            ("min3p_r7_03_08", {"radius": 7, "tau_own": 0.03, "tau_prior": 0.08}),
            ("min3p_r5_03_08", {"radius": 5, "tau_own": 0.03, "tau_prior": 0.08}),
            (
                "min3p_r7_03_08_g05",
                {"radius": 7, "tau_own": 0.03, "tau_prior": 0.08, "max_prior_gap": 0.5},
            ),
        ]
        res1: dict[str, dict[str, dict[str, Any]]] = {}
        print(
            "\n=== E102v Part 1: 2/3-Param Argmin Stage-3 Snap (vs E102u base_rel 2.053/1.996) ==="
        )
        print(
            f"{'variant':19s} | {'DV Cham (dlt) >10%':18s} | {'LM Cham (dlt) >10%':18s} | "
            f"{'snap%  t_s':11s} | DV scenes | LM scenes"
        )
        for name, kw in p1_specs:
            r = run_variant(
                splits,
                (lambda sc: (sc.d0, torch.zeros_like(sc.d0, dtype=torch.bool)))
                if kw is None
                else (lambda sc, k=kw: snap_minimal(sc.d0, sc.prior, **k)),
            )
            res1[name] = r
            dv, lm = r["DV dev"], r["LoopMap dev"]
            dv_sc = "/".join(f"{row['chamfer_cm']:.2f}" for row in dv["rows"])
            lm_sc = "/".join(f"{row['chamfer_cm']:.2f}" for row in lm["rows"])
            print(
                f"{name:19s} | {dv['cham']:5.3f} ({dv['cham'] - BASE_DV:+6.3f}) {dv['gt10']:5.2f} | "
                f"{lm['cham']:5.3f} ({lm['cham'] - BASE_LM:+6.3f}) {lm['gt10']:5.2f} | "
                f"{dv['snap']:5.2f}% {dv['t_s']:4.2f}s | {dv_sc} | {lm_sc}"
            )

        snappers = [(n, kw) for n, kw in p1_specs if kw is not None]
        best_any = min(
            snappers,
            key=lambda x: max(
                res1[x[0]]["DV dev"]["cham"] - BASE_DV,
                res1[x[0]]["LoopMap dev"]["cham"] - BASE_LM,
            ),
        )
        best_worst = max(
            res1[best_any[0]]["DV dev"]["cham"] - BASE_DV,
            res1[best_any[0]]["LoopMap dev"]["cham"] - BASE_LM,
        )
        t03_worst = max(
            res1["min2p_r7_t03"]["DV dev"]["cham"] - BASE_DV,
            res1["min2p_r7_t03"]["LoopMap dev"]["cham"] - BASE_LM,
        )
        if t03_worst - best_worst <= 0.01:
            best_snap_name, best_snap_kw = "min2p_r7_t03", dict(snappers[0][1])
        else:
            best_snap_name, best_snap_kw = best_any[0], dict(best_any[1])
        print(f"\nSelected Stage-3 minimal snapper: {best_snap_name} -> {best_snap_kw}")

        # Part 2: 0-param Stage 1 -> Stage 2 warm-start on DV dev & LoopMap dev
        modes = ["cold_zero", "warm_scatter", "warm_harmonic"]
        variants_p2 = [f"{m}{s}" for m in modes for s in ("", f"+{best_snap_name}")]
        p2_data: dict[str, dict[str, list[dict[str, Any]]]] = {
            v: {"DV dev": [], "LoopMap dev": []} for v in variants_p2
        }
        bed_panels: dict[str, tuple[str, np.ndarray, np.ndarray]] = {}

        for label, run_dir in [("DV dev", RUN_S_DV), ("LoopMap dev", RUN_S_LM)]:
            run, _ = open_run(run_dir)
            var_cfg = next(
                v for v in run["config"]["variants"] if v["name"] == "e102s_a004"
            )
            overrides = var_cfg.get("schur_ba", {})
            for sc_idx, sc in enumerate(splits[label]):
                t_ss = time.perf_counter()
                ss = schur_scene(run["config"], sc.name, sc.inp)
                wall_ss = time.perf_counter() - t_ss
                assert ss is not None and wall_ss < 10.0, (
                    f"RoMa cache miss on {sc.name}: wall={wall_ss:.1f}s"
                )
                cfg = dataclasses.replace(ss.cfg, **overrides)
                grouped = ss._grouped(cfg.max_neighbors)  # noqa: SLF001 - the check drives the scene's own grouping
                cams1, depths_s1, _ = schur_pose_ba(ss.cameras, ss.d0, grouped, cfg)

                # Update cached SceneCache cams for Stage-1 camera alignment
                sc_s1 = SceneCache(sc.name, sc.inp, cams1, sc.d0, sc.prior, sc.gt_tree)
                for mode in modes:
                    t0 = time.perf_counter()
                    d_s2, log2 = dense_depth_gn_init(
                        cams1, ss.d0, ss.images, grouped, cfg, mode, depths_s1
                    )
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    s2_t = time.perf_counter() - t0
                    m_raw, pts_raw, cen_raw, _ = eval_cached(d_s2, sc_s1)
                    if mode == "cold_zero":
                        saved_ch = res1["e102s_a004"][label]["rows"][sc_idx][
                            "chamfer_cm"
                        ]
                        assert abs(m_raw["chamfer_cm"] - saved_ch) <= 0.01, (
                            f"cold_zero mismatch {sc.name}: {m_raw['chamfer_cm']} vs {saved_ch}"
                        )
                    v0_g10 = (
                        bed_v0_gt10(sc_s1, pts_raw)
                        if (label == "DV dev" and sc.name == BEDROOM)
                        else float("nan")
                    )
                    p2_data[mode][label].append(
                        {
                            **m_raw,
                            "cost_end": log2["stage2_cost_end"],
                            "accepted": log2["stage2_accepted"],
                            "t_s": s2_t,
                            "v0_g10": v0_g10,
                        }
                    )

                    t1 = time.perf_counter()
                    d_sn, _ = snap_minimal(d_s2, sc.prior, **best_snap_kw)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    sn_t = time.perf_counter() - t1
                    m_sn, pts_sn, cen_sn, _ = eval_cached(d_sn, sc_s1)
                    v0_sn = (
                        bed_v0_gt10(sc_s1, pts_sn)
                        if (label == "DV dev" and sc.name == BEDROOM)
                        else float("nan")
                    )
                    v_sn = f"{mode}+{best_snap_name}"
                    p2_data[v_sn][label].append(
                        {
                            **m_sn,
                            "cost_end": log2["stage2_cost_end"],
                            "accepted": log2["stage2_accepted"],
                            "t_s": s2_t + sn_t,
                            "v0_g10": v0_sn,
                        }
                    )

                    if label == "DV dev" and sc.name == BEDROOM:
                        if mode == "cold_zero":
                            bed_panels["cold"] = (
                                f"cold_zero ({m_raw['chamfer_cm']:.2f} cm, v0>{10}%={v0_g10:.2f}%)",
                                pts_raw,
                                cen_raw,
                            )
                            bed_panels["cold_snap"] = (
                                f"cold+{best_snap_name} ({m_sn['chamfer_cm']:.2f} cm, v0={v0_sn:.2f}%)",
                                pts_sn,
                                cen_sn,
                            )
                        else:
                            bed_panels[f"{mode}_snap"] = (
                                f"{mode}+{best_snap_name} ({m_sn['chamfer_cm']:.2f} cm, v0={v0_sn:.2f}%)",
                                pts_sn,
                                cen_sn,
                            )
                            bed_panels[f"{mode}_raw"] = (
                                m_raw["chamfer_cm"],
                                pts_sn,
                                cen_sn,
                            )

        print(
            f"\n=== E102v Part 2: Stage 1->2 Warm-Start (no snap vs +{best_snap_name}) ==="
        )
        print(
            f"{'variant':32s} | {'DV Cham >10%':13s} {'E_end':>10s} {'acc':>4s} {'v0%':>5s} | "
            f"{'LM Cham >10%':13s} {'E_end':>10s} {'t_s':>5s}"
        )
        for v in variants_p2:
            dv_r, lm_r = p2_data[v]["DV dev"], p2_data[v]["LoopMap dev"]
            dv_ch = float(np.mean([x["chamfer_cm"] for x in dv_r]))
            dv_g = float(np.mean([x["gt10_pct"] for x in dv_r]))
            dv_e = float(np.mean([x["cost_end"] for x in dv_r]))
            dv_a = float(np.mean([x["accepted"] for x in dv_r]))
            dv_v0 = next(x["v0_g10"] for x in dv_r if np.isfinite(x["v0_g10"]))
            lm_ch = float(np.mean([x["chamfer_cm"] for x in lm_r]))
            lm_g = float(np.mean([x["gt10_pct"] for x in lm_r]))
            lm_e = float(np.mean([x["cost_end"] for x in lm_r]))
            ts = float(np.mean([x["t_s"] for x in dv_r]))
            print(
                f"{v:32s} | {dv_ch:5.3f} {dv_g:6.2f}% {dv_e:10.1f} {dv_a:4.1f} {dv_v0:5.2f} | "
                f"{lm_ch:5.3f} {lm_g:6.2f}% {lm_e:10.1f} {ts:4.2f}s"
            )

        best_warm_mode = min(
            ("warm_scatter", "warm_harmonic"),
            key=lambda m: (
                float(
                    np.mean(
                        [
                            x["chamfer_cm"]
                            for x in p2_data[f"{m}+{best_snap_name}"]["DV dev"]
                        ]
                    )
                )
                + float(
                    np.mean(
                        [
                            x["chamfer_cm"]
                            for x in p2_data[f"{m}+{best_snap_name}"]["LoopMap dev"]
                        ]
                    )
                )
            ),
        )

    REPORT_PATH.write_text(buf.getvalue())
    print(f"Saved report to {REPORT_PATH}", flush=True)

    bed_sc = next(sc for sc in splits["DV dev"] if sc.name == BEDROOM)
    plot_bedroom_v(
        bed_sc,
        [
            bed_panels["cold"],
            bed_panels["cold_snap"],
            bed_panels[f"{best_warm_mode}_snap"],
        ],
        device,
    )
    print("Saved figure e102v_minimal_bedroom.png", flush=True)


if __name__ == "__main__":
    main()
