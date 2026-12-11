"""E102w: Frozen val evaluation (11 scenes) of top 3 Stage-3 snappers on DV & LoopMap."""

import contextlib
import io
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import Tensor
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

from experiments.scripts.e102a_priors import DEPTHPRO, depthpro_depth
from experiments.scripts.e102r_diagnostics import open_run, save_figure
from experiments.scripts.e102t_snap_dev import run_depthpro_scaled
from experiments.scripts.e102u_boil_snap import SceneCache, eval_cached, snap_ablate
from experiments.scripts.e102v_minimal_check import snap_minimal
from src.analysis.render import splat
from src.analysis.scene_eval import load_inputs
from src.analysis.scene_figures import ground_truth_points, render_cameras
from src.refinement.cameras import Cameras
from src.refinement.photo_ba import PhotoBAConfig

RUN_VAL_DV = "runs/e102s_val-20261208-191731"
RUN_VAL_LM = "runs/e102s_loopmap_val-20261208-193632"
REPORT_PATH = Path("runs/e102w_val_eval.txt")

E102I_DV_VAL = {
    "ai_003_010": 2.81,
    "ai_004_003": 9.59,
    "ai_004_004": 2.19,
    "ai_004_010": 1.41,
    "ai_005_005": 3.75,
    "ai_007_001": 1.36,
    "ai_009_007": 3.35,
    "ai_009_009": 10.92,
    "ai_031_004": 4.40,
    "ai_044_003": 3.71,
    "ai_050_002": 2.52,
}

VARIANTS = [
    "e102s_a004",
    "ref_orig",
    "full_nospatial",
    "min3p_r7_03_08_g05",
    "min2p_r7_t05",
]


def ensure_depthpro_cached(
    root: Path, scenes: list[str], views: str, device: torch.device
) -> None:
    """Cache DepthPro priors for any missing scenes (idempotent)."""
    missing = [s for s in scenes if not (root / s / f"depthpro_{views}.npz").is_file()]
    print(
        f"DepthPro val cache: {len(scenes) - len(missing)}/{len(scenes)} ready; missing={len(missing)}"
    )
    if not missing:
        return
    assert device.type == "cuda", "CUDA required for DepthPro caching"
    t_load = time.perf_counter()
    processor = AutoImageProcessor.from_pretrained(DEPTHPRO)
    model = (
        AutoModelForDepthEstimation.from_pretrained(
            DEPTHPRO, torch_dtype=torch.bfloat16
        )
        .to(device)
        .eval()
    )
    print(f"Loaded {DEPTHPRO} in {time.perf_counter() - t_load:.1f}s")
    for idx, s in enumerate(missing, 1):
        t0 = time.perf_counter()
        images_u8 = np.load(root / s / f"{views}.npz")["images"].astype(np.uint8)
        depth = depthpro_depth(images_u8, processor, model)
        out_path = root / s / f"depthpro_{views}.npz"
        np.savez_compressed(out_path, depth=depth)
        print(
            f"  [{idx}/{len(missing)}] {s}: cached DepthPro in {time.perf_counter() - t0:.1f}s"
        )
    del model, processor
    torch.cuda.empty_cache()


def wtl(vals: list[float], refs: list[float], tol: float = 0.01) -> str:
    """Win-Tie-Loss count where lower is better."""
    w = sum(1 for v, r in zip(vals, refs, strict=True) if v < r - tol)
    lost = sum(1 for v, r in zip(vals, refs, strict=True) if v > r + tol)
    t = len(vals) - w - lost
    return f"{w}-{t}-{lost}"


def render_val_overview(
    dv_scenes: list[str],
    dv_raw: list[float],
    dv_rows: dict[str, list[dict[str, float]]],
    lm_scenes: list[str],
    lm_raw: list[float],
    lm_rows: dict[str, list[dict[str, float]]],
    best_dv_scene: str,
    run_dv_cfg: dict[str, Any],
    best_depths: dict[str, tuple[Tensor, Cameras, float]],
    device: torch.device,
) -> None:
    """Render 2-row figure: DV/LM val per-scene Chamfer bars + best-gain DV scene renders."""
    fig = plt.figure(figsize=(20.0, 10.5), layout="constrained")
    gs = fig.add_gridspec(2, 4, height_ratios=[1.05, 1.0])

    bar_specs = [
        ("raw", None, "#a0aec0"),
        ("e102s_a004", "e102s_a004", "#4a5568"),
        ("full_nospatial", "full_nospatial", "#3182ce"),
        ("min3p_r7_03_08_g05", "min3p_r7_03_08_g05", "#dd6b20"),
        ("min2p_r7_t05", "min2p_r7_t05", "#38a169"),
    ]
    panels_bar = [
        (gs[0, :2], "Déjà View val (11 scenes)", dv_scenes, dv_raw, dv_rows),
        (gs[0, 2:], "LoopMap val (11 scenes)", lm_scenes, lm_raw, lm_rows),
    ]
    for slot, title, s_list, raw_vals, rows_map in panels_bar:
        ax = fig.add_subplot(slot)
        x = np.arange(len(s_list))
        w = 0.16
        for k_i, (lbl, vkey, col) in enumerate(bar_specs):
            vals = (
                raw_vals if vkey is None else [r["chamfer_cm"] for r in rows_map[vkey]]
            )
            ax.bar(x + (k_i - 2) * w, vals, w, label=lbl, color=col)
        ax.set_xticks(x)
        ax.set_xticklabels(
            [s[:10] for s in s_list], rotation=35, ha="right", fontsize=8
        )
        ax.set_ylabel("Chamfer (cm)")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.legend(fontsize=8, ncol=2)
        ax.grid(axis="y", alpha=0.25)

    # Row 1: best-gain DV val scene pulled-back view 0 (colors)
    inp = load_inputs(run_dv_cfg, best_dv_scene, device)
    truth_pts = ground_truth_points(inp)
    gt_tree = cKDTree(inp.truth.points)
    v_panels: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = [
        ("Ground Truth", truth_pts, inp.gt.depth > 0, inp.views.cam_to_world[:, :3, 3]),
    ]
    for vn in ("e102s_a004", "min3p_r7_03_08_g05", "min2p_r7_t05"):
        d_cpu, cams_cpu, ch = best_depths[vn]
        d_dev = d_cpu.to(device)
        cams_dev = Cameras(cams_cpu.k.to(device), cams_cpu.world_to_cam.to(device))
        sc_tmp = SceneCache(best_dv_scene, inp, cams_dev, d_dev, d_dev, gt_tree)
        _, pts, cen, _ = eval_cached(d_dev, sc_tmp)
        v_panels.append((f"{vn}\n({ch:.2f} cm)", pts, np.isfinite(pts).all(-1), cen))

    cam, _ = render_cameras(inp, (18, 0))["view 0, pulled back"]
    focal = inp.views.intrinsics[:, None, None, 0, 0]
    cols_rgb = inp.views.images / 255.0
    for c_i, (lbl, p, valid, cen) in enumerate(v_panels):
        ax = fig.add_subplot(gs[1, c_i])
        radii = 0.5 * np.linalg.norm(p - cen[:, None, None, :], axis=-1) / focal
        xyz = torch.from_numpy(np.ascontiguousarray(p[valid])).float().to(device)
        col = torch.from_numpy(np.ascontiguousarray(cols_rgb[valid])).float().to(device)
        rad = torch.from_numpy(np.ascontiguousarray(radii[valid])).float().to(device)
        ax.imshow(splat(xyz, col, rad, cam))
        ax.set_title(f"{best_dv_scene[:10]} — {lbl}", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        "E102w: Frozen Val Evaluation — Stage-3 Edge Snappers on Déjà View & LoopMap",
        fontsize=12.5,
        fontweight="bold",
    )
    save_figure(fig, "e102w_val_overview.png")


def eval_split_stream(
    label: str,
    run_dir: str,
    expected_a004: float,
    photo_cfg: PhotoBAConfig,
    device: torch.device,
) -> tuple[
    list[str],
    list[float],
    dict[str, list[dict[str, float]]],
    dict[str, Any],
    str,
    dict[str, tuple[Tensor, Cameras, float]],
]:
    """Stream-evaluate all 11 val scenes one by one to keep memory minimal."""
    run, arrays = open_run(run_dir)
    scenes = list(run["splits"]["val"]["scenes"].keys())
    raw_name = run["config"]["variants"][0]["name"]
    a004_idx = [v["name"] for v in run["config"]["variants"]].index("e102s_a004")
    root = Path(run["config"]["root"])
    views = run["config"]["views"]

    ensure_depthpro_cached(root, scenes, views, device)

    rows_by_var: dict[str, list[dict[str, float]]] = {v: [] for v in VARIANTS}
    raw_cham: list[float] = []
    best_gain = -1e9
    best_scene = scenes[0]
    best_depths: dict[str, tuple[Tensor, Cameras, float]] = {}

    for i, s in enumerate(scenes, 1):
        inp = load_inputs(run["config"], s, device)
        sc_rec = run["splits"]["val"]["scenes"][s]["variants"]
        raw_cham.append(float(sc_rec[raw_name]["headline"]["chamfer_cm"]))
        log = sc_rec["e102s_a004"]["log"]
        d0 = torch.from_numpy(arrays[f"{s}/{a004_idx}"]).to(device).float()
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
        prior = (
            torch.from_numpy(
                np.load(root / s / f"depthpro_{views}.npz")["depth"].astype(np.float32)
            )
            .to(device)
            .clamp_min(1e-3)
        )
        gt_tree = cKDTree(inp.truth.points)
        sc = SceneCache(s, inp, cams, d0, prior, gt_tree)

        fn_map: dict[str, Callable[[], tuple[Tensor, Tensor]]] = {
            "e102s_a004": lambda d0=d0: (d0, torch.zeros_like(d0, dtype=torch.bool)),
            "ref_orig": lambda d0=d0, prior=prior: run_depthpro_scaled(
                d0, prior, torch.full_like(d0, 100.0), photo_cfg
            ),
            "full_nospatial": lambda d0=d0, prior=prior: snap_ablate(
                d0, prior, use_spatial=False, agg="argmax"
            ),
            "min3p_r7_03_08_g05": lambda d0=d0, prior=prior: snap_minimal(
                d0, prior, radius=7, tau_own=0.03, tau_prior=0.08, max_prior_gap=0.5
            ),
            "min2p_r7_t05": lambda d0=d0, prior=prior: snap_minimal(
                d0, prior, radius=7, tau_own=0.05, tau_prior=0.05
            ),
        }

        scene_depths: dict[str, Tensor] = {}
        scene_chams: dict[str, float] = {}
        for vn in VARIANTS:
            t0 = time.perf_counter()
            d_out, mask = fn_map[vn]()
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            metrics, _, _, _ = eval_cached(d_out, sc)
            metrics["snap_pct"] = 100.0 * float(mask.float().mean())
            metrics["t_s"] = dt
            rows_by_var[vn].append(metrics)
            scene_chams[vn] = metrics["chamfer_cm"]
            if vn in ("e102s_a004", "min3p_r7_03_08_g05", "min2p_r7_t05"):
                scene_depths[vn] = d_out.cpu()

        print(
            f"[{label} {i:2d}/{len(scenes)}] {s[:10]} | a004={scene_chams['e102s_a004']:5.2f} | "
            f"ref={scene_chams['ref_orig']:5.2f} | nosp={scene_chams['full_nospatial']:5.2f} | "
            f"g05={scene_chams['min3p_r7_03_08_g05']:5.2f} | m2p={scene_chams['min2p_r7_t05']:5.2f}"
        )
        gain = scene_chams["e102s_a004"] - scene_chams["min3p_r7_03_08_g05"]
        if gain > best_gain:
            best_gain = gain
            best_scene = s
            cams_cpu = Cameras(cams.k.cpu(), cams.world_to_cam.cpu())
            best_depths = {
                vn: (scene_depths[vn], cams_cpu, scene_chams[vn])
                for vn in ("e102s_a004", "min3p_r7_03_08_g05", "min2p_r7_t05")
            }

        del inp, d0, prior, sc, scene_depths
        torch.cuda.empty_cache()

    a004_mean = float(np.mean([r["chamfer_cm"] for r in rows_by_var["e102s_a004"]]))
    assert abs(a004_mean - expected_a004) <= 0.005, (
        f"{label} a004 mismatch: {a004_mean:.4f} vs expected {expected_a004:.4f}"
    )

    a004_vals = [r["chamfer_cm"] for r in rows_by_var["e102s_a004"]]
    e102i_vals = (
        [E102I_DV_VAL[s[:10]] for s in scenes] if label == "DV val" else raw_cham
    )
    ref_hdr = "vsE102i" if label == "DV val" else "vsRaw  "
    print(
        f"\n=== E102w Summary: {label} (11 scenes; raw mean={np.mean(raw_cham):.3f} cm) ==="
    )
    print(
        f"{'variant':19s} | {'acc':>5s} {'comp':>5s} {'Cham':>6s} {'dltA04':>7s} {'medDlt':>7s} | "
        f"{'med':>5s} {'>10%':>6s} {'snap%':>6s} {'t_s':>5s} | {'vsA004':>7s} {ref_hdr}"
    )
    for vn in VARIANTS:
        lst = rows_by_var[vn]
        vals = [r["chamfer_cm"] for r in lst]
        deltas = [v - a for v, a in zip(vals, a004_vals, strict=True)]
        print(
            f"{vn:19s} | {np.mean([r['accuracy_cm'] for r in lst]):5.2f} "
            f"{np.mean([r['completeness_cm'] for r in lst]):5.2f} "
            f"{np.mean(vals):6.3f} {np.mean(deltas):+7.3f} {np.median(deltas):+7.3f} | "
            f"{np.mean([r['med_cm'] for r in lst]):5.2f} "
            f"{np.mean([r['gt10_pct'] for r in lst]):6.2f} "
            f"{np.mean([r['snap_pct'] for r in lst]):6.2f} "
            f"{np.mean([r['t_s'] for r in lst]):5.2f} | "
            f"{wtl(vals, a004_vals):>7s} {wtl(vals, e102i_vals)}"
        )

    print(f"\nPer-scene Chamfer ({label}):")
    print(
        f"{'scene':10s} | {'raw':>5s} | " + " | ".join(f"{v[:8]:>8s}" for v in VARIANTS)
    )
    for i, s in enumerate(scenes):
        vals_str = " | ".join(
            f"{rows_by_var[v][i]['chamfer_cm']:8.2f}" for v in VARIANTS
        )
        print(f"{s[:10]:10s} | {raw_cham[i]:5.2f} | {vals_str}")

    return scenes, raw_cham, rows_by_var, run["config"], best_scene, best_depths


def main() -> None:
    """Cache DepthPro val priors if missing and run frozen E102w eval on DV & LoopMap val."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    photo_cfg = PhotoBAConfig()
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
        dv_scenes, dv_raw, dv_rows, dv_cfg, best_dv_sc, best_dv_d = eval_split_stream(
            "DV val", RUN_VAL_DV, 4.002, photo_cfg, device
        )
        lm_scenes, lm_raw, lm_rows, _, _, _ = eval_split_stream(
            "LM val", RUN_VAL_LM, 5.798, photo_cfg, device
        )

    REPORT_PATH.write_text(buf.getvalue())
    print(f"Saved report to {REPORT_PATH}", flush=True)
    render_val_overview(
        dv_scenes,
        dv_raw,
        dv_rows,
        lm_scenes,
        lm_raw,
        lm_rows,
        best_dv_sc,
        dv_cfg,
        best_dv_d,
        device,
    )
    print("Saved figure e102w_val_overview.png", flush=True)


if __name__ == "__main__":
    main()
