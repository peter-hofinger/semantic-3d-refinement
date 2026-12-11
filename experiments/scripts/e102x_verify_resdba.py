"""E102x: Verify peter-hofinger/resdba parity (dev end-to-end) and Caveat #1 fix (val Stage 3)."""

import contextlib
import io
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.spatial import cKDTree

RESDBA_DIR = Path("data/third_party/resdba").resolve()
if str(RESDBA_DIR) not in sys.path:
    sys.path.insert(0, str(RESDBA_DIR))

from resdba import ResDBAConfig, refine
from resdba.cameras import denormalize_pixels
from resdba.edge_snap import snap_edges as resdba_snap_edges
from resdba.matches import Matches as ResMatches

from experiments.scripts.e102r_diagnostics import open_run
from experiments.scripts.e102t_snap_dev import RUN_S_DV, RUN_S_LM
from experiments.scripts.e102u_boil_snap import (
    SceneCache,
    eval_cached,
    load_split,
)
from experiments.scripts.e102w_val_eval import (
    E102I_DV_VAL,
    RUN_VAL_DV,
    RUN_VAL_LM,
    wtl,
)
from src.analysis.scene_eval import load_inputs, schur_scene
from src.refinement.cameras import Cameras
from src.refinement.roma_matches import GridMatches

REPORT_PATH = Path("runs/e102x_verify_resdba.txt")

# E102w min2p_r7_t05 per-scene Chamfer (cm) from runs/e102w_val_eval.txt for direct Caveat-#1 diff
E102W_MIN2P_DV = {
    "ai_003_010": 2.61,
    "ai_004_003": 9.69,
    "ai_004_004": 2.28,
    "ai_004_010": 1.30,
    "ai_005_005": 3.73,
    "ai_007_001": 1.36,
    "ai_009_007": 3.07,
    "ai_009_009": 7.50,
    "ai_031_004": 4.22,
    "ai_044_003": 3.51,
    "ai_050_002": 2.32,
}
E102W_MIN2P_LM = {
    "ai_003_010": 2.51,
    "ai_004_003": 9.41,
    "ai_004_004": 4.86,
    "ai_004_010": 3.59,
    "ai_005_005": 25.77,
    "ai_007_001": 1.02,
    "ai_009_007": 2.96,
    "ai_009_009": 5.52,
    "ai_031_004": 3.77,
    "ai_044_003": 3.17,
    "ai_050_002": 2.01,
}


def grid_matches_to_resdba(
    gm: GridMatches, height: int, width: int, device: torch.device
) -> ResMatches:
    """Convert cached `GridMatches` (normalized u_j) to `resdba.matches.Matches` (pixel u_j)."""
    view_i = torch.repeat_interleave(gm.pairs[:, 0], gm.counts).to(
        device=device, dtype=torch.long
    )
    view_j = torch.repeat_interleave(gm.pairs[:, 1], gm.counts).to(
        device=device, dtype=torch.long
    )
    src = gm.source.to(device=device, dtype=torch.long)
    uv_i = torch.stack((src % width, src // width), dim=-1)
    uv_j = denormalize_pixels(
        gm.u_j.to(device=device, dtype=torch.float64), height, width
    )
    prec = gm.precision.to(device=device, dtype=torch.float64)
    return ResMatches(
        view_i=view_i, view_j=view_j, uv_i=uv_i, uv_j=uv_j, precision=prec
    )


def run_resdba_e2e_scene(
    run_cfg: dict[str, Any], sc: SceneCache, cfg: ResDBAConfig, device: torch.device
) -> tuple[dict[str, float], dict[str, float], float, float]:
    """Run full `resdba.refine` with cached RoMa matches + DepthPro prior on one scene."""
    t_ss = time.perf_counter()
    ss = schur_scene(run_cfg, sc.name, sc.inp)
    wall_ss = time.perf_counter() - t_ss
    assert ss is not None and wall_ss < 10.0, (
        f"RoMa cache miss on {sc.name}: {wall_ss:.1f}s"
    )

    height, width = sc.inp.scene.depth.shape[1:]
    res_matches = grid_matches_to_resdba(ss.matches, height, width, device)
    images_f = (
        torch.from_numpy(sc.inp.views.images).to(device=device, dtype=torch.float32)
        / 255.0
    )
    depth_raw = sc.inp.scene.depth.to(device=device, dtype=torch.float32)
    k = sc.inp.scene.k.to(device=device, dtype=torch.float32)
    w2c = Cameras.from_centres(
        sc.inp.scene.k, sc.inp.scene.rotation, sc.inp.scene.center
    ).world_to_cam.to(device=device, dtype=torch.float32)

    t0 = time.perf_counter()
    out = refine(
        images_f,
        depth_raw,
        k,
        w2c,
        cfg,
        matches=res_matches,
        prior_depth=sc.prior,
        device=device,
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    cams_out = Cameras(k, out.world_to_cam)
    sc_out = SceneCache(sc.name, sc.inp, cams_out, out.depth, sc.prior, sc.gt_tree)
    m_s2, _, _, _ = eval_cached(out.depth_stage2, sc_out)
    m_s3, _, _, _ = eval_cached(out.depth, sc_out)
    e2_drop = (
        float(out.energy_stage2[0] - out.energy_stage2[-1])
        if len(out.energy_stage2) > 1
        else 0.0
    )
    return m_s2, m_s3, dt, e2_drop


def part_a_dev(cfg: ResDBAConfig, device: torch.device) -> None:
    """Part A: Full end-to-end `resdba.refine()` parity on DV dev & LoopMap dev."""
    print(
        "=== E102x Part A: Full End-to-End `resdba.refine()` on dev (cached RoMa + DepthPro) ==="
    )
    splits = {
        "DV dev": (RUN_S_DV, 2.487, 2.054, load_split(RUN_S_DV, device)),
        "LM dev": (RUN_S_LM, 2.113, 1.995, load_split(RUN_S_LM, device)),
    }
    for label, (run_dir, exp_s2, exp_s3, sc_list) in splits.items():
        run, _ = open_run(run_dir)
        a004_rows: list[dict[str, float]] = []
        s2_rows: list[dict[str, float]] = []
        s3_rows: list[dict[str, float]] = []
        times: list[float] = []
        for sc in sc_list:
            m_a004, _, _, _ = eval_cached(sc.d0, sc)
            m_s2, m_s3, dt, _ = run_resdba_e2e_scene(run["config"], sc, cfg, device)
            a004_rows.append(m_a004)
            s2_rows.append(m_s2)
            s3_rows.append(m_s3)
            times.append(dt)
            print(
                f"  [{label}] {sc.name[:10]} | saved_a004={m_a004['chamfer_cm']:5.3f} | "
                f"resdba_s2={m_s2['chamfer_cm']:5.3f} | resdba_s3={m_s3['chamfer_cm']:5.3f} ({dt:.2f}s)"
            )

        mean_a004 = float(np.mean([r["chamfer_cm"] for r in a004_rows]))
        mean_s2 = float(np.mean([r["chamfer_cm"] for r in s2_rows]))
        mean_s3 = float(np.mean([r["chamfer_cm"] for r in s3_rows]))
        assert abs(mean_s2 - mean_a004) <= 0.03, (
            f"{label} Stage 1+2 mismatch: resdba={mean_s2:.4f} vs a004={mean_a004:.4f}"
        )
        print(
            f"Summary {label}: saved_a004={mean_a004:.3f} (ref {exp_s2:.3f}) | "
            f"resdba_s2={mean_s2:.3f} (dlt {mean_s2 - mean_a004:+.4f}) | "
            f"resdba_s3={mean_s3:.3f} (ref min2p {exp_s3:.3f}, dlt {mean_s3 - exp_s3:+.4f}, "
            f">10%={np.mean([r['gt10_pct'] for r in s3_rows]):.2f}%, mean_t={np.mean(times):.2f}s)\n"
        )


def part_b_val(cfg: ResDBAConfig, device: torch.device) -> None:
    """Part B: `resdba.edge_snap.snap_edges` (Caveat #1 fix) on DV val & LM val + 1 val e2e spot-check."""
    print(
        "=== E102x Part B: `resdba` Stage 3 (select-donor-then-clamp) on frozen val ==="
    )
    for label, run_dir, ref_map, exp_a004, exp_m2p in [
        ("DV val", RUN_VAL_DV, E102W_MIN2P_DV, 4.002, 3.782),
        ("LM val", RUN_VAL_LM, E102W_MIN2P_LM, 5.798, 5.871),
    ]:
        run, arrays = open_run(run_dir)
        scenes = list(run["splits"]["val"]["scenes"].keys())
        raw_name = run["config"]["variants"][0]["name"]
        a004_idx = [v["name"] for v in run["config"]["variants"]].index("e102s_a004")
        root = Path(run["config"]["root"])
        views = run["config"]["views"]

        raw_cham: list[float] = []
        a004_rows: list[dict[str, float]] = []
        s3_rows: list[dict[str, float]] = []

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
                    np.load(root / s / f"depthpro_{views}.npz")["depth"].astype(
                        np.float32
                    )
                )
                .to(device)
                .clamp_min(1e-3)
            )
            gt_tree = cKDTree(inp.truth.points)
            sc = SceneCache(s, inp, cams, d0, prior, gt_tree)

            m_a004, _, _, _ = eval_cached(d0, sc)
            t0 = time.perf_counter()
            d_s3 = resdba_snap_edges(
                d0.double(), prior.double(), radius=cfg.snap_radius, tau=cfg.snap_tau
            ).float()
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            m_s3, _, _, _ = eval_cached(d_s3, sc)
            m_s3["t_s"] = dt
            m_s3["snap_pct"] = 100.0 * float(
                ((d_s3 / d0 - 1.0).abs() > 1e-5).float().mean()
            )

            a004_rows.append(m_a004)
            s3_rows.append(m_s3)
            old_m2p = ref_map[s[:10]]
            print(
                f"  [{label} {i:2d}/11] {s[:10]} | a004={m_a004['chamfer_cm']:5.2f} | "
                f"E102w_m2p={old_m2p:5.2f} | resdba_s3={m_s3['chamfer_cm']:5.2f} "
                f"(fix_dlt={m_s3['chamfer_cm'] - old_m2p:+5.2f})"
            )
            del inp, d0, prior, sc, d_s3
            torch.cuda.empty_cache()

        a_vals = [r["chamfer_cm"] for r in a004_rows]
        s3_vals = [r["chamfer_cm"] for r in s3_rows]
        assert abs(float(np.mean(a_vals)) - exp_a004) <= 0.005
        e102i_or_raw = (
            [E102I_DV_VAL[s[:10]] for s in scenes] if label == "DV val" else raw_cham
        )
        ref_hdr = "vsE102i" if label == "DV val" else "vsRaw"
        d_a004 = [v - a for v, a in zip(s3_vals, a_vals, strict=True)]
        d_m2p = float(np.mean(s3_vals)) - exp_m2p
        print(
            f"\nSummary {label} (raw={np.mean(raw_cham):.3f} | a004={np.mean(a_vals):.3f} | E102w_m2p={exp_m2p:.3f}):\n"
            f"  resdba_s3: acc={np.mean([r['accuracy_cm'] for r in s3_rows]):5.2f} "
            f"comp={np.mean([r['completeness_cm'] for r in s3_rows]):5.2f} "
            f"Cham={np.mean(s3_vals):5.3f} (vs a004: {np.mean(d_a004):+6.3f}, medDlt {np.median(d_a004):+6.3f}, "
            f"vs E102w_m2p: {d_m2p:+6.3f}) | med={np.mean([r['med_cm'] for r in s3_rows]):5.2f} "
            f">10%={np.mean([r['gt10_pct'] for r in s3_rows]):5.2f}% "
            f"snap={np.mean([r['snap_pct'] for r in s3_rows]):5.2f}% t={np.mean([r['t_s'] for r in s3_rows]):.2f}s | "
            f"vsA004={wtl(s3_vals, a_vals)} {ref_hdr}={wtl(s3_vals, e102i_or_raw)}\n"
        )

    # Spot-check full end-to-end resdba.refine() on ai_009_009_cam_00 (DV val)
    run_dv, _ = open_run(RUN_VAL_DV)
    spot = "ai_009_009_cam_00"
    inp = load_inputs(run_dv["config"], spot, device)
    prior = (
        torch.from_numpy(
            np.load(
                Path(run_dv["config"]["root"])
                / spot
                / f"depthpro_{run_dv['config']['views']}.npz"
            )["depth"].astype(np.float32)
        )
        .to(device)
        .clamp_min(1e-3)
    )
    cams_raw = Cameras.from_centres(
        inp.scene.k.to(device),
        inp.scene.rotation.to(device),
        inp.scene.center.to(device),
    )
    sc_spot = SceneCache(
        spot,
        inp,
        cams_raw,
        inp.scene.depth.to(device),
        prior,
        cKDTree(inp.truth.points),
    )
    m_s2, m_s3, dt, _ = run_resdba_e2e_scene(run_dv["config"], sc_spot, cfg, device)
    print(
        f"Spot-check e2e DV val {spot}: raw=16.36 | a004_saved=8.94 -> resdba_s2={m_s2['chamfer_cm']:.3f} | "
        f"E102w_m2p=7.50 -> resdba_s3={m_s3['chamfer_cm']:.3f} ({dt:.2f}s)"
    )


def main() -> None:
    """Run E102x full end-to-end dev check and Stage-3 val Caveat-#1 check."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = ResDBAConfig()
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
        part_a_dev(cfg, device)
        part_b_val(cfg, device)

    REPORT_PATH.write_text(buf.getvalue())
    print(f"Saved report to {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()
