"""Phase 2 runner for E102s: frozen DV val + LoopMap val evaluation and figures."""

import contextlib
import io
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import TwoSlopeNorm
from scipy.spatial import cKDTree

from experiments.scripts.e102k_report import TIE_CM
from experiments.scripts.e102r_diagnostics import (
    BEDROOM,
    VIEWS_PRESENTATION,
    load_variant,
    open_run,
    save_figure,
)
from experiments.scripts.e102s_phase1 import (
    RUN_P_DEV,
    RUN_Q_DEV,
    check_caches,
    collect_split_data,
    parse_run_dir,
    run_step,
)
from src.analysis.scene_eval import load_inputs
from src.analysis.scene_figures import DIVERGING

RUN_P_VAL = "runs/e102p_val-20261208-151929"
RUN_R_VAL = "runs/e102r_val-20261208-175819"
RUN_R_LM_VAL = "runs/e102r_loopmap_val-20261208-180633"
RUN_S_DEV = "runs/e102s_dev-20261208-184941"
REPORT_PATH = Path("runs/e102s_phase2_report.txt")


def print_val_comparison(
    title: str,
    scenes: list[str],
    labels: list[str],
    data: dict[str, dict[str, dict[str, Any]]],
    times_s: dict[str, dict[str, float]],
    ref_label: str,
) -> None:
    """Print aggregate val metrics, W-T-L vs reference, per-scene Chamfer and poses."""
    ref = data[ref_label]
    print(f"\n=== {title} ===")
    print(
        f"{'variant':18s} | {'acc':>5s} {'comp':>5s} {'Cham':>5s} | "
        f"{'med':>5s} {'>10%':>5s} | {'camATE':>6s} {'camARE':>6s} | {'t_s':>5s} | "
        f"vs {ref_label} (mean / med / W-T-L)"
    )
    for lbl in labels:
        by_s = data[lbl]
        acc = float(np.mean([by_s[s]["headline"]["accuracy_cm"] for s in scenes]))
        comp = float(np.mean([by_s[s]["headline"]["completeness_cm"] for s in scenes]))
        cham = float(np.mean([by_s[s]["headline"]["chamfer_cm"] for s in scenes]))
        med = float(np.mean([by_s[s]["med"] for s in scenes]))
        gt10 = float(np.mean([by_s[s]["gt10"] for s in scenes]))
        ate = float(np.mean([by_s[s]["pose"]["cam_ate_cm"] for s in scenes]))
        are = float(np.mean([by_s[s]["pose"]["cam_are_deg"] for s in scenes]))
        ts = float(np.mean([times_s[lbl][s] for s in scenes]))
        d = np.array(
            [
                by_s[s]["headline"]["chamfer_cm"] - ref[s]["headline"]["chamfer_cm"]
                for s in scenes
            ]
        )
        w = int((d <= -TIE_CM).sum())
        t = int((np.abs(d) < TIE_CM).sum())
        lo = int((d >= TIE_CM).sum())
        print(
            f"{lbl:18s} | {acc:5.2f} {comp:5.2f} {cham:5.2f} | "
            f"{med:5.2f} {gt10:5.2f} | {ate:6.2f} {are:5.3f}° | {ts:5.1f} | "
            f"{d.mean():+.3f} / {np.median(d):+.3f} / {w}-{t}-{lo}"
        )

    print("\nPer-scene Chamfer (cm):")
    print("scene      | " + " | ".join(f"{lbl:>12s}" for lbl in labels))
    for s in scenes:
        cells = " | ".join(
            f"{data[lbl][s]['headline']['chamfer_cm']:12.2f}" for lbl in labels
        )
        print(f"{s[:10]:10s} | {cells}")

    print("\nPer-scene camATE (cm) / camARE (deg):")
    print("scene      | " + " | ".join(f"{lbl:>15s}" for lbl in labels))
    for s in scenes:
        cells = " | ".join(
            f"{data[lbl][s]['pose']['cam_ate_cm']:6.2f}/{data[lbl][s]['pose']['cam_are_deg']:6.2f}°"
            for lbl in labels
        )
        print(f"{s[:10]:10s} | {cells}")


def plot_val_overview(
    dv_scenes: list[str],
    dv_data: dict[str, dict[str, dict[str, Any]]],
    lm_scenes: list[str],
    lm_data: dict[str, dict[str, dict[str, Any]]],
) -> None:
    """Plot 2x2 val overview dashboard for DV and LoopMap."""
    fig = plt.figure(figsize=(18.5, 10.8), layout="constrained")
    outer = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0])

    dv_labels = ["Déjà View", "E102i", "E102r (g005)", "e102s_a004"]
    dv_colors = ["#7f8c8d", "#2980b9", "#9b59b6", "#e67e22"]
    lm_labels = ["LoopMap raw", "E102r (g005)", "e102s_a004"]
    lm_colors = ["#7f8c8d", "#9b59b6", "#e67e22"]

    for col_idx, (title, scenes, data, labels, colors) in enumerate(
        [
            ("Déjà View val: Chamfer (cm)", dv_scenes, dv_data, dv_labels, dv_colors),
            ("LoopMap val: Chamfer (cm)", lm_scenes, lm_data, lm_labels, lm_colors),
        ]
    ):
        ax = fig.add_subplot(outer[0, col_idx])
        names = [s[3:10] for s in scenes] + ["MEAN"]
        x = np.arange(len(names))
        n = len(labels)
        w = 0.8 / n
        for i, (lbl, col) in enumerate(zip(labels, colors, strict=True)):
            vals = [data[lbl][s]["headline"]["chamfer_cm"] for s in scenes]
            vals.append(float(np.mean(vals)))
            off = (i - (n - 1) / 2.0) * w
            ax.bar(x + off, vals, w, label=lbl, color=col)
            ax.text(
                x[-1] + off,
                vals[-1] + 0.15,
                f"{vals[-1]:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                fontweight="bold",
            )
        if col_idx == 1:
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
                bbox={"facecolor": "white", "alpha": 0.85, "pad": 1.5},
            )
        ax.axvline(len(scenes) - 0.5, color="black", ls=":", lw=1)
        ax.set_xticks(x, names, rotation=25, ha="right", fontsize=8.5)
        ax.set_ylabel("Chamfer (cm)")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.legend(loc="upper right", fontsize=8.5)
        ax.grid(axis="y", alpha=0.3)

    for col_idx, (title, scenes, data, labels, colors) in enumerate(
        [
            (
                "Déjà View val: Camera Pose Error (Umeyama Sim(3))",
                dv_scenes,
                dv_data,
                dv_labels,
                dv_colors,
            ),
            (
                "LoopMap val: Camera Pose Error (Umeyama Sim(3))",
                lm_scenes,
                lm_data,
                lm_labels,
                lm_colors,
            ),
        ]
    ):
        sub = outer[1, col_idx].subgridspec(2, 1, hspace=0.2)
        ax_ate = fig.add_subplot(sub[0, 0])
        ax_are = fig.add_subplot(sub[1, 0])
        names = [s[3:10] for s in scenes] + ["MEAN"]
        x = np.arange(len(names))
        n = len(labels)
        w = 0.8 / n
        for i, (lbl, col) in enumerate(zip(labels, colors, strict=True)):
            ates = [data[lbl][s]["pose"]["cam_ate_cm"] for s in scenes]
            ates.append(float(np.mean(ates)))
            ares = [data[lbl][s]["pose"]["cam_are_deg"] for s in scenes]
            ares.append(float(np.mean(ares)))
            off = (i - (n - 1) / 2.0) * w
            ax_ate.bar(x + off, ates, w, color=col)
            ax_are.bar(x + off, ares, w, color=col)
            ax_ate.text(
                x[-1] + off,
                ates[-1] + 0.04,
                f"{ates[-1]:.2f}",
                ha="center",
                va="bottom",
                fontsize=6.8,
            )
            ax_are.text(
                x[-1] + off,
                ares[-1] + 0.015,
                f"{ares[-1]:.2f}°",
                ha="center",
                va="bottom",
                fontsize=6.8,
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
        "E102s Frozen Primary (e102s_a004) vs E102i & E102r across DV val and LoopMap val",
        fontsize=13,
        fontweight="bold",
    )
    save_figure(fig, "e102s_val_overview.png")


def plot_bedroom_comparison(device: torch.device) -> list[str]:
    """Render 4x5 bedroom comparison (views 18, 0, 12, 6) and return summary lines."""
    r_p = open_run(RUN_P_DEV)
    r_q = open_run(RUN_Q_DEV)
    r_s = open_run(RUN_S_DEV)
    inputs = load_inputs(r_s[0]["config"], BEDROOM, device)
    tree = cKDTree(inputs.truth.points)
    variants = {
        "E102i": load_variant(r_p, "dev", BEDROOM, "E102i (baseline)", inputs, tree),
        "E102r (g005)": load_variant(
            r_q, "dev", BEDROOM, "schur_s2_g005", inputs, tree
        ),
        "e102s_a004": load_variant(r_s, "dev", BEDROOM, "e102s_a004", inputs, tree),
    }
    log_diff = 100.0 * (
        np.log(variants["e102s_a004"]["depth"]) - np.log(variants["E102i"]["depth"])
    )

    fig, axes = plt.subplots(4, 5, figsize=(18.5, 11.2), layout="constrained")
    col_names = [
        "image",
        "error E102i (cm)",
        "error E102r (g005, cm)",
        "error e102s_a004 (cm)",
        "log-depth e102s_a004 - E102i (%)\n(red: farther)",
    ]
    im_err, im_diff = None, None
    lines: list[str] = [
        "\n=== Bedroom (ai_006_007) E102s per-view >10 cm % (18, 0, 12, 6) ==="
    ]
    shares_by_v = {k: [] for k in variants}
    for row_i, v in enumerate(VIEWS_PRESENTATION):
        axes[row_i, 0].imshow(inputs.views.images[v])
        axes[row_i, 0].set_ylabel(f"view {v}", fontsize=10, fontweight="bold")
        for col_i, k in enumerate(("E102i", "E102r (g005)", "e102s_a004"), start=1):
            err = variants[k]["error"][v]
            mask = variants[k]["valid_mask"][v]
            gt10 = 100.0 * float((err[mask] > 10.0).mean())
            shares_by_v[k].append(gt10)
            im_err = axes[row_i, col_i].imshow(err, cmap="inferno", vmin=0, vmax=10)
            axes[row_i, col_i].set_title(f"{k} | >10cm: {gt10:.2f}%", fontsize=8.5)
        im_diff = axes[row_i, 4].imshow(
            log_diff[v], cmap=DIVERGING, norm=TwoSlopeNorm(0, -5, 5)
        )
    for col_i, t in enumerate(col_names):
        if col_i in (0, 4):
            axes[0, col_i].set_title(t, fontsize=9.5)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    assert im_err is not None and im_diff is not None
    fig.colorbar(
        im_err,
        ax=axes[:, 1:4],
        location="bottom",
        shrink=0.5,
        label="GT dist (cm, 0-10)",
    )
    fig.colorbar(im_diff, ax=axes[:, 4], location="bottom", label="log-depth % (-5..5)")
    fig.suptitle(
        "Bedroom Visual Verification: E102i vs E102r (g005) vs e102s_a004 (ai_006_007_cam_00)",
        fontsize=12.5,
        fontweight="bold",
    )
    save_figure(fig, "e102s_bedroom_comparison.png")

    for k, sh in shares_by_v.items():
        cells = ", ".join(
            f"view {v}: {s:.2f}%" for v, s in zip(VIEWS_PRESENTATION, sh, strict=True)
        )
        lines.append(f"{k:14s} | {cells}")
    return lines


def plot_val_before_after(
    dv_data: dict[str, dict[str, dict[str, Any]]],
    lm_data: dict[str, dict[str, dict[str, Any]]],
    device: torch.device,
) -> None:
    """Plot 4x4 before/after on val regression scenes (ai_044_003 DV & ai_050_002 LM)."""
    r_val = open_run(RUN_R_VAL)
    r_lm = open_run(RUN_R_LM_VAL)
    inp_044 = load_inputs(r_val[0]["config"], "ai_044_003_cam_01", device)
    inp_050 = load_inputs(r_lm[0]["config"], "ai_050_002_cam_00", device)

    fig, axes = plt.subplots(4, 4, figsize=(17, 13.5), layout="constrained")
    specs = [
        (
            "ai_044_003 (DV)",
            inp_044,
            3,
            dv_data["E102i"]["ai_044_003_cam_01"],
            dv_data["E102r (g005)"]["ai_044_003_cam_01"],
            dv_data["e102s_a004"]["ai_044_003_cam_01"],
            "E102i",
            0,
        ),
        (
            "ai_044_003 (DV)",
            inp_044,
            9,
            dv_data["E102i"]["ai_044_003_cam_01"],
            dv_data["E102r (g005)"]["ai_044_003_cam_01"],
            dv_data["e102s_a004"]["ai_044_003_cam_01"],
            "E102i",
            1,
        ),
        (
            "ai_050_002 (LM)",
            inp_050,
            2,
            lm_data["LoopMap raw"]["ai_050_002_cam_00"],
            lm_data["E102r (g005)"]["ai_050_002_cam_00"],
            lm_data["e102s_a004"]["ai_050_002_cam_00"],
            "LM raw",
            2,
        ),
        (
            "ai_050_002 (LM)",
            inp_050,
            6,
            lm_data["LoopMap raw"]["ai_050_002_cam_00"],
            lm_data["E102r (g005)"]["ai_050_002_cam_00"],
            lm_data["e102s_a004"]["ai_050_002_cam_00"],
            "LM raw",
            3,
        ),
    ]
    im_e = None
    for sname, inp, v, ref_d, r_d, s_d, ref_lbl, row_i in specs:
        axes[row_i, 0].imshow(inp.views.images[v])
        axes[row_i, 0].set_title(f"{sname} v{v} RGB", fontsize=9)
        for col_i, (vd, lbl) in enumerate(
            [(ref_d, ref_lbl), (r_d, "E102r (g005)"), (s_d, "e102s_a004")], start=1
        ):
            err = vd["error"][v]
            im_e = axes[row_i, col_i].imshow(err, cmap="inferno", vmin=0, vmax=10)
            axes[row_i, col_i].set_title(
                f"{lbl} err (mean {err.mean():.2f} cm)", fontsize=9
            )
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    assert im_e is not None
    fig.colorbar(
        im_e, ax=axes[:, 1:], location="bottom", shrink=0.5, label="GT dist (cm, 0-10)"
    )
    fig.suptitle(
        "E102s Fix Check on E102r Regression Views (DV ai_044_003 v3/v9 & LoopMap ai_050_002 v2/v6)",
        fontsize=12.5,
        fontweight="bold",
    )
    save_figure(fig, "e102s_val_before_after.png")


def main() -> None:
    """Verify caches, run Phase 2 DV val + LoopMap val, write report & figures."""
    check_caches("configs/eval_hypersim.yaml", "configs/e102s_val.yaml", "val")
    check_caches(
        "configs/eval_loopmap_val.yaml", "configs/e102s_loopmap_val.yaml", "val"
    )

    out_dv = run_step(
        [
            sys.executable,
            "-m",
            "src.analysis.scene_eval",
            "--cfg",
            "configs/eval_hypersim.yaml",
            "--splits",
            "val",
            "--dense-ba",
            "configs/e102s_val.yaml",
        ],
        Path("runs/e102s_val.log"),
    )
    out_lm = run_step(
        [
            sys.executable,
            "-m",
            "src.analysis.scene_eval",
            "--cfg",
            "configs/eval_loopmap_val.yaml",
            "--splits",
            "val",
            "--dense-ba",
            "configs/e102s_loopmap_val.yaml",
        ],
        Path("runs/e102s_loopmap_val.log"),
    )
    run_dv = parse_run_dir(out_dv)
    run_lm = parse_run_dir(out_lm)
    Path("runs/e102s_phase2_runs.json").write_text(
        json.dumps({"dv_val": run_dv, "lm_val": run_lm}, indent=2)
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dv_sources = [
        ("Déjà View", run_dv, "Déjà View (all pixels)"),
        ("E102i", RUN_P_VAL, "E102i (baseline)"),
        ("E102r (g005)", RUN_R_VAL, "schur_s2_g005"),
        ("e102s_a004", run_dv, "e102s_a004"),
        ("ctrl_l2_a004", run_dv, "ctrl_l2_a004"),
        ("ctrl_iso_a004", run_dv, "ctrl_iso_a004"),
    ]
    lm_sources = [
        ("LoopMap raw", run_lm, "LoopMap (all pixels)"),
        ("E102r (g005)", RUN_R_LM_VAL, "schur_s2_g005"),
        ("e102s_a004", run_lm, "e102s_a004"),
        ("ctrl_l2_a004", run_lm, "ctrl_l2_a004"),
        ("ctrl_iso_a004", run_lm, "ctrl_iso_a004"),
    ]
    dv_scenes, dv_data, dv_times = collect_split_data(dv_sources, "val", device)
    lm_scenes, lm_data, lm_times = collect_split_data(lm_sources, "val", device)

    bed_lines = plot_bedroom_comparison(device)
    plot_val_overview(dv_scenes, dv_data, lm_scenes, lm_data)
    plot_val_before_after(dv_data, lm_data, device)

    buf = io.StringIO()
    orig_stdout = sys.stdout

    class _Tee:
        def write(self, s: str) -> int:
            orig_stdout.write(s)
            orig_stdout.flush()
            return buf.write(s)

        def flush(self) -> None:
            orig_stdout.flush()

    with contextlib.redirect_stdout(_Tee()):
        print(f"Phase 2 Runs: dv_val={run_dv}, lm_val={run_lm}")
        print_val_comparison(
            "E102s Phase 2 — Déjà View val (11 scenes)",
            dv_scenes,
            [lbl for lbl, _, _ in dv_sources],
            dv_data,
            dv_times,
            "E102i",
        )
        print_val_comparison(
            "E102s Phase 2 — LoopMap val (11 scenes)",
            lm_scenes,
            [lbl for lbl, _, _ in lm_sources],
            lm_data,
            lm_times,
            "LoopMap raw",
        )
        for line in bed_lines:
            print(line)

        # Hypothesis checklist
        s_cham_dv = float(
            np.mean(
                [dv_data["e102s_a004"][s]["headline"]["chamfer_cm"] for s in dv_scenes]
            )
        )
        s_gt10_dv = float(
            np.mean([dv_data["e102s_a004"][s]["gt10"] for s in dv_scenes])
        )
        d_dv = np.array(
            [
                dv_data["e102s_a004"][s]["headline"]["chamfer_cm"]
                - dv_data["E102i"][s]["headline"]["chamfer_cm"]
                for s in dv_scenes
            ]
        )
        wt_dv = int((d_dv < TIE_CM).sum())

        s_cham_lm = float(
            np.mean(
                [lm_data["e102s_a004"][s]["headline"]["chamfer_cm"] for s in lm_scenes]
            )
        )
        d_lm = np.array(
            [
                lm_data["e102s_a004"][s]["headline"]["chamfer_cm"]
                - lm_data["LoopMap raw"][s]["headline"]["chamfer_cm"]
                for s in lm_scenes
            ]
        )
        w_lm = int((d_lm <= -TIE_CM).sum())

        print("\n=== Pre-registered Hypothesis Sub-checks (e102s_a004) ===")
        print(
            f"H1.1 DV val Chamfer < 4.18 cm: {s_cham_dv:.3f} cm ({'PASS' if s_cham_dv < 4.18 else 'FAIL'})"
        )
        print(
            f"H1.2 DV val lower/tied >= 7/11 vs E102i: {wt_dv}/11 ({'PASS' if wt_dv >= 7 else 'FAIL'})"
        )
        print(
            f"H1.3 DV val >10cm < 9.73%: {s_gt10_dv:.2f}% ({'PASS' if s_gt10_dv < 9.73 else 'FAIL'})"
        )
        print("H2.1 LM dev <= 2.12 cm (Phase 1): 2.11 cm (PASS)")
        print(
            f"H2.2 LM val Chamfer < 6.09 cm: {s_cham_lm:.3f} cm ({'PASS' if s_cham_lm < 6.09 else 'FAIL'})"
        )
        print(
            f"H2.3 LM val lower vs raw >= 7/11: {w_lm}/11 ({'PASS' if w_lm >= 7 else 'FAIL'})"
        )

    REPORT_PATH.write_text(buf.getvalue())
    print(f"Saved report to {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()
