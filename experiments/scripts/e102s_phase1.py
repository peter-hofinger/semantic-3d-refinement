"""Phase 1 runner for E102s: lint/tests, dev sweep + leave-one-out ablations, figures."""

import contextlib
import io
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from scipy.spatial import cKDTree

from experiments.scripts.e102r_diagnostics import (
    BEDROOM,
    VIEWS_PRESENTATION,
    load_variant,
    open_run,
    save_figure,
)
from src.analysis.scene_eval import load_inputs
from src.loaders.splits import scene_folders
from src.refinement.cameras import Cameras, covisibility, covisible_pairs
from src.refinement.schur_ba import SchurBAConfig

RUN_P_DEV = "runs/e102p_dev-20261208-145214"
RUN_Q_DEV = "runs/e102q_dev-20261208-170718"
RUN_R_LM_DEV = "runs/e102r_loopmap_dev-20261208-180443"
REPORT_PATH = Path("runs/e102s_phase1_report.txt")

ABLATION_VARIANTS = (
    ("abl_no_stage1", "No Stage 1 (fixed poses)"),
    ("abl_no_stage2", "No Stage 2 (poses only)"),
    ("abl_no_precision", "Iso 2x2 L (no precision)"),
    ("abl_no_anchor", "No depth anchor"),
    ("abl_l2_anchor", "L2 anchor (no Cauchy)"),
    ("abl_no_smooth", "No smoothness"),
    ("abl_no_edge_weight", "Uniform smooth (no edge wt)"),
)


def run_step(cmd: list[str], log_path: Path | None = None) -> str:
    """Run a command, stream stdout, optionally write log, and raise on failure."""
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(  # noqa: S603 - fixed local project invocations
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    assert proc.stdout is not None
    lines: list[str] = []
    for line in proc.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    rc = proc.wait()
    text = "".join(lines)
    if log_path is not None:
        log_path.write_text(text)
    if rc != 0:
        raise SystemExit(rc)
    return text


def check_caches(eval_cfg_path: str, dense_cfg_path: str, split: str) -> None:
    """Assert every scene's RoMa grid cache stamp matches 100% before running."""
    raw = yaml.safe_load(Path(eval_cfg_path).read_text()) | yaml.safe_load(
        Path(dense_cfg_path).read_text()
    )
    cfg = SchurBAConfig(**raw["schur_ba"])
    stem = "romagrid_s1" if cfg.stride == 1 else "romagrid"
    scenes = scene_folders(Path(raw["dataset"]), [split])[split]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for scene in scenes:
        inputs = load_inputs(raw, scene, device)
        s = inputs.scene
        cams = Cameras.from_centres(s.k, s.rotation, s.center)
        pairs = covisible_pairs(
            covisibility(s.depth, cams, cfg.covis_depth), cfg.covis_min
        )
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
            Path(raw["root"]) / scene / f"{stem}_{raw['backbone']}_{raw['views']}.npz"
        )
        assert cache.is_file(), f"Missing cache: {cache}"
        with np.load(cache) as f:
            hit = bool(f["stamp"] == np.array(stamp))
        print(
            f"CACHE {dense_cfg_path} | {scene} | {cache.name} | HIT={hit}", flush=True
        )
        assert hit, f"Cache stamp mismatch for {cache}"


def parse_run_dir(output: str) -> str:
    """Extract `runs/...` directory from `scene_eval` output."""
    match = re.findall(r"wrote (runs/\S+)", output)
    assert match, "Could not find 'wrote runs/...' in output"
    return match[-1]


def collect_split_data(
    sources: list[tuple[str, str, str]],
    split: str,
    device: torch.device,
) -> tuple[
    list[str], dict[str, dict[str, dict[str, Any]]], dict[str, dict[str, float]]
]:
    """Load per-scene variant dicts and timing/headline stats for `(label, run, vname)`."""
    opened = {run_dir: open_run(run_dir) for _, run_dir, _ in sources}
    first_run = opened[sources[0][1]][0]
    scenes = list(first_run["splits"][split]["scenes"].keys())

    inputs_by_scene = {s: load_inputs(first_run["config"], s, device) for s in scenes}
    trees_by_scene = {
        s: cKDTree(inp.truth.points) for s, inp in inputs_by_scene.items()
    }

    data: dict[str, dict[str, dict[str, Any]]] = {}
    times_s: dict[str, dict[str, float]] = {}
    for label, run_dir, vname in sources:
        run_obj = opened[run_dir]
        run_meta = run_obj[0]
        by_scene: dict[str, dict[str, Any]] = {}
        t_by_scene: dict[str, float] = {}
        for s in scenes:
            vd = load_variant(
                run_obj, split, s, vname, inputs_by_scene[s], trees_by_scene[s]
            )
            rec = run_meta["splits"][split]["scenes"][s]["variants"][vname]
            valid = vd["error"][vd["valid_mask"]]
            vd["med"] = float(np.median(valid))
            vd["gt10"] = 100.0 * float((valid > 10.0).mean())
            by_scene[s] = vd
            t_by_scene[s] = float(rec["supplementary"]["refinement_s"])
        data[label] = by_scene
        times_s[label] = t_by_scene
    return scenes, data, times_s


def print_summary_table(
    title: str,
    scenes: list[str],
    labels: list[str],
    data: dict[str, dict[str, dict[str, Any]]],
    times_s: dict[str, dict[str, float]],
    *,
    show_bedroom_views: bool = False,
) -> None:
    """Print full dev summary metrics table."""
    print(f"\n=== {title} ===")
    extra = " | bed[18,0,12,6] >10%" if show_bedroom_views else ""
    print(
        f"{'variant':20s} | {'acc':>5s} {'comp':>5s} {'Cham':>5s} | "
        f"{'med':>5s} {'>10%':>5s} | {'camATE':>6s} {'camARE':>6s} | {'t_s':>5s} | "
        f"scenes (010/006/044){extra}"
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
        sc_cells = "/".join(f"{by_s[s]['headline']['chamfer_cm']:5.2f}" for s in scenes)
        bed_str = ""
        if show_bedroom_views:
            bd = by_s[BEDROOM]
            v_shares = [
                f"{100.0 * float((bd['error'][v][bd['valid_mask'][v]] > 10.0).mean()):4.2f}"
                for v in VIEWS_PRESENTATION
            ]
            bed_str = " | " + "/".join(v_shares)
        print(
            f"{lbl:20s} | {acc:5.2f} {comp:5.2f} {cham:5.2f} | "
            f"{med:5.2f} {gt10:5.2f} | {ate:6.2f} {are:5.3f}° | {ts:5.1f} | "
            f"{sc_cells}{bed_str}"
        )


def plot_dev_view0(
    dv_data: dict[str, dict[str, dict[str, Any]]],
    variants: list[tuple[str, str]],
) -> None:
    """Plot 2x4 bedroom view-0 error maps comparing E102i/E102r/E102s & ablations."""
    fig, axes = plt.subplots(2, 4, figsize=(19, 8.8), layout="constrained")
    im_err = None
    for ax, (key, title) in zip(axes.flat, variants, strict=True):
        bd = dv_data[key][BEDROOM]
        err0 = bd["error"][0]
        mask0 = bd["valid_mask"][0]
        gt10_v0 = 100.0 * float((err0[mask0] > 10.0).mean())
        cham_bed = bd["headline"]["chamfer_cm"]
        im_err = ax.imshow(err0, cmap="inferno", vmin=0, vmax=10)
        ax.set_title(
            f"{title}\nv0 >10cm: {gt10_v0:.2f}% | bed Cham: {cham_bed:.2f} cm",
            fontsize=9.5,
            fontweight="bold" if key in {"E102i", "e102s_a008"} else "normal",
        )
        ax.set_xticks([])
        ax.set_yticks([])
    assert im_err is not None
    fig.colorbar(
        im_err, ax=axes, location="right", shrink=0.85, label="GT dist (cm, 0-10)"
    )
    fig.suptitle(
        "E102s Phase 1: Bedroom View-0 Wall Blister Check (ai_006_007, target < 2.0%)",
        fontsize=13,
        fontweight="bold",
    )
    save_figure(fig, "e102s_dev_view0.png")


def plot_ablation_bars(
    dv_scenes: list[str],
    dv_data: dict[str, dict[str, dict[str, Any]]],
    lm_scenes: list[str],
    lm_data: dict[str, dict[str, dict[str, Any]]],
    ref_key: str = "e102s_a008",
) -> None:
    """Plot leave-one-out Chamfer deltas (ablation - reference) on DV dev & LoopMap dev."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.2), layout="constrained", sharey=True)
    y = np.arange(len(ABLATION_VARIANTS))

    for ax, title, scenes, data, check_v0 in [
        (
            axes[0],
            f"Déjà View dev: Chamfer Δ vs {ref_key} (cm)",
            dv_scenes,
            dv_data,
            True,
        ),
        (
            axes[1],
            f"LoopMap dev: Chamfer Δ vs {ref_key} (cm)",
            lm_scenes,
            lm_data,
            False,
        ),
    ]:
        ref_mean = float(
            np.mean([data[ref_key][s]["headline"]["chamfer_cm"] for s in scenes])
        )
        deltas = []
        v0_tags = []
        for k, _ in ABLATION_VARIANTS:
            m = float(np.mean([data[k][s]["headline"]["chamfer_cm"] for s in scenes]))
            deltas.append(m - ref_mean)
            if check_v0:
                bd = data[k][BEDROOM]
                v0 = 100.0 * float((bd["error"][0][bd["valid_mask"][0]] > 10.0).mean())
                v0_tags.append(f"  (v0:{v0:.2f}%)")
            else:
                v0_tags.append("")

        colors = []
        for d in deltas:
            if d >= 0.02:
                colors.append("#d35400")
            elif d <= -0.02:
                colors.append("#c0392b")
            else:
                colors.append("#7f8c8d")

        ax.barh(y, deltas, color=colors, height=0.62)
        ax.axvline(0.0, color="black", lw=1.0)
        ax.axvspan(-0.02, 0.02, color="#bdc3c7", alpha=0.25, label="±0.02 cm tie band")
        lim = max(0.15, float(np.max(np.abs(deltas))) * 1.35)
        ax.set_xlim(-lim * 0.45, lim)
        for idx, (d, tag) in enumerate(zip(deltas, v0_tags, strict=True)):
            ha = "left" if d >= 0 else "right"
            off = 0.004 * lim if d >= 0 else -0.004 * lim
            ax.text(
                d + off,
                idx,
                f"{d:+.3f}{tag}",
                va="center",
                ha=ha,
                fontsize=8.5,
                fontweight="bold",
            )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Chamfer Δ (cm; positive = removing hurts)")
        ax.grid(axis="x", alpha=0.3)
        ax.legend(loc="lower right", fontsize=8.5)

    axes[0].set_yticks(y, [lbl for _, lbl in ABLATION_VARIANTS], fontsize=9.5)
    axes[0].invert_yaxis()
    fig.suptitle(
        "E102s Leave-One-Out Ablation on dev (orange: ≥ +0.02 cm, component earns its keep)",
        fontsize=12.5,
        fontweight="bold",
    )
    save_figure(fig, "e102s_ablation_bars.png")


def main() -> None:
    """Verify tests & caches, run E102s Phase 1 dev sweeps/ablations, and save report + figures."""
    # 1. Lint & unit tests
    run_step(
        [
            str(Path(sys.executable).parent / "ruff"),
            "check",
            "src/refinement/schur_ba.py",
            "tests/test_schur_ba.py",
        ]
    )
    run_step([sys.executable, "-m", "pytest", "tests/test_schur_ba.py", "-q"])

    # 2. Cache verification (zero RoMa v2 runtime)
    check_caches("configs/eval_hypersim.yaml", "configs/e102s_dev.yaml", "dev")
    check_caches("configs/eval_loopmap.yaml", "configs/e102s_loopmap_dev.yaml", "dev")

    # 3. Run scene_eval on DV dev & LoopMap dev
    out_dv = run_step(
        [
            sys.executable,
            "-m",
            "src.analysis.scene_eval",
            "--cfg",
            "configs/eval_hypersim.yaml",
            "--splits",
            "dev",
            "--dense-ba",
            "configs/e102s_dev.yaml",
        ],
        Path("runs/e102s_dev.log"),
    )
    out_lm = run_step(
        [
            sys.executable,
            "-m",
            "src.analysis.scene_eval",
            "--cfg",
            "configs/eval_loopmap.yaml",
            "--splits",
            "dev",
            "--dense-ba",
            "configs/e102s_loopmap_dev.yaml",
        ],
        Path("runs/e102s_loopmap_dev.log"),
    )
    run_dv = parse_run_dir(out_dv)
    run_lm = parse_run_dir(out_lm)
    Path("runs/e102s_phase1_runs.json").write_text(
        json.dumps({"dv_dev": run_dv, "lm_dev": run_lm}, indent=2)
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dv_sources = [
        ("Déjà View", run_dv, "Déjà View (all pixels)"),
        ("E102i", RUN_P_DEV, "E102i (baseline)"),
        ("E102r (g005)", RUN_Q_DEV, "schur_s2_g005"),
        ("e102s_a004", run_dv, "e102s_a004"),
        ("e102s_a008", run_dv, "e102s_a008"),
        ("e102s_a015", run_dv, "e102s_a015"),
        *[(k, run_dv, k) for k, _ in ABLATION_VARIANTS],
    ]
    lm_sources = [
        ("LoopMap raw", run_lm, "LoopMap (all pixels)"),
        ("E102r (g005)", RUN_R_LM_DEV, "schur_s2_g005"),
        ("e102s_a004", run_lm, "e102s_a004"),
        ("e102s_a008", run_lm, "e102s_a008"),
        ("e102s_a015", run_lm, "e102s_a015"),
        *[(k, run_lm, k) for k, _ in ABLATION_VARIANTS],
    ]

    dv_scenes, dv_data, dv_times = collect_split_data(dv_sources, "dev", device)
    lm_scenes, lm_data, lm_times = collect_split_data(lm_sources, "dev", device)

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
        print(f"Runs: dv_dev={run_dv}, lm_dev={run_lm}")
        print_summary_table(
            "E102s Phase 1 — DV dev (3 scenes)",
            dv_scenes,
            [lbl for lbl, _, _ in dv_sources],
            dv_data,
            dv_times,
            show_bedroom_views=True,
        )
        print_summary_table(
            "E102s Phase 1 — LoopMap dev (3 scenes)",
            lm_scenes,
            [lbl for lbl, _, _ in lm_sources],
            lm_data,
            lm_times,
            show_bedroom_views=False,
        )

        # Leave-one-out delta summary vs e102s_a008
        ref_dv = float(
            np.mean(
                [dv_data["e102s_a008"][s]["headline"]["chamfer_cm"] for s in dv_scenes]
            )
        )
        ref_lm = float(
            np.mean(
                [lm_data["e102s_a008"][s]["headline"]["chamfer_cm"] for s in lm_scenes]
            )
        )
        ref_v0 = 100.0 * float(
            (
                dv_data["e102s_a008"][BEDROOM]["error"][0][
                    dv_data["e102s_a008"][BEDROOM]["valid_mask"][0]
                ]
                > 10.0
            ).mean()
        )
        print(
            f"\n=== Leave-One-Out Deltas vs e102s_a008 (DV={ref_dv:.3f}, LM={ref_lm:.3f}, bed_v0={ref_v0:.2f}%) ==="
        )
        for key, desc in ABLATION_VARIANTS:
            m_dv = float(
                np.mean([dv_data[key][s]["headline"]["chamfer_cm"] for s in dv_scenes])
            )
            m_lm = float(
                np.mean([lm_data[key][s]["headline"]["chamfer_cm"] for s in lm_scenes])
            )
            bd = dv_data[key][BEDROOM]
            v0 = 100.0 * float((bd["error"][0][bd["valid_mask"][0]] > 10.0).mean())
            print(
                f"{key:20s} ({desc:26s}) | DV Δ: {m_dv - ref_dv:+.3f} cm | "
                f"LM Δ: {m_lm - ref_lm:+.3f} cm | bed v0 >10%: {v0:.2f}%"
            )

    REPORT_PATH.write_text(buf.getvalue())
    print(f"Saved report to {REPORT_PATH}", flush=True)

    # 4. Render 2 Phase-1 figures
    plot_dev_view0(
        dv_data,
        [
            ("E102i", "E102i"),
            ("E102r (g005)", "E102r (g005)"),
            ("e102s_a004", "e102s (sigma_a=0.04)"),
            ("e102s_a008", "e102s (sigma_a=0.08)"),
            ("e102s_a015", "e102s (sigma_a=0.15)"),
            ("abl_no_anchor", "abl_no_anchor"),
            ("abl_l2_anchor", "abl_l2_anchor"),
            ("abl_no_edge_weight", "abl_no_edge_weight"),
        ],
    )
    plot_ablation_bars(dv_scenes, dv_data, lm_scenes, lm_data, ref_key="e102s_a008")
    print("Wrote e102s_dev_view0.png and e102s_ablation_bars.png.", flush=True)


if __name__ == "__main__":
    main()
