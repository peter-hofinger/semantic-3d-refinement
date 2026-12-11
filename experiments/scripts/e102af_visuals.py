"""E102af: watch the joint solver work: loss curves, intermediate clouds, an animation.

Every Gauss-Newton step's cloud is aligned onto the ground truth by its own Sim(3), as
the evaluation does, and rendered from the same cameras in colour, gray shading and
distance to the ground truth. Writes `runs/e102af_visuals/<scene>_*`.

`uv run python -m experiments.scripts.e102af_visuals bedroom | living | lobby`
"""

import sys
import time
from dataclasses import replace
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import colormaps
from PIL import Image
from torch import Tensor

from experiments.scripts.e102ae_joint_map import solve
from experiments.scripts.e102ae_rethink import Case, evidence_snap, load_cases
from experiments.scripts.e102af_final import CFG
from experiments.scripts.e102af_selfcal import shared
from experiments.scripts.e102u_boil_snap import eval_cached
from src.analysis.render import headlight, splat
from src.analysis.scene_figures import ground_truth_points, render_cameras, unit_normals
from src.refinement.cameras import Cameras as RepoCameras

from resdba.matches import Matches  # isort: skip
from resdba.schur_ba import SparseProblem, se3_exp  # isort: skip

OUT = Path("runs/e102af_report")
NAMES = {"bedroom": "ai_006_007", "living": "ai_010_007", "lobby": "ai_044_001"}
VIEWS = (18, 0, 12, 6)
CAMERAS = ("dollhouse", "view 0, pulled back", "view 18, pulled back")
WORST = 10.0  # cm, top of the error scale
INK, MUTED, BLUE, ORANGE = "#1f1f1d", "#75736c", "#2a78d6", "#eb6834"


def scored(
    case: Case, pose: Tensor, depth: Tensor
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    """Scores, aligned points, camera centres and per-pixel distance in cm (NaN: no truth)."""
    rig = RepoCameras(case.cameras.k, pose.float())
    cache = replace(case.cache, cams=rig, d0=depth.float())
    scores, points, centres, accuracy = eval_cached(depth.float(), cache)
    error = np.full(points.shape[:3], np.nan)
    error[case.cache.inp.truth.pixels] = 100 * accuracy
    return scores, points, centres, error


def stages(case: Case) -> list[tuple[str, Tensor, Tensor, float, float]]:
    """(name, poses, depth, seconds, E) at the start, after every step and after the snap."""
    frames: list = []
    begin = time.perf_counter()

    def keep(pose: Tensor, delta: Tensor) -> None:
        torch.cuda.synchronize()
        depth = (case.depth.log() + delta).exp().cpu()
        frames.append(
            (f"step {len(frames)}", pose.clone(), depth, time.perf_counter() - begin)
        )

    frames.append(
        ("backbone", case.cameras.world_to_cam.double(), case.depth.cpu(), 0.0)
    )
    cams, depth, costs = solve(
        case.images, case.cameras, case.depth, case.matches, CFG, watch=keep
    )
    frames = [(*frame, cost) for frame, cost in zip(frames, costs, strict=True)]
    snapped = evidence_snap(case, cams, depth, mask="near", rounds=2)
    frames.append(
        ("edges snapped", cams.world_to_cam, snapped.cpu(), frames[-1][3], np.nan)
    )
    return frames


def two_stage_energy(case: Case) -> list[tuple[float, float]]:
    """(seconds, E) of ResDBA's Stage 1, the loop the joint solver replaces."""
    problem = SparseProblem(case.cameras, case.depth, case.matches, CFG)
    pose = case.cameras.world_to_cam.double()
    delta = torch.zeros_like(problem.log_depth0)
    begin, curve, damping = time.perf_counter(), [], 1e-3
    cost = problem.energy(pose, delta)[0]
    curve.append((0.0, cost))
    for _ in range(12):
        step_c, step_d = problem.solve(problem.linearize(pose, delta), damping)
        trial = pose.clone()
        trial[1:] = se3_exp(step_c[1:]) @ pose[1:]
        moved = delta + step_d
        new = problem.energy(trial, moved)[0]
        if new < cost:
            pose, delta, cost, damping = trial, moved, new, max(damping / 10, 1e-7)
        else:
            damping *= 10
        curve.append((time.perf_counter() - begin, cost))
    return curve


def clouds(
    case: Case, points: np.ndarray, centres: np.ndarray, error: np.ndarray
) -> np.ndarray:
    """One frame: colour, shading and error (rows) from every camera (columns)."""
    inputs = case.cache.inp
    rigs = render_cameras(inputs, (0, 18))
    focal = inputs.views.intrinsics[:, None, None, 0, 0]
    radii = 0.5 * np.linalg.norm(points - centres[:, None, None], axis=-1) / focal
    heat = colormaps["viridis"](np.clip(np.nan_to_num(error) / WORST, 0, 1))[..., :3]
    heat[np.isnan(error)] = 0.85

    def gpu(x: np.ndarray) -> Tensor:
        return (
            torch.from_numpy(np.ascontiguousarray(x.reshape(-1, *x.shape[3:])))
            .float()
            .cuda()
        )

    xyz, normals, size = gpu(points), gpu(unit_normals(points)), gpu(radii)
    ceiling = float(np.percentile(inputs.truth.points[:, 2], 98)) - 0.25
    open_top = xyz[:, 2] < ceiling
    rows = []
    for mode in ("colour", "shape", "error"):
        row = []
        for name in CAMERAS:
            camera, eye = rigs[name]
            colour = {
                "colour": lambda: gpu(inputs.views.images / 255.0),
                "shape": lambda e=eye: headlight(normals, xyz, e),
                "error": lambda: gpu(heat),
            }[mode]()
            drawn = open_top if name == "dollhouse" else torch.ones_like(open_top)
            row.append(splat(xyz[drawn], colour[drawn], size[drawn], camera))
        rows.append(np.concatenate(row, 1))
    return np.concatenate(rows, 0)


def styled(ax: plt.Axes) -> None:
    """Recessive axes."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c9c7c0")
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color="#e8e6df", lw=0.6)
    ax.set_axisbelow(True)


def curves(case: Case, frames: list, rows: list[dict], path: Path) -> None:
    """Energy and Chamfer per step, and the two solvers' energy against time."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), layout="constrained")
    steps = range(len(frames) - 1)
    energy = np.array([f[4] for f in frames[:-1]])
    axes[0].plot(steps, energy / 1e6, color=BLUE, lw=2, marker="o", ms=5)
    axes[0].set(
        title="Energy per Gauss-Newton step",
        xlabel="step",
        ylabel="energy, millions",
        ylim=(0, None),
    )
    cham = [r["chamfer_cm"] for r in rows]
    axes[1].plot(steps, cham[:-1], color=BLUE, lw=2, marker="o", ms=5)
    axes[1].scatter([len(frames) - 1], cham[-1:], s=45, color=ORANGE, zorder=3)
    axes[1].annotate(
        f"edges snapped, {cham[-1]:.2f}",
        (len(frames) - 1, cham[-1]),
        (-10, -3),
        textcoords="offset points",
        ha="right",
        fontsize=8,
        color=INK,
    )
    axes[1].annotate(
        f"backbone, {cham[0]:.2f}",
        (0, cham[0]),
        (8, 0),
        textcoords="offset points",
        fontsize=8,
        color=INK,
    )
    axes[1].set(
        title="Distance to the ground truth", xlabel="step", ylabel="Chamfer, cm"
    )
    ahead = np.array([(f[3], f[4]) for f in frames[:-1]])
    old = np.array(two_stage_energy(case))
    for curve, colour, name in (
        (ahead, BLUE, "cameras and dense depth together"),
        (old, ORANGE, "ResDBA Stage 1, cameras and matched depth"),
    ):
        gap = (curve[:, 1] - curve[:, 1].min()) / (curve[0, 1] - curve[:, 1].min())
        axes[2].plot(
            curve[:-1, 0],
            100 * gap[:-1],
            color=colour,
            lw=2,
            marker="o",
            ms=4,
            label=name,
        )
    axes[2].set(
        title="Share of the energy drop still to go",
        xlabel="seconds, RTX 3080",
        ylabel="% of own drop, log scale",
        yscale="log",
    )
    axes[2].legend(fontsize=7, frameon=False, loc="upper right")
    for ax in axes:
        styled(ax)
        ax.title.set(fontsize=10, color=INK, ha="left", position=(0, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def labelled(image: np.ndarray, text: str) -> Image.Image:
    """Frame with a title strip and a name per row."""
    height, width = image.shape[:2]
    fig = plt.figure(figsize=(width / 100, (height + 60) / 100), dpi=100)
    ax = fig.add_axes((0, 0, 1, height / (height + 60)))
    ax.imshow(image, interpolation="nearest")
    ax.axis("off")
    for row, name in enumerate(
        (
            "image colours",
            "gray shading: shape alone",
            f"distance to the ground truth, dark 0 to yellow {WORST:.0f} cm and more",
        )
    ):
        ax.text(
            10,
            row * height / 3 + 12,
            name,
            va="top",
            fontsize=10,
            color=INK,
            bbox={"fc": "white", "ec": "none", "alpha": 0.8, "pad": 2},
        )
    fig.text(0.008, 1 - 30 / (height + 60), text, va="center", fontsize=14, color=INK)
    fig.canvas.draw()
    out = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    return out


def views_figure(
    case: Case, errors: list[tuple[str, np.ndarray, float]], path: Path
) -> None:
    """Per-pixel distance of the four presentation views for a few stages."""
    fig, axes = plt.subplots(
        len(errors) + 1,
        len(VIEWS),
        figsize=(13, 2.5 * (len(errors) + 1)),
        layout="constrained",
    )
    for col, view in enumerate(VIEWS):
        axes[0, col].imshow(case.cache.inp.views.images[view])
        axes[0, col].set_title(f"view {view}", fontsize=9, color=INK)
        for row, (name, error, cham) in enumerate(errors, 1):
            shown = axes[row, col].imshow(
                error[view], cmap="viridis", vmin=0, vmax=WORST
            )
            axes[row, 0].set_ylabel(f"{name}\n{cham:.2f} cm", fontsize=9, color=INK)
    for ax in axes.flat:
        ax.set(xticks=[], yticks=[])
    fig.colorbar(
        shown,
        ax=axes[1:],
        shrink=0.5,
        label="distance to the ground truth, cm",
        extend="max",
    )
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    """Render one scene."""
    key = sys.argv[1]
    OUT.mkdir(parents=True, exist_ok=True)
    case = next(
        c for c in load_cases() if c.split == "DV" and NAMES[key] in c.cache.name
    )
    stored = torch.load(f"runs/e102af_final/{case.cache.name}_dejaview_k16.pt")
    case = replace(case, cameras=shared(case.cameras), stored=Matches(**stored))
    with torch.no_grad():
        frames = stages(case)
        rows, images, errors = [], [], []
        for name, pose, depth, seconds, _ in frames:
            scores, points, centres, error = scored(case, pose, depth.cuda())
            rows.append(scores)
            errors.append((name, error, scores["chamfer_cm"]))
            text = f"{key}: {name}   Chamfer {scores['chamfer_cm']:.2f} cm   {seconds:.1f} s"
            images.append(labelled(clouds(case, points, centres, error), text))
        truth = ground_truth_points(case.cache.inp)
        centres = case.cache.inp.views.cam_to_world[:, :3, 3]
        images.append(
            labelled(
                clouds(case, truth, centres, np.zeros(truth.shape[:3])),
                f"{key}: ground truth",
            )
        )
        curves(case, frames, rows, OUT / f"{key}_curves.png")
    views_figure(
        case, [errors[0], errors[1], errors[-2], errors[-1]], OUT / f"{key}_views.png"
    )
    for which in (0, 1, -3, -2, -1):
        images[which].save(OUT / f"{key}_cloud_{which % len(images):02d}.png")
    small = [
        i.resize((i.width // 2, i.height // 2), Image.Resampling.LANCZOS)
        for i in images
    ]
    lasting = [1200] + [700] * (len(small) - 3) + [1500, 1500]
    small[0].save(
        OUT / f"{key}.gif",
        save_all=True,
        append_images=small[1:],
        duration=lasting,
        loop=0,
    )
    print(
        key,
        [(f[0], round(r["chamfer_cm"], 3)) for f, r in zip(frames, rows, strict=True)],
    )


if __name__ == "__main__":
    main()
