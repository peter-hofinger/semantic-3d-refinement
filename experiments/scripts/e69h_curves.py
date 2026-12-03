"""E69h's loss curves: the coarse stage with and without DINOv2 features, train and val BCE.

Left: val BCE, the mean over the 11 val scenes' full grids, every 2000 steps (`scores` in
the training log). Right: train BCE per step (one scene, one of the 48 symmetries),
smoothed by an exponential moving average over about 500 steps. Dashed: the
pre-registered bar, 0.058.

uv run python experiments/scripts/e69h_curves.py
"""

import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

RUNS = Path("runs/e69f")
BAR = 0.058
SERIES = (  # rung, label, colour (the dataviz palette's slots in order)
    ("gen_n40_aug", "no features, 40 scenes", "#2a78d6"),
    ("gen_n40_aug_dino_spread", "DINOv2 mean + spread, 40 scenes", "#eb6834"),
    ("gen_n40_aug_dino_stopped", "DINOv2 mean, 40 scenes (stopped)", "#1baf7a"),
    ("gen_n153_aug", "no features, 153 scenes", "#eda100"),
)  # fmt: skip


def val_curve(rung: str) -> tuple[np.ndarray, np.ndarray]:
    """Return the steps and mean val BCE of the full-grid evaluations in a rung's log."""
    path = RUNS / f"{rung}.log"
    rows = [json.loads(line) for line in path.read_text().splitlines()
            if line.startswith('{"step"')]  # fmt: skip
    return np.array([r["step"] for r in rows]), np.array(
        [r["val"]["bce"] for r in rows]
    )


def train_curve(rung: str) -> tuple[np.ndarray, np.ndarray]:
    """Return the steps and EMA-smoothed train BCE of a rung's TensorBoard events."""
    acc = EventAccumulator(str(RUNS / rung), size_guidance={"scalars": 0})
    acc.Reload()
    events = acc.Scalars("train/bce")
    steps = np.array([e.step for e in events])
    values = np.array([e.value for e in events])
    smooth, alpha, out = values[0], 1 / 500, []
    for v in values:
        smooth = (1 - alpha) * smooth + alpha * v
        out.append(smooth)
    return steps, np.array(out)


def main() -> None:
    """Draw `experiments/figures/e69h_curves.png`."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True, facecolor="white")
    for ax, curve, title in ((axes[0], val_curve, "Val BCE (11 scenes)"),
                             (axes[1], train_curve, "Train BCE (EMA ~500 steps)")):  # fmt: skip
        for rung, label, colour in SERIES:
            steps, values = curve(rung)
            ax.plot(steps, values, color=colour, lw=2, label=label,
                    marker="o" if curve is val_curve else None, ms=4)  # fmt: skip
        ax.axhline(BAR, color="#52514e", lw=1, ls="--")
        ax.text(20000, BAR - 0.0004, "bar 0.058", ha="right", va="top", fontsize=9,
                color="#52514e")  # fmt: skip
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_xlabel("step")
        ax.set_xlim(0, 20500)
        ax.grid(axis="y", color="#e5e5e2", lw=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("BCE (nats per voxel)")
    axes[0].set_ylim(0.05, 0.075)
    axes[0].legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout()
    fig.savefig("experiments/figures/e69h_curves.png", dpi=150, facecolor="white")


if __name__ == "__main__":
    main()
