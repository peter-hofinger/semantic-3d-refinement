"""E102l: E102f's Gaussian runs from Déjà View's and from LoopMap's points, side by side.

Reads two `e102f_run` folders (of the e102f branch) and prints, as means over dev's three
scenes, the held-out PSNR, SSIM and LPIPS of each arm, and per scene the fitted
Gaussians' held-out PSNR. The geometry fits' Chamfer is in each run's own log.

With a figure path as third argument it also draws the bedroom's views 18 and 6, both
held out: photograph, each backbone's point splat and fitted Gaussians.

  uv run python -m experiments.scripts.e102l_gaussians <Déjà View run> <LoopMap run>
"""

import json
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARMS = ("point splat", "initial Gaussians", "fitted Gaussians")


def load(run: Path, kind: str) -> dict[str, dict]:
    """Return scene -> that scene's `kind` record."""
    files = sorted(run.glob(f"*_{kind}.json"))
    assert len(files) == 3, f"{run}: {kind}"  # dev
    return {f.name[:10]: json.loads(f.read_text()) for f in files}


def figure(runs: dict[str, Path], out: Path) -> None:
    """Draw the bedroom's held-out presentation views, each with its PSNR in dB."""
    scene, test = (
        "ai_006_007_cam_00",
        [2, 6, 10, 14, 18],
    )  # configs/e102l_gaussians.yaml
    fig, axes = plt.subplots(2, 5, figsize=(19, 6), layout="constrained")
    for row, view in zip(axes, (18, 6), strict=True):
        i = test.index(view)
        columns = {}
        for label, run in runs.items():
            scores = json.loads((run / f"{scene}_novel.json").read_text())
            with np.load(run / f"{scene}_inputs.npz") as f:
                columns["photograph"] = (f["images"][view], None)
                splat = f["points"][i]
            with np.load(run / f"{scene}_novel.npz") as f:
                fitted = f["rgb"][view]
            for arm, image in (("point splat", splat), ("fitted Gaussians", fitted)):
                psnr = next(r["psnr"] for r in scores[arm] if r["view"] == view)
                columns[f"{label}, {arm}"] = (image, psnr)
        order = sorted(
            columns, key=lambda name: (name != "photograph", "fitted" in name)
        )
        for ax, name in zip(row, order, strict=True):
            image, psnr = columns[name]
            ax.imshow(image)
            ax.set_title(
                name if psnr is None else f"{name}: {psnr:.1f} dB", fontsize=11
            )
            ax.set_xticks([])
            ax.set_yticks([])
        row[0].set_ylabel(f"view {view} (held out)")
    fig.savefig(out, dpi=90, pil_kwargs={"quality": 92})
    plt.close(fig)


def main() -> None:
    """Print the comparison and draw it if a path is given."""
    runs = dict(zip(("Déjà View", "LoopMap"), map(Path, sys.argv[1:3]), strict=True))
    for label, run in runs.items():
        novel = load(run, "novel")
        for arm in ARMS:
            means = {
                k: np.mean([np.mean([v[k] for v in d[arm]]) for d in novel.values()])
                for k in ("psnr", "ssim", "lpips")
            }
            print(
                f"{label} | {arm} | " + " | ".join(f"{v:.3f}" for v in means.values())
            )
        per_scene = {
            s: round(float(np.mean([v["psnr"] for v in d["fitted Gaussians"]])), 2)
            for s, d in novel.items()
        }
        print(f"{label} | fitted held-out PSNR per scene {per_scene}")
    if len(sys.argv) > 3:
        figure(runs, Path(sys.argv[3]))


if __name__ == "__main__":
    main()
