"""E69g's slide: one val scene as ground truth, Déjà View, its confidence cut, our chain and its oracle.

Columns: the ground truth; Déjà View's pixels; their top half by Déjà View's confidence
(E57c's "confidence only"); the chain coarse (153 scenes) -> fine; the fine stage on the
ground truth's voxels (the chain's upper bound, grey). Rows: from above and from the
scene's debug views 0 and 10, pulled back (`render_cameras`); from above, points within
`CEILING_CUT` of the ceiling are left out, as in `render_figure`. Every cloud is put into the
ground truth's frame by Déjà View's own Umeyama fit, as `cloud_eval` scores it, and takes
the colour of its nearest Déjà View pixel (the ground truth its own). The grey number
under a title is that column's Chamfer on this scene from the given `cloud_eval` run.

uv run python experiments/scripts/e69g_slide.py configs/e69g_cloud_eval.yaml <run dir> <scene>
"""

import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from scipy.spatial import cKDTree

from experiments.scripts.e69a_renders import prepare
from src.analysis.cloud_eval import apply_alignment
from src.analysis.render import Camera, splat
from src.analysis.scene_eval import load_inputs
from src.analysis.scene_figures import CEILING_CUT, DEBUG_VIEWS, render_cameras
from src.evaluation.labeled import align_output
from src.refinement.multiview import points_from_rays

OUT = Path("experiments/figures")
SCALE = 2  # render at twice `render_cameras`' resolution for the projector
ORANGE, GREY = "#d9761c", "#8a8a8a"
COLUMNS = (  # title, cloud file (None: the pixels, cut or not), cloud_eval variant, colour
    ("Ground truth", "truth", None, "black"),
    ("Déjà View", None, "Déjà View", "black"),
    ("Déjà View,\ntop ½ by confidence", "dv-confidence-q0.5",
     "Déjà View, top 0.5 by confidence", "black"),
    ("Ours: coarse → fine", "e69g-chain-gen_n153_aug",
     "chain coarse (153 scenes) -> fine", ORANGE),
    ("Oracle voxels → fine", "e69g-oracle", "oracle parents -> fine", GREY),
)  # fmt: skip


def main() -> None:
    """Draw `experiments/figures/e69g_slide_<scene>.png`."""
    config, run, scene = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    raw = yaml.safe_load(config.read_text())
    scores = yaml.safe_load((run / "run.yaml").read_text())
    chamfer = {
        k: v["chamfer_cm"] for k, v in scores["splits"]["val"]["scenes"][scene].items()
    }
    inputs = load_inputs(raw, scene, torch.device("cpu"))
    pixels = points_from_rays(
        inputs.scene.depth.double(), inputs.scene.rays.double()
    ).numpy()
    flat = pixels.reshape(-1, 3)
    align = align_output(inputs.truth, pixels)[2]
    images = inputs.views.images.reshape(-1, 3) / 255.0
    ids = inputs.labels.instance_ids.reshape(-1).astype(np.int64)
    tree = cKDTree(flat, balanced_tree=False, compact_nodes=False)
    rng = np.random.default_rng(0)
    truth = inputs.truth
    clouds = []
    for _, file, _, _ in COLUMNS:
        if file == "truth":
            colors = inputs.views.images[truth.pixels] / 255.0
            clouds.append(prepare(truth.points, colors, truth.instance, rng))
            continue
        points = (
            flat
            if file is None
            else np.load(
                Path(raw["root"]) / scene / f"{file}_{raw['views']}_cloud.npz"
            )["points"].astype(np.float64)
        )
        near = tree.query(points, workers=-1)[1]
        clouds.append(
            prepare(apply_alignment(points, align), images[near], ids[near], rng)
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ceiling = np.percentile(truth.points[:, 2], 98) - CEILING_CUT
    cameras = [
        Camera(c.world_to_cam, c.k * np.array([SCALE, SCALE, 1])[:, None],
               (c.size[0] * SCALE, c.size[1] * SCALE))
        for c, _ in render_cameras(inputs, DEBUG_VIEWS).values()
    ]  # fmt: skip
    iw, gap, head = 3.0, 0.12, 0.85
    ih = iw * cameras[0].size[0] / cameras[0].size[1]
    width = len(COLUMNS) * iw + (len(COLUMNS) - 1) * gap
    height = head + len(cameras) * ih + (len(cameras) - 1) * gap
    fig = plt.figure(figsize=(width, height), facecolor="white")
    for c, ((title, _, variant, colour), cloud) in enumerate(
        zip(COLUMNS, clouds, strict=True)
    ):
        left = c * (iw + gap) / width
        for r, camera in enumerate(cameras):
            bottom = 1 - (head + r * (ih + gap) + ih) / height
            ax = fig.add_axes((left, bottom, iw / width, ih / height))
            shown = cloud["points"][:, 2] < (ceiling if r == 0 else np.inf)
            ax.imshow(
                splat(
                    torch.from_numpy(cloud["points"][shown]).float().to(device),
                    torch.from_numpy(cloud["rgb"][shown]).float().to(device),
                    torch.from_numpy(cloud["radius"][shown]).float().to(device),
                    camera,
                )
            )
            ax.axis("off")
        x = left + 0.5 * iw / width
        weight = "bold" if colour == ORANGE else "normal"
        fig.text(x, 1 - 0.44 / height, title, ha="center", va="bottom", fontsize=13,
                 color=colour, weight=weight, linespacing=1.0)  # fmt: skip
        number = "" if variant is None else f"{chamfer[variant]:.2f} cm Chamfer"
        fig.text(x, 1 - 0.48 / height, number, ha="center", va="top", fontsize=11,
                 color=GREY)  # fmt: skip
    fig.savefig(OUT / f"e69g_slide_{scene}.png", dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
