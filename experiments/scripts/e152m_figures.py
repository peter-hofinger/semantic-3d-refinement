"""E152m's two figures, from runs/e152m (scores, .ply clouds, masks, Gemini answers).

`e152m_panoptic_cloud.png`: the dev office (ScanNet++ 7b6477cb95) as Déjà View's cloud
with the benchmark pipeline (arm 2), the full ResDBA pipeline (arm 5) and the ground
truth, each in image colours, class colours and instance colours, from one oblique
camera and one close camera, the same for every row.
`e152m_open_vocab.png`: the office's keyframes with open-vocabulary SAM 3 masks, its
V_scene, and per scene the listed object counts and Gemini's count MRA of each namer.

`uv run python -m experiments.scripts.e152m_figures`
"""

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from experiments.scripts.e130a_label_errors import STEM
from experiments.scripts.e130c_scannetpp import benchmark, vocabulary
from experiments.scripts.e152k_som import up_of
from experiments.scripts.e152m_unified import (
    DEV,
    OPEN,
    OUT,
    ROOT,
    keyframes,
    load_geometry,
    open_masks,
    summary,
    vocab_of,
)
from src.analysis.render import Camera, intrinsics, look_at, splat
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.segmentation.associate import gt_geometry

SCENE = "7b6477cb95"
FIGURES = Path("experiments/figures")
RADIUS = 0.006  # m, splat half-side
SIZE = (300, 400)  # rendered image, pixels
CUT = 0.8  # share of the floor-to-ceiling height kept, so the ceiling does not hide the room
ROWS = {
    "Déjà View (arm 2)": "2_dv_A_size",
    "ResDBA, full pipeline (arm 5)": "5_resdba_C_size_vote_prune",
}


def read_ply(path: Path) -> dict[str, np.ndarray]:
    """E152m's binary PLY: points, colours, instance and class ids."""
    raw = path.read_bytes()
    body = raw[raw.index(b"end_header\n") + len(b"end_header\n") :]
    rows = np.frombuffer(
        body,
        dtype=[
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("r", "u1"),
            ("g", "u1"),
            ("b", "u1"),
            ("i", "<i4"),
            ("c", "<i4"),
        ],
    )
    return {
        "points": np.stack([rows["x"], rows["y"], rows["z"]], 1).astype(np.float64),
        "rgb": np.stack([rows["r"], rows["g"], rows["b"]], 1) / 255,
        "instance": rows["i"].astype(np.int64),
        "class": rows["c"].astype(np.int64),
    }


def named_colours(names: list[str | None]) -> np.ndarray:
    """One colour per class name, the same in every row; light gray for none."""
    table = {
        n: np.random.default_rng(
            int(hashlib.sha256(n.encode()).hexdigest()[:8], 16)
        ).uniform(0.15, 0.95, 3)
        for n in set(names)
        if n
    }
    return np.array([table[n] if n else np.full(3, 0.85) for n in names])


def palette(ids: np.ndarray, seed: int) -> np.ndarray:
    """A fixed random colour per id, light gray for none (-1)."""
    top = int(ids.max(initial=0)) + 2
    colours = np.random.default_rng(seed).uniform(0.15, 0.95, (top, 3))
    colours[-1] = 0.85
    return colours[np.where(ids >= 0, ids, -1)]


def cameras(
    points: np.ndarray, up: np.ndarray, forward: np.ndarray, focus: np.ndarray
) -> list[Camera]:
    """An oblique camera on the room and a close one on `focus`."""
    k = intrinsics(SIZE[1], SIZE[0], 70.0)
    centre = np.median(points, 0)
    span = float(np.percentile(np.linalg.norm(points - centre, axis=1), 90))
    far = look_at(centre - 1.3 * span * forward + 1.2 * span * up, centre, up)
    near = look_at(focus - 1.0 * forward + 0.6 * up, focus, up)
    return [Camera(far, k, SIZE), Camera(near, k, SIZE)]


def render(points: np.ndarray, colours: np.ndarray, camera: Camera) -> np.ndarray:
    """One splat image on the GPU."""
    p = torch.from_numpy(points).cuda()
    c = torch.from_numpy(np.asarray(colours, np.float64)).cuda()
    return splat(
        p, c, torch.full((len(p),), RADIUS, device="cuda", dtype=p.dtype), camera
    )


def panoptic_cloud() -> None:
    """Three rows (arm 2, arm 5, truth) x (rgb, class, instance) x (room, close)."""
    views = Views.load(ROOT / SCENE / f"{STEM}.npz")
    gt = GroundTruth.load(ROOT / SCENE / f"gt_{STEM}.npz")
    valid = gt.depth > 0
    remap, things = vocabulary()
    names = benchmark(gt.classes, remap, things)
    order = sorted(set(names.values()))
    truth = {
        "points": gt_geometry(views, gt).world_points()[valid].astype(np.float64),
        "rgb": views.images[valid] / 255,
        "instance": gt.instance_ids[valid].astype(np.int64),
        "class": np.array(
            [
                order.index(names[i]) if i in names else -1
                for i in gt.instance_ids[valid].tolist()
            ]
        ),
    }
    clouds = {}
    for r, t in ROWS.items():
        cloud = read_ply(OUT / "ply" / f"{SCENE}__{t}.ply")
        known = json.loads((OUT / "lists" / f"{SCENE}__{t}.json").read_text())[
            "classes"
        ]
        cloud["names"] = [known[c] if c >= 0 else None for c in cloud["class"].tolist()]
        clouds[r] = cloud
    truth["names"] = [order[c] if c >= 0 else None for c in truth["class"].tolist()]
    clouds["Ground truth"] = truth
    up = up_of(views.cam_to_world)
    forward = views.cam_to_world[:, :3, 2].mean(0)
    forward -= (forward @ up) * up
    forward /= np.linalg.norm(forward)
    monitor = [i for i, n in names.items() if n == "monitor"]
    focus = truth["points"][np.isin(truth["instance"], monitor)].mean(0)
    cams = cameras(truth["points"], up, forward, focus)
    height = truth["points"] @ up
    floor, ceiling = np.percentile(height, [2, 98])
    cut = floor + CUT * (ceiling - floor)
    fig, axes = plt.subplots(3, 6, figsize=(24, 10.5))
    columns = ("image colour", "class", "instance")
    for row, (label, cloud) in enumerate(clouds.items()):
        below = cloud["points"] @ up < cut
        colours = (
            cloud["rgb"],
            named_colours(cloud["names"]),
            palette(cloud["instance"], 2),
        )
        for c, colour in enumerate(colours):
            for v, cam in enumerate(cams):
                ax = axes[row, 2 * c + v]
                ax.imshow(render(cloud["points"][below], colour[below], cam))
                ax.set_xticks([])
                ax.set_yticks([])
                if row == 0:
                    ax.set_title(
                        f"{columns[c]}, {'room' if v == 0 else 'close-up: monitor'}",
                        fontsize=11,
                    )
            axes[row, 0].set_ylabel(label, fontsize=11)
    fig.suptitle(
        "E152m, ScanNet++ dev office 7b6477cb95 (debug figure): every cloud after the protocol's Sim(3) onto the truth,"
        " same cameras, points above 80 % of the room height removed; class colours shared by name between rows, instance colours arbitrary per row.\n"
        "Look at: wall and desk edges (geometry), the monitor and desk objects (split vs merged instances), unlabelled light gray points.",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(FIGURES / "e152m_panoptic_cloud.png", dpi=110)
    plt.close(fig)


def open_vocab() -> None:
    """Office keyframes with open masks, V_scene, and per-scene counts and Gemini MRA."""
    s = summary()
    views = Views.load(ROOT / SCENE / f"{STEM}.npz")
    geos, _ = load_geometry(SCENE)
    frames = keyframes(geos["resdba"])[:4]
    seg = open_masks(SCENE)
    v = vocab_of(SCENE)
    fig = plt.figure(figsize=(22, 10))
    grid = fig.add_gridspec(2, 5)
    for k, i in enumerate(frames):
        ax = fig.add_subplot(grid[0, k])
        ids = seg.instance_ids[i]
        overlay = views.images[i] / 255
        colour = palette(ids, 3)
        mask = ids >= 0
        overlay[mask] = 0.45 * overlay[mask] + 0.55 * colour[mask]
        ax.imshow(overlay)
        for m in np.unique(ids[mask])[:40]:
            yy, xx = np.nonzero(ids == m)
            ax.text(
                xx.mean(),
                yy.mean(),
                seg.classes[int(m)],
                fontsize=6,
                ha="center",
                color="black",
                bbox={"facecolor": "white", "alpha": 0.6, "pad": 0.5, "lw": 0},
            )
        ax.set_title(f"keyframe {k + 1}: view {i}, SAM 3 with V_scene", fontsize=10)
        ax.axis("off")
    ax = fig.add_subplot(grid[0, 4])
    ax.axis("off")
    ax.text(
        0,
        1,
        "V_scene (one Gemini call, 8 keyframes)\n\nthings:\n"
        + ", ".join(v["things"])
        + "\n\nstuff:\n"
        + ", ".join(v["stuff"]),
        va="top",
        wrap=True,
        fontsize=10,
    )
    scores = {s_: json.loads((OUT / "score" / f"{s_}.json").read_text()) for s_ in DEV}
    x = np.arange(len(DEV))
    ax = fig.add_subplot(grid[1, :2])
    width = 0.27
    listed = {
        "truth (SoM-2D's instances)": [
            len(
                json.loads(Path("runs/e152h/e152h.json").read_text())["scenes"][d][
                    "lists"
                ]["truth"]
            )
            for d in DEV
        ],
        "benchmark vocabulary (arm 3)": [
            len(scores[d]["lists"]["3 resdba A size"]) for d in DEV
        ],
        "V_scene (open)": [len(scores[d]["lists"][OPEN]) for d in DEV],
    }
    for k, (label, n) in enumerate(listed.items()):
        ax.bar(x + (k - 1) * width, n, width, label=label)
    ax.set_xticks(x, DEV)
    ax.set_ylabel("objects in the list (>= 500 px)")
    ax.set_title("listed objects per dev scene")
    ax.legend(fontsize=9)
    ax = fig.add_subplot(grid[1, 2:])
    from experiments.scripts.e152m_unified import gemini_scores, rows  # noqa: PLC0415

    gem = gemini_scores(rows())
    arms = {
        "crop captions (E152h)": "crop",
        "Helium SoM-2D (E152k)": "som2d",
        "benchmark vocab., ResDBA (arm 3)": "3 resdba A size",
        "V_scene, ResDBA (open)": OPEN,
    }
    width = 0.2
    for k, (label, arm) in enumerate(arms.items()):
        vals = [100 * np.mean(gem[arm][d]["count"]) for d in DEV]
        ax.bar(
            x + (k - 1.5) * width, vals, width, label=f"{label}: {np.mean(vals):.1f}"
        )
    ax.set_xticks(x, DEV)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Gemini Helium count MRA (0-100)")
    ax.set_title(
        "count questions read by Gemini Helium (MINIMAL); crop and SoM-2D name true instances on true points"
    )
    ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2)
    fig.suptitle(
        f"E152m open vocabulary on the ScanNet++ dev scenes. Gate: open {s['gates']['B clause 1 (open >= som2d + 5)'][0]:.1f}"
        f" vs SoM-2D + 5 = {s['gates']['B clause 1 (open >= som2d + 5)'][1]:.1f}; look at what SAM 3 finds with the scene's own nouns.",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(FIGURES / "e152m_open_vocab.png", dpi=110)
    plt.close(fig)


def main() -> None:
    """Both figures."""
    panoptic_cloud()
    open_vocab()


if __name__ == "__main__":
    main()
