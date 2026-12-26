"""E150a: the paper's qualitative figures, one per room, from raw Déjà View to our labelled cloud.

On the same 20 photos and from one camera above the room, the ceiling cut away:

- *before*: Déjà View's points, SAM 3's linked masks painted onto them (E152n);
- *after*: refined by EB-ResDBA, labelled on the surface (E159), things renamed by the
  probe (E145a). Every point is drawn;
- *filtered*: the same without the points that hang in the air (`--filter-visible`), a
  dropped pixel counts as unlabelled in its label scores;
- *truth*: the true depth, drawn alike.

Columns: the points in the photographs' colours, each point's distance to the nearest
true point after one Sim(3), and the classes. Rooms: the presentation bedroom (dev) and
the ScanNet++ val room of the clearest gain, which `choose` finds from the stored scores
alone: the smallest sum of the ranks in the relative fall of Chamfer and in the rise of
PQ things from before to after.

`uv run python -m experiments.scripts.e150a_teaser choose`, `prepare <room>` for each
room (the bedroom's names need a GPU, they are the only ones not stored) and
`draw <room>`, which writes a WebP to
`experiments/figures` and a PDF for LaTeX to `runs/e150a`.
"""

import json
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np
import torch
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from experiments.scripts import e152n_table1 as t1
from experiments.scripts import e158_surface as e
from experiments.scripts import e158_surface_figures as f
from experiments.scripts.e145a_surface_names import path_of as named_path
from src.evaluation.labeled import nearest
from src.panoptic_surface import Settings, panoptic_surface, pinholes
from src.reconstruction.visible_points import visible_points
from src.refinement.cameras import lift
from src.segmentation.base import NO_INSTANCE, Segmentation

OUT = Path("runs/e150a")
RAW, REFINED = "Déjà View", "Déjà View + EB"
BEDROOM, CHOSEN = "ai_006_007_cam_00", "c4c04e6d6c"
ROOMS = {  # scene: split, title, photos shown, figure
    CHOSEN: ("val", "ScanNet++ val, c4c04e6d6c (real photos)", (0, 5, 10, 15), "e150a_scannetpp"),
    BEDROOM: ("dev", "Hypersim dev, ai_006_007 (rendered)", (18, 0, 12, 6), "e150a_bedroom"),
}  # fmt: skip
ROWS = ("Déjà View,\npainted masks", "ours", "ours,\nfiltered", "truth")
FAR = 10.0  # cm, where the colour scale of the distances ends
DISTANCE = LinearSegmentedColormap.from_list("cm", ["#e4e4e4", "#f0a08a", "#8f1414"])
CUTOUT = (0, (0.0, 0.0, 0.0), 60.0)  # room_of's second camera, not drawn


def choose() -> None:
    """Rank ScanNet++ val by both gains; the first line is the room to draw."""
    scenes = t1.scenes_of(t1.dataset("scannetpp"), "val")
    raw, new = (
        e.read(f"{e.OURS}, {x}", scenes)["chamfer"].ravel() for x in (RAW, REFINED)
    )
    old = e.read(f"{e.LIFTED}, {RAW}", scenes)["pq_th"].ravel()
    pq = np.array([scores_of(s)["pq_th"] for s in scenes])
    closer, better = 1 - new / raw, pq - old
    ranks = sum(np.argsort(np.argsort(-x)) for x in (closer, better))
    for i in np.lexsort((-better, ranks)):
        print(
            scenes[i], ranks[i], f"Chamfer {raw[i]:.2f} -> {new[i]:.2f}",
            f"PQ things {old[i]:.3f} -> {pq[i]:.3f}",
        )  # fmt: skip


def labels_path(scene: str) -> Path:
    """Where the labels of *after* are: E145a's, which has val only, or ours."""
    stored = named_path(scene, REFINED, "things")
    return stored if stored.is_file() else OUT / f"{scene}.npz"


def scores_of(scene: str) -> dict[str, float]:
    """The label scores of *after*."""
    return json.loads(labels_path(scene).with_suffix(".json").read_text())


def label(ctx: dict, scene: str, split: str) -> None:
    """Label a room as the pipeline does with `--refine --names`, and score it."""
    from src.segmentation.naming import Dino, Namer  # noqa: PLC0415 - loads DINOv3

    images, linked = (
        ctx["views"].images,
        Segmentation.load(e.linked_path(scene, REFINED)),
    )
    geometry = e.geometry_of(scene, split, REFINED)
    seg = panoptic_surface(images, geometry, linked, Settings.load()).segmentation
    probe = Path("runs/e145a/probes") / f"{e.data_of(scene).name}.npz"
    seg = Namer.load(probe)(seg, images, Dino())
    seg.save(OUT / f"{scene}.npz")
    (OUT / f"{scene}.json").write_text(json.dumps(e.label_scores(seg, ctx), indent=1))


def prepare(scene: str) -> None:
    """Store what is slow to compute: labels, filter, distances and their numbers."""
    split = ROOMS[scene][0]
    room = f.room_of(scene, split, *CUTOUT)
    ctx, truth = room.ctx, f.truth_cloud(room.ctx).points
    OUT.mkdir(parents=True, exist_ok=True)
    if not labels_path(scene).is_file():
        label(ctx, scene, split)
    distance = {}
    for arm in (RAW, REFINED):
        cloud = f.raw_cloud(scene, room, split, arm)
        distance[arm] = np.zeros(cloud.keep.shape, np.float32)
        distance[arm][cloud.keep] = 100 * nearest(truth, cloud.points)[0]
    depth, rig = pinholes(e.geometry_of(scene, split, REFINED))
    images = torch.from_numpy(ctx["views"].images).double() / 255
    keep, normals = (
        x.numpy() for x in visible_points(images, depth, rig, Settings.load().points)
    )
    seg = Segmentation.load(labels_path(scene))
    ids = np.where(keep, seg.instance_ids, NO_INSTANCE).astype(np.int32)
    got = e.label_scores(Segmentation(ids, seg.classes, seg.scores), ctx)
    np.savez_compressed(
        OUT / f"{scene}_drawn.npz", keep=keep, normals=normals.astype(np.float32),
        raw=distance[RAW], refined=distance[REFINED], miou=got["miou"], pq_th=got["pq_th"],
    )  # fmt: skip
    print(
        scene,
        f"kept {keep.mean():.3f}",
        {k: round(got[k], 3) for k in ("miou", "pq_th")},
    )


def rows_of(scene: str, room: f.Room) -> list[tuple]:
    """Before, after, filtered, truth: cloud, labels, distances, two lines of numbers."""
    ctx, split = room.ctx, ROOMS[scene][0]
    linked = Segmentation.load(e.linked_path(scene, RAW))
    painted = e.absorbed(linked, e.geometry_of(scene, split, RAW), ctx["valid"])
    seg, got = Segmentation.load(labels_path(scene)), scores_of(scene)
    stored = {k: float(v[0]) for k, v in e.read(f"{e.LIFTED}, {RAW}", [scene]).items()}
    chamfer = {
        k: float(e.read(k, [scene])["chamfer"][0])
        for k in (
            f"{e.OURS}, {RAW}",
            f"{e.OURS}, {REFINED}",
            f"{e.FILTERED}, {REFINED}",
        )
    }
    with np.load(OUT / f"{scene}_drawn.npz") as x:
        drawn = {k: x[k] for k in x.files}
    depth, rig = pinholes(e.geometry_of(scene, split, REFINED))
    points, eyes = lift(depth, rig).numpy(), rig.rotation_centre()[1].numpy()
    smooth = f.cloud_of(room, points, eyes, drawn["normals"].astype(np.float64))
    clouds = (
        f.raw_cloud(scene, room, split, RAW),
        f.raw_cloud(scene, room, split, REFINED),
        f.part_of(smooth, drawn["keep"]),
    )
    out = [
        (cloud, s, cm, (f"Chamfer {c:.2f} cm", f"mIoU {q['miou']:.2f}, PQ things {q['pq_th']:.2f}"))
        for cloud, s, cm, c, q in zip(
            clouds, (painted, seg, seg), (drawn["raw"], drawn["refined"], drawn["refined"]),
            chamfer.values(), (stored, got, drawn), strict=True,
        )
    ]  # fmt: skip
    eyes = ctx["views"].cam_to_world[:, :3, 3].astype(np.float64)
    truth = Segmentation(ctx["gt"].instance_ids, dict(ctx["gt"].classes))
    return [*out, (f.cloud_of(room, f.true_points(ctx), eyes), truth, None, None)]


def panels_of(
    room: f.Room, rows: list[tuple], names: list[dict], colour: dict[str, np.ndarray]
) -> list[list]:
    """Three images for each row, None where the truth has no distance."""
    camera, photo = room.cameras["whole room"], room.ctx["views"].images / 255
    out = []
    for (cloud, seg, cm, _), named in zip(rows, names, strict=True):
        table = {j: colour[n] for j, n in named.items()}
        far = None if cm is None else DISTANCE(np.clip(cm / FAR, 0, 1))[..., :3]
        paints = ((photo, 1.0), (far, 0.75), (f.painted(seg.instance_ids, table), 0.45))
        out.append([
            None if x is None else f.draw(cloud, x, room, camera, dark)
            for x, dark in paints
        ])  # fmt: skip
    return out


def draw(scene: str) -> None:
    """One room's page; the legend holds every class above 0.3 % of the pixels."""
    room = f.room_of(scene, ROOMS[scene][0], *CUTOUT)
    rows, data, share = rows_of(scene, room), room.ctx["data"], {}
    names = [
        {i: n for i, n in data.names(s.classes).items() if n in data.evaluated}
        for _, s, *_ in rows
    ]
    for (_, seg, *_rest), named in zip(rows, names, strict=True):
        for i, n in named.items():
            part = float((seg.instance_ids == i)[room.ctx["valid"]].mean())
            share[n] = share.get(n, 0.0) + part / len(rows)
    order = sorted(share, key=lambda n: (-share[n], n))
    colour = f.class_colours(order)
    legend = {n: colour[n] for n in order if share[n] > 0.003}
    images = panels_of(room, rows, names, colour)
    page(scene, room, images, [x[-1] for x in rows], legend)


def page(
    scene: str, room: f.Room, images: list[list], numbers: list[tuple | None],
    legend: dict[str, np.ndarray],
) -> None:  # fmt: skip
    """Lay out and save a figure, all sizes in inches."""
    _, title, photos, name = ROOMS[scene]
    legend |= {"no scored label": np.full(3, f.NOTHING)}
    gap, side, line, per, strip = f.GAP, 0.36, f.LINE, 6, 1.12
    wide = (f.WIDTH - strip - side - 4 * gap) / 3
    high, keys = wide * f.SIZE[0] / f.SIZE[1], -(-len(legend) // per)
    tall = 2 * line + 0.14 + len(ROWS) * (high + gap) + 0.06 + keys * line + 0.04
    sheet = plt.figure(figsize=(f.WIDTH, tall), dpi=f.DPI)

    def show(x: float, y: float, w: float, h: float, image: np.ndarray) -> None:
        ax = sheet.add_axes((x / f.WIDTH, (y - h) / tall, w / f.WIDTH, h / tall))
        ax.imshow(image, interpolation="lanczos", aspect="auto")
        ax.set(xticks=[], yticks=[])
        plt.setp(ax.spines.values(), color=f.RULE, linewidth=0.6)

    def write(x: float, y: float, text: str, **kw: object) -> None:
        sheet.text(
            x / f.WIDTH, y / tall, text, **{"va": "baseline", "ha": "center"} | kw
        )

    left = strip + gap + side
    middle = [left + i * (wide + gap) + wide / 2 for i in range(3)]
    y = tall - line
    write(0.0, y, title, ha="left", weight="bold")
    y -= line + 0.04
    heads = ("4 of 20 photos", "points", "distance to the truth", "classes")
    for x, head in zip((strip / 2, *middle), heads, strict=True):
        write(x, y, head)
    y -= 0.06
    each = (len(ROWS) * (high + gap) - 4 * gap) / 4
    for i, view in enumerate(photos):
        image = room.ctx["views"].images[view]
        h, w = image.shape[:2]
        crop = round(h * strip / each)
        start = max((w - crop) // 2, 0)
        show(0, y - i * (each + gap), strip, each, image[:, start : start + crop])
    for row, label_of, texts in zip(images, ROWS, numbers, strict=True):
        write(strip + gap + side / 2, y - high / 2, label_of, rotation=90, va="center")
        for i, (x, image) in enumerate(zip(middle, row, strict=True)):
            if image is None:
                bar(sheet, (x - 0.35 * wide, y - 0.45 * high, 0.7 * wide), tall)
                continue
            show(x - wide / 2, y, wide, high, image)
            if texts and i > 0:
                box = {
                    "facecolor": "white",
                    "edgecolor": "none",
                    "pad": 1.5,
                    "alpha": 0.85,
                }
                write(x + wide / 2 - 0.05, y - high + 0.06, texts[i - 1],
                      ha="right", fontsize=8, bbox=box)  # fmt: skip
        y -= high + gap
    y -= 0.04
    for i, (kind, paint) in enumerate(legend.items()):
        x, at = i % per * f.WIDTH / per, y - (i // per + 1) * line + 0.03
        sheet.add_artist(Rectangle(
            (x / f.WIDTH, at / tall), 0.13 / f.WIDTH, 0.11 / tall,
            color=paint, transform=sheet.transFigure,
        ))  # fmt: skip
        write(x + 0.18, at, kind, ha="left")
    sheet.savefig(OUT / f"{name}.pdf", dpi=f.DPI)
    f.save(sheet, f"{name}.webp")


def bar(sheet: plt.Figure, at: tuple[float, float, float], tall: float) -> None:
    """The colour scale of the distances; at is left, bottom and width."""
    x, y, w = at
    ax = sheet.add_axes((x / f.WIDTH, y / tall, w / f.WIDTH, 0.1 / tall))
    norm = mpl.colors.Normalize(0, FAR)
    scale = mpl.cm.ScalarMappable(norm, DISTANCE)
    ticks = sheet.colorbar(scale, cax=ax, orientation="horizontal", ticks=[0, 5, 10])
    ticks.ax.set_xticklabels(["0", "5", "≥ 10 cm"])
    ticks.outline.set_edgecolor(f.RULE)


def main() -> None:
    """Run one command."""
    {"choose": choose, "prepare": prepare, "draw": draw}[sys.argv[1]](*sys.argv[2:])


if __name__ == "__main__":
    main()
