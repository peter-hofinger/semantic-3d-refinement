"""E161b's close-ups: LoopMap, its filter and three fusions beside the truth.

`uv run python -m experiments.scripts.e161b_figures <command>`, into runs/e161_mda/e161b:

- `frame`: the four close-ups of the truth alone, to choose the cameras by;
- `blind`: the same with five methods in columns A to E, in one random order that is
  written to `blind_key.json` and printed nowhere, and the truth on the right;
- `again`: a second such look, with the refined splice and under a key of its own;
- `patch`: photograph, LoopMap's, MDA's, the fused and the true depth of two patches;
- `final`: LoopMap, its filter, the best fusion and the truth with every number.

Drawn as in `e161_mda_figures`: every cloud by one Sim(3) onto the truth, one square of
1.5 input pixels per point, no antialiasing so that single points stay visible.
"""

import json
import secrets
import sys
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import torch
from matplotlib import pyplot as plt
from PIL import Image, ImageDraw, ImageFont

from experiments.scripts import e161_mda_figures as g
from experiments.scripts import e161b_fusion as b
from src.analysis import render

OUT = b.x.OUT / "e161b"
TRUTH = "GT depth (drawn alike)"
SHOTS = {  # file: scene, view, step aside in m, field of view, turn right and down
    "blind_01_bedframe": (b.BEDROOM, 18, (0.15, -0.1, 0.0), 26.0, (16, 13)),
    "blind_02_bedroom_wide": (b.BEDROOM, 19, (0.2, -0.1, 0.0), 46.0, (-4, 4)),
    "blind_03_office_monitors": ("7b6477cb95", 17, (0.15, -0.1, 0.0), 52.0, (0, 8)),
    "blind_04_living_plant": ("5942004064", 18, (0.15, -0.1, 0.0), 60.0, (-20, 2)),
}
PATCHES = (  # scene, view, rows, columns, what
    ("5942004064", 8, (150, 222), (95, 190), "flat 5942004064, view 8"),
    (b.BEDROOM, 18, (190, 310), (280, 430), "bedroom, view 18, the arch"),
)
FINAL = {  # row: its column's head
    "LoopMap": "LoopMap\nfull cloud",
    "LoopMap, filtered": "LoopMap\n--filter-visible",
    b.REFINED: "best fusion, 100 % of the points kept\nMDA spliced where views agree",
}
TITLES = {
    "blind_01_bedframe": "bedroom ai_006_007 (Hypersim)",
    "blind_03_office_monitors": "office 7b6477cb95 (ScanNet++ dev)",
    "blind_04_living_plant": "flat 5942004064 (ScanNet++ dev)",
}
CAPTION = (
    "Look at the monitors and the wall behind the plant: the fusion has fewer stray points than LoopMap, "
    "but not few, and the bars of the bed are no clearer.\nThe filter is cleanest and loses the arch and "
    "most of the plant. Numbers are of the whole room above them; edges: within 3 px of a jump of the true depth.\n"
    "Instances have the colour of the true one they cover best; gray: no label."
)
HEAD, GAP = 60, 8  # pixels
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def shown(name: str, arms: list[str]) -> list[list[np.ndarray]]:
    """Two rows of a close-up, photographs' colours and instances, the truth last."""
    torch.set_num_threads(3)
    scene, *shot = SHOTS[name]
    g.f.SIZE, g.f.OVER, render.MAX_RADIUS = (660, 880), 1, 12
    g.f.ROOMS[scene] = ("dev", scene, *shot[:3])
    ctx = b.x.e.context(scene, "dev")
    return g.panels(scene, arms, [g.camera(ctx, *shot)], labels=True)


def strip(rows: list[list[np.ndarray]], heads: list[str]) -> Image.Image:
    """Panels pixel for pixel under their heads."""
    high, wide = rows[0][0].shape[:2]
    page = Image.new("RGB", (
        len(heads) * (wide + GAP) - GAP, HEAD + len(rows) * (high + GAP) - GAP,
    ), "white")  # fmt: skip
    pen, font = ImageDraw.Draw(page), ImageFont.truetype(FONT, 40)
    for j, head in enumerate(heads):
        pen.text((j * (wide + GAP) + 12, 6), head, fill="black", font=font)
        for i, row in enumerate(rows):
            image = Image.fromarray((255 * row[j]).round().astype(np.uint8))
            page.paste(image, (j * (wide + GAP), HEAD + i * (high + GAP)))
    return page


def every(
    arms: list[str], names: Iterable[str] = SHOTS
) -> dict[str, list[list[np.ndarray]]]:
    """The close-ups, one process each."""
    with ProcessPoolExecutor(len(SHOTS), mp_context=get_context("spawn")) as pool:
        jobs = {n: pool.submit(shown, n, arms) for n in names}
        return {n: job.result() for n, job in jobs.items()}


def frame() -> None:
    """The truth of every close-up."""
    rows = [[r[0] for r in rows] for rows in every([]).values()]
    strip([list(x) for x in zip(*rows, strict=True)], list(SHOTS)).save(
        OUT / "frame.png"
    )


def blind(arms: list[str], stem: str) -> None:
    """Every close-up with the methods in one random order, its key in a file."""
    letters = "ABCDE"[: len(arms)]
    secrets.SystemRandom().shuffle(arms)
    key = json.dumps(dict(zip(letters, arms, strict=True)))
    (OUT / f"{stem}_key.json").write_text(key)
    for name, rows in every(arms).items():
        path = OUT / f"{name.replace('blind', stem)}.png"
        strip(rows, [*letters, TRUTH]).save(path)


def numbers(row: str, scenes: list[str]) -> str:
    """The scores of a row, a mean over the rooms, in three lines."""
    got = b.rows_of(row, scenes)
    r = {k: np.mean([one[k] for one in got]) for k in b.COLUMNS if k in got[0]}
    return (
        f"Chamfer {r['chamfer']:.2f} cm    F@2cm {r['f2']:.1f} %    "
        f"normals {r['normal']:.1f}°\n"
        f"flying {r['flying']:.2f} %    at edges {r['edge flying']:.1f} %    "
        f"edges found {r['edge found']:.1f} %\n"
        f"PQ things {r['pq_th']:.3f}    CA-PQ {r['pq_agnostic']:.3f}    "
        f"kept {r['kept']:.0f} %"
    )


def final(columns: dict[str, str], caption: str, file: str) -> None:
    """The labelled page: three close-ups, their rooms' numbers, the dev means."""
    names = [n for n in SHOTS if "wide" not in n]
    drawn = every(list(columns), names)
    fig, axes = plt.subplots(6, 4, figsize=(36, 45.5), layout="constrained")
    for i, name in enumerate(names):
        scene = SHOTS[name][0]
        for line, row, side in zip(
            axes[2 * i : 2 * i + 2], drawn[name], ("RGB", "instances"), strict=True
        ):
            line[0].set_ylabel(f"{TITLES[name]}\n{side}", fontsize=24)
            for ax, image in zip(line, row, strict=True):
                ax.imshow(image, interpolation="nearest")
                ax.set(xticks=[], yticks=[])
        for ax, arm in zip(axes[2 * i + 1], columns, strict=False):
            ax.set_xlabel(numbers(arm, [scene]), fontsize=19)
    for ax, head in zip(axes[0], [*columns.values(), TRUTH], strict=True):
        ax.set_title(head, fontsize=28, weight="bold")
    dev = b.x.scenes_of("scannetpp")
    means = "\n".join(
        f"{head.replace(chr(10), ' ')}: " + numbers(arm, dev).replace("\n", "    ")
        for arm, head in columns.items()
    )
    text = f"{caption}\n\nMeans over the 5 ScanNet++ dev rooms\n{means}"
    fig.supxlabel(text, fontsize=21)
    fig.savefig(OUT / file, dpi=100)


def patch() -> None:
    """Photograph, LoopMap, MDA, both splices, the band, truth of `PATCHES`, in metres."""
    fig, axes = plt.subplots(len(PATCHES), 6, figsize=(30, 9.6), layout="constrained")
    for line, (scene, view, rows, cols, what) in zip(axes, PATCHES, strict=True):
        given, depth, mode, every = b.inputs(scene)
        at = (view, slice(*rows), slice(*cols))
        fused, band = b.splice(depth, mode, every, b.Splice())
        better = b.vouched(fused, depth, b.on_gpu(given))
        gt = b.x.e.context(scene, "dev")["gt"].depth[view]
        level = (depth[view] / mode[view]).median()
        maps = [a[at].cpu().numpy() for a in (depth, level * mode, fused, better)]
        metres = np.median((gt / depth[view].cpu().numpy())[gt > 0])
        maps = [metres * m for m in maps]
        maps.append(np.where(gt > 0, gt, np.nan)[at[1:]])
        low, high = np.nanpercentile(np.stack(maps), (1, 99))
        heads = ["LoopMap", "MDA's mode, one scale per view", "spliced; red: band", "spliced where views agree", "true depth"]  # fmt: skip
        line[0].imshow(b.x.views_of(scene).images[at], interpolation="nearest")
        line[0].set_title(what, fontsize=16)
        for ax, image, head in zip(line[1:], maps, heads, strict=True):
            shown = ax.imshow(image, cmap="turbo", vmin=low, vmax=high, interpolation="nearest")  # fmt: skip
            ax.set_title(head, fontsize=16)
        edge = band[at].cpu().numpy().astype(float)
        line[3].contour(edge, levels=[0.5], colors="red", linewidths=1.2)
        fig.colorbar(shown, ax=line, label="depth (m)", shrink=0.8)
    for ax in axes.flat:
        ax.set(xticks=[], yticks=[])
    fig.savefig(OUT / "patch.png", dpi=90)


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "blind":
        blind([r for r in b.ROWS if r != b.REFINED], "blind")
    elif command == "again":
        blind(["LoopMap", b.SNAP_DAV2, b.SPLICE, b.REFINED], "again")
    elif command == "final":
        final(FINAL, CAPTION, "e161b_loopmap_mda_fusion.png")
    else:
        {"frame": frame, "patch": patch}[command]()
