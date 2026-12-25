"""E161c's close-ups: LoopMap, its filter, E161b's best and Self-Snap beside the truth.

`uv run python -m experiments.scripts.e161c_figures <command>`, into runs/e161_mda/e161c,
drawn as E161b's: `blind` (columns A to D, the key only in `blind_key.json`), `patch`
(photograph, depth before and after, what moved, truth) and `final`.
"""

import sys

import numpy as np
from matplotlib import pyplot as plt

from experiments.scripts import e161b_figures as f
from experiments.scripts import e161c_self_snap as m

f.OUT = m.b.x.OUT / "e161c"
PATCHES = {  # name: scene, view, rows, columns
    "bedroom, view 18, the arch": (m.b.BEDROOM, 18, (190, 310), (280, 430)),
    "bedroom, view 18, inner bars": (m.b.BEDROOM, 18, (225, 285), (330, 405)),
}
FINAL = {
    "LoopMap": "LoopMap\nfull cloud",
    "LoopMap, filtered": "LoopMap\n--filter-visible",
    m.SELF: "Self-Snap, 100 % of the points kept\nno extra network",
}


CAPTION = (
    "Look at the wall right of the rear monitor and the floor beside the arch: Self-Snap has far fewer stray points "
    "than LoopMap, and arch and plant stay.\nThe gaps between the bars are still full of crumbs. The filter is "
    "cleanest and loses the arch and most of the plant. Numbers are of the whole room above them;\n"
    "at edges: within 3 px of a jump of the true depth. "
    "Instances have the colour of the true one they cover best; gray: no label."
)


def patch(patches: dict[str, tuple], file: str) -> None:
    """Photograph, LoopMap, Self-Snap, where it moved and by how much, truth."""
    fig, axes = plt.subplots(
        len(patches), 5, figsize=(30, 5.2 * len(patches)), layout="constrained"
    )
    for line, (what, (scene, view, rows, cols)) in zip(
        axes, patches.items(), strict=True
    ):
        at = (view, slice(*rows), slice(*cols))
        _, depth, rig, images = m.inputs(scene)
        after = m.self_snap(depth, rig, images, m.Snap())
        gt = m.b.x.e.context(scene, "dev")["gt"].depth[view]
        old = depth[view].cpu().numpy()
        metres = np.median((gt / old)[gt > 0])
        old, new = (metres * d[at].cpu().numpy() for d in (depth, after))
        true = np.where(gt > 0, gt, np.nan)[at[1:]]
        low, high = np.nanpercentile(np.stack((old, new, true)), (1, 99))
        moved = np.where(new != old, new - old, np.nan)
        line[0].imshow(images[at].cpu().numpy(), interpolation="nearest")
        line[0].set_title(what, fontsize=18)
        for ax, image, head in zip(line[[1, 2, 4]], (old, new, true), ("LoopMap", "Self-Snap", "true depth"), strict=True):  # fmt: skip
            shown = ax.imshow(image, cmap="turbo", vmin=low, vmax=high, interpolation="nearest")  # fmt: skip
            ax.set_title(head, fontsize=18)
        delta = line[3].imshow(moved, cmap="coolwarm", vmin=low - high, vmax=high - low, interpolation="nearest")  # fmt: skip
        line[3].set_title("moved by; white: untouched", fontsize=18)
        fig.colorbar(delta, ax=line[3], label="m, blue: nearer", shrink=0.8)
        fig.colorbar(shown, ax=line[4], label="depth (m)", shrink=0.8)
    for ax in axes.flat:
        ax.set(xticks=[], yticks=[])
    fig.savefig(f.OUT / file, dpi=90)


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "blind":
        f.blind(list(m.ROWS), "blind")
    elif command == "patch":
        patch(PATCHES, "patch.png")
    else:
        assert command == "final", command
        f.final(FINAL, CAPTION, "e161c_self_snap.png")
