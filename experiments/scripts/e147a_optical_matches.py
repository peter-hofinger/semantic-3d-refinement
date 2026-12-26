"""E147a: dropping the matches on mirrors and windows, by their labels, before ResDBA solves.

A match on a reflection or on what is behind glass triangulates to a point off the
labelled surface. Labels say where such pixels are, so here semantics would help
geometry. The matches of ResDBA v0.2 (release 774fa91) are computed once per room and
solved under several choices of which to drop; nothing else changes:

- *all*: none dropped, v0.2 as released;
- *true*: those with an end on a pixel of the true class mirror or window;
- *SAM 3*: the same by SAM 3's masks;
- *random*: as many as *true*, drawn uniformly (seed 147);
- *flipped*: by the true mask mirrored left to right, as large and as compact as
  *true* but on other things.

Rooms: every Hypersim train room in which a true mirror covers at least 2 % of a view,
and as many in which only a window does, drawn with seed 147. ScanNet++ cannot judge
this: its laser sees through glass and into mirrors (E152a). Scores after one Sim(3):
Chamfer, F@5cm, AUC@3 and the median error on the mirror and window pixels and within
16 px around them.

`uv run python -m experiments.scripts.e147a_optical_matches choose <folder of rooms>`
lists them in runs/e147a/rooms.txt, `run <folder> ...` writes runs/e147a/<room>.json (GPU;
ResDBA and RoMa v2 on the path), `table` reads them and `figure` draws them.
"""

import json
import sys
import time
from pathlib import Path

import matplotlib as mpl
import numpy as np
import torch
import yaml
from resdba.cameras import Cameras
from resdba.config import ResDBAConfig
from resdba.matches import Matches
from resdba.pipeline import match_views, one_camera
from resdba.pipeline import refine as resdba
from resdba.priors import fit_to_depth, load_depth_anything, relative_inverse_depth
from resdba.roma import load_roma
from scipy.ndimage import binary_dilation
from scipy.stats import binomtest

from experiments.scripts.e130a_label_errors import STEM
from src.analysis.scene_eval import git_hash
from src.evaluation.labeled import (
    align_output,
    ground_truth_cloud,
    nearest_distances,
    pose_auc,
    surface_scores,
    threshold_scores,
)
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.panoptic_surface import pinholes
from src.refinement import cameras as pinhole
from src.segmentation.base import Segmentation

OUT = Path("runs/e147a")
FIGURE = Path("experiments/figures/e147a_optical_matches.jpg")
SEGMENTS = f"sam3image-nyu40-t0.3_{STEM}.npz"
OPTICAL = ("mirror", "window")
LEAST, SEED, AROUND = 0.02, 147, 16
ARMS = ("all", "true", "SAM 3", "random", "flipped")
KEYS = ("chamfer", "f5", "auc3", "inside", "around")


def mask_of(
    ids: np.ndarray, classes: dict[int, str], names: tuple[str, ...]
) -> np.ndarray:
    """Pixels (V, H, W) whose segment has one of the names."""
    return np.isin(ids, [i for i, c in classes.items() if c in names])


def touching(matches: Matches, mask: torch.Tensor) -> torch.Tensor:
    """Which matches (M,) start or end on the mask (V, H, W)."""
    height, width = mask.shape[1:]
    u, v = matches.uv_i.unbind(-1)
    end = matches.uv_j.round().long()
    x, y = end[:, 0].clamp(0, width - 1), end[:, 1].clamp(0, height - 1)
    return mask[matches.view_i, v, u] | mask[matches.view_j, y, x]


def kept(matches: Matches, drop: torch.Tensor) -> Matches:
    """The matches that are not dropped."""
    assert drop.dtype == torch.bool and drop.shape == (len(matches),), drop.shape
    parts = ("view_i", "view_j", "uv_i", "uv_j", "precision")
    return Matches(*(getattr(matches, p)[~drop] for p in parts))


def scores(
    points: np.ndarray, poses: np.ndarray, views: Views, gt: GroundTruth, zones: dict
) -> dict[str, float]:
    """Distances in cm after one Sim(3) of the points (V, H, W, 3), and AUC@3."""
    cloud = ground_truth_cloud(
        gt.depth, gt.instance_ids, gt.classes, views.intrinsics, views.cam_to_world
    )
    at, _, _ = align_output(cloud, points)
    there, back = (
        nearest_distances(cloud.points, at),
        nearest_distances(at, cloud.points),
    )
    own = 100 * np.linalg.norm(at - cloud.points, axis=1)
    return {
        "chamfer": surface_scores(there, back)["chamfer_cm"],
        "f5": 100 * threshold_scores(there, back)["fscore_5cm"],
        "auc3": pose_auc(poses, views.cam_to_world)["pose_auc_3"],
        **{k: float(np.median(own[z[cloud.pixels]])) for k, z in zones.items()},
    }


def room(folder: Path, roma: torch.nn.Module, prior_net: object) -> dict | None:
    """Every arm of one room, None if it shows too little mirror and window."""
    gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
    true = mask_of(gt.instance_ids, gt.classes, OPTICAL) & (gt.depth > 0)
    share = {
        c: float(mask_of(gt.instance_ids, gt.classes, (c,)).mean((1, 2)).max())
        for c in OPTICAL
    }
    if max(share.values()) < LEAST:
        return None
    views, device = Views.load(folder / f"{STEM}.npz"), torch.device("cuda")
    masks = Segmentation.load(folder / SEGMENTS)
    guess = mask_of(masks.instance_ids, masks.classes, OPTICAL)
    depth, rig = pinholes(Geometry.load(folder / f"dejaview_k16_{STEM}.npz"))
    images = torch.from_numpy(views.images).to(device).float() / 255
    depth, k, pose = (x.to(device) for x in (depth, *rig))
    cfg, start = ResDBAConfig(), time.perf_counter()
    shared = Cameras(one_camera(k, *depth.shape[1:]), pose)
    matches = match_views(images, depth, shared, cfg, roma).to(device)
    prior = fit_to_depth(relative_inverse_depth(images, prior_net), depth)
    seconds = {"matches and prior": time.perf_counter() - start}
    on = {
        "true": touching(matches, torch.from_numpy(true).to(device)),
        "SAM 3": touching(matches, torch.from_numpy(guess).to(device)),
        "flipped": touching(
            matches, torch.from_numpy(true[:, :, ::-1].copy()).to(device)
        ),
    }
    order = torch.randperm(len(matches), generator=torch.Generator().manual_seed(SEED))
    on["random"] = torch.zeros(len(matches), dtype=torch.bool, device=device)
    on["random"][order[: int(on["true"].sum())].to(device)] = True
    on["all"] = torch.zeros_like(on["random"])
    ring = np.stack([binary_dilation(m, iterations=AROUND) for m in true]) & ~true
    zones = {"inside": true, "around": ring}
    raw = pinhole.lift(depth, pinhole.Cameras(k, pose)).cpu().numpy()
    poses = torch.linalg.inv(pose).cpu().numpy()
    arms = {"Déjà View": scores(raw, poses, views, gt, zones)}
    start = time.perf_counter()
    for arm in ARMS:
        out = resdba(
            images,
            depth,
            k,
            pose,
            cfg,
            matches=kept(matches, on[arm]),
            prior_depth=prior,
        )
        points = pinhole.lift(out.depth, pinhole.Cameras(out.k, out.world_to_cam))
        poses = torch.linalg.inv(out.world_to_cam).cpu().numpy()
        arms[arm] = scores(points.cpu().numpy(), poses, views, gt, zones)
    seconds["solves and scores"] = time.perf_counter() - start
    hit = float((guess & true).sum() / max((guess | true).sum(), 1))
    return {
        "git": git_hash(), "share": share, "iou of SAM 3": hit, "matches": len(matches),
        "dropped": {a: float(d.float().mean()) for a, d in on.items()},
        "seconds": seconds, "arms": arms,
    }  # fmt: skip


def held_out() -> set[str]:
    """The rooms of the splits that this experiment does not use."""
    splits = yaml.safe_load(Path("configs/hypersim.yaml").read_text())["splits"]
    return {
        f"{s}_{c}"
        for k in ("dev", "val", "test", "stress")
        for s, c in splits[k].items()
    }


def choose(root: Path) -> None:
    """List the rooms of the experiment, from their true labels alone."""
    held, found = held_out(), {c: [] for c in OPTICAL}
    for folder in sorted(root.iterdir()):
        truth = folder / f"gt_{STEM}.npz"
        if folder.name in held or not truth.is_file():
            continue
        gt = GroundTruth.load(truth)
        for c in OPTICAL:  # a room with both counts as a mirror room
            if mask_of(gt.instance_ids, gt.classes, (c,)).mean((1, 2)).max() >= LEAST:
                found[c].append(folder)
                break
    drawn = np.random.default_rng(SEED).permutation(len(found["window"]))
    rooms = found["mirror"] + [
        found["window"][i] for i in sorted(drawn[: len(found["mirror"])])
    ]
    print({c: len(x) for c, x in found.items()}, len(rooms), "chosen")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "rooms.txt").write_text("\n".join(map(str, rooms)) + "\n")


def run(folders: list[Path]) -> None:
    """Every room without a result."""
    roma, prior_net = load_roma(), load_depth_anything(torch.device("cuda"))
    OUT.mkdir(parents=True, exist_ok=True)
    for folder in folders:
        path = OUT / f"{folder.name}.json"
        if path.is_file():
            continue
        row = room(folder, roma, prior_net)
        path.write_text(json.dumps(row, indent=1))
        if row:
            print(
                folder.name, {k: round(v, 1) for k, v in row["seconds"].items()},
                {a: round(v["chamfer"], 2) for a, v in row["arms"].items()}, flush=True,
            )  # fmt: skip


def paired(new: np.ndarray, old: np.ndarray) -> str:
    """Mean difference (standard error), its median, rooms down / up and the sign test."""
    d = (new - old)[np.isfinite(new - old)]
    down, up = int((d < 0).sum()), int((d > 0).sum())
    p = binomtest(down, up + down).pvalue if up + down else 1.0
    error = d.std(ddof=1) / len(d) ** 0.5
    return f"{d.mean():+.3f} ({error:.3f}), median {np.median(d):+.3f}, {down}/{up}, p {p:.3f}"


def grouped() -> dict[str, list[dict]]:
    """The results of all rooms, of those with a mirror and of those without."""
    held = held_out()
    found = {p.stem: json.loads(p.read_text()) for p in sorted(OUT.glob("ai_*.json"))}
    rows = [r for s, r in found.items() if r and s not in held]
    return {
        "all rooms": rows,
        "mirror": [r for r in rows if r["share"]["mirror"] >= LEAST],
        "window only": [r for r in rows if r["share"]["mirror"] < LEAST],
    }


def figure() -> None:
    """Per room: the error on the panes and the whole room's Chamfer, before and after."""
    mpl.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415 - after the backend is set

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    panels = (
        ("inside", "all", "median error on mirrors and windows (cm)"),
        ("around", "all", "median error within 16 px around them (cm)"),
        ("chamfer", "random", "Chamfer of the whole room (cm)"),
    )
    groups = grouped()
    for ax, (key, base, title) in zip(axes, panels, strict=True):
        for name, colour in (("mirror", "tab:blue"), ("window only", "tab:orange")):
            x, y = (
                np.array([r["arms"][a][key] for r in groups[name]])
                for a in (base, "true")
            )
            ax.scatter(x, y, s=22, color=colour, label=f"{name}, {len(x)} rooms")
        ax.set(xscale="log", yscale="log", title=title)
        low, high = np.array([ax.get_xlim(), ax.get_ylim()]).T
        ends = [min(low), max(high)]
        ax.plot(ends, ends, color="0.6", lw=1, zorder=0)
        ax.set(xlim=ends, ylim=ends)
        ax.set_xlabel("all matches" if base == "all" else "as many dropped at random")
    axes[0].set_ylabel("matches on true mirrors and windows dropped")
    axes[0].legend(frameon=False)
    fig.suptitle("A dot is a room. Below the line, dropping by label helps.")
    fig.tight_layout()
    fig.savefig(FIGURE, dpi=130)


def table() -> None:
    """Means and medians over rooms, and the paired differences that decide."""
    groups = grouped()
    for name, group in groups.items():
        got = {
            a: np.array([[r["arms"][a][k] for k in KEYS] for r in group])
            for a in group[0]["arms"]
        }
        dropped = {a: np.mean([r["dropped"][a] for r in group]) for a in ARMS}
        hit = np.median([r["iou of SAM 3"] for r in group])
        print(f"\n{name} ({len(group)}), median IoU of SAM 3's mask {hit:.2f}")
        print(f"arm | dropped | {' | '.join(f'{k} mean / median' for k in KEYS)}")
        for arm, x in got.items():
            cells = [
                f"{m:.3f} / {q:.3f}"
                for m, q in zip(np.nanmean(x, 0), np.nanmedian(x, 0), strict=True)
            ]
            print(f"{arm} | {dropped.get(arm, 0):.3f} | {' | '.join(cells)}")
        for a, b in (
            ("true", "random"),
            ("true", "all"),
            ("true", "flipped"),
            ("SAM 3", "all"),
        ):
            for k in ("chamfer", "auc3", "inside", "around"):
                i = KEYS.index(k)
                print(f"  {a} - {b}, {k}: {paired(got[a][:, i], got[b][:, i])}")


def main() -> None:
    """Run the given rooms or print the tables."""
    if sys.argv[1] == "table":
        table()
    elif sys.argv[1] == "figure":
        figure()
    elif sys.argv[1] == "choose":
        choose(Path(sys.argv[2]))
    else:
        run([Path(a) for a in sys.argv[2:]])


if __name__ == "__main__":
    main()
