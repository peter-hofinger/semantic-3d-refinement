"""E101a (issue #101): Déjà View's error against the number of views it sees.

Each scene's 20 cached views are cut to nested subsets: the two ends of the capture
(N = 2), the uniform four (`select_frames`, N = 4), then twice the midpoints between
neighbouring chosen views, rounded half up (N = 7, 13), then all 20. Nested, so every
view of a smaller set is in each larger one and the spacing about halves per step;
plain uniform subsets are not nested (views 6 and 13 leave at N = 8).

Per subset the views, GT, per-view SAM 3 masks and DSINE normals are sliced from the
N = 20 caches and Déjà View K16 runs on the subset's images. Mask ids are view-local
(id // ID_STRIDE is the view, as the association asserts), so they are re-encoded to
the view's new index. Everything is cached next to the originals as
`<prefix>_views_n<N>of20_uniform_504.npz`; N = 20 uses the originals.

Two scores per scene and N, both computed as `scene_eval`'s Déjà View variant is
(pixels lifted through the pinhole fits, one Umeyama Sim(3) on the scored pixels,
`score_output`); the labels passed are the GT's, as only surface scores are read:
- full: all views of the subset. Fewer views cover less of the room, so this score
  also moves for that reason alone.
- shared: only the core views (0 and 19, the N = 2 set) under their own Sim(3), against
  those views' GT. Every N is scored on the same pixels.
- per_view (E101b): as shared, but each core view is first moved onto its own GT
  pixels by its own Umeyama Sim(3) (`align_each_view`); the joint Sim(3) fitted on
  top is then close to the identity. shared minus per_view is the error that the
  relative placement and scale of the two views explains; per_view is their shape.
Both also split the aligned per-pixel point error (cm) into GT depth edges
(`depth_edges`, dilated by `edge_radius` px) vs the rest, and structure classes vs
the rest. `scene_eval` itself is not called: its disagreement diagnostic needs
overlapping views, and views 0 and 19 do not overlap in every scene. How much they
do is recorded as the share of view 0's GT points that land in view 19's image in
front of its camera (`core_overlap_pct`).

`uv run python experiments/scripts/e101a_views.py --cfg configs/e101a_views.yaml
--splits dev` writes `runs/e101a_views-<time>/{run.yaml, results.npz}`;
`--figure runs/e101a_views-<time>` draws `experiments/figures/e101a_views.jpg` and,
for a run with per-view scores, `experiments/figures/e101b_per_view.jpg`.
"""

import argparse
import itertools
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy import ndimage

from src.analysis.edges import depth_edges
from src.analysis.scene_eval import VOCABULARIES, git_hash, input_paths, split_scenes
from src.evaluation.labeled import (
    LabeledCloud,
    align_output,
    ground_truth_cloud,
    score_output,
    umeyama,
)
from src.geometry import Geometry
from src.loaders.frames import select_frames
from src.loaders.ground_truth import GroundTruth
from src.loaders.views import Views
from src.refinement.multiview import points_from_rays, scene_from_geometry
from src.segmentation.base import ID_STRIDE, Segmentation

SURFACE = ("accuracy_cm", "completeness_cm", "chamfer_cm")


def nested_ladder(total: int) -> list[np.ndarray]:
    """Sorted view indices for N = 2, 4, 7, 13 and `total`, each set inside the next."""
    assert total >= 13, total
    sets = [np.array([0, total - 1]), select_frames(np.zeros((total, 3)), 4)]
    for _ in range(2):
        s = sets[-1]
        sets.append(np.union1d(s, (s[:-1] + s[1:] + 1) // 2))
    sets.append(np.arange(total))
    for small, large in itertools.pairwise(sets):
        assert np.isin(small, large).all(), (small, large)
    return sets


def subset_name(views: str, n: int, total: int) -> str:
    """`views_n20_uniform_504` -> `views_n4of20_uniform_504`; the full set keeps its name."""
    head = f"views_n{total}_"
    assert views.startswith(head), views
    return views if n == total else views.replace(head, f"views_n{n}of{total}_", 1)


def slice_masks(masks: Segmentation, idx: np.ndarray) -> Segmentation:
    """Keep the views `idx` of per-view masks, ids re-encoded to the new view index."""
    ids = masks.instance_ids[idx].copy()
    remap = {}
    for new, old in enumerate(idx.tolist()):
        view = ids[new]
        found = view >= 0
        assert (view[found] // ID_STRIDE == old).all(), old
        view[found] += (new - old) * ID_STRIDE
        remap |= {
            m: m + (new - old) * ID_STRIDE
            for m in masks.classes
            if m // ID_STRIDE == old
        }
    out = Segmentation(
        ids,
        {remap[m]: c for m, c in masks.classes.items() if m in remap},
        {remap[m]: s for m, s in masks.scores.items() if m in remap},
    )
    assert out.instance_ids.shape == (len(idx), *masks.instance_ids.shape[1:])
    return out


def write_subset(raw: dict, scene: str, idx: np.ndarray, name: str) -> None:
    """Slice the N = 20 caches of views, GT, masks and normals to the views `idx`."""
    full = input_paths(raw, scene)
    out = input_paths(raw | {"views": name}, scene)
    views = Views.load(full["views"])
    Views(
        views.scene_id,
        [views.names[i] for i in idx],
        views.images[idx],
        views.intrinsics[idx],
        views.cam_to_world[idx],
    ).save(out["views"])
    gt = GroundTruth.load(full["gt"])
    GroundTruth(gt.instance_ids[idx], gt.depth[idx], gt.classes).save(out["gt"])
    slice_masks(Segmentation.load(full["masks"]), idx).save(out["masks"])
    normals = np.load(full["normals"])
    assert list(normals) == ["normals"], list(normals)
    np.savez_compressed(out["normals"], normals=normals["normals"][idx])


def prepare(raw: dict, scenes: list[str], ladder: list[np.ndarray]) -> dict:
    """Write every missing subset and its Déjà View geometry; seconds per forward."""
    from src.backbone.dejaview import DejaViewBackbone  # noqa: PLC0415 (GPU only)

    backbone = DejaViewBackbone(steps=16)
    assert raw["backbone"] == "dejaview_k16", raw["backbone"]
    total = len(ladder[-1])
    seconds: dict = {}
    for scene in scenes:
        for idx in ladder[:-1]:
            name = subset_name(raw["views"], len(idx), total)
            paths = input_paths(raw | {"views": name}, scene)
            if not paths["masks"].is_file():
                write_subset(raw, scene, idx, name)
            if paths["geometry"].is_file():
                continue
            views = Views.load(paths["views"])
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            geometry = backbone.predict(views)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            seconds[scene, len(idx)] = time.perf_counter() - t0
            geometry.save(paths["geometry"])
            print(f"{scene} N={len(idx)}: Déjà View {seconds[scene, len(idx)]:.2f} s")
    return seconds


def overlap_pct(gt: GroundTruth, views: Views, a: int, b: int) -> float:
    """Share (%) of view a's GT points that project into view b's image, in front."""
    valid = gt.depth[a] > 0
    truth = ground_truth_cloud(
        gt.depth[[a]], gt.instance_ids[[a]], gt.classes,
        views.intrinsics[[a]], views.cam_to_world[[a]],
    )  # fmt: skip
    cam = (truth.points - views.cam_to_world[b, :3, 3]) @ views.cam_to_world[b, :3, :3]
    z = cam[:, 2]
    uv = cam[:, :2] / np.where(z > 0, z, np.inf)[:, None]
    k = views.intrinsics[b]
    u, v = k[0, 0] * uv[:, 0] + k[0, 2], k[1, 1] * uv[:, 1] + k[1, 2]
    h, w = valid.shape
    inside = (z > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    return float(100.0 * inside.mean())


def align_each_view(truth: LabeledCloud, points: np.ndarray) -> np.ndarray:
    """Per-pixel points (V, H, W, 3), each view moved by its own Sim(3) onto its GT."""
    assert truth.pixels is not None
    assert points.shape == (*truth.pixels.shape, 3), (points.shape, truth.pixels.shape)
    bounds = np.concatenate([[0], np.cumsum(truth.pixels.sum((1, 2)))])
    out = np.full(points.shape, np.nan)
    for v, (lo, hi) in enumerate(itertools.pairwise(bounds)):
        pred = points[v][truth.pixels[v]].astype(np.float64)
        found = np.isfinite(pred).all(1)
        s, rotation, t = umeyama(pred[found], truth.points[lo:hi][found])
        out[v] = s * points[v].astype(np.float64) @ rotation.T + t
    assert np.array_equal(np.isfinite(out), np.isfinite(points)), "NaN pattern moved"
    return out


def view_scores(
    raw: dict, cfg: dict, scene: str, idx: np.ndarray, scored: np.ndarray,
    evaluated: list[str], *, per_view: bool = False,
) -> tuple[dict, np.ndarray]:  # fmt: skip
    """Scores of the views `scored` of subset `idx`'s output, and their error maps (cm).

    `per_view` first aligns each scored view on its own (`align_each_view`).
    """
    assert np.isin(scored, idx).all(), (scored, idx)
    full = input_paths(raw, scene)
    views, gt = Views.load(full["views"]), GroundTruth.load(full["gt"])
    name = subset_name(raw["views"], len(idx), len(views))
    geometry = Geometry.load(input_paths(raw | {"views": name}, scene)["geometry"])
    scene_t = scene_from_geometry(geometry)
    points = points_from_rays(scene_t.depth.double(), scene_t.rays.double()).numpy()
    points = points[np.searchsorted(idx, scored)]
    truth = ground_truth_cloud(
        gt.depth[scored],
        gt.instance_ids[scored],
        gt.classes,
        views.intrinsics[scored],
        views.cam_to_world[scored],
    )
    if per_view:
        points = align_each_view(truth, points)
    labels = Segmentation(gt.instance_ids[scored].astype(np.int32), dict(gt.classes))
    scores = score_output(truth, points, labels, evaluated)
    pred, _, _ = align_output(truth, points)
    error = 100.0 * np.linalg.norm(pred - truth.points, axis=1)
    assert np.isfinite(error).all(), scene
    valid = gt.depth[scored] > 0
    edges = np.stack(
        [
            ndimage.binary_dilation(depth_edges(d, v), iterations=cfg["edge_radius"])
            & v
            for d, v in zip(gt.depth[scored], valid, strict=True)
        ]
    )
    structure_ids = [i for i, c in gt.classes.items() if c in cfg["structure"]]
    structure = np.isin(gt.instance_ids[scored], structure_ids)
    regions = {
        "edge": edges[truth.pixels],
        "interior": ~edges[truth.pixels],
        "structure": structure[truth.pixels],
        "object": ~structure[truth.pixels],
    }
    out = {k: float(scores[k]) for k in SURFACE}
    out |= {f"{r}_error_cm": float(error[m].mean()) for r, m in regions.items()}
    out |= {f"{r}_pixels": int(m.sum()) for r, m in regions.items()}
    maps = np.full(valid.shape, np.nan, np.float32)
    maps[truth.pixels] = error
    return out, maps


def run(cfg_path: Path, splits: list[str], root: Path | None) -> Path:
    """Prepare the subsets, score them both ways, save run.yaml and results.npz.

    `root` replaces the eval config's scene folder, where the subsets are written.
    """
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    raw = yaml.safe_load(Path(cfg["eval"]).read_text(encoding="utf-8"))
    raw |= {} if root is None else {"root": str(root)}
    evaluated = list(VOCABULARIES[raw["vocabulary"]])
    by_split = split_scenes(raw, splits)
    scenes = [s for names in by_split.values() for s in names]
    ladder = nested_ladder(20)
    assert [len(s) for s in ladder] == cfg["ladder"], [len(s) for s in ladder]
    core = np.array(cfg["core"])
    assert np.array_equal(core, ladder[0]), (core, ladder[0])

    out = Path(raw["output_dir"]) / f"{cfg_path.stem}-{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True)
    t0 = time.perf_counter()
    forward = prepare(raw, scenes, ladder)
    stages = {"prepare_s": time.perf_counter() - t0}

    records: dict = {}
    arrays = {}
    t0 = time.perf_counter()
    for scene in scenes:
        full = input_paths(raw, scene)
        views, gt = Views.load(full["views"]), GroundTruth.load(full["gt"])
        records[scene] = {"core_overlap_pct": overlap_pct(gt, views, *core.tolist())}
        for idx in ladder:
            n = len(idx)
            whole, _ = view_scores(raw, cfg, scene, idx, idx, evaluated)
            shared, maps = view_scores(raw, cfg, scene, idx, core, evaluated)
            each, each_maps = view_scores(
                raw, cfg, scene, idx, core, evaluated, per_view=True
            )
            records[scene][n] = {
                "views": idx.tolist(),
                "full": whole,
                "shared": shared,
                "per_view": each,
                "dejaview_s": forward.get((scene, n)),
            }
            if scene == cfg["figure"]["scene"]:
                at = cfg["core"].index(cfg["figure"]["view"])
                arrays[f"error_n{n}"] = maps[at]
                arrays[f"per_view_error_n{n}"] = each_maps[at]
            print(
                f"{scene} N={n}: full {whole['chamfer_cm']:.3f} "
                f"shared {shared['chamfer_cm']:.3f} "
                f"per view {each['chamfer_cm']:.3f} cm Chamfer"
            )
    stages["score_s"] = time.perf_counter() - t0
    summary = {
        "config": cfg,
        "eval": raw,
        "git": git_hash(),
        "splits": {k: list(v) for k, v in by_split.items()},
        "stages": stages,
        "scenes": records,
    }
    (out / "run.yaml").write_text(
        yaml.safe_dump(summary, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    np.savez_compressed(out / "results.npz", **arrays)
    print(f"wrote {out}")
    return out


def figure(run_dir: Path, path: Path) -> None:
    """Error maps of the figure view per N, and both Chamfers against N per scene."""
    import matplotlib as mpl  # noqa: PLC0415

    mpl.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    summary = yaml.safe_load((run_dir / "run.yaml").read_text(encoding="utf-8"))
    arrays = np.load(run_dir / "results.npz")
    ladder = summary["config"]["ladder"]
    maps = [arrays[f"error_n{n}"] for n in ladder]
    top = float(np.nanpercentile(np.concatenate([m.ravel() for m in maps]), 95))
    fig = plt.figure(figsize=(3.2 * len(ladder), 6.6), layout="constrained")
    grid = fig.add_gridspec(2, len(ladder), height_ratios=[1, 1.2])
    for i, (n, m) in enumerate(zip(ladder, maps, strict=True)):
        ax = fig.add_subplot(grid[0, i])
        im = ax.imshow(m, cmap="magma", vmin=0, vmax=top)
        ax.set_title(f"N = {n} views")
        ax.axis("off")
    fig.colorbar(
        im,
        ax=fig.axes[: len(ladder)],
        shrink=0.8,
        label="point error after Sim(3) (cm)",
    )
    bottom = grid[1, :].subgridspec(1, 2, wspace=0.25)
    for col, (key, title) in enumerate(
        [("shared", "shared views 0 + 19"), ("full", "all views used")]
    ):
        ax = fig.add_subplot(bottom[0, col])
        for scene, rec in summary["scenes"].items():
            ax.plot(
                ladder,
                [rec[n][key]["chamfer_cm"] for n in ladder],
                marker="o",
                label=scene.removesuffix("_cam_00"),
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.minorticks_off()
        ax.set_xticks(ladder, [str(n) for n in ladder])
        ax.set_xlabel("views given to Déjà View")
        ax.set_ylabel("Chamfer (cm)")
        ax.set_yticks(ticks := [2, 3, 5, 10, 20, 50], [str(t) for t in ticks])
        ax.set_title(f"Chamfer, {title}")
        ax.legend(fontsize=7)
    scene, view = (
        summary["config"]["figure"]["scene"],
        summary["config"]["figure"]["view"],
    )
    fig.suptitle(
        f"E101a: Déjà View K16 on nested view subsets. Top: {scene} view {view}, same pixels "
        "and colour scale for every N. Bottom: Chamfer per scene."
    )
    fig.savefig(path, dpi=110, pil_kwargs={"quality": 90})
    print(f"wrote {path}")


def figure_split(run_dir: Path, path: Path) -> None:
    """E101b: the figure view's error maps joint vs per view, and both Chamfers per N."""
    import matplotlib as mpl  # noqa: PLC0415

    mpl.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    summary = yaml.safe_load((run_dir / "run.yaml").read_text(encoding="utf-8"))
    arrays = np.load(run_dir / "results.npz")
    ladder = summary["config"]["ladder"]
    rows = [
        ("error_n", "one Sim(3) for views 0 + 19"),
        ("per_view_error_n", "one Sim(3) per view"),
    ]
    maps = [[arrays[f"{key}{n}"] for n in ladder] for key, _ in rows]
    top = float(np.nanpercentile(np.concatenate([m.ravel() for m in maps[0]]), 95))
    fig = plt.figure(figsize=(3.2 * len(ladder), 9.4), layout="constrained")
    grid = fig.add_gridspec(3, len(ladder), height_ratios=[1, 1, 1.2])
    for r, ((_, label), row) in enumerate(zip(rows, maps, strict=True)):
        for i, (n, m) in enumerate(zip(ladder, row, strict=True)):
            ax = fig.add_subplot(grid[r, i])
            im = ax.imshow(m, cmap="magma", vmin=0, vmax=top)
            ax.set_title(f"N = {n}, {label}", fontsize=8)
            ax.axis("off")
    fig.colorbar(
        im,
        ax=fig.axes[: 2 * len(ladder)],
        shrink=0.8,
        label="point error after the Sim(3) (cm)",
    )
    bottom = grid[2, :].subgridspec(1, 2, wspace=0.25)
    for col, (key, title) in enumerate(
        [("shared", "one Sim(3) for both"), ("per_view", "one Sim(3) per view")]
    ):
        ax = fig.add_subplot(bottom[0, col])
        for scene, rec in summary["scenes"].items():
            ax.plot(
                ladder,
                [rec[n][key]["chamfer_cm"] for n in ladder],
                marker="o",
                label=scene.removesuffix("_cam_00"),
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.minorticks_off()
        ax.set_xticks(ladder, [str(n) for n in ladder])
        ax.set_ylim(1, 100)
        ax.set_xlabel("views given to Déjà View")
        ax.set_ylabel("Chamfer, views 0 + 19 (cm)")
        ax.set_yticks(ticks := [1, 2, 3, 5, 10, 20, 50, 100], [str(t) for t in ticks])
        ax.set_title(f"Chamfer, {title}")
        ax.legend(fontsize=7)
    scene, view = (
        summary["config"]["figure"]["scene"],
        summary["config"]["figure"]["view"],
    )
    fig.suptitle(
        f"E101b: placement vs shape. Top: {scene} view {view}, aligned jointly with view 19 "
        "vs on its own; same pixels and colour scale. Bottom: Chamfer per scene, same axes."
    )
    fig.savefig(path, dpi=110, pil_kwargs={"quality": 90})
    print(f"wrote {path}")


def table(run_dir: Path) -> None:
    """Print a finished run per scene and N: both Chamfers and the region errors (cm)."""
    summary = yaml.safe_load((run_dir / "run.yaml").read_text(encoding="utf-8"))
    ladder = summary["config"]["ladder"]
    print(
        f"{run_dir.name} at {summary['git']}; point error = distance to the pixel's GT"
    )
    print("point after the Sim(3), mean over the region (cm)")
    for scene, rec in summary["scenes"].items():
        print(f"{scene}: views 0 and 19 overlap {rec['core_overlap_pct']:.1f}%")
        print(
            "   N | shared: Chamfer  edge  interior  structure  object | full: Chamfer"
        )
        for n in ladder:
            sh, fu = rec[n]["shared"], rec[n]["full"]
            print(
                f"  {n:2d} | {sh['chamfer_cm']:15.3f} {sh['edge_error_cm']:5.1f} "
                f"{sh['interior_error_cm']:9.1f} {sh['structure_error_cm']:10.1f} "
                f"{sh['object_error_cm']:7.1f} | {fu['chamfer_cm']:13.3f}"
            )
    split = "per_view" in next(iter(summary["scenes"].values()))[ladder[-1]]
    keys = ["shared", "per_view"] if split else ["shared"]
    for key, n in itertools.product(keys, ladder):
        rise = [
            rec[n][key]["chamfer_cm"] - rec[ladder[-1]][key]["chamfer_cm"]
            for rec in summary["scenes"].values()
        ]
        print(
            f"{key} Chamfer, N = {n} minus N = {ladder[-1]}: "
            + " ".join(f"{r:+.3f}" for r in rise)
        )
    if not split:
        return
    print("E101b, views 0 + 19: Chamfer shared | per view (each view its own Sim(3))")
    for scene, rec in summary["scenes"].items():
        print(
            f"  {scene}: "
            + "  ".join(
                f"{n}: {rec[n]['shared']['chamfer_cm']:.3f} | "
                f"{rec[n]['per_view']['chamfer_cm']:.3f}"
                for n in ladder
            )
        )
    for n in ladder[:-1]:
        share = [
            (
                rec[n]["per_view"]["chamfer_cm"]
                - rec[ladder[-1]]["per_view"]["chamfer_cm"]
            )
            / (rec[n]["shared"]["chamfer_cm"] - rec[ladder[-1]]["shared"]["chamfer_cm"])
            for rec in summary["scenes"].values()
        ]
        print(
            f"per-view rise / shared rise, N = {n} vs {ladder[-1]}: "
            + " ".join(f"{r:+.2f}" for r in share)
        )


def main() -> None:
    """Run E101a, or print or draw a finished run."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", type=Path, default=Path("configs/e101a_views.yaml"))
    parser.add_argument("--splits", nargs="+", default=["dev"])
    parser.add_argument("--figure", type=Path, help="a finished run to draw")
    parser.add_argument("--table", type=Path, help="a finished run to print")
    parser.add_argument("--root", type=Path, help="scene folder to write subsets in")
    args = parser.parse_args()
    if args.table is not None:
        table(args.table)
    elif args.figure is not None:
        figure(args.figure, Path("experiments/figures/e101a_views.jpg"))
        if "per_view_error_n2" in np.load(args.figure / "results.npz"):
            figure_split(args.figure, Path("experiments/figures/e101b_per_view.jpg"))
    else:
        run(args.cfg, args.splits, args.root)


if __name__ == "__main__":
    main()
