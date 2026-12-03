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
`score_output`'s surface scores, `surface_metrics`; labels are not scored):
- full: all views of the subset. Fewer views cover less of the room, so this score
  also moves for that reason alone.
- shared: only the core views (0 and 19, the N = 2 set) under their own Sim(3), against
  those views' GT. Every N is scored on the same pixels.
- per_view (E101b): as shared, but each core view is first moved onto its own GT
  pixels by its own Umeyama Sim(3) (`align_each_view`); the joint Sim(3) fitted on
  top is then close to the identity. shared minus per_view is the error that the
  relative placement and scale of the two views explains; per_view is their shape.
- E101c, per view as well, so a view's shape is set by its depth and pinhole only:
  `gt_focal` lifts Déjà View's depth through the GT intrinsics, `inv_affine` refits
  the depth per view as a / d + b to the GT inverse depth (an oracle), and
  `gt_focal_inv_affine` does both. `focal_ratio` is the fitted fx over the GT fx.
- E101d, per view, Déjà View's pinhole: the depth refit as a d + b on the 3D point
  error (`affine_depth`, an oracle) per view (`view_affine`), per GT instance
  (`segment_affine`) and, as the control with about as many parameters and no
  semantics, per image tile (`grid_affine`).
- E101e, as E101d with `affine.fit: interior`: the refit and its Sim(3) are fitted on
  the scored pixels off the dilated GT depth edges only, so the depth bled across an
  edge cannot set a group's (a, b); the fit is applied to all pixels (`all` = E101d).
- E101f, as E101e with `score_align: interior`: every scoring Sim(3) (each view's,
  then the joint one) is fitted on the same interior pixels and applied to all, so
  the edge pixels the refit leaves alone cannot set the score's alignment
  (`all` = E101a-e, the protocol's least squares on every pixel).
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
    ground_truth_cloud,
    lift,
    surface_metrics,
    umeyama,
)
from src.geometry import Geometry
from src.loaders.frames import select_frames
from src.loaders.ground_truth import GroundTruth
from src.loaders.views import Views
from src.refinement.multiview import points_from_rays, scene_from_geometry
from src.segmentation.base import ID_STRIDE, Segmentation

SURFACE = ("accuracy_cm", "completeness_cm", "chamfer_cm")
FAR_M = 1000.0  # m, where `inverse_affine` puts pixels fitted at or past infinity
WARPS = {  # E101c's per-view scores: (camera, depth_fit), one change each and both
    "gt_focal": ("gt", False),
    "inv_affine": ("dejaview", True),
    "gt_focal_inv_affine": ("gt", True),
}
AFFINE = {  # E101d's per-view scores: depth refit per group of `affine_groups`
    "view_affine": "view",
    "grid_affine": "grid",
    "segment_affine": "segment",
}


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


def align_each_view(
    truth: LabeledCloud, points: np.ndarray, fit: np.ndarray
) -> np.ndarray:
    """Per-pixel points (V, H, W, 3), each view moved onto its GT by its own Sim(3).

    The Sim(3) is Umeyama on the finite points of the GT pixels `fit` (a subset of
    `truth.pixels`); it moves every pixel.
    """
    assert truth.pixels is not None
    assert points.shape == (*truth.pixels.shape, 3), (points.shape, truth.pixels.shape)
    assert fit.shape == truth.pixels.shape, fit.shape
    assert not (fit & ~truth.pixels).any(), "fit pixels must have GT"
    bounds = np.concatenate([[0], np.cumsum(truth.pixels.sum((1, 2)))])
    out = np.full(points.shape, np.nan)
    for v, (lo, hi) in enumerate(itertools.pairwise(bounds)):
        pred = points[v][truth.pixels[v]].astype(np.float64)
        found = np.isfinite(pred).all(1) & fit[v][truth.pixels[v]]
        s, rotation, t = umeyama(pred[found], truth.points[lo:hi][found])
        out[v] = s * points[v].astype(np.float64) @ rotation.T + t
    assert np.array_equal(np.isfinite(out), np.isfinite(points)), "NaN pattern moved"
    return out


def align_joint(truth: LabeledCloud, points: np.ndarray, fit: np.ndarray) -> np.ndarray:
    """Each GT pixel's point (N, 3) under one Sim(3), Umeyama on the finite `fit` pixels.

    With `fit` = `truth.pixels` this is `align_output`'s alignment.
    """
    assert truth.pixels is not None
    assert points.shape == (*truth.pixels.shape, 3), (points.shape, truth.pixels.shape)
    assert fit.shape == truth.pixels.shape, fit.shape
    assert not (fit & ~truth.pixels).any(), "fit pixels must have GT"
    pred = points[truth.pixels].astype(np.float64)
    found = np.isfinite(pred).all(1) & fit[truth.pixels]
    s, rotation, t = umeyama(pred[found], truth.points[found])
    return s * pred @ rotation.T + t


def inverse_affine(depth: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, int]:
    """Depth 1 / (a / d + b), a, b least squares on 1 / target where target > 0; clamped.

    A pixel whose fitted inverse depth is not above 1 / FAR_M lies at or past
    infinity; it is clamped to FAR_M so it stays a point, and counted.
    """
    assert depth.shape == target.shape, (depth.shape, target.shape)
    assert (depth > 0).all()
    fit = target > 0
    a, b = np.polyfit(1.0 / depth[fit], 1.0 / target[fit], 1)
    inverse = a / depth.astype(np.float64) + b
    clamped = inverse <= 1.0 / FAR_M
    out = 1.0 / np.where(clamped, 1.0 / FAR_M, inverse)
    assert np.isfinite(out).all()
    assert (out > 0).all()
    return out, int(clamped.sum())


def affine_depth(
    depth: np.ndarray, rays: np.ndarray, pixels: np.ndarray, target: np.ndarray,
    groups: np.ndarray, start: np.ndarray, rounds: int, min_pixels: int,
    fit: np.ndarray,
) -> tuple[np.ndarray, list[float]]:  # fmt: skip
    """Depth a_g d + b_g per group g, fitted on the 3D error under the view's Sim(3).

    Points are x = d r with r = K^-1 p (unit z). With the view's similarity (s, R, t)
    fixed, y = R^T (x_gt - t) / s is the target in the camera frame, and each group's
    (a, b) minimises sum ||(a d + b) r - y||^2: two unknowns, closed form from the
    2x2 normal equations (pseudo-inverse, so a group of one depth gets the shortest
    exact (a, b)). Alternates with the Umeyama Sim(3) for `rounds` rounds, each step
    lowering the same sum. The first round uses the GT camera-to-world `start`
    (s = 1) instead: a Sim(3) fitted to depth that is wrong per surface is far off,
    and from there the alternation needs tens of rounds (toy test: 30). Every pixel
    first takes the whole view's fit; a group (id >= 0) with at least `min_pixels`
    fitted pixels then takes its own. Only the pixels `fit` (a subset of `pixels`)
    enter the sums and the Sim(3); the fit is applied to all. Returns the depth and
    the RMS of the 3D error (cm) over `fit` after each round.
    """
    assert depth.shape == pixels.shape == groups.shape == rays.shape[:2], depth.shape
    assert target.shape == (pixels.sum(), 3), (target.shape, pixels.sum())
    assert fit.shape == pixels.shape, (fit.shape, pixels.shape)
    assert not (fit & ~pixels).any(), "fit pixels must be scored"
    assert start.shape == (4, 4), start.shape
    assert np.isfinite(depth).all(), "depth"
    assert np.isfinite(target).all(), "target"
    assert rounds >= 1, rounds
    assert min_pixels >= 2, min_pixels
    target = target[fit[pixels]]
    ids, counts = np.unique(groups[fit], return_counts=True)
    own = ids[(ids >= 0) & (counts >= min_pixels)]
    label = np.where(np.isin(groups, own), np.searchsorted(own, groups) + 1, 0)
    out = depth.astype(np.float64)
    s, rotation, t = 1.0, start[:3, :3].astype(np.float64), start[:3, 3]
    rms = []
    for i in range(rounds):
        if i > 0:
            s, rotation, t = umeyama(out[fit, None] * rays[fit], target)
        y = (target - t) @ rotation / s
        d, r, at = out[fit], rays[fit], label[fit]
        rr, ry = (r * r).sum(1), (r * y).sum(1)
        terms = np.stack([d * d * rr, d * rr, rr, d * ry, ry], axis=1)
        sums = np.stack(
            [np.bincount(at, w, minlength=len(own) + 1) for w in terms.T], axis=1
        )
        sums[0] = terms.sum(0)
        normal = sums[:, [0, 1, 1, 2]].reshape(-1, 2, 2)
        a, b = (np.linalg.pinv(normal, rcond=1e-10) @ sums[:, 3:, None])[..., 0].T
        out = a[label] * out + b[label]
        error = s * np.linalg.norm(out[fit, None] * rays[fit] - y, axis=1)
        rms.append(float(100.0 * np.sqrt((error**2).mean())))
    assert np.isfinite(out).all()
    return out, rms


def tiles(shape: tuple[int, int], count: int) -> np.ndarray:
    """Ids of a rows x cols grid of near-square tiles, at least `count` of them."""
    h, w = shape
    assert count >= 1, count
    rows = max(1, round(np.sqrt(count * h / w)))
    cols = -(-count // rows)
    v, u = np.mgrid[0:h, 0:w]
    out = (v * rows // h) * cols + u * cols // w
    assert out.max() + 1 == rows * cols >= count, (rows, cols, count)
    return out


def affine_groups(
    ids: np.ndarray, pixels: np.ndarray, kind: str, min_pixels: int
) -> np.ndarray:
    """Group map of one view for `affine_depth`: whole view, GT instances or tiles.

    `segment`: one group per GT instance; the scored pixels without an instance
    are one group more. `grid`: as many near-square tiles as `segment` has groups
    that get their own fit, so both arms have about as many parameters.
    """
    assert kind in {"view", "segment", "grid"}, kind
    if kind == "view":
        return np.full(ids.shape, -1)
    segment = np.where(ids >= 0, ids, ids[pixels].max() + 1)
    if kind == "segment":
        return segment
    _, counts = np.unique(segment[pixels], return_counts=True)
    return tiles(ids.shape, max(1, int((counts >= min_pixels).sum())))


def view_scores(
    raw: dict, cfg: dict, scene: str, idx: np.ndarray, scored: np.ndarray,
    evaluated: list[str], *, per_view: bool = False, camera: str = "dejaview",
    depth_fit: bool = False, affine: str | None = None,
    geometry: Geometry | None = None,
) -> tuple[dict, np.ndarray]:  # fmt: skip
    """Scores of the views `scored` of subset `idx`'s output, and their error maps (cm).

    `per_view` first aligns each scored view on its own (`align_each_view`). Under
    it the pose drops out, so E101c rebuilds each view from depth and pinhole only:
    `camera="gt"` lifts through the GT intrinsics, `depth_fit` refits the depth by
    `inverse_affine` to the GT depth. E101d's `affine` refits it by `affine_depth`
    per group of `affine_groups` (Déjà View's pinhole). `geometry` replaces the
    subset's cached Déjà View output (E104a's fused depth).
    """
    assert camera in {"dejaview", "gt"}, camera
    assert per_view or (camera == "dejaview" and not depth_fit), "E101c is per view"
    assert affine is None or (per_view and camera == "dejaview" and not depth_fit)
    assert np.isin(scored, idx).all(), (scored, idx)
    full = input_paths(raw, scene)
    views, gt = Views.load(full["views"]), GroundTruth.load(full["gt"])
    name = subset_name(raw["views"], len(idx), len(views))
    if geometry is None:
        geometry = Geometry.load(input_paths(raw | {"views": name}, scene)["geometry"])
    assert len(geometry.depth) == len(idx), (len(geometry.depth), len(idx))
    scene_t = scene_from_geometry(geometry)
    points = points_from_rays(scene_t.depth.double(), scene_t.rays.double()).numpy()
    at = np.searchsorted(idx, scored)
    points = points[at]
    clamped = 0
    truth = ground_truth_cloud(
        gt.depth[scored],
        gt.instance_ids[scored],
        gt.classes,
        views.intrinsics[scored],
        views.cam_to_world[scored],
    )
    assert truth.pixels is not None
    valid = gt.depth[scored] > 0
    edges = np.stack(
        [
            ndimage.binary_dilation(depth_edges(d, v), iterations=cfg["edge_radius"])
            & v
            for d, v in zip(gt.depth[scored], valid, strict=True)
        ]
    )
    interior = truth.pixels & ~edges
    fitted = interior if cfg["affine"]["fit"] == "interior" else truth.pixels
    aligned_on = interior if cfg["score_align"] == "interior" else truth.pixels
    fit: dict = {}
    if camera == "gt" or depth_fit or affine is not None:
        depth = scene_t.depth.double().numpy()[at]
        k = scene_t.k.double().numpy()[at]
        k[:, :2, 2] += 0.5
        k = views.intrinsics[scored].astype(np.float64) if camera == "gt" else k
        bounds = np.concatenate([[0], np.cumsum(truth.pixels.sum((1, 2)))])
        for v in range(len(scored)):
            if depth_fit:
                depth[v], c = inverse_affine(depth[v], gt.depth[scored[v]])
                clamped += c
            if affine is not None:
                groups = affine_groups(
                    gt.instance_ids[scored[v]], fitted[v], affine,
                    cfg["affine"]["min_pixels"],
                )  # fmt: skip
                depth[v], rms = affine_depth(
                    depth[v], lift(np.ones_like(depth[v]), k[v], np.eye(4)),
                    truth.pixels[v], truth.points[bounds[v] : bounds[v + 1]],
                    groups, views.cam_to_world[scored[v]], cfg["affine"]["rounds"],
                    cfg["affine"]["min_pixels"], fitted[v],
                )  # fmt: skip
                fit.setdefault("fit_rms_cm", []).append(rms)
                fit.setdefault("groups", []).append(len(np.unique(groups)))
            points[v] = lift(depth[v], k[v], np.eye(4))
    if per_view:
        points = align_each_view(truth, points, aligned_on)
    pred = align_joint(truth, points, aligned_on)
    scores = surface_metrics(pred, truth, evaluated)
    error = 100.0 * np.linalg.norm(pred - truth.points, axis=1)
    assert np.isfinite(error).all(), scene
    structure_ids = [i for i, c in gt.classes.items() if c in cfg["structure"]]
    structure = np.isin(gt.instance_ids[scored], structure_ids)
    regions = {
        "edge": edges[truth.pixels],
        "interior": ~edges[truth.pixels],
        "structure": structure[truth.pixels],
        "object": ~structure[truth.pixels],
    }
    out = {k: float(scores[k]) for k in SURFACE} | {"clamped_pixels": clamped} | fit
    out |= {f"{r}_error_cm": float(error[m].mean()) for r, m in regions.items()}
    out |= {f"{r}_pixels": int(m.sum()) for r, m in regions.items()}
    maps = np.full(valid.shape, np.nan, np.float32)
    maps[truth.pixels] = error
    return out, maps


def focal_ratio(raw: dict, scene: str, idx: np.ndarray, scored: np.ndarray) -> list:
    """Déjà View's fitted fx over the GT fx, per view `scored` of subset `idx`."""
    full = input_paths(raw, scene)
    views = Views.load(full["views"])
    name = subset_name(raw["views"], len(idx), len(views))
    geometry = Geometry.load(input_paths(raw | {"views": name}, scene)["geometry"])
    k = scene_from_geometry(geometry).k.double().numpy()[np.searchsorted(idx, scored)]
    ratio = k[:, 0, 0] / views.intrinsics[scored, 0, 0]
    assert np.isfinite(ratio).all(), ratio
    assert (ratio > 0).all(), ratio
    return [float(r) for r in ratio]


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
                "focal_ratio": focal_ratio(raw, scene, idx, core),
                "dejaview_s": forward.get((scene, n)),
            }
            warp_maps = {}
            for key, (camera, depth_fit) in WARPS.items():
                records[scene][n][key], warp_maps[key] = view_scores(
                    raw, cfg, scene, idx, core, evaluated,
                    per_view=True, camera=camera, depth_fit=depth_fit,
                )  # fmt: skip
            for key, kind in AFFINE.items():
                records[scene][n][key], warp_maps[key] = view_scores(
                    raw, cfg, scene, idx, core, evaluated, per_view=True, affine=kind
                )
            if scene == cfg["figure"]["scene"]:
                at = cfg["core"].index(cfg["figure"]["view"])
                arrays[f"error_n{n}"] = maps[at]
                arrays[f"per_view_error_n{n}"] = each_maps[at]
                for key, m in warp_maps.items():
                    arrays[f"{key}_error_n{n}"] = m[at]
                view = cfg["figure"]["view"]
                valid = gt.depth[view] > 0
                if cfg["affine"]["fit"] == "interior":
                    valid &= ~ndimage.binary_dilation(
                        depth_edges(gt.depth[view], valid),
                        iterations=cfg["edge_radius"],
                    )
                for key, kind in AFFINE.items():
                    arrays[f"{key}_groups"] = affine_groups(
                        gt.instance_ids[view], valid, kind,
                        cfg["affine"]["min_pixels"],
                    )  # fmt: skip
            print(
                f"{scene} N={n}: full {whole['chamfer_cm']:.3f} "
                f"shared {shared['chamfer_cm']:.3f} "
                f"per view {each['chamfer_cm']:.3f} "
                + " ".join(
                    f"{k} {records[scene][n][k]['chamfer_cm']:.3f}"
                    for k in [*WARPS, *AFFINE]
                )
                + " cm Chamfer, fx / GT fx "
                + " ".join(f"{r:.3f}" for r in records[scene][n]["focal_ratio"])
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


def figure_warps(run_dir: Path, path: Path) -> None:
    """E101c: the figure view's per-view error maps per arm, and each arm's Chamfer per N."""
    import matplotlib as mpl  # noqa: PLC0415

    mpl.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    summary = yaml.safe_load((run_dir / "run.yaml").read_text(encoding="utf-8"))
    arrays = np.load(run_dir / "results.npz")
    ladder = summary["config"]["ladder"]
    titles = {
        "per_view": "DV depth, DV pinhole",
        "gt_focal": "DV depth, GT pinhole",
        "inv_affine": "fitted 1/d, DV pinhole",
        "gt_focal_inv_affine": "fitted 1/d, GT pinhole",
    }
    maps = {a: [arrays[f"{a}_error_n{n}"] for n in ladder] for a in titles}
    top = float(
        np.nanpercentile(np.concatenate([m.ravel() for m in maps["per_view"]]), 95)
    )
    fig = plt.figure(figsize=(3.2 * len(ladder), 13.5), layout="constrained")
    grid = fig.add_gridspec(len(titles) + 1, len(ladder), height_ratios=[1] * 4 + [1.3])
    for r, (arm, title) in enumerate(titles.items()):
        for i, (n, m) in enumerate(zip(ladder, maps[arm], strict=True)):
            ax = fig.add_subplot(grid[r, i])
            im = ax.imshow(m, cmap="magma", vmin=0, vmax=top)
            ax.set_title(f"N = {n}, {title}", fontsize=8)
            ax.axis("off")
    fig.colorbar(
        im,
        ax=fig.axes[: len(titles) * len(ladder)],
        shrink=0.6,
        label="point error after the view's own Sim(3) (cm)",
    )
    bottom = grid[len(titles), :].subgridspec(1, len(titles), wspace=0.3)
    for col, (arm, title) in enumerate(titles.items()):
        ax = fig.add_subplot(bottom[0, col])
        for scene, rec in summary["scenes"].items():
            ax.plot(
                ladder,
                [rec[n][arm]["chamfer_cm"] for n in ladder],
                marker="o",
                label=scene.removesuffix("_cam_00"),
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.minorticks_off()
        ax.set_xticks(ladder, [str(n) for n in ladder])
        ax.set_ylim(1, 50)
        ax.set_xlabel("views given to Déjà View")
        ax.set_ylabel("Chamfer, views 0 + 19 (cm)")
        ax.set_yticks(ticks := [1, 2, 3, 5, 10, 20, 50], [str(t) for t in ticks])
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=6)
    scene, view = (
        summary["config"]["figure"]["scene"],
        summary["config"]["figure"]["view"],
    )
    fig.suptitle(
        f"E101c: what the per-view warp is. Top: {scene} view {view}, each row one "
        "change, same pixels and colour scale. Bottom: Chamfer per scene, same axes."
    )
    fig.savefig(path, dpi=100, pil_kwargs={"quality": 90})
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
    if "gt_focal" not in next(iter(summary["scenes"].values()))[ladder[-1]]:
        return
    arms = ["per_view", *WARPS]
    print("E101c, views 0 + 19, each under its own Sim(3): Chamfer " + " | ".join(arms))
    for scene, rec in summary["scenes"].items():
        print(f"  {scene}:")
        for n in ladder:
            print(
                f"    {n:2d}: "
                + " | ".join(f"{rec[n][a]['chamfer_cm']:7.3f}" for a in arms)
                + "   fx / GT fx "
                + " ".join(f"{r:.3f}" for r in rec[n]["focal_ratio"])
                + f"   clamped px {rec[n]['inv_affine']['clamped_pixels']}"
            )
    for arm, n in itertools.product(WARPS, ladder[:-1]):
        share = [
            (rec[n][arm]["chamfer_cm"] - rec[ladder[-1]][arm]["chamfer_cm"])
            / (
                rec[n]["per_view"]["chamfer_cm"]
                - rec[ladder[-1]]["per_view"]["chamfer_cm"]
            )
            for rec in summary["scenes"].values()
        ]
        print(
            f"{arm} rise / per-view rise, N = {n} vs {ladder[-1]}: "
            + " ".join(f"{r:+.2f}" for r in share)
        )
    if "segment_affine" not in next(iter(summary["scenes"].values()))[ladder[-1]]:
        return
    arms = ["per_view", *AFFINE]
    print(
        f"{experiment(summary)}, views 0 + 19, each under its own Sim(3): Chamfer "
        + " | ".join(arms)
        + "; groups per view grid | segment; 3D RMS (cm) per round, segment, view 0"
    )
    for scene, rec in summary["scenes"].items():
        print(f"  {scene}:")
        for n in ladder:
            print(
                f"    {n:2d}: "
                + " | ".join(f"{rec[n][a]['chamfer_cm']:7.3f}" for a in arms)
                + f"   groups {rec[n]['grid_affine']['groups']} | "
                f"{rec[n]['segment_affine']['groups']}   rms "
                + " ".join(
                    f"{r:.2f}" for r in rec[n]["segment_affine"]["fit_rms_cm"][0]
                )
            )
    for arm, n in itertools.product(AFFINE, ladder[:-1]):
        share = [
            (rec[n][arm]["chamfer_cm"] - rec[ladder[-1]][arm]["chamfer_cm"])
            / (
                rec[n]["per_view"]["chamfer_cm"]
                - rec[ladder[-1]]["per_view"]["chamfer_cm"]
            )
            for rec in summary["scenes"].values()
        ]
        print(
            f"{arm} rise / per-view rise, N = {n} vs {ladder[-1]}: "
            + " ".join(f"{r:+.2f}" for r in share)
        )
    for n in ladder:
        print(
            f"segment_affine minus grid_affine Chamfer, N = {n}: "
            + " ".join(
                f"{rec[n]['segment_affine']['chamfer_cm'] - rec[n]['grid_affine']['chamfer_cm']:+.3f}"
                for rec in summary["scenes"].values()
            )
        )


def experiment(summary: dict) -> str:
    """E101d, e or f: the pixels a finished run's refit and its scoring Sim(3) used."""
    if summary["config"].get("score_align") == "interior":
        return "E101f"
    return "E101e" if summary["config"]["affine"].get("fit") == "interior" else "E101d"


def figure_affine(run_dir: Path, path: Path) -> None:
    """E101d/e: the figure view's error maps per depth refit, its groups, Chamfer per N."""
    import matplotlib as mpl  # noqa: PLC0415

    mpl.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    summary = yaml.safe_load((run_dir / "run.yaml").read_text(encoding="utf-8"))
    arrays = np.load(run_dir / "results.npz")
    ladder = summary["config"]["ladder"]
    titles = {
        "per_view": "DV depth",
        "view_affine": "a d + b per view",
        "grid_affine": "a d + b per tile",
        "segment_affine": "a d + b per GT instance",
    }
    maps = {a: [arrays[f"{a}_error_n{n}"] for n in ladder] for a in titles}
    top = float(
        np.nanpercentile(np.concatenate([m.ravel() for m in maps["per_view"]]), 95)
    )
    cols = len(ladder) + 1
    fig = plt.figure(figsize=(3.2 * cols, 13.5), layout="constrained")
    grid = fig.add_gridspec(len(titles) + 1, cols, height_ratios=[1] * 4 + [1.3])
    shown = []
    for r, (arm, title) in enumerate(titles.items()):
        for i, (n, m) in enumerate(zip(ladder, maps[arm], strict=True)):
            ax = fig.add_subplot(grid[r, i])
            im = ax.imshow(m, cmap="magma", vmin=0, vmax=top)
            ax.set_title(f"N = {n}, {title}", fontsize=8)
            ax.axis("off")
            shown.append(ax)
        if f"{arm}_groups" in arrays:
            groups = arrays[f"{arm}_groups"]
            _, inverse = np.unique(groups, return_inverse=True)
            colours = np.random.default_rng(0).uniform(0.2, 1.0, (inverse.max() + 1, 3))
            ax = fig.add_subplot(grid[r, -1])
            ax.imshow(colours[inverse.reshape(groups.shape)])
            ax.set_title(
                f"its groups ({inverse.max() + 1}), colour per group", fontsize=8
            )
            ax.axis("off")
    fig.colorbar(
        im, ax=shown, shrink=0.6, label="point error after the view's own Sim(3) (cm)"
    )
    bottom = grid[len(titles), :].subgridspec(1, len(titles), wspace=0.3)
    for col, (arm, title) in enumerate(titles.items()):
        ax = fig.add_subplot(bottom[0, col])
        for scene, rec in summary["scenes"].items():
            ax.plot(
                ladder,
                [rec[n][arm]["chamfer_cm"] for n in ladder],
                marker="o",
                label=scene.removesuffix("_cam_00"),
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.minorticks_off()
        ax.set_xticks(ladder, [str(n) for n in ladder])
        ax.set_ylim(0.5, 50)
        ax.set_xlabel("views given to Déjà View")
        ax.set_ylabel("Chamfer, views 0 + 19 (cm)")
        ax.set_yticks(ticks := [0.5, 1, 2, 5, 10, 20, 50], [str(t) for t in ticks])
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=6)
    scene, view = (
        summary["config"]["figure"]["scene"],
        summary["config"]["figure"]["view"],
    )
    fig.suptitle(
        f"{experiment(summary)}: oracle depth refits (fitted on GT"
        + {"E101d": "", "E101e": ", interior pixels"}.get(
            experiment(summary), ", interior pixels, scored under an interior Sim(3)"
        )
        + f"). Top: {scene} view {view}, same "
        "pixels and colour scale; right: the groups. Bottom: Chamfer per scene."
    )
    fig.savefig(path, dpi=100, pil_kwargs={"quality": 90})
    print(f"wrote {path}")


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
        summary = yaml.safe_load((args.figure / "run.yaml").read_text("utf-8"))
        if experiment(summary) == "E101f":
            path = Path("experiments/figures/e101f_affine_scored_interior.jpg")
            figure_affine(args.figure, path)
            return
        figure(args.figure, Path("experiments/figures/e101a_views.jpg"))
        kept = np.load(args.figure / "results.npz")
        if "per_view_error_n2" in kept:
            figure_split(args.figure, Path("experiments/figures/e101b_per_view.jpg"))
        if "gt_focal_error_n2" in kept:
            figure_warps(args.figure, Path("experiments/figures/e101c_warp.jpg"))
        if "segment_affine_error_n2" in kept:
            name = {"E101d": "e101d_affine", "E101e": "e101e_affine_interior"}
            path = Path(f"experiments/figures/{name[experiment(summary)]}.jpg")
            figure_affine(args.figure, path)
    else:
        run(args.cfg, args.splits, args.root)


if __name__ == "__main__":
    main()
