"""Score a labeled per-pixel output against per-view ground truth: surface and labels.

Ground truth is one point per pixel with ground-truth depth, lifted through the
ground-truth cameras (Hypersim's per-pixel maps). Hypersim's meshes are not public
(they need the purchased Evermotion assets), so these pixels are the only 3D ground
truth there is. The method's output is a point and a label per input pixel, in the
first view's frame at its own scale. Pixel i of the output and pixel i of the ground
truth see the same surface, so every score is taken on these correspondences and has
no threshold, cap or grid of its own. A method with another representation (mesh,
Gaussians) renders depth and labels into its own predicted cameras to be scored.
Instances meet through the pixels too: an output instance and a ground-truth instance
overlap in the pixels, over all views, that carry both ids.

- Alignment: one similarity per output by Umeyama's least squares on every pixel with
  ground-truth depth and a finite output (as VGGT and π³ align point maps; π³ and
  CUT3R add ICP, whose radius would be one more number to choose).
- Surface (7-Scenes / NRGBD protocol of CUT3R, π³, VGGT): accuracy is the mean and
  median distance of each output point to the nearest ground-truth point,
  completeness the other way round, Chamfer the mean of the two. Precision and recall
  at tau are the shares of output and ground-truth points within tau of the other
  cloud, F-score their harmonic mean (Knapitsch et al. 2017), at 1, 2, 5 and 10 cm:
  precision falls with floaters, recall with lost coverage, where a mean distance mixes
  both. Normal consistency is the mean |n . n'| over the same nearest-neighbour pairs,
  both directions averaged (Spann3R, CUT3R, π³); each cloud's normals come from its own
  per-view point map, the cross product of the central differences across the pixel
  grid, so the neighbourhood is the same one pixel for every method and density.
  Per class, accuracy takes the output points of the pixels whose ground truth has
  the class, completeness the ground-truth points of the class. Nothing is capped: an
  outlier counts with its full distance.
- Labels are scored per ground-truth point on the output's label of the same pixel,
  so they measure the segmentation, not where its points landed. Pixels whose
  ground truth is unlabeled or of a class outside the evaluation are void.

Segments: an instance of an object class is one segment over all views, so an object
split into two ids across views is two segments (the scene-level metrics of Panoptic
Lifting, PanSt3R). The background classes (walls, floor, ceiling) have no instances in
Hypersim's ground truth; there, and in the output, all pixels of such a class form one
segment. The evaluated classes are the dataset's full label set, and every score is
also given per class. mIoU and PQ are averaged over all classes, as semantic and
panoptic benchmarks report them; PQ, SQ and RQ also over the object classes (_th) and
the background ones (_st), as PanSt3R. AP is over object classes only, as the instance
benchmarks report it. The scene's surface scores cover every pixel, background
included, as the geometry protocols do.

- mIoU: IoU per class over non-void points, mean over the classes in either. Over
  several scenes each class's intersections and unions are summed first, as semantic
  benchmarks pool over a dataset (`split_scores`).
- PQ, SQ, RQ (Kirillov et al. 2019, scene-level as in Panoptic Lifting): a predicted
  and a ground-truth segment of the same class match if their IoU is above 0.5, which
  makes the matching unique and the same as the IoU-maximising assignment. Void
  points are left out of the IoU; an unmatched prediction lying more than half on
  void is not a false positive (panopticapi).
- AP, AP50, AP25 (3D instance AP as SegVGGT, IGGT and PanSt3R report it, with the
  matching of their shared reference evaluator): per class and IoU threshold, each
  ground-truth segment takes the highest-scoring prediction above the threshold,
  further matches are false positives; an unmatched prediction is a false positive
  unless more than the threshold of it lies on void. AP is averaged over thresholds
  0.5:0.95:0.05. The evaluator's minimum instance size (in mesh vertices) has no
  counterpart on pixels and is left out. Class-agnostic AP is the same with all object
  classes taken as one: it scores the instances alone, not what they are called.

Over a split, mIoU pools as above and every other score is the mean over its scenes;
a per-class score is the mean over the scenes that have the class (`split_scores`).

Fused surface (opt-in, `surface: tsdf` in the evaluation config; off by default). The
per-pixel cloud gives every surface one layer per view that sees it, and completeness
takes the nearest layer, so a thick, scattered shell scores well (E38, issue #25). The
fused scores fuse the output's depth maps, after the same alignment, and the ground
truth's into one truncated signed distance volume each (Curless and Levoy 1996, as
KinectFusion and TSDF-based MVS benchmarks fuse depth), take each volume's zero
crossings as its surface and score these two point sets like the per-pixel ones, under
`fused_*` keys. Unlike the scores above this one has a grid: the voxel size and the
truncation distance, in the ground truth's metres, set in the config and recorded with
the run. Pixels without an output point, or without GT depth (as in the per-pixel
scores), are not fused.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import Tensor

from src.segmentation.base import Segmentation, count_pairs

NONE = -1
BACKGROUND = ("wall", "floor", "ceiling")  # no instances in Hypersim: one segment each
PQ_IOU = 0.5  # PQ's matching threshold, part of its definition
AP_IOUS = np.arange(0.5, 0.951, 0.05)  # AP averages over these
AP_IOU_25 = 0.25
TAUS_CM = (1, 2, 5, 10)  # precision / recall / F-score thresholds
AUC_DEG = (3, 30)  # pose AUC thresholds (VGGT, Deja View)
OBJECT = "object"  # the one class of class-agnostic AP


@dataclass
class LabeledCloud:
    """Ground-truth points with one instance id each (NONE for none) and its class."""

    points: np.ndarray  # (N, 3) float64, ground-truth frame, m
    instance: np.ndarray  # (N,) int64
    classes: dict[int, str] = field(default_factory=dict)
    pixels: np.ndarray | None = None  # (V, H, W) bool, the pixels of the N points

    def __post_init__(self) -> None:
        """Check shapes."""
        assert self.points.ndim == 2 and self.points.shape[1] == 3, self.points.shape  # noqa: PLR2004
        assert self.instance.shape == (len(self.points),), self.instance.shape
        assert np.isfinite(self.points).all()
        assert self.pixels is None or self.pixels.sum() == len(self.points)


def class_index(
    ids: np.ndarray, classes: dict[int, str], evaluated: list[str]
) -> np.ndarray:
    """Each id's index in `evaluated`, len(evaluated) if it has no evaluated class."""
    index = {c: i for i, c in enumerate(evaluated)}
    unique, inverse = np.unique(ids, return_inverse=True)
    lut = np.array(
        [index.get(classes.get(int(i)), len(evaluated)) for i in unique], dtype=np.int64
    )
    return lut[inverse.reshape(ids.shape)]


def mean(values: list[float]) -> float:
    """Mean of the values that are not NaN, NaN if there are none."""
    values = [v for v in values if not np.isnan(v)]
    return float(np.mean(values)) if values else float("nan")


def lift(depth: np.ndarray, k: np.ndarray, cam_to_world: np.ndarray) -> np.ndarray:
    """World points (H, W, 3) of a z-depth map through a pinhole; pixel centers +0.5."""
    h, w = depth.shape
    v, u = np.mgrid[0:h, 0:w] + 0.5
    rays = np.stack([u, v, np.ones_like(u)], axis=-1) @ np.linalg.inv(k).T
    return (depth[..., None] * rays) @ cam_to_world[:3, :3].T + cam_to_world[:3, 3]


def ground_truth_cloud(
    depth: np.ndarray,
    instance_ids: np.ndarray,
    classes: dict[int, str],
    intrinsics: np.ndarray,
    cam_to_world: np.ndarray,
) -> LabeledCloud:
    """Every pixel with ground-truth depth, lifted; negative ids: none."""
    assert depth.shape == instance_ids.shape and depth.ndim == 3, depth.shape  # noqa: PLR2004
    pixels = depth > 0
    points = np.stack(
        [
            lift(d.astype(np.float64), k.astype(np.float64), c2w)
            for d, k, c2w in zip(depth, intrinsics, cam_to_world, strict=True)
        ]
    )
    ids = instance_ids[pixels].astype(np.int64)
    return LabeledCloud(
        points[pixels], np.where(ids >= 0, ids, NONE), dict(classes), pixels
    )


def umeyama(
    source: np.ndarray, target: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    """Least-squares similarity (s, R, t): target ≈ s R source + t (Umeyama 1991)."""
    assert source.shape == target.shape and source.shape[1] == 3, source.shape  # noqa: PLR2004
    mu_s, mu_t = source.mean(0), target.mean(0)
    a, b = source - mu_s, target - mu_t
    u, d, vt = np.linalg.svd(b.T @ a / len(a))
    sign = np.ones(3)
    sign[2] = np.sign(np.linalg.det(u @ vt)) or 1.0
    rotation = (u * sign) @ vt
    scale = float((d * sign).sum() / (a**2).sum(1).mean())
    return scale, rotation, mu_t - scale * rotation @ mu_s


def umeyama_torch(source: Tensor, target: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """`umeyama` in torch, differentiable in both point sets (SVD backward).

    For training through the alignment (E52d): a loss on the aligned points then also
    sees how the similarity moves with the prediction. The reflection sign is
    piecewise constant, so it carries no gradient. SVD's backward divides by the
    differences of singular values; a cloud spread in 3D keeps them apart.
    """
    assert source.shape == target.shape and source.shape[1] == 3, source.shape  # noqa: PLR2004
    assert torch.isfinite(source).all() and torch.isfinite(target).all()
    mu_s, mu_t = source.mean(0), target.mean(0)
    a, b = source - mu_s, target - mu_t
    u, d, vt = torch.linalg.svd(b.T @ a / len(a))
    det = torch.linalg.det(u @ vt).detach()
    sign = torch.ones(3, dtype=a.dtype, device=a.device)
    sign[2] = torch.where(det < 0, -1.0, 1.0)
    rotation = (u * sign) @ vt
    scale = (d * sign).sum() / (a**2).sum(1).mean()
    t = mu_t - scale * rotation @ mu_s
    assert torch.isfinite(scale) and torch.isfinite(rotation).all()
    return scale, rotation, t


def nearest(points: np.ndarray, queries: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distance of each query to its nearest point, and that point's index.

    Sliding-midpoint splits, not cKDTree's default median ones: the distances are the
    same, but on a scene's axis-aligned walls and floors far-off queries took a median
    tree over 100 times as long (154 s against 1.4 s on ai_047_009).
    """
    tree = cKDTree(points, balanced_tree=False, compact_nodes=False)
    return tree.query(queries, workers=-1)


def nearest_distances(points: np.ndarray, queries: np.ndarray) -> np.ndarray:
    """Distance of each query to its nearest point."""
    return nearest(points, queries)[0]


def threshold_scores(acc: np.ndarray, comp: np.ndarray) -> dict[str, float]:
    """Precision, recall and F-score at each of TAUS_CM, from distances in m."""
    out = {}
    for tau in TAUS_CM:
        p = float((acc < tau / 100).mean()) if len(acc) else 0.0
        r = float((comp < tau / 100).mean())
        out[f"precision_{tau}cm"], out[f"recall_{tau}cm"] = p, r
        out[f"fscore_{tau}cm"] = 2 * p * r / (p + r) if p + r > 0 else 0.0
    return out


def grid_normals(points: np.ndarray) -> np.ndarray:
    """Return unit normals (V, H, W, 3) of point maps (V, H, W, 3), NaN if undefined.

    Cross product of the central differences along x and y; NaN on the border, next to
    a missing point and where the two differences are parallel.
    """
    assert points.ndim == 4 and points.shape[-1] == 3, points.shape  # noqa: PLR2004
    normals = np.full(points.shape, np.nan)
    dx = points[:, 1:-1, 2:] - points[:, 1:-1, :-2]
    dy = points[:, 2:, 1:-1] - points[:, :-2, 1:-1]
    n = np.cross(dx, dy)
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        normals[:, 1:-1, 1:-1] = np.where(norm > 0, n / norm, np.nan)
    return normals


def normal_consistency(
    pred: tuple[np.ndarray, np.ndarray],
    truth: tuple[np.ndarray, np.ndarray],
    pairs: tuple[np.ndarray, np.ndarray],
) -> float:
    """Mean |n . n'| over nearest-neighbour pairs, each direction, then their mean.

    pred and truth: points (N, 3) and normals (N, 3); pairs: the nearest truth index of
    each pred point and the nearest pred index of each truth point. Pairs with a NaN
    normal on either side are left out.
    """
    (_, n_pred), (_, n_true) = pred, truth
    to_truth, to_pred = pairs
    sides = []
    for a, b in ((n_pred, n_true[to_truth]), (n_true, n_pred[to_pred])):
        dots = np.abs((a * b).sum(-1))
        dots = dots[np.isfinite(dots)]
        sides.append(float(dots.mean()) if len(dots) else float("nan"))
    return (sides[0] + sides[1]) / 2


def relative_angles(cam_to_world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Relative rotation (P, 3, 3) and translation (P, 3) of every view pair i < j."""
    world_to_cam = np.linalg.inv(cam_to_world)
    i, j = np.triu_indices(len(cam_to_world), 1)
    rel = world_to_cam[j] @ cam_to_world[i]
    return rel[:, :3, :3], rel[:, :3, 3]


def pose_auc(pred: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    """Pose AUC at each of AUC_DEG between camera-to-world poses (V, 4, 4), in [0, 1].

    VGGT's protocol, which Deja View reports: per view pair, the error is the larger
    of the relative rotation's angle and the angle between the relative translations'
    directions (sign-agnostic); AUC@T is the mean over t = 1..T degrees of the share of
    pairs with error below t. Invariant to a similarity of either set of poses.
    """
    assert pred.shape == truth.shape and pred.shape[1:] == (4, 4), pred.shape
    r_pred, t_pred = relative_angles(pred.astype(np.float64))
    r_true, t_true = relative_angles(truth.astype(np.float64))
    turn = np.einsum("pba,pbc->pac", r_pred, r_true)
    cos_r = (np.trace(turn, axis1=1, axis2=2) - 1) / 2
    rot = np.degrees(np.arccos(np.clip(cos_r, -1, 1)))
    unit = np.linalg.norm(t_pred, axis=-1) * np.linalg.norm(t_true, axis=-1)
    cos_t = np.abs((t_pred * t_true).sum(-1)) / np.maximum(unit, 1e-12)
    trans = np.degrees(np.arccos(np.clip(cos_t, 0, 1)))
    err = np.maximum(rot, trans)
    out = {}
    for limit in AUC_DEG:
        out[f"pose_auc_{limit}"] = float(
            np.mean([(err < t).mean() for t in range(1, limit + 1)])
        )
    return out


def surface_scores(acc: np.ndarray, comp: np.ndarray) -> dict[str, float]:
    """Accuracy, completeness and Chamfer (their mean), mean and median, in cm."""
    out = {
        "accuracy_cm": 100 * float(acc.mean()) if len(acc) else float("nan"),
        "accuracy_median_cm": 100 * float(np.median(acc)) if len(acc) else float("nan"),
        "completeness_cm": 100 * float(comp.mean()),
        "completeness_median_cm": 100 * float(np.median(comp)),
    }
    for k in ("", "_median"):
        acc_k, comp_k = out[f"accuracy{k}_cm"], out[f"completeness{k}_cm"]
        out[f"chamfer{k}_cm"] = (acc_k + comp_k) / 2
    return out


def camera_depth(points: np.ndarray, cam_to_world: np.ndarray) -> np.ndarray:
    """Camera z (V, H, W) of per-pixel world points (V, H, W, 3); 0 where NaN."""
    rot, center = cam_to_world[:, :3, :3], cam_to_world[:, :3, 3]
    z = np.einsum("vhwi,vi->vhw", points - center[:, None, None], rot[:, :, 2])
    return np.where(np.isfinite(z), z, 0.0)


def tsdf_points(
    depth: np.ndarray,
    k: np.ndarray,
    cam_to_world: np.ndarray,
    voxel: float,
    trunc: float,
) -> np.ndarray:
    """Surface points (M, 3) of the z-depth maps (V, H, W) fused into one TSDF.

    k puts pixel centers at integers (Open3D's convention); depth <= 0 is not fused.
    The surface is the marching-cubes mesh's vertices: Open3D's `extract_point_cloud`
    returns nothing for a plane midway between voxel centres.
    """
    assert depth.ndim == 3 and k.shape == (len(depth), 3, 3), (depth.shape, k.shape)  # noqa: PLR2004
    assert 0 < voxel < trunc, (voxel, trunc)
    import open3d as o3d  # noqa: PLC0415  only the opt-in fused score; needs libGL, absent on the cluster

    integration = o3d.pipelines.integration
    volume = integration.ScalableTSDFVolume(
        voxel_length=voxel,
        sdf_trunc=trunc,
        color_type=integration.TSDFVolumeColorType.NoColor,
    )
    _, h, w = depth.shape
    color = o3d.geometry.Image(np.zeros((h, w, 3), dtype=np.uint8))
    for d, kk, c2w in zip(depth, k, cam_to_world, strict=True):
        d32 = np.ascontiguousarray(np.where(d > 0, d, 0), dtype=np.float32)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color,
            o3d.geometry.Image(d32),
            depth_scale=1.0,
            depth_trunc=float(d32.max()) + 1.0,
            convert_rgb_to_intensity=False,
        )
        intrinsic = o3d.camera.PinholeCameraIntrinsic(
            w, h, kk[0, 0], kk[1, 1], kk[0, 2], kk[1, 2]
        )
        volume.integrate(rgbd, intrinsic, np.linalg.inv(c2w.astype(np.float64)))
    points = np.asarray(volume.extract_triangle_mesh().vertices, dtype=np.float64)
    assert np.isfinite(points).all()
    return points


def fused_metrics(
    points: np.ndarray,
    cameras: tuple[np.ndarray, np.ndarray],
    align: np.ndarray,
    truth: np.ndarray,
    tsdf: dict[str, float],
) -> dict[str, float]:
    """Fused-surface scores (see module), `fused_` before surface_scores' keys.

    points: the output per pixel (V, H, W, 3) in its own frame, NaN where none, on the
    pinholes `cameras` (k, cam_to_world); align: its s R | t onto the ground truth;
    truth: the ground truth's fused surface (M, 3); tsdf: voxel and trunc in metres.
    """
    k, cam_to_world = cameras
    scale = float(np.cbrt(np.linalg.det(align[:3, :3])))
    fused = tsdf_points(
        camera_depth(points, cam_to_world),
        k,
        cam_to_world,
        tsdf["voxel"] / scale,
        tsdf["trunc"] / scale,
    )
    fused = fused @ align[:3, :3].T + align[:3, 3]
    acc = nearest_distances(truth, fused)
    comp = nearest_distances(fused, truth)
    return {f"fused_{key}": v for key, v in surface_scores(acc, comp).items()} | {
        "fused_points": float(len(fused))
    }


def surface_metrics(
    pred: np.ndarray, truth: LabeledCloud, evaluated: list[str]
) -> dict[str, float | dict[str, dict[str, float]]]:
    """Surface scores of the scene and per evaluated class (see module).

    pred: (N, 3) the output point of each ground-truth point's pixel, NaN where none.
    """
    assert pred.shape == truth.points.shape, (pred.shape, truth.points.shape)
    found = np.isfinite(pred).all(1)
    acc = np.full(len(pred), np.nan)
    acc[found], to_truth = nearest(truth.points, pred[found])
    comp, to_pred = nearest(pred[found], truth.points)
    index = class_index(truth.instance, truth.classes, evaluated)
    per_class = {
        c: surface_scores(acc[found & (index == i)], comp[index == i])
        for i, c in enumerate(evaluated)
        if (index == i).any()
    }
    out = surface_scores(acc[found], comp) | threshold_scores(acc[found], comp)
    if truth.pixels is not None:
        n_pred, n_true = (
            grid_normals(on_grid(p, truth.pixels))[truth.pixels]
            for p in (pred, truth.points)
        )
        out["normal_consistency"] = normal_consistency(
            (pred[found], n_pred[found]), (truth.points, n_true), (to_truth, to_pred)
        )
    return out | {"surface_per_class": per_class}


def on_grid(points: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    """Return points (N, 3) of the True pixels of (V, H, W) as a map, NaN elsewhere."""
    grid = np.full((*pixels.shape, 3), np.nan)
    grid[pixels] = points
    return grid


def segments(
    ids: np.ndarray, classes: dict[int, str], evaluated: list[str]
) -> tuple[np.ndarray, dict[int, str]]:
    """Segment per point (see module) and the class of each segment.

    Objects keep their instance id; a background class c becomes the segment
    -2 - evaluated.index(c), as does no instance. Classes outside `evaluated`: NONE.
    """
    index = class_index(ids, classes, evaluated)
    out = np.where(index < len(evaluated), ids, NONE)
    seg_class = {int(i): classes[int(i)] for i in np.unique(out) if i != NONE}
    for c in BACKGROUND:
        if c in evaluated:
            out[index == evaluated.index(c)] = -2 - evaluated.index(c)
            seg_class[-2 - evaluated.index(c)] = c
    present = set(np.unique(out).tolist())
    seg_class = {s: c for s, c in seg_class.items() if s in present}
    return out, seg_class


@dataclass
class Overlaps:
    """Segment sizes and intersections over all ground-truth points."""

    gt_class: dict[int, str]
    pred_class: dict[int, str]
    gt_size: dict[int, int]
    pred_size: dict[int, int]  # including the points on void
    pred_void: dict[int, int]  # points of the prediction on void
    inter: dict[tuple[int, int], int]  # (pred, gt) of the same class

    def iou(self, p: int, g: int) -> float:
        """IoU of a prediction and a ground-truth segment, void points included."""
        n = self.inter.get((p, g), 0)
        return n / (self.pred_size[p] + self.gt_size[g] - n)


def overlaps(
    gt: np.ndarray,
    gt_class: dict[int, str],
    pred: np.ndarray,
    pred_class: dict[int, str],
) -> Overlaps:
    """Sizes and same-class intersections of segments; NONE in gt is void."""
    gt_size: dict[int, int] = Counter()
    pred_size: dict[int, int] = Counter()
    pred_void: dict[int, int] = {}
    inter: dict[tuple[int, int], int] = {}
    preds, gts, counts = count_pairs(pred, gt)
    for p, g, n in zip(preds.tolist(), gts.tolist(), counts.tolist(), strict=True):
        if g != NONE:
            gt_size[g] += n
        if p == NONE:
            continue
        pred_size[p] += n
        if g == NONE:
            pred_void[p] = n
        elif pred_class[p] == gt_class[g]:
            inter[p, g] = n
    return Overlaps(gt_class, pred_class, gt_size, pred_size, pred_void, inter)


def iou_counts(
    gt_index: np.ndarray, pred_index: np.ndarray, evaluated: list[str]
) -> dict[str, dict[str, int]]:
    """Intersection and union per evaluated class in either, over non-void points.

    gt_index, pred_index: `class_index` of each point; the prediction's last index, no
    evaluated class, still counts in the union of the point's ground-truth class.
    """
    n = len(evaluated)
    scored = gt_index < n
    confusion = np.bincount(
        gt_index[scored] * (n + 1) + pred_index[scored], minlength=n * (n + 1)
    ).reshape(n, n + 1)
    inter = confusion.diagonal()
    union = confusion.sum(1) + confusion[:, :n].sum(0) - inter
    return {
        c: {"intersection": int(i), "union": int(u)}
        for c, i, u in zip(evaluated, inter, union, strict=True)
        if u
    }


def class_ious(counts: dict[str, dict[str, int]]) -> dict[str, float]:
    """IoU per class of `iou_counts`."""
    return {c: n["intersection"] / n["union"] for c, n in counts.items()}


def panoptic_quality(ov: Overlaps, evaluated: list[str]) -> dict[str, dict[str, float]]:
    """PQ, SQ and RQ per class (panopticapi's rules, see module)."""
    matched = {}
    for p, g in ov.inter:
        # IoU without the prediction's void points, as panopticapi
        n = ov.inter[p, g]
        iou = n / (ov.pred_size[p] - ov.pred_void.get(p, 0) + ov.gt_size[g] - n)
        if iou > PQ_IOU:
            matched[p, g] = iou
    out = {}
    for c in evaluated:
        tp = [iou for (p, _), iou in matched.items() if ov.pred_class[p] == c]
        hit_p = {p for p, _ in matched}
        hit_g = {g for _, g in matched}
        fn = sum(1 for g, k in ov.gt_class.items() if k == c and g not in hit_g)
        fp = sum(
            1
            for p, k in ov.pred_class.items()
            if k == c
            and p not in hit_p
            and ov.pred_void.get(p, 0) / ov.pred_size[p] <= PQ_IOU
        )
        if tp or fp or fn:
            rq = len(tp) / (len(tp) + fp / 2 + fn / 2)
            sq = float(np.mean(tp)) if tp else 0.0
            out[c] = {"pq": sq * rq, "sq": sq, "rq": rq}
    return out


def ap_matches(
    ov: Overlaps, scores: dict[int, float], c: str, threshold: float
) -> tuple[list[float], list[float], int]:
    """Per scored detection: true or false, its score; and the missed ground truths."""
    gts = [g for g, k in ov.gt_class.items() if k == c]
    preds = [p for p, k in ov.pred_class.items() if k == c]
    visited: set[int] = set()
    true, score = [1.0] * len(gts), [-np.inf] * len(gts)
    match = [False] * len(gts)
    missed = 0
    for i, g in enumerate(gts):
        found = False
        for p in preds:
            if (p, g) not in ov.inter or p in visited or ov.iou(p, g) <= threshold:
                continue
            confidence = scores.get(p, 0.0)
            if match[i]:  # a second match: the lower score is a false positive
                true.append(0.0)
                score.append(min(score[i], confidence))
                match.append(True)
                score[i] = max(score[i], confidence)
            else:
                found, match[i], score[i] = True, True, confidence
                visited.add(p)
        missed += not found
    y_true = [t for t, m in zip(true, match, strict=True) if m]
    y_score = [s for s, m in zip(score, match, strict=True) if m]
    for p in preds:
        if any(ov.iou(p, g) > threshold for g in gts if (p, g) in ov.inter):
            continue
        if ov.pred_void.get(p, 0) / ov.pred_size[p] <= threshold:
            y_true.append(0.0)
            y_score.append(scores.get(p, 0.0))
    return y_true, y_score, missed


def instance_ap(
    ov: Overlaps, scores: dict[int, float], c: str, threshold: float
) -> float:
    """AP of one class at one IoU threshold (see module)."""
    if c not in ov.gt_class.values():
        return float("nan")
    if c not in ov.pred_class.values():
        return 0.0
    y_true, y_score, missed = ap_matches(ov, scores, c, threshold)
    order = np.argsort(y_score)
    t_sorted, s_sorted = np.array(y_true)[order], np.array(y_score)[order]
    cumsum = np.cumsum(t_sorted)
    _, unique = np.unique(s_sorted, return_index=True)
    total = cumsum[-1] if len(cumsum) else 0
    cumsum = np.append(cumsum, 0)  # cumsum[-1] = 0 for the first unique score
    precision, recall = np.zeros(len(unique) + 1), np.zeros(len(unique) + 1)
    for k, j in enumerate(unique):
        tp = total - cumsum[j - 1]
        fp = len(s_sorted) - j - tp
        fn = cumsum[j - 1] + missed
        precision[k] = tp / (tp + fp)
        recall[k] = tp / (tp + fn)
    precision[-1], recall[-1] = 1.0, 0.0
    widths = np.convolve(np.r_[recall[0], recall, 0.0], [-0.5, 0, 0.5], "valid")
    return float(precision @ widths)


def agnostic_ap(
    gt: np.ndarray,
    gt_class: dict[int, str],
    pred: np.ndarray,
    pred_class: dict[int, str],
    scores: dict[int, float],
) -> float:
    """AP over `AP_IOUS` with every object class taken as one (see module)."""

    def merged(seg_class: dict[int, str]) -> dict[int, str]:
        return {s: c if c in BACKGROUND else OBJECT for s, c in seg_class.items()}

    ov = overlaps(gt, merged(gt_class), pred, merged(pred_class))
    return mean([instance_ap(ov, scores, OBJECT, t) for t in AP_IOUS])


def label_metrics(
    truth: LabeledCloud,
    pred_ids: np.ndarray,
    pred_classes: dict[int, str],
    pred_scores: dict[int, float],
    evaluated: list[str],
) -> dict[str, float | dict]:
    """MIoU, PQ / SQ / RQ and AP / AP50 / AP25, per class and averaged (see module).

    Also class-agnostic AP, and each class's `iou_counts` for pooling over a split.

    pred_ids: (N,) the output's instance at each ground-truth point's pixel.
    """
    assert pred_ids.shape == truth.instance.shape, pred_ids.shape
    gt_seg, gt_class = segments(truth.instance, truth.classes, evaluated)
    pred_seg, pred_class = segments(pred_ids, pred_classes, evaluated)
    scores = {
        int(s): pred_scores.get(int(s), 0.0) for s in pred_class if s >= 0
    }  # a background segment is its class's only prediction: its score is moot
    counts = iou_counts(
        class_index(gt_seg, gt_class, evaluated),
        class_index(pred_seg, pred_class, evaluated),
        evaluated,
    )
    ious = class_ious(counts)
    ov = overlaps(gt_seg, gt_class, pred_seg, pred_class)
    pq = panoptic_quality(ov, evaluated)
    ap = {
        c: [instance_ap(ov, scores, c, t) for t in (*AP_IOUS, AP_IOU_25)]
        for c in evaluated
    }
    objects = [c for c in evaluated if c not in BACKGROUND]
    background = [c for c in evaluated if c in BACKGROUND]
    return {
        "miou": mean(list(ious.values())),
        **{k: mean([v[k] for v in pq.values()]) for k in ("pq", "sq", "rq")},
        **{
            f"{k}_{part}": mean([pq[c][k] for c in classes if c in pq])
            for part, classes in (("th", objects), ("st", background))
            for k in ("pq", "sq", "rq")
        },
        "ap": mean([v for c in objects for v in ap[c][:-1]]),
        "ap50": mean([ap[c][0] for c in objects]),
        "ap25": mean([ap[c][-1] for c in objects]),
        "ap_agnostic": agnostic_ap(gt_seg, gt_class, pred_seg, pred_class, scores),
        "iou_counts": counts,
        "iou_per_class": ious,
        "pq_per_class": pq,
        "ap_per_class": {
            c: {"ap": mean(v[:-1]), "ap50": v[0], "ap25": v[-1]}
            for c, v in ap.items()
            if not np.isnan(v[0])
        },
    }


def align_output(
    truth: LabeledCloud, points: np.ndarray
) -> tuple[np.ndarray, float, np.ndarray]:
    """Each GT pixel's output point aligned by Umeyama on the finite ones; s; s R | t.

    points is per pixel (V, H, W, 3), NaN where the output has none; the aligned points
    (N, 3) keep the NaN, the alignment is a (4, 4) matrix.
    """
    assert truth.pixels is not None
    assert points.shape == (*truth.pixels.shape, 3), (points.shape, truth.pixels.shape)
    pred = points[truth.pixels].astype(np.float64)
    found = np.isfinite(pred).all(1)
    s, rotation, t = umeyama(pred[found], truth.points[found])
    align = np.eye(4)
    align[:3, :3], align[:3, 3] = s * rotation, t
    return s * pred @ rotation.T + t, s, align


def score_output(
    truth: LabeledCloud, points: np.ndarray, labels: Segmentation, evaluated: list[str]
) -> dict:
    """Align a per-pixel output (V, H, W, 3) with its labels, score it (see module).

    The alignment is returned under `align` as a (4, 4) matrix, s R | t.
    """
    pred, s, align = align_output(truth, points)
    ids = labels.instance_ids[truth.pixels].astype(np.int64)
    ids = np.where(ids >= 0, ids, NONE)
    return {
        "scale": s,
        "align": align,
        **surface_metrics(pred, truth, evaluated),
        **label_metrics(truth, ids, labels.classes, labels.scores, evaluated),
    }


def mean_over_scenes(scenes: list[dict]) -> dict:
    """Mean of each score, nested dicts per key, over the scenes that have it."""
    out = {}
    for key in dict.fromkeys(k for scene in scenes for k in scene):
        values = [scene[key] for scene in scenes if key in scene]
        nested = isinstance(values[0], dict)
        out[key] = mean_over_scenes(values) if nested else mean(values)
    return out


def split_scores(scenes: list[dict]) -> dict:
    """Scores of a split from its scenes' `score_output`, without `align` (see module).

    The alignment scale belongs to one scene and has no aggregate.
    """
    counts: dict[str, dict[str, int]] = {}
    for scene in scenes:
        for c, n in scene["iou_counts"].items():
            pooled = counts.setdefault(c, {"intersection": 0, "union": 0})
            pooled["intersection"] += n["intersection"]
            pooled["union"] += n["union"]
    ious = class_ious(counts)
    averaged = [
        {k: v for k, v in scene.items() if k not in ("scale", "iou_counts")}
        for scene in scenes
    ]
    return mean_over_scenes(averaged) | {
        "miou": mean(list(ious.values())),
        "iou_counts": counts,
        "iou_per_class": ious,
    }
