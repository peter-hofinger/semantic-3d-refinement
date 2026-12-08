"""E102g: render and score GLUEMAP sparse SfM vs Déjà View (full and confidence-cut) on the bedroom.

Reads a COLMAP binary sparse reconstruction produced by GLUEMAP, aligns its registered camera
centres onto Hypersim's ground-truth camera centres via Umeyama Sim(3), transforms its sparse RGB
points into the GT metric frame, and compares against:
  - Ground truth (Hypersim, 20 views at 378 x 504);
  - Déjà View (100% pixels, aligned by its own Umeyama Sim(3) as `scene_eval`);
  - Déjà View (confidence top 70% and top 50%, via `filters.keep_top(ranks(conf), q)`,
    each aligned by its own Umeyama Sim(3));
  - GLUEMAP sparse SfM (aligned by camera-centre Umeyama Sim(3); optionally also scored with
    a 2x2 splat in the figure if sparse points are faint, clearly noted in the caption).

Writes `experiments/figures/e102g_bedroom_clouds.jpg` and `experiments/results/e102g_bedroom.md`.

  uv run python -m experiments.scripts.e102g_gluemap_clouds \
      --colmap runs/e102g/ai_006_007_cam_00/gluemap_out/sparse/0
"""

import argparse
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial import cKDTree

from experiments.scripts.e102a_clouds import (
    BLUE,
    CHARCOAL,
    CLOUD_PX,
    DARK,
    FIGURES,
    MID,
    cloud_grid,
    cut_scores,
    render,
    virtual_camera,
)
from experiments.scripts.e102a_run import BEDROOM
from src.analysis.filters import keep_top, ranks
from src.evaluation.labeled import (
    LabeledCloud,
    ground_truth_cloud,
    umeyama,
)
from src.geometry import Geometry
from src.loaders.ground_truth import GroundTruth
from src.loaders.views import Views
from src.refinement.multiview import points_from_rays, scene_from_geometry

CAMERA_MODEL_PARAMS: dict[int, tuple[str, int]] = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
}

OUT_FIG = FIGURES / "e102g_bedroom_clouds.jpg"
OUT_MD = Path("experiments/results/e102g_bedroom.md")


@dataclass(frozen=True)
class ColmapCamera:
    """One COLMAP camera entry."""

    camera_id: int
    model: str
    width: int
    height: int
    params: np.ndarray


@dataclass(frozen=True)
class ColmapImage:
    """One COLMAP registered image entry."""

    image_id: int
    qvec: np.ndarray
    tvec: np.ndarray
    camera_id: int
    name: str
    xys: np.ndarray  # (P, 2) float64
    point3d_ids: np.ndarray  # (P,) int64


@dataclass(frozen=True)
class ColmapModel:
    """Parsed COLMAP sparse reconstruction."""

    cameras: dict[int, ColmapCamera]
    images: dict[int, ColmapImage]
    point_ids: np.ndarray  # (M,) int64
    xyz: np.ndarray  # (M, 3) float64
    rgb: np.ndarray  # (M, 3) float64 in [0, 1]


def qvec2rotmat(qvec: np.ndarray) -> np.ndarray:
    """Convert COLMAP quaternion (w, x, y, z) to 3x3 world-to-camera rotation matrix."""
    assert qvec.shape == (4,)
    w, x, y, z = qvec / np.linalg.norm(qvec)
    return np.array(
        [
            [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * z * x + 2 * w * y],
            [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
            [2 * z * x - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y],
        ],
        dtype=np.float64,
    )


def _read_exact(fid: object, fmt: str) -> tuple:
    size = struct.calcsize("<" + fmt)
    buf = fid.read(size)  # type: ignore[attr-defined]
    assert len(buf) == size, f"truncated COLMAP binary: expected {size}, got {len(buf)}"
    return struct.unpack("<" + fmt, buf)


def read_colmap_binary(sparse_dir: Path) -> ColmapModel:
    """Read `cameras.bin`, `images.bin`, and `points3D.bin` from `sparse_dir`."""
    assert (sparse_dir / "cameras.bin").exists(), f"missing cameras.bin in {sparse_dir}"
    assert (sparse_dir / "images.bin").exists(), f"missing images.bin in {sparse_dir}"
    assert (sparse_dir / "points3D.bin").exists(), (
        f"missing points3D.bin in {sparse_dir}"
    )

    cameras: dict[int, ColmapCamera] = {}
    with (sparse_dir / "cameras.bin").open("rb") as f:
        (n_cam,) = _read_exact(f, "Q")
        for _ in range(n_cam):
            cid, model_id, width, height = _read_exact(f, "iiQQ")
            model_name, n_params = CAMERA_MODEL_PARAMS[model_id]
            params = np.array(_read_exact(f, "d" * n_params), dtype=np.float64)
            cameras[cid] = ColmapCamera(cid, model_name, width, height, params)

    images: dict[int, ColmapImage] = {}
    with (sparse_dir / "images.bin").open("rb") as f:
        (n_img,) = _read_exact(f, "Q")
        for _ in range(n_img):
            props = _read_exact(f, "idddddddi")
            iid = int(props[0])
            qvec = np.array(props[1:5], dtype=np.float64)
            tvec = np.array(props[5:8], dtype=np.float64)
            cid = int(props[8])
            name_bytes = bytearray()
            while (ch := f.read(1)) != b"\x00":
                assert ch, "unexpected EOF reading COLMAP image name"
                name_bytes.extend(ch)
            name = name_bytes.decode("utf-8")
            (n_p2d,) = _read_exact(f, "Q")
            p2d_dtype = np.dtype([("x", "<f8"), ("y", "<f8"), ("p3d", "<i8")])
            p2d = np.fromfile(f, dtype=p2d_dtype, count=n_p2d)
            assert len(p2d) == n_p2d
            xys = np.column_stack([p2d["x"], p2d["y"]]).astype(np.float64)
            p3d_ids = p2d["p3d"].astype(np.int64)
            images[iid] = ColmapImage(iid, qvec, tvec, cid, name, xys, p3d_ids)

    with (sparse_dir / "points3D.bin").open("rb") as f:
        (n_pts,) = _read_exact(f, "Q")
        point_ids = np.empty(n_pts, dtype=np.int64)
        xyz = np.empty((n_pts, 3), dtype=np.float64)
        rgb = np.empty((n_pts, 3), dtype=np.float64)
        for i in range(n_pts):
            pid, x, y, z, r, g, b, _ = _read_exact(f, "QdddBBBd")
            point_ids[i] = pid
            xyz[i] = (x, y, z)
            rgb[i] = (r / 255.0, g / 255.0, b / 255.0)
            (track_len,) = _read_exact(f, "Q")
            f.seek(track_len * 8, 1)

    assert np.isfinite(xyz).all()
    assert np.isfinite(rgb).all()
    return ColmapModel(cameras, images, point_ids, xyz, rgb)


def extract_track_rgb(model: ColmapModel, images_rgb: np.ndarray) -> np.ndarray:
    """Return (M, 3) float64 RGB in [0, 1] from 2D track observations if `model.rgb` is zero."""
    if model.rgb.max() > 0:
        return model.rgb
    assert images_rgb.ndim == 4
    assert images_rgb.shape[-1] == 3
    h, w = images_rgb.shape[1:3]
    pid_to_idx = {int(pid): i for i, pid in enumerate(model.point_ids)}
    sums = np.zeros_like(model.rgb)
    counts = np.zeros(len(model.point_ids), dtype=np.int64)
    for img in model.images.values():
        view_idx = int(Path(img.name).stem)
        obs = img.point3d_ids >= 0
        if not obs.any():
            continue
        u = np.clip(np.round(img.xys[obs, 0]).astype(np.int64), 0, w - 1)
        v = np.clip(np.round(img.xys[obs, 1]).astype(np.int64), 0, h - 1)
        colors = images_rgb[view_idx, v, u].astype(np.float64) / 255.0
        for p3d, col in zip(img.point3d_ids[obs], colors, strict=True):
            idx = pid_to_idx.get(int(p3d))
            if idx is not None:
                sums[idx] += col
                counts[idx] += 1
    out = np.where(counts[:, None] > 0, sums / np.maximum(counts[:, None], 1), 0.0)
    assert np.isfinite(out).all()
    return out


def pose_metrics(
    pred_c2w: np.ndarray, gt_c2w: np.ndarray
) -> tuple[float, float, float, tuple[float, np.ndarray, np.ndarray]]:
    """Align pred camera centres onto GT via Umeyama; return (rmse_cm, med_cm, rot_deg, sim3)."""
    assert pred_c2w.shape == gt_c2w.shape
    assert pred_c2w.shape[1:] == (4, 4)
    assert len(pred_c2w) >= 3
    pred_c = pred_c2w[:, :3, 3]
    gt_c = gt_c2w[:, :3, 3]
    scale, rot, trans = umeyama(pred_c, gt_c)
    aligned_c = scale * pred_c @ rot.T + trans
    err_cm = 100.0 * np.linalg.norm(aligned_c - gt_c, axis=1)
    rmse_cm = float(np.sqrt(np.mean(err_cm**2)))
    med_cm = float(np.median(err_cm))
    rot_errs = []
    for r_pred, r_gt in zip(pred_c2w[:, :3, :3], gt_c2w[:, :3, :3], strict=True):
        r_rel = (rot @ r_pred) @ r_gt.T
        # |R - I|_F = 2 sqrt(2) sin(a / 2); arccos of the trace loses a near zero
        half = min(np.linalg.norm(r_rel - np.eye(3)) / np.sqrt(8.0), 1.0)
        rot_errs.append(float(np.degrees(2.0 * np.arcsin(half))))
    return rmse_cm, med_cm, float(np.mean(rot_errs)), (scale, rot, trans)


def cloud_metrics_cm(pred_pts: np.ndarray, truth: LabeledCloud) -> dict[str, float]:
    """Compute accuracy, completeness, and Chamfer (cm) in the shared GT metric frame."""
    assert pred_pts.ndim == 2
    assert pred_pts.shape[1] == 3
    assert len(pred_pts) > 0
    assert np.isfinite(pred_pts).all()
    d_acc, _ = cKDTree(truth.points, balanced_tree=False, compact_nodes=False).query(
        pred_pts, workers=-1
    )
    d_comp, _ = cKDTree(pred_pts, balanced_tree=False, compact_nodes=False).query(
        truth.points, workers=-1
    )
    acc = float(100.0 * d_acc.mean())
    comp = float(100.0 * d_comp.mean())
    return {
        "accuracy_cm": acc,
        "accuracy_median_cm": float(100.0 * np.median(d_acc)),
        "completeness_cm": comp,
        "chamfer_cm": 0.5 * (acc + comp),
    }


def render_sparse(
    points: np.ndarray,
    colors: np.ndarray,
    camera: tuple[np.ndarray, np.ndarray],
    size: tuple[int, int],
    radius: int = 1,
) -> np.ndarray:
    """Render points with (2*radius+1)-px square splats sorted back-to-front."""
    if radius == 0:
        return render(points, colors, camera, size)
    w, h = size
    centre, rot = camera
    p = (points - centre) @ rot.T
    front = p[:, 2] > 1e-3
    p, colors = p[front], colors[front]
    f = (w / 2) / np.tan(np.deg2rad(70.0) / 2)
    u = np.round(f * p[:, 0] / p[:, 2] + w / 2).astype(int)
    v = np.round(f * p[:, 1] / p[:, 2] + h / 2).astype(int)
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    order = np.argsort(-p[inside, 2])
    us, vs, cs = u[inside][order], v[inside][order], colors[inside][order]
    image = np.full((h, w, 3), 0xE6 / 255)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            yy = np.clip(vs + dy, 0, h - 1)
            xx = np.clip(us + dx, 0, w - 1)
            image[yy, xx] = cs
    return image


def main() -> None:
    """Evaluate and render GT, Déjà View (full + confidence cuts), and GLUEMAP."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cfg", type=Path, default=Path("configs/eval_hypersim.yaml"))
    parser.add_argument("--scene", default=BEDROOM)
    parser.add_argument(
        "--colmap",
        type=Path,
        default=Path("runs/e102g/ai_006_007_cam_00/gluemap_out/gluemap_aba"),
    )
    parser.add_argument("--quantiles", type=float, nargs="+", default=[0.7, 0.5])
    args = parser.parse_args()

    raw = yaml.safe_load(args.cfg.read_text())
    folder = Path(raw["root"]) / args.scene
    views_name = raw["views"]
    backbone = raw["backbone"]
    views = Views.load(folder / f"{views_name}.npz")
    gt = GroundTruth.load(folder / f"gt_{views_name}.npz")
    truth = ground_truth_cloud(
        gt.depth, gt.instance_ids, gt.classes, views.intrinsics, views.cam_to_world
    )
    scene = scene_from_geometry(Geometry.load(folder / f"{backbone}_{views_name}.npz"))
    rays = scene.rays.double().numpy()
    deja = points_from_rays(scene.depth.double(), scene.rays.double()).numpy()
    conf = scene.conf.double().numpy()
    conf_ranks = ranks(conf)
    valid = truth.pixels
    assert valid is not None
    rgb = views.images[valid] / 255.0

    # Virtual camera behind view 18 in GT metric frame
    pred_valid = deja[valid]
    centre, rot = virtual_camera(pred_valid, rays)
    sc, r, t = umeyama(pred_valid, truth.points)
    camera = (sc * r @ centre + t, rot @ r.T)

    # Déjà View pose metrics against GT
    deja_c2w = np.broadcast_to(np.eye(4), (len(views.images), 4, 4)).copy()
    deja_c2w[:, :3, :3] = scene.rotation.double().numpy()
    deja_c2w[:, :3, 3] = scene.center.double().numpy()
    deja_rmse, deja_med, deja_rot, _ = pose_metrics(
        deja_c2w, views.cam_to_world.astype(np.float64)
    )

    # GLUEMAP sparse model
    model = read_colmap_binary(args.colmap)
    reg_pairs: list[tuple[int, ColmapImage]] = []
    for img in model.images.values():
        idx = int(Path(img.name).stem)
        reg_pairs.append((idx, img))
    reg_pairs.sort(key=lambda pair: pair[0])
    reg_idx = np.array([p[0] for p in reg_pairs], dtype=np.int64)
    gm_c2w = np.zeros((len(reg_pairs), 4, 4), dtype=np.float64)
    gm_c2w[:, 3, 3] = 1.0
    for k, (_, img) in enumerate(reg_pairs):
        r_w2c = qvec2rotmat(img.qvec)
        gm_c2w[k, :3, :3] = r_w2c.T
        gm_c2w[k, :3, 3] = -r_w2c.T @ img.tvec
    gm_rmse, gm_med, gm_rot, (gm_s, gm_r, gm_t) = pose_metrics(
        gm_c2w, views.cam_to_world[reg_idx].astype(np.float64)
    )
    gm_xyz_gt = gm_s * model.xyz @ gm_r.T + gm_t
    gm_rgb = extract_track_rgb(model, views.images)
    gm_metrics = cloud_metrics_cm(gm_xyz_gt, truth)

    cam0 = next(iter(model.cameras.values()))
    gm_fx = float(cam0.params[0])
    gt_fx = float(views.intrinsics[0, 0, 0])
    deja_fx = float(scene.k[0, 0, 0])

    # Render panels
    panels = [
        (
            "Ground truth",
            CHARCOAL,
            f"Hypersim, {len(views.images)} views",
            render(truth.points, rgb, camera, CLOUD_PX),
        )
    ]
    rows_md = [
        f"# E102g: Bedroom `{args.scene}` baseline comparison (20 views, 378 x 504)",
        "",
        "## Pose & focal comparison against GT",
        "",
        "| Method | Registered | Camera centre RMSE (cm) | Median (cm) | Rotation err (deg) | Focal fx (px) |",
        "|---|---|---|---|---|---|",
        f"| GT (Hypersim) | 20 / 20 | 0.00 | 0.00 | 0.00 | {gt_fx:.1f} |",
        f"| Déjà View (K=16) | 20 / 20 | {deja_rmse:.2f} | {deja_med:.2f} | {deja_rot:.2f} | {deja_fx:.1f} |",
        f"| GLUEMAP (Pi3, sparse SfM) | {len(reg_idx)} / {len(views.images)} | {gm_rmse:.2f} | {gm_med:.2f} | {gm_rot:.2f} | {gm_fx:.1f} |",
        "",
        "## Point cloud metrics (GT metric frame, cm)",
        "",
        "| Method | Alignment | Points | Accuracy (cm) | Completeness (cm) | Chamfer (cm) |",
        "|---|---|---|---|---|---|",
    ]

    # Déjà View full + confidence cuts
    cuts: list[tuple[str, str, np.ndarray]] = [
        ("Déjà View (100%)", MID, np.ones(valid.shape, dtype=bool)),
        *[
            (f"Déjà View (conf top {q:.0%})", DARK, keep_top(conf_ranks, q))
            for q in args.quantiles
        ],
    ]

    for title, color, kept in cuts:
        scores_q, aligned_q, kept_rows = cut_scores(truth, deja, kept)
        share = float(kept[valid].mean())
        sub = (
            f"{scores_q['chamfer_cm']:.2f} cm (acc {scores_q['accuracy_cm']:.2f}, "
            f"comp {scores_q['completeness_cm']:.2f}) · {share:.0%}"
        )
        panels.append(
            (title, color, sub, render(aligned_q, rgb[kept_rows], camera, CLOUD_PX))
        )
        rows_md.append(
            f"| {title} | per-output Umeyama | {len(aligned_q):,} | "
            f"{scores_q['accuracy_cm']:.3f} | {scores_q['completeness_cm']:.3f} | "
            f"{scores_q['chamfer_cm']:.3f} |"
        )

    gm_sub = (
        f"{gm_metrics['chamfer_cm']:.2f} cm (acc {gm_metrics['accuracy_cm']:.2f}, "
        f"comp {gm_metrics['completeness_cm']:.2f}) · {len(gm_xyz_gt):,} pts"
    )
    panels.append(
        (
            "GLUEMAP (sparse SfM)",
            BLUE,
            gm_sub,
            render_sparse(gm_xyz_gt, gm_rgb, camera, CLOUD_PX, radius=1),
        )
    )
    rows_md.append(
        f"| GLUEMAP (sparse SfM) | camera-centre Umeyama | {len(gm_xyz_gt):,} | "
        f"{gm_metrics['accuracy_cm']:.3f} (med {gm_metrics['accuracy_median_cm']:.3f}) | "
        f"{gm_metrics['completeness_cm']:.3f} | {gm_metrics['chamfer_cm']:.3f} |"
    )

    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(rows_md) + "\n")
    print("\n".join(rows_md))

    cloud_grid(
        panels,
        OUT_FIG,
        f"Bedroom {args.scene}, 20 views, RGB clouds in GT metric frame (virtual camera behind view 18).\n"
        "Déjà View: per-pixel Umeyama Sim(3); confidence cuts keep top 70% / 50% by `filters.keep_top`. "
        "GLUEMAP: sparse SfM (3x3 px splats for visibility), aligned by camera centres.",
        iw=2.55,
    )


if __name__ == "__main__":
    main()
