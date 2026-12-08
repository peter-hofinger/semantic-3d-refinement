"""E102g: stage MVSFormer++ on the bedroom from GLUEMAP's COLMAP model and score its cloud.

MVSFormer++ (Cao et al., ICLR 2024) hosts its pretrained checkpoints exclusively on OneDrive
(`https://1drv.ms/f/s!AnZvbwfkzTydkk0TEvkA7M8cRY92?e=ZjncP5`, requires interactive login).
This script stages the MVSNet-formatted bedroom scene (`cams/`, `images/`, `pair.txt`, and
`scenes.txt`) from GLUEMAP's COLMAP binary model via `colmap2mvsnet.py` (with a runtime
`np.asscalar` shim for NumPy 2.x) and, once the checkpoint is downloaded to
`data/third_party/mvsformerpp/checkpoints/tnt_ckpt.pth` (or passed via `--ckpt`), runs
MVSFormer++ inference + DPCD fusion, aligns the resulting `.ply` onto Hypersim GT via GLUEMAP's
camera-centre Umeyama Sim(3), and prints/renders the comparison against Déjà View and GLUEMAP.

Prepare MVSNet inputs from GLUEMAP:
  uv run python -m experiments.scripts.e102g_mvsformer --prepare-only

Run & score once `--ckpt` is available:
  uv run python -m experiments.scripts.e102g_mvsformer \
      --ckpt data/third_party/mvsformerpp/checkpoints/tnt_ckpt.pth \
      --python data/third_party/mvsformerpp/env/bin/python
"""

import argparse
import os
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import yaml

from experiments.scripts.e102a_clouds import (
    BLUE,
    CHARCOAL,
    CLOUD_PX,
    DARK,
    MID,
    cloud_grid,
    cut_scores,
    render,
    virtual_camera,
)
from experiments.scripts.e102a_run import BEDROOM
from experiments.scripts.e102g_gluemap_clouds import (
    ColmapImage,
    cloud_metrics_cm,
    extract_track_rgb,
    pose_metrics,
    qvec2rotmat,
    read_colmap_binary,
    render_sparse,
)
from src.analysis.filters import keep_top, ranks
from src.evaluation.labeled import ground_truth_cloud, umeyama
from src.geometry import Geometry
from src.loaders.ground_truth import GroundTruth
from src.loaders.views import Views
from src.refinement.multiview import points_from_rays, scene_from_geometry

MVS_REPO = Path("data/third_party/mvsformerpp/src")
DEFAULT_CKPT = Path("data/third_party/mvsformerpp/checkpoints/tnt_ckpt.pth")
DEFAULT_IMAGES = Path("runs/e102g/ai_006_007_cam_00/images")
DEFAULT_COLMAP = Path("runs/e102g/ai_006_007_cam_00/gluemap_out/gluemap_aba")
DEFAULT_MVSNET = Path("runs/e102g/ai_006_007_cam_00/mvsnet")
DEFAULT_OUT = Path("runs/e102g/ai_006_007_cam_00/mvsformer_out")
OUT_FIG = Path("experiments/figures/e102g_bedroom_with_mvsformer.jpg")


def prepare_mvsnet(
    images_dir: Path, colmap_dir: Path, mvsnet_root: Path, scene: str
) -> Path:
    """Convert GLUEMAP COLMAP binary output into MVSFormer++ `mydataset` layout."""
    assert images_dir.is_dir(), f"missing images dir: {images_dir}"
    assert (colmap_dir / "cameras.bin").exists(), f"missing cameras.bin: {colmap_dir}"
    scan_dir = mvsnet_root / scene
    images_col = scan_dir / "images_col"
    sparse_dir = scan_dir / "sparse"
    images_col.mkdir(parents=True, exist_ok=True)
    sparse_dir.mkdir(parents=True, exist_ok=True)

    for png in sorted(images_dir.glob("*.png")):
        shutil.copy2(png, images_col / png.name)
    for bin_name in ("cameras.bin", "images.bin", "points3D.bin"):
        shutil.copy2(colmap_dir / bin_name, sparse_dir / bin_name)

    # colmap2mvsnet.py uses removed np.asscalar; provide a runtime shim without touching upstream
    if not hasattr(np, "asscalar"):
        np.asscalar = lambda arr: arr.item()  # type: ignore[attr-defined]
    old_argv = sys.argv
    try:
        sys.argv = [
            str(MVS_REPO / "colmap2mvsnet.py"),
            "--dense_folder",
            str(scan_dir),
            "--max_d",
            "192",
            "--convert_format",
        ]
        runpy.run_path(str(MVS_REPO / "colmap2mvsnet.py"), run_name="__main__")
    finally:
        sys.argv = old_argv

    (mvsnet_root / "scenes.txt").write_text(f"{scene}\n")
    assert (scan_dir / "pair.txt").exists()
    assert len(list((scan_dir / "cams").glob("*_cam.txt"))) > 0
    assert len(list((scan_dir / "images").glob("*.jpg"))) > 0
    return scan_dir


def run_mvsformer(
    mvsnet_root: Path,
    out_dir: Path,
    ckpt: Path,
    py_exe: Path,
    max_h: int,
    max_w: int,
) -> Path:
    """Run MVSFormer++ test.py on the staged MVSNet scene and return the output PLY path."""
    assert ckpt.exists(), (
        f"missing MVSFormer++ checkpoint at {ckpt}; download from OneDrive "
        "(https://1drv.ms/f/s!AnZvbwfkzTydkk0TEvkA7M8cRY92?e=ZjncP5)"
    )
    assert max_h % 64 == 0, "MVSFormer++ requires max_h divisible by 64"
    assert max_w % 64 == 0, "MVSFormer++ requires max_w divisible by 64"
    out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(MVS_REPO.resolve())
    cmd = [
        str(py_exe),
        str(MVS_REPO / "test.py"),
        "--dataset",
        "mydataset",
        "--batch_size",
        "1",
        "--testpath",
        str(mvsnet_root.resolve()),
        "--testlist",
        str((mvsnet_root / "scenes.txt").resolve()),
        "--resume",
        str(ckpt.resolve()),
        "--outdir",
        str(out_dir.resolve()),
        "--interval_scale",
        "1.06",
        "--num_view",
        "10",
        "--numdepth",
        "192",
        "--max_h",
        str(max_h),
        "--max_w",
        str(max_w),
        "--filter_method",
        "dpcd",
        "--conf",
        "0.5",
    ]
    subprocess.run(cmd, env=env, check=True)  # noqa: S603  # fixed local CLI invocation
    ply = out_dir.with_name(f"{out_dir.name}_{max_w}x{max_h}") / f"{BEDROOM}.ply"
    assert ply.exists(), f"expected PLY output not found at {ply}"
    return ply


def score_and_render(ply_path: Path, colmap_dir: Path, cfg_path: Path) -> None:
    """Align MVSFormer++ dense PLY via GLUEMAP camera-centre Sim(3) and render comparison."""
    raw = yaml.safe_load(cfg_path.read_text())
    folder = Path(raw["root"]) / BEDROOM
    views_name, backbone = raw["views"], raw["backbone"]
    views = Views.load(folder / f"{views_name}.npz")
    gt = GroundTruth.load(folder / f"gt_{views_name}.npz")
    truth = ground_truth_cloud(
        gt.depth, gt.instance_ids, gt.classes, views.intrinsics, views.cam_to_world
    )
    scene = scene_from_geometry(Geometry.load(folder / f"{backbone}_{views_name}.npz"))
    rays = scene.rays.double().numpy()
    deja = points_from_rays(scene.depth.double(), scene.rays.double()).numpy()
    conf_ranks = ranks(scene.conf.double().numpy())
    valid = truth.pixels
    assert valid is not None
    rgb = views.images[valid] / 255.0

    pred_valid = deja[valid]
    centre, rot = virtual_camera(pred_valid, rays)
    sc, r, t = umeyama(pred_valid, truth.points)
    camera = (sc * r @ centre + t, rot @ r.T)

    model = read_colmap_binary(colmap_dir)
    reg_pairs: list[tuple[int, ColmapImage]] = sorted(
        ((int(Path(img.name).stem), img) for img in model.images.values()),
        key=lambda pair: pair[0],
    )
    reg_idx = np.array([p[0] for p in reg_pairs], dtype=np.int64)
    gm_c2w = np.broadcast_to(np.eye(4), (len(reg_pairs), 4, 4)).copy()
    for k, (_, img) in enumerate(reg_pairs):
        r_w2c = qvec2rotmat(img.qvec)
        gm_c2w[k, :3, :3] = r_w2c.T
        gm_c2w[k, :3, 3] = -r_w2c.T @ img.tvec
    _, _, _, (gm_s, gm_r, gm_t) = pose_metrics(
        gm_c2w, views.cam_to_world[reg_idx].astype(np.float64)
    )

    pcd = o3d.io.read_point_cloud(str(ply_path))
    mvs_xyz = np.asarray(pcd.points, dtype=np.float64)
    mvs_rgb = np.asarray(pcd.colors, dtype=np.float64)
    mvs_xyz_gt = gm_s * mvs_xyz @ gm_r.T + gm_t
    mvs_metrics = cloud_metrics_cm(mvs_xyz_gt, truth)
    gm_xyz_gt = gm_s * model.xyz @ gm_r.T + gm_t
    gm_metrics = cloud_metrics_cm(gm_xyz_gt, truth)

    panels = [
        (
            "Ground truth",
            CHARCOAL,
            "Hypersim, 20 views",
            render(truth.points, rgb, camera, CLOUD_PX),
        ),
    ]
    for title, color, kept in (
        ("Déjà View (100%)", MID, np.ones(valid.shape, bool)),
        ("Déjà View (conf top 50%)", DARK, keep_top(conf_ranks, 0.5)),
    ):
        s_q, aligned_q, kept_rows = cut_scores(truth, deja, kept)
        sub = f"{s_q['chamfer_cm']:.2f} cm (acc {s_q['accuracy_cm']:.2f}, comp {s_q['completeness_cm']:.2f})"
        panels.append(
            (title, color, sub, render(aligned_q, rgb[kept_rows], camera, CLOUD_PX))
        )
    panels.append(
        (
            "GLUEMAP (sparse SfM)",
            BLUE,
            f"{gm_metrics['chamfer_cm']:.2f} cm ({len(gm_xyz_gt):,} pts)",
            render_sparse(
                gm_xyz_gt,
                extract_track_rgb(model, views.images),
                camera,
                CLOUD_PX,
                radius=1,
            ),
        )
    )
    panels.append(
        (
            "MVSFormer++ (DPCD)",
            BLUE,
            f"{mvs_metrics['chamfer_cm']:.2f} cm (acc {mvs_metrics['accuracy_cm']:.2f}, comp {mvs_metrics['completeness_cm']:.2f})",
            render(mvs_xyz_gt, mvs_rgb, camera, CLOUD_PX),
        )
    )
    print(f"MVSFormer++ ({len(mvs_xyz_gt):,} pts): {mvs_metrics}")
    cloud_grid(
        panels,
        OUT_FIG,
        f"Bedroom {BEDROOM}: GT, Déjà View (100% / conf top 50%), GLUEMAP sparse, MVSFormer++ (DPCD).",
        iw=2.55,
    )


def main() -> None:
    """Prepare MVSNet data from GLUEMAP and optionally run + score MVSFormer++."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cfg", type=Path, default=Path("configs/eval_hypersim.yaml"))
    parser.add_argument("--images", type=Path, default=DEFAULT_IMAGES)
    parser.add_argument("--colmap", type=Path, default=DEFAULT_COLMAP)
    parser.add_argument("--mvsnet", type=Path, default=DEFAULT_MVSNET)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--max-h", type=int, default=384)
    parser.add_argument("--max-w", type=int, default=512)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()

    scan_dir = prepare_mvsnet(args.images, args.colmap, args.mvsnet, BEDROOM)
    print(f"staged MVSNet scene at {scan_dir}")
    if args.prepare_only:
        return
    ply_path = run_mvsformer(
        args.mvsnet, args.outdir, args.ckpt, args.python, args.max_h, args.max_w
    )
    score_and_render(ply_path, args.colmap, args.cfg)


if __name__ == "__main__":
    main()
