"""E102t: Zero-extra-model silhouette edge snapping on top of e102s_a004 (dev)."""

import contextlib
import io
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from matplotlib.colors import TwoSlopeNorm
from torch import Tensor

from experiments.scripts.e102r_diagnostics import BEDROOM, open_run, save_figure
from src.analysis.render import headlight, splat
from src.analysis.scene_eval import SceneInputs, load_inputs
from src.analysis.scene_figures import (
    DIVERGING,
    ground_truth_points,
    render_cameras,
    unit_normals,
)
from src.evaluation.labeled import (
    LabeledCloud,
    nearest_distances,
    surface_scores,
    umeyama,
)
from src.refinement.cameras import Cameras, lift, normalized
from src.refinement.photo_ba import PhotoBAConfig
from src.refinement.photo_ba import snap_edges as depthpro_snap_edges

RUN_S_DV = "runs/e102s_dev-20261208-184941"
RUN_S_LM = "runs/e102s_loopmap_dev-20261208-190053"
REPORT_PATH = Path("runs/e102t_depthpro_dev.txt")


@torch.no_grad()
def score_mv_candidates(
    cams: Cameras,
    depth: Tensor,
    img_chw: Tensor,
    v: int,
    pix_flat: Tensor,
    cand_d: Tensor,
) -> Tensor:
    """Score candidate depths `cand_d` (N,) at pixels `pix_flat` of view `v` across all j != v."""
    views, height, width = depth.shape
    device = depth.device
    other = [j for j in range(views) if j != v]
    k_v = cams.k[v]
    fx_v, fy_v, cx_v, cy_v = k_v[0, 0], k_v[1, 1], k_v[0, 2], k_v[1, 2]

    u = (pix_flat % width).float()
    vv = (pix_flat // width).float()
    rays = torch.stack(((u - cx_v) / fx_v, (vv - cy_v) / fy_v, torch.ones_like(u)), -1)
    p_cam = rays * cand_d[:, None]
    r_v, t_v = cams.world_to_cam[v, :3, :3], cams.world_to_cam[v, :3, 3]
    world = (p_cam - t_v) @ r_v  # world = (p_cam - t_v) @ R_v

    idx_o = torch.tensor(other, dtype=torch.int64, device=device)
    r_o = cams.world_to_cam[idx_o, :3, :3]  # (O, 3, 3)
    t_o = cams.world_to_cam[idx_o, :3, 3]  # (O, 3)
    k_o = cams.k[idx_o]

    p_o = torch.einsum("oab,nb->ona", r_o, world) + t_o[:, None, :]
    z_o = p_o[..., 2]
    front = z_o > 0.05
    safe_z = z_o.clamp_min(0.05)
    px = k_o[:, 0:1, 0] * (p_o[..., 0] / safe_z) + k_o[:, 0:1, 2]
    py = k_o[:, 1:2, 1] * (p_o[..., 1] / safe_z) + k_o[:, 1:2, 2]
    grid = normalized(torch.stack((px, py), -1), height, width)  # (O, N, 2)
    in_b = front & (grid.abs() <= 1.0).all(-1)

    d_o = F.grid_sample(
        depth[idx_o, None],
        grid[:, None],
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )[:, 0, 0]  # (O, N)
    i_o = F.grid_sample(
        img_chw[idx_o],
        grid[:, None],
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )[:, :, 0].permute(0, 2, 1)  # (O, N, 3)
    i_v = img_chw[v].flatten(1)[:, pix_flat].T[None]  # (1, N, 3)

    gap = (safe_z.log() - d_o.clamp_min(1e-3).log()).abs()
    agree = (gap < 0.03) & in_b
    viol = ((d_o.clamp_min(1e-3).log() - safe_z.log()) > 0.05) & in_b
    photo = torch.exp(-((i_o - i_v) ** 2).sum(-1) / (2.0 * 0.08 * 0.08))
    return (agree.float() * (1.0 + photo) - 0.5 * viol.float()).sum(0)


@torch.no_grad()
def snap_edges(
    depth: Tensor,
    images_u8: np.ndarray,
    cams: Cameras,
    *,
    tau_ramp: float,
    mode: str,
    radius: int = 5,
) -> tuple[Tensor, Tensor]:
    """Snap ramp pixels to clean FG/BG inverse-depth surface; returns (new_depth, snapped_mask)."""
    views, height, width = depth.shape
    device = depth.device
    img_chw = torch.from_numpy(images_u8).to(device).permute(0, 3, 1, 2).float() / 255.0
    d_log = depth.log()
    rng = F.max_pool2d(d_log[:, None], 3, 1, 1)[:, 0] - (
        -F.max_pool2d(-d_log[:, None], 3, 1, 1)[:, 0]
    )
    ramp = rng > tau_ramp
    clean = rng <= 0.02

    ksize = 2 * radius + 1
    offs = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
    gy, gx = torch.meshgrid(offs, offs, indexing="ij")
    sp2 = (gy * gy + gx * gx).reshape(-1, 1)

    out = depth.clone()
    snapped_mask = torch.zeros_like(ramp)
    for v in range(views):
        pix = torch.nonzero(ramp[v].flatten(), as_tuple=True)[0]
        if len(pix) == 0:
            continue
        p_d = F.unfold(d_log[v : v + 1, None], ksize, padding=radius)[0][:, pix]
        p_cl = (
            F.unfold(clean[v : v + 1, None].float(), ksize, padding=radius)[0][:, pix]
            > 0.5
        )
        p_img = F.unfold(img_chw[v : v + 1], ksize, padding=radius)[0].reshape(
            3, -1, height * width
        )[:, :, pix]
        c_img = img_chw[v].flatten(1)[:, pix][:, None, :]  # (3, 1, N)

        min_d = torch.where(p_cl, p_d, torch.inf).min(0).values
        max_d = torch.where(p_cl, p_d, -torch.inf).max(0).values
        valid = (
            (p_cl.sum(0) >= 2)
            & torch.isfinite(min_d)
            & torch.isfinite(max_d)
            & ((max_d - min_d) > tau_ramp)
        )
        if not valid.any():
            continue
        pix = pix[valid]
        p_d, p_cl, p_img, c_img = (
            p_d[:, valid],
            p_cl[:, valid],
            p_img[:, :, valid],
            c_img[:, :, valid],
        )
        mid = 0.5 * (min_d[valid] + max_d[valid])
        near_m = p_cl & (p_d <= mid[None])
        far_m = p_cl & (p_d > mid[None])

        col2 = ((c_img - p_img) ** 2).sum(0)
        w = torch.exp(-col2 / (2.0 * 0.05 * 0.05) - sp2 / (2.0 * 3.0 * 3.0))
        w_near = w * near_m.float()
        w_far = w * far_m.float()
        ok = (w_near.sum(0) > 1e-12) & (w_far.sum(0) > 1e-12)
        if not ok.any():
            continue
        pix = pix[ok]
        p_d, w_near, w_far = p_d[:, ok], w_near[:, ok], w_far[:, ok]

        inv_d = torch.exp(-p_d)
        d_near = 1.0 / ((w_near * inv_d).sum(0) / w_near.sum(0)).clamp_min(1e-6)
        d_far = 1.0 / ((w_far * inv_d).sum(0) / w_far.sum(0)).clamp_min(1e-6)
        s_rgb_near = w_near.max(0).values
        s_rgb_far = w_far.max(0).values

        d_0 = depth[v].flatten()[pix]
        if mode == "rgb":
            choose_near = s_rgb_near >= s_rgb_far
            chosen = torch.where(choose_near, d_near, d_far)
        else:
            sc0 = score_mv_candidates(cams, depth, img_chw, v, pix, d_0)
            sc_n = score_mv_candidates(cams, depth, img_chw, v, pix, d_near)
            sc_f = score_mv_candidates(cams, depth, img_chw, v, pix, d_far)
            if mode == "mv":
                cand = torch.where(sc_n >= sc_f, d_near, d_far)
                sc_best = torch.maximum(sc_n, sc_f)
                chosen = torch.where(sc_best > sc0, cand, d_0)
            else:
                j_n = torch.log(s_rgb_near + 1e-6) + 2.0 * sc_n
                j_f = torch.log(s_rgb_far + 1e-6) + 2.0 * sc_f
                cand = torch.where(j_n >= j_f, d_near, d_far)
                sc_best = torch.maximum(sc_n, sc_f)
                chosen = torch.where(sc0 > sc_best + 0.5, d_0, cand)

        moved = (chosen - d_0).abs() > 1e-5
        out[v].reshape(-1)[pix[moved]] = chosen[moved]
        snapped_mask[v].reshape(-1)[pix[moved]] = True

    return out, snapped_mask


def eval_depth(
    depth: Tensor, cams: Cameras, truth: LabeledCloud
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Evaluate aligned surface metrics matching `scene_eval`."""
    world = lift(depth, cams).double().cpu().numpy()
    scale, rot, trans = umeyama(world[truth.pixels], truth.points)
    pts = scale * (world @ rot.T) + trans
    acc = nearest_distances(truth.points, pts[truth.pixels])
    comp = nearest_distances(pts[truth.pixels], truth.points)
    scores = surface_scores(acc, comp)
    scores["med_cm"] = 100.0 * float(np.median(acc))
    scores["gt10_pct"] = 100.0 * float((100.0 * acc > 10.0).mean())
    err_map = np.full(depth.shape, np.nan, dtype=np.float32)
    err_map[truth.pixels] = (100.0 * acc).astype(np.float32)
    c_al = scale * (cams.rotation_centre()[1].double().cpu().numpy() @ rot.T) + trans
    return scores, pts, c_al


@torch.no_grad()
def plot_bedroom_snap(
    inputs: SceneInputs,
    cams: Cameras,
    depth_before: Tensor,
    depth_after: Tensor,
    snapped_mask: Tensor,
    best_name: str,
    device: torch.device,
) -> None:
    """Render 3x4 bedroom pulled-back 3D splats before vs after edge snapping."""
    sc_b, pts_b, cen_b = eval_depth(depth_before, cams, inputs.truth)
    sc_a, pts_a, cen_a = eval_depth(depth_after, cams, inputs.truth)
    truth_pts = ground_truth_points(inputs)
    clouds = [
        (
            "Ground Truth",
            truth_pts,
            inputs.gt.depth > 0,
            inputs.views.cam_to_world[:, :3, 3],
        ),
        (
            f"e102s_a004 ({sc_b['chamfer_cm']:.2f} cm)",
            pts_b,
            np.isfinite(pts_b).all(-1),
            cen_b,
        ),
        (
            f"{best_name} ({sc_a['chamfer_cm']:.2f} cm)",
            pts_a,
            np.isfinite(pts_a).all(-1),
            cen_a,
        ),
    ]
    rcams = render_cameras(inputs, (18, 0))
    rows_spec = [
        ("view 0, pulled back", "colors"),
        ("view 0, pulled back", "shaded"),
        ("view 18, pulled back", "shaded"),
    ]
    focal = inputs.views.intrinsics[:, None, None, 0, 0]

    fig, axes = plt.subplots(3, 4, figsize=(19.5, 11.5), layout="constrained")
    for col_i, (title, p, valid, cen) in enumerate(clouds):
        radii = 0.5 * np.linalg.norm(p - cen[:, None, None, :], axis=-1) / focal
        norms = unit_normals(p)

        def tg(a: np.ndarray, m: np.ndarray) -> Tensor:
            return torch.from_numpy(np.ascontiguousarray(a[m])).float().to(device)

        for row_i, (vkey, mode) in enumerate(rows_spec):
            cam, eye = rcams[vkey]
            xyz = tg(p, valid)
            col = (
                tg(inputs.views.images / 255.0, valid)
                if mode == "colors"
                else headlight(tg(norms, valid), xyz, eye)
            )
            img = splat(xyz, col, tg(radii, valid), cam)
            axes[row_i, col_i].imshow(img)
            axes[row_i, col_i].set_title(f"{title}\n{vkey} ({mode})", fontsize=8.5)

    # Column 3 diagnostics on view 0
    rgb0 = inputs.views.images[0].astype(np.float32) / 255.0
    m0 = snapped_mask[0].cpu().numpy()
    overlay = rgb0.copy()
    overlay[m0] = np.array([1.0, 0.85, 0.0], dtype=np.float32)
    axes[0, 3].imshow(overlay)
    axes[0, 3].set_title(f"v0 snapped pixels ({100.0 * m0.mean():.2f}%)", fontsize=8.5)

    d_diff = 100.0 * (depth_after[0].log() - depth_before[0].log()).cpu().numpy()
    im_d = axes[1, 3].imshow(d_diff, cmap=DIVERGING, norm=TwoSlopeNorm(0, -10, 10))
    axes[1, 3].set_title("v0 log-depth snap - before (%)", fontsize=8.5)
    fig.colorbar(im_d, ax=axes[1, 3], location="bottom", shrink=0.9)

    from scipy.spatial import cKDTree  # noqa: PLC0415

    tree = cKDTree(inputs.truth.points)
    eb = 100.0 * tree.query(pts_b[0].reshape(-1, 3), workers=-1)[0].reshape(
        pts_b.shape[1:3]
    )
    ea = 100.0 * tree.query(pts_a[0].reshape(-1, 3), workers=-1)[0].reshape(
        pts_a.shape[1:3]
    )
    im_ed = axes[2, 3].imshow(ea - eb, cmap=DIVERGING, norm=TwoSlopeNorm(0, -10, 10))
    axes[2, 3].set_title("v0 error diff (cm; blue: fixed)", fontsize=8.5)
    fig.colorbar(im_ed, ax=axes[2, 3], location="bottom", shrink=0.9)

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(
        "E102t DepthPro-Guided Edge Snapping on Bedroom (ai_006_007)",
        fontsize=12.5,
        fontweight="bold",
    )
    save_figure(fig, "e102t_bedroom_depthpro_snap.png")


def run_depthpro_scaled(
    d0: Tensor, prior: Tensor, conf: Tensor, cfg: PhotoBAConfig
) -> tuple[Tensor, Tensor]:
    """Run scale-invariant `photo_ba.snap_edges` around median depth 1.5."""
    scale = 1.5 / d0.median().clamp_min(1e-3)
    d_out = depthpro_snap_edges(d0 * scale, prior, conf, cfg) / scale
    mask = (d_out - d0).abs() > 1e-5
    return d_out, mask


def main() -> None:
    """Benchmark e102s_a004 vs snap_rgb_04 vs DepthPro-guided snap on DV dev & LoopMap dev."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    photo_cfg = PhotoBAConfig()
    buf = io.StringIO()
    orig = sys.stdout

    class _Tee:
        def write(self, s: str) -> int:
            orig.write(s)
            orig.flush()
            return buf.write(s)

        def flush(self) -> None:
            orig.flush()

    bed_payload: dict[str, Any] = {}
    with contextlib.redirect_stdout(_Tee()):
        for label, run_dir in [("DV dev", RUN_S_DV), ("LoopMap dev", RUN_S_LM)]:
            run, arrays = open_run(run_dir)
            scenes = list(run["splits"]["dev"]["scenes"].keys())
            idx = [v["name"] for v in run["config"]["variants"]].index("e102s_a004")
            vnames = ["e102s_a004", "snap_rgb_04", "depthpro_noconf"]
            if label == "DV dev":
                vnames.append("depthpro_conf")
            rows: dict[str, list[dict[str, float]]] = {vn: [] for vn in vnames}

            for s in scenes:
                inp = load_inputs(run["config"], s, device)
                rec = run["splits"]["dev"]["scenes"][s]["variants"]["e102s_a004"]
                log = rec["log"]
                d0 = torch.from_numpy(arrays[f"{s}/{idx}"]).to(device).float()
                rot = (
                    torch.tensor(log["rotation"], device=device, dtype=torch.float32)
                    if "rotation" in log
                    else inp.scene.rotation.to(device)
                )
                cen = (
                    torch.tensor(log["center"], device=device, dtype=torch.float32)
                    if "center" in log
                    else inp.scene.center.to(device)
                )
                k = (
                    torch.tensor(log["k"], device=device, dtype=torch.float32)
                    if "k" in log
                    else inp.scene.k.to(device)
                )
                cams = Cameras.from_centres(k, rot, cen)
                prior_path = (
                    Path(run["config"]["root"])
                    / s
                    / f"depthpro_{run['config']['views']}.npz"
                )
                assert prior_path.is_file(), f"Missing cached DepthPro: {prior_path}"
                prior = (
                    torch.from_numpy(np.load(prior_path)["depth"].astype(np.float32))
                    .to(device)
                    .clamp_min(1e-3)
                )

                sc0, _, _ = eval_depth(d0, cams, inp.truth)
                sc0["snap_pct"] = 0.0
                sc0["t_s"] = 0.0
                rows["e102s_a004"].append(sc0)

                candidates = [
                    (
                        "snap_rgb_04",
                        lambda: snap_edges(
                            d0, inp.views.images, cams, tau_ramp=0.04, mode="rgb"
                        ),
                    ),
                    (
                        "depthpro_noconf",
                        lambda: run_depthpro_scaled(
                            d0, prior, torch.full_like(d0, 100.0), photo_cfg
                        ),
                    ),
                ]
                if label == "DV dev":
                    candidates.append(
                        (
                            "depthpro_conf",
                            lambda: run_depthpro_scaled(
                                d0, prior, inp.scene.conf.to(device), photo_cfg
                            ),
                        )
                    )

                for vn, fn in candidates:
                    t0 = time.perf_counter()
                    d_out, mask = fn()
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    dt = time.perf_counter() - t0
                    sc, _, _ = eval_depth(d_out, cams, inp.truth)
                    sc["snap_pct"] = 100.0 * float(mask.float().mean())
                    sc["t_s"] = dt
                    rows[vn].append(sc)
                    if label == "DV dev" and s == BEDROOM and vn == "depthpro_noconf":
                        bed_payload = {
                            "inp": inp,
                            "cams": cams,
                            "d0": d0,
                            "d_out": d_out,
                            "mask": mask,
                        }

            print(f"\n=== E102t DepthPro vs RGB Snap — {label} (3 scenes) ===")
            print(
                f"{'variant':16s} | {'acc':>5s} {'comp':>5s} {'Cham':>5s} | "
                f"{'med':>5s} {'>10%':>5s} | {'snap%':>5s} {'t_s':>5s} | scenes (010/006/044)"
            )
            for name in vnames:
                lst = rows[name]
                acc = np.mean([r["accuracy_cm"] for r in lst])
                comp = np.mean([r["completeness_cm"] for r in lst])
                cham = np.mean([r["chamfer_cm"] for r in lst])
                med = np.mean([r["med_cm"] for r in lst])
                gt10 = np.mean([r["gt10_pct"] for r in lst])
                sp = np.mean([r["snap_pct"] for r in lst])
                ts = np.mean([r["t_s"] for r in lst])
                sc_str = "/".join(f"{r['chamfer_cm']:5.3f}" for r in lst)
                print(
                    f"{name:16s} | {acc:5.2f} {comp:5.2f} {cham:5.3f} | "
                    f"{med:5.2f} {gt10:5.2f} | {sp:5.2f} {ts:5.2f} | {sc_str}"
                )

            if label == "DV dev":
                plot_bedroom_snap(
                    bed_payload["inp"],
                    bed_payload["cams"],
                    bed_payload["d0"],
                    bed_payload["d_out"],
                    bed_payload["mask"],
                    "depthpro_noconf",
                    device,
                )

    REPORT_PATH.write_text(buf.getvalue())
    print(f"Saved report to {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()
