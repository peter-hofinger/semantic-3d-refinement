"""E102an: the object list a VLM reads, built from our output and scored against the true list.

`uv run python -m experiments.scripts.e102an_object_list`
"""

import json
from pathlib import Path

import numpy as np
import torch

from experiments.scripts.e102af_selfcal import shared
from experiments.scripts.e102af_train import rig_of
from experiments.scripts.e102ah_combinations import solved
from experiments.scripts.e102ai_vlm_limits import STEM
from experiments.scripts.e102al_match_links import STUFF, filled
from src.analysis.filters import pixel_footprint
from src.evaluation.labeled import umeyama
from src.evaluation.reader import answers, objects
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.refinement.cameras import Cameras as RepoCameras
from src.refinement.cameras import lift
from src.segmentation.associate import absorb_parts, gt_geometry, merge_touching
from src.segmentation.base import Segmentation
from src.segmentation.linked import working_associator

from resdba.edge_snap import log_range, snap_edges  # isort: skip
from resdba.matches import Matches  # isort: skip

log: dict = {}
for path in sorted(
    Path("data/processed").glob(f"hypersim*/*_cam_*/sam3image-nyu40-t0.3_{STEM}.npz")
):
    folder = path.parent
    store = Path(f"runs/e102af_final/{folder.name}_dejaview_k16.pt")
    if not store.is_file() or not (folder / f"depthpro_{STEM}.npz").is_file():
        continue
    views, gt = (
        Views.load(folder / f"{STEM}.npz"),
        GroundTruth.load(folder / f"gt_{STEM}.npz"),
    )
    dv = Geometry.load(folder / f"dejaview_k16_{STEM}.npz")
    ok = gt.depth > 0
    real = gt_geometry(views, gt).world_points().astype(np.float64)
    raw = dv.world_points().astype(np.float64)
    s, r, t = umeyama(raw[ok], real[ok])
    clouds = {"Déjà View": s * raw @ r.T + t}
    stored = torch.load(store)
    m = Matches(**{f: x.cuda() for f, x in stored.items()})
    depth, rig = rig_of(dv)
    images = torch.from_numpy(views.images).cuda().float() / 255
    prior = (
        torch.from_numpy(
            np.load(folder / f"depthpro_{STEM}.npz")["depth"].astype(np.float32)
        )
        .cuda()
        .clamp_min(1e-3)
    )
    with torch.no_grad():
        cams, d = solved(images, shared(rig), depth.float(), m, "strong", smooth=True)
        d = snap_edges(d, prior, radius=7, tau=0.05)
        p = (
            lift(d.float(), RepoCameras(cams.k.float(), cams.world_to_cam.float()))
            .double()
            .cpu()
            .numpy()
        )
    s, r, t = umeyama(p[ok], real[ok])
    clouds["ResDBA"] = s * p @ r.T + t
    flat = {
        "all pixels": np.ones_like(ok),
        "no depth jumps": (log_range(torch.from_numpy(dv.depth).log()) <= 0.05).numpy(),
    }
    linked = working_associator().associate(Segmentation.load(path), dv)
    side = 4 * pixel_footprint(dv.depth, dv.intrinsics)
    merged = absorb_parts(
        merge_touching(linked, dv, side, 0.3),
        dv,
        side,
        (0.5, 0.1),
        set(linked.classes.values()) - STUFF,
    )
    labels = {
        "merged": merged,
        "merged + matches": filled(merged, {k: x.numpy() for k, x in stored.items()}),
        "true": Segmentation(gt.instance_ids, gt.classes),
    }
    truth = objects(gt.instance_ids, gt.classes, real, ok)
    row = {}
    for g, cloud in clouds.items():
        for cut, keep in flat.items():
            for name, seg in labels.items():
                row[f"{g}, {name} labels, {cut}"] = answers(
                    truth, objects(seg.instance_ids, seg.classes, cloud, ok & keep)
                )
    log[f"{folder.parent.name}/{folder.name}"] = row
    print(
        folder.name,
        {
            k: round(float(np.mean([x for q in v.values() for x in q])), 2)
            for k, v in row.items()
            if "no depth" in k
        },
        flush=True,
    )
    Path("runs/e102an_object_list.json").write_text(json.dumps(log, indent=1))
    del m
for name in log[next(iter(log))]:
    rows = [r[name] for r in log.values()]
    q = {
        k: round(100 * float(np.mean([np.mean(r[k]) for r in rows if r[k]])), 1)
        for k in ("count", "size", "distance")
    }
    print(f"list {name:60s} {q} mean {np.mean(list(q.values())):.1f}", flush=True)
