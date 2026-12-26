# Data

How the two datasets are prepared, their splits and what to know about them. Moved here from
the [README](../README.md); run the commands from the repository's root.

## ScanNet++

Scenes, assets and preprocessing settings live in `configs/scannetpp.yaml`.

```bash
cp .env.example .env        # add your ScanNet++ token
uv run scannetpp-download   # fetch scenes into data/scannetpp (official layout)
uv run scannetpp-prepare    # subsample + resize -> data/processed/scannetpp/<scene>/views_*.npz
```

Each `.npz` holds `images` (N, H, W, 3), `intrinsics` (N, 3, 3) and `cam_to_world` (N, 4, 4,
OpenCV camera, same world frame as the laser-scan mesh). Load it with
`src.loaders.Views.load(path)`.

Our ScanNet++ scenes come from its `nvs_sem_val` split (`configs/scannetpp.yaml`). Déjà
View's training mix holds both our evaluation datasets and two other indoor ones: per epoch,
ScanNet 6.23 %, ScanNet++ 3.96 %, Replica 0.95 % and Hypersim 0.69 % of its training images
(its Tab. 7, 29 datasets). For its own ScanNet++ benchmark the paper enforces "a clean
scene-level split between the training and evaluation data" (Sec. 4.1), but it names neither
those scenes nor the official split it trained on, and the same holds for Hypersim. Whether
our `nvs_sem_val` scenes were among its training scenes is therefore unknown: treat every
ScanNet++ and Hypersim number here as possibly in-distribution for Déjà View, which favours
it and, through it, every refiner built on it.

## Hypersim

Scenes and settings live in `configs/hypersim.yaml`, split into four sets of one camera
trajectory per scene, none filtered by hand: **dev** (3 val scenes; choices are made
here), **val** (the other 11 val scenes with a centred camera; checks that a choice holds),
**test** (all 26 test scenes with a centred camera; reported numbers only) and **stress**
(3 tilt-shift val scenes, see below). The loaders check each set against Hypersim's
official v1 split, so no scene used for choices or reports is from its training split.

```bash
uv run hypersim-download --splits dev   # metadata CSVs + only the needed files (~45 MB per trajectory)
uv run hypersim-prepare --splits dev    # -> data/processed/hypersim/<scene>_<cam>/views_*.npz + gt_views_*.npz
```

The download reads Apple's per-scene ZIPs with HTTP range requests, so it fetches only
the tone-mapped images, depth, NYU40 class, instance and render-entity maps of the
trajectory's public frames. `prepare` writes `Views` (same format as ScanNet++, OpenCV
cameras in meters) and `GroundTruth` (instance ids, z-depth, classes) straight from
Hypersim's per-pixel maps, so `eval-instances` works unchanged. Notes:
- Most Hypersim cameras are tilt-shift: `M_cam_from_uv` is split into a pinhole K
  (off-centre principal point) and a camera rotation; the few with skew are rejected.
- One stored camera orientation is 10 × a rotation (ai_031_004, keyframe 0): the loader
  divides a uniform scale out and rejects any other non-rotation (E34 in `experiments/LOG.md`).
- Déjà View always predicts a centred principal point, so use plain-camera scenes with it
  (14 of the 46 validation scenes). On tilt-shift scenes its point maps degrade with the
  offset: Rel. L2 0.010-0.026 on the three plain scenes vs 0.031-0.116 on the three
  tilt-shift ones (E30 in `experiments/LOG.md`).
- Walls, floors and ceilings have no instance ids in Hypersim; each such class becomes
  one instance (`STUFF_BASE + NYU40 id`). Pixels without a label stay unlabeled.
- Class names are NYU40 (many small objects are `otherprop`).
- Ground-truth depth of a mirror is the mirror surface; Déjà View partly predicts the
  reflected room there.
- 0.69 % of Déjà View's training data is Hypersim and its scene split is not published,
  so results on Hypersim may be slightly optimistic (full mix under
  [ScanNet++](#scannet)).
