# semantic-3d-refinement

**About 20 photos of a room, no camera poses, in; a 3D point cloud in which every point knows
its class ("floor") and its object ("chair 3"), out.**

Networks such as PanSt3R v2 predict points and labels together. We decouple them: any model
that gives depth and poses reconstructs the room, SAM 3 segments the photos, and one convex
energy over the visible surface lets all photos vote on every point. The geometry can be
refined first by ResDBA, our bundle adjustment. Nothing is trained, except an optional
linear probe that names objects.

![A classroom from 20 photos. Rows: Déjà View with SAM 3's masks painted on, ours, ours filtered, the laser scan. Columns: the points, their distance to the truth, the classes. Look at the tables: a brown cloud before, separate tables and chairs after filtering](experiments/figures/e150a_scannetpp.webp)

*The ScanNet++ val room where our pipeline gains the most, picked by its scores before any picture was
drawn; a median room is [here](docs/surface_labels.md#results). The filter clears the view and costs label scores, since a
dropped pixel counts as unlabelled. Our presentation room: [bedroom](experiments/figures/e150a_bedroom.webp).*

## Results

Both val splits, 20 photos a room, means over rooms. Geometry and labels in a row belong to
the same points, aligned to the truth by one Sim(3) and scored by the same code.

| | Chamfer (cm) | F@2cm (%) | AUC@3 | mIoU | PQ | PQ things | s |
|---|---|---|---|---|---|---|---|
| **ScanNet++, 20 rooms**, PanSt3R v2's training domain | | | | | | | |
| PanSt3R v2 | 5.40\* | 56.3 | 0.490 | **0.383** | 0.374 | 0.307 | **13** |
| SAM 3 masks painted onto Déjà View | 1.94 | 69.7 | 0.825 | 0.283 | 0.286 | 0.232 | 63 |
| **Ours**, Déjà View | 1.94 | 69.7 | 0.825 | 0.307 | 0.337 | 0.273 | 27 |
| **Ours**, Déjà View + ResDBA | 1.71 | 76.6 | 0.950 | 0.310 | 0.350 | 0.289 | 35 |
| **Ours**, the same with trained names | 1.71 | 76.6 | 0.950 | 0.364 | **0.393** | **0.337** | 38 |
| **Ours**, LoopMap | **1.23** | **85.8** | **0.963** | 0.312 | 0.351 | 0.290 | 48 |
| **Hypersim, 11 rooms**, not in PanSt3R v2's training data | | | | | | | |
| PanSt3R v2 | 16.34\* | 18.4 | 0.615 | 0.363 | 0.320 | 0.230 | **14** |
| SAM 3 masks painted onto Déjà View | 5.10 | 49.2 | 0.963 | 0.386 | 0.339 | 0.256 | 40 |
| **Ours**, Déjà View | 5.10 | 49.2 | 0.963 | 0.423 | 0.397 | 0.319 | 16 |
| **Ours**, Déjà View + ResDBA | **3.92** | **57.0** | 0.986 | 0.420 | 0.406 | 0.326 | 25 |
| **Ours**, the same with trained names | **3.92** | **57.0** | 0.986 | **0.516** | **0.485** | **0.420** | 28 |
| **Ours**, LoopMap | 7.59 | 45.5 | **0.987** | 0.426 | 0.398 | 0.318 | 42 |

AUC@3: pose accuracy within 3°. s: median seconds a room for all stages on an RTX 3080, about
3 of them for the names. ResDBA here is its variant EB-ResDBA. \* Without PanSt3R's farthest
points (at most 0.0045 %), which break its alignment: 9.58 and 71.6 cm with them. This cut was
not planned in advance. Neither val split is blind, as earlier experiments read them; `test` is
kept for one final run. Sources: E158k, E159e and E145a in `experiments/LOG.md`. All arms, spreads and
footnotes: [docs/surface_labels.md](docs/surface_labels.md).

- **Voting on the surface beats painting the masks onto it,** on the same points: PQ things
  rises on both datasets and all four geometries we tried, in 16 to 20 of 20 and in 10 or 11 of 11 rooms
  (E158k, by our first version, whose scores the current one keeps).
- **Trained names close most of the gap to PanSt3R v2 in its own domain.** Its lead in mIoU there is
  0.012 to 0.026, under two standard errors. Our probe learned from about 150 labelled rooms of
  each dataset. PanSt3R v2 did not train on Hypersim, so our
  trained row there is no fair race.
- **PanSt3R v2 is faster,** by 1.1 to 4.3 times, without the trained names.

### Does ResDBA hold outside the training data?

Hypersim and ScanNet++ are in Déjà View's training mix. HiRoom, NRGBD and SAGE-10k are in no
published training list (SAGE-10k's furniture comes from a source Déjà View trains on). Same settings,
nothing tuned (E148a):

| Déjà View → + ResDBA | rooms | Chamfer (cm) | rooms better | F@2cm (%) | AUC@3 | rooms better |
|---|---|---|---|---|---|---|
| HiRoom | 30 | 2.00 → 2.11 | 17 | 71.7 → 71.5 | 0.827 → 0.887 | 24 |
| NRGBD | 9 | 2.03 → 1.93 | 7 | 73.0 → 77.4 | 0.917 → 0.982 | 9 |
| SAGE-10k, val | 10 | 1.39 → 1.17 | 7 | 79.3 → 84.4 | 0.431 → 0.937 | 10 |

**The cameras get better on every dataset, the surface not always.** On HiRoom single rooms swing
both ways: one falls from 7.95 to 1.79 cm, another rises from 2.61 to 9.71. We expected a gain
in at least 20 of its 30 rooms and were wrong. Why these rooms fail is open.

![Every dot is a room, Déjà View against Déjà View + ResDBA. Left, Chamfer: most dots are below the line, but three HiRoom rooms are far above it. Right, pose accuracy: nearly all dots are above the line, SAGE-10k's by the most](experiments/figures/e148a_heldout_refined.jpg)

## Method

![Architecture of surface panoptics v0.2: photos, frozen backbone and SAM 3, linking and voting, the two-stage energy, object joins, labelled 3D cloud](experiments/figures/surface_panoptics_v02_arch.webp)

*All pictures come from one run on 40 photos of a Hypersim dev room. Gray has no label, dashed boxes
are optional, and only the last cloud is filtered ([PDF](experiments/figures/surface_panoptics_v02_arch.pdf)).*

```
20 photos -> any backbone: depth + poses -> (--refine) -> SAM 3 masks, linked
          -> votes of all photos per point -> one energy -> objects -> (--filter-visible)
```

1. **Points.** Every pixel of every photo is one 3D point with a normal.
2. **Votes.** Each photo that sees a point votes for the class of the linked mask it shows
   there, weighted by the detection score and the viewing angle, and less at depth edges. A
   photo that sees the point but has no mask there votes against objects, not against
   floor, wall or ceiling.
3. **Energy.** Each point takes the class that best fits its votes ψ and its 8 nearest
   neighbours, a multilabel Potts model relaxed to the simplex Δ and solved by
   Chambolle-Pock, with g falling with distance:

   $$\min_{u_p \in \Delta}\ \sum_p \langle \psi_p, u_p\rangle + \lambda \sum_{pq} g_{pq}\,\lVert u_p-u_q\rVert_1$$

   Photos overlap, so most pixels repeat a spot. Pixels within 1.5 pixel footprints that face
   the same way first share one label; then only those next to another label are solved one by
   one ([v0.2](docs/surface_labels.md#v02-the-same-labels-in-less-time-and-for-100-photos)).

4. **Objects.** Linked masks are the candidates. Two that touch are joined where the votes
   given up cost less than their shared border and one more object.

Three steps are optional. `--refine` corrects depth and poses first (EB-ResDBA: a bundle
adjustment that estimates per view how far the backbone's camera can be trusted).
`--filter-visible` drops, last, points at depth jumps, points that two other photos see
through, and specks. It never changes a label, so its cloud is a subset of the full one. `--names`
renames the finished objects by a linear probe on DINOv3 features, the only part we train.

## Reproduce

An RTX 3080-class GPU (10 GB) and access to the gated `facebook/sam3` weights
(`uv run hf auth login`). From download to one labelled room:

```bash
uv sync --all-groups && uv run hypersim-download --splits dev && uv run hypersim-prepare --splits dev
uv run dejaview-predict data/processed/hypersim/ai_006_007_cam_00/views_n20_uniform_504.npz
uv run python -m src.panoptic_surface data/processed/hypersim/ai_006_007_cam_00/{,dejaview_k16_}views_n20_uniform_504.npz --prompts configs/prompts/nyu40.txt --out outputs/bedroom.ply
```

Run from a fresh clone on 26.12.2026, the three took 94, 18 and 23 s on an RTX 3080, with Python packages
and model weights already cached, so the download of the weights was not tested. The labels equal
the evaluated ones on 99.97 % of the points.

Add `--names <probe.npz>` for the trained names (`experiments/scripts/e145a_surface_names.py fit`
writes the probes from features of the train rooms), `--filter-visible` for the clean cloud and
`--refine` for EB-ResDBA. The last needs two clones and both on the path; without the first, its
tests skip:

```bash
T=data/third_party; git clone https://github.com/peter-hofinger/resdba $T/resdba_release && git -C $T/resdba_release checkout 774fa91
git clone https://github.com/Parskatt/RoMaV2 $T/romav2 && git -C $T/romav2 checkout 95c9968
export PYTHONPATH=$T/resdba_release:$T/romav2/src
```

`--keyframes 10` or `--coverage 0.9` shows SAM 3 fewer photos. The default class names are
ScanNet++'s and need its metadata, hence `--prompts` here. The label tables come from
`experiments/scripts/e158_surface.py`, `e159_scores.py` and `e145a_surface_names.py`, the table on
unseen rooms from `e148a_heldout_refined.py`. Getting ScanNet++, the splits and Hypersim's quirks:
[docs/data.md](docs/data.md).

## Design decisions

- **Geometry and labels apart.** A better backbone can be swapped in without training: LoopMap
  brings Chamfer on ScanNet++ from 1.94 to 1.23 cm with the same label code.
- **Label the surface, not the pixels.** SAM 3 misses things in single photos. A point asks every photo that
  sees it, so the share of ScanNet++'s floor left blank falls from 22 to under 2 %. With only a pixel's
  own photo voting, mIoU falls by 0.015 to 0.027 (E158j, dev).
- **An energy instead of a network.** It is convex, has no weights to fit, and gives the same labels in every
  run. Its constants were set by hand on dev.
- **No point is invented or moved by the labels.** Every point is an observed pixel. The filter only drops points, and
  its price is in the [full tables](docs/surface_labels.md#results): a cleaner cloud, but 0.06 to 0.13 less PQ things.
- **Time in step with the photos.** Masks are linked only between photos that share most, and pixels that show
  the same spot are solved as one first: SAM 3 and labels take 79 s and 7.7 GB for 100 photos.

## What did not work

The project began with the opposite question: can segments make the *geometry* better? In our
experiments they cannot.

| Idea | Result | Where |
|---|---|---|
| Refine depth jointly, smoothing only within a segment | Worse than Déjà View (val Chamfer 5.10 → 5.64 cm), and segments with shuffled ids do better than SAM 3's | E26a |
| Pool features over segments inside Déjà View, next to LoRA | No better than pooling over a plain grid (4.73 against 4.70 cm) | E94a |
| Drop ResDBA's matches on mirrors and windows | Even with true labels no better than dropping as many at random, in 40 rooms; the mirrors get 2.3 cm worse | E147a |
| The other way: refined points for better labels | Objects gain a little: PQ things within 5 cm of the true surface rises by 0.028 (ScanNet++) and 0.019 (Hypersim). A simulated reader of object counts, sizes and distances does not gain, because label errors hide it | E146a |

More of them, with baselines and spreads: [docs/refinement.md](docs/refinement.md#does-refinement-guided-by-segments-help-no).
What 14 papers report on the same question, and on naming objects: [docs/literature.md](docs/literature.md).

## Limitations

- What SAM 3 misses in every photo stays missing, or becomes floor or wall.
- ResDBA can damage a good reconstruction, on HiRoom and on LoopMap's ScanNet++ rooms (1.23 → 1.35 cm).
  It has no check that rejects a bad result.
- Thin objects are lost by the filter, and some flying points survive it.
- Three quarters of the labelling time is SAM 3's, one pass per class name and photo.
- Déjà View and LoopMap may have seen some ScanNet++ or Hypersim rooms in training: the first does not
  say which rooms, the second does not name its data.

More, with numbers: [docs/surface_labels.md](docs/surface_labels.md#limitations).

## Parts

| Type | Contents |
|---|---|
| `Views` | images, intrinsics, cam_to_world |
| `Geometry` | depth (V, H, W), confidence, intrinsics, cam_to_world; from any backbone |
| `Segmentation` | instance id map (V, H, W), same id = same object in every view, -1 = none; class per id |
| `PanopticSurface` | points, normals, `Segmentation`, and which points the filter keeps |
| `PointCloud` | points, colours, instance id per point, class per id; exports `.ply` |

- **Backbones** (`src/backbone/`): Déjà View through `uv run dejaview-predict <views npz>`,
  16 loop steps, weights download on first use; LoopMap through
  `experiments/scripts/e152n_table1.py backbone loopmap768`. Anything saved as a `Geometry`
  works.
- **SAM 3** (`src/segmentation/linked.py`): one text prompt per class name, ScanNet++'s top
  100 by default, score threshold 0.3, then masks are linked across photos by reprojection
  (`associate.py`). Settings and how they were chosen: E9-E17 in the log. With NYU40's 37
  prompts, SAM 3 takes 12 s for 20 photos and linking 0.6 s, at 3.3 GB (E159).
- **Labels** (`src/segmentation/surface_labels.py`), **filter**
  (`src/reconstruction/visible_points.py`), **EB-ResDBA**
  (`src/refinement/calibrated_ba.py`); every value is in `configs/panoptic_surface.yaml`.
- **`run-pipeline`** chains a backbone, SAM 3 and the older joint refiner; each stage also has
  a trivial implementation, so the plumbing runs without a GPU or weights.

The `.ply` holds per point xyz, rgb, `instance` (-1 = none) and `semantic`, an index into the
names listed as `comment class <i> <name>` in its header.

## Evaluation

Output pixel i matches true pixel i, so one Umeyama Sim(3) on the pixel pairs aligns a cloud
and labels are scored per pixel, unaffected by drift. Classes are the dataset's full set, 100
on ScanNet++ and NYU40 on Hypersim. Wall, floor and ceiling have no instances: all pixels of
such a class in a room form one segment, in truth and prediction. Unlabelled true pixels are
void for labels and count for geometry. There are no thresholds beyond the metrics' own
definitions (`src/evaluation/labeled.py`). Per-pixel points and PQ over a whole scene follow
PanSt3R and Pano3D, but scenes and views differ, so our numbers compare only to methods we ran
ourselves.

## Team and credits

Pouya Shekarchizadeh Esfahani, Peter Hofinger, Mircea-Alexandru Răuțoiu. Project at TUM,
Niessner Lab, supervised by Umut Kocasarı and Robin Borth. Everyone worked on every part.

Built on the following. None of it is copied in: third-party code lives in
`data/third_party/`, git-ignored, at a pinned commit. Several licences are
**non-commercial**, so the pipeline as evaluated is for research only.

| | Used for | Licence |
|---|---|---|
| [Déjà View](https://github.com/nv-tlabs/dvlt) (NVIDIA, f59bb18) | backbone | code Apache 2.0, weights NVIDIA License (non-commercial) |
| [LoopMap](https://github.com/facebookresearch/loopmap) (Meta, 55eeb37) | backbone | FAIR Noncommercial Research License |
| [SAM 3](https://github.com/facebookresearch/sam3) (Meta) | masks | SAM License, gated weights |
| [RoMa v2](https://github.com/Parskatt/RoMaV2) (95c9968) | matches in `--refine` | MIT; its DINOv3 part has Meta's DINOv3 licence |
| [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) Large | depth prior in `--refine` | CC BY-NC 4.0 |
| [ResDBA](https://github.com/peter-hofinger/resdba) (774fa91) | solver in `--refine` | our own |
| [PanSt3R v2](https://github.com/naver/panst3r) (NAVER, 0253909) | comparison | PanSt3R Non-Commercial License |
| [ScanNet++](https://kaldir.vc.in.tum.de/scannetpp/) (Yeshwanth et al., ICCV 2023) | data | ScanNet++ Terms of Use, non-commercial |
| [Hypersim](https://github.com/apple/ml-hypersim) (Roberts et al., ICCV 2021) | data | CC BY-SA 3.0 |

Ideas: the primal-dual solver of Chambolle and Pock (2011), label costs of Delong et al.
(2012), normal averaging after Alexa et al. (2003) and Keller et al. (2013), patch checks as
in PatchMatch stereo (Schönberger et al., 2016), Umeyama's alignment (1991). In the
joint refiner, BiNI's normal term (Cao et al., ECCV 2022) is re-implemented from the paper, no
GPL-3 code is used; its normals come from DSINE (Bae and Davison, CVPR 2024; non-commercial),
run outside git. ETH3D, EPS3D and IGGT serve the comparison in `docs/refinement.md`.

## Layout

```
configs/            every setting; panoptic_surface.yaml for this pipeline
src/panoptic_surface.py      entrypoint: posed depth maps in, labelled cloud out
src/segmentation/   SAM 3, linking across views, surface labels
src/reconstruction/ visible-point filter
src/refinement/     EB-ResDBA, and the refiners of docs/refinement.md
src/backbone/, src/loaders/, src/geometry.py, src/output.py
src/evaluation/, src/analysis/   metrics, the Hypersim protocol, renders
experiments/        LOG.md, one script per experiment, results, figures
docs/               the full evaluation, the first refiner, the literature, the data
tests/              CPU only, in minutes, no weights or data needed
```
