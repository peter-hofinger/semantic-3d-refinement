# semantic-3d-refinement

From about 20 photos of a room, without known camera poses: a 3D reconstruction in which
every point knows its class ("floor") and its object ("chair 3"). Networks such as
PanSt3R v2 predict points and labels together. We decouple them. **Any** model that gives
depth and poses reconstructs the room, SAM 3 segments the photos, and one convex energy
over the visible surface lets all photos vote on every point. We train nothing. How this
answers the question the project started from: [below](#the-projects-hypothesis).

- **More complete labels than painting the masks onto the points,** on both datasets and
  on all four geometries we tried: PQ of objects rises
  by 0.039 to 0.067 and the share of the floor left blank falls from 22 to under 2 % on
  ScanNet++ and from 9 to under 1 % on Hypersim.
- **Every point is an observed pixel.** No surface is completed and no point is moved. A
  filter can drop the points that hang in the air, at a price the tables show.
- **100 photos on a 10 GB card.** Version 0.2 takes 42 to 69 % of the time for the same scores,
  one floor score excepted, gives the same labels in every run, and slows down in step with the
  number of photos
  ([below](#v02-the-same-labels-in-less-time-and-for-100-photos)).
- **PanSt3R v2 keeps two leads:** it names objects better in its training domain, and it is
  1.1 to 4.3 times faster than v0.2, depending on the backbone and the dataset.

![Points of three rooms in the photographs' colours, from above and from between the cameras. Look at the bed post, the orange bench and the doorway: the smear in front of them is gone in the filtered cloud, and so is the bed's curved headboard, which is a loss. A few flying points remain by the wardrobe](experiments/figures/e158i_val_rgb_teaser.webp)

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
   one (v0.2, [below](#v02-the-same-labels-in-less-time-and-for-100-photos)).

4. **Objects.** Linked masks are the candidates. Two that touch are joined where the votes
   given up cost less than their shared border and one more object.

Two steps are optional. `--refine` corrects depth and poses first (EB-ResDBA: a bundle
adjustment that estimates per view how far the backbone's camera can be trusted).
`--filter-visible` drops, last, points at depth jumps, points that two other photos see
through, and specks. It never changes a label, so its cloud is a subset of the full one.

**What the labels need, tested by leaving steps out** (E158j, dev: 5 ScanNet++ and 3
Hypersim rooms, two geometries). With only a pixel's own photo voting, mIoU falls by 0.015
to 0.027. Without smoothing, 15 % of ScanNet++'s true floor stays blank. Copying the nearest
label instead of solving the energy costs 0.024 mIoU there and 8.5 points of the right
floor. Filtering before labelling, weights that fall at creases and averaged normals did not
help and are gone. Not tested: a vote's weights for viewing angle and depth edges.

## Results

Both val splits, 20 photos a room at 504 px (upsampled to 768 for LoopMap), scored once
after the pipeline was frozen (E158k). Every cloud is aligned to the true one by one Sim(3)
over its pixels and scored by the same code. Means over rooms. **Geometry and labels in a
row belong to the same points.** In a *filtered* row, a dropped pixel counts as unlabelled.

**Table 1, ScanNet++ val, 20 rooms: PanSt3R v2's training domain**†‡

| | Chamfer | F@2cm | normals (°) | flying | mIoU | PQ things | CA-PQ | floor right / empty | s |
|---|---|---|---|---|---|---|---|---|---|
| PanSt3R v2, far points cut\* | 5.40 | 56.3 | 15.7 | 20.4 | **0.383** | **0.307** | 0.413 | **0.947** / 0.015 | **13** |
| Lifted masks, Déjà View | 1.94 | 69.7 | 9.4 | 13.9 | 0.283 | 0.232 | 0.360 | 0.740 / 0.222 | 63 |
| **Ours, Déjà View** | 1.94 | 69.7 | 9.4 | 13.9 | 0.307 | 0.272 | 0.459 | 0.916 / **0.013** | 52 |
| **Ours, Déjà View, filtered** | 1.92 | 69.8 | 4.2 | 9.9 | 0.255 | 0.191 | 0.303 | 0.868 / 0.079 | 59 |
| Lifted masks, Déjà View + EB | 1.71 | 76.6 | 10.0 | 11.6 | 0.282 | 0.232 | 0.366 | 0.740 / 0.222 | 70 |
| **Ours, Déjà View + EB** | 1.71 | 76.6 | 10.0 | 11.6 | 0.311 | 0.287 | 0.484 | 0.910 / 0.018 | 61 |
| **Ours, Déjà View + EB, filtered** | 1.70 | 76.4 | 4.1 | 8.6 | 0.265 | 0.199 | 0.325 | 0.876 / 0.074 | 66 |
| Lifted masks, LoopMap | **1.23** | **85.8** | 3.5 | 6.0 | 0.282 | 0.240 | 0.381 | 0.740 / 0.222 | 83 |
| **Ours, LoopMap** | **1.23** | **85.8** | 3.5 | 6.0 | 0.311 | 0.286 | 0.491 | 0.912 / 0.017 | 74 |
| **Ours, LoopMap, filtered** | **1.23** | 85.6 | **2.2** | **4.5** | 0.282 | 0.223 | 0.382 | 0.887 / 0.057 | 79 |
| Lifted masks, LoopMap + EB | 1.35 | 83.3 | 4.3 | 8.2 | 0.283 | 0.237 | 0.372 | 0.740 / 0.221 | 92 |
| **Ours, LoopMap + EB** | 1.35 | 83.3 | 4.3 | 8.2 | 0.314 | 0.291 | **0.496** | 0.912 / 0.017 | 82 |
| **Ours, LoopMap + EB, filtered** | 1.35 | 82.9 | 2.5 | 6.5 | 0.278 | 0.219 | 0.372 | 0.883 / 0.064 | 87 |

**Table 2, Hypersim val, 11 rooms: outside PanSt3R v2's training data**‡

| | Chamfer | F@2cm | normals (°) | flying | mIoU | PQ things | CA-PQ | floor right / empty | s |
|---|---|---|---|---|---|---|---|---|---|
| PanSt3R v2, far points cut\* | 16.34 | 18.4 | 23.6 | 51.6 | 0.363 | 0.230 | 0.307 | 0.952 / 0.028 | **14** |
| Lifted masks, Déjà View | 5.10 | 49.2 | 11.5 | 24.1 | 0.386 | 0.256 | 0.329 | 0.899 / 0.091 | 40 |
| **Ours, Déjà View** | 5.10 | 49.2 | 11.5 | 24.1 | 0.420 | 0.319 | 0.410 | 0.972 / 0.007 | 38 |
| **Ours, Déjà View, filtered** | 5.32 | 48.6 | 6.6 | 19.0 | 0.339 | 0.185 | 0.253 | 0.903 / 0.085 | 45 |
| Lifted masks, Déjà View + EB | 3.92 | **57.0** | 11.8 | 18.8 | 0.386 | 0.254 | 0.332 | 0.900 / 0.091 | 51 |
| **Ours, Déjà View + EB** | 3.92 | **57.0** | 11.8 | 18.8 | 0.419 | 0.321 | 0.415 | 0.974 / 0.007 | 45 |
| **Ours, Déjà View + EB, filtered** | **3.86** | 56.8 | 6.4 | **14.0** | 0.350 | 0.207 | 0.264 | 0.906 / 0.083 | 52 |
| Lifted masks, LoopMap | 7.59 | 45.5 | 5.7 | 34.0 | 0.386 | 0.256 | 0.336 | 0.899 / 0.091 | 65 |
| **Ours, LoopMap** | 7.59 | 45.5 | 5.7 | 34.0 | 0.424 | 0.319 | 0.426 | **0.981** / **0.004** | 65 |
| **Ours, LoopMap, filtered** | 8.00 | 44.8 | **4.5** | 32.4 | 0.385 | 0.258 | 0.328 | 0.930 / 0.061 | 71 |
| Lifted masks, LoopMap + EB | 6.06 | 49.3 | 6.5 | 29.7 | 0.388 | 0.256 | 0.339 | 0.899 / 0.091 | 76 |
| **Ours, LoopMap + EB** | 6.06 | 49.3 | 6.5 | 29.7 | **0.425** | **0.322** | **0.438** | 0.976 / 0.005 | 73 |
| **Ours, LoopMap + EB, filtered** | 6.23 | 49.2 | 4.8 | 27.3 | 0.377 | 0.252 | 0.323 | 0.906 / 0.084 | 80 |

Chamfer in cm, F@2cm in %. Flying: points over 5 cm in front of the true surface that some
photo sees there, in %. CA-PQ: PQ of objects whatever their class name. Floor: share of the
true floor labelled *floor* / left without a label. s: median seconds a room for all stages
on an RTX 3080. "Lifted masks" is our earlier pipeline, the same linked masks painted onto
the same points (E152n), with small parts absorbed as in E59d. More columns, among them pose
AUC and PQ of stuff: `experiments/LOG.md`, E158k.

- **Labels: ahead of painted masks everywhere.** On the same points, PQ of objects rises by
  0.039 to 0.055 on ScanNet++ (standard error at most 0.009, better in 16 to 20 of 20 rooms)
  and by 0.062 to 0.067 on Hypersim (at most 0.020, 10 or 11 of 11). mIoU rises by 0.024 to
  0.031 and by 0.034 to 0.039; on Hypersim that is two standard errors at most.
- **Against PanSt3R v2: it depends on the domain.** On ScanNet++, where it was trained, it
  leads mIoU by 0.07 (17 of 20 rooms) and PQ things by 0.016 to 0.035, under two standard
  errors; ours leads when class names do not count (CA-PQ). On Hypersim ours leads all three.
- **The filter is for a clean cloud, not for labels.** Normal errors fall by 21 to 59 %,
  flying points by 5 to 29 %, and F@2cm stays within 0.8 points. It drops 9 to 20 % of the
  pixels, thin things among them. With those counted as errors, its cloud scores below the
  *unfiltered* lifted masks in PQ things on seven of eight pairs.
- **The tables judge a label by its pixel, not by where its point lies.** This is the team's
  rule, and it is hard on the filter and kind to clouds with misplaced points. On dev (E158l)
  we also asked what the nearest point says at each true surface point. The filter then costs
  0.015 PQ things instead of 0.07 to 0.08, and its cloud beats the unfiltered lifted masks. If a
  pixel is right only when its point lies within 5 cm of the truth, the filter still costs 0.04
  to 0.07, because 70 to 91 % of what it drops was that close. Ours keeps its lead in PQ
  things over lifted masks under every rule; PanSt3R v2's mIoU lead on ScanNet++ vanishes
  under the last two, on only five rooms.
- **Better geometry helps objects a little, on ScanNet++ only:** 0.015 PQ things from Déjà
  View to LoopMap or to EB-ResDBA. On Hypersim it is nothing.

![Classes, instances and a cutout of two val rooms on Déjà View + EB-ResDBA. Left out by SAM 3, the ScanNet++ floor is gray in the lifted masks; ours recovers 36 % of it and calls 45 % wall. In the Hypersim room ours closes floor and walls, and most of the small hanging lamps are lost in every prediction. The numbers judge pixels: the filtered cloud, which looks cleanest, pays for every point it drops](experiments/figures/e158i_val_panoptic_teaser.webp)

![Left: Chamfer distance per room, raw (ring) and refined by EB-ResDBA (dot); left of the ring is better. It helps Déjà View in 26 of 31 rooms and LoopMap in 17. Right: mean label scores on the full clouds](experiments/figures/e158i_val_summary_plots.webp)

\* Not pre-registered: without PanSt3R's points beyond 10 times the 90th-percentile radius
(at most 0.0045 % of them), which lead the least-squares alignment astray. The protocol's
own numbers are Chamfer 9.58 and 71.6 cm. The same rule drops no point of ours.
† PanSt3R v2 is trained on ScanNet++ train, val rooms held out. Déjà View's training mix is
3.96 % ScanNet++ and 0.69 % Hypersim, rooms not stated; LoopMap's data is not disclosed.
‡ Neither val split is blind. ScanNet++ val was read by E128, E130, E131, E134, E136, E144,
E152e-g, E152o and E158i; Hypersim val by most experiments since E34, among them this
pipeline's parts in E59, E130, E136, E144, E152p and E158i. The last steps were removed on
dev, but after E158i had scored the older pipeline on val. No E158 run read `test`. Two
earlier experiments did, on other questions: E69e (one component with oracle inputs, 26
Hypersim rooms) and an unmerged E128 study of 15.12. (LoopMap's geometry on all 50 prepared
ScanNet++ rooms, 25 of them `test`; not in `LOG.md`).

### v0.2: the same labels in less time, and for 100 photos

Tables 1 and 2 were scored with v0.1 (E158). The code now is v0.2 (E159): SAM 3 without the work
that none of its detections uses, linking between the 20 photos that share most, and the energy on
shared spots first (Method, step 3). Both versions on the two val splits, v0.1 → v0.2, same
geometry and masks, scored once after v0.2 was frozen on dev:

| | mIoU | PQ things | CA-PQ | floor right | s | linking + labels, slowest room (s) |
|---|---|---|---|---|---|---|
| ScanNet++, Déjà View | 0.307 → 0.307 | 0.272 → 0.273 | 0.459 → 0.456 | 0.916 → **0.912** | 52 → 27 | 67 → 10 |
| ScanNet++, Déjà View + EB | 0.311 → 0.310 | 0.287 → 0.289 | 0.484 → 0.485 | 0.910 → 0.909 | 61 → 35 | 65 → 7 |
| ScanNet++, LoopMap | 0.311 → 0.312 | 0.286 → 0.290 | 0.491 → 0.496 | 0.912 → 0.919 | 74 → 48 | 60 → 7 |
| ScanNet++, LoopMap + EB | 0.314 → 0.314 | 0.291 → 0.293 | 0.496 → 0.497 | 0.912 → 0.919 | 82 → 56 | 59 → 7 |
| Hypersim, Déjà View | 0.420 → 0.423 | 0.319 → 0.319 | 0.410 → 0.418 | 0.972 → 0.969 | 38 → 16 | 67 → 18 |
| Hypersim, Déjà View + EB | 0.419 → 0.420 | 0.321 → 0.326 | 0.415 → 0.432 | 0.974 → 0.971 | 45 → 25 | 65 → 16 |
| Hypersim, LoopMap | 0.424 → 0.426 | 0.319 → 0.318 | 0.426 → 0.436 | 0.981 → 0.979 | 65 → 42 | 66 → 15 |
| Hypersim, LoopMap + EB | 0.425 → 0.426 | 0.322 → 0.323 | 0.438 → 0.447 | 0.976 → 0.974 | 73 → 50 | 64 → 14 |

![Left: seconds and peak memory from 10 to 100 photos of one living room. v0.1 runs out of memory at 40 photos; v0.2 takes 79 s and 7.7 GB for 100. Right: ScanNet++ dev, score against seconds. v0.2 scores as v0.1 in 26 instead of 44 s. Showing SAM 3 only 6 to 14 of the 20 photos is faster and costs up to 0.07 PQ of things. PanSt3R v2 matches v0.2 in PQ of things in half the time and is 0.10 behind in class-agnostic PQ](experiments/figures/e159_v02_scaling_pareto.webp)

- **The scores are the same, with one exception.** We allowed 0.003 below v0.1, written down before.
  Floor right on ScanNet++ with Déjà View falls by 0.0046, because of one room (0.76 → 0.68). The floor
  also loses 0.001 to 0.003 in most other rooms. No gain in the table is over two standard errors.
- **Time grows with the photos to the power 1.05,** from 7.0 s for 10 to 78.9 s for 100 (one Hypersim room,
  median of 3 runs). SAM 3 is three quarters of it. The labels alone take 0.4 to 4.6 s.
- **Three runs agree in every bit,** in all 31 val rooms. None of v0.1's 32 repeats on dev did, and it gave
  18 to 46 % of the points with several candidate objects one that was not their best, because it
  wrote votes to the GPU in an undefined order. v0.2 corrects that.
- **Slow rooms remain.** Dev suggested at most 2.1 s for linking and labels; on val 40 of 124 cases
  take over 3 s, and the slowest 18 s.

s: median seconds a room for all stages. In v0.2's, SAM 3 counts as timed in one dev room per dataset
(23.8 and 11.9 s), since it takes the same in every room.

### Limitations

- What SAM 3 misses in every photo stays missing, or becomes floor or wall. On dev, 4 % of the
  pixels of ScanNet++'s scored things end as floor, wall or ceiling (2 to 7 % a room), and 8 %
  on Hypersim (5 to 11 %). With objects outside the benchmark's classes it is 23 % on ScanNet++.
- Names are SAM 3's. The trained naming probe [below](#next-to-the-teams-other-label-steps) does
  better, `--names` switches it on.
- Better geometry gives better labels only in part, see above. EB-ResDBA helps Déjà View and
  hurts LoopMap on ScanNet++, where LoopMap's cameras are already good. On Hypersim plain
  [ResDBA v0.2](docs/refinement.md#one-frozen-pipeline-against-panst3r-v2-e152o-p) rescues
  LoopMap further: 4.33 cm against EB-ResDBA's 6.06.
- The filter removes thin objects and, where a backbone's depth is biased, right points. It
  leaves flying points that fewer than two photos contradict.
- The time is mostly SAM 3's: one pass per class name and photo. Showing it fewer photos
  (`--keyframes`, `--coverage`) saves seconds but loses objects, see v0.2 below.
- Tables 1 and 2 are v0.1's, whose GPU solve is not repeatable: in 2 of 32 dev runs one small
  object came or went, which moved that room's scores by up to 0.016. v0.2 is repeatable. Its
  labels were not scored behind the filter.

## The project's hypothesis

At the midterm we asked "Can multi-view instance masks improve a feed-forward 3D
reconstruction after the fact?" and expected masks to make the *geometry* more accurate
([#102](https://github.com/peter-hofinger/semantic-3d-refinement/issues/102)). They do not,
see the next section. The plan drawn from that was to score "what masks might improve
besides Chamfer: PQ and mIoU of the labeled cloud". E158 is that test, with the roles
swapped: geometry improves the *masks*. On val:

| Claim | Holds? |
|---|---|
| A step after the networks improves the 3D panoptic labels | Yes, over our own lifted masks: every mean on both datasets and all four geometries, also without each one's best room. Hypersim's mIoU gain is two standard errors at most |
| No point is dropped, moved or invented | Yes. Every pixel stays a point; the filter is an option and lowers the label scores, less so if labels are judged on the surface |
| Nothing is trained | We fit no weights. SAM 3 and the backbones are pretrained, each dataset brings its own list of class names, and the constants in `configs/panoptic_surface.yaml` were chosen by hand on dev |
| It works on any backbone | On the two we tried, each raw and refined |
| It beats a trained panoptic network | Outside PanSt3R v2's training domain. Inside it, PanSt3R names better |

### Next to the team's other label steps

Same photos, Déjà View's pixels, same scorer, means over rooms; mIoU / PQ / PQ things. The
runs come from different days, but PanSt3R v2's PQ, scored in both E144a and E152o, moves by 0.003 at
most. 0.482 is E59d's mean plus the mean gain E136a reports.

| Labels | by | ScanNet++ val | Hypersim val | trained by us |
|---|---|---|---|---|
| SAM 3 masks, linked, touching ones merged (E9-E17, E59c) | Mircea, Pouya, Peter | 0.234 / 0.204 / 0.158 | 0.349 / 0.286 / 0.198 | no |
| + parts absorbed into their object (E59d, scored in E130h) | Pouya, Mircea | 0.276 / 0.281 / 0.225 | 0.381 / 0.336 / 0.252 | no |
| + only parts under 500 px: the *lifted masks* above (E152n) | Peter | 0.283 / 0.286 / 0.232 | 0.386 / 0.339 / 0.256 | no |
| votes and one energy on the surface (E158) | Peter | 0.307 / 0.336 / 0.272 | 0.420 / 0.397 / 0.319 | no |
| E59d's objects, renamed by a probe on DINOv3 features (E136a, E136d) | Mircea | 0.334 / 0.310 / 0.258 | 0.482 / 0.398 / - | on each dataset's train split |
| **the surface labels (v0.2), things renamed by that probe (E145a)** | Pouya, on Peter's and Mircea's parts | **0.357** / **0.378** / **0.319** | **0.506** / **0.463** / **0.396** | on each dataset's train split |

**Regions from the surface, names from the probe: together they beat either alone** (E145a).
The probe learns how a dataset uses its names from 150 labelled rooms, so this row is trained and
stays an option (`--names`). Against SAM 3's names on the same regions, mIoU rises by 0.049 on
ScanNet++ (standard error 0.012, 15 of 20 rooms) and by 0.083 on Hypersim (0.034, 8 of 11), and by
0.05 to 0.10 on the other three geometries. PanSt3R v2's lead in mIoU on ScanNet++ shrinks to
0.012 to 0.026, under two standard errors. Over the probe on E59d's objects the gain is clear in PQ
on ScanNet++ (18 of 20 rooms); in mIoU, 0.02 on both datasets, it is under two standard errors.
Perfect names on the same regions would reach 0.573 and 0.631 mIoU.

![Top: the bedroom with SAM 3's names, the probe's and the true ones; the sideboard becomes a cabinet, the wardrobe is wrong both times. Bottom: mIoU of every val room before and after; five ScanNet++ and three Hypersim rooms lose](experiments/figures/e145a_surface_names.jpg)

Votes of other views had failed here twice: at mask borders (E109a) and as a majority over
finished objects (E152m, +0.003 PQ things). In E158 they vote on classes *before* objects
are formed, and a view without a mask votes too. Which of the two differences matters was
not tested. Filling blank pixels from matched pixels of other views (E102am) gained 0.014 PQ on
Hypersim val.

## Does refinement guided by segments help? No

The question this repository started with. Chamfer distance in cm, lower is better, 20 views
at 504 px on Hypersim: **dev** is 3 rooms where choices were made, **val** 11 rooms that
checked them. Noise floor 0.036 cm (E40).

| Question | Baseline | Result | Where |
|---|---|---|---|
| Does joint refinement (Gauss-Newton on inverse depth) beat the raw prediction? | Déjà View: dev 3.50, val 5.10 | No: dev 3.93, val 5.64. Accuracy improves (4.68 → 4.20 on dev), completeness loses more (2.32 → 3.66). On ETH3D it is worse on 13 of 13 scenes | [docs/refinement.md](docs/refinement.md#evaluation-hypersim), E26a |
| Does it beat simply dropping Déjà View's least dense points, at equal completeness? | Voxel-density filter | No: dev accuracy 3.09 cm for the filter, 4.20 for the refiner. Val was not run | E45 |
| Do the segments explain what small gain there is? | The same refiner with no segments | No: ids permuted at random beat SAM 3 beyond noise, and ground-truth ids gain less than SAM 3's. Chamfer against no segments, dev: SAM 3 -0.069, ground truth -0.021, permuted -0.249 (val: -0.119, -0.043, -0.346) | E8a, E26a |
| Does the best filter's semantic part help? | The same cut, every pixel one instance (plain voxel density): val 3.76 | No: SAM 3's instances 3.82 (better on 3 of 11 scenes), ground truth 3.70 (6 of 11, median within noise), ids permuted per view 4.31 | E86a |
| Does a learned refiner do better? | Déjà View | Per-view U-Net: val Chamfer 5.06 against 5.10, the size of the noise floor, masks or not. Fused voxel grid with a 3D U-Net: no model beats Déjà View on val | E11a, E41b |
| Does fine-tuning Déjà View (LoRA) help? | Déjà View: val 5.10 | Barely: val 4.74, lower on 7 of 11 scenes, but one scene (Déjà View 16.4 cm) carries the mean; without it 4.01 against 3.98, and two scenes get 12-35% worse. Kept states were picked on val, so this is an upper estimate | E52b, E94a |
| Do segments help inside Déjà View, as token pooling learned next to LoRA? | LoRA without segments: val 4.743, seed range 0.096 | No: pooling over ground-truth instances 4.727, over 3×3 grid tiles 4.699; with a per-token gate 4.704 and 4.731, all within the seed range of LoRA alone and of each other (dev, where they trailed by 0.07-0.10, the same). Three seeds per arm | E52b, E87a, E94a |

The energy, its constants, the full protocol and the ETH3D comparison are in
[docs/refinement.md](docs/refinement.md). What 14 papers report on the same question, and on
naming objects: [docs/literature.md](docs/literature.md). `experiments/LOG.md` holds
every setting we kept, what we rejected, and the plan written before each run.

## Reproduce

An RTX 3080-class GPU (10 GB) and access to the gated `facebook/sam3` weights
(`uv run hf auth login`). From download to one labelled room; the last command takes under
half a minute:

```bash
uv sync --all-groups && uv run hypersim-download --splits dev && uv run hypersim-prepare --splits dev
uv run dejaview-predict data/processed/hypersim/ai_006_007_cam_00/views_n20_uniform_504.npz
uv run python -m src.panoptic_surface data/processed/hypersim/ai_006_007_cam_00/{,dejaview_k16_}views_n20_uniform_504.npz --prompts configs/prompts/nyu40.txt --out outputs/bedroom.ply
```

Add `--names <probe.npz>` for the trained names (`experiments/scripts/e145a_surface_names.py fit`
writes the probes from features of the train rooms), `--filter-visible` for the clean cloud and
`--refine` for EB-ResDBA. The last needs two clones and both on the path; without the first, its
tests skip:

```bash
T=data/third_party; git clone https://github.com/peter-hofinger/resdba $T/resdba_release && git -C $T/resdba_release checkout 774fa91
git clone https://github.com/Parskatt/RoMaV2 $T/romav2 && git -C $T/romav2 checkout 95c9968
export PYTHONPATH=$T/resdba_release:$T/romav2/src
```

`--keyframes 10` or `--coverage 0.9` shows SAM 3 fewer photos. The command takes 26 s, with
refining and filtering 45 s. v0.1 was also run from a clean clone (23.12.2026), with labels
equal to the evaluated ones on 99.97 % of the points; v0.2 was run in our checkout only. The
download of SAM 3's weights was not tested, they were cached. The default class names are
ScanNet++'s and need its metadata, hence `--prompts` here.

The tables come from `experiments/scripts/e158_surface.py`, on the backbones' and SAM 3's
outputs cached by `e152n_table1.py`; the figures from `e158_surface_figures.py`. v0.2's numbers
come from `e159_bench.py` and `e159_scores.py`, its figure from `e159_figure.py`.

## Data

### ScanNet++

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

### Hypersim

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
tests/              CPU only, in minutes, no weights or data needed
```
