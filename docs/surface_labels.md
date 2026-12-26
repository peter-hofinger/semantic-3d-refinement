# Surface labels: the full evaluation

Everything behind the short table of the [README](../README.md): all arms on both val
splits, v0.2 against v0.1, what each step is worth, limitations, and where the labels stand
next to the team's other label steps. Moved here from the README. The method is described
there. Paths in the text are relative to the repository's root.

## What the labels need

Tested by leaving steps out (E158j, dev: 5 ScanNet++ and 3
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

![Points of three rooms in the photographs' colours, from above and from between the cameras. Look at the bed post, the orange bench and the doorway: the smear in front of them is gone in the filtered cloud, and so is the bed's curved headboard, which is a loss. A few flying points remain by the wardrobe](../experiments/figures/e158i_val_rgb_teaser.webp)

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

![Classes, instances and a cutout of two val rooms on Déjà View + EB-ResDBA. Left out by SAM 3, the ScanNet++ floor is gray in the lifted masks; ours recovers 36 % of it and calls 45 % wall. In the Hypersim room ours closes floor and walls, and most of the small hanging lamps are lost in every prediction. The numbers judge pixels: the filtered cloud, which looks cleanest, pays for every point it drops](../experiments/figures/e158i_val_panoptic_teaser.webp)

![Left: Chamfer distance per room, raw (ring) and refined by EB-ResDBA (dot); left of the ring is better. It helps Déjà View in 26 of 31 rooms and LoopMap in 17. Right: mean label scores on the full clouds](../experiments/figures/e158i_val_summary_plots.webp)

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

## v0.2: the same labels in less time, and for 100 photos

Tables 1 and 2 were scored with v0.1 (E158). The code now is v0.2 (E159): SAM 3 without the work
that none of its detections uses, linking between the 20 photos that share most, and the energy on
shared spots first ([Method](../README.md#method), step 3). Both versions on the two val splits, v0.1 → v0.2, same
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

![Left: seconds and peak memory from 10 to 100 photos of one living room. v0.1 runs out of memory at 40 photos; v0.2 takes 79 s and 7.7 GB for 100. Right: ScanNet++ dev, score against seconds. v0.2 scores as v0.1 in 26 instead of 44 s. Showing SAM 3 only 6 to 14 of the 20 photos is faster and costs up to 0.07 PQ of things. PanSt3R v2 matches v0.2 in PQ of things in half the time and is 0.10 behind in class-agnostic PQ](../experiments/figures/e159_v02_scaling_pareto.webp)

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

## Limitations

- What SAM 3 misses in every photo stays missing, or becomes floor or wall. On dev, 4 % of the
  pixels of ScanNet++'s scored things end as floor, wall or ceiling (2 to 7 % a room), and 8 %
  on Hypersim (5 to 11 %). With objects outside the benchmark's classes it is 23 % on ScanNet++.
- Names are SAM 3's. The trained naming probe [below](#next-to-the-teams-other-label-steps) does
  better, `--names` switches it on.
- Better geometry gives better labels only in part, see above. EB-ResDBA helps Déjà View and
  hurts LoopMap on ScanNet++, where LoopMap's cameras are already good. On Hypersim plain
  [ResDBA v0.2](refinement.md#one-frozen-pipeline-against-panst3r-v2-e152o-p) rescues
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
see [refinement.md](refinement.md#does-refinement-guided-by-segments-help-no). The plan drawn from that was to score "what masks might improve
besides Chamfer: PQ and mIoU of the labeled cloud". E158 is that test, with the roles
swapped: geometry improves the *masks*. On val:

| Claim | Holds? |
|---|---|
| A step after the networks improves the 3D panoptic labels | Yes, over our own lifted masks: every mean on both datasets and all four geometries, also without each one's best room. Hypersim's mIoU gain is two standard errors at most |
| No point is dropped, moved or invented | Yes. Every pixel stays a point; the filter is an option and lowers the label scores, less so if labels are judged on the surface |
| Nothing is trained | We fit no weights. SAM 3 and the backbones are pretrained, each dataset brings its own list of class names, and the constants in `configs/panoptic_surface.yaml` were chosen by hand on dev |
| It works on any backbone | On the two we tried, each raw and refined |
| It beats a trained panoptic network | Outside PanSt3R v2's training domain. Inside it, PanSt3R names better |

## Next to the team's other label steps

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

![Top: the bedroom with SAM 3's names, the probe's and the true ones; the sideboard becomes a cabinet, the wardrobe is wrong both times. Bottom: mIoU of every val room before and after; five ScanNet++ and three Hypersim rooms lose](../experiments/figures/e145a_surface_names.jpg)

Votes of other views had failed here twice: at mask borders (E109a) and as a majority over
finished objects (E152m, +0.003 PQ things). In E158 they vote on classes *before* objects
are formed, and a view without a mask votes too. Which of the two differences matters was
not tested. Filling blank pixels from matched pixels of other views (E102am) gained 0.014 PQ on
Hypersim val.
