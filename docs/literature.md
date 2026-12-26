# Literature map: semantics in feed-forward 3D reconstruction

Issue [#169](https://github.com/peter-hofinger/semantic-3d-refinement/issues/169), 26.12.2026.
Three questions: how do others name 3D objects, where have semantics improved geometry, and what
is still open for few unposed photos and a frozen backbone?

**How it was made.** 80 logged searches and the citation trails of 20 papers gave 232 candidates.
We read 14 of them, chosen by relevance, from the method section to the results, and only parts of
their appendices. Every number below was looked up again in the paper, at the table named. The rest
we know from titles, abstracts or single tables, so "nobody" here means "none of the 14". The search
was thinnest on 3D vision-language models and LiDAR. Papers' scores are in %, ours from 0 to 1 as in
the README; `E...` are entries of `experiments/LOG.md`.

## In short

1. **Naming.** A linear classifier on averaged DINOv3 features, our probe, is well supported. What
   the papers suggest on top is cheap: weight classes alike and keep votes soft.
2. **Geometry.** No paper we read shows that semantics improve an already strong reconstruction.
   The one clean control is negative, as ours are.
3. **Open.** None separates wrong names from wrong masks, and none trains a namer on objects seen
   in a few unordered photos.

## The papers

Rows cannot be compared with each other: scenes, classes, views and even the definition of mIoU
differ. "Licence" is the code's, read on GitHub on 26.12.2026; *none stated* means no permission to
reuse.

| Paper | Input | Where semantics enter | Names from | Trained | Benchmark and result | Code, licence |
|---|---|---|---|---|---|---|
| [VOIM](https://arxiv.org/abs/2609.00775) | posed RGB-D, or RGB video through a SLAM system | votes per voxel, after geometry | Grounding DINO's label, kept only if a second model has it in its top 5 | nothing | ScanNet++, 10 scenes, mIoU over present classes: 42.3 with depth, 24.8 from video (Tab. II) | promised |
| [ManyUp](https://arxiv.org/abs/2612.10935) | images, true depth and poses to lift | features averaged per voxel | linear layer on frozen DINOv3 | upsampler, linear layer | ScanNet++ mIoU: 44.3, without the upsampler 39.5 (Tab. 3) | [inference](https://github.com/cvlab-kaist/ManyUp), Apache-2.0 |
| [DITR](https://arxiv.org/abs/2503.18944) | given scan, 10 posed images | frozen DINOv2 features in a 3D network's decoder | the network's classes | 3D network | ScanNet++ test mIoU 52.5, without images 48.8 (Tab. 1) | [yes](https://github.com/RWTHVision/ditr), AGPL-3.0 |
| [Geometry-Guided Semantic Reconstruction](https://arxiv.org/abs/2610.16122) | given scan, posed images | DINO-X features averaged per superpoint, into a 3D network | the network's classes | 3D network | ScanNet200 val mAP 36.6, base 31.6 (Tab. 2) | link in the paper is dead |
| [PLOVIS](https://arxiv.org/abs/2604.11007) | given scan, rendered to images | 2D pseudo-labels for training | small head on a frozen 3D encoder | the head | ScanNet mIoU 60.1, without filtering the pseudo-labels 57.5 (Tab. 5; 60 scenes, 50 labelled points each) | none found |
| [CAMFusion](https://arxiv.org/abs/2604.12551) | posed RGB-D, instance masks | fuses an object's descriptors over views | text embedding nearest to the fused descriptor | multi-view transformer | ScanNet200, masks of Mask3D, top-1 mAP 24.4, plain averaging 21.8 (Tab. 7) | none found |
| [CoCo-SAM3](https://arxiv.org/abs/2604.19648) | single images, no 3D | classes compete per pixel | SAM 3's scores plus a second model's | nothing | mean mIoU of five 2D benchmarks 61.8, SAM 3 53.3 (Tab. 2) | [yes](https://github.com/BaoyaoGroup/CoCo-SAM3), Apache-2.0 |
| [EPS3D](https://arxiv.org/abs/2606.08980) | 2 to 24 unposed images | heads on a frozen feed-forward model | rendered feature against text | heads, from LSeg and SAM labels | ScanNet, 8 views, 8 classes, mIoU 63.1, its teacher LSeg 48.4 (Tab. 2) | [yes](https://github.com/Runsong123/EPS3D), Apache-2.0 |
| [PE3R](https://arxiv.org/abs/2503.07507) | unposed images | masks find outliers, whose colours are edited before a second pass | CLIP features averaged over views | nothing | RobustMVD, inliers at 1.03: VGGT 74.4 to 75.2, DUSt3R 64.4 to 68.0 (Tab. 4) | [yes](https://github.com/hujiecpp/PE3R), AGPL-3.0 or commercial |
| [SIU3R](https://arxiv.org/abs/2507.02705) | 2 to 8 unposed images with intrinsics | shared queries; depth smoothed inside a mask in training | class head per query | whole network | ScanNet, 2 views, AbsRel .074, without the smoothing .096 (Tab. 1) | [yes](https://github.com/WU-CVGL/SIU3R), none stated |
| [Pano3D](https://arxiv.org/abs/2606.14307) | unposed images | mask queries on a feed-forward model, trained jointly | query against CLIP text embeddings | geometry decoder and mask decoder | ScanNet++ mIoU, labels moved with true depth: 29.7, PanSt3R (version not stated) 21.6 (Tab. 1) | [page only](https://github.com/VictorBbt/Pano3D), none stated |
| [Refin3R](https://arxiv.org/abs/2611.23051) | 4 to 16 unposed images | nowhere | no names | refinement network on frozen depth and matched points | ScanNet++, mean over 4, 8, 16 views, AUC at 1 cm: 37.5, raw DA3 1.0 (Tab. 3) | [announced](https://github.com/cvlab-kaist/Refin3R), none stated |
| [SED-MVS](https://arxiv.org/abs/2503.13721) | posed images | SAM 2 mask edges limit stereo matching | no names | nothing | ETH3D train, F1 at 2 cm 88.9, its base 86.9 (Tab. I) | [page only](https://github.com/ZhenlongYuan/SED-MVS), none stated |
| [VC-PQ](https://arxiv.org/abs/2610.05911) | any | a metric, no method | - | nothing | ScanNet++, 10 views, PanSt3R v2: scene PQ 51.3, VC-PQ 22.2 (Tab. 1) | [yes](https://github.com/Renem24/vcpq), MIT |

## 1. How do others name objects, and what would improve our probe?

The names come from one of three places: a text embedding compared with a pooled image feature
(EPS3D, Pano3D, PE3R, CAMFusion), a detector prompted with the class list (VOIM, CoCo-SAM3, our
SAM 3 names), or a classifier trained on labels (ManyUp, DITR, SIU3R, our probe).

**For the probe.**
- On ScanNet++ a linear layer on averaged DINOv3 features (39.5) comes close to one on Concerto
  (41.9), a self-supervised 3D encoder, and beats one on Sonata (33.8) (ManyUp, Tab. 3). True
  depth and poses do the lifting there, so this is no result for unposed photos.
- With labels to train on, DINO features beat a language encoder: DINOv3 42.3, DINOv2 41.2, SigLIP 2
  38.1 mIoU on ScanNet200 (DITR, Tab. 6). We found the same order: 0.508 against 0.441 on Hypersim
  val (E136a).
- Averaging over views is hard to beat. A learned fusion falls from averaging's 55.4 mIoU to 31.4
  when trained on the class loss alone, and passes it only with class balancing and more losses
  (CAMFusion, Tab. 1).

**What could improve it.**
- *Weighting classes alike.* CAMFusion's fusion rises from 31.4 to 51.9 with it. For our probe it
  decided the matter on ScanNet++ (E136d); on Hypersim it is untested.
- *Soft votes.* VOIM sums each mask's distribution over classes instead of its best class: 23.6
  against 20.4 mIoU on Replica from video, better in all eight scenes (Tab. IV). Against it:
  [Robust Fusion](https://arxiv.org/abs/2303.07836), of which we saw only the tables, finds counted
  labels better than summed probabilities. SAM 3's own soft scores did not help us (E158d).
- *Sharper features.* ManyUp adds 4.7 mIoU to the linear layer on ScanNet++ with true geometry, 1.9
  with predicted pointmaps in the upsampler. We average over whole segments, which should already
  hide part of the blur.
- *Cleaner training labels.* PLOVIS gains 2.6 mIoU on ScanNet by dropping doubtful ones.

More rooms of the same kind will not help the probe: its curve is flat from 80 rooms on (E141a).

## 2. Where have semantics improved geometry?

| Paper | Claimed gain | Against | What the ablation shows |
|---|---|---|---|
| Pano3D | none on accuracy | the same fine-tuning without semantics | inliers at 1.03 on ScanNet: frozen 44.8, geometry only 58.1, with semantics 57.2 (Tab. 4) |
| PE3R | +3.6 points on DUSt3R, +0.8 on VGGT | the unedited model | indoors it loses: ScanNet 60.3 to 55.1 on DUSt3R; no control that smooths without masks |
| SIU3R | 23 % lower AbsRel | itself without smoothing inside masks | the model has no depth supervision and stays behind VGGT (.074 against .052, Tab. IV); no control without masks |
| SED-MVS | +1.9 F1 on ETH3D | its base, which uses SAM too | removing only the masks in the triangulation costs 0.28 (Tab. IV) |

The gains shrink as the base gets stronger and as the control gets cleaner. That fits our results:
segments did not help a joint refiner (E8a, E26a), a density filter (E86a), a learned 3D refiner
(E81a), pooling inside Déjà View (E52b, E94a), or the choice of matches on mirrors, where even true
labels did not help (E147a).

What does improve geometry is new evidence. Refin3R corrects frozen depth with triangulated matches,
which carry most of its gain: depth and those points alone reach 34.3 of its 37.5 AUC at 1 cm
(ablation on ScanNet++; part of the gain over the raw model comes from the cameras, which the matches
fix too). ResDBA, our geometry step, rests on matches too. Refin3R refines each view
on its own and lists the missing agreement between views as a limitation.

**So we can say:** *we found no evidence that semantics improve the geometry of a strong
feed-forward model, in our experiments or in the papers read.* We cannot say that they never do.
Not covered: semantic SLAM with weaker geometry, driving scenes, and IGGT, whose better depth we
know only from summaries.

## 3. What is open?

- **Which stage loses the labels.** VC-PQ has the closest error split, but only segments of the same
  class can match, so a wrong name counts as a wrong mask. For PanSt3R v2 the class agrees for only
  52 % of the predicted things (Tab. A5). We repair one kind of error at a time and separate the two (E130a).
- **A trained namer on few unordered photos.** VOIM is the closest pipeline: it needs video, trains
  no namer, and names wide baselines as a weakness. ManyUp trains a linear layer but is given the
  geometry. Ours pools over objects that all views voted on, on predicted geometry (E145a).
- **How much masks could help at best.** No paper gives a bound with true masks. We have one, for a
  correction after the network: true segments remove 19 % of Déjà View's error at depth edges, true
  depth edges without any segments 12 %, SAM 3's segments 4 % (E25b).

Votes of 2D names on feed-forward geometry are *not* new: VOIM does it, and, from its abstract,
[V3DSAM](https://arxiv.org/abs/2611.12452) does it with SAM 3.

## Our choices against the literature

**Votes on the surface: supported.** Pooling in 3D beats the single view wherever it was tested:
EPS3D's student passes its 2D teacher, SIU3R's masks gain 4 points of mIoU from averaging over views
(55.1 to 59.2). Two reservations. Our votes are hard, one class per mask. And VOIM shows how much the
metric decides: it leads over the present classes (42.3 to 32.4) and trails over all (17.0 to 24.9).
Our mIoU averages the classes in the truth *or* the prediction, the stricter kind.

**SAM 3 with a fixed class list: fine for masks, weak for names.** CoCo-SAM3 finds that SAM 3's
scores for different prompts cannot be compared: letting the classes compete with a second model's
help adds 7 points on 2D benchmarks. It never tests the second model alone. Our probe has the same
role. VOIM drops a detector's name that a second model does not confirm: 23.6 against 19.5.

**The DINOv3 probe: supported** (question 1). The price is labelled rooms of each dataset.

**Two stages instead of one network: contested.** For it: on both our val splits our geometry beats
PanSt3R v2's (E158k), and EPS3D, an end-to-end model, gets 13.6 scene PQ on ScanNet++ where PanSt3R
v2 gets 51.3 (VC-PQ, Tab. 1). Against it: Pano3D reaches 56.1 mIoU on ScanNet where its two-stage
control reaches 39.2 (Tab. A2). That control is a 3D network fed with predicted points, not votes of
2D masks, so it does not test our design. But Pano3D also beats PanSt3R clearly on ScanNet++, and we
cannot compare with it yet, as its repository holds no code. "Decoupled beats monolithic" should name PanSt3R
v2.

## Proposed experiments

None has run. Each gets its own issue, and its plan goes into the log first.

**1. Fit the probe on surface segments.** It is fit on lifted objects but names surface segments
(E145a), a mismatch we left in.
- *Source:* our own gap. None of the 14 papers tests segments against masks as training objects, for
  or against; PLOVIS shows that cleaner training labels pay.
- *Expected gain:* small, 0 to 0.02 mIoU, a guess. The ceiling with true names is 0.22 on ScanNet++
  and 0.13 on Hypersim val.
- *Cost:* surface labels and features for about 300 train rooms from cached masks, estimated at an
  hour on the RTX 3080; the fits run on a CPU.
- *Refuted if* the new probe gains less than 0.01 pooled mIoU over the old one on surface segments of
  held-out train rooms (5 folds, both datasets), or the 95 % interval over rooms reaches 0. Val, with
  a standard error near 0.012 on ScanNet++, is too small to decide this and is read once.

**2. Weight classes alike on Hypersim.** Its probe still weights objects by area (E136a).
- *Source:* E136d, CAMFusion.
- *Expected gain:* less than the 0.08 pooled mIoU it brought on ScanNet++ train, since Hypersim has
  40 classes instead of 87 and its probe already beats SAM 3's names.
- *Cost:* under an hour on a CPU, the features are cached. The cheapest of the three.
- *Refuted if* the gain over area weights, cross-validated on the 152 train rooms with E136d's rule
  for the penalty, is under 0.01 pooled mIoU or its 95 % interval reaches 0.

**3. Let the probe vote softly.** Each linked mask votes with the probe's distribution instead of one
class.
- *Source:* VOIM; Robust Fusion points the other way.
- *Expected gain:* 0 to 0.01. With hard votes, naming before the vote only tied with naming after it
  (0.4845 against 0.4840, mean of mIoU and PQ on dev, E145a).
- *Cost:* a change to the data term, then minutes on the 8 dev rooms.
- *Refuted if* it is not at least 0.005 above naming after the vote on dev, E145a's margin.

Order: 2, 1, 3. The second settles the weighting that the first then uses.

**Considered and left out.**
- *Synonyms per class for SAM 3* (59.3 to 59.8 instead of 53.3 in CoCo-SAM3, Tab. 3): several times
  the prompts, while SAM 3 is already three quarters of our run time, and the probe replaces the names.
- *Weighting views by mask area* (22.5 against 19.9 mIoU for plain averaging in PE3R, Tab. 6): our
  mean over pixels already does it.
- *Learned fusion of views:* loses to averaging unless trained with care (CAMFusion).
- *VC-PQ on its public view sets:* the fairest comparison with PanSt3R v2 on few unordered photos.
  But it uses all 50 ScanNet++ validation scenes, and 25 of those are our `test`. It belongs to the
  final reading ([#149](https://github.com/peter-hofinger/semantic-3d-refinement/issues/149)).
