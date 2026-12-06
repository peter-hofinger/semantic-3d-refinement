# E102a: edge-aware photometric bundle adjustment of Déjà View, Hypersim dev (issue #102)

Chamfer in cm, one Umeyama Sim(3) per output on the pixels with ground truth
(`src/evaluation/labeled.py`, as `scene_eval`); 20 views at 378 x 504, Déjà View K = 16.
Run `runs/e102a_photo_ba-20261206-141432`, config `configs/e102a_photo_ba.yaml`, code at
954b96d plus this change. Ratio = Chamfer over Déjà View's (clamped to the method's
output range [0.06, 9.9] m, which changes nothing on these scenes). Mean = mean of the
three scene Chamfers; ratio mean = mean of the three ratios (geometric mean in brackets).

| row | living room ai_010_007 | bedroom ai_006_007 | lobby ai_044_001 | mean | acc | comp | ratio mean (geo) |
|---|---|---|---|---|---|---|---|
| Déjà View | 1.601 | 1.846 | 7.053 | 3.500 | 4.675 | 2.324 | 1 |
| Photometric only (poses, focal) | 4.242 | 1.926 | 7.166 | 4.445 | 6.290 | 2.599 | 1.570 (1.411) |
| + per-segment scale | 4.200 | 1.982 | 7.071 | 4.417 | 6.262 | 2.573 | 1.567 (1.413) |
| + dense residual, tangent | 2.334 | 1.858 | 6.851 | 3.681 | 5.031 | 2.331 | 1.145 (1.126) |
| **+ edge term (the method)** | 2.393 | 1.828 | 6.378 | 3.533 | 4.891 | 2.175 | 1.130 (1.102) |
| Method, SAM 3 segments | 2.362 | 1.833 | 6.351 | 3.515 | 4.881 | 2.150 | 1.123 (1.097) |
| Method, no semantics (one scale per view) | 2.309 | 1.831 | 6.372 | 3.504 | 4.855 | 2.153 | 1.113 (1.089) |
| Method, poses frozen (focal free) | 1.769 | 1.816 | 6.351 | 3.312 | 4.521 | 2.103 | 0.996 (0.993) |
| Method, poses and focal frozen | 1.733 | 1.795 | 6.338 | 3.289 | 4.500 | 2.077 | 0.984 (0.982) |

Refinement time per scene (20 views, RTX 3080, the scoring processes running): 16-20 s.
A first run of the same config without the two frozen rows: the method 2.386 / 1.831 /
6.367 (3.528), i.e. GPU non-determinism moves a scene by at most 0.011 cm.

## Checks (`experiments/scripts/e102a_checks.py`)

```
ai_006_007_cam_00: photometric energy at Déjà View: 0.4181
ai_006_007_cam_00: photometric energy at ground truth: 0.3918
ai_010_007_cam_00: photometric energy at Déjà View: 0.3350
ai_010_007_cam_00: photometric energy at ground truth: 0.3319
bedroom, ours against the reference photo_ba at ce70e8b on the same tensors:
snapped share: reference 0.08132, ours 0.08132
energy raw: reference 0.41808, ours 0.41808
energy final: reference 0.38102, ours 0.38118
segment table equal: True
depth relative difference: mean 0.0024, max 0.337
depth change against Déjà View, reference 0.0112, ours 0.0112
pose max abs difference 0.0021 m, intrinsics 0.003 px
```
