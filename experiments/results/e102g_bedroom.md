# E102g: Bedroom `ai_006_007_cam_00` baseline comparison (20 views, 378 x 504)

## Pose & focal comparison against GT

| Method | Registered | Camera centre RMSE (cm) | Median (cm) | Rotation err (deg) | Focal fx (px) |
|---|---|---|---|---|---|
| GT (Hypersim) | 20 / 20 | 0.00 | 0.00 | 0.00 | 436.5 |
| Déjà View (K=16) | 20 / 20 | 2.01 | 1.62 | 0.48 | 438.6 |
| GLUEMAP (Pi3, sparse SfM) | 20 / 20 | 1.55 | 0.94 | 0.20 | 434.8 |

## Point cloud metrics (GT metric frame, cm)

| Method | Alignment | Points | Accuracy (cm) | Completeness (cm) | Chamfer (cm) |
|---|---|---|---|---|---|
| Déjà View (100%) | per-output Umeyama | 3,810,240 | 2.520 | 1.172 | 1.846 |
| Déjà View (conf top 70%) | per-output Umeyama | 2,667,168 | 1.901 | 4.147 | 3.024 |
| Déjà View (conf top 50%) | per-output Umeyama | 1,905,120 | 1.722 | 10.865 | 6.293 |
| GLUEMAP (sparse SfM) | camera-centre Umeyama | 9,103 | 3.266 (med 0.922) | 31.619 | 17.442 |
