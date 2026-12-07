# E102g: Normals vs GT depth (`ai_006_007_cam_00`, 20 views, interior valid pixels)

- DSINE `to_world` signs: `['negated']`
- MoGe-3 `to_world` signs: `['as_is']`
- PPD scale reference (`to_metre`): `2.060120`

| Method | Views | Median (deg) | 75% (deg) | 90% (deg) | Share > 30 deg |
|---|---|---|---|---|---|
| Déjà View (closer-neighbor) | all 20 | 11.60 | 22.54 | 45.68 | 0.172 |
| Déjà View (closer-neighbor) | 18, 0, 12, 6 | 13.47 | 26.72 | 56.39 | 0.218 |
| DSINE | all 20 | 8.23 | 14.71 | 33.22 | 0.112 |
| DSINE | 18, 0, 12, 6 | 8.49 | 16.41 | 41.78 | 0.147 |
| MoGe-3 | all 20 | 6.93 | 11.94 | 19.32 | 0.046 |
| MoGe-3 | 18, 0, 12, 6 | 7.18 | 12.08 | 19.92 | 0.052 |
| PPD (fitted to Déjà View) | all 20 | 22.68 | 40.51 | 61.62 | 0.380 |
| PPD (fitted to Déjà View) | 18, 0, 12, 6 | 24.51 | 43.52 | 65.63 | 0.414 |
| PPD (fitted to GT, oracle) | all 20 | 22.64 | 40.47 | 61.56 | 0.379 |
| PPD (fitted to GT, oracle) | 18, 0, 12, 6 | 24.64 | 43.71 | 65.74 | 0.416 |
