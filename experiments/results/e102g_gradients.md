# E102g: Tangent & multi-view gradients (`ai_006_007_cam_00`, 20 views, 378 x 504)

- Depth scale to metres (`Umeyama`): `2.440176`
- Tangent gradients runtime (CPU autograd): `0.778 s`
- Multi-view reprojection runtime (cuda): `0.769 s`
- Multi-view 3D-NN runtime (CPU cKDTree k=2): `1.040 s`
- Multi-view reprojection hit share (non-NaN pixels): `0.8541` (`0.1459` NaN -> 0)
- Multi-view 3D-NN other-view share: `0.4528` (`0.5472` same-view -> 0)
- Confidence pin fraction: `0.50` (exact share `0.5000`)
- Balance weight `lambda_t`: `7.534827e-04 m^2`

| Gradient | Subset | p50 | p75 | p90 | p95 | p99 | Sign agree w/ (D - D_gt) |
|---|---|---|---|---|---|---|---|
| g_x (m^-1) | 1.000 | 11.0253 | 29.1517 | 60.7574 | 93.6027 | 220.6289 | 0.5093 |
| g_y (m^-1) | 1.000 | 9.5191 | 25.3658 | 50.9467 | 79.3555 | 193.3886 | 0.5105 |
| g_x + g_y (m^-1) | 0.500 | 16.3618 | 38.0797 | 67.9703 | 92.1118 | 164.0719 | 0.5145 |
| g_mv (cm) | 0.854 | 1.0812 | 2.7577 | 6.8530 | 20.6380 | 138.7514 | 0.5641 |
| g_mv (cm, unpinned & hit) | 0.449 | 1.2328 | 3.3827 | 8.5115 | 20.6650 | 127.6370 | 0.5944 |
| g_nn (cm, other-view hits) | 0.453 | 0.2293 | 0.4121 | 0.6194 | 0.7593 | 1.0762 | 0.5169 |
| g_nn (cm, unpinned & other-view) | 0.252 | 0.2734 | 0.4791 | 0.7062 | 0.8580 | 1.2616 | 0.5258 |
| g_nn (cm, all) | 1.000 | 0.0000 | 0.2009 | 0.4421 | 0.5984 | 0.9159 | 0.5169 |
| g_comb (cm, unpinned) | 0.500 | 2.3962 | 5.0622 | 10.0539 | 19.3265 | 117.8441 | 0.5675 |
