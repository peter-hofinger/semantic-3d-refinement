# E102g: Tangent & multi-view gradients (`ai_006_007_cam_00`, 20 views, 378 x 504)

- Depth scale to metres (`Umeyama`): `2.440176`
- Tangent gradients runtime (CPU autograd): `0.784 s`
- Multi-view gradient runtime (cuda): `0.784 s`
- Multi-view hit share (non-NaN pixels): `0.8541` (`0.1459` NaN -> 0)
- Confidence pin fraction: `0.50` (exact share `0.5000`)
- Balance weight `lambda_t`: `7.534827e-04 m^2`

| Gradient | Subset | p50 | p75 | p90 | p95 | p99 | Sign agree w/ (D - D_gt) |
|---|---|---|---|---|---|---|---|
| g_x (m^-1) | 1.000 | 11.0253 | 29.1517 | 60.7574 | 93.6027 | 220.6289 | 0.5093 |
| g_y (m^-1) | 1.000 | 9.5191 | 25.3658 | 50.9467 | 79.3555 | 193.3886 | 0.5105 |
| g_x + g_y (m^-1) | 0.500 | 16.3618 | 38.0797 | 67.9703 | 92.1118 | 164.0719 | 0.5145 |
| g_mv (cm) | 0.854 | 1.0812 | 2.7577 | 6.8530 | 20.6380 | 138.7514 | 0.5641 |
| g_mv (cm, unpinned & hit) | 0.449 | 1.2328 | 3.3827 | 8.5115 | 20.6650 | 127.6370 | 0.5944 |
| g_comb (cm, unpinned) | 0.500 | 2.3962 | 5.0622 | 10.0539 | 19.3265 | 117.8441 | 0.5675 |
