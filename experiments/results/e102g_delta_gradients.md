# E102g: Shared-unit depth deltas (D - D*, 1:1:1 weight) on `ai_006_007_cam_00`

- Depth scale to metres (`Umeyama`): `2.440176`
- Tangent depth-delta runtime (CPU): `0.288 s` (grazing-gated `|n.r| < 0.05`: `0.0017`)
- Multi-view reprojection runtime (cuda): `0.799 s` (hit share `0.8541`, NaN -> 0)
- Confidence pin fraction: `0.50` (`0.5000` zeroed)

| Gradient (cm) | Subset | p50 | p75 | p90 | p95 | p99 | Sign agree w/ (D - D_gt) |
|---|---|---|---|---|---|---|---|
| delta_x = D - D_x* (cm) | 0.998 | 0.1253 | 0.2938 | 0.6780 | 1.3780 | 8.6151 | 0.5057 |
| delta_y = D - D_y* (cm) | 0.998 | 0.1208 | 0.2778 | 0.7100 | 1.6703 | 8.9323 | 0.5123 |
| g_mv = D - z_reproj (cm) | 0.854 | 1.0812 | 2.7577 | 6.8530 | 20.6380 | 138.7514 | 0.5641 |
| g_comb (1:1:1, unpinned, cm) | 0.500 | 1.2548 | 3.4851 | 9.0774 | 21.9233 | 135.2738 | 0.5859 |
