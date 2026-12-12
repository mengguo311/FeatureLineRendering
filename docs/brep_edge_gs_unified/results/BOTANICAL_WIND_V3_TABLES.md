# Botanical wind v2 and v3

48 equally spaced phases cover a four-second physical cycle. Each paired cell shows v2 → v3.

| Specimen | Jerk mean | Jerk P95 | Peak kink ° | Limb concentration | Peak path ° | Width error % | Frame tilt ° |
|---|---:|---:|---:|---:|---:|---:|---:|
| cotton_rose | 38.90 → 5.26 | 90.78 → 14.70 | 22.00 → 0.25 | 40.21 → 23.34 | 124.94 → 11.00 | 0.000000 → 0.000000 | 3.31 → 0.00 |
| rubber_tree | 64.36 → 4.62 | 198.27 → 12.97 | 22.00 → 3.89 | 41.89 → 23.73 | 126.25 → 11.03 | 0.000000 → 0.000000 | 2.03 → 0.00 |
| brassica | 69.98 → 5.30 | 231.17 → 14.51 | 22.00 → 4.70 | 64.00 → 26.60 | 88.24 → 11.03 | 0.000000 → 0.000000 | 3.57 → 0.00 |
| golden_pothos | 62.87 → 6.06 | 175.40 → 13.67 | 22.00 → 3.32 | 16.41 → 5.39 | 131.57 → 11.00 | 0.000000 → 0.000000 | 3.12 → 0.00 |
| green_pepper | 70.78 → 6.27 | 239.52 → 18.17 | 22.00 → 3.22 | 3.88 → 4.28 | 75.20 → 10.97 | 0.000000 → 0.000000 | 2.80 → 0.00 |
| lucky_bamboo | 60.66 → 5.90 | 221.84 → 16.19 | 22.00 → 3.06 | 6.66 → 2.65 | 68.28 → 11.02 | 0.000000 → 0.000000 | 2.57 → 0.00 |

| Specimen | Local torque lag ms | Gust to basal ms | Gust to branch tip ms | Gust to leaf tip ms | Mean radius ρ | Flutter ratio | Reload violations |
|---|---:|---:|---:|---:|---:|---:|---:|
| cotton_rose | -0.5 → 79.6 | -101 → 318 | -132 → 303 | -170 → 224 | -0.27 → -0.52 | 5.71 → 3.23 | 0 → 0 |
| rubber_tree | -0.4 → 78.7 | 167 → 281 | -221 → 27 | -228 → -23 | -0.28 → -0.46 | 3.85 → 3.68 | 0 → 0 |
| brassica | -0.2 → 76.6 | -276 → -164 | -134 → 89 | -241 → 20 | -0.40 → -0.50 | 6.13 → 4.26 | 0 → 0 |
| golden_pothos | -0.0 → 79.3 | 170 → 371 | 98 → 353 | 71 → 228 | 0.19 → -0.26 | 3.99 → 3.19 | 0 → 0 |
| green_pepper | -0.2 → 81.2 | 130 → 193 | 455 → 228 | 479 → 256 | -0.38 → -0.14 | 2.97 → 3.10 | 0 → 0 |
| lucky_bamboo | -0.1 → 71.6 | -143 → 194 | -105 → 92 | -30 → 24 | -0.35 → -0.76 | 3.12 → 3.87 | 0 → 0 |

| Specimen | v3 lost-contact gap (world) | Collar gap | Basal drift | Arc drift % | Full step ms (v2 → v3) | v3 fast ms | GPU raster ms (v2 → v3) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cotton_rose | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000001 | 3276 → 1285 | 946 | 11.1 → 48.9 |
| rubber_tree | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 3342 → 1371 | 1014 | 11.9 → 52.8 |
| brassica | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 6226 → 3525 | 2772 | 18.5 → 70.5 |
| golden_pothos | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 661 → 806 | 492 | 8.4 → 45.3 |
| green_pepper | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000001 | 498 → 834 | 457 | 7.6 → 51.4 |
| lucky_bamboo | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 894 → 967 | 698 | 9.8 → 50.4 |

## Measurements

Jerk uses circular centered differences divided by each moving fork or leaf apex’s RMS displacement and Ω³. Kink is the incremental bend at a station. Concentration is the largest peak-to-mean ratio within a multi-station limb. Path angle sums unsigned incremental bends along the largest root-to-tip path.

Local lag is the median signed circular correlation delay between aerodynamic torque and station rotation. Crown-gust lags use downwind displacements averaged over the free organs. They include spatial advection, projection and cancellation. A spatially averaged trajectory may lead the gust at the crown center. Unresolved denotes a stationary trace.

Width and tilt use quiet cross-section probes at mid-segment. Tilt measures loss of orthogonality with the bent tangent. A torsion-only section can preserve width while tilting incorrectly. Flutter is the ratio of cycle-mean margin and midrib displacements from the quiet control.

Times are medians under concurrent offline rendering. MP4 plays one physical cycle in 3 seconds and GIF in 2.4 seconds.
