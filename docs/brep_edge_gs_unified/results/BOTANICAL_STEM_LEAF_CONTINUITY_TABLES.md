# Botanical contact under wind

Each cell compares 32bc3dd → coupled wind. Each pair contributes its largest increase in distance over 48 equally spaced phases. Percentiles run over those per-pair peaks. Units are median nearest-neighbor spacings among active splats. Counts cover distinct pairs with rest distance below 3.5 spacings.

## Surface separation

| Plant | Stem–leaf max | Stem–leaf p95 | Leaf–leaf max | Chain max | Stem–stem max | Support max | Within leaf max |
|---|---:|---:|---:|---:|---:|---:|---:|
| cotton_rose | 44.036 → 0.483 | 22.45068 → 0.09933 | 31.488 → 0.453 | 31.488 → 0.453 | 0.050 → 0.509 | 0.000 → 0.000 | 4.668 → 0.633 |
| rubber_tree | 53.810 → 0.607 | 34.26784 → 0.21224 | 51.725 → 0.520 | 51.725 → 0.520 | 0.775 → 0.646 | 5.481 → — | 1.502 → 0.621 |
| brassica | 116.319 → 0.577 | 45.34516 → 0.31250 | 122.307 → 0.691 | 114.307 → 0.691 | 4.977 → 0.570 | 119.989 → 0.000 | 18.357 → 0.655 |
| golden_pothos | 7.183 → 0.735 | 6.02725 → 0.49499 | 60.971 → 0.369 | 60.971 → 0.369 | 0.382 → 0.840 | 0.034 → 0.000 | 5.810 → 1.723 |
| green_pepper | 48.733 → 0.373 | 37.13736 → 0.18040 | 63.949 → 0.666 | 41.388 → 0.461 | 17.190 → 0.366 | 41.388 → — | 8.777 → 1.488 |
| lucky_bamboo | 7.700 → 0.234 | 3.06233 → 0.07040 | 42.679 → 0.705 | 61.841 → 0.705 | 0.650 → 0.307 | 61.841 → — | 1.227 → 0.809 |
| ficus | 76.037 → 0.788 | 3.89262 → 0.40571 | 140.772 → 0.738 | 140.772 → 0.738 | 44.790 → 0.940 | 54.465 → 0.003 | 21.086 → 1.282 |
| white_flag_bush | 31.476 → 0.386 | 14.85386 → 0.20836 | 74.965 → 0.713 | 78.306 → 0.678 | 0.211 → 0.695 | 78.306 → 0.000 | 14.030 → 1.047 |

Dashes denote empty boundaries. Each version uses its own material labels. The chain and primary columns use the inferred interfaces. The JSON also evaluates the coupled solution on the original pairs with original labels, including formerly frozen tips.

| Plant | Primary max | Primary p95 | Primary >3 | All p95 | All p99 | All >3 | All max |
|---|---:|---:|---:|---:|---:|---:|---:|
| cotton_rose | 44.036 → 0.417 | 20.63827 → 0.04794 | 25382 → 0 | 0.862 → 0.101 | 15.215 → 0.216 | 30701 → 0 | 44.036 → 0.633 |
| rubber_tree | 53.810 → 0.487 | 36.71161 → 0.19123 | 18260 → 0 | 0.238 → 0.201 | 15.694 → 0.333 | 30015 → 0 | 53.810 → 0.646 |
| brassica | 47.895 → 0.577 | 39.25356 → 0.30852 | 10440 → 0 | 0.305 → 0.211 | 17.822 → 0.318 | 60788 → 0 | 122.307 → 0.691 |
| golden_pothos | 7.183 → 0.735 | 6.04533 → 0.49985 | 172 → 0 | 0.116 → 0.301 | 0.642 → 0.547 | 1204 → 0 | 60.971 → 1.723 |
| green_pepper | 48.733 → 0.373 | 38.10049 → 0.16649 | 1075 → 0 | 0.115 → 0.273 | 1.118 → 0.445 | 1984 → 0 | 63.949 → 1.488 |
| lucky_bamboo | 7.700 → 0.234 | 3.07099 → 0.07040 | 104 → 0 | 0.024 → 0.118 | 0.093 → 0.200 | 1611 → 0 | 61.841 → 0.809 |
| ficus | 55.820 → 0.788 | 2.21786 → 0.40934 | 43 → 0 | 0.055 → 0.317 | 0.317 → 0.477 | 3142 → 0 | 140.772 → 1.282 |
| white_flag_bush | 31.476 → 0.386 | 15.17272 → 0.21317 | 888 → 0 | 0.055 → 0.236 | 5.962 → 0.344 | 8782 → 0 | 78.306 → 1.047 |

The detachment gap measures how far the closest remaining pair on an original attachment lies outside the contact radius. A zero gap can coexist with finite pairwise strain. Support badges in the plate track the original boundary even after the formerly pinned tips begin moving.

## Motion and reloads

Apex retention compares the RMS displacement about each free apex’s loop mean, pooled across apices. Jerk uses normalized third differences of moving fork and apex trajectories. Beam angles and torque lag use the station modes. Section gauges isolate the quiet free blade before contact projection. The posed rib length and Gaussian strain probes use the final field. Median step times exclude initial preparation of the 20 periodic control samples and include concurrent worker load.

| Plant | Apex RMS retained | Jerk | Lag ms | Peak station ° | Peak path ° | Width % | Tilt ° | Min det J | Fast / audited ms | Reload violations / frames |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cotton_rose | 91.61% | 7.21 → 5.26 | 80.47 → 79.55 | 0.25 → 0.25 | 11.00 → 11.00 | 9.68e-14 | 3.13e-13 | 0.8219 | 946 / 1285 | 0 / 96 |
| rubber_tree | 85.77% | 10.17 → 4.62 | 58.69 → 78.74 | 3.89 → 3.89 | 11.03 → 11.03 | 6.77e-14 | 2.44e-13 | 0.7438 | 1014 / 1371 | 0 / 96 |
| brassica | 100.34% | 7.80 → 5.30 | 75.08 → 76.55 | 4.70 → 4.70 | 11.03 → 11.03 | 7.54e-14 | 1.74e-12 | 0.6170 | 2772 / 3525 | 0 / 48 |
| golden_pothos | 72.78% | 7.38 → 6.06 | 79.69 → 79.27 | 3.32 → 3.32 | 11.00 → 11.00 | 1.78e-13 | 6.52e-13 | 0.3201 | 492 / 806 | 0 / 96 |
| green_pepper | 89.21% | 8.70 → 6.27 | 64.29 → 81.24 | 4.02 → 3.22 | 10.98 → 10.97 | 1.92e-13 | 9.51e-13 | 0.5206 | 457 / 834 | 0 / 96 |
| lucky_bamboo | 99.11% | 9.93 → 5.90 | 56.29 → 71.58 | 4.23 → 3.06 | 10.98 → 11.02 | 1.14e-13 | 3.99e-13 | 0.7180 | 698 / 967 | 0 / 96 |
| ficus | 74.15% | 7.60 → 4.44 | 83.89 → 77.15 | 1.11 → 1.52 | 11.01 → 11.02 | 1.36e-13 | 7.15e-13 | 0.4858 | 3164 / 4064 | 0 / 48 |
| white_flag_bush | 98.69% | 8.51 → 5.33 | 62.03 → 69.37 | 1.27 → 3.90 | 11.00 → 11.00 | 1.07e-13 | 4.47e-13 | 0.6419 | 817 / 1148 | 0 / 48 |

Reproduce the release with `source scripts/environment.sh` followed by `"$py" scripts/botanical_contact_release.py`. Set `FFMPEG` to a binary with libx264 if it is absent from PATH. Run with `--assemble` to rebuild the tables from existing contact samples.

## Rest geometry

The graph counts separations at the sampling threshold. A gap between centers need not be a visible hole in overlapping Gaussian footprints. The repair restores optical support along pruned spanning-forest paths. It leaves the source centers intact. For unconnected islands the solver records a virtual attachment across the nearest measured gap. These links do not enter the physical pair statistics.

| Plant | Rows restored | Largest newly separated fragment before → after | Gaps 3.5–6 | Gaps >6 |
|---|---:|---:|---:|---:|
| cotton_rose | 60 | 4 → 1 | 0 | 0 |
| rubber_tree | 32 | 2 → 1 | 0 | 0 |
| brassica | 213 | 181 → 69 | 5 | 1 |
| golden_pothos | 14 | 7 → 7 | 0 | 0 |
| green_pepper | 21 | 25 → 3 | 2 | 1 |
| lucky_bamboo | 22 | 5 → 4 | 0 | 0 |
| ficus | 91 | 23 → 23 | 42 | 62 |
| white_flag_bush | 10 | 5 → 2 | 0 | 0 |

Across 8 plants, 138,227 → 0 pairs exceeded three spacings. The largest separation fell from 140.77 to 1.72. The 624 coupled PLY reloads had 0 violations.
