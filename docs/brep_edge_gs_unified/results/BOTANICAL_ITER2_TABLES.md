# Held-out botanical SH3 benchmark

Each quality cell gives mean PSNR (dB) / SSIM over the full registered held-out roster. Ficus uses original RGB, cotton rose and rubber tree use orbit references, and the other three species use canonical source-model renders.

| Species | Views | Raw | Prior v05 | Botanical v07 |
|---|---:|---:|---:|---:|
| ficus | 5 | 29.86 / 0.9738 | 30.54 / 0.9753 | 29.26 / 0.9660 |
| brassica | 5 | 54.04 / 0.9999 | 44.03 / 0.9985 | 35.43 / 0.9910 |
| cotton_rose | 5 | 119.82 / 1.0000 | 53.16 / 0.9999 | 41.12 / 0.9972 |
| rubber_tree | 5 | 114.92 / 1.0000 | 51.84 / 0.9998 | 38.28 / 0.9958 |
| bonsai | 5 | 66.11 / 1.0000 | 48.63 / 0.9993 | 37.54 / 0.9919 |
| flowers | 5 | 52.23 / 0.9995 | 45.18 / 0.9986 | 36.62 / 0.9920 |

The paired 8× profile cells give gradient P90 / width (px) / soft-alpha halo (%) / core gap pixels. All three models share the raw-defined organ band and valid profiles. A core gap is a pixel with rendered alpha below 0.15 inside the 5×5-eroded raw alpha > 0.95 region. Bonsai and flowers use the prior benchmark’s raw-only crop selection rule because they lack registered crop files.

| Species | Organ | Profiles | Raw | Prior v05 | Botanical v07 |
|---|---|---:|---|---|---|
| ficus | blade | 167 | 0.0463 / 9.69 / 66.89 / 0 | 0.0465 / 9.72 / 66.40 / 0 | 0.0497 / 7.29 / 42.55 / 0 |
| ficus | bark | 37 | 0.0510 / 12.52 / 67.93 / 0 | 0.0485 / 8.97 / 46.63 / 0 | 0.0456 / 9.57 / 35.20 / 0 |
| brassica | blade | 63 | 0.0674 / 8.83 / 48.26 / 0 | 0.0688 / 8.83 / 48.42 / 0 | 0.0700 / 5.29 / 38.62 / 0 |
| brassica | bark | 143 | 0.0704 / 8.22 / 43.82 / 0 | 0.0726 / 8.23 / 43.94 / 0 | 0.0730 / 7.99 / 39.86 / 0 |
| cotton_rose | blade | 65 | 0.0820 / 6.01 / 33.14 / 0 | 0.0821 / 6.01 / 32.99 / 0 | 0.1001 / 2.99 / 15.83 / 0 |
| cotton_rose | bark | 165 | 0.0771 / 4.43 / 26.02 / 0 | 0.0779 / 4.22 / 25.96 / 0 | 0.0789 / 4.19 / 24.90 / 0 |
| rubber_tree | blade | 55 | 0.0558 / 9.71 / 36.42 / 0 | 0.0563 / 9.97 / 37.09 / 0 | 0.0724 / 3.83 / 17.66 / 0 |
| rubber_tree | bark | 74 | 0.0422 / 8.34 / 18.28 / 0 | 0.0437 / 8.15 / 18.53 / 0 | 0.0466 / 5.73 / 12.47 / 0 |
| bonsai | blade | 7 | 0.0549 / 9.30 / 17.31 / 0 | 0.0562 / 7.32 / 17.36 / 0 | 0.0600 / 7.08 / 11.47 / 0 |
| bonsai | bark | 23 | 0.0467 / 8.19 / 12.52 / 0 | 0.0476 / 8.23 / 13.24 / 0 | 0.0470 / 8.88 / 13.68 / 0 |
| flowers | blade | 131 | 0.0938 / 8.69 / 49.95 / 0 | 0.0977 / 8.41 / 50.62 / 0 | 0.0969 / 4.64 / 31.31 / 0 |
| flowers | bark | 29 | 0.0717 / 7.44 / 9.28 / 0 | 0.0715 / 7.41 / 9.23 / 0 | 0.0716 / 6.92 / 7.97 / 0 |

Frozen percentage compares all standard float32 SH3 vertex fields against source rows. For inputs with a filter_3D field the reference folds that filter into the standard scales and opacity once. Counts of clamped rows include M2 children.

| Species | Frozen % of source | Margin | Sheet | Stem clamped / bound | Leaf fringe | Violations margin/sheet/stem/centerline | 28° fork gap | Intra-leaf RMSE | Posed violations | Held-out v07 gap pixels |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| ficus | 55.398 | 153368 | 17963 | 5111 / 16183 | 2956 | 0/0/0/0 | 0.00000 | 3.64e-09 | 0 | 0 |
| brassica | 75.411 | 63889 | 19218 | 3257 / 9885 | 3040 | 0/0/0/0 | 0.00000 | 3.99e-09 | 0 | 0 |
| cotton_rose | 82.515 | 14249 | 2502 | 6660 / 23846 | 462 | 0/0/0/0 | 0.00000 | 3.31e-08 | 0 | 0 |
| rubber_tree | 85.176 | 16193 | 4780 | 4789 / 13683 | 506 | 0/0/0/0 | 0.00000 | 2.44e-08 | 0 | 0 |
| bonsai | 81.391 | 24450 | 9278 | 702 / 1702 | 740 | 0/0/0/0 | 0.00000 | 1.50e-09 | 0 | 0 |
| flowers | 82.308 | 52876 | 16222 | 573 / 1934 | 3649 | 0/0/0/0 | 0.00000 | 5.15e-09 | 0 | 0 |

## Optical target checks

- Blade, lower halo than both baselines in 6/6 species.
- Blade, narrower width than both baselines in 6/6 species.
- Bark, lower halo than both baselines in 5/6 species. Exceptions include bonsai.
- Bark, narrower width than both baselines in 4/6 species. Exceptions include ficus, bonsai.
