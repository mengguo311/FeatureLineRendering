# Botanical wind and ink

The wind table uses 16 evenly spaced phases of the lively breeze. Distances are in source world units. Attachment drift measures motion relative to the rest petiole offset transported by its recorded stem node. Absolute gap measures distance to that node. Violations sum reloaded Gaussian constraint failures across all measured frames.

| Species | Rig | Attachment max | Attachment mean | Absolute gap max | Fork max | Support max | All / free radius–angle ρ | Arc drift max % | Flutter ratio | Violations | Line tracking max | Step ms | Raster ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ficus | legacy | 0.116630 | 0.009500 | 0.318298 | 0.000000 | 0.000000 | -0.225 / -0.225 | 19.31341 | 1.15 | 2548346 | 0 | 2345.1 | 24.8 |
| ficus | coupled | 0.000000 | 0.000000 | 0.238819 | 0.000000 | 0.000000 | -0.390 / -0.390 | 0.00000 | 4.36 | 0 | 0 | 6140.6 | 24.6 |
| brassica | legacy | 0.132528 | 0.003838 | 0.577115 | 0.000000 | 0.000000 | 0.027 / 0.084 | 22.73706 | 1.30 | 1170390 | 0 | 1848.8 | 19.4 |
| brassica | coupled | 0.000000 | 0.000000 | 0.565124 | 0.000000 | 0.000000 | -0.157 / -0.120 | 0.00000 | 6.12 | 0 | 0 | 5318.9 | 20.1 |
| cotton_rose | legacy | 0.106674 | 0.003723 | 0.351845 | 0.000000 | 0.000000 | -0.145 / -0.145 | 11.38705 | 1.66 | 235052 | 0 | 585.4 | 10.7 |
| cotton_rose | coupled | 0.000000 | 0.000000 | 0.323521 | 0.000000 | 0.000000 | -0.169 / -0.169 | 0.00000 | 5.68 | 0 | 0 | 3141.2 | 11.4 |
| rubber_tree | legacy | 0.040055 | 0.002176 | 0.202793 | 0.000000 | 0.000000 | -0.122 / -0.022 | 10.58327 | 1.04 | 319433 | 0 | 641.0 | 12.1 |
| rubber_tree | coupled | 0.000000 | 0.000000 | 0.183587 | 0.000000 | 0.000000 | -0.454 / -0.277 | 0.00000 | 3.82 | 0 | 0 | 3184.3 | 12.2 |
| bonsai | legacy | 0.030055 | 0.002057 | 0.650958 | 0.000000 | 0.000000 | 0.496 / -0.165 | 6.46055 | 1.20 | 374081 | 0 | 794.7 | 10.8 |
| bonsai | coupled | 0.000000 | 0.000000 | 0.650958 | 0.000000 | 0.000000 | 0.424 / -0.710 | 0.00000 | 6.46 | 0 | 0 | 1449.1 | 10.6 |
| flowers | legacy | 0.100217 | 0.002408 | 0.839712 | 0.000000 | 0.000000 | -0.062 / 0.142 | 17.57484 | 1.20 | 750588 | 0 | 1585.6 | 20.5 |
| flowers | coupled | 0.000000 | 0.000000 | 0.839652 | 0.000000 | 0.000000 | 0.073 / -0.302 | 0.00000 | 5.44 | 0 | 0 | 2071.6 | 20.6 |

Cyclic temporal means use 12 adjacent pairs, including the loop closure. Both methods share the herbarium wash and posed Gaussian correspondence flow. The Canny competitor draws per-frame edges from the photorealistic image. Foreground alpha must exceed 0.35 in both warped views.

| Species | L1 3D / Canny ↓ | Ink IoU 3D / Canny ↑ | PSNR dB 3D / Canny ↑ | Herbarium / Gongbi vein splats | Sumi / oil vein splats | Impasto violations |
|---|---:|---:|---:|---:|---:|---:|
| ficus | 0.1080 / 0.1602 | 0.6752 / 0.3526 | 14.7162 / 11.5674 | 124923 / 163170 | 0 / 0 | 0 |
| brassica | 0.1148 / 0.1575 | 0.5788 / 0.2588 | 14.7754 / 12.1997 | 167724 / 219634 | 0 / 0 | 0 |
| cotton_rose | 0.1073 / 0.1594 | 0.5251 / 0.3079 | 14.5668 / 11.6113 | 29528 / 38946 | 0 / 0 | 0 |
| rubber_tree | 0.0609 / 0.1291 | 0.4759 / 0.3526 | 17.7673 / 13.1962 | 59464 / 78823 | 0 / 0 | 0 |
| bonsai | 0.0361 / 0.0790 | 0.8517 / 0.5850 | 20.3179 / 14.7114 | 42766 / 56306 | 0 / 0 | 0 |
| flowers | 0.0141 / 0.0356 | 0.9478 / 0.8277 | 25.5106 / 18.5398 | 121213 / 158493 | 0 / 0 | 0 |

Flutter is the mean material-point displacement when switching vortex shedding on and off at the same phase, averaged per organ rim or midrib before forming the ratio. Radius/angle is the mean frame-wise Spearman coefficient for the observed rotation of each posed edge relative to its parent frame, measured identically for both rigs. All-edge correlations include grounded support. Free-edge correlations use the same subset for both methods and exclude chains fixed by basal charts. Sub-picoradian angles are tied at zero. The JSON also records the coupled command-angle correlation. The step timing includes diagnostics, material tracers and covariance certification. GPU raster timing includes transfers. The species runs shared GPU 0.

The baseline reconstructs PCA axes and seeded organ suppleness from the v07 geometry. Source skeleton-to-blade offsets remain present in both methods. Grounded support contributes to foreground temporal scores. The angular budgets apply to the branch controller; the fitted station spacing and smooth collars determine realized angles.
