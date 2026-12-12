# Botanical line assets · Iteration 1

Five held-out views per species. Optical scores are pooled over pixels. A dash denotes an empty prediction.

| Species | Version | Curves | Short | P@2 | R@2 | F1@2 | F1@3 | Mean distance (px) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ficus | v05 | 6292 | 3254 | 0.907 | 0.841 | 0.873 | 0.935 | 0.978 |
| ficus | botanical_v07 | 3840 | 1521 | 0.914 | 0.819 | 0.864 | 0.903 | 0.904 |
| brassica | v05 | 8753 | 4908 | 0.886 | 0.852 | 0.869 | 0.933 | 1.082 |
| brassica | botanical_v07 | 5053 | 1706 | 0.835 | 0.860 | 0.847 | 0.917 | 1.307 |
| cotton_rose | v05 | 0 | 0 | — | 0.000 | 0.000 | 0.000 | — |
| cotton_rose | botanical_v07 | 280 | 14 | 0.790 | 0.859 | 0.823 | 0.884 | 1.759 |
| rubber_tree | v05 | 0 | 0 | — | 0.000 | 0.000 | 0.000 | — |
| rubber_tree | botanical_v07 | 329 | 10 | 0.819 | 0.724 | 0.769 | 0.855 | 1.394 |
| bonsai | v05 | 5078 | 2942 | 0.856 | 0.863 | 0.860 | 0.921 | 1.415 |
| bonsai | botanical_v07 | 2116 | 783 | 0.821 | 0.800 | 0.810 | 0.886 | 1.588 |
| flowers | v05 | 14871 | 8850 | 0.854 | 0.835 | 0.844 | 0.903 | 3.252 |
| flowers | botanical_v07 | 5003 | 1867 | 0.896 | 0.730 | 0.804 | 0.886 | 1.024 |

Organ cells give count / world-space arc length.

| Species | Margin / rim | Stem contour | Primary midrib | Lateral vein | Fold / crease |
|---|---:|---:|---:|---:|---:|
| ficus | 1930 / 183.97 | 16 / 15.64 | 207 / 28.45 | 1551 / 34.66 | 136 / 3.25 |
| brassica | 2804 / 207.32 | 92 / 18.50 | 201 / 29.23 | 1498 / 54.79 | 458 / 13.07 |
| cotton_rose | 40 / 52.79 | 66 / 40.36 | 22 / 11.02 | 152 / 23.01 | 0 / 0.00 |
| rubber_tree | 33 / 57.90 | 78 / 26.37 | 21 / 17.22 | 197 / 35.94 | 0 / 0.00 |
| bonsai | 1489 / 86.31 | 12 / 2.80 | 30 / 6.57 | 267 / 14.13 | 318 / 8.82 |
| flowers | 2872 / 180.28 | 10 / 2.12 | 155 / 22.43 | 1164 / 42.44 | 802 / 20.75 |

| Species | Leaves | Closed % | Anchored % | Petiole gap | Lateral gap | Outside % | Nonbarrier % |
|---|---:|---:|---:|---:|---:|---:|---:|
| ficus | 207 | 100 | 100 | 0 | 0 | 0 | 100 |
| brassica | 201 | 100 | 100 | 0 | 0 | 0 | 100 |
| cotton_rose | 19 | 100 | 100 | 0 | 0 | 0 | 100 |
| rubber_tree | 17 | 100 | 100 | 0 | 0 | 0 | 100 |
| bonsai | 30 | 100 | 100 | 0 | 0 | 0 | 100 |
| flowers | 155 | 100 | 100 | 0 | 0 | 0 | 100 |

The anatomical denominator is the registered freeform patch count. Midrib and lateral counts also include thin residual patches accepted by training-view evidence.

| Species | Additional residual blades | Evaluated reference |
|---|---:|---|
| ficus | 0 | original held-out RGB |
| brassica | 0 | held-out canonical source-model render |
| cotton_rose | 3 | held-out orbit RGB |
| rubber_tree | 4 | held-out orbit RGB |
| bonsai | 0 | held-out canonical source-model render |
| flowers | 0 | held-out canonical source-model render |

Containment is measured in each blade’s tangent plane. The JSON report includes the maximum length of any exterior polyline segment as well as the sample overshoot rate. The detail panel shows one identified blade in the first held-out view of each species.
