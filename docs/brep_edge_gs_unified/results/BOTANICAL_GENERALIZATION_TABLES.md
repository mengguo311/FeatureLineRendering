# Zero-shot botanical audit

Raw PLY references are held-out renders of the source model. Garden uses registered source-model views and a published stem graph. Perceived leaves count freeform patches. Optical cells give P90 gradient / 10–90% width (px) / soft halo (%) / core gap pixels. A dash denotes unavailable evidence.

## Organ geometry and held-out edges

| Species | Gaussians | Limbs | Cycles | Leaves | Closed % | Anchored % | Petiole gap | Lateral gap | Overshoot % | P@2 | R@2 | F1@2 | F1@3 | Dist px |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| green_pepper | 47340 | 16 | 0 | 13 | 100 | 100 | 0 | 0 | 0 | 0.6517 | 0.6274 | 0.6393 | 0.7232 | 3.265 |
| golden_pothos | 54479 | 24 | 0 | 10 | 100 | 100 | 0 | 0 | 0 | 0.7392 | 0.7987 | 0.7678 | 0.8502 | 2.267 |
| white_flag_bush | 98828 | 34 | 0 | 36 | 100 | 100 | 0 | 0 | 0 | 0.8248 | 0.8095 | 0.8171 | 0.8964 | 1.303 |
| lucky_bamboo | 79091 | 21 | 0 | 22 | 100 | 100 | 0 | 0 | 0 | 0.8377 | 0.6394 | 0.7252 | 0.8168 | 1.195 |
| black_pearl_pepper | 81393 | 27 | 0 | 16 | 100 | 100 | 0 | 0 | 0 | 0.7871 | 0.6075 | 0.6857 | 0.7874 | 1.734 |
| ruby_leaf | 34046 | 11 | 0 | 7 | 100 | 100 | 0 | 0 | 0 | 0.6324 | 0.6005 | 0.616 | 0.7224 | 3.335 |
| blueberry | 53668 | 77 | 0 | 71 | 100 | 100 | 0 | 0 | 0 | 0.7086 | 0.3876 | 0.5011 | 0.6108 | 1.817 |
| garden | 83439 | 4 | 0 | 70 | 100 | 100 | 0 | 0 | 0 | 0.755 | 0.6656 | 0.7075 | 0.7988 | 1.945 |

## Reloaded dual-axis SH3

| Species | Frozen % | SSIM | PSNR | Margin/sheet/center/stem | Blade raw | Blade v07 | Bark raw | Bark v07 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| green_pepper | 65.91 | 0.9964 | 38.91 | 0/0/0/0 | 0.05732/12.27/65.94/0 | 0.06553/7.848/51.22/0 | 0.0569/9.305/53.23/0 | 0.05842/7.501/53.79/0 |
| golden_pothos | 71.22 | 0.9974 | 42.8 | 0/0/0/0 | 0.04044/10.57/68.33/0 | 0.0438/6.183/62.21/0 | 0.06795/8.382/41.69/0 | 0.07065/6.98/37.31/0 |
| white_flag_bush | 74.48 | 0.9976 | 40.98 | 0/0/0/0 | 0.02888/9.556/9.82/0 | 0.02554/5.115/5.96/0 | 0.1251/5.056/29.32/0 | 0.125/4.941/29.09/0 |
| lucky_bamboo | 72.67 | 0.9964 | 40.65 | 0/0/0/0 | 0.06819/6.433/63.62/0 | 0.07956/2.755/33.97/0 | 0.09139/5.705/44.01/0 | 0.09245/6.2/43.24/0 |
| black_pearl_pepper | 72.33 | 0.9968 | 40.06 | 0/0/0/0 | 0.08659/6.632/28.59/0 | 0.09142/3.096/18.69/0 | 0.1141/5.786/40.63/0 | 0.1132/5.781/40.73/0 |
| ruby_leaf | 65.62 | 0.9954 | 39.24 | 0/0/0/0 | 0.0398/13.42/74.84/0 | 0.05608/7.102/47.01/0 | 0.05925/12.26/70.06/0 | 0.05921/11.14/66.89/0 |
| blueberry | 82.5 | 0.9945 | 37.74 | 0/0/0/0 | 0.0373/14.15/81.43/0 | 0.04763/8.361/37.12/0 | 0.03553/15.36/92.55/0 | 0.03671/14.03/88.01/0 |
| garden | 76 | 0.993 | 34.03 | 0/0/0/0 | 0.06582/6.725/8.904/0 | 0.068/6.889/8.965/0 | 0.06294/6.708/12.59/0 | 0.06555/4.732/9.11/0 |

## Wind (legacy/coupled) and temporal NPR (3D/Canny)

| Species | Slip | Fork gap | Support drift | Arc drift % | Flutter | Violations | L1 | Ink IoU | PSNR | Sumi/impasto veins | Impasto violations |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| green_pepper | 0.05092/0 | 0/0 | 0/0 | 11.55/4.441e-13 | 1.146/2.963 | 336942/0 | 0.03911/0.07319 | 0.6006/0.3955 | 20.84/15.95 | 0/0 | 0 |
| golden_pothos | 0.1964/0 | 0/0 | 0/0 | 15.5/3.109e-13 | 1.031/4.005 | 292411/0 | 0.07959/0.1217 | 0.3399/0.1707 | 16.18/12.59 | 0/0 | 0 |
| white_flag_bush | 0.09251/1.11e-16 | 0/0 | 0/0 | 16.89/2.776e-13 | 1.251/4.428 | 497780/0 | 0.07991/0.1284 | 0.5834/0.3847 | 16.25/12.72 | 0/0 | 0 |
| lucky_bamboo | 0.2173/1.11e-16 | 0/0 | 0/0 | 12.75/2.22e-13 | 1.104/3.15 | 362728/0 | 0.05271/0.1496 | 0.5773/0.3654 | 19/12.15 | 0/0 | 0 |
| black_pearl_pepper | 0.1165/0 | 0/0 | 0/0 | 9.877/2.665e-13 | 1.051/3.658 | 411168/0 | 0.08112/0.1559 | 0.4674/0.2515 | 17.1/12.54 | 0/0 | 0 |
| ruby_leaf | 0.07403/0 | 0/0 | 0/0 | 12.39/1.11e-13 | 1.112/4.017 | 203183/0 | 0.07302/0.1447 | 0.4296/0.242 | 17.92/12.73 | 0/0 | 0 |
| blueberry | 0.3897/0 | 0/0 | 0/0 | 18.27/2.776e-13 | 1.143/5.913 | 150573/0 | 0.07077/0.09006 | 0.3695/0.1874 | 17.37/14.84 | 0/0 | 0 |
| garden | 0.05864/0 | 0/0 | 0/0 | 15.37/3.664e-13 | 1.052/3.553 | 259913/0 | 0.02566/0.06954 | 0.9279/0.6488 | 22.49/15.5 | 0/0 | 0 |

The registered Garden reference shows an isolated pot on white. Its scores cover the registered plant crop. All seven raw models share the same geometry-derived orbit and stem settings. The orientation estimator was revised after inspecting these inputs. The final run measures a shared configuration on previously unseen assets, with no per-specimen settings. The experiment lacks independent ground truth for the anatomical counts and wind field.

The frozen denominator is all original rows. For inputs with filter_3D the byte comparison uses their stock SH3 representation after filter folding. The wind table sums violations over 16 PLY reloads per method. Slip is displacement from the transported rest attachment. The optical columns use the first measurable matched crop from the held-out views.

The organ plate renders the stored 3D curves. The NPR renderer tapers ink opacity with the posed Gaussian surface alpha and breaks strokes between independently moving materials. It uses the current render for coverage.

After inspection found vessel edges in the initial Blueberry and Garden blade crops, the blade selector was restricted to visible points in the upper 30% of active center heights. This shared crop rule uses raw geometry and opacity. The table below reports the unrestricted measurements from the same run.
At 8×, 7 of 8 measured crown contours narrowed.
The garden crop measured 6.72 px before clamping and 6.89 px after clamping.

## Original unrestricted patch selection

| Species | Raw P90 / width / halo % / gaps | v07 P90 / width / halo % / gaps |
|---|---:|---:|
| green_pepper | 0.06688/8.474/55.96/0 | 0.06688/8.474/55.96/0 |
| golden_pothos | 0.06825/9.844/53.94/0 | 0.06603/5.211/30.97/0 |
| white_flag_bush | 0.06665/5.593/38.82/0 | 0.06556/4.538/35.19/0 |
| lucky_bamboo | 0.06819/6.433/63.62/0 | 0.07956/2.755/33.97/0 |
| black_pearl_pepper | 0.1167/4.858/36/0 | 0.1263/4.612/32.77/0 |
| ruby_leaf | 0.06932/13.86/46.19/0 | 0.07109/13.86/45.61/0 |
| blueberry | 0.0373/14.15/81.43/0 | 0.04763/8.361/37.12/0 |
| garden | 0.03421/7.062/30.87/0 | 0.03441/7.751/15.57/0 |

## Detected line classes

| Species | Margin / rim | Stem contour | Primary midrib | Lateral vein | Fold / crease |
|---|---:|---:|---:|---:|---:|
| green_pepper | 65 | 32 | 14 | 90 | 0 |
| golden_pothos | 44 | 48 | 11 | 75 | 0 |
| white_flag_bush | 76 | 68 | 37 | 253 | 0 |
| lucky_bamboo | 43 | 42 | 22 | 166 | 0 |
| black_pearl_pepper | 54 | 54 | 16 | 115 | 0 |
| ruby_leaf | 21 | 22 | 7 | 61 | 0 |
| blueberry | 294 | 154 | 72 | 442 | 0 |
| garden | 313 | 8 | 70 | 302 | 37 |
