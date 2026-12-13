# Veins in the Wind

All eight plants use seed 20261129 and 48 phases of the same four-second wind field. One spacing (sp) is the median active nearest-neighbor distance. The measured numbers below use the corrected load hierarchy in all four modes. Historical Sprint 1 values used different station assignments.

M0 uses free organs anchored to their stem station. M1 uses the global quadratic spline with a 20-sample periodic filter. M2 gives each organ its own spline, gain and translational attachment constraint. M3 samples the modal response at the requested phase and integrates rotated rest chords. Its compact collars stop at the midrib. The solver reduces the local angular response when a trial Jacobian approaches a fold.

## Independent impulse

The ratios compare the displacement norms of B and A across 16 offsets within a spline cell. The static probe bends A by −0.04 rad. The impulse probe measures the response at 50/240 seconds. Both probes apply the spatial projection directly, without a periodic playback filter. The two rods share no material sites.

|Gap (sp)|M1 static median|M1 impulse median|M1 maximum|M2 maximum|M3 maximum|
|---:|---:|---:|---:|---:|---:|
|2|0.7845|0.8454|0.9287|0.0000|0.0000|
|4|0.6199|0.7180|0.8638|0.0000|0.0000|
|8|0.3902|0.5242|0.7478|0.0000|0.0000|
|12|0.2420|0.3873|0.6424|0.0000|0.0000|
|16|0.1428|0.2901|0.5417|0.0000|0.0000|
|24|0.0331|0.1686|0.3777|0.0000|0.0000|
|32|0.0003|0.1029|0.2616|0.0000|0.0000|
|48|0.0000|0.0287|0.1299|0.0000|0.0000|

Two sliding contact strips started 4 sp apart. The first impact gave B an angular velocity of 2.66860 rad/s. The minimum gap was 1.048e-12 sp and the final gap was 4.0000 sp after three seconds. See [the 240 Hz trace](collision.csv). Contact is a causal reduced-mode experiment. The random-access periodic plant sweeps have no collision history.

## Independent stiffness sweeps

The impulse test varies the midrib modulus alone. The flutter test varies lateral stiffness alone and measures RMS displacement from the quiet blade. The common midrib ripple is unchanged.

|Modulus|Peak tip (sp)|Measured Hz|Analytic damped Hz|Max strain|Margin RMS (sp)|Rib ripple (sp)|
|---:|---:|---:|---:|---:|---:|---:|
|0.25|19.035|0.545455|0.546026|5.77316e-15|0.0414045|0.0237201|
|1|9.65295|1.09091|1.09205|6.43929e-15|0.023101|0.0237201|
|4|4.83729|2.17899|2.1841|6.88338e-15|0.00835894|0.0237201|

## Final field

Strain and width are absolute percentage errors. Each segment has equal weight unless marked weighted, which uses its rest length. The transverse probes use the v3 fixed-station quiet gauge, spanning half the leaf width. Tilt measures angular error against the final tangent. Off-grid spline queries extend missing cells with the nearest knot. Apex RMS is centered over time. Contrast measures the RMS change of the largest stem-attached blade’s tip between 0.25× and 4× midrib stiffness. Both ratios use M0 as the denominator. Values over 100% include motion inherited down chains and can indicate amplification.

|Plant|Mode|Strain P95|P99|Max|Weighted P95|P99|Max|Width P95|Tilt P95 °|Apex %|Contrast %|Min det J|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|cotton_rose|M0|9.77e-13|1.6875e-12|1.8063e-11|7.9936e-13|1.2879e-12|1.8063e-11|3.7748e-13|0.038437|100|100|0.83144|
|cotton_rose|M1|1.6606|3.2482|9.0441|1.7496|3.3596|9.0441|2.3921|4.0171|92.432|78.127|0.82153|
|cotton_rose|M2|1.487|3.291|6.1532|1.693|3.5179|6.1532|2.012|3.767|81.2|77.347|0.84329|
|cotton_rose|M3|9.77e-13|1.6668e-12|1.8063e-11|7.8826e-13|1.2879e-12|1.8063e-11|5.6621e-13|0.049653|101.5|100|0.73607|
|rubber_tree|M0|9.5479e-13|2.7756e-12|5.0837e-11|6.6613e-13|1.1324e-12|5.0837e-11|1.8041e-13|0.02056|100|100|0.90319|
|rubber_tree|M1|4.3819|7.4505|16.793|4.5135|7.8213|16.793|4.3277|8.0212|86.183|30.72|0.73841|
|rubber_tree|M2|3.896|7.213|11.676|4.1076|7.4524|11.676|3.381|7.7425|72.952|27.669|0.74915|
|rubber_tree|M3|9.4369e-13|2.6784e-12|4.6341e-11|6.5503e-13|1.1102e-12|4.6341e-11|2.4425e-13|0.024355|107.45|100|0.69691|
|brassica|M0|1.7097e-12|3.153e-12|1.2631e-08|1.3101e-12|2.276e-12|1.2631e-08|2.2204e-13|0.054617|100|100|0.65595|
|brassica|M1|5.8756|9.1223|19.702|6.2854|9.7372|19.702|8.5893|9.4453|106.57|30.246|0.62566|
|brassica|M2|2.6831|5.1996|14.492|3.2326|6.2802|14.492|2.9311|4.8212|46.7|59.67|0.76296|
|brassica|M3|1.6875e-12|3.0864e-12|1.2631e-08|1.2879e-12|2.2427e-12|1.2631e-08|2.6645e-13|0.066508|192.78|100|0.65535|
|golden_pothos|M0|2.1982e-12|4.7472e-12|2.0761e-11|9.6589e-13|1.9318e-12|2.0761e-11|8.5487e-13|0.047432|100|100|0.79924|
|golden_pothos|M1|11.567|17.087|51.937|11.777|18.717|51.937|10.976|12.244|60.609|48.317|0.21807|
|golden_pothos|M2|4.0419|8.8277|38.446|5.1231|11.566|38.446|4.0269|8.5878|39.174|43.371|0.4976|
|golden_pothos|M3|2.2871e-12|5.0463e-12|3.4039e-11|9.1038e-13|1.9762e-12|3.4039e-11|8.6597e-13|0.047474|120.33|100|0.79924|
|green_pepper|M0|3.3196e-12|7.2219e-12|6.3893e-11|1.4655e-12|3.2085e-12|6.3893e-11|7.3275e-13|0.03901|100|100|0.8428|
|green_pepper|M1|7.8392|14.682|32.189|8.8568|18.067|32.189|6.6218|10.589|62.955|33.795|0.54575|
|green_pepper|M2|3.0252|5.738|15.031|3.3456|6.4779|15.031|4.54|8.0131|53.454|30.283|0.71639|
|green_pepper|M3|3.3529e-12|7.1997e-12|6.3893e-11|1.4655e-12|3.2641e-12|6.3893e-11|8.3267e-13|0.045135|98.437|100|0.81067|
|lucky_bamboo|M0|1.3767e-12|2.8512e-12|2.0273e-11|9.1038e-13|1.6653e-12|2.0273e-11|3.5527e-13|0.027477|100|100|0.82882|
|lucky_bamboo|M1|5.656|11.398|21.502|5.2849|10.774|21.502|3.9381|9.3988|75.576|55.323|0.66969|
|lucky_bamboo|M2|2.5511|5.8041|22.028|3.0246|6.4269|22.028|2.3234|8.4696|72.536|82.308|0.68877|
|lucky_bamboo|M3|1.3767e-12|2.5757e-12|2.0495e-11|9.3259e-13|1.6098e-12|2.0495e-11|4.774e-13|0.032715|158.91|100|0.76601|
|ficus|M0|2.0872e-12|3.8636e-12|1.5591e-09|1.5099e-12|2.7311e-12|1.5591e-09|4.4409e-13|0.045695|100|100|0.65726|
|ficus|M1|7.2166|11.77|29.206|7.9084|12.953|29.206|10.507|10.575|85.48|17.462|0.48046|
|ficus|M2|2.7874|5.5038|16.053|3.272|6.4249|16.053|3.1377|6.9246|87.085|28.933|0.68674|
|ficus|M3|2.0872e-12|3.9302e-12|1.5591e-09|1.521e-12|2.7534e-12|1.5591e-09|4.6629e-13|0.046111|110.77|100|0.65726|
|white_flag_bush|M0|1.5543e-12|4.4964e-12|4.6874e-11|8.6597e-13|1.5321e-12|4.6874e-11|3.8858e-13|0.035106|100|100|0.6572|
|white_flag_bush|M1|7.3765|11.819|25.663|7.6171|12.087|25.663|5.8556|8.8373|92.763|33.259|0.64436|
|white_flag_bush|M2|3.3489|5.3966|18.106|3.5178|5.8997|18.106|3.2197|5.0542|54.672|56.11|0.78831|
|white_flag_bush|M3|1.7097e-12|5.4734e-12|6.436e-11|9.5479e-13|1.6875e-12|6.436e-11|4.774e-13|0.037677|467.11|100|0.6572|

## Continuity

Tear is the increase in chord length in sp. Counts are edge-frame observations over 48 phases. The all-pairs diagnostic includes every rest neighbor within 3.5 sp, including independent contacts and edges inside the same organ. Large whole-cloud separations remain, including at compact collar transitions. The permanent-interface bound does not bound internal strain away from the rod.

|Plant|Mode|Permanent P95|Max|>3|Stem P95|Max|Weld max|Continuation max|All worst P95|All max|All >3|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|cotton_rose|M0|9.1174|42.8283|476795|8.6713|42.8283|42.8283|0.0000|0.4661|42.828|558087|
|cotton_rose|M1|0.0101|0.4541|0|0.0080|0.4256|0.4541|0.0000|0.0765|0.633|0|
|cotton_rose|M2|0.3389|12.1210|29846|0.2893|12.1210|12.1210|0.0000|0.0680|17.948|120403|
|cotton_rose|M3|0.0007|0.3398|0|0.0005|0.3331|0.3398|0.0000|0.0486|40.600|117540|
|rubber_tree|M0|9.1433|52.2863|436786|5.7196|45.5734|52.2863|0.0000|0.1527|59.887|692474|
|rubber_tree|M1|0.0931|0.5231|0|0.0890|0.5064|0.5231|0.0000|0.1769|0.652|0|
|rubber_tree|M2|1.9291|11.7300|77267|2.1128|11.7300|11.7300|0.0000|0.1851|24.447|315262|
|rubber_tree|M3|0.0040|0.3394|0|0.0005|0.3359|0.3394|0.0000|0.0448|58.066|325464|
|brassica|M0|56.1337|212.3194|900664|16.5130|48.3508|212.3194|23.6070|0.1890|212.319|1373958|
|brassica|M1|0.1419|0.6724|0|0.1649|0.5663|0.6724|0.3575|0.1556|0.672|0|
|brassica|M2|4.2233|18.9024|178985|10.1750|18.9024|18.9024|15.3794|0.1517|24.290|457483|
|brassica|M3|0.0314|0.3323|0|0.0014|0.1538|0.3267|0.3323|0.1422|126.965|623968|
|golden_pothos|M0|44.2090|58.7142|28140|2.2840|7.5470|58.7142|0.0000|0.0412|58.714|32133|
|golden_pothos|M1|0.2294|0.7303|0|0.2964|0.7303|0.7303|0.0000|0.2620|1.917|0|
|golden_pothos|M2|0.5866|5.5583|354|0.7688|5.5583|5.5583|0.0000|0.1360|5.558|499|
|golden_pothos|M3|0.0014|0.0835|0|0.0000|0.0835|0.0835|0.0000|0.0420|47.386|8699|
|green_pepper|M0|14.5042|43.3131|14144|7.6421|40.9456|43.3131|0.0000|0.0768|58.030|31351|
|green_pepper|M1|0.1003|0.4295|0|0.0806|0.3430|0.4295|0.0000|0.2312|1.423|0|
|green_pepper|M2|1.4020|15.4030|1059|1.3000|15.4030|15.4030|0.0000|0.1550|44.147|13099|
|green_pepper|M3|0.0180|0.3225|0|0.0003|0.3225|0.3225|0.0000|0.0775|56.109|26884|
|lucky_bamboo|M0|30.9812|133.3884|62757|2.4294|13.5302|133.3884|43.2241|0.0200|133.388|62757|
|lucky_bamboo|M1|0.0805|0.8199|0|0.0192|0.2831|0.8199|0.3868|0.1171|0.935|0|
|lucky_bamboo|M2|0.5926|16.3771|834|0.5808|3.3934|16.3771|2.9498|0.0959|16.377|834|
|lucky_bamboo|M3|0.0066|0.2097|0|0.0000|0.0005|0.2097|0.1350|0.0218|12.510|5692|
|ficus|M0|10.7780|90.8205|24537|0.8408|16.7380|90.8205|13.2649|0.0413|90.821|28742|
|ficus|M1|0.2550|0.7564|0|0.1957|0.7564|0.7564|0.6489|0.2375|1.298|0|
|ficus|M2|0.4157|13.5398|189|0.4145|13.5398|13.5398|1.3698|0.0943|62.222|4658|
|ficus|M3|0.0418|0.3200|0|0.0008|0.1581|0.3200|0.3200|0.0413|98.600|4541|
|white_flag_bush|M0|38.6180|140.9218|353013|6.1260|31.4800|140.9218|51.6300|0.0486|140.922|437396|
|white_flag_bush|M1|0.2114|0.6938|0|0.1155|0.4447|0.6938|0.5345|0.2148|1.003|0|
|white_flag_bush|M2|6.3051|22.5149|64230|1.7604|9.4687|22.3717|22.5149|0.1102|34.896|217301|
|white_flag_bush|M3|0.0004|0.3221|0|0.0000|0.0983|0.3220|0.3221|0.0486|127.853|215552|

## Timing and attachment audit

Cold time includes rig construction and any control bake. Warm time is the median mechanics step, including curve transport and excluding covariance repair, rendering and metric probes. CPU jobs ran concurrently. Speedup is M1 time divided by M3 time.

|Plant|Mass mismatches|M0 s / ms|M1 s / ms|M2 s / ms|M3 s / ms|Cold ×|Warm ×|
|---|---:|---:|---:|---:|---:|---:|---:|
|cotton_rose|0/22|1.95 / 267.8|12.00 / 264.6|11.57 / 255.8|2.08 / 363.8|5.76|0.73|
|rubber_tree|0/21|2.31 / 280.3|15.32 / 232.9|14.70 / 226.4|2.50 / 391.7|6.13|0.59|
|brassica|0/198|11.54 / 1289.1|62.28 / 959.7|61.73 / 844.8|11.84 / 1301.2|5.26|0.74|
|golden_pothos|0/10|0.89 / 105.0|12.40 / 95.6|7.03 / 99.6|0.94 / 101.8|13.12|0.94|
|green_pepper|0/14|1.54 / 100.1|14.56 / 81.2|8.76 / 74.8|1.57 / 96.6|9.29|0.84|
|lucky_bamboo|0/22|1.16 / 148.6|10.43 / 150.6|7.80 / 138.9|1.23 / 147.2|8.50|1.02|
|ficus|0/207|23.79 / 936.7|124.15 / 788.3|82.78 / 662.2|23.94 / 902.9|5.19|0.87|
|white_flag_bush|0/37|2.53 / 211.3|55.50 / 158.4|32.41 / 159.7|2.65 / 221.6|20.95|0.71|

## Sibling isolation in still air

|Plant|Driven ID|Probe ID|Rest gap (sp)|Leakage|
|---|---:|---:|---:|---:|
|golden_pothos|2|9|56.88|0|
|golden_pothos|1|9|68.57|0|
|ficus|180|210|3.90|0|
|ficus|177|210|8.77|0|
|ficus|91|177|10.99|0|
|ficus|147|176|3.89|0|
|ficus|177|180|14.10|0|

## Peak-gust stock SH3 reloads

The peak maximizes gust at the atmospheric center. V3 and V4 use registered rest charts, the posed Jacobian and the posed rim. The weld audit uses reloaded positions on the original contact graph.

|Plant|Repair|Active rows|2D violations|3D violations|Sheet violations|Permanent >3|Attachment gap|Curve gap|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|cotton_rose|V3|60949|0|0|0|0|0|0|
|cotton_rose|V4|61356|0|0|0|0|0|0|
|rubber_tree|V3|94560|0|0|0|0|0|0|
|rubber_tree|V4|94880|0|0|0|0|0|0|
|brassica|V3|115607|0|0|0|0|0|0|
|brassica|V4|120092|0|0|0|0|0|0|
|golden_pothos|V3|33911|0|0|0|0|0|0|
|golden_pothos|V4|35749|0|0|0|0|0|0|
|green_pepper|V3|33464|0|0|0|0|0|0|
|green_pepper|V4|36041|0|0|0|0|0|0|
|lucky_bamboo|V3|39340|0|0|0|0|0|0|
|lucky_bamboo|V4|41053|0|0|0|0|0|0|
|ficus|V3|196600|0|0|0|0|0|0|
|ficus|V4|206234|0|0|0|0|0|0|
|white_flag_bush|V3|58815|0|0|0|0|0|0|
|white_flag_bush|V4|60987|0|0|0|0|0|0|

## Local extremes in M3

These maxima include gauges crossing narrow collars where the stem or parent field and the free blade field differ. A small P95 can coexist with substantial distortion here.

|Plant|Width P99 %|Width max %|Tilt P99 °|Tilt max °|
|---|---:|---:|---:|---:|
|cotton_rose|1.645|123.5|0.5117|58.96|
|rubber_tree|0.3759|41.91|0.3233|13.88|
|brassica|0.5455|53.93|0.5172|86.72|
|golden_pothos|1.71e-12|0.004352|0.08419|0.1787|
|green_pepper|0.1923|5.518|0.1592|3.286|
|lucky_bamboo|0.2299|4.047|0.112|2.726|
|ficus|8.216e-13|2.498|0.09494|1.115|
|white_flag_bush|2.076e-12|11.85|0.08807|34.74|
