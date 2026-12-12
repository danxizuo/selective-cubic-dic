# Numerical results

## Table 1. Mean axial strain RMSE (με) in the main synthetic experiment.

| Field | Affine | Plane | Q–CD | Cubic IC | Grid | Selective | Dense | Fit (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform | 587 | **248** | 687 | 1745 | **248** | **248** | 248 | 0.00 |
| Weak wave | 666 | 551 | 703 | 1747 | **507** | **507** | 506 | <0.01 |
| Band 0° | 3312 | 5425 | 2964 | 1907 | 2138 | **1143** | 1165 | 18.18 |
| Band 30° | 3332 | 5051 | 2675 | 2117 | 2381 | **1488** | 1475 | 18.57 |
| Band 60° | 2973 | 3838 | **1540** | 2021 | 2626 | 2096 | 1840 | 16.31 |
| Band 75° | 1769 | 1988 | **896** | 1824 | 1778 | 1694 | 1581 | 7.20 |
| Wave | 7723 | 13330 | 4178 | **2067** | 4356 | 3888 | 2128 | 19.97 |
| Crossed | 9592 | 15757 | 5110 | **2376** | 5870 | 5485 | 3016 | 19.97 |
| Spot | 1857 | 2777 | 1115 | 1770 | 1498 | **1051** | 1014 | 9.90 |
| Step | 5154 | 6163 | 4920 | 4176 | 4779 | **3941** | 3867 | 18.72 |

Each row averages 64 pairs. RMSE uses 551 common interior points. Fit gives the percentage of all 651 points fitted by Selective. Angles refer to the band normal. Bold entries give the lowest RMSE excluding Dense.

## Table 2. Mean axial strain RMSE (με) on the 375 interior points shared with AAR.

| Field | A21 | P21 | Q21–CD | Q21–P | Q31–CD | AAR–CD | AAR–P | Selective |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform | 1375 | 427 | 1104 | 714 | 690 | 298 | **249** | 250 |
| Weak wave | 1392 | 562 | 1113 | 755 | 706 | 516 | 551 | **505** |
| Band 0° | 2480 | 4315 | 3081 | 2924 | 3185 | 3817 | 3806 | **1236** |
| Band 30° | 2598 | 4212 | 2534 | 3099 | 2861 | 3338 | 3811 | **1597** |
| Band 60° | 2536 | 3553 | **1466** | 2968 | 1672 | 2114 | 3230 | 2215 |
| Band 75° | 1914 | 1928 | 1158 | 1764 | **939** | 1191 | 1738 | 1907 |
| Wave | 4603 | 9596 | **3466** | 6175 | 4178 | 4388 | 7077 | 3828 |
| Crossed | 5682 | 11579 | **3931** | 7773 | 5080 | 5697 | 9316 | 5428 |
| Spot | 1958 | 2498 | 1411 | 1849 | 1255 | **1224** | 1941 | 1261 |
| Step | 4781 | 5799 | 5320 | 5227 | 5292 | 5629 | 5622 | **4241** |

A, P and Q denote affine slope, plane fit and quadratic registration. Numbers give subset sizes in pixels (31 for AAR and Selective). CD and P use 10 px spacing. Bold marks row minima.

## Table 3. Mean axial strain RMSE (με) for the sampling geometries in Section 3.3.

| Field | 10/10 | 15/10 | 20/10 | 15/5 | 15/15 | All 5 | All 10 | All 15 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform | 430 | 254 | 172 | 401 | 181 | 391 | 248 | 178 |
| Weak wave | 568 | 510 | 529 | 567 | 521 | 557 | 507 | 520 |
| Band 0° | 1471 | 1349 | 2382 | 4336 | 2653 | 2704 | 1143 | 2354 |
| Band 30° | 1681 | 1522 | 2249 | 2564 | 2490 | 2664 | 1488 | 2519 |
| Band 60° | 2172 | 2114 | 3158 | 3122 | 3226 | 2893 | 2096 | 3130 |
| Band 75° | 1460 | 1687 | 2082 | 1708 | 2013 | 1676 | 1694 | 2050 |
| Wave | 3613 | 3869 | 5754 | 6206 | 4239 | 6258 | 3888 | 4224 |
| Crossed | 4683 | 5698 | 9427 | 8318 | 5606 | 8061 | 5485 | 5404 |
| Spot | 1282 | 1199 | 1912 | 1700 | 1352 | 1549 | 1051 | 1303 |
| Step | 1382 | 1531 | 1987 | 1844 | 1564 | 4534 | 3941 | 3227 |

R/h gives the radius and spacing in pixels at 54 common points. The last three columns use a radius of 15 px and spacings of 5, 10 and 15 px, with 2301, 551 and 228 interior points, respectively. The fit limit was 20%.

## Table 4. Mean axial strain RMSE (με) in the parameter tests at a 20% fit limit (Section 3.3).

| Variant | Uniform | Weak | 0° | 60° | Crossed | Spot | Step |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Selective | 248 | 507 | 1143 | 2096 | 5485 | 1051 | 3941 |
| Axial term only | 248 | 509 | 1151 | 2921 | 6987 | 1224 | 3852 |
| Centre ratio ≥ 1 | 248 | 507 | 1228 | 2127 | 5493 | 1093 | 4119 |
| Centre ratio ≥ 2 | 248 | 507 | 1301 | 2170 | 5505 | 1129 | 4279 |
| Omit gradient | 248 | 507 | 1405 | 2286 | 5354 | 1223 | 4566 |
| Unit positive weight | 250 | 533 | 1157 | 1740 | 5236 | 856 | 3868 |
| Affine base | 587 | 670 | 1219 | 2035 | 5339 | 1055 | 3975 |
| Six-column scale | 248 | 507 | 1142 | 2089 | 5485 | 1050 | 3931 |
| θ = 1 | 253 | 516 | 1122 | 1737 | 5189 | 787 | 3957 |
| θ = 2 | 248 | 516 | 1598 | 2741 | 6850 | 1514 | 3900 |
| θ = 2.5 | 248 | 526 | 2563 | 3213 | 8833 | 1877 | 3964 |
| τ = 1 | 248 | 509 | 1150 | 2066 | 5464 | 1053 | 3879 |
| τ = 2 | 248 | 505 | 1158 | 2161 | 5515 | 1067 | 4032 |
| τ = 2.5 | 248 | 505 | 1198 | 2243 | 5553 | 1092 | 4161 |
| 3 × 3 association | 248 | 536 | 1467 | 2816 | 6820 | 1625 | 3902 |
| 7 × 7 association | 248 | 498 | 1133 | 1878 | 5238 | 796 | 3960 |
| 1 × 1 energy | 248 | 511 | 1310 | 2193 | 5542 | 1141 | 4404 |
| 5 × 5 energy | 248 | 506 | 1143 | 2094 | 5495 | 1052 | 3924 |

Each row changes one setting relative to the first row. The centre ratio is the magnitude of the predicted correction divided by its noise standard deviation. It affects eligibility only. Unit positive weight sets all positive correction weights to one before ranking.

## Table 5. Axial strain RMSE (με) for the DIC Challenge 1.0 reference profiles at a 20% fit limit.

| Case | Nodes | Fits | Affine | Plane | Selective | Q–CD | Cubic IC | Grid | Dense |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L1 | 4823 | 0 | 1471.8 | **605.8** | 606.3 | 1698.3 | 4456.2 | 606.3 | 606.3 |
| L3 | 4824 | 0 | 1450.4 | **611.2** | 611.3 | 1681.3 | 4484.7 | 611.3 | 611.3 |
| L5 | 4822 | 0 | 1449.8 | **675.7** | 689.1 | 1671.9 | 4480.9 | 689.1 | 689.1 |
| K50 | 5104 | 421 | 4537.8 | 5312.0 | **3810.8** | 4416.4 | 5068.4 | 4195.6 | 3780.3 |
| K100 | 5104 | 527 | 4294.0 | 5209.2 | **3615.8** | 4273.6 | 4853.6 | 3864.5 | 3579.7 |
| K150 | 5104 | 532 | 4485.9 | 5236.2 | **3567.7** | 4304.5 | 4816.7 | 4188.8 | 3544.1 |
| K200 | 5104 | 541 | 4494.5 | 5245.0 | **3785.5** | 4339.5 | 4982.5 | 4189.1 | 3766.5 |
| K250 | 5104 | 534 | 4394.7 | 5250.7 | **3540.1** | 4298.4 | 4703.7 | 4043.4 | 3495.9 |
| K300 | 5104 | 549 | 4429.1 | 5259.5 | **3659.6** | 4326.1 | 4936.2 | 4071.3 | 3634.1 |
| K350 | 5104 | 542 | 4341.4 | 5245.7 | **3600.9** | 4302.6 | 4869.4 | 3934.2 | 3591.2 |
| K400 | 5104 | 551 | 4333.7 | 5215.1 | **3629.6** | 4331.1 | 4921.8 | 3925.9 | 3611.6 |

RMSE uses the common interior points (Nodes). The fit count (Fits) covers the full grid of 5265 points in Sample 14 and 5400 in Sample 15. Bold entries give the lowest RMSE excluding Dense.

## Table 6. Computational cost of strain recovery on Star 6 (16,856 grid points).

| Method | Cubic fits | Amplitude (%) | Compute (ms) | Frame time (ms) |
| :--- | ---: | ---: | ---: | ---: |
| Affine (GPU FP64) | 0 | 76.14 | 46.72 | 49.47 |
| Grid (GPU FP64) | 0 | 93.43 | 46.81 | 49.42 |
| Q–CD (Q31, GPU FP64) | — | 80.69 | 90.92 | 93.73 |
| Cubic IC (GPU FP64) | — | 98.69 | 125.56 | 128.16 |
| Dense (GPU FP64) | 16,856 | 97.52 | 75.00 | 77.72 |
| **Selective (GPU FP64)** | **3,371** | **97.52** | **52.24** | **54.98** |
| **Selective (GPU Mixed)** | **3,371** | **97.52\*** | **23.79** | **25.76** |
| Selective (24-thr CPU) | 3,371 | 97.52 | 95.53 | 96.46 |

Amplitude is the median over 55 columns at 40–80 px. Times are medians of 30 trials on an RTX 4080 or a Core i9-13900K (24 threads). Frame time includes initialization, conversion and transfers. Q–CD timing covers quadratic registration. \* RMS difference from double precision over 27 public pairs was 0.028 με (Table S1).

## Table S1. Numerical differences relative to the double-precision CUDA calculation.

| Data | Test | Pairs | Points | Max \|Δu\| (px) | Max \|Δε\| (με) | RMS Δε (με) | Mask Δ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Controlled | OpenMP | 640 | 416,640 | 1.01e−14 | 6.27e−09 | 1.64e−10 | 0 |
| Controlled | mixed | 640 | 416,640 | 7.07e−05 | 7.88e+00 | 2.97e−02 | 0 |
| Challenge | OpenMP | 27 | 140,751 | 4.74e−14 | 5.26e−09 | 1.69e−10 | 0 |
| Challenge | mixed | 27 | 140,751 | 7.44e−05 | 6.05e+00 | 2.76e−02 | 0 |
| CLOVER 70 | OpenMP | 1 | 140,423 | 6.75e−14 | 1.06e−08 | 2.96e−10 | 0 |
| CLOVER 70 | mixed | 1 | 140,423 | 3.67e−05 | 1.72e+00 | 1.01e−02 | 0 |

OpenMP uses 24 CPU threads. Mixed refers to binary32 image operations and binary64 accumulation. Mask Δ is the count of different selection decisions. Status differences were zero. The plate comparison includes all material points before the correlation cutoff.

## Table S2. Mean RMSE (με) by image noise level, with 32 textures in each cell.

| Field | A₁ | P₁ | G₁ | S₁ | A₄ | P₄ | G₄ | S₄ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform | 248 | 104 | 104 | 104 | 925 | 391 | 392 | 392 |
| Weak wave | 369 | 489 | 395 | 395 | 964 | 614 | 618 | 618 |
| Band 0° | 3256 | 5418 | 2052 | 797 | 3368 | 5432 | 2224 | 1489 |
| Band 30° | 3274 | 5046 | 2284 | 1154 | 3389 | 5057 | 2477 | 1821 |
| Band 60° | 2905 | 3827 | 2504 | 1750 | 3041 | 3848 | 2748 | 2443 |
| Band 75° | 1652 | 1969 | 1705 | 1540 | 1887 | 2006 | 1850 | 1849 |
| Wave | 7690 | 13324 | 4219 | 3638 | 7755 | 13335 | 4493 | 4137 |
| Crossed | 9571 | 15755 | 5732 | 5281 | 9613 | 15759 | 6009 | 5690 |
| Spot | 1744 | 2759 | 1419 | 813 | 1971 | 2796 | 1577 | 1289 |
| Step | 5115 | 6158 | 4732 | 3716 | 5192 | 6168 | 4827 | 4166 |

The subscripts 1 and 4 denote the image noise standard deviation in grey levels. A, P, G and S denote Affine, Plane, Grid and Selective.

## Table S3. Mean strain RMSE (με) for alternative rankings at the same number of fits.

| Field | \|p\| | \|wp\| | \|p\|/s | Hessian | Eq. (6) | Oracle |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Band 0° | 1307.6 | 1285.8 | 1350.0 | 1281.2 | 1142.8 | 991.1 |
| Band 30° | 1729.9 | 1705.2 | 1776.0 | 1671.1 | 1487.8 | 1310.5 |
| Band 60° | 2163.7 | 2166.4 | 2218.0 | 2089.8 | 2096.5 | 1754.4 |
| Band 75° | 1698.3 | 1699.3 | 1716.7 | 1677.4 | 1694.3 | 1610.4 |
| Wave | 4270.3 | 4270.4 | 4265.4 | 4225.8 | 3887.6 | 2697.3 |
| Crossed | 5335.7 | 5357.1 | 5310.9 | 5479.0 | 5485.3 | 3843.7 |
| Spot | 1090.5 | 1076.1 | 1123.7 | 1060.8 | 1051.2 | 936.4 |
| Step | 4463.9 | 4444.8 | 4484.0 | 4451.0 | 3941.2 | 3738.6 |

Each ranking uses the positive-weight candidates and the actual count from Selective at a 20% cap. The first three rank by predicted magnitude, weighted magnitude and magnitude relative to its noise scale. Hessian ranks by curvature. The oracle uses the known deformation. Uniform and weak-wave images had only one fit in total.

## Table S4. Translation-stage results at the 1025 common interior nodes.

| Pair | Nominal | Mean u | Bias | RMSE u | Affine | Plane | Strip | Selective |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | −0.10019 | −0.10245 | −0.00227 | 0.00348 | 141.8 | 97.5 | 141.8 | 97.5 |
| 2 | −0.20038 | −0.20364 | −0.00326 | 0.00606 | 268.4 | 169.5 | 268.4 | 171.1 |
| 3 | −0.30057 | −0.30318 | −0.00261 | 0.00789 | 369.2 | 234.5 | 369.2 | 236.1 |
| 4 | −0.40075 | −0.40175 | −0.00100 | 0.00983 | 434.4 | 283.7 | 434.4 | 284.2 |
| 5 | −0.50094 | −0.49955 | 0.00139 | 0.01215 | 460.6 | 325.3 | 460.6 | 325.3 |
| 6 | −0.60112 | −0.59752 | 0.00360 | 0.01482 | 459.6 | 372.6 | 459.6 | 372.6 |
| 7 | −0.70132 | −0.69654 | 0.00478 | 0.01757 | 430.3 | 400.6 | 430.3 | 400.6 |
| 8 | −0.80151 | −0.79614 | 0.00537 | 0.02025 | 398.3 | 432.9 | 408.2 | 432.9 |
| 9 | −0.90169 | −0.89757 | 0.00413 | 0.02257 | 377.6 | 464.6 | 443.8 | 464.6 |
| 10 | −1.00188 | −0.99974 | 0.00214 | 0.02491 | 399.6 | 510.8 | 502.1 | 501.3 |

Nominal is the image translation implied by the stage motion. The next three columns report the measured mean, signed bias and displacement RMSE in pixels. The last four give apparent axial strain RMSE in με. The first image is the reference for all ten pairs.

## Table S5. Pooled RMS disagreement for 20 px gauges in the AA5086 sequences (με).

| Series | Ends | Gauges | Count | Pairs | Affine | Plane | Grid | Selective |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| mac01 | Q21 | All | 172,716 | 124 | 836.1 | 1051.9 | 859.5 | 849.6 |
| mac01 | Q21 | Affected | 2,192 | 32 | 2577.2 | 4482.6 | 1636.8 | 1159.7 |
| mac01 | Q31 | All | 172,716 | 124 | 525.7 | 794.5 | 555.8 | 550.3 |
| mac01 | Q31 | Affected | 2,192 | 32 | 2075.6 | 4046.0 | 1154.1 | 924.7 |
| mac01 | A | All | 172,716 | 124 | 305.5 | 231.3 | 364.1 | 394.3 |
| mac01 | A | Affected | 2,192 | 32 | 1225.6 | 1200.2 | 2618.0 | 2942.3 |
| mac02 | Q21 | All | 890,600 | 516 | 556.5 | 696.2 | 574.7 | 566.2 |
| mac02 | Q21 | Affected | 12,983 | 190 | 1788.8 | 3032.4 | 1277.8 | 980.2 |
| mac02 | Q31 | All | 890,600 | 516 | 340.5 | 511.6 | 366.0 | 362.5 |
| mac02 | Q31 | Affected | 12,983 | 190 | 1318.3 | 2594.5 | 807.5 | 689.3 |
| mac02 | A | All | 890,600 | 516 | 195.7 | 129.1 | 207.7 | 258.1 |
| mac02 | A | Affected | 12,983 | 190 | 749.8 | 663.0 | 1451.0 | 1927.5 |
| mes01 | Q21 | All | 264,752 | 589 | 991.2 | 1145.3 | 1071.9 | 1073.1 |
| mes01 | Q21 | Affected | 123 | 5 | 13008.5 | 18876.4 | 11371.6 | 11607.9 |
| mes01 | Q31 | All | 264,752 | 589 | 555.4 | 743.7 | 651.0 | 657.4 |
| mes01 | Q31 | Affected | 123 | 5 | 9301.7 | 15789.3 | 7922.7 | 8998.4 |
| mes01 | A | All | 264,752 | 589 | 342.6 | 186.6 | 267.5 | 264.0 |
| mes01 | A | Affected | 123 | 5 | 5817.0 | 4291.5 | 9971.3 | 9763.0 |

The second column identifies the endpoint displacements. Q21 and Q31 use quadratic fits with subset sides of 21 and 31 px. A uses the original affine fit. The counts refer to gauge observations and the number of consecutive image pairs contributing to that row.

## Table S6. Three-frame axial closure in AA5086. Entries are medians of the window RMS values (με).

| Series | Nodes | Windows | Observations | Affine | Plane | Grid | Selective | Rises |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| mac01 | All | 124 | 188,118 | 309.3 | 169.9 | 283.4 | 283.4 | 43 |
| mac01 | Affected | 47 | 3,797 | 478.1 | 314.5 | 1009.1 | 1593.3 | 43 |
| mac02 | All | 514 | 967,563 | 205.3 | 109.3 | 161.8 | 198.7 | 232 |
| mac02 | Affected | 254 | 21,290 | 449.2 | 338.1 | 767.7 | 1269.4 | 232 |
| mes01 | All | 588 | 311,903 | 62.5 | 33.7 | 46.2 | 46.2 | 19 |
| mes01 | Affected | 25 | 421 | 111.0 | 80.6 | 1051.9 | 1787.9 | 19 |

Affected points use a residual fit in Eq. (S11). Observations count point–window pairs. Rises count windows with higher RMS for Selective than Grid at a tolerance of 0.000001 με. Three mac02 windows lacked common points.

## Table S7. RMS differences from the UFreckles axial slope at CLOVER frame 70 (με).

| Region | Nodes | Count | Affine | Plane | Strip | Selective |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Material | All | 140,350 | 797.4 | 455.0 | 878.9 | 460.2 |
| Material | Interior | 136,277 | 768.5 | 385.8 | 838.9 | 392.1 |
| Material | Strip fits | 456 | 5972.2 | 3669.1 | 8815.6 | 3799.2 |
| Material | Positive weight | 650 | 2804.2 | 1394.5 | 4347.2 | 1694.8 |
| Rim | All | 20,493 | 755.5 | 491.0 | 777.6 | 492.4 |
| Rim | Interior | 18,126 | 743.0 | 423.6 | 771.1 | 425.4 |
| Rim | Strip fits | 34 | 4160.3 | 1878.3 | 6147.0 | 1926.8 |
| Rim | Positive weight | 152 | 1778.6 | 630.3 | 2296.0 | 690.3 |

Selective made no cubic fits on this frame. The positive-weight rows identify the points that used a grid prediction. The rim interior requires a complete valid material stencil centred in the rim.

## Table S8. Median computation and wall times per target image (ms) for a fixed reference.

| Image | Fits | A dev. | S dev. | A wall | S wall | D wall | M wall | CPU |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L5 | 0 | 12.73 | 13.23 | 14.60 | 14.95 | 23.86 | 6.88 | 23.19 |
| K250 | 534 | 15.43 | 16.88 | 19.20 | 20.64 | 28.54 | 9.65 | 32.13 |
| Star 4 | 1,651 | 20.58 | 23.84 | 22.33 | 25.58 | 36.30 | 12.45 | 43.61 |
| Star 6 | 3,371 | 46.72 | 52.24 | 49.47 | 54.98 | 77.72 | 25.76 | 96.46 |
| CLOVER 70 | 0 | 353.60 | 354.83 | 614.66 | 615.58 | 850.59 | 394.67 | 892.14 |

A, S and D denote affine, selective and dense GPU calculations in double precision. M is selective GPU processing with mixed image precision. CPU is the selective 24-thread double-precision implementation. Device times exclude transfers. Wall times include CPU preparation and transfers. Fits count valid selective nodes.

## Table S9. Additional median wall times per target (ms).

| Image | Grid | A21 | Q21 | Q31 | Cubic IC | Raw C | Mix. A | CPU A |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L5 | 14.73 | 10.31 | 24.26 | 31.30 | 50.31 | 23.43 | 6.72 | 22.57 |
| K250 | 19.52 | 13.12 | 26.01 | 36.35 | 53.20 | 28.62 | 8.68 | 29.18 |
| Star 4 | 22.33 | 13.15 | 26.51 | 45.09 | 63.83 | 36.30 | 9.82 | 35.98 |
| Star 6 | 49.42 | 27.57 | 53.71 | 93.73 | 128.16 | 77.54 | 21.38 | 80.96 |
| CLOVER 70 | 614.70 | 460.25 | 704.77 | 1055.23 | 1355.50 | 900.81 | 392.54 | 890.85 |

A and Q indicate affine and quadratic fits. The numbers are subset widths in pixels. Cubic IC is the iterative control. Raw C adds a cubic increment to every converged affine slope. The last two columns report mixed-precision GPU and double-precision OpenMP affine times. Derivatives of quadratic displacements are computed separately.
