# MLP GPU format comparison: dense, dense+mask, COO, CSR, adjacency list, low-rank factors

![latency_vs_sparsity.png](latency_vs_sparsity.png) ![energy_vs_sparsity.png](energy_vs_sparsity.png) ![low_rank_accuracy_vs_storage.png](low_rank_accuracy_vs_storage.png)

Results from `results/mlp_gpu/cuda1`. Devices: cuda:1 (NVIDIA GeForce RTX 3090). Model seeds: 42, 43, 44. 123 evaluations, 2862 benchmark runs (0 failed). Values are means over model seeds; ranges in parentheses are min - max. Per seed, repetitions are reduced by their median.

## Energy measurement

- Measured in 2862 of 2862 runs with NVML (total_energy_counter), device matched by uuid: NVIDIA GeForce RTX 3090.
- Active window: synchronized inference of the benchmark batch for at least 3 s (median 3.00 s); idle window 1.5 s before it, with the model loaded.
- Idle power from the counter: 113.0 (107.9 - 122.3) W; NVML's power reading at the end of the idle window: 114.3 (109.1 - 122.3) W. Active: counter 135.0 (111.5 - 339.9) W, power reading at the end of the window 135.5 (112.3 - 331.9) W.
- Runs with another process on the GPU: 2862 (PIDs 3700). NVML measures the whole card, so work by another process would raise the idle power measured in every run (range above). GPU utilization above 0 right before the measurement: 471 runs (this sample also covers our own latency timing, which ends just before).
- Gross = what the card drew during the window; net = gross minus idle power x window length.

## Pruned weights: all five formats (global magnitude)

| Model | Format | Test acc | Stored bytes | Latency b1 (ms) | Latency b32 (ms) | Latency b256 (ms) | Energy/example b1 (uJ) | Energy/example b32 (uJ) | Energy/example b256 (uJ) | Avg power b256 (W) | Resident b1 | Peak b1 | Peak b256 |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original model | FP32 dense | 88.99% (88.87% - 89.15%) | 1,064,800 | 0.1179 (0.1174 - 0.1182) | 0.1326 (0.1324 - 0.1330) | 0.1342 (0.1331 - 0.1360) | 13711.52 (13437.17 - 14000.65) | 498.33 (494.89 - 504.31) | 78.64 (78.05 - 79.35) | 150.3 (149.5 - 150.8) | 1.1 MB | 9.6 MB | 11.1 MB |
| Global magnitude 50% | pruned dense | 88.25% (87.86% - 88.83%) | 1,064,800 | 0.1192 (0.1182 - 0.1198) | 0.1326 (0.1322 - 0.1329) | 0.1341 (0.1338 - 0.1343) | 13773.32 (13542.15 - 14108.17) | 494.52 (492.01 - 499.37) | 78.32 (78.01 - 78.73) | 149.6 (149.4 - 149.8) | 1.1 MB | 9.6 MB | 11.1 MB |
| Global magnitude 50% | dense+mask | 88.25% (87.86% - 88.83%) | 1,331,000 | 0.1612 (0.1609 - 0.1617) | 0.1745 (0.1742 - 0.1751) | 0.1750 (0.1746 - 0.1756) | 18807.23 (18696.48 - 18903.05) | 660.30 (660.07 - 660.41) | 99.42 (98.22 - 101.23) | 145.2 (145.0 - 145.4) | 1.3 MB | 10.9 MB | 12.3 MB |
| Global magnitude 50% | COO | 88.25% (87.86% - 88.83%) | 2,662,000 | 0.5184 (0.5183 - 0.5186) | 0.5155 (0.5126 - 0.5193) | 0.5227 (0.5183 - 0.5253) | 60373.65 (60233.32 - 60546.07) | 1997.52 (1991.14 - 2003.80) | 491.22 (486.38 - 496.62) | 242.1 (241.7 - 242.3) | 2.7 MB (2.7 MB - 2.7 MB) | 3.1 MB (3.1 MB - 3.1 MB) | 4.9 MB (4.9 MB - 4.9 MB) |
| Global magnitude 50% | CSR | 88.25% (87.86% - 88.83%) | 1,600,504 | 0.2659 (0.2628 - 0.2678) | 0.2744 (0.2713 - 0.2770) | 0.4552 (0.4503 - 0.4578) | 30919.15 (30757.86 - 31062.72) | 1139.23 (1122.84 - 1163.93) | 530.81 (525.45 - 534.38) | 327.2 (326.4 - 328.1) | 1.6 MB | 1.6 MB | 3.2 MB (3.2 MB - 3.2 MB) |
| Global magnitude 50% | adjacency list | 88.25% (87.86% - 88.83%) | 1,600,504 | 0.3698 (0.3691 - 0.3710) | 0.4023 (0.3985 - 0.4050) | 0.7569 (0.7553 - 0.7586) | 43643.24 (43421.69 - 43918.40) | 2643.04 (2607.65 - 2676.95) | 966.36 (964.83 - 968.01) | 328.8 (328.4 - 329.6) | 1.6 MB | 2.5 MB (2.5 MB - 2.5 MB) | 240.5 MB (239 MB - 242.3 MB) |
| Global magnitude 80% | pruned dense | 75.95% (69.79% - 79.54%) | 1,064,800 | 0.1198 (0.1197 - 0.1200) | 0.1326 (0.1321 - 0.1330) | 0.1335 (0.1331 - 0.1339) | 14008.15 (13925.67 - 14116.66) | 507.08 (497.90 - 525.21) | 78.89 (77.73 - 79.84) | 148.9 (148.0 - 149.4) | 1.1 MB | 9.6 MB | 11.1 MB |
| Global magnitude 80% | dense+mask | 75.95% (69.79% - 79.54%) | 1,331,000 | 0.1618 (0.1615 - 0.1624) | 0.1753 (0.1743 - 0.1759) | 0.1764 (0.1760 - 0.1766) | 19047.02 (18946.78 - 19174.31) | 662.45 (660.11 - 664.53) | 99.96 (98.70 - 102.38) | 144.2 (143.8 - 144.4) | 1.3 MB | 10.9 MB | 12.3 MB |
| Global magnitude 80% | COO | 75.95% (69.79% - 79.54%) | 1,064,800 | 0.5183 (0.5167 - 0.5201) | 0.5149 (0.5120 - 0.5174) | 0.5166 (0.5115 - 0.5207) | 59818.80 (59551.55 - 60310.82) | 1918.57 (1913.92 - 1926.35) | 294.80 (293.14 - 295.77) | 146.4 (146.2 - 146.5) | 1.1 MB (1.1 MB - 1.1 MB) | 1.3 MB (1.3 MB - 1.3 MB) | 3 MB (3 MB - 3 MB) |
| Global magnitude 80% | CSR | 75.95% (69.79% - 79.54%) | 642,184 | 0.2626 (0.2610 - 0.2646) | 0.2723 (0.2710 - 0.2736) | 0.2750 (0.2739 - 0.2770) | 30733.57 (30366.49 - 31091.20) | 1043.26 (1036.69 - 1049.59) | 290.95 (289.44 - 292.96) | 268.8 (266.1 - 272.6) | 650.9 KB (650.2 KB - 651.3 KB) | 656 KB (655.4 KB - 656.4 KB) | 2.3 MB (2.3 MB - 2.3 MB) |
| Global magnitude 80% | adjacency list | 75.95% (69.79% - 79.54%) | 642,184 | 0.3662 (0.3655 - 0.3676) | 0.4029 (0.3984 - 0.4071) | 0.4070 (0.4054 - 0.4081) | 42734.94 (42707.32 - 42754.88) | 1688.39 (1683.82 - 1692.07) | 495.46 (491.89 - 497.79) | 312.2 (309.0 - 316.5) | 650.9 KB (650.2 KB - 651.3 KB) | 1 MB (1 MB - 1 MB) | 95.1 MB (94.6 MB - 95.5 MB) |
| Global magnitude 90% | pruned dense | 56.86% (53.55% - 61.92%) | 1,064,800 | 0.1194 (0.1189 - 0.1200) | 0.1322 (0.1316 - 0.1329) | 0.1335 (0.1327 - 0.1342) | 13813.03 (13745.60 - 13939.41) | 500.01 (498.86 - 501.56) | 77.18 (76.74 - 77.87) | 148.9 (148.5 - 149.3) | 1.1 MB | 9.6 MB | 11.1 MB |
| Global magnitude 90% | dense+mask | 56.86% (53.55% - 61.92%) | 1,331,000 | 0.1618 (0.1612 - 0.1622) | 0.1753 (0.1741 - 0.1762) | 0.1760 (0.1746 - 0.1770) | 18959.84 (18909.36 - 19050.71) | 665.19 (656.67 - 682.20) | 98.17 (97.33 - 98.82) | 143.9 (143.2 - 144.5) | 1.3 MB | 10.9 MB | 12.3 MB |
| Global magnitude 90% | COO | 56.86% (53.55% - 61.92%) | 532,400 | 0.5182 (0.5174 - 0.5188) | 0.5150 (0.5123 - 0.5181) | 0.5238 (0.5196 - 0.5277) | 59735.30 (59651.04 - 59853.70) | 1892.56 (1884.84 - 1901.50) | 272.59 (270.50 - 273.66) | 134.1 (133.9 - 134.4) | 540 KB (539.1 KB - 540.7 KB) | 636.9 KB (635.9 KB - 637.4 KB) | 2.4 MB (2.4 MB - 2.4 MB) |
| Global magnitude 90% | CSR | 56.86% (53.55% - 61.92%) | 322,744 | 0.2642 (0.2610 - 0.2659) | 0.2708 (0.2693 - 0.2730) | 0.2750 (0.2733 - 0.2763) | 30619.15 (30386.67 - 30972.94) | 1013.57 (1010.78 - 1018.72) | 225.22 (224.04 - 227.28) | 209.8 (209.3 - 210.4) | 331.4 KB (330.8 KB - 331.8 KB) | 336.6 KB (335.9 KB - 336.9 KB) | 2 MB (2 MB - 2 MB) |
| Global magnitude 90% | adjacency list | 56.86% (53.55% - 61.92%) | 322,744 | 0.3667 (0.3654 - 0.3679) | 0.3994 (0.3976 - 0.4008) | 0.4030 (0.4001 - 0.4070) | 42732.01 (42521.41 - 42989.43) | 1597.80 (1538.00 - 1629.44) | 359.62 (359.32 - 359.88) | 227.2 (225.3 - 229.7) | 331.4 KB (330.8 KB - 331.8 KB) | 511.5 KB (510.5 KB - 512.5 KB) | 48.1 MB (48.1 MB - 48.1 MB) |
| Global magnitude 95% | pruned dense | 40.64% (37.18% - 44.45%) | 1,064,800 | 0.1184 (0.1180 - 0.1190) | 0.1330 (0.1322 - 0.1336) | 0.1333 (0.1327 - 0.1338) | 13746.06 (13659.69 - 13812.35) | 511.30 (498.88 - 523.15) | 78.78 (76.89 - 81.84) | 147.0 (145.9 - 148.0) | 1.1 MB | 9.6 MB | 11.1 MB |
| Global magnitude 95% | dense+mask | 40.64% (37.18% - 44.45%) | 1,331,000 | 0.1615 (0.1603 - 0.1629) | 0.1760 (0.1742 - 0.1774) | 0.1757 (0.1751 - 0.1760) | 19426.69 (18807.89 - 20102.50) | 665.12 (657.52 - 671.81) | 97.69 (97.23 - 98.57) | 143.6 (143.3 - 143.9) | 1.3 MB | 10.9 MB | 12.3 MB |
| Global magnitude 95% | COO | 40.64% (37.18% - 44.45%) | 266,200 | 0.5145 (0.5115 - 0.5195) | 0.5166 (0.5145 - 0.5200) | 0.5211 (0.5205 - 0.5220) | 59312.66 (58859.73 - 59757.00) | 1871.66 (1862.58 - 1881.14) | 256.69 (252.55 - 262.88) | 125.9 (125.6 - 126.3) | 273.7 KB (273.4 KB - 274.4 KB) | 325.3 KB (324.6 KB - 326.1 KB) | 2.1 MB (2.1 MB - 2.1 MB) |
| Global magnitude 95% | CSR | 40.64% (37.18% - 44.45%) | 163,024 | 0.2648 (0.2636 - 0.2662) | 0.2718 (0.2710 - 0.2730) | 0.2736 (0.2707 - 0.2758) | 30654.31 (30475.53 - 30819.15) | 1021.90 (998.86 - 1066.27) | 150.37 (148.89 - 153.31) | 138.4 (138.0 - 139.0) | 171.3 KB (171 KB - 172 KB) | 176.5 KB (176.1 KB - 177.2 KB) | 1.8 MB (1.8 MB - 1.8 MB) |
| Global magnitude 95% | adjacency list | 40.64% (37.18% - 44.45%) | 163,024 | 0.3677 (0.3651 - 0.3701) | 0.3971 (0.3955 - 0.4000) | 0.4014 (0.4007 - 0.4027) | 42265.84 (42086.10 - 42458.98) | 1514.50 (1473.42 - 1593.73) | 233.74 (230.97 - 236.33) | 146.7 (146.0 - 147.4) | 171.3 KB (171 KB - 172 KB) | 260.6 KB (259.6 KB - 261.6 KB) | 24.4 MB (24.2 MB - 24.5 MB) |
| Global magnitude 99% | pruned dense | 12.51% (11.47% - 13.85%) | 1,064,800 | 0.1180 (0.1165 - 0.1194) | 0.1332 (0.1329 - 0.1334) | 0.1336 (0.1328 - 0.1344) | 13876.93 (13621.88 - 14345.88) | 499.91 (494.65 - 508.95) | 77.18 (76.58 - 78.13) | 145.5 (144.7 - 146.6) | 1.1 MB | 9.6 MB | 11.1 MB |
| Global magnitude 99% | dense+mask | 12.51% (11.47% - 13.85%) | 1,331,000 | 0.1620 (0.1612 - 0.1629) | 0.1751 (0.1748 - 0.1757) | 0.1767 (0.1759 - 0.1779) | 18931.50 (18790.29 - 19084.69) | 665.31 (659.21 - 677.07) | 97.63 (96.76 - 98.42) | 142.7 (142.5 - 143.0) | 1.3 MB | 10.9 MB | 12.3 MB |
| Global magnitude 99% | COO | 12.51% (11.47% - 13.85%) | 53,240 | 0.5181 (0.5174 - 0.5188) | 0.5161 (0.5141 - 0.5196) | 0.5173 (0.5128 - 0.5200) | 59778.60 (59493.71 - 60284.93) | 1867.57 (1851.87 - 1875.57) | 238.59 (238.43 - 238.79) | 119.5 (118.8 - 120.2) | 60.8 KB (60.4 KB - 60.9 KB) | 76.8 KB | 1.8 MB |
| Global magnitude 99% | CSR | 12.51% (11.47% - 13.85%) | 35,248 | 0.2634 (0.2620 - 0.2659) | 0.2704 (0.2694 - 0.2725) | 0.2725 (0.2707 - 0.2745) | 30850.64 (30496.41 - 31424.47) | 988.46 (980.10 - 996.78) | 128.37 (127.74 - 129.04) | 120.4 (119.4 - 120.9) | 43.5 KB | 48.6 KB | 1.7 MB |
| Global magnitude 99% | adjacency list | 12.51% (11.47% - 13.85%) | 35,248 | 0.3652 (0.3641 - 0.3663) | 0.3994 (0.3978 - 0.4007) | 0.4046 (0.4038 - 0.4051) | 42119.10 (41947.67 - 42364.41) | 1485.01 (1443.88 - 1536.41) | 193.51 (191.81 - 195.83) | 122.5 (122.3 - 122.7) | 43.5 KB | 61.8 KB (61.4 KB - 62.5 KB) | 6.1 MB (6 MB - 6.2 MB) |

Energy per example is gross (whole card during synchronized inference) divided by the batch size; net values (minus idle power) and every method are in `pruned.csv`. Random pruning is timed with pruning seed 101.

## Accuracy and storage, every pruning method

| Method | Sparsity | Test acc | Loss vs original (pp) | Units | Edges | pruned dense bytes | dense+mask bytes | COO bytes | CSR bytes | adjacency list bytes |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Global magnitude | 50% | 88.25% (87.86% - 88.83%) | +0.75 (+0.13 - +1.29) | 3 | 133,100 | 1,064,800 | 1,331,000 | 2,662,000 | 1,600,504 | 1,600,504 |
| Global magnitude | 80% | 75.95% (69.79% - 79.54%) | +13.04 (+9.42 - +19.36) | 3 | 53,240 | 1,064,800 | 1,331,000 | 1,064,800 | 642,184 | 642,184 |
| Global magnitude | 90% | 56.86% (53.55% - 61.92%) | +32.14 (+27.04 - +35.60) | 3 | 26,620 | 1,064,800 | 1,331,000 | 532,400 | 322,744 | 322,744 |
| Global magnitude | 95% | 40.64% (37.18% - 44.45%) | +48.35 (+44.51 - +51.69) | 3 | 13,310 | 1,064,800 | 1,331,000 | 266,200 | 163,024 | 163,024 |
| Global magnitude | 99% | 12.51% (11.47% - 13.85%) | +76.49 (+75.11 - +77.68) | 3 | 2,662 | 1,064,800 | 1,331,000 | 53,240 | 35,248 | 35,248 |
| Top-K per neuron | 50% | 86.24% (85.05% - 87.20%) | +2.75 (+1.67 - +4.10) | 3 | 133,100 | 1,064,800 | 1,331,000 | 2,662,000 | 1,600,504 | 1,600,504 |
| Top-K per neuron | 80% | 66.13% (64.50% - 67.74%) | +22.86 (+21.22 - +24.65) | 3 | 53,300 | 1,064,800 | 1,331,000 | 1,066,000 | 642,904 | 642,904 |
| Top-K per neuron | 90% | 35.74% (34.16% - 37.42%) | +53.26 (+51.73 - +54.71) | 3 | 26,800 | 1,064,800 | 1,331,000 | 536,000 | 324,904 | 324,904 |
| Top-K per neuron | 95% | 23.40% (18.77% - 26.77%) | +65.60 (+62.19 - +70.10) | 3 | 13,550 | 1,064,800 | 1,331,000 | 271,000 | 165,904 | 165,904 |
| Top-K per neuron | 99% | 9.10% (8.64% - 10.00%) | +79.90 (+79.15 - +80.32) | 3 | 2,710 | 1,064,800 | 1,331,000 | 54,200 | 35,824 | 35,824 |
| Global random | 50% | 66.32% (42.91% - 80.89%) | +22.67 (+8.07 - +46.24) | 9 | 133,100 | 1,064,800 | 1,331,000 | 2,662,000 | 1,600,504 | 1,600,504 |
| Global random | 80% | 21.94% (12.72% - 36.50%) | +67.05 (+52.46 - +76.43) | 9 | 53,240 | 1,064,800 | 1,331,000 | 1,064,800 | 642,184 | 642,184 |
| Global random | 90% | 12.69% (8.43% - 18.04%) | +76.31 (+70.92 - +80.53) | 9 | 26,620 | 1,064,800 | 1,331,000 | 532,400 | 322,744 | 322,744 |
| Global random | 95% | 10.81% (9.03% - 14.01%) | +78.18 (+74.95 - +79.93) | 9 | 13,310 | 1,064,800 | 1,331,000 | 266,200 | 163,024 | 163,024 |
| Global random | 99% | 10.00% | +78.99 (+78.87 - +79.15) | 9 | 2,662 | 1,064,800 | 1,331,000 | 53,240 | 35,248 | 35,248 |

Every format holds the same retained weights, so they share one accuracy (checked below). Adjacency list bytes: 4 B value + 8 B neighbor index per edge + 8 B per offset, the same as CSR.

## Low-rank factor networks: accuracy and storage

| Model | Test acc | Change vs original (pp) | Agreement with original (test) | Factor edges | Factor sparsity | Factor adjacency bytes | Dense factor bytes |
|:---|---:|---:|---:|---:|---:|---:|---:|
| rank 4, all | 11.28% (10.00% - 13.53%) | -77.71 (-79.15 - -75.43) | 10.86% (9.53% - 12.97%) | 6,376 | 0.0% | 79,936 (7.5%) | 25,504 (2.4%) |
| rank 8, all | 30.98% (26.20% - 33.55%) | -58.02 (-62.67 - -55.60) | 31.90% (27.28% - 34.32%) | 12,752 | 0.0% | 156,544 (14.7%) | 51,008 (4.8%) |
| rank 16, all | 66.66% (63.19% - 68.99%) | -22.33 (-25.68 - -20.16) | 69.03% (65.16% - 71.51%) | 24,844 | 0.0% | 301,792 (28.3%) | 99,376 (9.3%) |
| rank 32, all | 85.89% (85.33% - 86.74%) | -3.10 (-3.82 - -2.22) | 91.12% (89.91% - 93.33%) | 48,588 | 0.0% | 586,976 (55.1%) | 194,352 (18.3%) |
| rank 64, all | 88.30% (88.15% - 88.41%) | -0.70 (-1.00 - -0.54) | 95.81% (95.07% - 96.64%) | 96,076 | 0.0% | 1,157,344 (108.7%) | 384,304 (36.1%) |
| rank 4, abs-std k = 0 | 9.90% (7.12% - 14.86%) | -79.09 (-81.75 - -74.10) | 9.46% (6.54% - 14.17%) | 2,582 (2,513 - 2,630) | 59.5% (58.8% - 60.6%) | 34,984 (3.3%) | 25,504 (2.4%) |
| rank 8, abs-std k = 0 | 33.18% (22.06% - 42.26%) | -55.82 (-66.81 - -46.70) | 33.80% (23.13% - 43.25%) | 5,192 (5,099 - 5,272) | 59.3% (58.7% - 60.0%) | 66,784 (6.3%) | 51,008 (4.8%) |
| rank 16, abs-std k = 0 | 56.54% (52.58% - 64.07%) | -32.46 (-36.29 - -25.08) | 57.61% (53.98% - 64.86%) | 10,047 (9,969 - 10,154) | 59.6% (59.1% - 59.9%) | 125,512 (11.8%) | 99,376 (9.3%) |
| rank 32, abs-std k = 0 | 67.02% (61.56% - 72.79%) | -21.97 (-27.31 - -16.36) | 68.80% (63.48% - 74.53%) | 19,511 (19,356 - 19,649) | 59.8% (59.6% - 60.2%) | 239,708 (22.5%) | 194,352 (18.3%) |
| rank 64, abs-std k = 0 | 69.22% (61.42% - 74.96%) | -19.77 (-27.45 - -14.19) | 71.37% (64.11% - 76.49%) | 38,264 (37,964 - 38,480) | 60.2% (59.9% - 60.5%) | 466,192 (43.8%) | 384,304 (36.1%) |
| rank 4, abs-std k = 1 | 10.86% (9.52% - 13.07%) | -78.13 (-79.35 - -76.08) | 10.80% (9.60% - 12.99%) | 915 (899 - 932) | 85.6% (85.4% - 85.9%) | 14,608 (1.4%) | 25,504 (2.4%) |
| rank 8, abs-std k = 1 | 9.54% (7.99% - 10.43%) | -79.46 (-80.88 - -78.72) | 9.09% (7.83% - 9.97%) | 1,873 (1,854 - 1,887) | 85.3% (85.2% - 85.5%) | 26,164 (2.5%) | 51,008 (4.8%) |
| rank 16, abs-std k = 1 | 25.77% (18.11% - 37.44%) | -63.22 (-71.04 - -51.52) | 25.83% (17.61% - 37.55%) | 3,683 (3,672 - 3,698) | 85.2% (85.1% - 85.2%) | 48,040 (4.5%) | 99,376 (9.3%) |
| rank 32, abs-std k = 1 | 30.75% (26.25% - 39.68%) | -58.24 (-62.90 - -49.28) | 31.06% (25.99% - 40.48%) | 7,179 (7,153 - 7,221) | 85.2% (85.1% - 85.3%) | 90,572 (8.5%) | 194,352 (18.3%) |
| rank 64, abs-std k = 1 | 29.28% (24.39% - 37.35%) | -59.72 (-64.76 - -51.61) | 29.60% (24.04% - 37.69%) | 14,071 (13,944 - 14,176) | 85.4% (85.2% - 85.5%) | 174,544 (16.4%) | 384,304 (36.1%) |

W ~= B A from a truncated SVD of each trained weight matrix (rank capped at 10 for fc3), factor entries kept by the rule, no fine-tuning (Pranavi's definition). Percentages are of the original dense weight bytes. Dense factors store every factor entry (unselected ones as 0).

## Low-rank factor networks: latency, energy, memory

| Model | Format | Latency b1 (ms) | Latency b32 (ms) | Latency b256 (ms) | Energy/example b1 (uJ) | Energy/example b32 (uJ) | Energy/example b256 (uJ) | Peak b1 | Peak b256 |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rank 4, all | factor adjacency list | 0.6102 (0.6085 - 0.6115) | 0.6546 (0.6530 - 0.6556) | 0.6559 (0.6537 - 0.6573) | 70654.30 (70221.32 - 71410.20) | 2371.64 (2360.68 - 2393.14) | 314.95 (313.35 - 317.36) | 117.8 KB | 8.1 MB |
| rank 4, all | dense factors | 0.2046 (0.2039 - 0.2059) | 0.2001 (0.1988 - 0.2021) | 0.1936 (0.1924 - 0.1946) | 24041.88 (23543.31 - 24994.06) | 724.81 (723.57 - 725.92) | 90.05 (89.58 - 90.31) | 8.6 MB | 10.1 MB |
| rank 8, all | factor adjacency list | 0.6118 (0.6093 - 0.6135) | 0.6538 (0.6523 - 0.6556) | 0.6546 (0.6536 - 0.6554) | 70124.33 (70085.92 - 70189.54) | 2363.39 (2361.30 - 2366.34) | 343.41 (340.34 - 345.89) | 218.1 KB | 14.6 MB |
| rank 8, all | dense factors | 0.2042 (0.2038 - 0.2048) | 0.1995 (0.1990 - 0.2003) | 0.1948 (0.1946 - 0.1950) | 23508.79 (23426.51 - 23553.26) | 729.04 (724.36 - 731.69) | 90.31 (89.96 - 90.65) | 8.6 MB | 10.1 MB |
| rank 16, all | factor adjacency list | 0.6134 (0.6112 - 0.6149) | 0.6581 (0.6571 - 0.6600) | 0.6594 (0.6552 - 0.6626) | 71210.91 (71039.35 - 71419.03) | 2448.65 (2436.16 - 2456.55) | 402.74 (400.20 - 407.42) | 412.2 KB | 27.6 MB |
| rank 16, all | dense factors | 0.2038 (0.2031 - 0.2043) | 0.2043 (0.2035 - 0.2057) | 0.2045 (0.2039 - 0.2052) | 23447.10 (23377.90 - 23535.47) | 751.33 (740.78 - 765.14) | 95.07 (94.75 - 95.59) | 8.6 MB | 10.2 MB |
| rank 32, all | factor adjacency list | 0.6093 (0.6085 - 0.6099) | 0.6517 (0.6502 - 0.6532) | 0.6597 (0.6570 - 0.6610) | 70718.96 (70495.38 - 71154.24) | 2528.94 (2500.51 - 2551.48) | 611.20 (607.38 - 616.12) | 796.7 KB | 53.6 MB |
| rank 32, all | dense factors | 0.2055 (0.2038 - 0.2071) | 0.2018 (0.2012 - 0.2029) | 0.2090 (0.2086 - 0.2097) | 24172.45 (23761.51 - 24874.96) | 738.47 (736.19 - 742.57) | 97.79 (97.39 - 98.25) | 8.7 MB | 10.3 MB |
| rank 64, all | factor adjacency list | 0.6112 (0.6085 - 0.6150) | 0.6561 (0.6557 - 0.6565) | 0.6627 (0.6610 - 0.6650) | 70432.20 (70028.63 - 70812.25) | 2767.97 (2749.20 - 2793.07) | 839.15 (835.69 - 843.70) | 1.6 MB | 107.6 MB |
| rank 64, all | dense factors | 0.2053 (0.2049 - 0.2061) | 0.2005 (0.1996 - 0.2015) | 0.2074 (0.2050 - 0.2096) | 23827.85 (23660.64 - 24051.81) | 728.76 (721.26 - 733.83) | 100.51 (99.92 - 101.03) | 8.9 MB | 10.5 MB |
| rank 4, abs-std k = 0 | factor adjacency list | 0.5999 (0.5986 - 0.6025) | 0.6457 (0.6406 - 0.6488) | 0.6482 (0.6470 - 0.6491) | 69327.82 (69309.41 - 69354.70) | 2348.09 (2301.14 - 2411.47) | 301.01 (298.51 - 303.49) | 57.2 KB (55.8 KB - 58.4 KB) | 4.2 MB (4.1 MB - 4.3 MB) |
| rank 4, abs-std k = 0 | dense factors | 0.2034 (0.2026 - 0.2047) | 0.1994 (0.1983 - 0.2013) | 0.1953 (0.1952 - 0.1955) | 23618.30 (23555.38 - 23682.54) | 730.29 (714.75 - 754.54) | 90.40 (90.28 - 90.56) | 8.6 MB | 10.1 MB |
| rank 8, abs-std k = 0 | factor adjacency list | 0.6092 (0.6080 - 0.6116) | 0.6517 (0.6476 - 0.6547) | 0.6559 (0.6543 - 0.6586) | 69851.38 (69571.43 - 70153.31) | 2345.52 (2338.07 - 2354.43) | 314.00 (313.43 - 314.95) | 98 KB (96.8 KB - 98.8 KB) | 6.8 MB (6.8 MB - 6.9 MB) |
| rank 8, abs-std k = 0 | dense factors | 0.2047 (0.2045 - 0.2049) | 0.1991 (0.1968 - 0.2010) | 0.1951 (0.1943 - 0.1964) | 23703.99 (23452.43 - 23954.42) | 732.52 (724.70 - 744.70) | 90.38 (90.28 - 90.45) | 8.6 MB | 10.1 MB |
| rank 16, abs-std k = 0 | factor adjacency list | 0.6107 (0.6106 - 0.6108) | 0.6554 (0.6533 - 0.6590) | 0.6562 (0.6541 - 0.6596) | 70604.41 (70183.88 - 70959.32) | 2405.02 (2364.63 - 2484.11) | 331.21 (328.94 - 334.40) | 176.6 KB (175.6 KB - 178.7 KB) | 12 MB (12 MB - 12 MB) |
| rank 16, abs-std k = 0 | dense factors | 0.2053 (0.2043 - 0.2060) | 0.2034 (0.2014 - 0.2049) | 0.2035 (0.2027 - 0.2050) | 24107.73 (23511.69 - 24867.86) | 743.47 (742.94 - 743.86) | 94.59 (94.28 - 94.76) | 8.6 MB | 10.2 MB |
| rank 32, abs-std k = 0 | factor adjacency list | 0.6123 (0.6094 - 0.6145) | 0.6522 (0.6467 - 0.6614) | 0.6525 (0.6500 - 0.6549) | 70442.46 (70246.15 - 70637.97) | 2397.01 (2375.64 - 2431.12) | 361.76 (360.33 - 363.12) | 330.4 KB (328.2 KB - 332.3 KB) | 22.8 MB (22.8 MB - 22.8 MB) |
| rank 32, abs-std k = 0 | dense factors | 0.2046 (0.2030 - 0.2055) | 0.2018 (0.2003 - 0.2037) | 0.2085 (0.2079 - 0.2092) | 23620.08 (23375.95 - 23824.28) | 737.58 (730.95 - 742.60) | 98.19 (95.62 - 101.78) | 8.7 MB | 10.3 MB |
| rank 64, abs-std k = 0 | factor adjacency list | 0.6101 (0.6082 - 0.6122) | 0.6565 (0.6550 - 0.6592) | 0.6616 (0.6592 - 0.6662) | 70450.35 (69848.74 - 71215.34) | 2530.97 (2488.00 - 2589.46) | 548.14 (545.51 - 550.74) | 638 KB (634.9 KB - 640.5 KB) | 44 MB (44 MB - 44 MB) |
| rank 64, abs-std k = 0 | dense factors | 0.2044 (0.2027 - 0.2055) | 0.2005 (0.1998 - 0.2010) | 0.2077 (0.2069 - 0.2086) | 24383.88 (23600.57 - 24964.01) | 757.69 (732.28 - 803.86) | 100.31 (99.78 - 100.59) | 8.9 MB | 10.5 MB |
| rank 4, abs-std k = 1 | factor adjacency list | 0.6000 (0.5957 - 0.6025) | 0.6422 (0.6399 - 0.6442) | 0.6492 (0.6468 - 0.6514) | 70172.28 (68544.40 - 72836.22) | 2286.39 (2275.26 - 2298.33) | 297.19 (293.86 - 301.62) | 32.4 KB (32.3 KB - 32.8 KB) | 2.5 MB (2.5 MB - 2.5 MB) |
| rank 4, abs-std k = 1 | dense factors | 0.2034 (0.2027 - 0.2039) | 0.1982 (0.1976 - 0.1987) | 0.1933 (0.1919 - 0.1941) | 23533.79 (23439.21 - 23602.97) | 718.42 (716.46 - 719.45) | 91.80 (89.31 - 96.24) | 8.6 MB | 10.1 MB |
| rank 8, abs-std k = 1 | factor adjacency list | 0.5981 (0.5962 - 0.5993) | 0.6476 (0.6451 - 0.6497) | 0.6466 (0.6447 - 0.6488) | 69206.94 (68962.86 - 69509.65) | 2324.45 (2313.09 - 2335.26) | 305.10 (297.60 - 316.38) | 45.2 KB (44.5 KB - 45.6 KB) | 3.4 MB (3.4 MB - 3.4 MB) |
| rank 8, abs-std k = 1 | dense factors | 0.2050 (0.2046 - 0.2055) | 0.1994 (0.1990 - 0.2001) | 0.1956 (0.1942 - 0.1963) | 23844.45 (23807.00 - 23886.92) | 754.35 (726.16 - 806.38) | 92.60 (90.17 - 95.74) | 8.6 MB | 10.1 MB |
| rank 16, abs-std k = 1 | factor adjacency list | 0.6064 (0.6021 - 0.6140) | 0.6433 (0.6387 - 0.6526) | 0.6522 (0.6470 - 0.6617) | 70123.62 (69535.71 - 70432.16) | 2312.13 (2277.29 - 2352.05) | 306.48 (303.34 - 311.01) | 74.1 KB (73.2 KB - 74.8 KB) | 5.3 MB (5.3 MB - 5.3 MB) |
| rank 16, abs-std k = 1 | dense factors | 0.2043 (0.2031 - 0.2053) | 0.2029 (0.2026 - 0.2034) | 0.2048 (0.2032 - 0.2060) | 23693.54 (23557.61 - 23822.56) | 734.33 (732.51 - 737.60) | 96.02 (94.14 - 99.55) | 8.6 MB | 10.2 MB |
| rank 32, abs-std k = 1 | factor adjacency list | 0.6077 (0.6036 - 0.6144) | 0.6420 (0.6407 - 0.6429) | 0.6479 (0.6460 - 0.6511) | 69598.55 (69169.63 - 70315.27) | 2308.44 (2273.77 - 2337.87) | 314.34 (312.04 - 315.77) | 131.8 KB (131.1 KB - 132.1 KB) | 9.3 MB (9.2 MB - 9.3 MB) |
| rank 32, abs-std k = 1 | dense factors | 0.2055 (0.2040 - 0.2070) | 0.2016 (0.2004 - 0.2023) | 0.2088 (0.2076 - 0.2102) | 23798.85 (23679.25 - 23999.65) | 734.68 (732.22 - 737.65) | 96.59 (96.18 - 96.94) | 8.7 MB | 10.3 MB |
| rank 64, abs-std k = 1 | factor adjacency list | 0.6033 (0.5999 - 0.6096) | 0.6542 (0.6463 - 0.6588) | 0.6498 (0.6456 - 0.6535) | 71563.61 (69655.26 - 75050.97) | 2372.51 (2345.69 - 2395.28) | 342.93 (338.18 - 346.56) | 247.3 KB (245.8 KB - 248.3 KB) | 17.4 MB (17.3 MB - 17.4 MB) |
| rank 64, abs-std k = 1 | dense factors | 0.2046 (0.2035 - 0.2064) | 0.2008 (0.1996 - 0.2016) | 0.2076 (0.2071 - 0.2083) | 23481.71 (23397.75 - 23533.00) | 744.27 (735.06 - 753.91) | 100.51 (99.25 - 102.91) | 8.9 MB | 10.5 MB |

## Equivalence with the reference implementation

| Format | Reference | Evaluations | Same predictions | Within tolerance | Max epsilon | Max error vs float64 | Reference's error vs float64 | Max \|logit\| | Benchmark batches | Batches: same predictions | Batches within tolerance |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense+mask | pruned dense | 75 | yes | 75 / 75 | 0.0e+00 | 1.4e-05 | 1.4e-05 | 113 | 405 | yes | 405 / 405 |
| COO | pruned dense | 75 | yes | 75 / 75 | 1.5e-05 | 1.7e-05 | 1.4e-05 | 113 | 405 | yes | 405 / 405 |
| CSR | pruned dense | 75 | yes | 75 / 75 | 1.5e-05 | 1.4e-05 | 1.4e-05 | 113 | 405 | yes | 405 / 405 |
| adjacency list | pruned dense | 75 | yes | 75 / 75 | 3.4e-05 | 3.2e-05 | 1.4e-05 | 113 | 405 | yes | 405 / 405 |
| factor adjacency list | dense factors | 45 | yes | 23 / 45 | 1.6e-04 | 1.5e-04 | 3.1e-05 | 127 | 405 | yes | 390 / 405 |

Evaluations cover 5,000 validation + 10,000 test images per model. Same predictions: identical predicted class for every image and identical accuracy. Within tolerance: the project's criterion, allclose(atol=1e-5, rtol=1e-4) against the FP32 reference as well. Float64 columns: largest distance of the format and of the FP32 reference from an exact float64 computation of the same model, which separates rounding (different summation order, large logits) from errors.

## Agreement with Pranavi's CPU results

| Model | Format | Her CPU test acc | GPU test acc | Difference (images) | Same edges | Same bytes | Source |
|:---|---:|---:|---:|---:|---:|---:|---:|
| m42_lowrank_r16_abs_std_k0 | factor adjacency list | 52.58% | 52.58% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m42_lowrank_r16_abs_std_k1 | factor adjacency list | 21.76% | 21.76% | +0 | yes | yes | reports/low_rank_adjacency_k1.csv |
| m42_lowrank_r16_all | factor adjacency list | 63.19% | 63.19% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m42_lowrank_r32_abs_std_k0 | factor adjacency list | 61.56% | 61.56% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m42_lowrank_r32_abs_std_k1 | factor adjacency list | 26.33% | 26.33% | +0 | yes | yes | reports/low_rank_adjacency_k1.csv |
| m42_lowrank_r32_all | factor adjacency list | 85.60% | 85.60% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m42_lowrank_r4_abs_std_k0 | factor adjacency list | 7.12% | 7.12% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m42_lowrank_r4_abs_std_k1 | factor adjacency list | 9.52% | 9.52% | +0 | yes | yes | reports/low_rank_adjacency_k1.csv |
| m42_lowrank_r4_all | factor adjacency list | 10.31% | 10.31% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m42_lowrank_r64_abs_std_k0 | factor adjacency list | 61.42% | 61.42% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m42_lowrank_r64_abs_std_k1 | factor adjacency list | 26.09% | 26.09% | +0 | yes | yes | reports/low_rank_adjacency_k1.csv |
| m42_lowrank_r64_all | factor adjacency list | 88.33% | 88.33% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m42_lowrank_r8_abs_std_k0 | factor adjacency list | 22.06% | 22.06% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m42_lowrank_r8_abs_std_k1 | factor adjacency list | 7.99% | 7.99% | +0 | yes | yes | reports/low_rank_adjacency_k1.csv |
| m42_lowrank_r8_all | factor adjacency list | 26.20% | 26.20% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m42_magnitude_s50 | adjacency list | 88.05% | 88.05% | +0 | yes | - | reports/adjacency_list_mlp_benchmark.csv |
| m42_magnitude_s80 | adjacency list | 78.52% | 78.52% | +0 | yes | - | reports/adjacency_list_mlp_benchmark.csv |
| m42_magnitude_s90 | adjacency list | 55.10% | 55.10% | +0 | yes | - | reports/adjacency_list_mlp_benchmark.csv |
| m42_magnitude_s95 | adjacency list | 37.18% | 37.18% | +0 | yes | - | reports/adjacency_list_mlp_benchmark.csv |
| m42_magnitude_s99 | adjacency list | 12.20% | 12.20% | +0 | yes | - | reports/adjacency_list_mlp_benchmark.csv |
| m42_random_p101_s50 | adjacency list | 65.43% | 65.43% | +0 | yes | - | reports/adjacency_list_mlp_benchmark.csv |
| m42_random_p101_s80 | adjacency list | 15.93% | 15.93% | +0 | yes | - | reports/adjacency_list_mlp_benchmark.csv |
| m42_random_p101_s90 | adjacency list | 10.52% | 10.52% | +0 | yes | - | reports/adjacency_list_mlp_benchmark.csv |
| m42_random_p101_s95 | adjacency list | 9.38% | 9.38% | +0 | yes | - | reports/adjacency_list_mlp_benchmark.csv |
| m42_random_p101_s99 | adjacency list | 10.00% | 10.00% | +0 | yes | - | reports/adjacency_list_mlp_benchmark.csv |
| m42_topk_per_neuron_s50 | adjacency list | 87.20% | 87.20% | +0 | yes | - | reports/adjacency_list_mlp_benchmark.csv |
| m42_topk_per_neuron_s80 | adjacency list | 66.16% | 66.16% | +0 | yes | - | reports/adjacency_list_mlp_benchmark.csv |
| m42_topk_per_neuron_s90 | adjacency list | 34.16% | 34.16% | +0 | yes | - | reports/adjacency_list_mlp_benchmark.csv |
| m42_topk_per_neuron_s95 | adjacency list | 18.77% | 18.77% | +0 | yes | - | reports/adjacency_list_mlp_benchmark.csv |
| m42_topk_per_neuron_s99 | adjacency list | 8.65% | 8.65% | +0 | yes | - | reports/adjacency_list_mlp_benchmark.csv |
| m43_lowrank_r16_abs_std_k0 | factor adjacency list | 64.07% | 64.07% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m43_lowrank_r16_abs_std_k1 | factor adjacency list | 18.11% | 18.11% | +0 | yes | yes | reports/low_rank_adjacency_k1.csv |
| m43_lowrank_r16_all | factor adjacency list | 68.99% | 68.99% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m43_lowrank_r32_abs_std_k0 | factor adjacency list | 72.79% | 72.79% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m43_lowrank_r32_abs_std_k1 | factor adjacency list | 26.25% | 26.25% | +0 | yes | yes | reports/low_rank_adjacency_k1.csv |
| m43_lowrank_r32_all | factor adjacency list | 85.33% | 85.33% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m43_lowrank_r4_abs_std_k0 | factor adjacency list | 7.73% | 7.73% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m43_lowrank_r4_abs_std_k1 | factor adjacency list | 13.07% | 13.07% | +0 | yes | yes | reports/low_rank_adjacency_k1.csv |
| m43_lowrank_r4_all | factor adjacency list | 10.00% | 10.00% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m43_lowrank_r64_abs_std_k0 | factor adjacency list | 74.96% | 74.96% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m43_lowrank_r64_abs_std_k1 | factor adjacency list | 24.39% | 24.39% | +0 | yes | yes | reports/low_rank_adjacency_k1.csv |
| m43_lowrank_r64_all | factor adjacency list | 88.15% | 88.15% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m43_lowrank_r8_abs_std_k0 | factor adjacency list | 35.21% | 35.21% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m43_lowrank_r8_abs_std_k1 | factor adjacency list | 10.43% | 10.43% | +0 | yes | yes | reports/low_rank_adjacency_k1.csv |
| m43_lowrank_r8_all | factor adjacency list | 33.55% | 33.55% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m44_lowrank_r16_abs_std_k0 | factor adjacency list | 52.96% | 52.96% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m44_lowrank_r16_abs_std_k1 | factor adjacency list | 37.44% | 37.44% | +0 | yes | yes | reports/low_rank_adjacency_k1.csv |
| m44_lowrank_r16_all | factor adjacency list | 67.80% | 67.80% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m44_lowrank_r32_abs_std_k0 | factor adjacency list | 66.72% | 66.72% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m44_lowrank_r32_abs_std_k1 | factor adjacency list | 39.68% | 39.68% | +0 | yes | yes | reports/low_rank_adjacency_k1.csv |
| m44_lowrank_r32_all | factor adjacency list | 86.74% | 86.74% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m44_lowrank_r4_abs_std_k0 | factor adjacency list | 14.86% | 14.86% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m44_lowrank_r4_abs_std_k1 | factor adjacency list | 9.99% | 9.99% | +0 | yes | yes | reports/low_rank_adjacency_k1.csv |
| m44_lowrank_r4_all | factor adjacency list | 13.53% | 13.53% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m44_lowrank_r64_abs_std_k0 | factor adjacency list | 71.28% | 71.28% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m44_lowrank_r64_abs_std_k1 | factor adjacency list | 37.35% | 37.35% | +0 | yes | yes | reports/low_rank_adjacency_k1.csv |
| m44_lowrank_r64_all | factor adjacency list | 88.41% | 88.41% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m44_lowrank_r8_abs_std_k0 | factor adjacency list | 42.26% | 42.26% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m44_lowrank_r8_abs_std_k1 | factor adjacency list | 10.19% | 10.19% | +0 | yes | yes | reports/low_rank_adjacency_k1.csv |
| m44_lowrank_r8_all | factor adjacency list | 33.18% | 33.18% | +0 | yes | yes | reports/low_rank_adjacency.csv |

60 of 60 models give exactly the same test accuracy. Her runs compute in float64 on the FP32 values in NumPy; these run in FP32 on the device, so a few borderline images can flip.

## Consistency with the original sweep

- Accuracy: 78 of 78 models give the same test accuracy as the original sweep (`results/mlp/cuda1/evaluate`, same checkpoints); 78 give bit-identical logits.

| Format | Batch | Models | Latency now / before (median) | Range | Within 5% |
|:---|---:|---:|---:|---:|---:|
| pruned dense | 1 | 48 | 1.008 | 0.990 - 1.033 | 100% |
| pruned dense | 32 | 48 | 1.001 | 0.984 - 1.014 | 100% |
| pruned dense | 256 | 48 | 1.005 | 0.986 - 1.026 | 100% |
| dense+mask | 1 | 45 | 1.004 | 0.990 - 1.021 | 100% |
| dense+mask | 32 | 45 | 0.998 | 0.977 - 1.013 | 100% |
| dense+mask | 256 | 45 | 1.008 | 0.997 - 1.023 | 100% |
| COO | 1 | 45 | 1.007 | 0.986 - 1.021 | 100% |
| COO | 32 | 45 | 1.000 | 0.983 - 1.012 | 100% |
| COO | 256 | 45 | 1.003 | 0.982 - 1.018 | 100% |
| CSR | 1 | 45 | 1.004 | 0.987 - 1.024 | 100% |
| CSR | 32 | 45 | 1.002 | 0.984 - 1.029 | 100% |
| CSR | 256 | 45 | 1.003 | 0.985 - 1.023 | 100% |

`runs.csv` has one row per benchmark run (latency, memory and every energy field).
