# H20 MegaMoE results — 2026-12-04

[Back to README](../README.md). Latest measured EP8 results for the four shapes below.

H20 EP8, 1830 MHz; all timings in microseconds (lower is better). **T = tokens per rank; global M = 8T.**
One operator per CUDA graph, cold L2, 30 samples, maximum of per-rank medians, balanced synthetic routing.
QoQ uses INT8 input; MXFP4 uses FP8 input. GCMoE W4A8 uses FP4 weights and FP8 activations.
Frontend and shared experts are excluded. All 72 QoQ/MXFP4 points passed two correctness seeds;
all 36 GCMoE timings were newly collected, without a new independent correctness verdict.
Every measurement passed pre/post GPU-idle checks. These are automatic tile-selection results.

EP16 was not remeasured for this revision. Its columns are reserved in the same four tables; “—” means unmeasured.
The earlier customer eight-layer/BF16-input protocol is different and must not be directly compared with this sweep.

#### H4096 / I1536 / E640 / top-8 (customer shape)

| Tokens/rank T | EP8 QoQ | EP8 MXFP4 | EP8 GCMoE W4A8 | EP16 QoQ | EP16 MXFP4 | EP16 GCMoE W4A8 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 60.2 | 72.1 | 92.0 | — | — | — |
| 2 | 89.5 | 94.7 | 110.7 | — | — | — |
| 4 | 130.0 | 158.0 | 185.5 | — | — | — |
| 8 | 224.5 | 268.4 | 293.3 | — | — | — |
| 16 | 274.4 | 328.5 | 354.7 | — | — | — |
| 32 | 277.9 | 332.6 | 353.8 | — | — | — |
| 64 | 289.1 | 342.9 | 358.7 | — | — | — |
| 128 | 490.4 | 632.3 | 413.0 | — | — | — |
| 256 | 684.2 | 778.0 | 620.2 | — | — | — |

#### GLM-5.3-Flash — H4096 / I2048 / E256 / top-8

| Tokens/rank T | EP8 QoQ | EP8 MXFP4 | EP8 GCMoE W4A8 | EP16 QoQ | EP16 MXFP4 | EP16 GCMoE W4A8 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 67.5 | 81.9 | 95.1 | — | — | — |
| 2 | 99.9 | 119.4 | 137.5 | — | — | — |
| 4 | 163.5 | 189.9 | 212.9 | — | — | — |
| 8 | 165.7 | 192.0 | 214.1 | — | — | — |
| 16 | 169.6 | 196.1 | 218.8 | — | — | — |
| 32 | 175.5 | 202.0 | 220.9 | — | — | — |
| 64 | 217.6 | 241.2 | 257.4 | — | — | — |
| 128 | 363.3 | 342.7 | 371.8 | — | — | — |
| 256 | 672.8 | 634.1 | 652.2 | — | — | — |

#### DeepSeek-V4.1-Flash — H5120 / I2304 / E384 / top-6

| Tokens/rank T | EP8 QoQ | EP8 MXFP4 | EP8 GCMoE W4A8 | EP16 QoQ | EP16 MXFP4 | EP16 GCMoE W4A8 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 83.6 | 93.7 | 108.9 | — | — | — |
| 2 | 124.7 | 150.2 | 165.2 | — | — | — |
| 4 | 211.3 | 253.5 | 281.0 | — | — | — |
| 8 | 300.2 | 357.1 | 392.6 | — | — | — |
| 16 | 303.7 | 360.4 | 396.0 | — | — | — |
| 32 | 310.7 | 366.9 | 387.3 | — | — | — |
| 64 | 530.3 | 683.7 | 438.4 | — | — | — |
| 128 | 724.1 | 831.5 | 550.1 | — | — | — |
| 256 | 1265.9 | 1167.2 | 893.7 | — | — | — |

#### DeepSeek-V4-Flash — H4096 / I2048 / E256 / top-6

| Tokens/rank T | EP8 QoQ | EP8 MXFP4 | EP8 GCMoE W4A8 | EP16 QoQ | EP16 MXFP4 | EP16 GCMoE W4A8 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 66.7 | 80.4 | 93.1 | — | — | — |
| 2 | 99.1 | 118.7 | 136.4 | — | — | — |
| 4 | 162.4 | 189.2 | 213.2 | — | — | — |
| 8 | 164.8 | 191.6 | 215.9 | — | — | — |
| 16 | 168.5 | 194.6 | 215.7 | — | — | — |
| 32 | 174.8 | 201.8 | 220.5 | — | — | — |
| 64 | 278.5 | 350.9 | 249.0 | — | — | — |
| 128 | 386.8 | 436.2 | 332.4 | — | — | — |
| 256 | 668.5 | 629.6 | 645.3 | — | — | — |

The implementation uses token-capacity-sized counters and 8/16/32-token compute tiles.
Small inputs retain compact n8 workspaces; explicit wider-tile overrides use preallocated padded storage.
Capacity remains bounded by available memory and index representation. EP16 changes are not runtime-validated by this EP8 sweep.

Measured kernel SHA256 (before configuration-interface cleanup): `6b23bfe388479b15b94679788b2edeb3faaa560eeade3b07a6048c33b388fdb8`.
[Raw final-version and GCMoE results](results/h20_ep8_final_20261204.json).

H20 production tuning is fixed in the implementation. No H20 tuning environment variables are required; token tile size is selected automatically.
