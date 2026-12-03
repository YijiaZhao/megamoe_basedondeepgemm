# SM120 MegaMoE (RTX 6000D): W4A8 and W4A4 (MXFP4 / NVFP4)

W4A4 (MXFP4, NVFP4) and W4A8 (MXFP4 weights x MXFP8 activations) on one kernel:

| File | What |
|---|---|
| `deep_gemm/include/deep_gemm/impls/sm120_fp4_mega_moe.cu` | kernel + torch extension, one build per format (`SM120_FP4_NV`, `SM120_FP4_A8`) and transport (`SM120_FP4_GIN`) |
| `deep_gemm/include/deep_gemm/impls/sm120_fp4_mega_moe_gin.cu` | NIC transport session (host only): NCCL window, peer pointers, GIN device communicator |
| `deep_gemm/mega/sm120_fp4.py` | `Sm120Fp4MegaMoeBuffer`, `fp4_mega_moe_sm120`, `transform_fp4_weights_for_mega_moe_sm120`, `nvfp4_global_scales` |
| `tests/test_mega_moe_sm120_fp4.py` | correctness (`verify`), timing (`bench`) |
| [`ENV.md`](../sm120_6000d/ENV.md) | the environment variables it reads (none is needed; none changes the kernel) |

EP over PCIe P2P (or the NIC, see Transport), one persistent kernel per rank, no cross-rank barrier. The dispatch and the FC1 epilogue quantize
the activations; FC1 / FC2 run swap-AB `mma.sync`:

| Format | Weights and activations | MMA |
|---|---|---|
| `mxfp4` | E2M1, UE8M0 scale per 32 | `kind::mxf4nvf4` m16n8k64 `scale_vec::2X` |
| `w4a8` | weights E2M1, activations E4M3, UE8M0 scale per 32 | `kind::mxf8f6f4` m16n8k32 `scale_vec::1X`, two per K64 |
| `nvfp4` | E2M1, UE4M3 scale per 16, fp32 global scales: per expert for W13 / W2 (`weight_scale_2`), per tensor for the FC1 / FC2 inputs (`input_scale`, the same on every rank) | `kind::mxf4nvf4` m16n8k64 `scale_vec::4X` |

```python
from deep_gemm.mega import sm120_fp4
l1, l2 = sm120_fp4.transform_fp4_weights_for_mega_moe_sm120((w13, w13_sf), (w2, w2_sf), 'nvfp4')
gs = sm120_fp4.nvfp4_global_scales(fc1_input_scale, fc2_input_scale, w13_scale_2, w2_scale_2)  # nvfp4 only
buf = sm120_fp4.Sm120Fp4MegaMoeBuffer(group, 'nvfp4', num_experts, max_tokens_per_rank, top_k, hidden, inter)
sm120_fp4.fp4_mega_moe_sm120(y, x, topk_ids, topk_weights, l1, l2, buf, gs, activation_clamp=limit)
```

```bash
torchrun --nproc-per-node 8 tests/test_mega_moe_sm120_fp4.py verify mxfp4    # or nvfp4 / w4a8
torchrun --nproc-per-node 8 tests/test_mega_moe_sm120_fp4.py bench nvfp4 2 4 8 16 64 256 512 1024   # or mxfp4 / w4a8
```

## Where to use it

**This kernel is for decode-size batches: fewer than 256 tokens per rank and at most 128 tokens per local expert**
(tokens per expert = tokens per rank × top-k × ranks / experts). It is one persistent kernel per rank that streams every
active expert's weights once per call and moves tokens and partials itself; its tile shapes and work order are chosen
for that range. Above it, use a grouped-GEMM MoE: this kernel is not tuned there, and this document gives no numbers
there.

Against gc-moe on the same GPUs, with the same weights, routing and timing (see [vs gc-moe](#vs-gc-moe)), at up to 128
tokens per rank:

* MXFP4: faster at every point, both models.
* W4A8: faster at every point, except GLM-5.3-Flash at 128 tokens per rank (589.8 vs 535.8 µs).
* NVFP4: faster at every point on GLM-5.3-Flash; slower on DeepSeek-V4.1-Flash at 6-64 tokens per rank (by 0.7-5.2 %).

## Test hosts

Two kinds of 8x RTX 6000D host, the same GPUs, CPUs (2x AMD EPYC 9575F), driver (580.95.05) and NICs (4x ConnectX-8),
but a different PCIe fabric. The kernel moves tokens and partials over PCIe P2P stores (no NVLink), so the fabric
decides which pairs can use P2P and the times on one host do not carry over to the other.

| | R6KD-BRCM (10.6.142.20) | R6KD-CX8aaS (10.6.142.1, .3, .6) |
|---|---|---|
| GPU pairs 0-1, 2-3, 4-5, 6-7 behind | one Broadcom PEX890xx Gen5 switch each, with one ConnectX-8 | the PCIe switch inside one ConnectX-8 each |
| `nvidia-smi topo -m`: pair / same socket / other socket | PIX / NODE / SYS | PXB / NODE / SYS |
| NIC ports up | 4 x 400 Gb/s (one port per ConnectX-8) | 8 x 400 Gb/s (both ports) |
| Transport this kernel is measured with | `'p2p'`: every pair over P2P | `'lsa_where_reachable'`: the 3 same-socket peers over P2P, the 4 others over the NIC |
| Tables measured on it | the EP8 tables "on 10.6.142.20"; [vs gc-moe](#vs-gc-moe) (first part); README's RTX 6000D rows | the EP8 timing tables (.6), the EP16 tables (.1 + .6), vs gc-moe's second part (.6), correctness and `stress` (.1 / .6) |

P2P write bandwidth with SM stores (16 B per thread, the way the kernel pushes rows), 64 MB per destination, GB/s (per
source GPU), [`bench/p2pbw.cu`](../sm120_6000d/bench/p2pbw.cu) (`nvcc -O3 -gencode=arch=compute_120a,code=sm_120a
p2pbw.cu -o p2pbw && ./p2pbw`):

| Writes | R6KD-BRCM (.20) | R6KD-CX8aaS (.6) |
|---|---:|---:|
| GPU 0 -> 1 (same switch) | 51.1 | 51.0 |
| GPU 0 -> 2 (same socket, other switch) | 51.1 | 51.1 |
| GPU 0 -> 4 (other socket) | 47.1 | 46.5 |
| GPU 0 -> 1, 2, 3 at once (same socket) | 51.2 | 51.1 |
| GPU 0 -> 2, 3 at once (one other switch) | 51.1 | 51.1 |
| GPU 0 -> 2, 4 at once (same socket and other socket) | 51.1 | **2.0** |
| GPU 0 -> all 7 at once | 51.2 | **1.5** |
| every GPU -> its 7 peers at once | 34.1 | **0.8** |
| every GPU -> its 3 same-socket peers at once | 50.2 | 37.9 |

On R6KD-CX8aaS any single path runs at full speed, but a GPU that writes to a GPU on the other socket and to one behind
another root port at the same time drops to 1.5-2 GB/s; an all-to-all over every pair, which is what an EP layer
does, gets 0.8 GB/s per GPU. Hence the transport table there: P2P only within a socket, the other socket over the NIC.
On R6KD-BRCM every pair can go over P2P at once.

The EP32 table ([EP32](#ep32-four-hosts-and-its-ep8--ep16-counterparts)) is from four further hosts of the CX8 kind (HLJ GPU043-046).

## Results (8x RTX 6000D)

### Correctness

Against a reference that applies the kernel's quantization (activations and SwiGLU output), max
relative L2 over ranks, every tokens-per-item width (8 / 16 / 32 / 64 and the automatic choice), 1-128 tokens per rank
with padding tokens:

| Shape | `w4a8` | `mxfp4` | `nvfp4` |
|---|---:|---:|---:|
| small (H 512 / I 256, 128 experts, top-6) | 1.74e-3 | 1.73e-3 | 1.79e-3 |
| readme (H 3840 / I 1280, 384 experts, top-8) | 1.71e-3 | 1.69e-3 | 4.11e-3 |
| wide (H 5120 / I 256, 128 experts, top-6: the dispatch sends each token in several shared-memory chunks) | 1.72e-3 | 1.69e-3 | 1.72e-3 |

The same values at EP8 over `'p2p'` (10.6.142.1, 10.6.142.20) and over `'lsa_where_reachable'` (10.6.142.6, 4 of the 7 peers over
the NIC). The NVFP4 readme value comes from the single-token case; likely the coarser UE4M3 scales of the FC2 input, not
checked further. EP16 (10.6.142.1 + .6, `'lsa_where_reachable'`, `NCCL_IB_TC=96`, small / readme): W4A8 1.78e-3 /
1.71e-3, MXFP4 1.77e-3 / 1.69e-3, NVFP4 1.79e-3 / 4.11e-3.
`stress` (`dsv41_eplb16` shape, 300 calls with random per-rank delays up to 2 ms; plain, `sparse` routing, and `hog`: a
GEMM competing on a side stream), every format, `'p2p'` (10.6.142.1) and `'lsa_where_reachable'` (10.6.142.6): 0
mismatching outputs, 0 kernel error words.

### Timing

Every number below is from `tests/test_mega_moe_sm120_fp4.py bench <fmt> <M...> lsa_where_reachable` (`p2p` on 10.6.142.20) with
`BENCH_SHAPE=<shape>`:

* One call per point, captured in a CUDA graph. Before each replay 256 MB are written (cold L2: in serving other layers
  run between two calls of one layer), `torch.cuda.synchronize()`, then `dist.barrier()`; CUDA events around the replay
  on each rank. 32 replays, the median of the last 30; three such passes, the median of the three. The tables give GPU
  0's value, µs per MoE layer (dispatch, both GEMMs, combine; the routing top-k is the caller's and not included).
* Balanced routing, weight 1/top-k: copy s of global token g goes to rank s * world / top-k + g % (world / top-k)
  ((g * top-k + s) % world when top-k does not divide the world), each rank hands the copies it receives, in (g, s) order, to its local experts in turn. Random
  E2M1 weight bytes with fixed scales (UE8M0 124 / E4M3 0x38). Global M = tokens over all ranks; tokens / rank = M / ranks; tokens / expert = tokens / rank * top-k * ranks / experts:
  every expert gets exactly that many (± 1 where it does not divide).
* Host: every EP8 table below on 10.6.142.6 (R6KD-CX8aaS: 8x RTX 6000D, GPUs in pairs behind a ConnectX-8's PCIe
  switch, 4 ConnectX-8 / 8 ports), driver 580, GPU clocks locked with `nvidia-smi -lgc 2430,2430` (the cards hold
  2302-2362 MHz under it), container
  `rhrh1234/glm53-dynamo:pd-cu130-rdma-flexible-20261114` with NCCL 2.32.3 preloaded ([NCCL version](#nccl-version);
  the EP16 and EP32 tables use the same container), `NCCL_IB_HCA` unset: NCCL maps the 3 peers of a rank's own CPU
  socket, so `'lsa_where_reachable'` sends to those over P2P and to the other 4 over the NIC (GIN). `NCCL_IB_TC=96`
  (the ports' lossless class, [`ENV.md`](../sm120_6000d/ENV.md)).

GLM-5.3-Flash (H 4096, I 2048, 256 experts, top-8), EP8:

| tokens / rank | global M | tokens / expert | MXFP4 | NVFP4 | W4A8 |
|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 0.2 | 169.0 | 170.1 | 168.3 |
| 2 | 16 | 0.5 | 242.4 | 251.5 | 244.2 |
| 4 | 32 | 1 | 398.1 | 419.4 | 400.3 |
| 8 | 64 | 2 | 400.4 | 422.1 | 403.5 |
| 16 | 128 | 4 | 403.4 | 423.6 | 408.0 |
| 32 | 256 | 8 | 438.3 | 458.9 | 446.6 |
| 64 | 512 | 16 | 459.7 | 473.9 | 473.3 |
| 128 | 1024 | 32 | 508.6 | 530.3 | 542.2 |
| 192 | 1536 | 48 | 570.4 | 595.4 | 621.9 |
| 224 | 1792 | 56 | 578.4 | 605.2 | 658.3 |

DeepSeek-V4.1-Flash (H 5120, I 2304, 384 experts, top-6), EP8:

| tokens / rank | global M | tokens / expert | MXFP4 | NVFP4 | W4A8 |
|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 0.1 | 180.1 | 182.9 | 180.5 |
| 2 | 16 | 0.2 | 248.5 | 256.4 | 252.0 |
| 4 | 32 | 0.5 | 413.4 | 437.3 | 417.6 |
| 8 | 64 | 1 | 757.2 | 838.4 | 761.1 |
| 16 | 128 | 2 | 763.3 | 849.3 | 769.8 |
| 32 | 256 | 4 | 766.8 | 851.2 | 773.2 |
| 64 | 512 | 8 | 802.8 | 876.0 | 819.5 |
| 128 | 1024 | 16 | 831.7 | 903.6 | 859.4 |
| 192 | 1536 | 24 | 868.7 | 932.2 | 891.0 |
| 224 | 1792 | 28 | 885.7 | 948.7 | 911.3 |

DeepSeek-V4-Flash (H 4096, I 2048, 256 experts, top-6), EP8:

| tokens / rank | global M | tokens / expert | MXFP4 | NVFP4 | W4A8 |
|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 0.2 | 152.6 | 155.2 | 153.8 |
| 2 | 16 | 0.4 | 200.8 | 205.8 | 202.6 |
| 4 | 32 | 0.8 | 317.9 | 332.3 | 320.2 |
| 8 | 64 | 1.5 | 398.3 | 418.1 | 401.5 |
| 16 | 128 | 3 | 401.3 | 422.2 | 405.2 |
| 32 | 256 | 6 | 410.6 | 427.4 | 417.2 |
| 64 | 512 | 12 | 448.8 | 464.8 | 461.9 |
| 128 | 1024 | 24 | 476.2 | 492.0 | 489.6 |
| 192 | 1536 | 36 | 534.6 | 561.1 | 576.3 |
| 224 | 1792 | 42 | 545.6 | 571.8 | 597.3 |

README shape (H 3840, I 1280, 384 experts, top-8), EP8:

| tokens / rank | global M | tokens / expert | MXFP4 | NVFP4 | W4A8 |
|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 0.2 | 135.6 | 144.4 | 139.6 |
| 2 | 16 | 0.3 | 179.4 | 186.9 | 182.0 |
| 4 | 32 | 0.7 | 266.1 | 278.8 | 270.9 |
| 8 | 64 | 1.3 | 361.8 | 379.2 | 365.8 |
| 16 | 128 | 2.7 | 363.2 | 382.4 | 371.1 |
| 32 | 256 | 5.3 | 371.5 | 385.6 | 376.8 |
| 64 | 512 | 10.7 | 427.4 | 445.9 | 449.7 |
| 128 | 1024 | 21.3 | 461.2 | 487.5 | 502.8 |
| 192 | 1536 | 32 | 507.6 | 528.1 | 553.2 |
| 224 | 1792 | 37.3 | 532.8 | 553.7 | 624.9 |

At 2-64 tokens per rank the call is the read of the active experts' weights from DRAM plus the routing / row / combine
round trips between the ranks.

EP8 on R6KD-BRCM (10.6.142.20), the other PCIe fabric ([Test hosts](#test-hosts)): `bench <fmt> <M...> p2p`, every pair
over P2P, otherwise as above except the container (`toklin/vllm-sm120:e10ecb6bd-p3`, its own NCCL) and the GPU clocks
(not locked). This host has no second host to pair with, so it has no EP16 tables.

GLM-5.3-Flash (H 4096, I 2048, 256 experts, top-8), EP8 on 10.6.142.20:

| tokens / rank | global M | tokens / expert | MXFP4 | NVFP4 | W4A8 |
|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 0.2 | 119.0 | 124.4 | 120.2 |
| 2 | 16 | 0.5 | 203.3 | 212.6 | 204.1 |
| 4 | 32 | 1 | 360.1 | 381.4 | 361.0 |
| 8 | 64 | 2 | 363.6 | 386.8 | 364.0 |
| 16 | 128 | 4 | 364.1 | 384.6 | 366.2 |
| 32 | 256 | 8 | 366.6 | 387.7 | 372.3 |
| 64 | 512 | 16 | 378.9 | 402.3 | 408.8 |
| 128 | 1024 | 32 | 454.3 | 494.8 | 588.7 |
| 192 | 1536 | 48 | 559.7 | 599.0 | 730.1 |
| 224 | 1792 | 56 | 591.3 | 627.8 | 781.8 |

DeepSeek-V4.1-Flash (H 5120, I 2304, 384 experts, top-6), EP8 on 10.6.142.20:

| tokens / rank | global M | tokens / expert | MXFP4 | NVFP4 | W4A8 |
|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 0.1 | 127.8 | 133.2 | 129.2 |
| 2 | 16 | 0.2 | 209.1 | 218.2 | 209.4 |
| 4 | 32 | 0.5 | 377.5 | 399.9 | 377.9 |
| 8 | 64 | 1 | 729.1 | 814.7 | 734.6 |
| 16 | 128 | 2 | 724.1 | 818.0 | 727.7 |
| 32 | 256 | 4 | 724.0 | 813.5 | 728.8 |
| 64 | 512 | 8 | 732.9 | 810.5 | 741.4 |
| 128 | 1024 | 16 | 753.7 | 831.6 | 807.0 |
| 192 | 1536 | 24 | 795.7 | 867.3 | 878.9 |
| 224 | 1792 | 28 | 831.5 | 890.0 | 919.2 |

DeepSeek-V4-Flash (H 4096, I 2048, 256 experts, top-6), EP8 on 10.6.142.20:

| tokens / rank | global M | tokens / expert | MXFP4 | NVFP4 | W4A8 |
|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 0.2 | 102.3 | 105.5 | 102.7 |
| 2 | 16 | 0.4 | 160.0 | 167.3 | 160.3 |
| 4 | 32 | 0.8 | 279.9 | 294.6 | 280.0 |
| 8 | 64 | 1.5 | 361.6 | 381.7 | 362.0 |
| 16 | 128 | 3 | 364.0 | 385.1 | 365.0 |
| 32 | 256 | 6 | 365.2 | 384.9 | 366.6 |
| 64 | 512 | 12 | 370.8 | 393.0 | 384.4 |
| 128 | 1024 | 24 | 403.1 | 427.5 | 436.9 |
| 192 | 1536 | 36 | 493.2 | 530.9 | 590.0 |
| 224 | 1792 | 42 | 511.8 | 552.2 | 624.3 |

README shape (H 3840, I 1280, 384 experts, top-8), EP8 on 10.6.142.20:

| tokens / rank | global M | tokens / expert | MXFP4 | NVFP4 | W4A8 |
|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 0.2 | 88.4 | 91.4 | 88.6 |
| 2 | 16 | 0.3 | 136.3 | 141.5 | 137.4 |
| 4 | 32 | 0.7 | 228.1 | 239.5 | 229.2 |
| 8 | 64 | 1.3 | 322.7 | 339.8 | 323.2 |
| 16 | 128 | 2.7 | 325.1 | 342.0 | 326.8 |
| 32 | 256 | 5.3 | 327.5 | 344.9 | 330.7 |
| 64 | 512 | 10.7 | 343.9 | 367.2 | 375.9 |
| 128 | 1024 | 21.3 | 386.4 | 416.7 | 491.8 |
| 192 | 1536 | 32 | 470.6 | 496.5 | 618.3 |
| 224 | 1792 | 37.3 | 538.3 | 544.5 | 689.1 |

EP16, two hosts (10.6.142.1 node rank 0 + 10.6.142.6, 16 ranks): `tests/test_mega_moe_sm120_fp4.py bench` as above,
launched like `bench/run_ep16.sh` (same docker flags, `NCCL_IB_TC=96`, `NCCL_IB_HCA` unset: each rank reaches the 3 GPUs of its own socket
over P2P, the other 12 over the NIC; container `rhrh1234/glm53-dynamo:pd-cu130-rdma-flexible-20261114` on both with NCCL
2.32.3 preloaded: `PYTHONPATH` / `LD_PRELOAD`, [NCCL version](#nccl-version)), GPU clocks locked with `nvidia-smi -lgc
2430,2430` (the cards hold 2302-2362 MHz under it), every one of the 16 GPUs idle before each run. The
values are the slowest rank's (every rank's median as above, then the maximum over the 16 ranks); the layer waits for it.

GLM-5.3-Flash (H 4096, I 2048, 256 experts, top-8), EP16:

| tokens / rank | global M | tokens / expert | MXFP4 | NVFP4 | W4A8 |
|---:|---:|---:|---:|---:|---:|
| 1 | 16 | 0.5 | 180.1 | 186.0 | 181.5 |
| 2 | 32 | 1 | 253.6 | 263.8 | 257.2 |
| 4 | 64 | 2 | 259.1 | 268.2 | 261.7 |
| 8 | 128 | 4 | 275.6 | 285.5 | 279.4 |
| 16 | 256 | 8 | 297.6 | 306.0 | 300.7 |
| 32 | 512 | 16 | 314.0 | 322.8 | 325.4 |
| 64 | 1024 | 32 | 334.0 | 345.0 | 369.6 |
| 128 | 2048 | 64 | 405.4 | 416.3 | 430.0 |
| 192 | 3072 | 96 | 524.9 | 540.7 | 588.1 |
| 224 | 3584 | 112 | 544.3 | 564.6 | 627.4 |

DeepSeek-V4.1-Flash (H 5120, I 2304, 384 experts, top-6), EP16:

| tokens / rank | global M | tokens / expert | MXFP4 | NVFP4 | W4A8 |
|---:|---:|---:|---:|---:|---:|
| 1 | 16 | 0.2 | 192.7 | 194.9 | 192.6 |
| 2 | 32 | 0.5 | 269.8 | 280.6 | 273.6 |
| 4 | 64 | 1 | 433.0 | 457.5 | 437.1 |
| 8 | 128 | 2 | 441.6 | 464.3 | 445.0 |
| 16 | 256 | 4 | 464.1 | 484.0 | 466.5 |
| 32 | 512 | 8 | 477.6 | 497.4 | 485.7 |
| 64 | 1024 | 16 | 502.5 | 524.2 | 511.8 |
| 128 | 2048 | 32 | 547.7 | 573.4 | 552.0 |
| 192 | 3072 | 48 | 595.6 | 616.0 | 642.5 |
| 224 | 3584 | 56 | 612.4 | 636.3 | 677.1 |

DeepSeek-V4-Flash (H 4096, I 2048, 256 experts, top-6), EP16:

| tokens / rank | global M | tokens / expert | MXFP4 | NVFP4 | W4A8 |
|---:|---:|---:|---:|---:|---:|
| 1 | 16 | 0.4 | 164.6 | 167.3 | 166.4 |
| 2 | 32 | 0.8 | 218.2 | 225.4 | 220.6 |
| 4 | 64 | 1.5 | 263.8 | 274.4 | 266.3 |
| 8 | 128 | 3 | 266.9 | 277.4 | 270.1 |
| 16 | 256 | 6 | 281.3 | 290.2 | 285.0 |
| 32 | 512 | 12 | 306.4 | 316.3 | 310.5 |
| 64 | 1024 | 24 | 324.3 | 331.7 | 341.3 |
| 128 | 2048 | 48 | 373.0 | 383.0 | 401.0 |
| 192 | 3072 | 72 | 487.2 | 510.4 | 549.0 |
| 224 | 3584 | 84 | 497.4 | 517.0 | 564.8 |

README shape (H 3840, I 1280, 384 experts, top-8), EP16:

| tokens / rank | global M | tokens / expert | MXFP4 | NVFP4 | W4A8 |
|---:|---:|---:|---:|---:|---:|
| 1 | 16 | 0.3 | 149.1 | 149.9 | 150.7 |
| 2 | 32 | 0.7 | 190.6 | 199.0 | 194.3 |
| 4 | 64 | 1.3 | 243.2 | 253.2 | 246.7 |
| 8 | 128 | 2.7 | 253.9 | 265.0 | 256.9 |
| 16 | 256 | 5.3 | 272.1 | 283.0 | 278.3 |
| 32 | 512 | 10.7 | 291.6 | 302.1 | 301.2 |
| 64 | 1024 | 21.3 | 311.1 | 323.4 | 343.2 |
| 128 | 2048 | 42.7 | 365.1 | 378.4 | 400.2 |
| 192 | 3072 | 64 | 430.0 | 434.8 | 491.2 |
| 224 | 3584 | 74.7 | 508.8 | 514.8 | 564.7 |

At 4-32 tokens per rank the slowest rank is up to 13 % behind GPU 0.

`NCCL_IB_TC=96` matters here: unset, the NIC transport's RDMA leaves on priority 0, which is lossy on these ports
([`ENV.md`](../sm120_6000d/ENV.md)); the 32 / 64-token items' FC2 partials (up to 64 rows per put) overflow its receive buffer at
EP16, and the ranks waiting on the dropped data fall behind by milliseconds.

#### EP32 (four hosts) and its EP8 / EP16 counterparts

Four other 8x RTX 6000D hosts (HLJ GPU043-046): GPUs in pairs behind a ConnectX-8's PCIe switch with its two 400 Gb/s
RoCE ports up (8 ports a host, one rail per port), lossless class priority 5 (`NCCL_IB_TC=160`). Container
`rhrh1234/glm53-dynamo:pd-cu130-rdma-flexible-20261114` with NCCL 2.32.3 preloaded ([NCCL version](#nccl-version)),
`'lsa_where_reachable'` (the 3 same-socket peers over P2P, every other rank over the NIC), GPU clocks locked with
`nvidia-smi -lgc 2430,2430` (the cards hold 2302-2362 MHz under it), every GPU idle before each run. DeepSeek-V4.1-Flash
with as many redundant experts as ranks (EPLB-sized: 392 / 400 / 416 experts, 49 / 25 / 13 local,
`BENCH_SHAPE=dsv41_eplb8 / 16 / 32`), the balanced routing above, automatic tile width; the slowest rank's value as in
the EP16 tables. 17-32 ranks run the `'_w32'` build ([Tokens per item](#tokens-per-item-tile_tokens0) for the widths).

W4A8:

| tokens / rank | tokens / expert (EP8 / 16 / 32) | EP8 | EP16 | EP32 |
|---:|---:|---:|---:|---:|
| 1 | 0.1 / 0.2 / 0.5 | 170.7 | 184.2 | 199.0 |
| 2 | 0.2 / 0.5 / 0.9 | 247.6 | 265.4 | 279.0 |
| 4 | 0.5 / 1.0 / 1.8 | 414.5 | 426.4 | 300.8 |
| 8 | 1.0 / 1.9 / 3.7 | 758.9 | 447.1 | 299.1 |
| 16 | 2.0 / 3.8 / 7.4 | 785.4 | 454.4 | 309.2 |
| 32 | 3.9 / 7.7 / 14.8 | 787.6 | 463.7 | 334.8 |
| 64 | 7.8 / 15.4 / 29.5 | 806.7 | 506.3 | 396.1 |
| 96 | 11.8 / 23.0 / 44.3 | 834.7 | 526.4 | 449.9 |
| 128 | 15.7 / 30.7 / 59.1 | 866.2 | 541.3 | 494.9 |
| 192 | 23.5 / 46.1 / 88.6 | 895.8 | 634.4 | 667.7 |
| 256 | 31.3 / 61.4 / 118.2 | 946.6 | 703.2 | 732.9 |
| 384 | 47.0 / 92.2 / 177.2 | 1121.0 | 1057.1 | 1002.6 |
| 512 | 62.7 / 122.9 / 236.3 | 1225.0 | 1166.4 | 1299.9 |

MXFP4 at 96 tokens per rank: 804.7 / 517.3 / 408.8 µs at EP8 / 16 / 32.

EP32 W4A8 `verify` (DeepSeek-V4.1-Flash + 32 redundant experts, the quantization-exact reference): max rel_l2 1.72e-3.
At EP32 the layer ends when the last FC2 partials have crossed the NIC: W4A8 per-phase stamps at 96 tokens per rank
(`stamps`, rank 0, µs from its first CTA): rows in at 99, GEMM work done at 358, the last partial in at 421, end 427.

### vs gc-moe

[gc-moe](https://github.com/Bruce-Lee-LY/gc-moe) at
[b731747](https://github.com/Bruce-Lee-LY/gc-moe/commit/b7317477ace99fbe399e0b73eea9329fa6595261) (2026-11-24, GC MoE
0.7.0). Its SM120 operator `sm120_fp8_fp4_gc_moe` supports only W4A8 (MXFP4 weights × FP8 activations), and only
P2P through symmetric memory.

Setup: EP8 on 8x RTX 6000D at 10.6.142.20 (R6KD-BRCM, all 8 GPUs P2P), every GPU idle before each run. This kernel
runs with `transport='p2p'`. Latencies are µs per call, the slowest rank's median.

The columns:

* **gc README**: the RTX PRO 5000 numbers in gc-moe's
  [`docs/pro5000_gc_moe.md`](https://github.com/Bruce-Lee-LY/gc-moe/blob/b7317477ace99fbe399e0b73eea9329fa6595261/docs/pro5000_gc_moe.md)
  (GC MoE 0.6.0, FlashInfer 0.7.3, 8x RTX PRO 5000). Its models are GLM5.2 and DeepSeek-V4.1-Flash, so only the
  DeepSeek-V4.1-Flash table has this column, at its 9 points.
* **gc inner=100** and **gc inner=1**: gc-moe's own benchmark at b731747, run on these GPUs with flashinfer 0.7.3:

  ```
  scripts/run_sm120.sh 8 bench --arms gc --inner-iters N \
      --num-tokens-per-rank-list 1,2,3,4,6,8,12,16,24,32,48,64,96,128,160,192,256,320,384,448,512 \
      --num-max-tokens-per-rank 512 --cuda-graph-max-tokens-per-rank 512
  ```

  GLM-5.3-Flash adds `--models glm5.2 --hidden 4096 --intermediate-hidden 2048` (E256, top-8).
  * inner=100 is its default. L2 is flushed once per window, then 100 graph replays are averaged, so 99 of the 100
    calls find the previous call's weights in L2.
  * inner=1 flushes L2 before every replay ([gc-moe#8](https://github.com/Bruce-Lee-LY/gc-moe/issues/8)).
  * Its routing is its own, not the balanced routing below.
* **gc** and **W4A8 / MXFP4 / NVFP4**: both implementations with [`bench/gc_moe_compare.py`](../sm120_6000d/bench/gc_moe_compare.py),
  using the same weights and the same routing:
  * Weights: bf16 `randn * 0.05` (seed 7 + rank), quantized to MXFP4 by gc-moe's own helper. NVFP4 uses the same
    E2M1 bytes, with each UE8M0 scale as an E4M3 scale (weight global scale 1). The activation global scales are
    amax / 2688 over all token counts.
  * Routing: balanced, every expert gets the same number of tokens.
  * Timing: one call per point in a CUDA graph. Before each replay, 256 MiB are zeroed (cold L2) and one int is
    all-reduced on the stream. CUDA events are recorded around the replay. 10 warm-up and 30 timed replays per point.
  * This is the like-for-like comparison.

GLM-5.3-Flash, EP8:

| tokens / rank | global M | gc inner=100 | gc inner=1 | gc | W4A8 | MXFP4 | NVFP4 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 138.6 | 175.6 | 164.9 | 120.8 | 118.8 | 124.9 |
| 2 | 16 | 213.7 | 250.4 | 243.3 | 204.8 | 202.8 | 213.0 |
| 3 | 24 | 260.7 | 305.5 | 322.1 | 280.6 | 280.6 | 296.9 |
| 4 | 32 | 270.0 | 315.6 | 401.8 | 360.4 | 360.4 | 383.0 |
| 6 | 48 | 309.2 | 358.7 | 402.1 | 362.5 | 362.5 | 385.0 |
| 8 | 64 | 330.5 | 380.7 | 406.1 | 364.5 | 362.5 | 387.1 |
| 12 | 96 | 352.3 | 403.1 | 410.3 | 366.6 | 364.5 | 387.1 |
| 16 | 128 | 367.9 | 414.0 | 414.3 | 365.6 | 364.5 | 387.1 |
| 24 | 192 | 398.6 | 446.6 | 435.8 | 367.6 | 366.6 | 387.0 |
| 32 | 256 | 370.4 | 422.6 | 418.4 | 371.7 | 366.6 | 389.1 |
| 48 | 384 | 398.6 | 462.7 | 435.8 | 388.1 | 370.7 | 393.2 |
| 64 | 512 | 405.8 | 458.7 | 441.5 | 409.6 | 378.8 | 403.4 |
| 96 | 768 | 475.7 | 534.8 | 498.8 | 464.9 | 402.4 | 423.9 |
| 128 | 1024 | 484.4 | 535.4 | 535.8 | 588.8 | 454.6 | 493.5 |
| 160 | 1280 | 545.4 | 597.9 | 626.9 | 688.1 | 536.6 | 579.0 |
| 192 | 1536 | 841.9 | 832.7 | 766.1 | 730.1 | 559.1 | 600.0 |

DeepSeek-V4.1-Flash, EP8:

| tokens / rank | global M | gc README | gc inner=100 | gc inner=1 | gc | W4A8 | MXFP4 | NVFP4 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 190.9 | 183.0 | 220.6 | 169.5 | 128.0 | 127.0 | 133.1 |
| 2 | 16 | 281.1 | 270.6 | 314.1 | 259.5 | 208.9 | 208.9 | 219.1 |
| 3 | 24 | – | 329.7 | 379.2 | 340.6 | 292.9 | 292.9 | 309.2 |
| 4 | 32 | 401.8 | 369.0 | 421.8 | 428.7 | 376.8 | 376.8 | 403.5 |
| 6 | 48 | – | 447.2 | 507.6 | 597.6 | 550.9 | 548.9 | 613.3 |
| 8 | 64 | 589.1 | 536.4 | 605.9 | 776.8 | 735.2 | 731.1 | 817.2 |
| 12 | 96 | – | 614.9 | 693.5 | 778.8 | 727.0 | 727.0 | 813.0 |
| 16 | 128 | 706.8 | 642.2 | 724.3 | 780.8 | 729.1 | 727.0 | 817.2 |
| 24 | 192 | – | 679.5 | 761.8 | 784.9 | 729.1 | 725.0 | 817.1 |
| 32 | 256 | 746.2 | 693.4 | 784.1 | 789.9 | 729.1 | 725.0 | 817.1 |
| 48 | 384 | – | 700.9 | 792.1 | 800.3 | 735.2 | 729.1 | 806.9 |
| 64 | 512 | 773.8 | 719.9 | 817.6 | 805.5 | 741.3 | 735.2 | 811.0 |
| 96 | 768 | – | 784.3 | 912.6 | 826.8 | 772.1 | 741.3 | 821.2 |
| 128 | 1024 | 852.9 | 752.2 | 845.2 | 838.2 | 802.8 | 753.6 | 833.5 |
| 160 | 1280 | – | 783.9 | 870.9 | 872.1 | 845.8 | 772.1 | 849.9 |
| 192 | 1536 | – | 838.9 | 919.3 | 902.3 | 880.6 | 797.7 | 868.3 |

Against the "gc" column (same script, weights and routing), this kernel is faster at (points of the tables above):

| Shape | tokens / rank | W4A8 | MXFP4 | NVFP4 |
|---|---|---:|---:|---:|
| GLM-5.3-Flash | 1-128 | 13 / 14 (not 128) | 14 / 14 | 14 / 14 |
| GLM-5.3-Flash | 1-192 | 14 / 16 (not 128, 160) | 16 / 16 | 16 / 16 |
| DeepSeek-V4.1-Flash | 1-128 | 14 / 14 | 14 / 14 | 6 / 14 (not 6-64) |
| DeepSeek-V4.1-Flash | 1-192 | 16 / 16 | 16 / 16 | 8 / 16 (not 6-64) |

Accuracy, same script, 8 tokens per rank: cosine similarity of the output to an fp32 reference that uses bf16
activations and the dequantized weights (minimum over ranks). The activation quantization error is included. MXFP4 is
lower because its activations are E2M1 too.

| Shape | gc | W4A8 | MXFP4 | NVFP4 |
|---|---:|---:|---:|---:|
| GLM-5.3-Flash | 0.9989 | 0.9989 | 0.9741 | 0.9864 |
| DeepSeek-V4.1-Flash | 0.9989 | 0.9989 | 0.9749 | 0.9863 |

EP8 on 10.6.142.6 (R6KD-CX8aaS). On this host, P2P between GPUs behind different root ports collapses (see
[Transport](#transport)). gc-moe supports only P2P, so gc runs with full P2P. This kernel runs with
`--transport lsa_where_reachable`. The gc columns come from gc-moe's own benchmark (same command as above). W4A8 / MXFP4 / NVFP4
come from `bench/gc_moe_compare.py` (cold L2). All values are the slowest rank's median, µs.

GLM-5.3-Flash, EP8 on 10.6.142.6:

| tokens / rank | global M | gc inner=100 | gc inner=1 | W4A8 | MXFP4 | NVFP4 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 230.0 | 262.8 | 161.8 | 161.8 | 165.9 |
| 2 | 16 | 482.6 | 484.1 | 245.8 | 243.7 | 254.0 |
| 3 | 24 | 678.7 | 637.7 | 327.7 | 325.6 | 340.0 |
| 4 | 32 | 1009.7 | 984.4 | 409.6 | 409.6 | 430.1 |
| 6 | 48 | 1659.1 | 1620.0 | 414.7 | 413.7 | 435.2 |
| 8 | 64 | 2322.2 | 2298.3 | 423.9 | 419.8 | 442.4 |
| 12 | 96 | 3554.9 | 3454.8 | 432.1 | 427.0 | 446.5 |
| 16 | 128 | 4691.4 | 4536.3 | 435.2 | 432.1 | 452.6 |
| 24 | 192 | 6828.6 | 6844.9 | 434.2 | 432.1 | 448.5 |
| 32 | 256 | 2585.6 | 2622.0 | 442.4 | 438.3 | 454.7 |
| 48 | 384 | 4105.5 | 3793.6 | 460.8 | 446.4 | 466.9 |
| 64 | 512 | 5552.8 | 4937.4 | 475.1 | 459.8 | 471.0 |
| 96 | 768 | 8541.6 | 8090.0 | 487.4 | 483.3 | 501.7 |
| 128 | 1024 | 11115.2 | 10863.3 | 563.2 | 507.9 | 530.4 |
| 160 | 1280 | 14692.6 | 14112.5 | 608.3 | 546.8 | 564.2 |
| 192 | 1536 | 18971.0 | 18934.5 | 641.0 | 560.1 | 583.7 |

DeepSeek-V4.1-Flash, EP8 on 10.6.142.6:

| tokens / rank | global M | gc inner=100 | gc inner=1 | W4A8 | MXFP4 | NVFP4 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 229.3 | 230.5 | 174.1 | 174.1 | 180.2 |
| 2 | 16 | 419.6 | 408.8 | 252.9 | 256.0 | 262.1 |
| 3 | 24 | 546.9 | 517.0 | 337.9 | 336.9 | 352.3 |
| 4 | 32 | 777.1 | 769.1 | 423.9 | 421.9 | 446.5 |
| 6 | 48 | 1399.6 | 1311.5 | 595.9 | 592.9 | 649.2 |
| 8 | 64 | 2157.4 | 1964.2 | 772.1 | 771.1 | 854.0 |
| 12 | 96 | 3523.4 | 3364.0 | 772.1 | 772.1 | 856.1 |
| 16 | 128 | 4557.2 | 4420.0 | 785.4 | 782.3 | 862.2 |
| 24 | 192 | 6906.7 | 6755.8 | 786.4 | 784.4 | 862.2 |
| 32 | 256 | 2385.6 | 2406.9 | 796.7 | 790.5 | 868.3 |
| 48 | 384 | 3843.1 | 3428.0 | 803.8 | 797.7 | 866.3 |
| 64 | 512 | 5074.2 | 4917.7 | 813.1 | 804.8 | 870.4 |
| 96 | 768 | 7682.6 | 7526.3 | 830.5 | 815.1 | 884.7 |
| 128 | 1024 | 10063.6 | 9934.3 | 846.8 | 831.5 | 899.1 |
| 160 | 1280 | 12915.0 | 12777.5 | 872.4 | 850.9 | 916.4 |
| 192 | 1536 | 15457.4 | 15385.2 | 886.8 | 860.1 | 927.7 |

### How the kernel spends the time

* Work order: each tile's FC2 items follow its FC1 items after `lag` tiles (FC1 of tile t + lag, then FC2 of tile t),
  so the partials go back over PCIe during the weight stream, not after it.
* Routing: each rank sends every peer its per-expert token counts first; the owners build the expert map from them
  before the token rows land.
* Cross-rank flags: one CTA polls the PCIe-written flags and republishes them on a local word, so the other CTAs do
  not read over PCIe. Flags are plain stores after `__threadfence_system`.
* Weight loads: streaming loads (`__ldcs`, evict-first): every call reads the weights from DRAM, and they need not
  stay in L2. With 8 tokens per item (one MMA per weight fragment) the GEMM loop is double-buffered: the next step's
  weights and scales are loaded while this step's MMAs run; with 16 / 32 / 64 the loop is unrolled twice instead.
* Activation ring (W4A8 items of 32 / 64 tokens, W4A4 items of 64): the 8 warps of a CTA work on the same token rows,
  so the rows go once into a shared-memory ring of K256 steps (3 stages W4A8, 4 W4A4; 51 / 36 KB with 64-token items,
  25.5 KB with W4A8 32-token items, over `s_tile`) instead of every warp loading them from global memory. Each warp
  copies its 1/8 of a step with 16 B `cp.async` once it has finished the step before, a full and an empty mbarrier per
  stage, no CTA-wide sync; padding rows are not copied. W4A4 32-token items do not use it (2 % slower there).
* L2 prefetch: at t=0 the CTAs that do not dispatch pull the locally known experts' FC1 weights (up to 64 MB); after
  the expert map each CTA pulls its static first item's weights and scales, at any tile count (at 1 token per rank
  the weights then arrive between the expert map and the rows).
* Activation layout: the staged token rows and the FC1 output store each K256 block in the order the GEMM lane reads
  it. W4A4 (32 words): word kc * 8 + h * 4 + c of the MMA order at c * 8 + kc * 2 + h, so one K256 step of a lane's
  sub-tile is two 16 B loads plus one scale load. W4A8 (64 words, E4M3): word t * 8 + h * 4 + c (K32 step t) at
  c * 16 + t * 2 + h, one 16 B load per K64 chunk. The quantization writes the rows in that order; nothing is moved
  twice.
* Tokens per work item: 8 / 16 / 32 / 64 (each weight fragment feeds 1 / 2 / 4 / 8 sub-tiles of 8 tokens, so an
  expert's weights pass through L2 fewer times). The 64-token build runs one CTA per SM (255 registers: at 128 the
  accumulators and the step's activations spill); `s_tile` (32 KB at 64 tokens) and the activation ring share one
  dynamic shared-memory block.
* Limits: up to 1024 tokens per rank at 16 ranks, top-8, with a NIC peer (`kMaxTiles`); H and I multiples of 256 (the
  GEMM loop's K256 steps). Up to 16 ranks and 256 local experts; a group of 17-32 ranks loads the `'_w32'` build
  (`-DSM120_FP4_MAX_WORLD=32`: up to 128 local experts, the GIN session with 21 × 32 signals), the same source.

NVFP4 is slower than MXFP4 because its weights carry twice the scale bytes (one E4M3 per 16 values).

#### Tokens per item (`tile_tokens=0`)

> **The automatic choice is an empirical default, not the optimum. Re-sweep it for the model, EP size, network and
> routing you deploy** (force each width: `tile_tokens=8 / 16 / 32 / 64`, or `TILE=8|16|32|64` for
> `tests/test_mega_moe_sm120_fp4.py bench` (with `bench/run_ep16.sh` at EP16); take the fastest per tokens per rank
> and change the rule in `sm120_fp4_mega_moe.cu`).

From e = T * top-k / local experts, the expert's I and the group size W:

| | I >= 2048 | I < 2048 |
|---|---|---|
| W <= 8 | 8 up to e 8, 16 below e 16, 32 below e 32, 64 from e 32 | 8 below e 16, 16 below e 48, 32 from e 48 |
| W > 8 | 8 up to e 8, 64 above | 8 below e 16, 16 from e 16 |
| W4A8, W <= 8 | as W4A4 | 8 below e 16, 16 below e 48, 64 from e 48 |
| W4A8, W > 8 | 8 up to e 12, 16 below e 16; then H >= 5120: 32 below e 48, else 16 below e 48; 64 from e 48 | 8 below e 32, 16 below e 96, 64 from e 96 |

The first two rows are W4A4. At EP16 W4A8's 16-token items hold out to higher e than W4A4's, except for experts of
H >= 5120 (DeepSeek-V4.1-Flash, 17.7 MB each): there a second pass of the weights costs more than the wider item, and
32-token items are 9-16 % faster at e 18-32 at EP16 (the CX8 hosts and the HLJ hosts) and 2-4 % at EP32 (HLJ hosts);
the H 4096 shapes gain nothing from them at e 16-32 (EP16, CX8: -4 to +1 %). The widths come from
forced 8 / 16 / 32 / 64 sweeps of the four shapes above (the README shape then H 3072) on these hosts (EP8 and EP16, MXFP4 and W4A8, 1-1024 tokens per
rank); where the shapes disagree on the fastest width the rule takes the one that loses least across them.

Why EP16 wants narrower items than EP8 at the same e: a NIC peer's FC2 partials leave in one put per source once all
of a tile's FC2 items (H / 128 of them) are done, so a wider item holds its rows back longer, and the rank waits for
the last tiles' puts at the end. P2P peers' partials are stored while the items run. At EP8 4 of 7 peers are NIC peers
on the same host, at EP16 12 of 15, 8 of them on the other host. Per-phase stamps, README shape MXFP4 at 320 tokens per
rank (µs from each rank's start, every rank: 8 at EP8, 16 at EP16; one replay each):

| | GPU work done | every partial in (wait) | end |
|---|---|---|---|
| EP8, 16-token items | 582-606 | 629-658 (30-72) | 645-673 |
| EP8, 32-token items | 532-567 | 594-625 (40-72) | 610-640 |
| EP16, 16-token items | 470-527 | 558-593 (35-116) | 573-610 |
| EP16, 32-token items | 433-467 | 550-616 (97-183) | 566-633 |

32-token items finish the GEMM work 37-60 µs earlier in both. At EP8 every rank then ends earlier, at 610-640 µs
(16-token items: 645-673); at EP16 the longer wait eats the gain.

#### Where the time is at 128-224 tokens per rank

Per-phase stamps (µs from rank 0's first CTA, EP8 on 10.6.142.6), GLM-5.3-Flash at 128 tokens per rank: MXFP4's rows of
every source are in at 97; W4A8's rows, twice the bytes, come from the NIC peers in chunks ([Transport](#transport)) and
the FC1 items start on the first ones. The GEMM work ends at 500 (W4A8) / 449 (MXFP4), the last partial is in at
524 / 486. The GEMM part is bound by the weight stream from DRAM, not by the MMAs.

## Transport

`Sm120Fp4MegaMoeBuffer(..., transport=)`, up to 32 ranks (more than 16: the `'_w32'` build). `'p2p'` (default): one `cudaMalloc` shared over `cudaIpc`,
every peer over PCIe P2P stores. Every other value is one NCCL symmetric window plus a per-pair transport table: each
pair of ranks uses P2P stores (LSA) or NCCL GIN puts through the NIC. The tables and their rules are FlashInfer's Cake
SM120 MegaMoE's (`cake_transport.py`), ported to `deep_gemm/mega/sm120_fp4_transport.py`. Which pairs can use P2P at
all is NCCL's peer mapping of the window, not a rule of this code: on the CX8 hosts (.1/.3/.6) NCCL maps only the GPUs
of one CPU socket when `NCCL_IB_HCA` lists all 8 NICs, and every pair with one NIC.

| `transport` | Pairs over P2P |
|---|---|
| `'all_gin'` | none: every other rank over the NIC |
| `'all_lsa'` | all; an error if NCCL does not map a pair |
| `'lsa_where_reachable'` | the pairs NCCL maps (e.g. the same host), the others over the NIC |
| `'auto'` | the table a setup probe picks: it times `all_gin`, `all_lsa`, `lsa_where_reachable` and `lsa_where_faster` (P2P where mapped and its measured pair bandwidth is at least the NIC's) in an all-to-all of one full call's bytes per destination (a token row out, a bf16 partial row back per route, top-k / world routes per token); a mixed table must beat the best uniform one by 3 % and repeat within 1.5×; rank 0 decides |
| `'tuned'` | the table recorded for this deployment (`'auto'` with `DG_SM120_TRANSPORT_RECORD=1` records it, [`ENV.md`](../sm120_6000d/ENV.md)); `all_gin` when none is |
| `(c0, c1, ...)` | an explicit `world × world` table: 0 on the diagonal, 1 P2P, 2 NIC, symmetric |

NIC peers get NCCL GIN puts (NCCL Device API, from inside the kernel): the payload is staged in this rank's window,
then put to the peer's window. The token rows for one peer (values, scales and metadata, one pool row each) are
staged packed in (its local expert, slot) order and go after the whole dispatch, to a receive region the peer reads
by that packed index: in one put, or, once a pair's rows reach 512 DeepSeek-V4.1 W4A8 rows' bytes over all its
sources (n rows × ranks × row bytes; about 86 tokens per rank at top-6, balanced; W4A4 rows are half the bytes), in 4
puts by quarters of the peer's local experts, each on its own signal. Then an FC1 item waits at its claim only for its
expert's quarter from every NIC source, and the FC1 work starts while the rest of the rows are still on the wire
(at 192-512 tokens per rank of the [EP32](#ep32-four-hosts-and-its-ep8--ep16-counterparts) table: 6-21 % against the one put at EP16 and EP32).
Below that size the dispatch is short and the waits cost more than they overlap, so the kernel keeps the one put; a
rank whose own rows stay below it runs a build of the kernel without the wait at the claim (even never taken, it slows
the item loop by ~3 % at 1-64 tokens per rank). The threshold is the HLJ hosts' EP8-32 crossover, not tuned further.
The partials of an FC2 tile go back once all of its FC2 items are done, one put per
source rank with its rows packed the same way. Each put adds its rows to a signal of the receiver (one per source and
kind; 1 for the routing counts), and the receiver waits for the number of rows it expects instead of a flag. The
window transports need a ProcessGroupNCCL group and NCCL with the Device API (the `nvidia-nccl-cu13` wheel), **2.32.3 or
later across hosts** ([NCCL version](#nccl-version)); call
`buffer.destroy()` before the process group is destroyed. On a host whose NICs cannot reach each other, pin one NIC:
`NCCL_IB_HCA==mlx5_0` ([`ENV.md`](../sm120_6000d/ENV.md)). On RoCE set `NCCL_IB_TC` to the lossless class ([`ENV.md`](../sm120_6000d/ENV.md)).

On the CX8 hosts every table above uses `'lsa_where_reachable'`: P2P writes from one GPU to GPUs behind several other
CPU root ports at once collapse on these hosts, so only same-socket pairs go over P2P.

### NCCL version

Across hosts use **NCCL 2.32.3 or later**. NCCL 2.30.7 (the containers above ship it) gives each GPU one GIN
connection through one NIC (NCCL's init log); 2.32.3 opens two, through the two NICs next to the GPU. EP16 on the CX8
hosts (.1 + .6), W4A8 at 32-128 tokens per rank, this code: with 2.30.7 one rank ends 2.3-2.5 ms behind the others on
every call; with 2.32.3 the slowest rank is within 1 % of GPU 0. The EP16 and EP32 tables above use 2.32.3.

The extension takes NCCL from the `nvidia-nccl-cu13` wheel (`nvidia.nccl`). Without reinstalling a container's torch, the
EP16 / EP32 runs unpack the wheel into a directory and put it first:

```bash
pip download nvidia-nccl-cu13==2.32.3 --no-deps -d whl && python -c "import zipfile,glob; zipfile.ZipFile(glob.glob('whl/*.whl')[0]).extractall('nccl232')"
docker run ... -e PYTHONPATH=/w/nccl232 -e LD_PRELOAD=/w/nccl232/nvidia/nccl/lib/libnccl.so.2 ...
```
