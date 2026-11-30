# B200 MegaMoE results (8x B200, SM100)

Back to the [README](../README.md); Hopper results: [H20_MEGAMOE_RESULTS.md](H20_MEGAMOE_RESULTS.md).

Three fused MegaMoE kernels on Blackwell, all built on AichenF/DeepGEMM branch `megamoe_nvfp4_dev` (commit `70ff91b`):

| Kernel | Activations | Weights | MMA |
|---|---|---|---|
| W-MXFP4 x A-FP8 | E4M3, per-32 UE8M0 (L1 input and L2 input) | E2M1, per-32 UE8M0 | `tcgen05.mma.cta_group::2.kind::mxf8f6f4.block_scale` (upstream DeepGEMM `sm100_fp8_fp4_mega_moe`) |
| W4A4 MXFP4 | E2M1, per-32 UE8M0 | E2M1, per-32 UE8M0 | `kind::mxf4.block_scale.block32` (new `sm100_fp4_fp4_mega_moe<32>`) |
| W4A4 NVFP4 | E2M1, per-16 UE4M3 | E2M1, per-16 UE4M3 | `kind::mxf4nvf4.block_scale.block16` (new `sm100_fp4_fp4_mega_moe<16>`) |

No software dequantisation anywhere: both operands' block scales are applied by the tensor core. The FP8-activation
kernel's FP4 weights are expanded to 8-bit smem containers by TMA (`16U4_ALIGN16B`), a requirement of the `mxf8f6f4` kind.

## Result table

Scale: Experts 384 (48 local per rank), Hidden 3072, Intermediate 1280, top-8, EP8; global M = 2 / 4 / 8 / 16 (one token per
active rank; M2 / M4 = ranks 0,4 / 0,1,4,5; M16 = 2 tokens per rank). Forced-balanced routing (`expert = s*48 + (g + 7s) % 48`,
weight 1/8), the same rule as the H20 table.

Kernel span on GPU 0, µs, median of the last 3 of 30 streamed replays, and (for the optimised kernels) the median of three
such runs (nsc-svg-slurm-1 job 3056923, 2026-11-30, SM clock locked at 1965 MHz):

| Global M | W-MXFP4 x A-FP8 (optimised upstream kernel) | W4A4 MXFP4 (new kernel) | W4A4 NVFP4 (new kernel) | W-MXFP4 x A-FP8, upstream baseline (DeepGEMM main `78b6900`) | H20 MXFP4 Mega-only (1830 MHz, [H20 doc](H20_MEGAMOE_RESULTS.md)) |
|---|---:|---:|---:|---:|---:|
| 2  | 34.5 | 33.6 | 34.6 | 47.2 | 38.8 |
| 4  | 34.9 | 36.9 | 37.3 | 50.5 | 47.4 |
| 8  | 42.2 | 42.3 | 43.2 | 53.2 | 56.7 |
| 16 | 49.1 | 46.8 | 47.1 | 61.2 | 76.2 |

(Current code: optimisations 1–22 below; at these sizes static slots are on, so the task ring (21) and the pull switch (22) are not in the path. The three runs per cell spread by ±1–4 µs on GPU 0. The W-MXFP4 x A-FP8 kernel's code
path at these sizes is the same as in the previous table (job 3037026, another node: 31.9 / 36.1 / 40.4 / 47.2); the difference
is node and run variance, not a code change. The upstream baseline and H20 columns come from their own earlier runs.)

Correctness: every cell has a relative RMSE of 0.23–0.25 % on every rank against a pure-torch reference (dequantised inputs,
fp32 matmul, bf16-rounded gate/up with clamp 10, SwiGLU, the kernel's own per-group requantisation rule for the intermediate).

Unoptimised starting point (the same kernels on their original barrier/pull path, event-based timing that also contains ~10 µs
of launch gaps): 56 / 57 / 62 / 68 (FP8 act), 56 / 57 / 64 / 67 (MXFP4), 59 / 60 / 67 / 73 (NVFP4).

Upstream baseline column: the official [deepseek-ai/DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) `main` at `78b6900` (2026-09, includes the
26/09 release), W4A8 `fp8xfp4` MegaMoE kernel without modification, built in the same container (needs the `elfutils` headers on the include
path for DeepJIT), run on the same node/job/clock with the same method. Its `tests/test_mega_moe.py` was only extended with the
forced-balanced routing, `--active-ranks` and the streamed `KSPAN` benchmark ([`sm100_b200/upstream_test_mega_moe.py`](../sm100_b200/upstream_test_mega_moe.py));
`--num-shared-experts 0`, no correctness reference in that run (the container has no DeepEP for the upstream legacy baseline).

## Measurement method

Per replay: 256 MiB L2 flush (memset) -> input copy into the symmetric buffer -> NCCL all-reduce on the stream (aligns the
ranks, no host sync or barrier between replays) -> MegaMoE kernel. 3 warm-up + 30 timed replays. The kernel duration comes
from the torch profiler (kineto) CUDA activity of the `mega_moe` kernel on GPU 0 (the analog of the H20 nsys kernel span);
report the median of the last 3. `tests/test_mega_moe.py ... --balanced --bench-stream 30` prints it as `KSPAN`.
Per-rank event timing (`STREAM`) is also printed; it includes launch gaps and is ~5–10 µs higher. The earlier per-iteration
host-barrier kineto method is 10–40 µs noisier for this collective kernel and was dropped.

GPU 0 starts first, so its span contains the wait for the slowest rank (~5–8 µs at M2); the H20 number has the same property.

## Comparison with GC MoE (W4A8, W4A4 MXFP4, W4A4 NVFP4; 1–256 tokens per rank)

GC MoE ([Bruce-Lee-LY/gc-moe](https://github.com/Bruce-Lee-LY/gc-moe) `fp8_fp4_gc_moe`, commit
[`af5a7a750800954f52b9ff28cc55d945ead48da6`](https://github.com/Bruce-Lee-LY/gc-moe/commit/af5a7a750800954f52b9ff28cc55d945ead48da6),
W-MXFP4 x A-FP8) against the three kernels here (current code, all defaults; W4A8 = W-MXFP4 x A-FP8). EP8 on one 8x B200 node,
all inter-GPU traffic over NVLink (symmetric memory; no NIC or PCIe P2P path), SM clock locked at 1965 MHz, symmetric buffers
sized for 512 tokens per rank. Every point runs the four kernels back to back in the same job; three independent jobs on three
nodes (nsc-svg-slurm-1 jobs 3060237 / 3060238 / 3060239, nodes gpu-163 / gpu-99 / gpu-169, 2026-11-30); each cell is the median
of the three jobs. The three jobs differ by at most ~2 µs per cell, so differences within ±2 % are noise.

Method: one call captured in a CUDA graph; per replay input copy -> 256 MiB memset (cold L2) -> NCCL all-reduce on the stream
(aligns the ranks) -> event -> graph replay -> event; 10 warm-up + 30 timed replays, median, GPU 0, µs. Tokens are per rank
(global M = 8x). Routing: balanced = every rank sends the same number of rows to every expert, random = random top-k. In
parentheses: difference against GC MoE (negative = faster here).

Correctness: W4A8 outputs are bitwise equal to GC MoE at every checked point. Against the pure-torch reference the relative
RMSE is 0.23–0.25 % for every format and shape (1 / 64 / 128 / 256 tokens per rank); the minimum cosine similarity against
an fp32 reference of the unquantised problem is 0.976 (W4A8 and GC MoE), 0.950 (MXFP4) and 0.970 (NVFP4), the precision of
the formats themselves.

GLM-5.3-Flash (E256, H4096, I2048, top-8), balanced routing:
| Tokens / rank | W4A8 | W4A4 MXFP4 | W4A4 NVFP4 | GC MoE |
|---:|---:|---:|---:|---:|
| 1 | 53.2 (−14.2%) | 55.1 (−11.1%) | 55.4 (−10.7%) | 62.0 |
| 2 | 69.7 (−11.3%) | 71.6 (−8.8%) | 73.7 (−6.1%) | 78.5 |
| 4 | 104.4 (−2.7%) | 104.5 (−2.6%) | 110.6 (+3.0%) | 107.3 |
| 8 | 104.5 (−2.7%) | 104.5 (−2.7%) | 110.6 (+3.0%) | 107.4 |
| 16 | 106.4 (−0.8%) | 106.5 (−0.7%) | 112.6 (+4.9%) | 107.3 |
| 32 | 108.5 (+1.0%) | 107.6 (+0.1%) | 112.6 (+4.9%) | 107.4 |
| 64 | 112.6 (+2.9%) | 112.6 (+3.0%) | 114.9 (+5.0%) | 109.4 |
| 128 | 118.8 (+2.7%) | 118.8 (+2.6%) | 127.0 (+9.7%) | 115.7 |
| 192 | 125.0 (−15.7%) | 116.8 (−21.2%) | 122.9 (−17.1%) | 148.2 |
| 256 | 129.2 (+1.2%) | 124.8 (−2.2%) | 131.1 (+2.7%) | 127.6 |

GLM-5.3-Flash (E256, H4096, I2048, top-8), random routing:
| Tokens / rank | W4A8 | W4A4 MXFP4 | W4A4 NVFP4 | GC MoE |
|---:|---:|---:|---:|---:|
| 1 | 57.4 (−10.0%) | 57.3 (−10.1%) | 59.4 (−7.0%) | 63.8 |
| 2 | 75.7 (−1.2%) | 73.7 (−3.9%) | 75.7 (−1.3%) | 76.7 |
| 4 | 86.0 (−3.2%) | 88.2 (−0.8%) | 92.2 (+3.7%) | 88.9 |
| 8 | 99.1 (−3.8%) | 100.4 (−2.5%) | 104.6 (+1.6%) | 103.0 |
| 16 | 104.5 (−2.6%) | 106.5 (−0.8%) | 110.6 (+3.1%) | 107.3 |
| 32 | 106.5 (−0.7%) | 106.6 (−0.7%) | 112.6 (+5.0%) | 107.3 |
| 64 | 110.7 (+0.3%) | 112.6 (+2.0%) | 115.6 (+4.7%) | 110.4 |
| 128 | 119.0 (−0.7%) | 118.7 (−0.9%) | 125.0 (+4.3%) | 119.8 |
| 192 | 129.0 (−14.1%) | 118.9 (−20.8%) | 123.0 (−18.1%) | 150.2 |
| 256 | 131.0 (+2.7%) | 125.0 (−2.0%) | 131.2 (+2.8%) | 127.6 |

DeepSeek-V4.1 (E384, H5120, I2304, top-6), balanced routing:
| Tokens / rank | W4A8 | W4A4 MXFP4 | W4A4 NVFP4 | GC MoE |
|---:|---:|---:|---:|---:|
| 1 | 61.3 (−4.3%) | 59.6 (−7.1%) | 61.4 (−4.2%) | 64.1 |
| 2 | 83.9 (+4.2%) | 82.0 (+1.9%) | 84.0 (+4.4%) | 80.5 |
| 4 | 108.5 (−2.5%) | 110.6 (−0.6%) | 115.7 (+3.9%) | 111.3 |
| 8 | 139.3 (−2.0%) | 139.3 (−2.0%) | 147.4 (+3.7%) | 142.1 |
| 16 | 140.1 (−1.2%) | 140.2 (−1.2%) | 147.6 (+4.0%) | 141.8 |
| 32 | 141.3 (−0.5%) | 141.2 (−0.5%) | 149.4 (+5.2%) | 142.0 |
| 64 | 145.4 (+2.5%) | 143.3 (+1.0%) | 151.6 (+6.8%) | 141.9 |
| 128 | 153.7 (+5.2%) | 149.5 (+2.4%) | 157.8 (+8.1%) | 146.0 |
| 192 | 159.8 (+8.0%) | 153.5 (+3.7%) | 164.0 (+10.8%) | 148.0 |
| 256 | 165.8 (+4.5%) | 159.6 (+0.6%) | 172.0 (+8.4%) | 158.7 |

DeepSeek-V4.1 (E384, H5120, I2304, top-6), random routing:
| Tokens / rank | W4A8 | W4A4 MXFP4 | W4A4 NVFP4 | GC MoE |
|---:|---:|---:|---:|---:|
| 1 | 69.4 (−3.9%) | 65.5 (−9.3%) | 65.6 (−9.1%) | 72.2 |
| 2 | 90.0 (+1.6%) | 83.9 (−5.2%) | 85.9 (−3.0%) | 88.5 |
| 4 | 108.4 (+1.0%) | 110.5 (+3.0%) | 114.7 (+6.9%) | 107.3 |
| 8 | 141.4 (−0.3%) | 141.3 (−0.4%) | 149.5 (+5.4%) | 141.9 |
| 16 | 163.7 (+1.8%) | 161.8 (+0.6%) | 170.0 (+5.7%) | 160.8 |
| 32 | 174.0 (+1.9%) | 172.1 (+0.7%) | 180.4 (+5.6%) | 170.8 |
| 64 | 182.4 (+4.4%) | 178.2 (+2.0%) | 188.4 (+7.9%) | 174.7 |
| 128 | 186.2 (+5.4%) | 179.2 (+1.4%) | 192.5 (+8.9%) | 176.8 |
| 192 | 198.6 (+8.7%) | 190.5 (+4.3%) | 204.8 (+12.1%) | 182.7 |
| 256 | 198.7 (+7.3%) | 190.4 (+2.9%) | 204.9 (+10.7%) | 185.1 |

README shape (E384, H3072, I1280, top-8), balanced routing:
| Tokens / rank | W4A8 | W4A4 MXFP4 | W4A4 NVFP4 | GC MoE |
|---:|---:|---:|---:|---:|
| 1 | 47.2 (−15.9%) | 47.1 (−16.0%) | 49.1 (−12.5%) | 56.1 |
| 2 | 55.3 (−13.8%) | 57.2 (−10.7%) | 59.4 (−7.4%) | 64.1 |
| 4 | 71.7 (−6.1%) | 71.8 (−6.0%) | 75.6 (−0.9%) | 76.3 |
| 8 | 86.0 (−5.4%) | 90.1 (−0.8%) | 94.0 (+3.4%) | 90.9 |
| 16 | 87.9 (−3.3%) | 90.3 (−0.6%) | 94.2 (+3.6%) | 90.9 |
| 32 | 88.1 (−3.4%) | 92.2 (+1.1%) | 94.3 (+3.4%) | 91.2 |
| 64 | 92.2 (−0.8%) | 96.3 (+3.6%) | 98.3 (+5.8%) | 92.9 |
| 128 | 98.3 (−10.1%) | 100.3 (−8.3%) | 102.4 (−6.3%) | 109.4 |
| 192 | 108.6 (−22.4%) | 108.6 (−22.4%) | 112.6 (−19.5%) | 139.9 |
| 256 | 110.6 (−32.8%) | 106.4 (−35.3%) | 110.6 (−32.8%) | 164.6 |

README shape (E384, H3072, I1280, top-8), random routing:
| Tokens / rank | W4A8 | W4A4 MXFP4 | W4A4 NVFP4 | GC MoE |
|---:|---:|---:|---:|---:|
| 1 | 53.2 (−8.3%) | 49.4 (−14.8%) | 51.2 (−11.7%) | 58.0 |
| 2 | 61.4 (−4.4%) | 59.2 (−7.8%) | 59.4 (−7.6%) | 64.2 |
| 4 | 65.4 (−7.3%) | 65.5 (−7.1%) | 67.5 (−4.2%) | 70.5 |
| 8 | 76.0 (−5.5%) | 80.7 (+0.3%) | 82.1 (+2.1%) | 80.4 |
| 16 | 84.2 (−4.8%) | 90.0 (+1.8%) | 92.1 (+4.2%) | 88.4 |
| 32 | 88.1 (−5.1%) | 92.1 (−0.8%) | 94.2 (+1.5%) | 92.9 |
| 64 | 92.1 (−1.0%) | 96.2 (+3.4%) | 96.3 (+3.5%) | 93.0 |
| 128 | 96.3 (−13.5%) | 100.4 (−9.8%) | 102.3 (−8.0%) | 111.2 |
| 192 | 108.4 (−22.6%) | 108.4 (−22.7%) | 112.6 (−19.6%) | 140.1 |
| 256 | 110.7 (−35.9%) | 106.5 (−38.3%) | 110.6 (−35.9%) | 172.6 |

Summary (60 points per format; faster than GC MoE by more than 2 % / within ±2 % / slower by more than 2 %):

| Kernel | Faster | Within ±2 % | Slower |
|---|---:|---:|---:|
| W4A8 | 31 | 17 | 12 |
| W4A4 MXFP4 | 25 | 26 | 9 |
| W4A4 NVFP4 | 19 | 4 | 37 |

The README shape is faster or within noise at 1–4 tokens per rank and 6–38 % faster from 128 tokens per rank in all three formats;
GLM-5.3-Flash W4A8 and MXFP4 are within ±3 % of GC MoE except 1 token (7–14 % faster) and 192 (14–21 % faster, a GC MoE slow
point), NVFP4 is 2–10 % slower from 4 tokens per rank except 192;
DeepSeek-V4.1 is 2–9 % slower at 64–256 tokens per rank for W4A8 (1–4 % for MXFP4). Where that gap sits (W4A8, 128 tokens,
phase stamps): compute (first MMA -> last L2 task) 145 µs here against 134.5 µs for GC MoE, tokens ready 24.7 against 19.7 µs.
The FP8-activation kernel's FP4 weights occupy 8-bit smem containers, so it keeps half the in-flight weight bytes per stage of
the W4A4 kernels; GC MoE computes on 140 SMs with 11 stages of BLOCK_K 128, and the same split, BLOCK_K and in-flight bytes
here are slower (see "Tried and kept off"). NVFP4 moves twice the scale-factor words of MXFP4 and is up to 8 % slower than MXFP4.

## End-to-end: frontend + MegaMoE (forced-balanced), 2026-09-28

Same method as the H20 E2E rows: the Fable frontend kernel (bf16 router logits in fp32, deterministic top-8, softmax over the 8
logits, activation quantisation written straight into the MegaMoE input views), then one D2D memcpy node that overrides its
routing with the forced-balanced assignment (`slot s -> rank s`, expert `s * 48 + (g + 7 s) % 48`, weight 1/8), then the MegaMoE
kernel, all in one CUDA graph. The frontend is the H20 `router_cc_lean_kernel` (CUDA-core K-split router, 128 router CTAs x 3
experts on the 148 SMs, plus one CTA that quantises the rows) built for `sm_100a` with three new quantisation modes for the B200
input formats (FP8 + per-32 UE8M0, MXFP4 + per-32 UE8M0, NVFP4 + per-16 UE4M3; `sm100_b200/fe_sm100/`). Ranks without a token
run the frontend on one all-zero row (left unrouted). Timing from the torch profiler on GPU 0, 30 streamed replays (L2 flush,
on-stream all-reduce, graph replay), median of the last 3; one pass per cell. **E2E** = frontend kernel start -> MegaMoE kernel
end; **Mega** = the MegaMoE kernel inside that graph; **FE** = frontend kernel; **gap** = frontend end -> MegaMoE start (the two
memcpy nodes plus the launch gap; 0.5 µs on ranks without a token, which have no memcpy). Correctness: relative RMSE 0.23–0.25 %
on every rank against the pure-torch reference fed with the frontend's quantised activation (M2 / M4 / M8 / M16, all formats).

| Kernel | Metric | M2 | M4 | M8 | M16 |
|---|---|---:|---:|---:|---:|
| W-MXFP4 x A-FP8 | **E2E** | **44.0** | **48.5** | **53.8** | **63.0** |
| | Mega | 36.1 | 40.7 | 46.5 | 54.6 |
| | FE / gap | 4.4 / 3.4 | 4.5 / 3.3 | 4.5 / 3.3 | 4.5 / 3.3 |
| W4A4 MXFP4 | **E2E** | **40.8** | **44.8** | **51.5** | **58.9** |
| | Mega | 32.9 | 37.0 | 43.6 | 50.5 |
| | FE / gap | 4.5 / 3.4 | 4.6 / 3.3 | 4.5 / 3.3 | 5.2 / 3.4 |
| W4A4 NVFP4 | **E2E** | **41.7** | **46.4** | **52.3** | **60.0** |
| | Mega | 33.9 | 38.8 | 44.7 | 51.7 |
| | FE / gap | 4.5 / 3.2 | 4.5 / 3.1 | 4.5 / 3.1 | 4.9 / 3.4 |

E2E = Mega + FE + gap within 0.1 µs in every cell. The frontend costs 4.5–5 µs (H20: 2.8; the B200 build has not been tuned:
the router streams the 2.4 MB bf16 router weight from HBM with 128 CTAs, the persisting-L2 window is on) and the forced-balanced
memcpy nodes 3 µs, so the E2E overhead over the kernel is ~8 µs at this scale. Reproduce: `bash sm100_b200/fe_sm100/run_e2e.sh
<fp8|mxfp4|nvfp4>` (builds the frontend extension with torch's JIT loader on first use, `TORCH_EXTENSIONS_DIR`).

## Optimisations (env knobs, defaults on)

| # | Change | Knob | Effect |
|---|---|---|---|
| 1 | Push dispatch + DONE flags (ported from the SM90 counters branch): the source rank takes one remote `atom.sys` ticket per routed row and writes token + SF words + top-k weight + metadata straight into the destination's fixed-stride pool; removes NVLink barrier #1, the count broadcast and the TMA pull loop. DONE is signalled by the warp whose pushed-row count completes the rank total (a CTA-count ticket serialised 148 CTAs, ~4.5 µs). Loaders no longer wait per-block arrival counts. | `DG_SM100_PUSH_DISPATCH` | M8 64 -> 55 (event timing) |
| 2 | Parity-rotated pool: drops NVLink barrier #3 after the workspace cleanup | `DG_SM100_NO_CLEAN_BARRIER` | part of 1 |
| 3 | DONE2: the CTA finishing the rank's last L2 task signals every rank; replaces NVLink barrier #2 before the combine | (with 1) | M2 -3 |
| 4 | Combine hidden split: (token, chunk) work items over all combine warps, 512 B chunks | `DG_SM100_COMBINE_SPLITS` (auto) | combine 4 -> 2.5 |
| 5 | BLOCK_K 128 -> 256 (FP8 act: 39.8 -> 39.4 at M2, within noise elsewhere): W4A4 packed rows are one 128 B swizzle atom; FP8-act rows span two atoms per stage (per-atom UMMA descriptors, two SF word planes) | heuristics | L1 task 5.3 -> 3.5 (W4A4), 4.9 -> 4.0 (FP8) |
| 6 | First pushed row prefetched into smem before the ticket round trip | (with 1) | ~1 |
| 7 | Static slots + early weight streaming: for tiny M every local expert owns one fixed (expert, n-block) -> SM slot set, empty experts are skipped at run time, and the weight loader starts streaming an expert's weights as soon as its live ticket count is nonzero (before DONE) | `DG_SM100_STATIC_SLOTS` (auto when `tokens * ranks <= BLOCK_M`) | M2 -4, M8 -4 |
| 8 | Closed-form static-slot schedule: with one expert wave the (expert, n-block) -> SM map is arithmetic, so every warp role enumerates only its own slots and skips empty experts through a 64-bit active-expert mask (built once the counts are final). Before, each role walked the 40 empty experts one scheduler iteration (warp reduce + shuffle) at a time after its last task, ~5 µs on the CTA that gates the combine | (with 7) | 1-GPU M8 33.2 -> 30.3 |
| 9 | Tail: TMEM freed after the combine (the free waited on the 2-CTA peer on the critical path); the rank's L2 task total computed once per CTA instead of a warp reduction per task | — | ~1 |
| 10 | DONE broadcast through shared memory: one dispatch warp per CTA acquires DONE (sys scope) and copies the 48 local counts into shared memory; the loader / MMA / epilogue warps spin on the shared flag and read the counts there instead of each polling the global DONE word and re-reading the counts (3 x 148 sys-scope pollers -> 148). Acquire loads in the DONE / DONE2 spins (one round trip less than relaxed spin + acquire) | — | DONE signalled -> acquired 2.5 -> 0.4 µs |
| 11 | DONE2 mailbox: the epilogue warp that finishes the rank's last L2 task only writes a shared-memory flag; dispatch warp 0 (idle after the dispatch) issues the kNumRanks `red.release.sys`. The sys-scope release fence stalled the epilogue warp for ~2–3 µs after the signal, and that CTA's exit was the kernel end | — | ~1–2 |
| 12 | L2 cache hints (GC MoE policy, W-MXFP4 x A-FP8 kernel): token and SF tiles `EVICT_LAST` (re-read by every N block of the expert), weights `EVICT_FIRST` when the expert has a single M block | — | 4–10 µs at every batch size of the GC MoE comparison |
| 13 | Full push pool: on SM100 the symmetric buffer is sized so the per-expert push stride holds `ranks x capacity` rows, so push dispatch stays on up to the requested capacity (it turned off above 64 tokens per rank at capacity 128) | — | 4–10 µs at 64 / 128 tokens per rank |
| 14 | K128 weight layout (`relayout_weights_k128_for_mega_moe`, required by `fp8_fp4_mega_moe`): weight bytes `[E, K / 128, N, 64]`, so every 128-element TMA atom is one contiguous block | — | 2–4 µs |
| 15 | Send buffers aliased into the C/D + A + SFA shared memory (idle until DONE): one more pipeline stage for the FP8-activation kernel | — | 0–4 µs |
| 16 | Fast push: one token load per run of rows of the same token, SF words and top-k weight loaded while the token load is in flight, a row store waited on only before the buffer is reloaded | — | 2–3 µs at 128 tokens per rank |
| 17 | L2 waits per K block for the L1 output blocks that feed it (GC MoE's L2 dependency) instead of for the whole row | — | 0–2 µs |
| 18 | BLOCK_M by expected rows per expert e (GC MoE's thresholds): 16 up to e 10, 32 up to e 24, 64 with two epilogue warpgroups up to e 48 (was: 32 up to 16.5, 64 with one warpgroup up to 32.5). At e 21 BLOCK_M 64 left 4 pipeline stages and one epilogue warpgroup | heuristics | README shape 128 tokens / rank 104 -> 98–100 µs; 3–8 µs at 32–48 rows per expert |
| 19 | Pull dispatch above 40 expected rows per expert (W-MXFP4 x A-FP8): the pull path's per-block arrival counts let L1 start on the blocks whose rows are in, while push waits for every rank's DONE; below 40 rows push stays faster | `DG_SM100_PUSH_DISPATCH` (default auto) | README shape 384 / 512 tokens / rank 139 / 152 -> 123 / 139 µs; DeepSeek-V4.1 384 / 512: 201 / 211 -> 181 / 193 µs |
| 20 | W4A4 kernels: optimisations 12 (cache hints), 15 (aliased send buffers), 16 (fast push) and the weight layout of 14 with 256-element atoms (`relayout_weights_k128_for_mega_moe(..., atom_bytes=128)`, required by `fp4_fp4_mega_moe`: one 128 B swizzle atom of a weight tile is one contiguous 16 KB block) | — | 4–10 % at 1–256 tokens per rank (both W4A4 formats, both shapes; kernel span, job 3055034) |
| 21 | Task ring: one scheduler warp per CTA runs the (expert, block) schedule once and publishes each task (expert, K blocks, M, N, token count, pool offset) into a 16-slot shared-memory ring; the token / weight loaders, MMA and epilogue warps read the ring instead of each running the scheduler (idle gaps between tasks per cluster 18.5 -> 11 µs at DeepSeek-V4.1, 128 tokens per rank). Off with static slots (tiny M), where the closed-form schedule of 8 is used | `DG_SM100_TASK_RING` | median 1.0–1.4 %, up to 5 % (both kernels, 1–256 tokens per rank, three-job medians) |
| 22 | W4A4 kernels: pull dispatch above 40 expected rows per expert (the rule of 19; they pushed at every size before) | `DG_SM100_PUSH_DISPATCH` (default auto) | MXFP4 at 512 / 2048 tokens per rank 8–12 % / 18–24 % faster |

Phase breakdown (`--phase-stamps`, globaltimer, GPU 0, M2 MXFP4, µs from kernel entry, 2026-09-24 state): pushes issued 4.4 |
DONE signalled ~6-8 | DONE acquired ~9 | first math task ~9.5 | last L1 end ~16.5 | last L2 end ~20.5 | all ranks' L2 done ~26 (wait
on the slowest rank) | combine end ~28.

Single-GPU timeline (1 rank, 48 local experts, 1 token x top-8 = the M8 work per GPU, MXFP4, 2026-09-26 state, µs): pushes issued
2.6 | DONE signalled ~9 | DONE acquired 9.5 | first math 10.9 | last L1 end 21 | last L2 end 24 | combine end ~29. The L1 phase is two
waves: 8 experts x 20 n-blocks (BLOCK_N 128) = 160 CTA tasks on 148 SMs, so 12 SMs run two ~3.5 µs tasks back to back (the L2 phase:
192 tasks, 44 SMs run two). Finer tasks (BLOCK_N 64, split-K) are the remaining lever for the L1/L2 phases; the tail after the last
L2 task (arrival atomic 0.9 + sys-scope release 1.6 + acquire 0.4 + combine 0.7 µs) is close to its floor with the DONE2 design. What is left: the dispatch chain is three serial NVLink round trips (ticket, remote write completion, DONE;
floor ~7 µs); an L1 task is bound by the per-SM L2->SMEM feed rate (~56 GB/s per SM for 196 KB of weights) and only 40 of 148
SMs have work at M2 (split-K or BLOCK_N = 64 would spread it); the FP8-activation kernel keeps half the pipeline depth because
its FP4 weights occupy 8-bit smem containers.

Why W4A4 is not much faster than FP8 activations here: weights are FP4 in all three, activation bytes are negligible at M <= 16,
and the 2x `mxf4` MMA rate is not on the critical path; NVFP4 additionally moves twice the scale-factor words.

## Code and reproduce

`sm100_b200/` holds the modified files (drop-in over AichenF/DeepGEMM `megamoe_nvfp4_dev` @ `70ff91b`):

| File here | Path in DeepGEMM |
|---|---|
| `sm100_fp4_fp4_mega_moe.cuh` (new), `sm100_fp8_fp4_mega_moe.cuh` | `deep_gemm/include/deep_gemm/impls/` |
| `ptx_tcgen05.cuh` (adds 2-CTA `mxf4` / `mxf4nvf4` wrappers), `ptx_ld_st.cuh` (CUDA 13.1 includes) | `deep_gemm/include/deep_gemm/ptx/tcgen05.cuh`, `ld_st.cuh` |
| `scheduler_mega_moe.cuh` (push mode, static slots), `layout_mega_moe.cuh` (DONE2 words) | `deep_gemm/include/deep_gemm/scheduler/mega_moe.cuh`, `layout/mega_moe.cuh` |
| `heuristics_mega_moe.hpp`, `sm100_fp4_fp4_mega_moe.hpp` (new), `sm100_fp8_fp4_mega_moe.hpp` | `csrc/jit_kernels/heuristics/`, `csrc/jit_kernels/impls/` |
| `common_tma_copy.cuh` (L2 cache hint argument) | `deep_gemm/include/deep_gemm/common/tma_copy.cuh` |
| `apis_mega.hpp` (`fp4_fp4_mega_moe`, FP4 activation buffer layout), `mega___init__.py` (full push pool on SM100, `relayout_weights_k128_for_mega_moe`: `atom_bytes=64` for `fp8_fp4_mega_moe`, `128` for `fp4_fp4_mega_moe`) | `csrc/apis/mega.hpp`, `deep_gemm/mega/__init__.py` |
| `test_mega_moe.py` (`--act-format fp8|mxfp4|nvfp4`, `--balanced`, `--active-ranks`, `--torch-ref`, `--bench-stream`, `--phase-stamps`, `--push`) | `tests/` |

Container: `nvcr.io/nvidia/tensorrt-llm/release:1.3.0rc13` (CUDA 13.1, torch 2.11). Build: `bash develop.sh` (after
`rm -rf build dist *.egg-info deep_gemm/_C*.so` when host `.hpp` files change; header changes recompile through the JIT).

```bash
export PYTHONPATH=$PWD DG_JIT_CACHE_DIR=$PWD/jit_cache CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=10.0
# on 8 GPUs with the SM clock locked (Slurm: --gpu-freq=1965)
python tests/test_mega_moe.py --num-processes 8 --num-experts 384 --hidden 3072 --intermediate-hidden 1280 --num-topk 8 \
  --num-max-tokens-per-rank 128 --num-correctness-tests 0 --balanced --torch-ref --bench-stream 30 \
  --act-format mxfp4 --num-tokens 1 --active-ranks 0,4          # M2 (M4: --active-ranks 0,1,4,5; M8: drop it; M16: --num-tokens 2)
```

## Single-GPU Nsight Compute (what the kernel is bound by)

NCU cannot replay the 8-rank kernel (the DONE counters wait on peers), so the profile is a 1-rank run with all 48 experts
local and the per-GPU work of global M (M2 = 1 token x top-2, M4 = top-4, M8 = top-8, M16 = 2 tokens x top-8; balanced routing,
each expert one row): `ncu --set full --kernel-name regex:mega_moe --launch-skip 3 --launch-count 5` (five consecutive launches per
report, L2 flushed before each; `tests/test_mega_moe.py --ncu-profile-only --ncu-iters 8`). Reports for the FP8-activation and
W4A4 MXFP4 kernels at all four M and NVFP4 at M8 are kept outside the repository (`megamoe_b200/ncu5/`, 15–20 MB each). NCU locks
the clock to ~1.15 GHz and replays ~40 passes, so its durations (MXFP4 M8: 48.6–49.2 µs) are not comparable with the table; the
same run without NCU at 1965 MHz takes 29–30 µs. The numbers below are from the MXFP4 M8 report.

| Metric | Value |
|---|---|
| DRAM throughput / bytes read | 14 % of peak / 50.6 MB (= 8 experts x 5.9 MB of FP4 weights, read once) |
| L2 throughput / SM throughput / issue slots busy | 14 % / 12 % / 12 % |
| Schedulers: cycles with no eligible warp | 86 % (one instruction every 6.9 cycles per scheduler) |
| Warp stall sampling | barrier 40 %, long scoreboard 27 %, wait 10 %, branch resolving 5 % |
| Occupancy | 1 CTA/SM (512 threads, 128 regs/thread, 226 KB smem), 4 warps per scheduler, 1 wave |

Neither memory bandwidth nor tensor-core throughput is close to saturated; the kernel is latency-bound: warp-specialised roles
park at named barriers while the few active warps wait on TMA / mbarrier / flag round trips. That matches the phase stamps
(a 196 KB-weight L1 task takes 3.5 µs at ~56 GB/s per SM regardless of how many SMs are idle). The levers are therefore more
bytes per handshake (BLOCK_K 512 = two swizzle atoms for FP4), more SMs per expert at tiny M (split-K / BLOCK_N 64), and a
shorter dispatch chain, not more MMA throughput.

## Tried and kept off

- **Deterministic slots** (`DG_SM100_DETERMINISTIC_SLOTS=1`): for <= 2 tokens per rank the row of a routed token inside its expert
  block is `src_rank * 2 + token`, so the remote ticket is replaced by a direct write plus a fire-and-forget `red.or` valid bit
  (hole rows skipped in the L2 epilogue). Correct, but neutral: the ticket round trip was already hidden behind the first-row
  prefetch, and the release-scoped `red.or` adds a fence ("pushes issued" 4.5 -> 5.6 µs). The dispatch chain is bound by the
  remote row write + completion wait + DONE, not by the ticket.
- **Toward GC MoE's schedule (W-MXFP4 x A-FP8, 64–128 tokens per rank)**, all correct and all slower or neutral, removed:
  dynamic task claiming with L1 / L2 interleaving through a per-cluster mailbox (6–16 µs slower; the time between tasks per SM
  pair grew from 16 to 40 µs and sits in the next-task code itself, deeper mailboxes made it worse); computing per block as soon
  as its rows land (a system fence per row slowed the push by ~11 µs); a smaller last expert wave (0–2 µs slower); BLOCK_K 128
  with twice the stages (4–8 µs slower); prefetching the first task's weights into L2 during the dispatch, also with the first M
  block of every expert ordered first so the guess is exact (neutral); an MMA warp that reads per-stage tags instead of running
  scheduler code (neutral); relaxed-atomic or per-SM DONE counting (this rank signals 2.4 µs earlier, end to end unchanged: the
  start of compute waits for the last rank); pushing each token once per destination rank before its ticket and gathering
  the rows with TMA `tile::gather4` in the activation loader (the push got faster, but eight 4-row gathers per stage made the
  activation loader the bottleneck: L1 task 7.3 -> 8.7 µs, 2–14 µs slower).
- **For 128–512 tokens per rank (W-MXFP4 x A-FP8)**, all correct, slower or neutral, removed: fewer SMs (144 / 140 / 132,
  GC MoE computes on 140: 2–8 µs slower almost everywhere); BLOCK_K 128 (11 stages, the same in-flight weight bytes as GC
  MoE; 6–10 µs slower at 64–512 tokens per rank on DeepSeek-V4.1, measured a third time); the pull dispatch copying rows
  through registers instead of TMA via shared memory (frees the row buffers for a stage, 2–4 µs slower than the TMA pull);
  BLOCK_M 96 / 128 below 48 rows per expert (10–20 µs slower); one epilogue warpgroup at BLOCK_M 64 (3–8 µs slower).
- **With the task ring (21)**, all correct, slower or neutral, removed: delaying the second task wave by a fixed lag (with and
  without the ring), 16 / 24 / 48 epilogue warps' worth of work per dispatch round, a single DONE poller per cluster.
- **Concurrent SF / metadata stores with the row's bulk store**: within noise.
- **L2 slots offset by half a grid** (static slots; L2 tasks start at SM 74 so that at tiny M they sit on SMs without L1 work
  and their weights stream during L1): L2 task time drops (MXFP4 M2 4.4 -> 3.1 µs) but the L2 phase does not move (it is bound
  by the L1 -> L2 dependency, the activation loads and the remote BF16 epilogue, not by the weights). Kept (harmless).

- **Per-token fine-grained combine** (the H20 design: each L2 task adds 1 to the arrival counter of every row it wrote, the combine
  warp waits per token): correct on 1 rank but slower (a sys-scope fence per L2 task delayed the following tasks, L2 phase +3 µs)
  and hung on 8 ranks; dropped. The DONE2 design with the mailbox is within ~1 µs of the floor of that tail.
- **Token tiles by `cp.async` instead of one TMA per K block** (all K blocks of a task issued at once): correct, slower (L1 task
  3.0 -> 4.9 µs; the batched copies completed 2.6 µs after issue). **One SF TMA per K block** (box = all SF words) instead of one
  per word: neutral. The K-block period is not the TMA count.
- **What paces a K block** (SM 12, L1 task, globaltimer): full barrier passes every 0.29 µs = 0.19 µs to issue the 8 UTCCP + 8
  `tcgen05.mma` (K = 64) of the block from one thread + 0.04 µs commit + 0.06 µs wait; the token tiles arrive at the same
  cadence. Removing every UTCCP and MMA instruction (wrong numerics) shortens an L1 task only from 3.0 to 2.65 µs, so a 6-block
  task is ~3 µs on either limiter. Fewer, larger tcgen05 issues (a wider UTCCP shape for the SF planes) would be the next
  micro-lever; the two task waves (160 CTA tasks on 148 SMs) remain the structural one.
- **Fusing L1 and L2 into one task** (SwiGLU output kept on chip as the K = 64 slice of the L2 GEMM, W2 slice streamed per task,
  fp32 partials reduced across the 20 K-slice CTAs): weighed, not built. With one row per expert the partial traffic is small
  (12 KB per CTA), but the win is bounded by the L2 phase (~3 µs) minus the extra W2 streaming per task (+98 KB, ~1.5 µs at the
  per-SM feed rate), i.e. ~1.5–2 µs at M8, and it grows the two-wave imbalance. Not worth its size until the wave problem is solved.
- **Per-warpgroup L1 -> L2 signal** (the FlashInfer CuTeDSL MegaMoE pattern: each epilogue warpgroup releases its own rows after its
  TMA stores complete, replacing the CTA-wide epilogue barrier plus one `red` per L1 block by two 128-thread barriers and two
  `red`s; the L2 waiter expects 2 arrivals per L1 block): correct on 8 ranks for all three formats, neutral (same-node 3-run
  medians within ±1 µs at every M for W-MXFP4 x A-FP8, MXFP4 and NVFP4). The FlashInfer kernel's other synchronisation tricks
  (scheduler-warp counter peek, release-add batching across many tiles per CTA) do not apply at this scale: a CTA runs 1–2 L1
  tasks, and the L2 spin exits on its first load once the count is complete. Its L1 -> L2 handoff is otherwise the same
  structure as here (SwiGLU output quantised in the epilogue, TMA-stored to a global buffer in the layout the FC2 B-operand TMA
  reads, per-token-block done counter); it does not keep the FC1 result in TMEM either.
- **Split-K for the second L1 wave** (`DG_SM100_L1_SPLITK`, not merged): the active (expert, N-block) L1 slots numbered
  densely, slot d on CTA d, and the slots beyond the grid (M8: 12 of 160 CTA slots, M16: 172 of 320) run as two K halves on
  two CTA pairs; the first half to reach the epilogue hands its fp32 partial (8 KB per CTA) to the other through a scratch
  buffer with a ticket / ready counter pair, the second adds it and runs the normal SwiGLU / store / signal. Correct on 8 ranks
  at every M (after making the role CTA-uniform: with a per-warpgroup ticket the token-less second warpgroup of the first half
  also signalled the L2 arrival counter, so the count completed one store early and M16 was wrong). Not faster: MXFP4 M8 GPU 0
  42.8 vs 42.5, M16 57.0 vs 50.5 (same nodes, same day). Phase stamps show why: (1) the dense map needs the final counts, so
  the weight loader can no longer stream the first slot's weights during the dispatch (first L1 wave 3.8 instead of ~2 µs after
  DONE: L1 phase 13.7 vs 11.1 µs with the dense map alone); (2) the L1 wave is HBM-bound at 8 ranks (148 CTAs x 196 KB in
  3.8 µs), and the half tasks then compete with the W2 prefetch of the CTAs that already moved on to L2 tasks, so a half
  task measured 4.3 µs instead of the 2.2 expected. The H20 tree reached the same verdict for its tail split
  (`DG_FP4_HOT_SPLIT`, removed). A variant that keeps the slot map (and the prefetch) for the first wave and only redistributes
  the second-wave slots would recover (1) but not (2); expected <= 1 µs, not pursued.

## Run-to-run variance and what "GPU 0" means

Repeating a cell gives a ±1.5–2 µs spread on GPU 0. GPU 0 is usually the first rank to enter the kernel, so its span includes
the wait for the slowest rank; in runs where another rank enters first, GPU 0 reads 5–8 µs lower (e.g. MXFP4 M8 35.6 with the
other ranks at ~60). The rank-median of the per-rank spans is the more stable kernel-time estimate (MXFP4 M2 ~34, M8 ~35–43).

## In progress: half-N tiles (BLOCK_N = 64) for tiny M

Implemented in `sm100_fp4_fp4_mega_moe.cuh` behind `DG_SM100_HALF_N` (default 0): 2-CTA UMMA with M = 128 (64 weight rows per CTA)
on the "2x2" TMEM data path (tokens 0..7 in lanes 0..63, 8..15 in lanes 64..127), one epilogue warpgroup (warp w = weight rows
32 (w % 2).. of token half w / 2), weights' SF group loaded per 128-row group and re-packed/replicated in smem for the second lane
half, tokens' SF words written with a replica, L2 tiles of 64 BF16 columns, L1 -> L2 dependency as a count (80 output blocks do not
fit a 64-bit mask). Expected: twice the tasks (80 SMs at M2) and twice the pipeline stages (full weight prefetch also for the FP8
kernel once ported). Status: compiles, the kernel deadlocks at run time (1 rank and 8 ranks); the stamp-based hang probe could
not be read back while the kernel spins, so the stuck stage is not yet known. Keep off until fixed.

## L1 K block 512 (W4A4 kernels)

Per-phase K blocks: L1 uses BLOCK_K = 512 (two 128 B swizzle atoms per stage, per-atom UMMA descriptors, 4 SF word planes for MXFP4 /
8 for NVFP4), L2 keeps 256 (1280 is not divisible by 512). 6 instead of 12 pipeline stages per L1 task: L1 task 3.5 -> 3.0 µs (M2),
3.7 -> 3.15 µs (M8). On the GPU 0 kernel span this is within the run-to-run spread. Half-N (BLOCK_N = 64) was also brought to run
(the hang was the weights-SF TMA box: 64 rows vs the 128-row UTCCP group the kernel expects) but its L1 task did not get faster
(4.3–4.9 µs for half the bytes) and its numerics are still wrong, so it stays off: the per-stage pipeline overhead, not bytes or
SM count, bounds an L1 task at this size.
