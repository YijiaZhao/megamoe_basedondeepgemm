# MegaMoE based on DeepGEMM (H20 / B200 / SM120)

Expert-parallel MoE layer kernels for decode-size batches, built on DeepGEMM: four explicit
Hopper/H20 APIs plus one shared Fable dynamic-M frontend, the Blackwell/B200 kernels under
`sm100_b200/`, the SM120 (RTX PRO 6000 / 6000D) EP decode kernel (`fp4_mega_moe_sm120`) and the SM120 TP kernel
(`mxfp4_moe_tp_sm120`). Split and Fused retain independent workspaces, layouts, schedulers, and ABI contracts.

**Latest H20 results (2026-12-03):** [Four shapes: customer shape, GLM-5.3-Flash, DeepSeek-V4.1-Flash and DeepSeek-V4-Flash](#h20-four-shapes-ep8-and-ep16).
Tables cover 1–256 tokens **per rank** (global M = 8T), with unsupported GLM T=256 cells explicitly marked.
52 QoQ/MXFP4 points passed correctness; GCMoE has 27 timings without a numerical verification verdict in this sweep.

Best measured MegaMoE kernel time (single kernel, forced-balanced, E384 / H3072 / I1280 / top-8 / EP8,
GPU 0, median of the last 3 of 30 streamed replays, µs at global M = 2 / 4 / 8 / 16; full tables in
[Performance results](#performance-results)):

| Platform | Kernel | M2 | M4 | M8 | M16 |
|---|---|---:|---:|---:|---:|
| 8x B200 (1965 MHz) | W4A4 MXFP4, `sm100_b200/` | 32.6 | 37.7 | 41.6 | 46.8 |
| 8x B200 (1965 MHz) | W4A4 NVFP4, `sm100_b200/` | 32.1 | 38.9 | 38.1 | 47.3 |
| 8x B200 (1965 MHz) | W-MXFP4 x A-FP8, `sm100_b200/` | 32.4 | 37.1 | 42.2 | 46.8 |
| 8x H20-3e (1830 MHz) | MXFP4 fused | 38.8 | 47.4 | 56.7 | 76.2 |
| 8x H20-3e (1830 MHz) | QoQ (W4A8-int) fused | 37.1 | 45.2 | 54.0 | 72.6 |
| 8x RTX 6000D (PCIe P2P), H3840 | W4A8 (MXFP4 x MXFP8), `sm120_6000d/` | 56.7 | 68.1 | 88.6 | 137.4 |
| 8x RTX 6000D (PCIe P2P), H3840 | W4A4 MXFP4, `sm120_6000d/` | 56.1 | 67.6 | 88.1 | 136.2 |
| 8x RTX 6000D (PCIe P2P), H3840 | W4A4 NVFP4, `sm120_6000d/` | 56.7 | 68.9 | 91.4 | 142.2 |

The RTX 6000D rows use H3840 instead of H3072 (the SM120 README shape; E384 / I1280 / top-8 as above) and are timed with CUDA events instead of nsys: CUDA graph replays, 256 MB written before each replay
(cold L2), median of 30, clocks not locked. Their test host (PCIe and NIC topology) is described under
[SM120 test host](#sm120-test-host-8x-rtx-6000d); the times depend on it.

## Execution model: split (two kernels) versus fused (one kernel)

| | `*_mega_moe_split` | `*_mega_moe_fused` and every B200 kernel |
|---|---|---|
| CUDA kernels per MoE layer | 2: `sm90_mxfp4_mega_moe_l1_impl` (dispatch + L1) then `sm90_mxfp4_mega_moe_l2_impl` (L2 + combine) | 1 persistent kernel: dispatch + L1 + L2 + combine |
| L1 -> L2 hand-off | across the launch boundary through a ring workspace | inside the kernel: L1 epilogue TMA-stores the quantised SwiGLU output to a per-expert pool (resident in L2 cache) and releases an arrival counter; the L2 task acquires it |
| Where the time is read (nsys) | L1 kernel start -> L2 kernel end, launch gap included | one kernel start -> end |
| Frontend (router + quant + top-8) | separate kernel, both models | same |

Same node, same session, Mega-only, GPU 0, median of the last 3 replays
(`delivery/four_api_fable_timeline_last3_r4_20260909.md`; the fused kernel of that date, before its later optimisations):

| Precision | M | Split (2 kernels) | Fused (1 kernel) |
|---|---:|---:|---:|
| MXFP4 | 2 | 53.9 | 46.9 |
| MXFP4 | 8 | 97.3 | 59.1 |
| MXFP4 | 16 | 147.8 | 74.0 |
| QoQ | 2 | 49.5 | 43.8 |
| QoQ | 8 | 88.0 | 54.9 |

The split path was not optimised after 2026-09-03; the launch boundary alone is worth 6-7 µs at M = 2, and the fused
kernel additionally overlaps L1 tails with L2 starts and L2 tails with the combine. Both split APIs pass the same 8-rank
exact-quantised-reference gate as the fused ones (`delivery/four_api_correctness_h20_20260903.txt`: cos_min >= 0.99991,
norm ratio 0.997-1.0000, all four APIs PASS). Correctness of the B200 kernels: relative RMSE 0.23-0.25 % on every rank
against a pure-torch reference at every M (see the B200 document).

## Optimisation approach

The workload is decode-size: 1–2 tokens per expert per rank, so every GEMM tile is a 16-token (padded) slab against
128–256 weight rows. Almost no math; the kernel time is a chain of latencies (NVLink round trips, HBM weight
streaming, intra-kernel dependencies) plus the wait for the slowest rank. The optimisation work followed four
principles; the per-item tables with the measured effect of each change are in
[docs/B200_MEGAMOE_RESULTS.md](docs/B200_MEGAMOE_RESULTS.md) (B200, items 1–22) and
[docs/H20_MEGAMOE_RESULTS.md](docs/H20_MEGAMOE_RESULTS.md) (H20, env-knob table).

**1. Remove cross-rank round trips.** Each NVLink barrier costs a full round trip plus the wait for the slowest rank.
The upstream design had three (before the dispatch pull, before the combine, after the workspace cleanup). They are
replaced by counters embedded in the data flow: the source rank *pushes* routed rows straight into the destination's
expert pool (one remote ticket per row, first row prefetched before the ticket returns), then adds 1 to every rank's
DONE count; the CTA that finishes a rank's last L2 task adds 1 to every rank's DONE2 count (B200: through a
shared-memory mailbox so the sys-scope release fence does not stall the epilogue warp); a parity-rotated pool removes
the post-cleanup barrier. H20 additionally publishes per-token arrival counters so the combine warps start per token
(fine combine; on B200 the same idea was slower and is off).

**2. Start streaming weights before the routing is known.** Weight bytes dominate the L1 phase (31 MB of W1 plus 16 MB
of W2 per rank at M8, HBM-bound over 148 SMs). For tiny M every local expert owns a fixed (expert, N-block) -> SM slot
set (static slots), so the weight loader can stream an expert's rows as soon as its live count turns non-zero, during
the dispatch, and empty experts are skipped at run time by a 64-bit active mask. The slot map is closed-form, so each
warp role enumerates only its own slots (no scheduler iteration per expert). H20: stream-K unit ranges over all SMs
when there are fewer L1 tasks than SMs, wide 512-row L1 tasks at M = 16, K-block prefetch into L2 while waiting for
activations.

**3. Shorten every intra-kernel hand-off.** DONE is acquired once per CTA by a dispatch warp and broadcast with the 48
local counts through shared memory (the loader / MMA / epilogue warps spin on a shared flag instead of polling the
global word); the L1 -> L2 dependency is a per-expert arrival count released by the L1 epilogue after its TMA store;
TMEM is freed after the combine instead of on the critical path; per-task warp reductions are hoisted (L2 task total
computed once). The combine work is split into (token, 512 B chunk) items over all combine warps.

**4. Fit the tile to the tensor core, not the other way round.** swap-AB (weights on the MMA M side, tokens on N) so
that the 16-token slab is the N = 16 operand; 2-CTA `tcgen05` block-scaled MMA with UTCCP-loaded scale planes (B200);
K block 512 for the packed-FP4 rows (one 128 B swizzle atom per stage, 6 instead of 12 stages per L1 task); QoQ on
H20 folds the second scale into the int8 weight at decode time.

**Tried and dropped** (each measured on 8 ranks, details and numbers in the B200 document): half-N tiles (BLOCK_N 64,
twice the tasks; a task is not shorter, the per-stage overhead dominates), split-K for the second L1 wave (correct;
the dense slot map loses the early weight streaming and the half tasks compete with the W2 prefetch for HBM), fusing
L1 and L2 into one task with the SwiGLU output kept on chip (bounded by the L2 phase minus the extra W2 streaming per
task, ~1.5–2 µs at best; blocked on B200 by a tensor-core stall, measured slower on H20), per-token fine combine on
B200, `cp.async` token tiles, one SF TMA per K block, deterministic dispatch slots, per-warpgroup L1 -> L2 signalling.
FlashInfer's CuTeDSL MegaMoE (SM100 NVFP4) uses the same single-kernel structure with the FC1 output through a global
buffer; its 128-token tiles leave it at DeepGEMM-upstream parity for this batch size.

## Validated APIs

```python
deep_gemm.mxfp4_mega_moe_split
deep_gemm.qoq_mega_moe_split
deep_gemm.mxfp4_mega_moe_fused
deep_gemm.qoq_mega_moe_fused
```

The E2E path for all four APIs uses the same frontend:

```python
deep_gemm.fable_router_quant_topk_frontend(
    hidden_states, router_weight, buffer, quant="mxfp4"  # or "qoq"
)
```

The Fable frontend performs, in one CUDA kernel:

```text
bf16 router logits (fp32 accumulate, bf16 rounding)
+ activation quantization (FP8 e4m3 per K128 group, or INT8 per row)
+ TopK8 (value desc, expert id asc on ties)
+ softmax over the 8 selected logits
```

The launch shape follows the problem shape (`csrc/fable_frontend.h`, `select_fe_path`):
`m <= 2` rows per rank (H 3072, E 384, top-8; the M = 2 .. 16 pipeline on 8 ranks) run the
CUDA-core K-split router `router_cc_lean_kernel` (77 CTAs x 5 experts x 4 K-part warps, weights
streamed straight into registers, one 32-bit key per (token, expert)); with
`DG_FE_SELECT_IN_MEGA=1` the frontend stops after the keys and the fused MegaMoE prologue selects
the top-8 + softmax. `m <= 16` rows run the mma.sync m16n8k16 router (experts on the MMA M
dimension, fragment-permuted weights) on the 96-CTA grid; every other shape runs the WMMA router.

## Validated hardware and software

| Item | Configuration |
|---|---|
| GPU | 8 x NVIDIA H20-3e |
| Architecture | SM90a |
| GPU memory | 143771 MiB per GPU |
| SM count | 78 per GPU |
| Locked SM clock | 1830 MHz |
| Python | 3.12 |
| PyTorch | 2.11.0+cu130 |
| CUDA toolkit | 13.0 |
| Distributed backend | NCCL, 8 ranks |
| Profiler | NVIDIA Nsight Systems, CUDA + NVTX trace, CUDA Graph node tracing |

Validated model shape:

```text
Experts:      384
Local experts: 48 per rank
Hidden:       3072
Intermediate: 1280
TopK:         8
EP:           8
Attention TP: 4 for E2E timelines
Attention DP: 2 for E2E timelines
Global M:     2, 4, 8, 16
```

Architecture diagram: [`docs/H20_FOUR_API_FUSED_ARCHITECTURE.html`](docs/H20_FOUR_API_FUSED_ARCHITECTURE.html).

### SM120 test host (8x RTX 6000D)

The host of the RTX 6000D rows above: R6KD-BRCM (10.6.142.20). The kernel moves tokens and partials over PCIe P2P (no
NVLink), so its times depend on the PCIe fabric below; another 6000D host with a different fabric gives other times.
The SM120 results document also uses R6KD-CX8aaS hosts, whose PCIe fabric only allows P2P within a socket; both
fabrics side by side, with measured P2P bandwidth: [docs/SM120_MEGAMOE_RESULTS.md](docs/SM120_MEGAMOE_RESULTS.md#test-hosts).

| Item | Configuration |
|---|---|
| GPU | 8 x NVIDIA RTX 6000D, SM120 (`sm_120a`), 156 SMs, 112 MiB L2, 85651 MiB |
| GPU clock | not locked (SM up to 2430 MHz), 600 W power limit |
| GPU link | PCIe Gen5 x16 each |
| CPU | 2 x AMD EPYC 9575F (64 cores each); GPUs 0-3 on socket 0, GPUs 4-7 on socket 1 |
| PCIe switches | one Broadcom PEX890xx switch per GPU pair: GPU 0-1, 2-3, 4-5, 6-7; each switch also holds one ConnectX-8 NIC |
| NICs | 4 x ConnectX-8, one port up each at 400 Gb/s Ethernet (RoCE); each port is its own /31 link to the fabric |
| Driver / CUDA | 580.95.05 / 13.0 |
| Container | `toklin/vllm-sm120:e10ecb6bd-p3` (PyTorch 2.14.0+cu130, NCCL 2.30.7 `nvidia-nccl-cu13`) |

GPU-GPU and GPU-NIC paths (`nvidia-smi topo -m`):

| Pair | Path | Measured (NCCL send / recv, one pair, 64 MB) |
|---|---|---|
| GPU 0-1, 2-3, 4-5, 6-7 | PIX: through their shared PCIe switch | 50.5 GB/s |
| two GPUs on one socket, different switches | NODE: through the socket's root complex | 50.4 GB/s |
| GPUs on different sockets | SYS: across the CPU interconnect | 45.9 GB/s |
| GPUs on different sockets, over the NIC (`mlx5_0`) | GPU -> NIC -> fabric -> NIC -> GPU | 27.7 GB/s |

| NIC (RDMA device) | Netdev | PCIe | Next to GPUs | Socket |
|---|---|---|---|---|
| `mlx5_0` | `ens8f0np0` | 07:00.0 | 0-1 (PIX) | 0 |
| `mlx5_2` | `enp117s0f0np0` | 75:00.0 | 2-3 (PIX) | 0 |
| `mlx5_4` | `enp131s0f0np0` | 83:00.0 | 4-5 (PIX) | 1 |
| `mlx5_6` | `enp245s0f0np0` | f5:00.0 | 6-7 (PIX) | 1 |

The second port of each card (`mlx5_1/3/5/7`) is down; `mlx5_bond_0` is the management bond. The four ports sit on
different subnets and not every pair of them reaches the other (`mlx5_0` reaches `mlx5_2`, not `mlx5_6`), so the
single-host NIC measurements pin every rank to one port, `NCCL_IB_HCA==mlx5_0`
([sm120_6000d/ENV.md](sm120_6000d/ENV.md)): those NIC numbers are one shared NIC's bandwidth, not this host's four.
Within this host P2P is the faster path; the NIC transport is for ranks on another host.

### Clean-host Docker quick start

The validated image is pinned by digest:

```text
docker.io/lmsysorg/sglang@sha256:687efca081e85f4e3126456ff389b1af515fc08a604de4c61f947f531963aba7
```

Create the validated container on an 8-GPU H20 host:

```bash
docker pull \
  docker.io/lmsysorg/sglang@sha256:687efca081e85f4e3126456ff389b1af515fc08a604de4c61f947f531963aba7

docker run -d \
  --name four_api_build \
  --gpus all \
  --network host \
  --ipc host \
  --shm-size 64g \
  -v /raid:/raid \
  -w /raid/kimi \
  docker.io/lmsysorg/sglang@sha256:687efca081e85f4e3126456ff389b1af515fc08a604de4c61f947f531963aba7 \
  sleep infinity
```

The commands in the next sections run inside this container unless explicitly
marked as host-side. The container is not privileged, so GPU clocks are locked
on the host (`nvidia-smi -lgc 1830,1830`; `scripts/capture_four_api_h20_timelines_host.sh`
does it before launching the collector in the container).

## Clone and build

```bash
git clone --recursive \
  --branch main \
  https://github.com/YijiaZhao/megamoe_basedondeepgemm.git
cd megamoe_basedondeepgemm

export CUDA_HOME=/usr/local/cuda
export DG_CUTLASS_INCLUDE_PATH=$PWD/third-party/cutlass/include
bash develop.sh          # builds the extension; the fused MegaMoE JIT-compiles on first use
```

## Correctness verification

All gates run on one 8-GPU H20 node with the library defaults (`DG_FE_SELECT_IN_MEGA=1` where
the pipeline uses it) on the same kernels the performance table was captured with.
Details and per-cell tables: [`docs/fe5_correctness.md`](docs/fe5_correctness.md).

* **End-to-end vs a pure-torch real-MoE reference** (`tests/test_four_api_correctness.py
  --frontend fe --reference torch-moe`, 8 ranks): the reference computes the bf16 router GEMM
  in fp32 -> bf16-rounded logits -> top-8 (value desc, index asc) -> fp32 softmax over the 8
  logits -> torch per-token quantisation of x -> dequantised expert GEMMs (both layers,
  exact-quantised weights, SwiGLU, clamp) -> weighted combine, with the frontend's REAL routing
  of random hidden rows; none of the frontend / MegaMoE kernels is in the reference.
  Pass criteria: finite output, `cos_min >= 0.99`, `0.97 <= norm ratio <= 1.03`, per-(token,
  slot) `--slot-check` clean on 8/8 ranks. Result on this tree (T = 1 / 2 / 8 / 16 / 32 rows per
  rank, both fused APIs): frontend top-8 index sets equal the torch router's on every token,
  softmax weights within 1 fp32 ulp, MXFP4 x byte-identical to the torch cast (QoQ: <= 1 int8
  step on ~0.5 elements per 1000, an exact-.5 rounding-tie difference, x_sf identical);
  `cos_min` MXFP4 >= 0.99992, QoQ >= 0.99992, norm ratio 0.9998 .. 1.00004.
* **Forced-balanced routing** (`DG_FE_FORCE_BALANCED=1`): the frontend runs, then its routing
  is replaced by the balanced assignment the profiler's `DG_PROFILE_FORCE_BALANCED=1` memcpy
  writes (`expert = s * 48 + (g + 7 s) % 48`, weight 1/8, unrouted inactive rows) and the torch
  reference routes with it: all cells PASS (`cos_min` MXFP4 >= 0.99996, QoQ >= 0.99992).
* **50-seed sweep** (14 shapes x {SELECT_IN_MEGA 0, 1} x {normal, balanced}, 292 800 evaluated
  tokens): 0 failures, 0 top-8 disagreements, 0 Mega-prologue vs python-decode differences;
  worst `cos_min` MXFP4 0.99975 (M = 128 / 256), QoQ 0.99990.
* **Zero-row gate** (`tests/test_four_api_correctness.py --zero-rows K [--zero-ranks ...]`, 8 ranks, both
  fused APIs, `DG_FE_SELECT_IN_MEGA` 0 and 1): all-zero hidden rows (the E2E padding rows: T = 1 with
  zero rows on the ranks that own no token at M2 / M4, T = 2 with one zero and one real row per rank,
  T = 8 swapab path) -- the frontend leaves every zero row unrouted on the cc path, the kernel output of
  every zero row is exactly 0, and x / x_sf / the routing / y of the other rows are bit-identical between
  the pipeline with `DG_FE_ZERO_ROW_UNROUTED` 0 and 1 (5 seeds per cell; T = 2 with the split-K tail
  `DG_FP4_SPLITK_L1=1`: <= 2 bf16 ulps on 2 of 24 576 elements in one QoQ seed, bit-identical with the
  tail off). `tests/fe_dump_compare.py --zero-rows 1` knob 0 vs 1, 64 seeds: differences only in the
  routing outputs (`topk_idx`, `topk_weights`, keys) of the zero rows, `x` / `x_sf` identical.
* **Select-in-Mega gate** (`tests/test_select_in_mega.py`, 8 ranks, 50 seeds, M 2 / 16, both
  quants): 0 topk mismatches, y bit-identical between select-in-frontend and select-in-Mega.
* **Frontend output layout gate** (`tests/fe_dump_compare.py`): the frontend runs alone for
  64 seeds x rows {1, 2} x {mxfp4, qoq} and every buffer the fused Mega consumes (`x`, `x_sf`,
  `topk_idx`, `topk_weights`, the ticket area, the select-in-Mega `x` / `x_sf`, the compact
  key array) is byte-compared between two builds or env configurations, padding rows included;
  `--ref-torch` compares `x` / `x_sf` with the torch per-token casts.

Commands (inside the container, repo root; 8 GPUs unless noted):

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 PYTHONUNBUFFERED=1
# frontend standalone, local M = 1/2/4/8/16/32/64, both quants
torchrun --standalone --nproc_per_node=8 tests/test_fable_frontend_correctness.py
# four explicit APIs in one process; exact quantised references (synthetic balanced routing)
torchrun --standalone --nproc_per_node=8 tests/test_four_api_smoke.py
torchrun --standalone --nproc_per_node=8 tests/test_four_api_correctness.py
# frontend + fused Mega vs the pure-torch MoE reference, T rows per rank (T = 1 2 8 16 32)
torchrun --standalone --nproc_per_node=8 tests/test_four_api_correctness.py \
    --apis mxfp4_mega_moe_fused qoq_mega_moe_fused --frontend fe --reference torch-moe --tokens 1
DG_FE_FORCE_BALANCED=1 torchrun --standalone --nproc_per_node=8 tests/test_four_api_correctness.py \
    --apis mxfp4_mega_moe_fused qoq_mega_moe_fused --frontend fe --reference torch-moe --tokens 1 --seeds 50
torchrun --standalone --nproc_per_node=8 tests/test_four_api_correctness.py \
    --apis mxfp4_mega_moe_fused qoq_mega_moe_fused --tokens 32 --hot-rows 12 --slot-check
# zero-row gate: M2-like owner layout (zero rows on ranks 1,2,3,5,6,7), mixed rows, swapab path
torchrun --standalone --nproc_per_node=8 tests/test_four_api_correctness.py --apis mxfp4_mega_moe_fused qoq_mega_moe_fused \
    --frontend fe --reference torch-moe --tokens 1 --zero-rows 1 --zero-ranks 1,2,3,5,6,7 --seeds 5
torchrun --standalone --nproc_per_node=8 tests/test_four_api_correctness.py --apis mxfp4_mega_moe_fused qoq_mega_moe_fused \
    --frontend fe --reference torch-moe --tokens 2 --zero-rows 1 --seeds 5 --zero-rows-y-ulp 2
python3 tests/fe_dump_compare.py --env-a DG_FE_ZERO_ROW_UNROUTED=0 --env-b DG_FE_ZERO_ROW_UNROUTED=1 --zero-rows 1 --seeds 64  # 1 GPU
bash tests/fe5_gates.sh                                     # the gate set above, T = 1 2 8 16 32 + slot checks
OUT=/raid/kimi/results/fe5c bash tests/fe5c_sweep.sh ; python3 scripts/summarize_fe5c_sweep.py /raid/kimi/results/fe5c/*.log
python3 tests/fe_dump_compare.py --root-a <reference checkout> --root-b . --seeds 64 --ref-torch   # 1 GPU
```

## Performance results

Per-platform result documents (one table + measurement method + reproduce each):

| Platform | Kernels | Mega-only, forced-balanced, GPU 0, µs at global M = 2 / 4 / 8 / 16 | Document |
|---|---|---|---|
| 8x H20-3e (SM90, 1830 MHz) | MXFP4 / QoQ fused (this repo) | 38.8 / 47.4 / 56.7 / 76.2 (MXFP4), 37.1 / 45.2 / 54.0 / 72.6 (QoQ) | [docs/H20_MEGAMOE_RESULTS.md](docs/H20_MEGAMOE_RESULTS.md) |
| 8x B200 (SM100, 1965 MHz) | W-MXFP4xA-FP8 (optimised upstream kernel) / W4A4 MXFP4 / W4A4 NVFP4 (new kernels) (`sm100_b200/`, on AichenF DeepGEMM `megamoe_nvfp4_dev`) | 32.4 / 37.1 / 42.2 / 46.8 (FP8 act), 32.6 / 37.7 / 41.6 / 46.8 (MXFP4), 32.1 / 38.9 / 38.1 / 47.3 (NVFP4) | [docs/B200_MEGAMOE_RESULTS.md](docs/B200_MEGAMOE_RESULTS.md) |
| 8x B200 (SM100, 1965 MHz) | Upstream baseline: [deepseek-ai/DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) main `78b6900` W-MXFP4xA-FP8 `fp8xfp4` MegaMoE, kernel unmodified | 50.5 / 49.1 / 56.3 / 61.9 | [docs/B200_MEGAMOE_RESULTS.md](docs/B200_MEGAMOE_RESULTS.md) |
| 8x H20-3e (SM90, 1830 MHz) | **E2E** (same graph, padding rows unrouted): MXFP4 / QoQ fused | 44.6 / 54.0 / 62.2 / 80.9 (MXFP4), 44.8 / 54.2 / 60.4 / 80.6 (QoQ) | [docs/H20_MEGAMOE_RESULTS.md](docs/H20_MEGAMOE_RESULTS.md) |
| 8x RTX 6000D (SM120, PCIe P2P, clocks not locked) | W4A8 / W4A4 MXFP4 / W4A4 NVFP4 `fp4_mega_moe_sm120` (CUDA events, cold L2) | 56.7 / 68.1 / 88.6 / 137.4 (W4A8), 56.1 / 67.6 / 88.1 / 136.2 (MXFP4), 56.7 / 68.9 / 91.4 / 142.2 (NVFP4); H3840 | [docs/SM120_MEGAMOE_RESULTS.md](docs/SM120_MEGAMOE_RESULTS.md) |

Same model scale for all rows (E384 / 48 local, H3072, I1280, top-8, EP8; the RTX 6000D row H3840) and the same forced-balanced routing; every column is the
kernel span on GPU 0, median of the last 3 of 30 streamed replays (nsys on H20, torch-profiler kernel durations on B200;
the RTX 6000D row: CUDA events, see below). The E2E
rows span from the start of the frontend kernel (router + top-8 + softmax + activation quantisation) to the end of the MegaMoE
kernel, with the forced-balanced routing written by one memcpy node in between (frontend sources for B200: `sm100_b200/fe_sm100/`). The two
B200 rows were measured in the same Slurm job and container; upstream DeepGEMM has no Hopper MegaMoE and no FP4-activation (W4A4)
MegaMoE, so those kernels have no upstream counterpart.

### H20: four shapes, EP8 and EP16

One table per shape. EP16 results occupy columns in the same table as EP8; future measurements extend
these four tables rather than adding separate EP16 tables. All times are microseconds (lower is better).
**T = tokens per rank; global M = EP × T.** “—” means no published measurement; “Unsupported” means the run
hit the kernel capacity limit. GCMoE is an external comparison, not the customer's baseline.

#### H4096 / I1536 / E640 / top-8 (customer shape)

Eight back-to-back layers with independent weights, time per layer, maximum of per-rank medians.
Clock setting 1980 MHz (observed under load: 1830 MHz). EP8 uses one host; EP16 uses two hosts with NCCL GIN.
At T=0.5, half the ranks have one real token and half have none; this is an average, not a fractional input row.

| Tokens/rank T | EP8 QoQ (bf16 in) | EP8 MXFP4 (FP8 in) | EP8 GCMoE | EP16 QoQ (int8 in) | EP16 MXFP4 | EP16 GCMoE |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 41.3 | 48.1 | — | 77.2 | — | — |
| 1 | 53.7 | 64.9 | — | 90.5 | — | — |
| 2 | 71.3 | 89.3 | — | 109.7 | — | — |
| 3 | — | — | — | 134.2 | — | — |
| 4 | 118.8 | 144.4 | — | 159.3 | — | — |
| 6 | — | — | — | 188.2 | — | — |
| 8 | 227.5 | 286.8 | — | 190.3 | — | — |
| 12 | — | — | — | 196.9 | — | — |
| 16 | 293.6 | 362.6 | — | 204.4 | — | — |
| 20 | — | — | — | 211.5 | — | — |
| 24 | — | — | — | 219.9 | — | — |
| 32 | 298.9 | 366.2 | — | — | — | — |
| 48 | 304.1 | 369.6 | — | — | — | — |

[Customer-shape measurement method and correctness](docs/H20_MEGAMOE_RESULTS.md#h4096--i1536--e640--top-8-ep8-and-two-node-ep16-2026-12-03).

The following three shapes use a different protocol: 1830 MHz, synthetic balanced routing, one operator call
per CUDA graph, cold L2 before each replay, maximum of per-rank medians over 30 samples. Frontend and shared
experts are excluded. Every rank has real tokens (no 0-token padding rows). Do not compare their numbers directly
with the eight-layer protocol above. QoQ/MXFP4: 52 points passed correctness (seed 0); GCMoE: 27 timings,
with no separate numerical correctness verdict in this sweep. EP16 remains unmeasured for these three shapes.

#### GLM-5.3-Flash — H4096 / I2048 / E256 / top-8

| Tokens/rank T | EP8 QoQ (int8 in) | EP8 MXFP4 (FP8 in) | EP8 GCMoE | EP16 QoQ | EP16 MXFP4 | EP16 GCMoE |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 67.9 | 81.6 | 94.9 | — | — | — |
| 2 | 99.7 | 119.1 | 135.1 | — | — | — |
| 4 | 163.7 | 189.9 | 211.6 | — | — | — |
| 8 | 165.1 | 192.4 | 234.0 | — | — | — |
| 16 | 169.5 | 194.8 | 216.9 | — | — | — |
| 32 | 175.5 | 202.6 | 224.3 | — | — | — |
| 64 | 280.4 | 354.1 | 259.9 | — | — | — |
| 128 | 508.6 | 659.5 | 372.3 | — | — | — |
| 256 | Unsupported | Unsupported | 653.4 | — | — | — |

#### DeepSeek-V4.1-Flash — H5120 / I2304 / E384 / top-6

| Tokens/rank T | EP8 QoQ (int8 in) | EP8 MXFP4 (FP8 in) | EP8 GCMoE | EP16 QoQ | EP16 MXFP4 | EP16 GCMoE |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 83.6 | 93.4 | 115.2 | — | — | — |
| 2 | 124.2 | 149.9 | 170.5 | — | — | — |
| 4 | 211.1 | 254.1 | 283.7 | — | — | — |
| 8 | 299.7 | 359.1 | 397.9 | — | — | — |
| 16 | 303.8 | 360.3 | 396.8 | — | — | — |
| 32 | 310.6 | 367.3 | 391.3 | — | — | — |
| 64 | 530.4 | 683.7 | 440.3 | — | — | — |
| 128 | 768.1 | 1006.5 | 552.4 | — | — | — |
| 256 | 1486.2 | 1965.4 | 898.3 | — | — | — |

#### DeepSeek-V4-Flash — H4096 / I2048 / E256 / top-6

| Tokens/rank T | EP8 QoQ (int8 in) | EP8 MXFP4 (FP8 in) | EP8 GCMoE | EP16 QoQ | EP16 MXFP4 | EP16 GCMoE |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 66.7 | 80.5 | 97.0 | — | — | — |
| 2 | 99.5 | 118.2 | 141.4 | — | — | — |
| 4 | 162.9 | 189.3 | 218.5 | — | — | — |
| 8 | 165.1 | 192.2 | 221.1 | — | — | — |
| 16 | 169.5 | 194.9 | 223.8 | — | — | — |
| 32 | 174.9 | 201.5 | 226.7 | — | — | — |
| 64 | 277.6 | 352.8 | 257.2 | — | — | — |
| 128 | 507.6 | 656.6 | 334.2 | — | — | — |
| 256 | 967.0 | 1277.2 | 651.3 | — | — | — |

GLM T=256 exceeds the expert-tile capacity in both of our formats. [Full Flash-shape method and evidence](docs/H20_MEGAMOE_RESULTS.md#flash-model-shapes-ep8-qoq--mxfp4--gcmoe-2026-12-03).

SM120 (8x RTX 6000D, PCIe P2P, no NVLink; host: [SM120 test host](#sm120-test-host-8x-rtx-6000d)): `fp4_mega_moe_sm120`,
one EP kernel for W4A8 (MXFP4 weights x MXFP8 activations) and W4A4 MXFP4 / NVFP4, over PCIe P2P or, for peers on
another host, the NIC (NCCL GIN), up to 32 ranks (across hosts with NCCL 2.32.3 or later: [NCCL version](docs/SM120_MEGAMOE_RESULTS.md#nccl-version)). **Use it for decode-size batches: fewer than 256 tokens per rank and
at most 128 tokens per local expert**; above that, use a grouped-GEMM MoE. This README's shape, EP8, cold L2
(256 MB written before each replay), W4A8 at H3840: 56.7 / 68.1 / 88.6 / 137.4 µs at M2 / 4 / 8 / 16; all formats, method and
correctness: [docs/SM120_MEGAMOE_RESULTS.md](docs/SM120_MEGAMOE_RESULTS.md); environment variables: [sm120_6000d/ENV.md](sm120_6000d/ENV.md).

Beyond one host, on the R6KD-CX8aaS hosts (EP8 on one host, EP16 on two, EP32 on four; `'lsa_where_reachable'`, GPU clocks
locked at 2430 MHz, slowest rank), this README's shape (H3840), µs per layer:

| tokens / rank | W4A8 EP8 | W4A8 EP16 | W4A8 EP32 | MXFP4 EP8 | MXFP4 EP16 | MXFP4 EP32 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 139.6 | 150.7 | 155.6 | 135.6 | 149.1 | 155.2 |
| 16 | 414.5 | 278.3 | 205.3 | 408.7 | 272.1 | 199.8 |
| 40 | 425.0 | 281.7 \* | 258.6 | 417.8 | 267.9 \* | 247.0 |
| 64 | 449.7 | 343.2 | 309.3 | 427.7 | 311.1 | 273.6 |
| 128 | 503.4 | 400.2 | 416.5 | 462.6 | 365.1 | 379.6 |
| 224 | 640.0 | 564.7 | 577.3 | 560.5 | 508.8 | 544.3 |

\* EP16 at 40 tokens per rank: on two of the HLJ hosts (the EP32 environment), the faster EP16 setup of the two.

Every point (1-224 tokens per rank), NVFP4 and the other three shapes:
[docs/SM120_MEGAMOE_RESULTS.md](docs/SM120_MEGAMOE_RESULTS.md#r6kd-cx8aas-hosts-ep8--ep16--ep32).

## Relevant source files

```text
csrc/fable_frontend.cu
csrc/fable_frontend.h
csrc/apis/mega.hpp
csrc/apis/mega_fused.hpp
csrc/jit_kernels/impls/sm90_mxfp4_mega_moe.hpp
csrc/jit_kernels/impls/sm90_fp4_mega_moe_h20_fused.hpp
deep_gemm/mega/__init__.py
deep_gemm/mega/fused.py
deep_gemm/include/deep_gemm/impls/fable_frontend_device.cuh
deep_gemm/include/deep_gemm/impls/fable_cc_select.cuh
deep_gemm/include/deep_gemm/impls/sm90_mxfp4_mega_moe.cuh
deep_gemm/include/deep_gemm/impls/sm90_fp4_mega_moe_h20_fused.cuh
deep_gemm/include/deep_gemm/impls/sm90_fp4_mega_moe_h20_fused_body.inl
deep_gemm/include/deep_gemm/impls/sm120_mxfp4_mega_moe.cu
deep_gemm/mega/sm120.py
tests/test_mega_moe_sm120.py
deep_gemm/include/deep_gemm/impls/sm120_fp4_mega_moe.cu
deep_gemm/mega/sm120_fp4.py
tests/test_mega_moe_sm120_fp4.py
sm120_6000d/vllm/
tests/test_fable_frontend_correctness.py
tests/test_four_api_smoke.py
tests/test_four_api_correctness.py
tests/test_select_in_mega.py
tests/fe_dump_compare.py
tests/profile_four_api_h20.py
tests/fe5_campaign_streamed.sh
tests/fe5_summarize_campaign.py
scripts/capture_four_api_h20_timelines_host.sh
scripts/capture_four_api_h20_timelines.sh
scripts/summarize_four_api_h20_last3.py
```

## License

This repository is released under the [MIT License](LICENSE).
