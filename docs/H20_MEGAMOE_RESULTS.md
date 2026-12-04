# H20 MegaMoE results (8x H20-3e)

Latest results: **2026-12-04**, final H20 implementation.
Back to the [README](../README.md); Blackwell results: [B200_MEGAMOE_RESULTS.md](B200_MEGAMOE_RESULTS.md).

## Latest four-shape EP8 results (2026-12-04)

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

Kernel SHA256: `6b23bfe388479b15b94679788b2edeb3faaa560eeade3b07a6048c33b388fdb8`.
[Raw final-version and GCMoE results](results/h20_ep8_final_20261204.json).

---

**Historical measurements below use earlier revisions and their own protocols. They are not measurements of the current implementation.**

## Performance results (2026-09-13)

Microseconds; M = global tokens over the 8 ranks (M2 / M4 / M8 = 1 row per rank, M16 = 2 rows);
fused backend (`mxfp4_mega_moe_fused` / `qoq_mega_moe_fused`); GPU 0, median of the last 3
replays, median over the clean passes (inter-rank Mega-start skew <= 20 us; pass counts in the
measurement method).

| | Precision | 0-token rows | M2 | M4 | M8 | M16 |
|---|---|---|---:|---:|---:|---:|
| E2E, normal routing | MXFP4 | 0-token rows ROUTED (no skip) | 64.0 | 64.4 | 68.0 | 80.9 |
| E2E, normal routing | MXFP4 | **0-token rows UNROUTED (skip, default)** | 53.4 | 59.4 | 67.8 | 80.8 |
| E2E, normal routing | QoQ | 0-token rows ROUTED (no skip) | 62.3 | 61.8 | 66.5 | 79.7 |
| E2E, normal routing | QoQ | **0-token rows UNROUTED (skip, default)** | 51.8 | 59.1 | 66.4 | 79.6 |
| E2E, forced-balanced | MXFP4 | 0-token rows ROUTED (no skip) | 45.0 | 53.9 | 63.0 | 80.7 |
| E2E, forced-balanced | MXFP4 | **0-token rows UNROUTED (skip, default)** | 44.6 | 54.0 | 62.2 | 80.9 |
| E2E, forced-balanced | QoQ | 0-token rows ROUTED (no skip) | 44.4 | 54.2 | 60.9 | 80.3 |
| E2E, forced-balanced | QoQ | **0-token rows UNROUTED (skip, default)** | 44.8 | 54.2 | 60.4 | 80.6 |
| Mega-only, balanced | MXFP4 | - | 38.8 | 47.4 | 56.7 | 76.2 |
| Mega-only, balanced | QoQ | - | 37.1 | 45.2 | 54.0 | 72.6 |
| FE kernel | both | 0-token rows ROUTED (no skip) | 2.5–2.7 | 2.5–2.7 | 2.5–2.7 | 2.8–3.0 |
| FE kernel | both | **0-token rows UNROUTED (skip, default)** | 2.8 | 2.8–2.9 | 2.7–2.8 | 3.0–3.1 |

0-token rows: at M2 / M4 only the ranks that own a token have a real input row; the other ranks' row is all-zero padding (a "0-token row"). **0-token rows ROUTED** = `DG_FE_ZERO_ROW_UNROUTED=0`, the frontend treats the 0-token row like a real token and routes it (to experts 0..7 on rank 0), so the MegaMoE does useless work for it. **0-token rows UNROUTED** = the default `DG_FE_ZERO_ROW_UNROUTED=1`, the frontend detects the all-zero row and marks it as not routed; the MegaMoE dispatches nothing for it and writes a zero output (exact: x = 0 gives y = 0). Only the normal-routing rows at M2 / M4 are affected.

Rows: **E2E** = frontend kernel + fused MegaMoE kernel in one CUDA graph, span from the frontend
start to the MegaMoE end; **normal routing** = the frontend's real top-8 of random hidden rows;
**forced-balanced** = the frontend runs, then one graph memcpy node overrides its routing with
the balanced assignment (`expert = s * 48 + (g + 7 s) % 48`, weight 1/8; `DG_PROFILE_FORCE_BALANCED=1`);
**Mega-only** = the fused MegaMoE kernel alone with the same balanced assignment; **FE kernel** =
the frontend kernel span (`router_cc_lean_kernel`, `DG_FE_SELECT_IN_MEGA=1`: the kernel ends after
the keys, the MegaMoE prologue selects). At M2 / M4 only the ranks that own a token carry a real row
(ranks 0, 4 / 0, 1, 4, 5); the other ranks' row is all-zero padding, which the frontend leaves
unrouted (`DG_FE_ZERO_ROW_UNROUTED=1`, exact: x = 0 gives y = 0). The 256 MiB L2 flush, the TP4
reduce-scatter and the TP4 all-gather sit between the replays, outside the graph.

**Measurement method:** host `10.6.131.8`, eight H20-3e with the SM clock locked at 1830 MHz
(`nvidia-smi -lgc 1830,1830`, verified by the capture script), container `fe5c_build` (the
pinned image above). All rows: `main` `9d2f7e9` (one build, `_C` extension sha256 `3acb4e2`;
the default code paths of this tree), one session 2026-09-13 05:27-07:44 UTC: 5 interleaved
passes (per pass: E2E normal routed, E2E normal unrouted, E2E forced-balanced routed, E2E
forced-balanced unrouted, Mega-only; `tests/fe5_campaign_zr_interleave.sh`) plus 3 extra E2E
passes for the cells with fewer than 3 clean passes; a cell is the median over its clean passes,
i.e. the passes whose last 3 replays all have an inter-rank Mega-start skew <= 20 us (E2E and FE:
5-8 clean of 8 passes per cell at M4 / M8 / M16, 2-7 of 8 at M2; Mega-only: 5 of 5).
`scripts/capture_four_api_h20_timelines.sh` runs `tests/profile_four_api_h20.py` under Nsight
Systems (`--trace=cuda,nvtx --cuda-graph-trace=node --sample=none --cpuctxsw=none`) with
`DG_PROFILE_STREAMED=1 DG_PROFILE_ITERS=30`: after 2 warm-up replays, the 30 measured replays of a
case are enqueued back-to-back on the stream (L2 flush, input copy, reduce-scatter, graph replay,
all-gather; no per-iteration `torch.cuda.synchronize()` / `dist.barrier()`), so the ranks align
through the on-stream collectives. `scripts/summarize_four_api_h20_last3.py` reads the report of
GPU 0, takes the last 3 replays, measures each span (E2E: frontend kernel start -> MegaMoE kernel
end; Mega-only: kernel start -> end; FE: frontend kernel start -> end) and reports their median;
`tests/fe5_summarize_campaign.py` takes the median over the passes (Mega-only: 5 passes). Env of
the runs: `DG_FE_SELECT_IN_MEGA=1 DG_PROFILE_STREAMED=1 DG_PROFILE_ITERS=30`, plus
`DG_PROFILE_FORCE_BALANCED=1` for the forced-balanced rows and `DG_FE_ZERO_ROW_UNROUTED=0` for the
routed rows; every other knob at its library default.

Reproduce (inside the container, repo root; 8 idle GPUs, clock locked):

```bash
# E2E normal + forced-balanced, 3 passes each, then one Mega-only pass; prints the per-capture tables
bash tests/fe5_campaign_streamed.sh 3 /raid/kimi/results/fe5/cap_streamed            # ~16 min
python3 tests/fe5_summarize_campaign.py /raid/kimi/results/fe5/cap_streamed          # medians over the passes
# one capture set by hand (what the campaign script calls)
DG_FE_SELECT_IN_MEGA=1 DG_PROFILE_STREAMED=1 DG_PROFILE_ITERS=30 DG_PROFILE_FORCE_BALANCED=0 \
  OUT=/raid/kimi/results/x SCOPES=e2e BACKENDS=fused QUANTS="mxfp4 qoq" TOKENS_LIST="2 4 8 16" FORCE=1 \
  bash scripts/capture_four_api_h20_timelines.sh
SCOPES=e2e BACKENDS=fused python3 scripts/summarize_four_api_h20_last3.py /raid/kimi/results/x
```

Env knobs of this tree (all read once per process; the table above uses the defaults except where noted):

| Knob | Default | Meaning |
|---|---|---|
| `DG_FE_SELECT_IN_MEGA` | 0 (the profiling driver and the campaign scripts set 1) | cc frontend ends after the 384 keys per token; the fused MegaMoE prologue selects top-8 + softmax |
| `DG_FE_ROUTER_L2_PERSIST` | 1 on the cc path, 0 otherwise | router weights in the persisting-L2 set-aside (access-policy-window launch attribute) |
| `DG_FE_ROUTER_WLAYOUT` | `fragment` | swapab path: router weights permuted once into m16n8k16 A-fragment order (`fable_router_weight_fragment_layout`); `row`, `pre` (caller permuted) |
| `DG_FE_STAMPS` | 0 | per-CTA `%globaltimer` phase stamps of the frontend kernel (`fable_frontend_stamps`) |
| `DG_FE_FORCE_BALANCED` | 0 | `tests/test_four_api_correctness.py`: the forced-balanced override, reference follows it |
| `DG_FE_ZERO_ROW_UNROUTED` | 1 | cc frontend: an all-zero hidden row (a padding row of a rank that owns no token) is left unrouted (all-zero keys / `topk_idx` -1, weight 0) instead of tie-broken onto experts 0..7 on rank 0; exact (x = 0 gives y = 0 either way), non-zero rows bit-identical |
| `DG_FP4_FINE_COMBINE` | 1 | per-token arrival counters replace the combine NVLink barrier (combine warps claim tokens from a per-launch ticket) |
| `DG_FP4_PUSH_DISPATCH`, `DG_FP4_PUSH_DISPATCH_MAX_M` | 1, 16 | source rank pushes routed rows + tickets into the destination pool during routing (<= MAX_M global tokens) |
| `DG_FP4_LEAN_ROUTING` | 1 | publish non-zero experts only; no cross-rank count broadcast under push |
| `DG_FP4_PUSH_DONE_FLAGS` | 1 | per-rank DONE count replaces NVLink barrier #1 (lean push) |
| `DG_FP4_QOQ_INLINE_S2` | 1 | QoQ: fold s2 into the int8 weight at decode, one int32 set per task, one promote |
| `DG_FP4_QIS2_PREFETCH_PACKED` | 1 | QoQ inline-s2 loop: packed-word LDS before the wgmma wait |
| `DG_FP4_STREAMK`, `DG_FP4_STREAMK_MAX_M` | 1, 8 | stream-K unit ranges over all 78 SMs when the launch has fewer L1 tasks than SMs (M <= 4 in practice) |
| `DG_FP4_L1_BN`, `DG_FP4_L2_BN`, `DG_FP4_BN512_MIN_M`, `DG_FP4_BN512_MAX_M` | 512, 256, 16, 16 | wide (512-row) L1 tasks for M = 16 |
| `DG_FP4_SPLITK_L1` | 1 | L1 tasks of the last partial wave run as two K halves |
| `DG_FP4_DIST_BCAST` | 1 | dispatch expert-count broadcast spread over all SMs |
| `DG_FP4_PREFETCH_KBLOCKS` | 0 under push dispatch or >= 16 rows per rank, else 8 | weight K-blocks prefetched into L2 per task while waiting for activations |
| `DG_FP4_BM8_STAGES` | 4 | pipeline depth of the BM8 tier (2 K128 blocks per stage; 1 with wide tasks) |
| `DG_FP4_HALF_TILE`, `DG_FP4_L2_HALFROW`, `DG_FP4_SPLITK_L2`, `DG_FP4_NVL_FAST_EPI`, `DG_FP4_SWAP_PIPE`, `DG_FP4_QIS2_FRAGS`, `DG_FP4_QIS2_ILV`, `DG_FP4_RF_PREFETCH_PACKED`, `DG_FP4_POOL_STRIDE_DEBUG`, `DG_FP4_SPIN_TIMEOUT` | 0 / 2 (frags) | alternative task shapes and debug switches, off in the table above (documented in `csrc/jit_kernels/impls/sm90_fp4_mega_moe_h20_fused.hpp`) |
| `DG_PROFILE_STREAMED`, `DG_PROFILE_ITERS` | 0, 8 | profiling: back-to-back replays (1) and replay count; the table uses 1 / 30 |
| `DG_PROFILE_FORCE_BALANCED` | 0 | profiling: forced-balanced routing in the E2E scope (memcpy override) |
| `DG_PROFILE_HOST_BARRIER` | 0 | profiling: `dist.barrier()` before each replay when not streamed |
| `DG_BENCH_FLUSH_L2_BYTES` | 256 MiB | profiling: L2 flush size between replays |


## H4096 / I1536 / E640 / top-8, EP8 and two-node EP16 (2026-12-03)

Hidden 4096, intermediate 1536, 640 experts (80 per rank in EP8, 40 per rank in EP16), top-8. One kernel
(`sm90_fp4_mega_moe_h20_v2.cu`, `deep_gemm.mega.h20_v2`): two independent CTAs per SM, each two RS-wgmma warpgroups + a
producer warp streaming weight blocks (bulk copy) and token blocks (TMA, 128B swizzle) through a 4-stage ring + an
epilogue warp; epoch flags instead of cross-rank barriers (every CTA polls the peers' flags itself, routing counts carry
the epoch). Two weight formats: QoQ (QServe W4A8: uint4 codes, per (row, K128) zero point and integer scale, per-row
scale; int8 activations with one scale per token; `qoq_mega_moe_h20_v2`) and MXFP4 (E2M1 + E8M0 per 32, FP8 activations
with K128 scales; `mxfp4_mega_moe_h20_v2`). QoQ EP8 also takes bf16 rows and quantises them per token inside the launch.
EP16: the same kernel per node over 2T rows (`H20V2EP16`): each rank puts its T rows to its rail peer (same local rank on
the other node) with one NCCL GIN put and runs the node's 320 experts over its own and the peer's rows; the combine puts
each peer row's partial sum back.

EP8, one host (NVLink P2P), µs per layer:

| Global M (all ranks) | Tokens per rank | QoQ (bf16 in) | MXFP4 (FP8 in) |
|---:|---:|---:|---:|
| 4 | 0.5 | 41.3 | 48.1 |
| 8 | 1 | 53.7 | 64.9 |
| 16 | 2 | 71.3 | 89.3 |
| 32 | 4 | 118.8 | 144.4 |
| 64 | 8 | 227.5 | 286.8 |
| 128 | 16 | 293.6 | 362.6 |
| 256 | 32 | 298.9 | 366.2 |
| 384 | 48 | 304.1 | 369.6 |

EP16, two hosts (cross-node exchange over NCCL GIN inside the kernel, GDAKI), QoQ with int8 rows in, µs per layer:

| Global M (all ranks) | Tokens per rank | QoQ (int8 in) |
|---:|---:|---:|
| 8 | 0.5 | 77.2 |
| 16 | 1 | 90.5 |
| 32 | 2 | 109.7 |
| 48 | 3 | 134.2 |
| 64 | 4 | 159.3 |
| 96 | 6 | 188.2 |
| 128 | 8 | 190.3 |
| 192 | 12 | 196.9 |
| 256 | 16 | 204.4 |
| 320 | 20 | 211.5 |
| 384 | 24 | 219.9 |

Method (`tests/test_h20_ep16.py --impl v2 --layers 8`): forced-balanced routing; one CUDA graph of 8 back-to-back
launches, each layer with its own weight copy (8 x the expert weights, far more than L2), no flush between the layers;
time per layer = replay time / 8; median of 30 replays per rank, max over the ranks. Inputs and top-k ids / weights
are device tensors; no frontend in the span (QoQ bf16 in: the per-token quantisation is inside the launch). Clocks set
with `nvidia-smi -lgc 1980,1980`; under this load `nvidia-smi dmon` showed an SM clock of 1830 MHz. Global M = tokens
before top-k summed over all ranks, spread evenly (`--global-tokens M`); rows below 1 token per rank: some ranks have
1 row, the others 0.

Correctness: every point above, 2 seeds each, against the exact-quantised reference (quantised activations, dequantised
weights, quantised intermediate): EP8 QoQ cos_min >= 0.99992, EP8 MXFP4 cos_min >= 0.99995, EP16 QoQ cos_min >= 0.99993.

```bash
# EP8 (one host); MXFP4: --quant mxfp4 without --bf16-in
torchrun --standalone --nproc-per-node 8 tests/test_h20_ep16.py --mode ep8 --quant qoq --bf16-in --impl v2 \
  --hidden 4096 --intermediate 1536 --experts 640 --topk 8 --global-tokens 64 --layers 8
# EP16 (two hosts, node rank 0 / 1)
torchrun --nnodes 2 --node-rank <0|1> --nproc-per-node 8 --master-addr <node0> --master-port 29655 \
  tests/test_h20_ep16.py --mode ep16 --quant qoq --transport gin --impl v2 \
  --hidden 4096 --intermediate 1536 --experts 640 --topk 8 --global-tokens 128 --layers 8
```
