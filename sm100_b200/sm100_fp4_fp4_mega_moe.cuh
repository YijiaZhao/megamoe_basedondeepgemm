#pragma once

#include <cstdint>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>

#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/tma_copy.cuh>
#include <deep_gemm/common/utils.cuh>
#include <deep_gemm/comm/barrier.cuh>
#include <deep_gemm/layout/sym_buffer.cuh>
#include <deep_gemm/layout/mega_moe.cuh>
#include <deep_gemm/mma/sm100.cuh>
#include <deep_gemm/scheduler/mega_moe.cuh>
#include <deep_gemm/ptx/tcgen05.cuh>
#include <deep_gemm/ptx/tma.cuh>
#include <deep_gemm/ptx/utils.cuh>

namespace deep_gemm {

template <
    uint32_t kNumMaxTokensPerRank,
    uint32_t kHidden, uint32_t kIntermediateHidden,
    uint32_t kNumExperts, uint32_t kNumTopk,
    uint32_t kSFVecSize,
    uint32_t kNumExpertsPerWave,
    uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K,
    uint32_t STORE_BLOCK_M,
    uint32_t SF_BLOCK_M, uint32_t SF_BLOCK_N,
    uint32_t kNumMaxPoolTokens,
    uint32_t kNumPaddedSFPoolTokens,
    uint32_t kNumStages,
    uint32_t kNumDispatchThreads, uint32_t kNumNonEpilogueThreads,
    uint32_t kNumEpilogueThreads,
    uint32_t kNumSMs, uint32_t kNumRanks,
    float kActivationClamp,
    bool kFastMath,
    bool kPushDispatch, bool kNoCleanBarrier, bool kPhaseStamps,
    uint32_t kNumCombineSplits,
    bool kStaticSlots,
    bool kDeterministicSlots,
    bool kAliasSendBuffer,
    bool kTaskRing,
    uint32_t kBlockKL2,
    uint32_t L1_SHAPE_N = kIntermediateHidden * 2,
    uint32_t L1_SHAPE_K = kHidden,
    uint32_t L2_SHAPE_N = kHidden,
    uint32_t L2_SHAPE_K = kIntermediateHidden,
    uint32_t kNumDispatchWarps = kNumDispatchThreads / 32,
    uint32_t kNumMMANonEpilogueWarps = kNumNonEpilogueThreads / 32,
    uint32_t kNumEpilogueWarps = kNumEpilogueThreads / 32,
    uint32_t kNumEpilogueWarpgroups = kNumEpilogueWarps / 4,
    uint32_t kNumThreads = kNumDispatchThreads + kNumNonEpilogueThreads + kNumEpilogueThreads,
    uint32_t kNumTokensPerWarp = 32 / kNumTopk,
    uint32_t kNumExpertsPerRank = kNumExperts / kNumRanks
>
CUTLASS_GLOBAL __launch_bounds__(kNumThreads, 1) void
sm100_fp4_fp4_mega_moe_impl(void* y,
                            int* cumulative_local_expert_recv_stats,
                            const uint32_t num_tokens,
                            const __grid_constant__ layout::SymBuffer<kNumRanks> sym_buffer,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l1_acts,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l1_acts_sf,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l1_weights,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l1_weights_sf,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l1_output,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l2_acts,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l2_acts_sf,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l2_weights,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l2_weights_sf,
                            unsigned long long* phase_stamps) {
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 1000)) or defined(__CLION_IDE__)
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    using Allocator = cute::TMEM::Allocator2Sm;

    // Template checks
    DG_STATIC_ASSERT(kNumDispatchThreads % 128 == 0, "Invalid number of dispatch threads");
    DG_STATIC_ASSERT(kNumNonEpilogueThreads == 128, "Invalid number of MMA non-epilogue threads");
    DG_STATIC_ASSERT(kNumEpilogueThreads % 128 == 0, "Invalid number of MMA epilogue and combine threads");
    DG_STATIC_ASSERT(kNumExperts % kNumRanks == 0, "Invalid number of experts or ranks");
    DG_STATIC_ASSERT(kSFVecSize == 32 or kSFVecSize == 16, "Invalid SF vector size (32 = MXFP4/UE8M0, 16 = NVFP4/UE4M3)");
    constexpr bool kIsNVFP4 = kSFVecSize == 16;
    // Number of 32-bit SF words (4 SF bytes each) per token per BLOCK_K: 1 for MXFP4, 2 for NVFP4
    // Per-phase K blocks: BLOCK_K for L1 (K = hidden), kBlockKL2 for L2 (K = intermediate); stage buffers are sized for the larger
    constexpr uint32_t kNumSFWordsPerBlockK = BLOCK_K / (kSFVecSize * 4);
    constexpr uint32_t kNumSFWordsPerBlockKL2 = kBlockKL2 / (kSFVecSize * 4);
    DG_STATIC_ASSERT(kNumSFWordsPerBlockK * kSFVecSize * 4 == BLOCK_K, "Invalid SF words per block K");
    DG_STATIC_ASSERT(kNumSFWordsPerBlockKL2 * kSFVecSize * 4 == kBlockKL2 and kBlockKL2 <= BLOCK_K, "Invalid L2 K block");

    // Thread indices
    const bool is_leader_cta = cute::block_rank_in_cluster() == 0;
    const uint32_t sm_idx = blockIdx.x;
    const uint32_t thread_idx = threadIdx.x;
    const uint32_t warp_idx = cutlass::canonical_warp_idx_sync();
    const uint32_t lane_idx = ptx::get_lane_idx();

    // Optional phase timestamps (globaltimer, ns; `kPhaseStamps`). Slots:
    //   0 min kernel entry | 1 max dispatch barrier #1 / DONE acquired | 2 max pool ready (arrival counts published)
    //   3 min first math task | 4 max last L1 task end | 5 max last L2 task end
    //   6 max combine barrier #2 done | 7 max combine end | 8 max routing count done
    //   9 max routing writes / pushes issued | 10 max grid sync / DONE signalled | 12 max barrier #3 done
    const auto stamp_min = [&](const uint32_t slot) {
        if constexpr (kPhaseStamps) {
            unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
            atomicMin(phase_stamps + slot, t);
        }
    };
    const auto stamp_max = [&](const uint32_t slot) {
        if constexpr (kPhaseStamps) {
            unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
            atomicMax(phase_stamps + slot, t);
        }
    };
    // Accumulators (all SMs): 20/21 sum of L1 task ns / count, 22/23 L2 task ns / count (MMA warp: first full-barrier
    // wait -> last commit), 24 sum of A-loader L1 arrival-spin ns, 25 sum of A-loader L2-mask-spin ns, 26/27 task sum / count of
    // TMEM-empty waits (MMA warp) -- nonzero when the epilogue is the bottleneck
    const auto stamp_now = [&]() {
        unsigned long long t = 0;
        if constexpr (kPhaseStamps)
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        return t;
    };
    const auto stamp_accumulate = [&](const uint32_t slot, const unsigned long long& delta, const unsigned long long& count) {
        if constexpr (kPhaseStamps) {
            atomicAdd(phase_stamps + slot, delta);
            if (count) atomicAdd(phase_stamps + slot + 1, count);
        }
    };

    // Prefetch TMA descriptors at the very beginning
    // DONE broadcast to this CTA's task roles: [0, kNumExpertsPerRank) local expert counts, [64] flag (0 -> 1 once DONE was acquired)
    DG_STATIC_ASSERT(kNumExpertsPerRank <= 64, "DONE broadcast: at most 64 local experts");
    __shared__ __align__(16) uint32_t smem_done_bcast[65];
    // Task ring (multi-wave schedules, `kTaskRing`): warp `kNumDispatchWarps + 3` runs the scheduler once per CTA and publishes
    // each task (phase, expert, K blocks, m, n, the expert's token count and pool block offset) into a shared-memory ring;
    // the loaders, the MMA warp and the epilogue read it instead of each running the scheduler between their tasks
    constexpr bool kUseTaskRing = kTaskRing and not kStaticSlots;
    constexpr uint32_t kNumRingSlots = 16;
    __shared__ __align__(16) uint32_t smem_task_ring[kUseTaskRing ? kNumRingSlots * 8 : 1];
    __shared__ __align__(8) uint64_t smem_ring_bars[kUseTaskRing ? kNumRingSlots * 2 : 2];
    const auto ring_full = [&](const uint32_t& i) { return reinterpret_cast<Barrier*>(smem_ring_bars + i); };
    const auto ring_empty = [&](const uint32_t& i) { return reinterpret_cast<Barrier*>(smem_ring_bars + kNumRingSlots + i); };
    if (warp_idx == 0) {
        if (lane_idx == 0) stamp_min(0);
        if (lane_idx == 0) smem_done_bcast[64] = 0u, smem_done_bcast[63] = 0u;
        cute::prefetch_tma_descriptor(&tensor_map_l1_acts);
        cute::prefetch_tma_descriptor(&tensor_map_l1_acts_sf);
        cute::prefetch_tma_descriptor(&tensor_map_l1_weights);
        cute::prefetch_tma_descriptor(&tensor_map_l1_weights_sf);
        cute::prefetch_tma_descriptor(&tensor_map_l1_output);
        cute::prefetch_tma_descriptor(&tensor_map_l2_acts);
        cute::prefetch_tma_descriptor(&tensor_map_l2_acts_sf);
        cute::prefetch_tma_descriptor(&tensor_map_l2_weights);
        cute::prefetch_tma_descriptor(&tensor_map_l2_weights_sf);
    }

    // Workspaces
    const auto workspace = layout::Workspace(
        sym_buffer.get_base_ptr(), kNumRanks, kNumExperts, kNumMaxTokensPerRank, kNumTopk);

    // Token and buffer layouts
    constexpr auto fp8_token_layout = layout::Data(kHidden / 2);  // packed E2M1 tokens
    constexpr auto bf16_token_layout = layout::Data(kHidden * sizeof(nv_bfloat16));
    constexpr auto fp8_intermediate_token_layout = layout::Data(kIntermediateHidden / 2);  // packed E2M1 intermediate
    constexpr auto fp8_sf_layout = layout::Data(kHidden / kSFVecSize);
    constexpr auto fp8_intermediate_sf_layout = layout::Data(kIntermediateHidden / kSFVecSize, false);  // per-token SF bytes need not be 16B (e.g. I=1280 -> 40 B); the buffer is addressed as [k_uint][tokens]
    constexpr auto input_topk_idx_layout = layout::Data(kNumTopk * sizeof(int64_t), false);
    constexpr auto input_topk_weights_layout = layout::Data(kNumTopk * sizeof(float), false);
    constexpr auto l1_topk_weights_layout = layout::Data(sizeof(float), false);

    // Registered inputs
    const auto input_token_buffer = layout::Buffer(
        fp8_token_layout, 1, kNumMaxTokensPerRank,
        workspace.get_end_ptr());
    const auto input_sf_buffer = layout::Buffer(
        fp8_sf_layout, 1, kNumMaxTokensPerRank,
        input_token_buffer.get_end_ptr());
    const auto input_topk_idx_buffer = layout::Buffer(
        input_topk_idx_layout, 1, kNumMaxTokensPerRank,
        input_sf_buffer.get_end_ptr());
    const auto input_topk_weights_buffer = layout::Buffer(
        input_topk_weights_layout, 1, kNumMaxTokensPerRank,
        input_topk_idx_buffer.get_end_ptr());

    // SF and its buffer configs
    constexpr uint32_t kGranK = kSFVecSize;
    constexpr uint32_t kNumUTCCPAlignedElems = 128;
    DG_STATIC_ASSERT(SF_BLOCK_M == math::constexpr_align(BLOCK_M, kNumUTCCPAlignedElems), "Invalid SF_BLOCK_M");
    DG_STATIC_ASSERT(SF_BLOCK_N == math::constexpr_align(BLOCK_N, kNumUTCCPAlignedElems), "Invalid SF_BLOCK_N");

    // UTCCP 4x32 transpose index mapping within each 128-element group
    const auto transform_sf_token_idx = [](const uint32_t& token_idx_in_expert) {
        const uint32_t idx = token_idx_in_expert % BLOCK_M;
        return token_idx_in_expert / BLOCK_M * SF_BLOCK_M +
               (idx & ~127u) + (idx & 31u) * 4 + ((idx >> 5) & 3u);
    };

    // L1 inputs
    const auto l1_token_buffer = layout::Buffer(
        fp8_token_layout, 1, kNumMaxPoolTokens,
        input_topk_weights_buffer.get_end_ptr());
    const auto l1_sf_buffer = layout::Buffer(
        fp8_sf_layout, 1, kNumPaddedSFPoolTokens,
        l1_token_buffer.get_end_ptr());
    const auto l1_topk_weights_buffer = layout::Buffer(
        l1_topk_weights_layout, 1, kNumMaxPoolTokens,
        l1_sf_buffer.get_end_ptr());

    // L2 inputs
    const auto l2_token_buffer = layout::Buffer(
        fp8_intermediate_token_layout, 1, kNumMaxPoolTokens,
        l1_topk_weights_buffer.get_end_ptr()
    );
    const auto l2_sf_buffer = layout::Buffer(
        fp8_intermediate_sf_layout, 1, kNumPaddedSFPoolTokens,
        l2_token_buffer.get_end_ptr()
    );

    // Combine inputs
    const auto combine_token_buffer = layout::Buffer(
        bf16_token_layout, kNumTopk, kNumMaxTokensPerRank,
        l2_sf_buffer.get_end_ptr()
    );

    // Data types
    // NOTES: both activations and weights are packed FP4 (e2m1); shared memory tiles are addressed in bytes
    using a_dtype_t = cutlass::float_e2m1_t;
    using b_dtype_t = cutlass::float_e2m1_t;
    using sf_dtype_t = std::conditional_t<kIsNVFP4, cutlass::float_ue4m3_t, cutlass::float_ue8m0_t>;
    constexpr bool kNVUseUE4M3 = kIsNVFP4;

    using smem_ab_t = uint8_t;
    constexpr uint32_t BLOCK_K_BYTES = BLOCK_K / 2;

    // MMA configs
    // NOTES: always swap A/B, 2-CTA MMA, and matrices are K-major
    // Half-N mode (BLOCK_N = 64, tiny M): 2-CTA UMMA with M = 128 (64 rows per CTA) uses the "2x2" TMEM data path:
    // the accumulator's N columns are split in halves over lanes [0, 64) and [64, 128), so tokens 0..7 live in lanes 0..63 and
    // tokens 8..15 in lanes 64..127 (each over the CTA's 64 weight rows). One epilogue warpgroup: warp w handles weight rows
    // 32 * (w % 2) .. +32 of token half w / 2. Scale factors: the weights' SF rows 0..63 are replicated into lane groups 2, 3 in
    // smem before UTCCP; the tokens' SF words are written (by the dispatch and the L1 epilogue) at row t % 8, word (t / 8) * 2 (+1 replica).
    constexpr bool kHalfN = BLOCK_N == 64;
    constexpr uint32_t LAYOUT_AD_M = BLOCK_N;
    constexpr uint32_t UMMA_M = LAYOUT_AD_M * 2;
    DG_STATIC_ASSERT(BLOCK_N == 128 or kHalfN, "Invalid block N");
    DG_STATIC_ASSERT(!kHalfN || (kNumEpilogueWarpgroups == 1 and BLOCK_M == 16 and kPushDispatch and kStaticSlots),
                     "Half-N mode needs one epilogue warpgroup, BLOCK_M = 16 and static-slot push dispatch");
    constexpr uint32_t UMMA_N = BLOCK_M;  // Swap AB
    constexpr uint32_t UMMA_K = 64;  // `kind::mxf4` / `kind::mxf4nvf4`
    constexpr uint32_t LOAD_BLOCK_M = BLOCK_M / 2;  // Multicast on A
    constexpr uint32_t LOAD_BLOCK_N = BLOCK_N;
    DG_STATIC_ASSERT(BLOCK_M % 16 == 0, "Invalid block M");
    DG_STATIC_ASSERT(BLOCK_N == LAYOUT_AD_M, "Invalid block N");
    DG_STATIC_ASSERT(BLOCK_K == 128 or BLOCK_K == 256 or BLOCK_K == 512, "Invalid block K");  // packed rows: 64 / 128 / 2 x 128 B
    // 128 B swizzle atoms along K (packed FP4: 256 elements per atom)
    constexpr uint32_t ATOM_K_BYTES = 128;
    constexpr uint32_t kNumKAtoms = (BLOCK_K / 2) / ATOM_K_BYTES;
    constexpr uint32_t kNumKAtomsL2 = (kBlockKL2 / 2) / ATOM_K_BYTES;
    DG_STATIC_ASSERT(kNumKAtoms >= 1 and kNumKAtomsL2 >= 1 and (BLOCK_K / 2) % ATOM_K_BYTES == 0 or BLOCK_K == 128, "Invalid K atoms");

    // Swizzle configs
    constexpr uint32_t kSwizzleAMode = BLOCK_K_BYTES >= ATOM_K_BYTES ? ATOM_K_BYTES : BLOCK_K_BYTES;  // 128 B atoms (64 B for BLOCK_K 128)
    constexpr uint32_t kSwizzleBMode = kSwizzleAMode;
    constexpr uint32_t kAtomBytes = kSwizzleAMode;
    constexpr uint32_t kSwizzleCDMode = 128;
    DG_STATIC_ASSERT((BLOCK_N * sizeof(nv_bfloat16)) % kSwizzleCDMode == 0, "Invalid block N");

    // Epilogue configs
    constexpr uint32_t kNumEpilogueStages = 2;
    constexpr uint32_t kNumTMAStoreStages = 2;

    // Shared memory
    constexpr uint32_t kSharedMemoryAlignment = 1024;
    extern __shared__ __align__(kSharedMemoryAlignment) uint8_t smem_buffer[];

    // Shared memory sizes
    // NOTES: packed FP4 CD output for L1 (2 TMA stages, BLOCK_N/2 post-SwiGLU columns = BLOCK_N/4 bytes), BF16 output for L2 (no TMA, a single stage)
    constexpr uint32_t L1_OUT_BLOCK_N = BLOCK_N / 2;
    constexpr uint32_t L1_OUT_BLOCK_N_BYTES = L1_OUT_BLOCK_N / 2;
    constexpr uint32_t SMEM_EXPERT_COUNT_SIZE =
        math::constexpr_align<uint32_t>(kNumExperts * sizeof(uint32_t), kSharedMemoryAlignment);
    constexpr uint32_t SMEM_SEND_BUFFER_SIZE =
        math::constexpr_align(fp8_token_layout.get_num_bytes() * kNumDispatchWarps, kSharedMemoryAlignment);
    constexpr uint32_t SMEM_A_SIZE_PER_STAGE = LOAD_BLOCK_M * BLOCK_K_BYTES;
    constexpr uint32_t SMEM_B_SIZE_PER_STAGE = LOAD_BLOCK_N * BLOCK_K_BYTES;
    constexpr uint32_t SMEM_SFA_SIZE_PER_STAGE = SF_BLOCK_M * sizeof(uint32_t) * kNumSFWordsPerBlockK;
    constexpr uint32_t SMEM_SFB_SIZE_PER_STAGE = SF_BLOCK_N * sizeof(uint32_t) * kNumSFWordsPerBlockK;
    constexpr uint32_t SMEM_CD_L1_SIZE =
        kNumEpilogueWarpgroups * STORE_BLOCK_M * L1_OUT_BLOCK_N_BYTES * kNumTMAStoreStages;
    constexpr uint32_t SMEM_CD_L2_SIZE =
        kNumEpilogueWarpgroups * STORE_BLOCK_M * BLOCK_N * sizeof(nv_bfloat16) * (kHalfN ? 2u : 1u);  // half-N: one tile per token half
    constexpr uint32_t SMEM_CD_SIZE = SMEM_CD_L1_SIZE > SMEM_CD_L2_SIZE ? SMEM_CD_L1_SIZE : SMEM_CD_L2_SIZE;
    constexpr uint32_t SMEM_CD_L1_SIZE_PER_STAGE = SMEM_CD_L1_SIZE / kNumTMAStoreStages;
    // Alias send buffers (push dispatch only): the dispatch row buffers overlay C/D + A[] + SFA[] (SFA moved in front of B),
    // which no role touches before DONE; every row push completes (`tma_store_wait<0>`) before its rank signals DONE
    constexpr uint32_t SMEM_SEND_BUFFER_RESERVED_SIZE = kAliasSendBuffer ? 0u : SMEM_SEND_BUFFER_SIZE;
    DG_STATIC_ASSERT(!kAliasSendBuffer || kPushDispatch, "Send buffer aliasing needs push dispatch");
    DG_STATIC_ASSERT(!kAliasSendBuffer ||
                     SMEM_CD_SIZE + kNumStages * (SMEM_A_SIZE_PER_STAGE + SMEM_SFA_SIZE_PER_STAGE) >= SMEM_SEND_BUFFER_SIZE,
                     "Aliased send buffers do not fit into C/D + A + SFA");
    DG_STATIC_ASSERT(!kAliasSendBuffer || (kNumStages * SMEM_SFA_SIZE_PER_STAGE) % kSharedMemoryAlignment == 0,
                     "B must stay 1024-byte aligned behind SFA");
    constexpr uint32_t SMEM_BEFORE_BARRIER_SIZE =
        SMEM_EXPERT_COUNT_SIZE + SMEM_SEND_BUFFER_RESERVED_SIZE + SMEM_CD_SIZE + kNumStages * (SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE);
    // NOTES: 64B-swizzled tiles only need 512B alignment (8 rows x 64B atoms)
    DG_STATIC_ASSERT(SMEM_CD_SIZE % kSharedMemoryAlignment == 0 and
                     SMEM_A_SIZE_PER_STAGE % 512 == 0 and
                     SMEM_B_SIZE_PER_STAGE % 512 == 0,
                     "Shared memory of CD must be aligned to 1024 bytes, A/B to 512 bytes");

    // Tensor memory size
    constexpr uint32_t kAccumColsPerStage = kHalfN ? UMMA_N / 2 : UMMA_N;  // 2x2 data path: half the columns, both lane halves
    constexpr uint32_t kNumAccumTmemCols = kAccumColsPerStage * kNumEpilogueStages;
    // NOTES: one SF word plane (4 bytes per row) takes `SF_BLOCK / 32` columns; NVFP4 needs 2 planes per BLOCK_K
    constexpr uint32_t kNumSFATmemColsPerPlane = SF_BLOCK_M / 32;
    constexpr uint32_t kNumSFBTmemColsPerPlane = SF_BLOCK_N / 32;
    constexpr uint32_t kNumSFATmemCols = kNumSFATmemColsPerPlane * kNumSFWordsPerBlockK;
    constexpr uint32_t kNumSFBTmemCols = kNumSFBTmemColsPerPlane * kNumSFWordsPerBlockK;
    constexpr uint32_t kNumTmemCols = utils::get_num_aligned_tmem_cols<kNumAccumTmemCols + kNumSFATmemCols + kNumSFBTmemCols>();
    constexpr uint32_t kTmemStartColOfSFA = kNumAccumTmemCols;
    constexpr uint32_t kTmemStartColOfSFB = kNumAccumTmemCols + kNumSFATmemCols;
    DG_STATIC_ASSERT(32 <= kNumTmemCols and kNumTmemCols <= 512, "Invalid tensor memory columns");

    // Assign shared memory for dispatch warps
    const auto smem_expert_count = reinterpret_cast<uint32_t*>(smem_buffer);
    const auto smem_send_buffers = layout::Buffer(
        fp8_token_layout, kNumDispatchWarps, 1,
        math::advance_ptr(smem_buffer, SMEM_EXPERT_COUNT_SIZE));  // == `smem_gemm_base` with `kAliasSendBuffer`

    // GEMM shared memory: C/D, A, B
    // NOTES: GEMM shared memory starts after the dispatch region, aligned to 1024 bytes
    auto smem_gemm_base = math::advance_ptr(
        smem_buffer, SMEM_EXPERT_COUNT_SIZE + SMEM_SEND_BUFFER_RESERVED_SIZE
    );

    // D/A/B shared memory
    auto smem_cd = utils::PatternVisitor([=](const uint32_t& i) {
        return math::advance_ptr<uint8_t>(smem_gemm_base, i * SMEM_CD_L1_SIZE_PER_STAGE);
    });
    auto smem_cd_l2 = smem_cd[0];
    auto smem_a = utils::PatternVisitor([=](const uint32_t& i) {
        return math::advance_ptr<smem_ab_t>(smem_gemm_base, SMEM_CD_SIZE + i * SMEM_A_SIZE_PER_STAGE);
    });
    auto smem_b = utils::PatternVisitor([=](const uint32_t& i) {
        return math::advance_ptr<smem_ab_t>(smem_gemm_base, SMEM_CD_SIZE + kNumStages * SMEM_A_SIZE_PER_STAGE +
                                            (kAliasSendBuffer ? kNumStages * SMEM_SFA_SIZE_PER_STAGE : 0u) + i * SMEM_B_SIZE_PER_STAGE);
    });

    // SF shared memory: SFA and SFB per pipeline stage
    auto sf_start_ptr = math::advance_ptr<uint8_t>(smem_gemm_base,
        SMEM_CD_SIZE + kNumStages * (SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE));
    // NOTES: with `kAliasSendBuffer` the order is C/D, A[], SFA[], B[], SFB[] (`sf_start_ptr` is then where SFB[] starts)
    auto smem_sfa = utils::PatternVisitor([=](const uint32_t& i) {
        if constexpr (kAliasSendBuffer)
            return reinterpret_cast<uint32_t*>(math::advance_ptr<uint8_t>(smem_gemm_base,
                SMEM_CD_SIZE + kNumStages * SMEM_A_SIZE_PER_STAGE + i * SMEM_SFA_SIZE_PER_STAGE));
        return reinterpret_cast<uint32_t*>(sf_start_ptr + i * SMEM_SFA_SIZE_PER_STAGE);
    });
    auto smem_sfb = utils::PatternVisitor([=](const uint32_t& i) {
        return reinterpret_cast<uint32_t*>(sf_start_ptr + kNumStages * SMEM_SFA_SIZE_PER_STAGE + i * SMEM_SFB_SIZE_PER_STAGE);
    });

    // Epilogue amax reduction shared memory
    auto smem_amax_reduction = reinterpret_cast<float2*>(smem_sfb[kNumStages]);

    // Barriers and tensor memory pointer
    auto barrier_start_ptr = reinterpret_cast<Barrier*>(smem_amax_reduction + STORE_BLOCK_M * kNumEpilogueWarps / 2);
    auto dispatch_barriers      = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + (i); });
    auto full_barriers          = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + (kNumDispatchWarps + i); });
    auto empty_barriers         = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + (kNumDispatchWarps + kNumStages + i); });
    auto tmem_full_barriers     = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + (kNumDispatchWarps + kNumStages * 2 + i); });
    auto tmem_empty_barriers    = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + (kNumDispatchWarps + kNumStages * 2 + kNumEpilogueStages + i); });
    auto combine_barriers       = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + (kNumDispatchWarps + kNumStages * 2 + kNumEpilogueStages * 2 + i); });
    auto tmem_ptr_in_smem       = reinterpret_cast<uint32_t*>(barrier_start_ptr + kNumDispatchWarps + kNumStages * 2 + kNumEpilogueStages * 2 + kNumEpilogueWarps * 2);

    // A cluster sync is essential for 2CTA tensor memory allocation
    comm::cluster_sync_with_relaxed_arrive();

    // Initialization
    if (warp_idx == 0) {
        // Clean shared memory
        if (cute::elect_one_sync())
            ptx::st_shared_bulk(smem_expert_count, kNumExperts * sizeof(uint32_t));
    } else if (warp_idx == 1) {
        // Init m-barriers for dispatch
        #pragma unroll
        for (uint32_t i = lane_idx; i < kNumDispatchWarps; i += 32)
            dispatch_barriers[i]->init(1);
        cutlass::arch::fence_barrier_init();
    } else if (warp_idx == 2) {
        // Init GEMM barriers
        if (cute::elect_one_sync()) {
            #pragma unroll
            for (uint32_t i = 0; i < kNumStages; ++ i) {
                // Arrive at all CTAs
                full_barriers[i]->init(2 * 2);
                empty_barriers[i]->init(1);
            }
            #pragma unroll
            for (uint32_t i = 0; i < kNumEpilogueStages; ++ i) {
                // Arrive at all CTAs
                tmem_full_barriers[i]->init(1);
                // Arrive only at the leader CTA
                tmem_empty_barriers[i]->init(2 * kNumEpilogueThreads);
            }
            #pragma unroll
            for (uint32_t i = 0; i < kNumEpilogueWarps * 2; ++ i)
                combine_barriers[i]->init(1);
            if constexpr (kUseTaskRing) {
                // Consumers per slot: the two loader warps, the epilogue warps and (leader CTA only) the MMA warp
                for (uint32_t i = 0; i < kNumRingSlots; ++ i) {
                    ring_full(i)->init(1);
                    ring_empty(i)->init(2 + kNumEpilogueWarps + (is_leader_cta ? 1 : 0));
                }
            }
        }
        cutlass::arch::fence_barrier_init();
    } else if (warp_idx == 3) {
        // Allocate tensor memory
        Allocator().allocate(kNumTmemCols, tmem_ptr_in_smem);
    }
    // NOTES: Using `.relaxed` is allowed here since `fence_barrier_init` is `.release.cluster`,
    // and `barrier.cluster.wait.aligned` is by default `.acquire`
    comm::cluster_sync_with_relaxed_arrive();

    // Task scheduler
    auto scheduler = sched::MegaMoEScheduler<
        BLOCK_M, BLOCK_N, BLOCK_K,
        L1_SHAPE_N, L1_SHAPE_K,
        L2_SHAPE_N, L2_SHAPE_K,
        kNumExpertsPerRank,
        kNumExpertsPerWave,
        kNumSMs, kNumRanks, 2, BLOCK_M, kBlockKL2>(workspace);

    // ---------------------------------------------------------------------
    // Counter-based synchronisation (ported from the SM90 fused kernel, see its `kPushDispatch` notes).
    // Push dispatch: the SOURCE rank takes a remote `atom.sys` ticket per routed row on the destination's
    // per-expert recv-count word and writes the packed FP4 row + SF words + top-k weight + source metadata
    // straight into the destination's pool at a FIXED stride of `kPushBlocksPerExpert` blocks per local
    // expert. NVLink barrier #1 (and the count broadcast / TMA pull loop) is replaced by per-rank DONE counts:
    // the last CTA of a rank red.release.sys-adds 1 to every rank's DONE count; waiters need
    // `kNumRanks * (epoch + 1)`. With `kNoCleanBarrier` the strided pool and the recv-count sums are
    // double-buffered by launch parity and barrier #3 (after the workspace cleanup) is dropped.
    // ---------------------------------------------------------------------
    constexpr uint32_t kNumL2BlockNsLocal = L2_SHAPE_N / BLOCK_N;
    constexpr uint32_t kNumPoolParitySlots = kNoCleanBarrier ? 2u : 1u;
    constexpr uint32_t kNumPoolBlocksTotal = kNumMaxPoolTokens / BLOCK_M;
    constexpr uint32_t kPushBlocksPerExpert = kPushDispatch ?
        kNumPoolBlocksTotal / (kNumExpertsPerRank * kNumPoolParitySlots) : 0u;
    DG_STATIC_ASSERT(!kPushDispatch || kPushBlocksPerExpert > 0, "Push dispatch: empty pool stride");
    DG_STATIC_ASSERT(!kNoCleanBarrier || kPushDispatch, "Rotated pool requires push dispatch");
    DG_STATIC_ASSERT(!kPushDispatch || kNumExpertsPerRank <= kNumSMs, "Push dispatch: one SM per local expert publishes the arrival counts");
    DG_STATIC_ASSERT(!kPushDispatch || kNumRanks <= 32, "Too many ranks for one signalling warp");
    const auto read_launch_epoch = [&]() {
        return kPushDispatch ? ptx::ld_volatile(workspace.get_push_epoch_ptr()) : 0u;
    };
    const auto epoch_pool_parity = [&](const uint32_t& epoch) {
        return kNoCleanBarrier ? (epoch & 1u) : 0u;
    };
    const auto epoch_done_target = [&](const uint32_t& epoch) {
        return static_cast<int>(kNumRanks * (epoch + 1u));
    };
    const auto strided_pool_block_p = [&](const uint32_t& parity, const uint32_t& local_expert_idx, const uint32_t& m_block_idx) {
        return (parity * kNumExpertsPerRank + local_expert_idx) * kPushBlocksPerExpert + m_block_idx;
    };
    const auto recv_count_sum_ptr_p = [&](const uint32_t& parity, const uint32_t& local_expert_idx) {
        return kNoCleanBarrier ?
            workspace.get_expert_recv_count_sum_ptr(local_expert_idx, parity) :
            workspace.get_expert_recv_count_sum_ptr(local_expert_idx);
    };
    // Task roles (loaders / MMA / epilogue): read the epoch once at the role start, before any barrier of
    // this launch (SM0 bumps it in the cleanup, after every reader), then map dense task blocks onto the pool
    uint32_t task_pool_parity = 0u, task_epoch = 0u;
    // `peek_counts`: the weight loader streams weights as soon as an expert's live count is nonzero (before DONE)
    const auto enter_task_role = [&](const bool& peek_counts = false) {
        if constexpr (kPushDispatch) {
            const uint32_t epoch = read_launch_epoch();
            task_epoch = epoch;
            task_pool_parity = epoch_pool_parity(epoch);
            scheduler.set_push_mode(workspace.get_push_done_count_ptr(), epoch_done_target(epoch), task_pool_parity);
            if (not peek_counts)
                scheduler.set_smem_counts(smem_done_bcast, smem_done_bcast + 64, 1u);
            if constexpr (kStaticSlots)
                scheduler.set_static_slots(peek_counts);
        }
    };
    DG_STATIC_ASSERT(!kStaticSlots || kPushDispatch, "Static slots require push dispatch");
    // Deterministic slots (tiny M): with at most `BLOCK_M / kNumRanks` tokens per rank, the row of a routed token inside its
    // expert's single block is `src_rank * kRowsPerSrcRank + token`, so no remote ticket round trip is needed: the source writes
    // the row directly, stores the expert's count word (= BLOCK_M, idempotent) and `red.or`s the row's valid bit into the top 16
    // bits of the block's L2 arrival mask (fire-and-forget); the L2 epilogue skips the hole rows.
    DG_STATIC_ASSERT(!kDeterministicSlots || (kStaticSlots and BLOCK_M % kNumRanks == 0 and BLOCK_M <= 16),
                     "Deterministic slots need static slots and BLOCK_M = ranks x rows (<= 16 rows: valid bits 48..63)");
    constexpr uint32_t kRowsPerSrcRank = kDeterministicSlots ? BLOCK_M / kNumRanks : 0u;
    constexpr uint32_t kRowValidShift = 48;
    const auto pool_block_of = [&](const uint32_t& local_expert_idx, const uint32_t& m_block_idx) {
        return kPushDispatch ? strided_pool_block_p(task_pool_parity, local_expert_idx, m_block_idx)
                             : scheduler.get_current_pool_block_offset() + m_block_idx;
    };

    // A role's task loop: the scheduler itself, or the task ring
    const auto for_each_task = [&](auto&& func) {
        if constexpr (kUseTaskRing) {
            scheduler.fetch_expert_recv_count();
            for (uint32_t it = 0; ; ++ it) {
                const uint32_t slot = it % kNumRingSlots;
                ring_full(slot)->wait((it / kNumRingSlots) & 1);
                const uint32_t* w = smem_task_ring + slot * 8;
                const uint32_t task_phase = w[0], e = w[1], nk = w[2], m = w[3], n = w[4], nt = w[5], pbo = w[6];
                __syncwarp();
                if (lane_idx == 0)
                    ring_empty(slot)->arrive();
                if (task_phase == 0)
                    break;
                scheduler.current_local_expert_idx = e, scheduler.current_num_tokens = nt;
                scheduler.m_block_idx = m, scheduler.n_block_idx = n, scheduler.current_pool_block_offset = pbo;
                func(static_cast<sched::BlockPhase>(task_phase), e, nk, m, n);
            }
        } else {
            scheduler.for_each_block(func);
        }
    };

    // MMA pipeline and TMA phases
    uint32_t stage_idx = 0, phase = 0;
    auto advance_pipeline = [&](uint32_t& k_block_idx) {
        ++ k_block_idx;

        // Flip phases only if reach the next first stage
        stage_idx = stage_idx == kNumStages - 1 ? 0 : stage_idx + 1;
        phase ^= stage_idx == 0;
    };

    // Intra-SM Barrier indices
    constexpr uint32_t kDispatchBarrierIdx = 0;
    constexpr uint32_t kDispatchWithEpilogueBarrierIdx = 1;
    constexpr uint32_t kEpilogueFullBarrierIdx = 2;
    constexpr uint32_t kEpilogueWGBarrierStartIdx = 3;

    // NVLink barrier tags
    constexpr uint32_t kBeforeDispatchPullBarrierTag = 1;
    constexpr uint32_t kBeforeCombineReduceBarrierTag = 2;
    constexpr uint32_t kAfterWorkspaceCleanBarrierTag = 3;

    // Adjust registers
    constexpr uint32_t kNumDispatchRegisters = 48;
    constexpr uint32_t kNumNonEpilogueRegisters = 40;
    constexpr uint32_t kNumEpilogueRegisters = 208;
    DG_STATIC_ASSERT(kNumDispatchRegisters * kNumDispatchThreads +
                     kNumNonEpilogueRegisters * kNumNonEpilogueThreads +
                     kNumEpilogueRegisters * kNumEpilogueThreads <= 64512,
                     "Too many registers");

    // Grid sync index assignments (dispatch and epilogue use separate counters to avoid conflicts)
    constexpr uint32_t kDispatchGridSyncIndex = 0;
    constexpr uint32_t kEpilogueGridSyncIndex = 1;

    // Different warp roles
    if (warp_idx < kNumDispatchWarps) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumDispatchRegisters>();

        // Dispatch warps
        DG_STATIC_ASSERT(kNumTopk <= 32, "Invalid number of topk");
        uint32_t dispatch_epoch = 0u, dispatch_parity = 0u;
        if constexpr (kPushDispatch) {
            dispatch_epoch = read_launch_epoch();
            dispatch_parity = epoch_pool_parity(dispatch_epoch);

            // ---- Push: rows (token, top-k slot) are assigned to the global dispatch warps in contiguous chunks
            // of ceil(rows / warps) (<= 32 per ticket batch). Every lane takes the remote ticket of one row of
            // the batch at once (the NVLink round trips overlap), then the warp streams the batch's rows.
            {
                constexpr uint32_t kNumGlobalWarps = kNumSMs * kNumDispatchWarps;
                constexpr uint32_t kNumSFUint32 = kHidden / (kSFVecSize * 4);
                const uint32_t global_warp_idx = sm_idx * kNumDispatchWarps + warp_idx;
                const uint32_t num_rows = num_tokens * kNumTopk;
                const uint32_t rows_per_warp = (num_rows + kNumGlobalWarps - 1) / kNumGlobalWarps;
                const uint32_t row_begin = global_warp_idx * rows_per_warp;
                const uint32_t row_end = cute::min(row_begin + rows_per_warp, num_rows);
                const auto row_buffer = smem_send_buffers.get_rank_buffer(warp_idx).get_data_buffer(0);
                const auto row_mbarrier = dispatch_barriers[warp_idx];
                uint32_t row_mbarrier_phase = 0;
                const auto input_topk_idx = input_topk_idx_buffer.get_base_ptr<int64_t>();
                const auto recv_count_sum_base = recv_count_sum_ptr_p(dispatch_parity, 0);
                // Fast push: the smem row holds `loaded_token` across rows / batches, so a run of rows of one token
                // (consecutive top-k slots) loads the token once; SF words and the top-k weight are loaded before the
                // token-load wait (overlapped), and a row store is only waited on (smem reads) before the next reload
                uint32_t loaded_token = 0xffffffffu;
                bool load_pending = false;
                const auto issue_token_load = [&](const uint32_t& token_idx) {
                    if (cute::elect_one_sync()) {
                        ptx::tma_store_wait<0>();
                        ptx::tma_load_1d(row_buffer.get_base_ptr(),
                                         input_token_buffer.get_data_buffer(token_idx).get_base_ptr(),
                                         row_mbarrier, fp8_token_layout.get_num_bytes());
                        ptx::mbarrier_arrive_and_set_tx(row_mbarrier, fp8_token_layout.get_num_bytes());
                    }
                    __syncwarp();
                    loaded_token = token_idx, load_pending = true;
                };
                #pragma unroll 1
                for (uint32_t batch_begin = row_begin; batch_begin < row_end; batch_begin += 32) {
                    const uint32_t batch_size = cute::min(row_end - batch_begin, 32u);
                    const uint32_t r = batch_begin + lane_idx;
                    int expert_idx = -1;
                    float lane_weight = 0.0f;
                    if (lane_idx < batch_size) {
                        expert_idx = static_cast<int>(__ldg(input_topk_idx + r));
                        lane_weight = __ldg(input_topk_weights_buffer.get_base_ptr<float>() + r);
                    }
                    const uint32_t valid_mask = __ballot_sync(0xffffffff, expert_idx >= 0);
                    if (valid_mask != 0) {
                        const uint32_t first_token = (batch_begin + __ffs(valid_mask) - 1) / kNumTopk;
                        if (first_token != loaded_token)
                            issue_token_load(first_token);
                    }
                    uint32_t lane_row_idx = 0;
                    if (expert_idx >= 0) {
                        const uint32_t dr = static_cast<uint32_t>(expert_idx) / kNumExpertsPerRank;
                        const uint32_t de = static_cast<uint32_t>(expert_idx) % kNumExpertsPerRank;
                        if constexpr (kDeterministicSlots) {
                            lane_row_idx = sym_buffer.rank_idx * kRowsPerSrcRank + r / kNumTopk;
                            *sym_buffer.map(recv_count_sum_base + de, dr) = static_cast<uint64_t>(BLOCK_M);
                            ptx::red_or_rel_sys(
                                sym_buffer.map(workspace.get_l2_arrival_mask_ptr(strided_pool_block_p(dispatch_parity, de, 0)), dr),
                                1ull << (kRowValidShift + lane_row_idx));
                        } else {
                            lane_row_idx = static_cast<uint32_t>(ptx::atomic_add_sys(
                                sym_buffer.map(recv_count_sum_base + de, dr), 1ull));
                        }
                    }
                    #pragma unroll 1
                    for (uint32_t mask = valid_mask; mask != 0; mask &= mask - 1) {
                        const uint32_t src_lane = __ffs(mask) - 1;
                        const uint32_t row_r = batch_begin + src_lane;
                        const uint32_t e = __shfl_sync(0xffffffff, static_cast<uint32_t>(expert_idx), src_lane);
                        const uint32_t row_idx = __shfl_sync(0xffffffff, lane_row_idx, src_lane);
                        const float row_weight = __shfl_sync(0xffffffff, lane_weight, src_lane);
                        const uint32_t dr = e / kNumExpertsPerRank, de = e % kNumExpertsPerRank;
                        const uint32_t src_token_idx = row_r / kNumTopk, src_topk_idx = row_r % kNumTopk;
                        DG_TRAP_ONLY_DEVICE_ASSERT(row_idx < kPushBlocksPerExpert * BLOCK_M);
                        const uint32_t expert_block_base = strided_pool_block_p(dispatch_parity, de, 0);
                        const uint32_t pool_token_idx = expert_block_base * BLOCK_M + row_idx;

                        if (src_token_idx != loaded_token)
                            issue_token_load(src_token_idx);

                        // SF words: loaded into registers before the token-load wait
                        constexpr uint32_t kNumSFRounds = math::constexpr_ceil_div(kNumSFUint32, 32u);
                        const auto src_sf = input_sf_buffer.get_data_buffer(src_token_idx).get_base_ptr<uint32_t>();
                        uint32_t sf_words[kNumSFRounds];
                        #pragma unroll
                        for (uint32_t i = 0; i < kNumSFRounds; ++ i) {
                            const uint32_t j = i * 32 + lane_idx;
                            sf_words[i] = j < kNumSFUint32 ? __ldg(src_sf + j) : 0u;
                        }

                        // Token: smem -> destination pool (completion of the smem reads is waited on before a reload)
                        if (cute::elect_one_sync()) {
                            if (load_pending)
                                ptx::mbarrier_wait_and_flip_phase(row_mbarrier, row_mbarrier_phase);
                            ptx::tma_store_1d(sym_buffer.map(l1_token_buffer.get_data_buffer(pool_token_idx).get_base_ptr(), dr),
                                              row_buffer.get_base_ptr(), fp8_token_layout.get_num_bytes());
                            cute::tma_store_arrive();
                        }
                        __syncwarp();
                        load_pending = false;

                        // SF words into the destination's UTCCP-transposed MN-major SF pool
                        const auto dst_sf = sym_buffer.map(l1_sf_buffer.get_base_ptr<uint32_t>(), dr);
                        const uint32_t sf_pool_token_idx = expert_block_base * SF_BLOCK_M +
                            (kHalfN ? (row_idx % 8) * 4 + (row_idx / 8) * 2 : transform_sf_token_idx(row_idx));
                        #pragma unroll
                        for (uint32_t i = 0; i < kNumSFRounds; ++ i) {
                            const uint32_t j = i * 32 + lane_idx;
                            if (j < kNumSFUint32) {
                                const uint32_t v = sf_words[i];
                                dst_sf[j * kNumPaddedSFPoolTokens + sf_pool_token_idx] = v;
                                if constexpr (kHalfN)
                                    dst_sf[j * kNumPaddedSFPoolTokens + sf_pool_token_idx + 1] = v;  // replica for the other subpartition
                            }
                        }

                        // Top-k weight and source metadata (for the combine write-back)
                        if (lane_idx == 0) {
                            *sym_buffer.map(l1_topk_weights_buffer.get_data_buffer(pool_token_idx).get_base_ptr<float>(), dr) =
                                row_weight;
                            *sym_buffer.map(workspace.get_token_src_metadata_ptr(pool_token_idx), dr) =
                                {sym_buffer.rank_idx, src_token_idx, src_topk_idx};
                        }
                        __syncwarp();
                    }
                }
                // Drain: every row store has read its smem before this warp signals its rows
                if (load_pending and cute::elect_one_sync())
                    ptx::mbarrier_wait_and_flip_phase(row_mbarrier, row_mbarrier_phase);
                if (cute::elect_one_sync())
                    ptx::tma_store_wait<0>();
                __syncwarp();
            }
            if (thread_idx == 0) stamp_max(9);

            // Row-count arrival: every warp that owned rows adds its row count (acq_rel, after its own pushes);
            // the warp that completes `num_rows` signals DONE to every rank (one warp-wide sys-scope release).
            // Only the few warps that pushed touch the counter (a CTA-count ticket serialised all 148 CTAs, ~4.5 us).
            // A rank without tokens has no rows: SM 0 warp 0 signals directly.
            {
                constexpr uint32_t kNumGlobalWarps = kNumSMs * kNumDispatchWarps;
                const uint32_t global_warp_idx = sm_idx * kNumDispatchWarps + warp_idx;
                const uint32_t num_rows = num_tokens * kNumTopk;
                const uint32_t rows_per_warp = (num_rows + kNumGlobalWarps - 1) / kNumGlobalWarps;
                const uint32_t row_begin = cute::min(global_warp_idx * rows_per_warp, num_rows);
                const uint32_t rows_this_warp = cute::min(row_begin + rows_per_warp, num_rows) - row_begin;
                bool signal = false;
                if (num_rows == 0) {
                    signal = sm_idx == 0 and warp_idx == 0;
                } else if (rows_this_warp > 0) {
                    uint32_t arrived = 0;
                    if (lane_idx == 0)
                        arrived = ptx::atomic_add_acq_rel(workspace.get_push_cta_arrival_ptr(), rows_this_warp);
                    arrived = __shfl_sync(0xffffffff, arrived, 0);
                    signal = arrived + rows_this_warp == num_rows;
                }
                if (signal) {
                    if (lane_idx == 0)
                        *workspace.get_push_cta_arrival_ptr() = 0;
                    if (lane_idx < kNumRanks)
                        ptx::red_add_rel_sys(sym_buffer.map(workspace.get_push_done_count_ptr(), lane_idx), 1);
                }
                __syncwarp();
            }
            if (thread_idx == 0) stamp_max(10);

            // Let the epilogue warps go (they wait on published arrival counts anyway)
            ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

            // SM e publishes expert e's L1 arrival counts once every rank's rows are in the local pool
            // (DONE acquired), one block per lane, with release.gpu: the loaders' acquire then covers the rows
            if (warp_idx == 0) {
                const int push_done_target = epoch_done_target(dispatch_epoch);
                if (lane_idx == 0) {
                    while (ptx::ld_acq_sys(workspace.get_push_done_count_ptr()) - push_done_target < 0);
                    stamp_max(1);
                }
                __syncwarp();
                // Broadcast DONE + the final local counts to this CTA's task roles through shared memory (one global
                // poller per CTA instead of one per role warp; the roles then need no global loads to start)
                for (uint32_t e = lane_idx; e < kNumExpertsPerRank; e += 32)
                    smem_done_bcast[e] = static_cast<uint32_t>(ptx::ld_volatile(recv_count_sum_ptr_p(dispatch_parity, e)));
                __syncwarp();
                __threadfence_block();
                if (lane_idx == 0)
                    *reinterpret_cast<volatile uint32_t*>(smem_done_bcast + 64) = 1u;
            }
            if (warp_idx == 0 and sm_idx < kNumExpertsPerRank) {
                const uint32_t num_recv_tokens = smem_done_bcast[sm_idx];
                const uint32_t num_blocks = math::ceil_div(num_recv_tokens, BLOCK_M);
                for (uint32_t b = lane_idx; b < num_blocks; b += 32)
                    ptx::red_add_rel(workspace.get_l1_arrival_count_ptr(strided_pool_block_p(dispatch_parity, sm_idx, b)),
                                     cute::min(num_recv_tokens - b * BLOCK_M, BLOCK_M));
                __syncwarp();
                if (lane_idx == 0) stamp_max(2);
            }
        } else {
        constexpr uint32_t kNumActivateLanes = kNumTokensPerWarp * kNumTopk;
        const auto read_topk_idx = [&](const auto& process) {
            // TODO: figure out better unrolling
            // Now, `unroll` is better than `unroll 8`
            #pragma unroll
            for (uint32_t i = (sm_idx * kNumDispatchWarps + warp_idx) * kNumTokensPerWarp;
                 i < num_tokens;
                 i += kNumSMs * kNumDispatchWarps * kNumTokensPerWarp) {
                // Allocate slots for each token-topk
                int expert_idx = -1;
                if (i + (lane_idx / kNumTopk) < num_tokens and lane_idx < kNumActivateLanes) {
                    expert_idx = static_cast<int>(
                        __ldg(input_topk_idx_buffer.get_base_ptr<int64_t>() + i * kNumTopk + lane_idx));
                    if (expert_idx >= 0)
                        process(i * kNumTopk + lane_idx, expert_idx);
                }
                __syncwarp();
            }
        };

        // Count experts' tokens
        read_topk_idx([&](const uint32_t& token_topk_idx, const int& expert_idx) {
           atomicAdd_block(smem_expert_count + expert_idx, 1);
        });
        ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);
        if (thread_idx == 0) stamp_max(8);

        // Get SM offset (~6.5 us)
        #pragma unroll
        for (uint32_t i = thread_idx; i < kNumExperts; i += kNumDispatchThreads) {
            const uint64_t send_value = (1ull << 32) | static_cast<uint64_t>(smem_expert_count[i]);
            smem_expert_count[i] = static_cast<uint32_t>(
                ptx::atomic_add(workspace.get_expert_send_count_ptr(i), send_value));
        }
        ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

        // Write source indices (~2 us with 512 tokens)
        read_topk_idx([&](const uint32_t& token_topk_idx, const int& expert_idx) {
            const auto dst_rank_idx = expert_idx / kNumExpertsPerRank;
            const auto dst_slot_idx = atomicAdd_block(smem_expert_count + expert_idx, 1);
            const auto dst_ptr = workspace.get_src_token_topk_idx_ptr(
                expert_idx % kNumExpertsPerRank, sym_buffer.rank_idx, dst_slot_idx);
            *sym_buffer.map(dst_ptr, dst_rank_idx) = token_topk_idx;
        });

        // Grid sync
        comm::grid_sync<kNumSMs, kDispatchGridSyncIndex>(
            workspace, sm_idx, thread_idx,
            [=]() { ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); }
        );

        // Write expert count
        if (sm_idx == 0) {
            #pragma unroll
            for (uint32_t i = thread_idx; i < kNumExperts; i += kNumDispatchThreads) {
                const auto dst_rank_idx = i / kNumExpertsPerRank;
                const auto dst_local_expert_idx = i % kNumExpertsPerRank;
                const auto expert_status = *workspace.get_expert_send_count_ptr(i);
                *sym_buffer.map(
                    workspace.get_expert_recv_count_ptr(sym_buffer.rank_idx, dst_local_expert_idx),
                    dst_rank_idx) = expert_status & 0xffffffff;
                ptx::atomic_add_sys(
                    sym_buffer.map(workspace.get_expert_recv_count_sum_ptr(dst_local_expert_idx), dst_rank_idx),
                    expert_status);
            }
        }
        ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

        // Barrier before pulling
        comm::nvlink_barrier<kNumRanks, kNumSMs, kNumDispatchThreads,
                             kDispatchGridSyncIndex, kBeforeDispatchPullBarrierTag>(
            workspace, sym_buffer, sm_idx, thread_idx,
            [=]() { ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); },
            /* After the grid sync above, there is no more writes by other SMs (except 0) */ false,
            /* After the NVLink barrier, there is a grid sync */ true
        );
        if (thread_idx == 0) stamp_max(1);

        // Ensure the epilogue barrier cannot run with the pull barrier
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

        // Pull token data and SF from remote ranks into local L1 buffer
        uint32_t pull_mbarrier_phase = 0;
        const auto pull_buffer = smem_send_buffers.get_rank_buffer(warp_idx).get_data_buffer(0);
        const auto pull_mbarrier = dispatch_barriers[warp_idx];

        // Cache expert token counts in registers (same pattern as scheduler)
        scheduler.fetch_expert_recv_count();

        // Per-rank counts for current expert (re-loaded when expert changes)
        constexpr uint32_t kNumRanksPerLane = math::constexpr_ceil_div(kNumRanks, 32u);
        int current_expert_idx = -1;
        uint32_t stored_rank_count[kNumRanksPerLane] = {};
        uint32_t expert_start_idx = 0, expert_end_idx = 0;
        uint32_t expert_pool_block_offset = 0;

        constexpr uint32_t kNumGlobalWarps = kNumSMs * kNumDispatchWarps;
        for (uint32_t token_idx = sm_idx * kNumDispatchWarps + warp_idx; ; token_idx += kNumGlobalWarps) {
            // Advance expert until within the range
            int old_expert_idx = current_expert_idx;
            while (token_idx >= expert_end_idx) {
                if (++ current_expert_idx >= kNumExpertsPerRank)
                    break;

                // Update pool block offset for the new expert
                expert_pool_block_offset += math::ceil_div(expert_end_idx - expert_start_idx, BLOCK_M);

                // Move start and end to the next expert
                expert_start_idx = expert_end_idx;
                expert_end_idx += scheduler.get_num_tokens(current_expert_idx);
            }

            // Finish all tokens
            if (current_expert_idx >= kNumExpertsPerRank)
                break;

            // Load per-rank counts when expert changes
            if (old_expert_idx != current_expert_idx) {
                old_expert_idx = current_expert_idx;
                #pragma unroll
                for (uint32_t i = 0; i < kNumRanksPerLane; ++ i) {
                    const uint32_t j = i * 32 + lane_idx;
                    // TODO: this is not coalesced
                    stored_rank_count[i] = j < kNumRanks ?
                        static_cast<uint32_t>(*workspace.get_expert_recv_count_ptr(j, current_expert_idx)) : 0;
                }
            }

            // Round-robin rank selection via iterative min-peeling
            uint32_t current_rank_in_expert_idx;
            uint32_t remaining[kNumRanksPerLane];
            #pragma unroll
            for (uint32_t i = 0; i < kNumRanksPerLane; ++ i)
                remaining[i] = stored_rank_count[i];
            uint32_t offset = 0;
            uint32_t token_idx_in_expert = token_idx - expert_start_idx;
            uint32_t slot_idx = token_idx_in_expert;
            uint32_t token_idx_in_rank;
            while (true) {
                // Compute active count and min across all ranks
                // NOTES: reduce within each lane first, then warp-reduce once
                uint32_t num_actives_in_lane = 0;
                uint32_t min_in_lane = 0xffffffff;
                #pragma unroll
                for (uint32_t i = 0; i < kNumRanksPerLane; ++ i) {
                    num_actives_in_lane += remaining[i] > 0;
                    if (remaining[i] > 0)
                        min_in_lane = cute::min(min_in_lane, remaining[i]);
                }
                const uint32_t num_active_ranks = __reduce_add_sync(0xffffffff, num_actives_in_lane);
                const uint32_t length = __reduce_min_sync(0xffffffff, min_in_lane);

                // Hit in the current round
                const uint32_t num_round_tokens = length * num_active_ranks;
                if (slot_idx < num_round_tokens) {
                    const uint32_t slot_idx_in_round = slot_idx % num_active_ranks;
                    uint32_t num_seen_ranks = 0;
                    current_rank_in_expert_idx = 0;
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumRanksPerLane; ++ i) {
                        const uint32_t mask = __ballot_sync(0xffffffff, remaining[i] > 0);
                        const uint32_t num_active_lanes = __popc(mask);
                        if (slot_idx_in_round >= num_seen_ranks and slot_idx_in_round < num_seen_ranks + num_active_lanes)
                            current_rank_in_expert_idx = i * 32 + __fns(mask, 0, slot_idx_in_round - num_seen_ranks + 1);
                        num_seen_ranks += num_active_lanes;
                    }
                    token_idx_in_rank = offset + (slot_idx / num_active_ranks);
                    break;
                }

                // Move into the next round
                slot_idx -= num_round_tokens;
                offset += length;
                #pragma unroll
                for (uint32_t i = 0; i < kNumRanksPerLane; ++ i)
                    remaining[i] -= cute::min(remaining[i], length);
            }

            // Read source token-topk index (written by remote dispatch via NVLink)
            const uint32_t src_token_topk_idx = *workspace.get_src_token_topk_idx_ptr(
                current_expert_idx, current_rank_in_expert_idx, token_idx_in_rank);
            const uint32_t src_token_idx = src_token_topk_idx / kNumTopk;
            const uint32_t src_topk_idx = src_token_topk_idx % kNumTopk;

            // TMA load token from remote rank into shared memory
            if (cute::elect_one_sync()) {
                ptx::tma_load_1d(
                    pull_buffer.get_base_ptr(),
                    sym_buffer.map(input_token_buffer.get_data_buffer(src_token_idx).get_base_ptr(),
                                   current_rank_in_expert_idx),
                    pull_mbarrier, fp8_token_layout.get_num_bytes());
            }
            __syncwarp();

            // Load and store SF (overlaps with TMA token load)
            constexpr uint32_t kNumSFUint32 = kHidden / (kSFVecSize * 4);
            DG_STATIC_ASSERT(kNumSFUint32 > 0 and kHidden % (kSFVecSize * 4) == 0, "Invalid SF");
            const auto remote_sf_ptr = sym_buffer.map(
                input_sf_buffer.get_data_buffer(src_token_idx).get_base_ptr<uint32_t>(),
                current_rank_in_expert_idx);
            const auto local_sf_ptr = l1_sf_buffer.get_base_ptr<uint32_t>();
            const auto sf_pool_token_idx = expert_pool_block_offset * SF_BLOCK_M +
                transform_sf_token_idx(token_idx_in_expert);
            #pragma unroll
            for (uint32_t i = 0; i < math::constexpr_ceil_div(kNumSFUint32, 32u); ++ i) {
                const uint32_t j = i * 32 + lane_idx;
                if (j < kNumSFUint32)
                    local_sf_ptr[j * kNumPaddedSFPoolTokens + sf_pool_token_idx] = remote_sf_ptr[j];
            }
            __syncwarp();

            // Store weights and token data
            const uint32_t pool_token_idx = expert_pool_block_offset * BLOCK_M + token_idx_in_expert;
            if (cute::elect_one_sync()) {
                // Load weights
                const auto weight = *sym_buffer.map(
                    input_topk_weights_buffer.get_base_ptr<float>() + src_token_topk_idx,
                    current_rank_in_expert_idx);
                *l1_topk_weights_buffer.get_data_buffer(pool_token_idx).get_base_ptr<float>() = weight;

                // Wait for TMA token load to complete
                ptx::mbarrier_arrive_and_set_tx(pull_mbarrier, fp8_token_layout.get_num_bytes());
                ptx::mbarrier_wait_and_flip_phase(pull_mbarrier, pull_mbarrier_phase);

                // Store token to local L1 buffer via TMA
                ptx::tma_store_1d(
                    l1_token_buffer.get_data_buffer(pool_token_idx).get_base_ptr(),
                    pull_buffer.get_base_ptr(), pull_buffer.get_num_bytes());

                // Write source metadata for combine write-back
                *workspace.get_token_src_metadata_ptr(pool_token_idx) =
                    {current_rank_in_expert_idx, src_token_idx, src_topk_idx};

                // Wait for token TMA store to complete
                cute::tma_store_arrive();
                ptx::tma_store_wait<0>();
                ptx::red_add_rel(
                    workspace.get_l1_arrival_count_ptr(expert_pool_block_offset + token_idx_in_expert / BLOCK_M), 1);
            }
            __syncwarp();
        }

        if (thread_idx == 0) stamp_max(2);
        }  // pull dispatch

        if constexpr (kPushDispatch) {
            // DONE2 signal on behalf of the epilogue (mailbox in shared memory, see the L2 epilogue): warp 0 spins until this
            // CTA finished the rank's last L2 task, or until DONE2 is complete (another CTA of this rank signalled)
            if (warp_idx == 0) {
                const int done2_target = epoch_done_target(dispatch_epoch);
                bool signal = false;
                if (lane_idx == 0) {
                    while (true) {
                        if (*reinterpret_cast<volatile uint32_t*>(smem_done_bcast + 63) != 0u) { signal = true; break; }
                        if (ptx::ld_volatile(workspace.get_l2_done_count_ptr()) - done2_target >= 0) break;
                    }
                }
                signal = __shfl_sync(0xffffffff, signal, 0);
                if (signal) {
                    __threadfence_block();
                    if (lane_idx < kNumRanks)
                        ptx::red_add_rel_sys(sym_buffer.map(workspace.get_l2_done_count_ptr(), lane_idx), 1);
                }
                __syncwarp();
            }
        }

        // Clean workspace for the next usage, and also do cumulative stats
        // NOTES: it is overlapped with combine reduction epilogue
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

        DG_STATIC_ASSERT(kNumSMs > 1, "Invalid SM count");
        if (sm_idx == 0) {
            if constexpr (!kPushDispatch) {
                // SM 0: clear expert send count
                #pragma unroll
                for (uint32_t i = thread_idx; i < kNumExperts; i += kNumDispatchThreads)
                    *workspace.get_expert_send_count_ptr(i) = 0;
            } else {
                // Next launch's DONE target / pool parity
                if (thread_idx == 0)
                    *workspace.get_push_epoch_ptr() = dispatch_epoch + 1u;
            }
        } else {
            // Other SMs: clean blocks
            for (uint32_t i = sm_idx - 1; i < kNumExpertsPerRank; i += kNumSMs - 1) {
                // Read expert token count before clearing
                const auto num_recv_tokens = static_cast<uint32_t>(
                    *recv_count_sum_ptr_p(dispatch_parity, i));
                const auto num_recv_m_blocks = math::ceil_div(num_recv_tokens, BLOCK_M);

                // Compute expert pool block offset
                const uint32_t cleanup_pool_block_offset = kPushDispatch ?
                    strided_pool_block_p(dispatch_parity, i, 0) : scheduler.get_pool_block_offset(i);

                // Wait read count ready
                ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

                // Clean expert token count, and add cumulative results
                DG_STATIC_ASSERT(kNumDispatchWarps >= 2, "Not enough dispatch warps");
                if (warp_idx == 0) {
                    *recv_count_sum_ptr_p(dispatch_parity, i) = 0;
                } else if (warp_idx == 1) {
                    if (cute::elect_one_sync() and cumulative_local_expert_recv_stats != nullptr)
                        ptx::red_add(cumulative_local_expert_recv_stats + i, static_cast<int>(num_recv_tokens));
                    __syncwarp();
                }

                // Clean per-rank token count (pull protocol only)
                if constexpr (!kPushDispatch) {
                    for (uint32_t j = thread_idx; j < kNumRanks; j += kNumDispatchThreads)
                        *workspace.get_expert_recv_count_ptr(j, i) = 0;
                }
                __syncwarp();

                // Clean L1 and L2 arrival stuffs
                for (uint32_t j = thread_idx; j < num_recv_m_blocks; j += kNumDispatchThreads) {
                    *workspace.get_l1_arrival_count_ptr(cleanup_pool_block_offset + j) = 0;
                    *workspace.get_l2_arrival_mask_ptr(cleanup_pool_block_offset + j) = 0;
                }
                __syncwarp();
            }
        }

        // Wait for all ranks to finish cleaning (dropped with the parity-rotated pool: a rank can only push the
        // rows of launch N+2 into this parity slot after every rank signalled DONE for N+1, i.e. after every rank
        // completed launch N including this cleanup)
        if constexpr (!kNoCleanBarrier) {
            comm::nvlink_barrier<kNumRanks, kNumSMs, kNumDispatchThreads,
                                 kDispatchGridSyncIndex, kAfterWorkspaceCleanBarrierTag>(
                workspace, sym_buffer, sm_idx, thread_idx,
                [=]() { ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); },
                /* Before the NVLink barrier, there is a grid sync */ true,
                /* At the end of kernel does not need to sync */ false
            );
        }
        if (thread_idx == 0) stamp_max(12);
    } else if (warp_idx == kNumDispatchWarps) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        // GEMM TMA load warp for tokens with SFA
        enter_task_role();
        for_each_task([&](const sched::BlockPhase& block_phase,
                                     const uint32_t& local_expert_idx,
                                     const uint32_t& num_k_blocks,
                                     const uint32_t& m_block_idx, const uint32_t& n_block_idx) {
            const auto tensor_map_a_ptr = block_phase == sched::BlockPhase::Linear2
                ? &tensor_map_l2_acts : &tensor_map_l1_acts;
            const auto tensor_map_sfa_ptr = block_phase == sched::BlockPhase::Linear2
                ? &tensor_map_l2_acts_sf : &tensor_map_l1_acts_sf;

            const auto shape_k = block_phase == sched::BlockPhase::Linear2 ? L2_SHAPE_K : L1_SHAPE_K;
            const auto shape_sfa_k = math::ceil_div(shape_k, kGranK * 4u);
            const bool is_l2 = block_phase == sched::BlockPhase::Linear2;
            const uint32_t block_k_phase = is_l2 ? kBlockKL2 : BLOCK_K;
            const uint32_t sf_words_phase = is_l2 ? kNumSFWordsPerBlockKL2 : kNumSFWordsPerBlockK;

            // Compute pool block offset for this expert
            const uint32_t pool_block_idx = pool_block_of(local_expert_idx, m_block_idx);

            // Wait the entire token arrival for linear 1
            const auto spin_t0 = stamp_now();
            if (block_phase == sched::BlockPhase::Linear1) {
                // Push dispatch: every rank's rows are complete once DONE was acquired (in this warp's
                // `fetch_expert_recv_count`), so the per-block arrival count is not needed
                if constexpr (!kPushDispatch) {
                    const auto ptr = workspace.get_l1_arrival_count_ptr(pool_block_idx);
                    const auto expected = scheduler.template get_valid_m<false>();
                    while (ptx::ld_acq(ptr) != expected);
                }
                if (lane_idx == 0) stamp_accumulate(24, stamp_now() - spin_t0, 0);
            } else {
                // The L1 output's block N is halved into `BLOCK_K / 2`, so we have to wait 2x L1 blocks' arrival
                // NOTES: Originally we wait blocks on-demand to overlap L1 calculation
                // with L2, but this optimization is negative when `num_experts_per_wave`
                // guarantees L1's completion when L2 starts. So we remove it.
                // In the future, if `num_experts_per_wave` is not large enough
                // due to small `num_experts_per_rank`, we may need to add it back or add a switch
                // Wait for all L1 output blocks of this expert block (count in the low word of the L2 arrival word)
                constexpr uint32_t kNumL1BlockNsTotal = L1_SHAPE_N / BLOCK_N;
                const auto ptr = reinterpret_cast<const uint32_t*>(workspace.get_l2_arrival_mask_ptr(pool_block_idx));
                while (ptx::ld_acq(ptr) < kNumL1BlockNsTotal);
                if (lane_idx == 0) stamp_accumulate(25, stamp_now() - spin_t0, 0);
            }

            for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                // Wait consumer release
                empty_barriers[stage_idx]->wait(phase ^ 1);

                // Compute token offset from pool block index
                uint32_t m_idx = pool_block_idx * BLOCK_M;
                uint32_t k_idx = k_block_idx * block_k_phase;
                uint32_t sfa_m_idx = pool_block_idx * SF_BLOCK_M;
                uint32_t sfa_k_idx = k_block_idx;

                // Add 2 CTA offsets for non-leader CTA
                if (not is_leader_cta)
                    m_idx += scheduler.template get_valid_m<true>() / 2;

                // TMA copy tokens and SFA, then arrive at full barrier
                if (cute::elect_one_sync()) {
                    // L2 cache hint (gc-moe policy): tokens and their SF are re-read by every N block of the expert
                    constexpr uint64_t kActsHint = static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_LAST);
                    // NOTES: the activation tensor map is byte-typed over packed FP4 (inner dim = K / 2); one copy per 128 B atom
                    if (is_l2) {
                        tma::copy<kBlockKL2 / 2, LOAD_BLOCK_M, kSwizzleAMode, smem_ab_t>(
                            tensor_map_a_ptr, full_barriers[stage_idx], smem_a[stage_idx], k_idx / 2, m_idx, 2, 0, kActsHint);
                    } else {
                        tma::copy<BLOCK_K_BYTES, LOAD_BLOCK_M, kSwizzleAMode, smem_ab_t>(
                            tensor_map_a_ptr, full_barriers[stage_idx], smem_a[stage_idx], k_idx / 2, m_idx, 2, 0, kActsHint);
                    }
                    for (uint32_t w = 0; w < sf_words_phase; ++ w) {
                        tma::copy<SF_BLOCK_M, 1, 0>(
                            tensor_map_sfa_ptr, full_barriers[stage_idx], smem_sfa[stage_idx] + w * SF_BLOCK_M,
                            sfa_m_idx, sfa_k_idx * sf_words_phase + w, 2, 0, kActsHint);
                    }
                    if (is_leader_cta) {
                        const uint32_t a_bytes = LOAD_BLOCK_M * (block_k_phase / 2), sfa_bytes = SF_BLOCK_M * 4 * sf_words_phase;
                        full_barriers[stage_idx]->arrive_and_expect_tx(a_bytes * 2 + sfa_bytes * 2);
                    } else {
                        full_barriers[stage_idx]->arrive(0u);
                    }
                    stamp_accumulate(14, 1, 0);
                }
                __syncwarp();
            }
        });
    } else if (warp_idx == kNumDispatchWarps + 1) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        // GEMM TMA load warp for weights with SF (static slots: starts streaming an expert's weights as soon as
        // its live count is nonzero, i.e. during the dispatch)
        enter_task_role(/* peek_counts */ true);
        for_each_task([&](const sched::BlockPhase& block_phase,
                                     const uint32_t& local_expert_idx,
                                     const uint32_t& num_k_blocks,
                                     const uint32_t& m_block_idx, const uint32_t& n_block_idx) {
            const auto tensor_map_b_ptr =
                block_phase == sched::BlockPhase::Linear2 ? &tensor_map_l2_weights : &tensor_map_l1_weights;
            const auto tensor_map_sfb_ptr =
                block_phase == sched::BlockPhase::Linear2 ? &tensor_map_l2_weights_sf : &tensor_map_l1_weights_sf;

            const auto shape_k = block_phase == sched::BlockPhase::Linear2 ? L2_SHAPE_K : L1_SHAPE_K;
            const auto shape_n = block_phase == sched::BlockPhase::Linear2 ? L2_SHAPE_N : L1_SHAPE_N;
            const auto shape_sfb_k = math::ceil_div(shape_k, kGranK * 4u);
            const bool is_l2 = block_phase == sched::BlockPhase::Linear2;
            const uint32_t block_k_phase = is_l2 ? kBlockKL2 : BLOCK_K;
            const uint32_t sf_words_phase = is_l2 ? kNumSFWordsPerBlockKL2 : kNumSFWordsPerBlockK;

            for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                // Wait consumer release
                empty_barriers[stage_idx]->wait(phase ^ 1);

                // Compute weight offset
                // The weights' SF is stored in UTCCP-transposed 128-row groups: load the group containing this N tile
                uint32_t sfb_n_idx = (n_block_idx * BLOCK_N / SF_BLOCK_N) * SF_BLOCK_N;
                // NOTES: `shape_sfb_k` already counts SF words (4 SF bytes each); only the k-block index scales with the words per BLOCK_K
                uint32_t sfb_k_idx = local_expert_idx * shape_sfb_k + k_block_idx * sf_words_phase;

                // TMA copy weights with SF
                // L2 cache hint (gc-moe policy): weights stream once unless the expert has more M blocks
                const uint64_t weights_hint = static_cast<uint64_t>(scheduler.get_current_num_m_blocks() > 1 ?
                    cute::TMA::CacheHintSm100::EVICT_NORMAL : cute::TMA::CacheHintSm100::EVICT_FIRST);
                if (cute::elect_one_sync()) {
                    // K256 weight layout: weight row (expert, k / 256, n); each 256-element (128 B) atom is one contiguous
                    // LOAD_BLOCK_N x 128 B block in global memory
                    constexpr uint32_t kAtomK = 256;
                    DG_STATIC_ASSERT(BLOCK_K % kAtomK == 0 and kBlockKL2 % kAtomK == 0 and kSwizzleBMode == 128, "Invalid K256 weight atom");
                    const uint32_t atom_row = (local_expert_idx * (shape_k / kAtomK) + k_block_idx * (block_k_phase / kAtomK)) * shape_n
                                              + n_block_idx * BLOCK_N;
                    for (uint32_t i = 0; i < block_k_phase / kAtomK; ++ i) {
                        cute::SM100_TMA_2SM_LOAD_2D::copy(tensor_map_b_ptr, reinterpret_cast<uint64_t*>(full_barriers[stage_idx]),
                                                          weights_hint,
                                                          smem_b[stage_idx] + i * LOAD_BLOCK_N * (kAtomK / 2),
                                                          0, atom_row + i * shape_n);
                    }
                    for (uint32_t w = 0; w < sf_words_phase; ++ w) {
                        tma::copy<SF_BLOCK_N, 1, 0>(
                            tensor_map_sfb_ptr, full_barriers[stage_idx], smem_sfb[stage_idx] + w * SF_BLOCK_N,
                            sfb_n_idx, sfb_k_idx + w, 2, 0, weights_hint);
                    }
                    if (is_leader_cta) {
                        // NOTES: both CTAs load a full byte-typed B tile and signal the leader barrier (unlike the 16U4-typed
                        //        FP8xFP4 kernel, whose transaction count equals the packed global bytes, i.e. one tile in total)
                        const uint32_t b_bytes = LOAD_BLOCK_N * (block_k_phase / 2), sfb_bytes = SF_BLOCK_N * 4 * sf_words_phase;
                        full_barriers[stage_idx]->arrive_and_expect_tx(b_bytes * 2 + sfb_bytes * 2);
                    } else {
                        full_barriers[stage_idx]->arrive(0u);
                    }
                    stamp_accumulate(15, 1, 0);
                }
                __syncwarp();
            }
        });
    } else if (warp_idx == kNumDispatchWarps + 2) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        // GEMM MMA issue warp (only the leader CTA will run)
        if (is_leader_cta) {
            // Make instruction descriptor with block scaling
            // NOTES: always swap A/B
            auto instr_desc = cute::UMMA::make_instr_desc_block_scaled<
                b_dtype_t, a_dtype_t, float, sf_dtype_t,
                UMMA_M, UMMA_N,
                cute::UMMA::Major::K, cute::UMMA::Major::K
            >();
            auto sf_desc = mma::sm100::make_sf_desc(nullptr);

            DG_STATIC_ASSERT(kNumStages <= 32, "Too many stages");
            // NOTES: descriptors describe one swizzle atom; k-steps advance across atoms (rows x atom bytes) and inside an atom
            auto a_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, LOAD_BLOCK_M, kAtomBytes, kSwizzleAMode>(smem_a[0], 0, 0);
            auto b_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, LOAD_BLOCK_N, kAtomBytes, kSwizzleBMode>(smem_b[0], 0, 0);
            uint32_t a_desc_lo = lane_idx < kNumStages ? a_desc.lo + lane_idx * SMEM_A_SIZE_PER_STAGE / 16 : 0u;
            uint32_t b_desc_lo = lane_idx < kNumStages ? b_desc.lo + lane_idx * SMEM_B_SIZE_PER_STAGE / 16 : 0u;

            // Checks for MMA instructions
            DG_STATIC_ASSERT((UMMA_M == 64  and UMMA_N %  8 == 0 and  8 <= UMMA_N and UMMA_N <= 256) or
                             (UMMA_M == 128 and UMMA_N % 16 == 0 and 16 <= UMMA_N and UMMA_N <= 256) or
                             (UMMA_M == 256 and UMMA_N % 16 == 0 and 16 <= UMMA_N and UMMA_N <= 256),
                             "Invalid MMA instruction shape");

            // Persistently schedule over blocks
            uint32_t current_iter_idx = 0;
            enter_task_role();
        for_each_task([&](const sched::BlockPhase& block_phase,
                                         const uint32_t& local_expert_idx,
                                         const uint32_t& num_k_blocks,
                                         const uint32_t& m_block_idx, const uint32_t& n_block_idx) {
                // Dynamic update of UMMA N based on effective M
                mma::sm100::update_instr_desc_with_umma_n(instr_desc, scheduler.template get_valid_m<true>());
                if (current_iter_idx == 0 and lane_idx == 0) stamp_min(3);
                const bool is_l2 = block_phase == sched::BlockPhase::Linear2;
                const uint32_t num_k_steps = (is_l2 ? kBlockKL2 : BLOCK_K) / UMMA_K;
                const uint32_t sf_words_phase = is_l2 ? kNumSFWordsPerBlockKL2 : kNumSFWordsPerBlockK;

                // Wait tensor memory empty barrier arrival
                const auto accum_stage_idx = current_iter_idx % kNumEpilogueStages;
                const auto accum_phase = (current_iter_idx ++ / kNumEpilogueStages) & 1;
                const auto task_t0 = stamp_now();
                tmem_empty_barriers[accum_stage_idx]->wait(accum_phase ^ 1);
                ptx::tcgen05_after_thread_sync();
                const auto task_t1 = stamp_now();
                if (lane_idx == 0) stamp_accumulate(26, task_t1 - task_t0, 1);

                // Empty barrier arrival
                auto empty_barrier_arrive = [&](const bool& do_tmem_full_arrive) {
                    auto umma_arrive = [](const uint64_t* barrier) {
                        constexpr uint16_t kCTAMask = (1 << 2) - 1;
                        cutlass::arch::umma_arrive_multicast_2x1SM(barrier, kCTAMask);
                    };
                    umma_arrive(reinterpret_cast<uint64_t*>(empty_barriers[stage_idx]));

                    // NOTES: the tensor memory accumulator pipeline has nothing to do with multicasting
                    if (do_tmem_full_arrive)
                        umma_arrive(reinterpret_cast<uint64_t*>(tmem_full_barriers[accum_stage_idx]));
                    __syncwarp();
                };

                // Launch MMAs
                #pragma unroll 2
                for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                    // Wait TMA load completion
                    full_barriers[stage_idx]->wait(phase);
                    ptx::tcgen05_after_thread_sync();
                    if (lane_idx == 0) stamp_accumulate(13, 1, 0);

                    const auto a_desc_base_lo = ptx::exchange(a_desc_lo, stage_idx);
                    const auto b_desc_base_lo = ptx::exchange(b_desc_lo, stage_idx);
                    if constexpr (kHalfN) {
                        // The loaded 128-row SF group holds (per 16 B smem row r) the words of rows r, r+32, r+64, r+96.
                        // This 64-row N tile is half h of the group: its rows are words (2h, 2h+1). Move them to words (0, 1)
                        // and replicate into words (2, 3) so that lane groups 2, 3 (the second token half) see the same scales
                        const uint32_t h = n_block_idx % 2;
                        for (uint32_t w = 0; w < sf_words_phase; ++ w) {
                            uint32_t* p = smem_sfb[stage_idx] + w * SF_BLOCK_N + lane_idx * 4;
                            const uint32_t w0 = p[2 * h], w1 = p[2 * h + 1];
                            p[0] = w0, p[1] = w1, p[2] = w0, p[3] = w1;
                        }
                        cutlass::arch::fence_view_async_shared();
                        __syncwarp();
                    }
                    if (cute::elect_one_sync()) {
                        // UTCCP copy SFA and SFB to TMEM, one plane (4 SF bytes per row) at a time
                        using cute_utccp_t = cute::SM100_UTCCP_4x32dp128bit_2cta;
                        for (uint32_t w = 0; w < sf_words_phase; ++ w) {
                            #pragma unroll
                            for (uint32_t i = 0; i < SF_BLOCK_M / kNumUTCCPAlignedElems; ++ i) {
                                auto smem_ptr = smem_sfa[stage_idx] + w * SF_BLOCK_M + i * kNumUTCCPAlignedElems;
                                mma::sm100::replace_smem_desc_addr(sf_desc, smem_ptr);
                                cute_utccp_t::copy(sf_desc, kTmemStartColOfSFA + w * kNumSFATmemColsPerPlane + i * 4);
                            }
                            #pragma unroll
                            for (uint32_t i = 0; i < SF_BLOCK_N / kNumUTCCPAlignedElems; ++ i) {
                                auto smem_ptr = smem_sfb[stage_idx] + w * SF_BLOCK_N + i * kNumUTCCPAlignedElems;
                                mma::sm100::replace_smem_desc_addr(sf_desc, smem_ptr);
                                cute_utccp_t::copy(sf_desc, kTmemStartColOfSFB + w * kNumSFBTmemColsPerPlane + i * 4);
                            }
                        }

                        // Issue UMMA
                        // NOTES: each UMMA consumes K = 64 = 32 packed bytes; a SF word plane (4 SF bytes per row) covers
                        // K = 4 * kSFVecSize, so k-step k reads plane `k * 64 / (4 * vec)` at SF ID `(k * 64 % (4 * vec)) / vec`:
                        //  - MXFP4 (block32): 2 SF bytes per UMMA, 2 k-steps per plane, SF ID = 0 / 2
                        //  - NVFP4 (block16): 4 SF bytes per UMMA, one plane per k-step, SF ID = 0
                        #pragma unroll
                        for (uint32_t k = 0; k < num_k_steps; ++ k) {
                            constexpr uint32_t kPlaneK = kSFVecSize * 4;
                            const uint32_t sf_plane = (k * UMMA_K) / kPlaneK;
                            const uint32_t sf_id = ((k * UMMA_K) % kPlaneK) / kSFVecSize;
                            const uint32_t sfa_col = kTmemStartColOfSFA + sf_plane * kNumSFATmemColsPerPlane;
                            const uint32_t sfb_col = kTmemStartColOfSFB + sf_plane * kNumSFBTmemColsPerPlane;
                            const auto runtime_instr_desc =
                                mma::sm100::make_runtime_instr_desc_with_sf_id(instr_desc, sf_id, sf_id);
                            // Byte offset of this k-step: atom index x (rows x atom bytes) + offset inside the atom
                            const uint32_t k_bytes = k * UMMA_K / 2;
                            const uint32_t atom = k_bytes / kAtomBytes, in_atom = k_bytes % kAtomBytes;
                            a_desc.lo = a_desc_base_lo + (atom * LOAD_BLOCK_M * kAtomBytes + in_atom) / 16u;
                            b_desc.lo = b_desc_base_lo + (atom * LOAD_BLOCK_N * kAtomBytes + in_atom) / 16u;
                            if constexpr (kIsNVFP4) {
                                ptx::SM100_MMA_MXF4NVF4_2x1SM_SS::fma(
                                    b_desc, a_desc, accum_stage_idx * kAccumColsPerStage,
                                    k_block_idx > 0 or k > 0, runtime_instr_desc,
                                    sfb_col, sfa_col);
                            } else {
                                ptx::SM100_MMA_MXF4_2x1SM_SS::fma(
                                    b_desc, a_desc, accum_stage_idx * kAccumColsPerStage,
                                    k_block_idx > 0 or k > 0, runtime_instr_desc,
                                    sfb_col, sfa_col);
                            }
                        }
                    }
                    __syncwarp();

                    // Commit to the mbarrier object
                    // No explicit `tcgen05.fence::before_thread_sync` is needed, as this is implicitly performed by `tcgen05.commit`
                    empty_barrier_arrive(k_block_idx == num_k_blocks - 1);
                }
                if (lane_idx == 0)
                    stamp_accumulate(block_phase == sched::BlockPhase::Linear1 ? 20 : 22, stamp_now() - task_t1, 1);
            });

            // To safely deconstruct barriers, we need another round of waits
            if (current_iter_idx > 0) {
                const auto accum_phase_idx = ((current_iter_idx - 1) / kNumEpilogueStages) & 1;
                tmem_empty_barriers[(current_iter_idx - 1) % kNumEpilogueStages]->wait(accum_phase_idx);
            }
        }
    } else if (warp_idx == kNumDispatchWarps + 3) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        // Task ring producer: the CTA's whole schedule, one scheduler run, a slot per task (phase 0 ends the ring)
        if constexpr (kUseTaskRing) {
            enter_task_role();
            uint32_t it = 0;
            const auto publish = [&](const uint32_t& task_phase, const uint32_t& e, const uint32_t& nk,
                                     const uint32_t& m, const uint32_t& n, const uint32_t& nt, const uint32_t& pbo) {
                const uint32_t slot = it % kNumRingSlots;
                ring_empty(slot)->wait(((it / kNumRingSlots) & 1) ^ 1);
                if (lane_idx == 0) {
                    uint32_t* w = smem_task_ring + slot * 8;
                    w[0] = task_phase, w[1] = e, w[2] = nk, w[3] = m, w[4] = n, w[5] = nt, w[6] = pbo;
                    ring_full(slot)->arrive();
                }
                __syncwarp();
                ++ it;
            };
            scheduler.for_each_block([&](const sched::BlockPhase& block_phase, const uint32_t& local_expert_idx,
                                         const uint32_t& num_k_blocks, const uint32_t& m_block_idx, const uint32_t& n_block_idx) {
                publish(static_cast<uint32_t>(block_phase), local_expert_idx, num_k_blocks, m_block_idx, n_block_idx,
                        scheduler.current_num_tokens, scheduler.current_pool_block_offset);
            });
            publish(0u, 0u, 0u, 0u, 0u, 0u, 0u);
        }

    } else if (warp_idx >= kNumDispatchWarps + kNumMMANonEpilogueWarps) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_alloc<kNumEpilogueRegisters>();

        // NOTES: tensor memory addresses are simplified, as the hardware will ignore the warp index bits,
        // i.e., no need for `tmem_ptr |= (epilogue_warp_idx * 32) << 16`.
        // NOTES: we also forbid two CTAs to share the same SM and its tensor memory
        DG_TRAP_ONLY_DEVICE_ASSERT(ptx::ld_shared(tmem_ptr_in_smem) == 0);

        // GEMM epilogue warps
        const auto epilogue_warp_idx = warp_idx - (kNumDispatchWarps + kNumMMANonEpilogueWarps);
        const auto epilogue_wg_idx = epilogue_warp_idx / 4;
        const auto epilogue_thread_idx = epilogue_warp_idx * 32 + lane_idx;
        const auto warp_idx_in_wg = epilogue_warp_idx % 4;
        DG_STATIC_ASSERT((kNumDispatchWarps + kNumMMANonEpilogueWarps) % 4 == 0 and
                         kNumEpilogueWarps % 4 == 0, "Invalid epilogue warps");

        // TODO: support effective block M
        // NOTES:
        //  - 2 warpgroups divide the whole BM into BM / 2
        //  - 4 warps divide the whole BN into BN / 4
        //  - BM / 2 is further divided into stored blocks, i.e. with `STORE_BLOCK_M` size
        //  - `STORE_BLOCK_M` in further divided into `ATOM_M`
        constexpr uint32_t WG_BLOCK_M = BLOCK_M / kNumEpilogueWarpgroups;
        constexpr uint32_t ATOM_M = 8;
        constexpr uint32_t kNumBankGroupBytes = 16u;
        constexpr uint32_t kNumAtomsPerStore = STORE_BLOCK_M / ATOM_M;
        DG_STATIC_ASSERT(BLOCK_M % kNumEpilogueWarpgroups == 0, "Invalid block M");
        DG_STATIC_ASSERT(WG_BLOCK_M % STORE_BLOCK_M == 0, "Invalid warpgroup block M");
        DG_STATIC_ASSERT(STORE_BLOCK_M % ATOM_M == 0, "Invalid store block M");
        DG_STATIC_ASSERT(BLOCK_N == 128 or kHalfN, "Invalid block N");

        // Ensure the epilogue barrier cannot run with the pull barrier
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

        // Persistently schedule over blocks
        uint32_t current_iter_idx = 0;
        enter_task_role();
        uint32_t total_l2_tasks_cached = ~0u;
        for_each_task([&](const sched::BlockPhase& block_phase,
                                     const uint32_t& local_expert_idx,
                                     const uint32_t& num_k_blocks,
                                     const uint32_t& m_block_idx, const uint32_t& n_block_idx) {
            // Wait UMMA arrival
            const auto accum_stage_idx = current_iter_idx % kNumEpilogueStages;
            const auto accum_phase = (current_iter_idx ++ / kNumEpilogueStages) & 1;
            tmem_full_barriers[accum_stage_idx]->wait(accum_phase);
            ptx::tcgen05_after_thread_sync();

            // Compute offsets
            // NOTES: use shuffle here to let NVCC know warp divergence won't happen
            const uint32_t valid_m = ptx::exchange(scheduler.template get_valid_m<false>(), 0);
            const uint32_t pool_block_idx = pool_block_of(local_expert_idx, m_block_idx);
            uint32_t m_idx = pool_block_idx * BLOCK_M;
            uint32_t n_idx = n_block_idx * BLOCK_N;
            if (epilogue_thread_idx == 0) stamp_accumulate(16, 1, 0);

            if (block_phase == sched::BlockPhase::Linear1) {
                // Unified L1 epilogue: SwiGLU in-place using granularity 8 interleaved weights
                // With `SM100_TMEM_LOAD_16dp256b1x`, gate/up pairs are:
                //   (values[0], values[2]), (values[1], values[3]),
                //   (values[4], values[6]), (values[5], values[7])
                float stored_cached_weight = 0;

                #pragma unroll
                for (uint32_t s = 0; s < WG_BLOCK_M / STORE_BLOCK_M; ++ s) {
                    // Early break if the entire store block is beyond the valid token range
                    if (epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M >= valid_m) {
                        ptx::tcgen05_before_thread_sync();
                        tmem_empty_barriers[accum_stage_idx]->arrive(0u);
                        break;
                    }
                    // Half-N: token half `s` belongs to warps 2s, 2s + 1 (lanes of that half); the other warps only keep the
                    // barrier schedule
                    const bool mine = (not kHalfN) or (s == warp_idx_in_wg / 2);

                    // Iterate all atoms in the store block
                    float2 swiglu_values[kNumAtomsPerStore * 2];
                    float2 amax_values[kNumAtomsPerStore];
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumAtomsPerStore; ++ i) {
                        const uint32_t j = s * kNumAtomsPerStore + i;
                        uint32_t values[ATOM_M];
                        float2 weights = {0.0f, 0.0f};
                        if (mine) {
                            // Load weights from global into register cache per 32 tokens
                            DG_STATIC_ASSERT(32 % ATOM_M == 0, "Invalid block size");
                            if constexpr (kHalfN) {
                                stored_cached_weight = *l1_topk_weights_buffer
                                    .get_data_buffer(m_idx + s * STORE_BLOCK_M + (lane_idx % 8))
                                    .get_base_ptr<float>();
                                weights = {ptx::exchange(stored_cached_weight, (lane_idx % 4) * 2 + 0),
                                           ptx::exchange(stored_cached_weight, (lane_idx % 4) * 2 + 1)};
                            } else {
                                if ((j * ATOM_M) % 32 == 0 and (WG_BLOCK_M % 32 == 0 or j * ATOM_M + lane_idx < WG_BLOCK_M)) {
                                    stored_cached_weight = *l1_topk_weights_buffer
                                        .get_data_buffer(m_idx + epilogue_wg_idx * WG_BLOCK_M + j * ATOM_M + lane_idx)
                                        .get_base_ptr<float>();
                                }
                                // Load weights from register cache
                                weights = {ptx::exchange(stored_cached_weight, (j * ATOM_M) % 32 + (lane_idx % 4) * 2 + 0),
                                           ptx::exchange(stored_cached_weight, (j * ATOM_M) % 32 + (lane_idx % 4) * 2 + 1)};
                            }

                            // Load from TMEM
                            const uint32_t tmem_addr = kHalfN ? accum_stage_idx * kAccumColsPerStage
                                                              : accum_stage_idx * UMMA_N + epilogue_wg_idx * WG_BLOCK_M + j * ATOM_M;
                            cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr,
                                                                   values[0], values[1], values[2], values[3]);
                            cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr | 0x00100000,
                                                                   values[4], values[5], values[6], values[7]);
                            cutlass::arch::fence_view_async_tmem_load();
                        }

                        // Signal tensor memory consumed on the last atom
                        if (j == WG_BLOCK_M / ATOM_M - 1) {
                            ptx::tcgen05_before_thread_sync();
                            tmem_empty_barriers[accum_stage_idx]->arrive(0u);
                        }
                        if (not mine) {
                            __syncwarp();
                            continue;
                        }

                        // Apply SwiGLU: silu(gate) * up
                        // Gate/up pairs: (0, 2), (1, 3), (4, 6), (5, 7)
                        auto fp32_values = reinterpret_cast<float*>(values);
                        #pragma unroll
                        for (uint32_t k = 0; k < 2; ++ k) {
                            auto bf16_gate = __float22bfloat162_rn(make_float2(fp32_values[k * 4], fp32_values[k * 4 + 1]));
                            auto bf16_up = __float22bfloat162_rn(make_float2(fp32_values[k * 4 + 2], fp32_values[k * 4 + 3]));

                            // Clamp
                            if constexpr (kActivationClamp != cute::numeric_limits<float>::infinity()) {
                                bf16_gate = __hmin2(bf16_gate, {kActivationClamp, kActivationClamp});
                                bf16_up = __hmax2(bf16_up, {-kActivationClamp, -kActivationClamp});
                                bf16_up = __hmin2(bf16_up, {kActivationClamp, kActivationClamp});
                            }

                            // SwiGLU
                            auto gate = __bfloat1622float2(bf16_gate);
                            auto neg_gate_exp = make_float2(
                                kFastMath ? __expf(-gate.x) : expf(-gate.x),
                                kFastMath ? __expf(-gate.y) : expf(-gate.y));
                            const auto denom = __fadd2_rn({1.0f, 1.0f}, neg_gate_exp);
                            if constexpr (kFastMath) {
                                gate = __fmul2_rn(gate, {math::fast_rcp(denom.x), math::fast_rcp(denom.y)});
                            } else {
                                gate = {gate.x / denom.x, gate.y / denom.y};
                            }
                            const auto up = __bfloat1622float2(bf16_up);
                            swiglu_values[i * 2 + k] = __fmul2_rn(__fmul2_rn(gate, up), weights);
                        }

                        // Amax reduction
                        amax_values[i].x = math::warp_reduce<4, true>(
                            cute::max(cute::abs(swiglu_values[i * 2 + 0].x), cute::abs(swiglu_values[i * 2 + 1].x)),
                            math::ReduceMax<float>());
                        amax_values[i].y = math::warp_reduce<4, true>(
                            cute::max(cute::abs(swiglu_values[i * 2 + 0].y), cute::abs(swiglu_values[i * 2 + 1].y)),
                            math::ReduceMax<float>());
                        // NOTES: a warp owns 16 consecutive output columns (lane / 4 and lane / 4 + 8);
                        // a 32-wide SF group spans a warp pair, a 16-wide group is warp-local
                        if constexpr (not kIsNVFP4) {
                            if (lane_idx < 4)
                                smem_amax_reduction[epilogue_warp_idx * (STORE_BLOCK_M / 2) + i * (ATOM_M / 2) + lane_idx] = amax_values[i];
                        }
                        __syncwarp();
                    }

                    // Wait shared memory release from previous TMA store
                    // And fence `smem_amax_reduction`
                    const uint32_t tma_stage_idx = s % kNumTMAStoreStages;
                    ptx::tma_store_wait<kNumTMAStoreStages - 1>();
                    ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                    // Cast to packed FP4 E2M1 and store into shared memory
                    // Per lane per atom: rows (2 * (lane % 4), + 1) x output columns (lane / 4, lane / 4 + 8) within the warp's 16 columns
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumAtomsPerStore and mine; ++ i) {
                        // Reduce amax across the warp pair for 32-wide SF groups
                        if constexpr (not kIsNVFP4) {
                            const float2 wp_amax =
                                smem_amax_reduction[(epilogue_warp_idx ^ 1) * (STORE_BLOCK_M / 2) + i * (ATOM_M / 2) + lane_idx % 4];
                            amax_values[i].x = cute::max(amax_values[i].x, wp_amax.x);
                            amax_values[i].y = cute::max(amax_values[i].y, wp_amax.y);
                        }

                        // Calculate SF: UE8M0 = 2^ceil(log2(amax / 6)) for MXFP4, UE4M3(amax / 6) for NVFP4
                        float2 sf, sf_inv;
                        uint32_t sf_byte_x, sf_byte_y;
                        if constexpr (kNVUseUE4M3) {
                            // UE4M3 = unsigned E4M3 (no sign bit, 8 bits of exponent + mantissa); round via CUTLASS
                            const auto ue4m3_x = cutlass::float_ue4m3_t(amax_values[i].x * (1.0f / 6.0f));
                            const auto ue4m3_y = cutlass::float_ue4m3_t(amax_values[i].y * (1.0f / 6.0f));
                            sf.x = static_cast<float>(ue4m3_x);
                            sf.y = static_cast<float>(ue4m3_y);
                            sf_inv.x = sf.x > 0 ? 1.0f / sf.x : 0.0f;
                            sf_inv.y = sf.y > 0 ? 1.0f / sf.y : 0.0f;
                            sf_byte_x = ue4m3_x.raw(), sf_byte_y = ue4m3_y.raw();
                        } else {
                            const auto exp_x = math::fast_log2_ceil(amax_values[i].x * (1.0f / 6.0f));
                            const auto exp_y = math::fast_log2_ceil(amax_values[i].y * (1.0f / 6.0f));
                            sf.x = math::fast_pow2(exp_x), sf_inv.x = math::fast_pow2(-exp_x);
                            sf.y = math::fast_pow2(exp_y), sf_inv.y = math::fast_pow2(-exp_y);
                            sf_byte_x = (*reinterpret_cast<const uint32_t*>(&sf.x) >> 23);
                            sf_byte_y = (*reinterpret_cast<const uint32_t*>(&sf.y) >> 23);
                        }

                        // Scale, then pair adjacent columns (c, c + 1) across lanes (lane, lane ^ 4) into one byte
                        const float2 upper = __fmul2_rn(swiglu_values[i * 2 + 0], sf_inv);  // column c = lane / 4
                        const float2 lower = __fmul2_rn(swiglu_values[i * 2 + 1], sf_inv);  // column c + 8
                        const float2 upper_nb = {__shfl_xor_sync(0xffffffff, upper.x, 4), __shfl_xor_sync(0xffffffff, upper.y, 4)};
                        const float2 lower_nb = {__shfl_xor_sync(0xffffffff, lower.x, 4), __shfl_xor_sync(0xffffffff, lower.y, 4)};
                        const uint32_t col = lane_idx / 4;
                        if ((col & 1) == 0) {
                            // Low nibble = even column, high nibble = odd column
                            const auto byte_x0 = __nv_cvt_float2_to_fp4x2(make_float2(upper.x, upper_nb.x), __NV_E2M1, cudaRoundNearest);
                            const auto byte_y0 = __nv_cvt_float2_to_fp4x2(make_float2(upper.y, upper_nb.y), __NV_E2M1, cudaRoundNearest);
                            const auto byte_x1 = __nv_cvt_float2_to_fp4x2(make_float2(lower.x, lower_nb.x), __NV_E2M1, cudaRoundNearest);
                            const auto byte_y1 = __nv_cvt_float2_to_fp4x2(make_float2(lower.y, lower_nb.y), __NV_E2M1, cudaRoundNearest);

                            // Row-major packed tile: [STORE_BLOCK_M rows][L1_OUT_BLOCK_N_BYTES], no swizzle
                            const uint32_t row_x = i * ATOM_M + (lane_idx % 4) * 2;
                            const auto tile_ptr = smem_cd[tma_stage_idx] + epilogue_wg_idx * STORE_BLOCK_M * L1_OUT_BLOCK_N_BYTES
                                                                          + (kHalfN ? warp_idx_in_wg % 2 : warp_idx_in_wg) * (16 / 2) + col / 2;
                            tile_ptr[(row_x + 0) * L1_OUT_BLOCK_N_BYTES + 0] = byte_x0;
                            tile_ptr[(row_x + 1) * L1_OUT_BLOCK_N_BYTES + 0] = byte_y0;
                            tile_ptr[(row_x + 0) * L1_OUT_BLOCK_N_BYTES + 4] = byte_x1;
                            tile_ptr[(row_x + 1) * L1_OUT_BLOCK_N_BYTES + 4] = byte_y1;
                        }

                        // Store SF to `l2_sf_buffer` (MN-major layout, 4 SF bytes per 32-bit word)
                        // MXFP4: one warp per pair writes (both hold the same SF after the cross-warp reduce), SF group = warp pair
                        // NVFP4: every warp writes its own 16-wide group
                        // Each lane < 4 holds SF for 2 rows (sf.x and sf.y)
                        if ((kIsNVFP4 or warp_idx_in_wg % 2 == 0) and lane_idx < 4) {
                            const uint32_t k_idx = (n_block_idx * L1_OUT_BLOCK_N + (kHalfN ? warp_idx_in_wg % 2 : warp_idx_in_wg) * 16) / kSFVecSize;
                            const uint32_t k_uint_idx = k_idx / 4, byte_idx = k_idx % 4;
                            const uint32_t mn_stride = kNumPaddedSFPoolTokens * sizeof(uint32_t);
                            const auto sf_base_ptr = l2_sf_buffer.get_base_ptr<uint8_t>();
                            // NOTES: consecutive tokens (t, t + 1) are in the same 32-group, so `sf_idx` differs by 4
                            // NOTES: originally there was:
                            //   - `const uint32_t token_idx_in_expert = m_block_idx * BLOCK_M + epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M + i * ATOM_M + lane_idx * 2
                            //   - `scheduler.get_current_pool_block_offset() * SF_BLOCK_M + transform_sf_token_idx(token_idx_in_expert)`
                            // We find out that
                            //   1. `m_block_idx * BLOCK_M` mod `BLOCK_M` is 0, and `epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M + i * ATOM_M + lane_idx * 2` is always < `BLOCK_M`, so we can put `m_block_idx * BLOCK_M` outside
                            //   2. `lane_idx * 2` controls the lowest 3 bit of `token_idx_in_expert`, and `transform_sf_token_idx` is a bitwise-independent transformation if the input is less than `BLOCK_M`, so we can put `lane_idx * 2` outside
                            // This reduce the number of computation instructions.
                            const uint32_t token_base_idx = epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M + i * ATOM_M;
                            __builtin_assume(token_base_idx < BLOCK_M);
                            const auto sf_pool_token_idx = pool_block_idx * SF_BLOCK_M
                                + (kHalfN ? s * 2 : transform_sf_token_idx(token_base_idx)) + (lane_idx * 2) * 4;
                            const auto sf_addr = k_uint_idx * mn_stride + sf_pool_token_idx * static_cast<uint32_t>(sizeof(uint32_t)) + byte_idx;
                            sf_base_ptr[sf_addr] = static_cast<uint8_t>(sf_byte_x);
                            sf_base_ptr[sf_addr + 4 * static_cast<uint32_t>(sizeof(uint32_t))] = static_cast<uint8_t>(sf_byte_y);
                            if constexpr (kHalfN) {
                                // Replica word for the other subpartition of this token half
                                sf_base_ptr[sf_addr + static_cast<uint32_t>(sizeof(uint32_t))] = static_cast<uint8_t>(sf_byte_x);
                                sf_base_ptr[sf_addr + 5 * static_cast<uint32_t>(sizeof(uint32_t))] = static_cast<uint8_t>(sf_byte_y);
                            }
                        }
                        __syncwarp();
                    }
                    ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                    // Issue TMA store after all atoms in this store block (half-N: by the first warp of the owning pair)
                    if (warp_idx_in_wg == (kHalfN ? 2 * s : 0u) and cute::elect_one_sync()) {
                        // NOTES: the L1 output tensor map is byte-typed over packed FP4 (inner dim = I / 2)
                        uint32_t out_n_idx = n_block_idx * L1_OUT_BLOCK_N_BYTES;
                        cute::tma_store_fence();
                        cute::SM90_TMA_STORE_2D::copy(
                            &tensor_map_l1_output,
                            smem_cd[tma_stage_idx] + epilogue_wg_idx * STORE_BLOCK_M * L1_OUT_BLOCK_N_BYTES,
                            out_n_idx,
                            m_idx + epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M);
                        cute::tma_store_arrive();
                    }
                    __syncwarp();
                }

                // Notify L2
                // TODO: less epilogue sync scope
                ptx::tma_store_wait<0>();
                ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                if (epilogue_warp_idx == 0 and cute::elect_one_sync()) {
                    ptx::red_add_rel(reinterpret_cast<uint32_t*>(workspace.get_l2_arrival_mask_ptr(pool_block_idx)), 1u);
                    stamp_max(4);
                }
                __syncwarp();
            } else {
                DG_STATIC_ASSERT(STORE_BLOCK_M % 8 == 0, "Invalid store M");
                constexpr uint32_t kNumRowsPerWarp = STORE_BLOCK_M / 8;
                const uint64_t row_valid_bits = kDeterministicSlots ?
                    (ptx::ld_acq_gpu(workspace.get_l2_arrival_mask_ptr(pool_block_idx)) >> kRowValidShift) : ~0ull;

                // L2 BF16 epilogue: write GEMM output to remote combine buffer via NVLink
                #pragma unroll
                for (uint32_t s = 0; s < WG_BLOCK_M / STORE_BLOCK_M; ++ s) {
                    // Early break if the entire store block is beyond the valid token range
                    // TODO: check performance
                    if (epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M >= valid_m) {
                        ptx::tcgen05_before_thread_sync();
                        tmem_empty_barriers[accum_stage_idx]->arrive(0u);
                        break;
                    }

                    const bool mine = (not kHalfN) or (s == warp_idx_in_wg / 2);
                    #pragma unroll
                    for (uint32_t i = 0; i < STORE_BLOCK_M / ATOM_M; ++ i) {
                        // Load from TMEM using .16x256b shape to satisfy STSM layout requirements
                        // Start from lane index 0 and 16
                        const uint32_t tmem_addr = kHalfN ? accum_stage_idx * kAccumColsPerStage
                                                          : accum_stage_idx * UMMA_N + epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M + i * ATOM_M;
                        uint32_t values[ATOM_M];
                        if (mine) {
                            cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr,
                                                                   values[0], values[1], values[2], values[3]);
                            cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr | 0x00100000,
                                                                   values[4], values[5], values[6], values[7]);
                            cutlass::arch::fence_view_async_tmem_load();
                        }

                        // Wait shared memory release from previous NVLink store
                        // NOTES: skip for the first store block since the prior full barrier already ensures completion
                        if (i == 0 and s > 0)
                            ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                        // Signal tensor memory consumed
                        if (s == WG_BLOCK_M / STORE_BLOCK_M - 1 and i == STORE_BLOCK_M / ATOM_M - 1) {
                            ptx::tcgen05_before_thread_sync();
                            tmem_empty_barriers[accum_stage_idx]->arrive(0u);
                        }

                        if (not mine)
                            continue;

                        // Store into shared memory
                        // NOTES: only use first 16 lanes for address
                        // NOTES: 2 warps share a BF16 swizzle atom
                        uint32_t row = lane_idx % 8;
                        uint32_t col = (epilogue_warp_idx % 2) * 4 + lane_idx / 8;
                        const auto smem_ptr = smem_cd_l2 +
                            epilogue_wg_idx * STORE_BLOCK_M * BLOCK_N * static_cast<uint32_t>(sizeof(nv_bfloat16)) +
                            (warp_idx_in_wg / 2) * STORE_BLOCK_M * kSwizzleCDMode +
                            i * ATOM_M * kSwizzleCDMode +
                            row * (kNumBankGroupBytes * 8) +
                            (col ^ row) * kNumBankGroupBytes;
                        ptx::SM90_U32x4_STSM_T<uint32_t>::copy(
                            math::cast_into_bf16_and_pack(values[0], values[1]),
                            math::cast_into_bf16_and_pack(values[2], values[3]),
                            math::cast_into_bf16_and_pack(values[4], values[5]),
                            math::cast_into_bf16_and_pack(values[6], values[7]),
                            smem_ptr
                        );
                    }

                    // Wait shared memory ready
                    ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                    // Write into remote buffers
                    // One warp per row, now the layout is different from shared memory storing
                    // Half-N: the owning warp pair writes 8 rows x 128 B (64 BF16), 4 rows per warp, 8 lanes x 16 B per row
                    const uint32_t row_in_atom = kHalfN ? ((warp_idx_in_wg % 2) * 4 + lane_idx / 8) % ATOM_M
                                                        : (warp_idx_in_wg * 2 + lane_idx / 16) % ATOM_M;
                    const uint32_t bank_group_idx = lane_idx % 8;

                    #pragma unroll
                    for (uint32_t j = 0; j < kNumRowsPerWarp and mine; ++ j) {
                        const uint32_t row_in_store = kHalfN ? (warp_idx_in_wg % 2) * 4 + lane_idx / 8
                                                             : j * 8 + warp_idx_in_wg * 2 + lane_idx / 16;
                        const uint32_t m_idx_in_block = epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M + row_in_store;

                        // Skip padding rows beyond the actual token count for this expert
                        if (m_idx_in_block >= valid_m)
                            break;
                        // Deterministic slots: skip the hole rows (no token routed to this (source rank, token) slot)
                        if constexpr (kDeterministicSlots) {
                            if (((row_valid_bits >> m_idx_in_block) & 1ull) == 0)
                                continue;
                        }

                        const auto src_metadata = *workspace.get_token_src_metadata_ptr(m_idx + m_idx_in_block);
                        const uint32_t dst_rank_idx = src_metadata.rank_idx;
                        const uint32_t dst_token_idx = src_metadata.token_idx;
                        const uint32_t dst_topk_idx = src_metadata.topk_idx;

                        // Read from shared memory
                        const auto smem_ptr = smem_cd_l2 +
                            epilogue_wg_idx * STORE_BLOCK_M * BLOCK_N * static_cast<uint32_t>(sizeof(nv_bfloat16)) +
                            (kHalfN ? s : lane_idx % 16 / 8) * STORE_BLOCK_M * kSwizzleCDMode +
                            row_in_store * kSwizzleCDMode +
                            (bank_group_idx ^ row_in_atom) * kNumBankGroupBytes;
                        const auto packed = ptx::ld_shared(reinterpret_cast<float4*>(smem_ptr));

                        // Write into remote
                        const auto dst_token = combine_token_buffer.get_rank_buffer(dst_topk_idx)
                                               .get_data_buffer(dst_token_idx);
                        const auto dst_ptr = math::advance_ptr<float4>(
                            dst_token.get_base_ptr(),
                            n_idx * static_cast<uint32_t>(sizeof(nv_bfloat16)) +
                            (kHalfN ? bank_group_idx : lane_idx % 16) * static_cast<uint32_t>(sizeof(float4)));
                        *sym_buffer.map(dst_ptr, dst_rank_idx) = packed;
                    }
                }

                // Ensure the next epilogue safe to use shared memory
                ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                if (epilogue_thread_idx == 0) stamp_max(5);

                // Counter-based combine synchronisation: count finished local L2 tasks; the CTA that completes the
                // last one signals DONE2 to every rank (the remote combine rows written above are ordered by the
                // CTA barrier + this warp's acq_rel add + the signaller's release)
                if constexpr (kPushDispatch) {
                    if (epilogue_warp_idx == 0) {
                        if (total_l2_tasks_cached == ~0u)
                            total_l2_tasks_cached = scheduler.get_pool_block_offset(kNumExpertsPerRank) * kNumL2BlockNsLocal;
                        const uint32_t total_l2_tasks = total_l2_tasks_cached;
                        uint32_t arrived = 0;
                        if (lane_idx == 0)
                            arrived = ptx::atomic_add_acq_rel(workspace.get_l2_task_arrival_ptr(), 1u);
                        arrived = __shfl_sync(0xffffffff, arrived, 0);
                        if (arrived + 1 == total_l2_tasks) {
                            if (lane_idx == 0)
                                *workspace.get_l2_task_arrival_ptr() = 0;
                            if (lane_idx == 0) stamp_max(11);
                            // DONE2 mailbox: hand the sys-scope signal to dispatch warp 0 (its release fence would otherwise
                            // stall this warp for ~2 us on the critical path); release.cta over the arrival chain
                            if (lane_idx == 0) {
                                __threadfence_block();
                                *reinterpret_cast<volatile uint32_t*>(smem_done_bcast + 63) = 1u;
                            }
                            if (lane_idx == 0) stamp_max(18);
                        }
                        __syncwarp();
                    }
                }
            }
        });
        if constexpr (kPushDispatch) {
            // A rank that received no token has no L2 task: SM 0 signals DONE2 directly
            if (epilogue_warp_idx == 0 and sm_idx == 0) {
                const uint32_t total_l2_tasks = scheduler.get_pool_block_offset(kNumExpertsPerRank) * kNumL2BlockNsLocal;
                if (total_l2_tasks == 0 and lane_idx < kNumRanks)
                    ptx::red_add_rel_sys(sym_buffer.map(workspace.get_l2_done_count_ptr(), lane_idx), 1);
                __syncwarp();
            }
        }

        if (epilogue_thread_idx == 0) stamp_max(29);

        if constexpr (kPushDispatch) {
            // Wait for every rank's DONE2 (all L2 tasks of all ranks finished): one acquire.sys load per CTA
            if (epilogue_thread_idx == 0) {
                const int target = epoch_done_target(task_epoch);
                stamp_min(19); stamp_max(28);
                while (ptx::ld_acq_sys(workspace.get_l2_done_count_ptr()) - target < 0);
                stamp_min(17);
            }
            ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
        } else {
            // NVLink barrier (grid sync + cross-rank signal + grid sync): ~4 us
            comm::nvlink_barrier<kNumRanks, kNumSMs, kNumEpilogueThreads,
                                 kEpilogueGridSyncIndex, kBeforeCombineReduceBarrierTag>(
                workspace, sym_buffer, sm_idx, epilogue_thread_idx,
                [&]() { ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx); }
            );
        }
        if (epilogue_thread_idx == 0) stamp_max(6);

        // Barrier with dispatch warps, so that they can do clean workspace
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

        // Combine: reduce top-k results and write back
        // NOTES: reuse shared memory from start up to the barriers
        // 1 token, 1 topk latency: ~3 us
        constexpr uint32_t kNumHiddenBytes = kHidden * sizeof(nv_bfloat16);
        constexpr uint32_t kNumElemsPerUint4 = sizeof(uint4) / sizeof(nv_bfloat162);

        // 3 slots of chunk is needed: 2 load stages and 1 store
        constexpr uint32_t kNumChunkSlots = 3;
        constexpr uint32_t kNumMaxRegistersForBuffer = 128;

        // NOTES: either 1 or 2 chunks for simplicity
        // NOTES: Restrict on both smem and register
        // `kNumCombineSplits` > 0: split every token's hidden into that many chunks and spread (token, chunk) work items over
        // all combine warps (tiny M: a single warp per token leaves the other warps idle); 0 = one warp per token
        constexpr uint32_t kNumChunks = kNumCombineSplits > 0 ? kNumCombineSplits :
            (kNumChunkSlots * kNumEpilogueWarps * kNumHiddenBytes <= SMEM_BEFORE_BARRIER_SIZE and kHidden <= 32 * kNumMaxRegistersForBuffer ? 1 : 2);
        constexpr uint32_t kNumChunkBytes = kNumHiddenBytes / kNumChunks;
        constexpr uint32_t kNumChunkUint4 = kNumChunkBytes / sizeof(uint4);
        constexpr uint32_t kNumUint4PerLane = kNumChunkUint4 / 32;
        DG_STATIC_ASSERT(kHidden % kNumChunks == 0, "Hidden must be divisible by number of chunks");
        DG_STATIC_ASSERT(kNumChunkSlots * kNumEpilogueWarps * kNumHiddenBytes / kNumChunks <= SMEM_BEFORE_BARRIER_SIZE, "Hidden is too large");
        DG_STATIC_ASSERT(kNumChunkBytes % 16 == 0, "Combine chunk must be TMA-aligned (16 bytes)");
        DG_STATIC_ASSERT(kNumChunkBytes % sizeof(uint4) == 0, "Combine chunk must be divisible by 16 bytes");
        DG_STATIC_ASSERT(kNumChunkUint4 % 32 == 0, "Combine chunk must be a multiple of 32 16-byte elements (one per lane)");
        DG_STATIC_ASSERT(kNumTopk <= 32, "Top-k must fit in a single warp");

        // Verify combined shared memory budget at runtime
        DG_DEVICE_ASSERT(kNumChunkSlots * kNumEpilogueWarps * kNumChunkBytes <= static_cast<uint32_t>(
            reinterpret_cast<uint8_t*>(barrier_start_ptr) - smem_buffer));

        // Per-warp buffer: 2 stage load buffers + 1 store buffer
        const auto combine_load_buffer = utils::PatternVisitor([&](const uint32_t& i) {
            return math::advance_ptr<uint4>(smem_buffer, (epilogue_warp_idx + i * kNumEpilogueWarps) * kNumChunkBytes);
        });
        const auto combine_store_buffer  = math::advance_ptr<uint4>(smem_buffer, (epilogue_warp_idx + kNumEpilogueWarps * 2) * kNumChunkBytes);

        // Per-warp barriers
        auto combine_load_barriers = utils::PatternVisitor([&](const uint32_t& i) {
            return combine_barriers[i + epilogue_warp_idx * 2];
        });

        // Iterate over all tokens
        uint32_t combine_phase = 0;
        uint32_t load_stage_idx = 0;
        constexpr uint32_t kNumChunksPerItem = kNumCombineSplits > 0 ? 1u : kNumChunks;
        const uint32_t num_items = kNumCombineSplits > 0 ? num_tokens * kNumChunks : num_tokens;
        for (uint32_t item_idx = sm_idx * kNumEpilogueWarps + epilogue_warp_idx;
             item_idx < num_items;
             item_idx += kNumSMs * kNumEpilogueWarps) {
            const uint32_t token_idx = kNumCombineSplits > 0 ? item_idx / kNumChunks : item_idx;
            const uint32_t chunk_begin = kNumCombineSplits > 0 ? item_idx % kNumChunks : 0u;
            // Read top-k slot indices: each lane reads one slot, then broadcast via exchange
            DG_STATIC_ASSERT(kNumTopk <= 32, "Invalid number of topk");
            const int stored_topk_slot_idx = lane_idx < kNumTopk ?
                static_cast<int>(__ldg(input_topk_idx_buffer.get_base_ptr<int64_t>() + token_idx * kNumTopk + lane_idx)) : -1;
            const uint32_t total_mask = __ballot_sync(0xffffffff, stored_topk_slot_idx >= 0);

            // Iterate this item's chunks
            for (uint32_t chunk = chunk_begin; chunk < chunk_begin + kNumChunksPerItem; ++ chunk) {
                const uint32_t chunk_byte_offset = chunk * kNumChunkBytes;

                // Move mask and load
                uint32_t mask = total_mask;
                const auto move_mask_and_load = [&](const uint32_t& i) {
                    if (mask) {
                        // Move
                        const uint32_t slot_idx = __ffs(mask) - 1;
                        mask ^= 1 << slot_idx;

                        // Load
                        if (cute::elect_one_sync()) {
                            const auto src_ptr = math::advance_ptr<uint8_t>(
                                combine_token_buffer.get_rank_buffer(slot_idx)
                                                    .get_data_buffer(token_idx).get_base_ptr(),
                                chunk_byte_offset);
                            ptx::tma_load_1d(combine_load_buffer[i], src_ptr, combine_load_barriers[i], kNumChunkBytes);
                            ptx::mbarrier_arrive_and_set_tx(combine_load_barriers[i], kNumChunkBytes);
                        }
                        __syncwarp();
                        return true;
                    }
                    return false;
                };

                // Load the first selection
                bool do_reduce = move_mask_and_load(load_stage_idx);

                // Accumulate all top-k contributions for this chunk in float registers
                float2 reduced[kNumUint4PerLane * kNumElemsPerUint4] = {};
                while (do_reduce) {
                    // Prefetch next top-k into the buffer while current is being accumulated
                    do_reduce = move_mask_and_load(load_stage_idx ^ 1);

                    // Accumulate
                    combine_load_barriers[load_stage_idx]->wait(combine_phase);
                    #pragma unroll
                    for (uint32_t j = 0; j < kNumUint4PerLane; ++ j) {
                        const auto uint4_values = combine_load_buffer[load_stage_idx][j * 32 + lane_idx];
                        const auto bf16_values = reinterpret_cast<const nv_bfloat162*>(&uint4_values);
                        #pragma unroll
                        for (uint32_t l = 0; l < kNumElemsPerUint4; ++ l)
                            ptx::accumulate(reduced[j * kNumElemsPerUint4 + l], bf16_values[l]);
                    }
                    combine_phase ^= load_stage_idx;
                    load_stage_idx ^= 1;
                }

                // Cast
                #pragma unroll
                for (uint32_t j = 0; j < kNumUint4PerLane; ++ j) {
                    uint4 casted;
                    auto casted_bf16 = reinterpret_cast<nv_bfloat162*>(&casted);
                    #pragma unroll
                    for (uint32_t l = 0; l < kNumElemsPerUint4; ++ l)
                        casted_bf16[l] = __float22bfloat162_rn(reduced[j * kNumElemsPerUint4 + l]);

                    // Wait share memory release and write
                    if (j == 0) {
                        ptx::tma_store_wait<0>();
                        __syncwarp();
                    }
                    ptx::st_shared(combine_store_buffer + j * 32 + lane_idx,
                                   casted.x, casted.y, casted.z, casted.w);
                }
                __syncwarp();

                // TMA store the token chunk
                if (cute::elect_one_sync()) {
                    cute::tma_store_fence();
                    ptx::tma_store_1d(
                        math::advance_ptr(y, static_cast<uint64_t>(token_idx) * kNumHiddenBytes + chunk_byte_offset),
                        combine_store_buffer, kNumChunkBytes);
                    cute::tma_store_arrive();
                }
                __syncwarp();
            }
        }
        if constexpr (kPhaseStamps) {
            ptx::tma_store_wait<0>();
            if (lane_idx == 0) stamp_max(7);
        }

        // Deallocate tensor memory (after the combine, which only uses shared memory: keeps the free off the critical path)
        // NOTES: must be called by the same logical warp ID on both CTAs
        if (epilogue_warp_idx == 0)
            Allocator().free(0, kNumTmemCols);
    }
#else
    if (blockIdx.x == 0 and threadIdx.x == 0)
        DG_DEVICE_ASSERT(false and "This kernel only support sm_100f");
#endif
}

} // namespace deep_gemm
