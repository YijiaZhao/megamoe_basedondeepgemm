#pragma once

#include <algorithm>
#include <unordered_set>

#include <deep_gemm/layout/mega_moe.cuh>

#include "../../utils/exception.hpp"
#include "../../utils/math.hpp"
#include "../../utils/system.hpp"
#include "sm100.hpp"

namespace deep_gemm {

struct MegaMoEConfig {
    // Block tiling
    int block_m, block_n, block_k;
    int load_block_m, load_block_n;
    int store_block_m;

    // SF block sizes (UTCCP 128-aligned)
    int sf_block_m, sf_block_n;

    // Pool capacity and SF-padded token count
    int num_max_pool_tokens;
    int num_padded_sf_pool_tokens;

    // Swizzle modes for TMA descriptors
    int swizzle_acts_mode, swizzle_weights_mode;

    // Number of experts to process per wave
    int num_experts_per_wave;

    // L2 K block (may be smaller than block_k: the intermediate dim need not divide block_k)
    int block_k_l2;

    // Pipeline stages and shared memory
    int num_stages, smem_size;

    // Thread layout
    int num_dispatch_threads, num_non_epilogue_threads, num_epilogue_threads;

    friend std::ostream& operator << (std::ostream& os, const MegaMoEConfig& config) {
        os << "MegaMoEConfig("
           << "block_m=" << config.block_m << ", block_n=" << config.block_n << ", block_k=" << config.block_k
           << ", load_block_m=" << config.load_block_m << ", load_block_n=" << config.load_block_n
           << ", store_block_m=" << config.store_block_m
           << ", sf_block_m=" << config.sf_block_m << ", sf_block_n=" << config.sf_block_n
           << ", num_max_pool_tokens=" << config.num_max_pool_tokens
           << ", num_padded_sf_pool_tokens=" << config.num_padded_sf_pool_tokens
           << ", swizzle_acts_mode=" << config.swizzle_acts_mode << ", swizzle_weights_mode=" << config.swizzle_weights_mode
           << ", num_experts_per_wave=" << config.num_experts_per_wave << ", block_k_l2=" << config.block_k_l2
           << ", num_stages=" << config.num_stages << ", smem_size=" << config.smem_size
           << ", num_dispatch_threads=" << config.num_dispatch_threads
           << ", num_non_epilogue_threads=" << config.num_non_epilogue_threads
           << ", num_epilogue_threads=" << config.num_epilogue_threads << ")";
        return os;
    }
};

static std::tuple<int, int, int, int> get_block_config_for_mega_moe(
    const int& num_ranks, const int& num_experts,
    const int& num_max_tokens_per_rank, const int& num_topk,
    const int& num_tokens) {
    const auto& [cluster_size, block_m, store_block_m, num_epilogue_warpgroups] = [&]() -> std::tuple<int, int, int, int> {
        float num_expected_tokens_per_expert = static_cast<float>(num_tokens) * num_ranks * num_topk / num_experts;
        if (num_expected_tokens_per_expert <= 10) {
            // Really small token-per-expert (e.g. RL long-tail rollout), use the smallest block_m
            return {2, 16, 8, 2};
        } else if (num_expected_tokens_per_expert <= 24) {
            // Small batch size, small EP, decoding, e.g. 6/384 experts, EP8, bsz 128; also 8/384 experts, EP8, bsz 128
            // (BLOCK_M 64 there keeps 4 stages and one epilogue warpgroup; 32 is 6 us faster even with split experts)
            return {2, 32, 16, 2};
        } else if (num_expected_tokens_per_expert <= 48) {
            // Medium batch size, small EP, decoding, e.g. 6/384 experts, EP8, bsz 256-384 (two epilogue warpgroups: 3-8 us
            // faster than one at 32-48 rows per expert)
            return {2, 64, 16, 2};
        } else if (num_expected_tokens_per_expert <= 64.5) {
            // Large batch size, small EP, decoding, e.g. 6/384 experts, EP8, bsz 512
            return {2, 96, 16, 2};
        } else if (num_expected_tokens_per_expert <= 96.5) {
            // Medium batch size, Medium EP, decoding, e.g. 6/384 experts, EP16, bsz 256, or EP32, bsz128
            return {2, 128, 32, 2};
        } else {
            // Prefill, or large EP decoding
            return {2, 192, 32, 2};
        }
    }();

    // Check whether our `block_m` lies in `kCandidateBlockM`
    DG_HOST_ASSERT(std::any_of(
        layout::kCandidateBlockM, layout::kCandidateBlockM + layout::kNumCandidateBlockMs,
        [=](const auto& candidate) { return candidate == block_m; })
    );

    // Return configs
    return {cluster_size, block_m, store_block_m, num_epilogue_warpgroups * 128};
}

static int get_num_experts_per_wave_for_mega_moe(
    const int& num_experts_per_rank, const int& num_tokens, const int& num_topk,
    const int& intermediate_hidden, const int& block_m, const int& block_n, const int& num_sms) {

    float expected_tokens_per_expert = static_cast<float>(num_tokens) * num_topk / num_experts_per_rank;
    if (expected_tokens_per_expert < 1) {
        // Most experts don't have tokens, calculate all experts at once
        return num_experts_per_rank;
    }

    // Reduce per-expert block count by this factor since uneven routing leaves some experts with fewer tokens
    constexpr int kImbalanceFactor = 2;

    // Count L1 blocks per expert assuming tokens are evenly spread across experts
    const int num_m_blocks = ceil_div(static_cast<int>(std::ceil(expected_tokens_per_expert)), block_m);
    const int num_n_blocks = (2 * intermediate_hidden) / block_n;
    const int num_l1_blocks_per_expert = num_m_blocks * num_n_blocks;

    // Pick the smallest value whose total blocks (after imbalance reduction) can keep all SMs busy
    int num_experts_per_wave = num_l1_blocks_per_expert > 0
        ? ceil_div(kImbalanceFactor * num_sms, num_l1_blocks_per_expert) : 1;
    num_experts_per_wave = std::min(num_experts_per_wave, num_experts_per_rank);

    // Round up to the nearest divisor of num_experts_per_rank so every wave processes the same count
    while (num_experts_per_wave < num_experts_per_rank and num_experts_per_rank % num_experts_per_wave != 0)
        ++ num_experts_per_wave;

    return num_experts_per_wave;
}

static std::pair<int, int> get_pipeline_config_for_mega_moe(
    const int& smem_capacity,
    const int& num_experts, const int& hidden,
    const int& block_m, const int& block_n, const int& block_k, const int& store_block_m,
    const int& sf_block_m, const int& sf_block_n,
    const int& num_dispatch_warps, const int& num_epilogue_warps,
    const bool& fp4_acts = false, const int& sf_vec_size = 32, const bool& alias_send = false) {
    constexpr int kSmemAlignment = 1024;
    // FP4 activations: packed tokens (0.5 B / element), packed A/B smem tiles, packed L1 output, `128 / (4 * vec)` SF words per BLOCK_K
    const int act_bytes_per_128 = fp4_acts ? 64 : 128;
    const int num_sf_words_per_block_k = fp4_acts ? block_k / (sf_vec_size * 4) : block_k / 128;
    constexpr int kNumEpilogueStages = 2;
    constexpr int kNumTMAStoreStages = 2;

    // Always multicast on A
    const int load_block_m = block_m / 2;

    // Dispatch region
    const int smem_expert_count_size = align(
        num_experts * static_cast<int>(sizeof(uint32_t)), kSmemAlignment);
    const int smem_send_buffers_size = align(
        static_cast<int>(layout::Buffer(layout::Data(fp4_acts ? hidden / 2 : hidden), num_dispatch_warps, 1).get_num_bytes()),
        kSmemAlignment);
    const int smem_dispatch_size = smem_expert_count_size + smem_send_buffers_size;

    // C/D output region: max of L1 FP8 (2 TMA stages, BLOCK_N/2 post-SwiGLU) and L2 BF16 (1 stage)
    const auto num_epilogue_warpgroups = num_epilogue_warps / 4;
    const int smem_cd_l1 = num_epilogue_warpgroups * store_block_m * (fp4_acts ? block_n / 4 : block_n / 2) * kNumTMAStoreStages;
    const int smem_cd_l2 = num_epilogue_warpgroups * store_block_m * block_n * static_cast<int>(sizeof(nv_bfloat16)) * (block_n == 64 ? 2 : 1);
    const int smem_cd = std::max(smem_cd_l1, smem_cd_l2);

    // Barriers (stage-independent): dispatch + tensor memory full/empty + combine (2 per epilogue warp)
    const int smem_barriers = (num_dispatch_warps + kNumEpilogueStages * 2 + num_epilogue_warps * 2) * 8;

    // Amax reduction
    const int smem_amax_reduction = store_block_m * num_epilogue_warps * static_cast<int>(sizeof(float));

    // Tensor memory pointer
    const int smem_tmem_ptr = 4;

    // SF is aligned to UTCCP 128-element granularity
    const int smem_sfa_per_stage = sf_block_m * 4 * num_sf_words_per_block_k;
    const int smem_sfb_per_stage = sf_block_n * 4 * num_sf_words_per_block_k;

    // Per-stage: A tile + B tile + SFA tile + SFB tile + full/empty barriers
    // NOTES: the FP8 x FP4 kernel expands FP4 weights to 8-bit containers in smem; the FP4 x FP4 kernel keeps both packed
    const int smem_per_stage = (load_block_m + block_n) * block_k * act_bytes_per_128 / 128 + smem_sfa_per_stage + smem_sfb_per_stage + 2 * 8;

    // Fixed total
    // NOTES: with `alias_send` (push dispatch only) the dispatch row buffers live inside the C/D + A + SFA region, which is
    // idle until DONE; returns {0, 0} if that region is smaller than the row buffers
    const int smem_fixed = (alias_send ? smem_expert_count_size : smem_dispatch_size) + smem_cd + smem_amax_reduction + smem_barriers + smem_tmem_ptr;

    // Select maximum num_stages
    int num_stages = (smem_capacity - smem_fixed) / smem_per_stage;
    // The aliased layout keeps B 1024-byte aligned behind SFA[]
    while (alias_send and (num_stages * smem_sfa_per_stage) % kSmemAlignment != 0)
        -- num_stages;
    DG_HOST_ASSERT(num_stages >= 2);
    if (alias_send and smem_cd + num_stages * (load_block_m * block_k * act_bytes_per_128 / 128 + smem_sfa_per_stage) < smem_send_buffers_size)
        return {0, 0};

    return {num_stages, smem_fixed + num_stages * smem_per_stage};
}

static MegaMoEConfig get_mega_moe_config(
    const int& num_ranks, const int& num_experts, const int& num_experts_per_rank,
    const int& num_max_tokens_per_rank, const int& num_tokens, const int& num_topk,
    const int& hidden, const int& intermediate_hidden,
    const int& num_padded_sf_pool_tokens,
    const bool& fp4_acts = false, const int& sf_vec_size = 32) {
    // Block config
    const auto [cluster_size, block_m, store_block_m, num_epilogue_threads] =
        get_block_config_for_mega_moe(num_ranks, num_experts, num_max_tokens_per_rank, num_topk, num_tokens);
    // Half-N (DG_SM100_HALF_N, default 0: implemented, deadlocks at run time, under debug) for tiny M: BLOCK_N = 64 with one epilogue warpgroup doubles the L1/L2 task count
    // (more SMs per expert) and halves the weight tile per pipeline stage (twice the stages -> full weight prefetch)
    const bool half_n = fp4_acts and get_env<int>("DG_SM100_HALF_N", 0) != 0 and num_tokens * num_ranks <= 16 and block_m == 16 and
                        get_env<int>("DG_SM100_PUSH_DISPATCH", 1) != 0 and get_env<int>("DG_SM100_STATIC_SLOTS", 1) != 0;
    const int block_n = half_n ? 64 : 128;
    const int num_epilogue_threads_used = half_n ? 128 : num_epilogue_threads;
    // L1 K block: FP4 x FP4 uses 512 (two 128 B swizzle atoms per stage, 6 stages per L1 task; the per-stage pipeline overhead,
    // not the bytes, bounds a task), FP8 x FP4 uses 256 (two atoms of 8-bit rows). L2 (K = intermediate) uses the largest of
    // 512 / 256 / 128 dividing it, capped by the L1 block.
    const int block_k = (fp4_acts and get_env<int>("DG_SM100_L1_BLOCK_K", 512) == 512) ? 512 : 256;
    int block_k_l2 = block_k;
    while (block_k_l2 > 128 and intermediate_hidden % block_k_l2 != 0)
        block_k_l2 /= 2;
    DG_HOST_ASSERT(intermediate_hidden % block_k_l2 == 0 and hidden % block_k == 0);
    const int load_block_m = block_m / 2;
    const int load_block_n = block_n;
    const auto [sf_block_m, sf_block_n] = SM100ArchSpec::get_sf_uttcp_aligned_block_sizes(block_m, block_n, MmaKind::MXFP8FP4);
    const int num_max_pool_tokens = layout::get_num_max_pool_tokens(
        num_ranks, num_max_tokens_per_rank, num_topk, num_experts_per_rank);
    // NOTES: FP8 activations and FP4 weights (unpacked to 8-bit in smem) both use 128B swizzle;
    //        packed FP4 x FP4 tiles are 128 bytes per BLOCK_K = 256 row and also use 128B swizzle
    const int swizzle_acts_mode = 128;
    const int swizzle_weights_mode = 128;

    // Waves
    const int num_sms = device_runtime->get_num_sms();
    const int num_experts_per_wave = get_num_experts_per_wave_for_mega_moe(
        num_experts_per_rank, num_tokens, num_topk,
        intermediate_hidden, block_m, block_n, num_sms);

    // Thread layout
    const int num_dispatch_threads = 128;
    const int num_non_epilogue_threads = 128;

    // Pipeline
    const auto [num_stages, smem_size] = get_pipeline_config_for_mega_moe(
        SM100ArchSpec::smem_capacity,
        num_experts, hidden,
        block_m, block_n, block_k, store_block_m,
        sf_block_m, sf_block_n,
        num_dispatch_threads / 32, num_epilogue_threads_used / 32,
        fp4_acts, sf_vec_size);

    const auto config = MegaMoEConfig {
        block_m, block_n, block_k,
        load_block_m, load_block_n, store_block_m,
        sf_block_m, sf_block_n,
        num_max_pool_tokens, num_padded_sf_pool_tokens,
        swizzle_acts_mode, swizzle_weights_mode,
        num_experts_per_wave,
        block_k_l2,
        num_stages, smem_size,
        num_dispatch_threads, num_non_epilogue_threads, num_epilogue_threads_used
    };

    // Print configs for the first time
    if (get_env<int>("DG_JIT_DEBUG") or get_env<int>("DG_PRINT_CONFIGS")) {
        const auto key = fmt::format(
            "MegaMoEConfig(num_ranks={}, num_experts={}, hidden={}, intermediate_hidden={}, num_max_tokens_per_rank={}, num_tokens={}, num_topk={}, fp4_acts={}, sf_vec_size={})",
            num_ranks, num_experts, hidden, intermediate_hidden, num_max_tokens_per_rank, num_tokens, num_topk, fp4_acts, sf_vec_size);
        static std::unordered_set<std::string> printed;
        if (printed.count(key) == 0) {
            std::cout << key << ": " << config << std::endl;
            printed.insert(key);
        }
    }
    return config;
}
} // namespace deep_gemm
