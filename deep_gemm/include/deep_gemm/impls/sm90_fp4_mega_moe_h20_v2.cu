/**
 * H20 (SM90) decode MegaMoE, the SM120 kernel's dataflow (sm120_fp4_mega_moe.cu) on Hopper: MXFP4 weights x FP8
 * activations, EP over NVLink P2P, one persistent kernel per rank with several independent CTAs per SM.
 * Dataflow: routing counts -> dispatch (FP8 rows + K128 fp32 scales pushed to the owners' expert pools) -> FC1 +
 * SwiGLU (swap-AB mma.sync m16n8k32 e4m3) -> FP8 intermediate (UE8M0 scale per 128) -> FC2 -> bf16 partials pushed
 * back to the source rank -> sum over the top-k. Epoch-tagged flags, no cross-rank barriers.
 *
 * Weights: the fused MXFP4 dense tiles of deep_gemm.transform_mxfp4_weights_for_mega_moe_fused, (E, N/256, K/128,
 * 256 rows, 80 B): 64 B FP4 in RF fragment order + word transpose (16 B chunk c = word c of the four K32 steps),
 * bytes 64..67 the per-K32 relative scale index of the 128-entry LUT (fp4_fused_dequant.cuh); W13 rows interleave
 * 8 gate / 8 up, so a 16-row MMA block holds 8 SwiGLU pairs (acc rows g / g+8); the per-row factor 2^e_ref is applied
 * in the epilogue. The m16n8k32 A fragment of lane (g, c) for K32 step s is exactly word s of chunk c of rows g, g+8,
 * decoded by `dq` (prmt LUT, 7 ALU ops per 8 values).
 * A work item is one 256-row weight tile x one tile of 8, 16 or 32 tokens of one local expert. CTA = 2 math warpgroups + 1
 * producer warp, H20V2_CPS CTAs per SM: the producer streams the tile's K128 blocks (20 KB each, cp.async.bulk) into a
 * ring of H20V2_STAGES slots (8 tokens) or 3 slots (16/32 tokens) together with the K128 blocks of the item's token rows (8-row 2D TMA boxes, 128B
 * swizzle = the wgmma B operand; the rows are first compacted per expert); warpgroup w
 * decodes rows 128w..128w+127 (two m64 tiles) and runs RS wgmma m64n8/16/32k32 per K128 block. 16-row block
 * b = 8w + 4j + (warp % 4) of m64 tile j: L1 output columns 8b..8b+7 (the item's 128 = one FC2 input scale group).
 *
 * Two-node EP16 (H20V2_GIN=1, NCCL Device API; window layout of layout/h20_ep16_gin.cuh): every rank first puts its T
 * own rows (FP8 x, K128 scales, global top-k ids / weights) to its rail peer (same local GPU of the other node) with
 * one GIN put; the launch then runs over 2T rows (own [0, T), the peer's [T, 2T) read from the NIC receive region)
 * with every top-k id mapped to this node's experts (-1 when on the other node). The combine puts each peer row's
 * partial sum back (signal 1 + row) and adds the peer's partial of each own row before writing y.
 */
#include <climits>
#include <cstddef>
#include <numeric>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <cstdint>
#include <cstring>
#include <vector>

#include <deep_gemm/layout/h20_ep16_gin.cuh>
#include <deep_gemm/quantization/fp4_fused_dequant.cuh>

#ifndef H20V2_GIN
#define H20V2_GIN 0
#endif
// GIN code is device-pass only: NCCL's device headers do not compile in nvcc's host pass
#if H20V2_GIN && defined(__CUDA_ARCH__)
#define H20V2_GIN_DEVICE 1
#include <nccl_device.h>
#else
#define H20V2_GIN_DEVICE 0
#endif

#define CHECK_CUDA(x)                                                                      \
    do {                                                                                   \
        cudaError_t e_ = (x);                                                              \
        TORCH_CHECK(e_ == cudaSuccess, "CUDA error: ", cudaGetErrorString(e_), " @ ", #x); \
    } while (0)

#ifndef H20V2_CPS
#define H20V2_CPS 2  // CTAs per SM
#endif
#ifndef H20V2_STAGES
#define H20V2_STAGES 4  // smem ring slots (one K128 block of a weight tile + of the 8 token rows each)
#endif

// Preserve n8 scale prefetch and release the ring slot as soon as its MMA retires.
#ifndef H20V2_SMALL_PIPE
#define H20V2_SMALL_PIPE 1
#endif

#ifndef H20V2_QOQ
#define H20V2_QOQ 0  // QServe W4A8 (QoQ): uint4 codes + per (row, K128) zero point z / scale s2, int8 activations
#endif
#ifndef H20V2_DIRECT
#define H20V2_DIRECT 1  // every CTA polls the peers' flags itself (no poller CTA republishing on a local word)
#endif
#ifndef H20V2_NOFENCE
#define H20V2_NOFENCE 1  // CTAs that pushed no rows skip the system fence after the dispatch
#endif
#ifndef H20V2_STAMPS
#define H20V2_STAMPS 0  // phase stamps compiled in (the stamps argument is honoured only then)
#endif
#ifndef H20V2_RTAG
#define H20V2_RTAG 1  // routing counts carry the epoch in their high half: no fence / flag, the readers poll the counts
#endif
#ifndef H20V2_LAG
#define H20V2_LAG 2  // FC1 / FC2 interleave distance in CTA waves of FC1 items (0: every FC1 item first)
#endif
#ifndef H20V2_PFL2
#define H20V2_PFL2 0  // weight blocks of the first item pulled into L2 beyond the ring while the rows are in flight (0: the ring only)
#endif

constexpr int kWarps = 8;  // math warps; warp kWarps is the weight producer
constexpr int kMathThreads = kWarps * 32;
constexpr int kThreads = kMathThreads + 64;  // + the producer warp (kWarps) and the epilogue warp (kWarps + 1)
constexpr int kBlkBytes = 256 * 80;                // one K128 block of a weight tile
constexpr int kNbPerWarp = 2;
constexpr int kRowsPerItem = kWarps * kNbPerWarp * 16;  // 256 = one packed weight tile
constexpr int kTile = 8;
constexpr int kMaxNt = 8;
constexpr int kMaxWorld = 16;
constexpr int kMaxEl = 128;
constexpr int kMaxKb = 64;  // K <= 8192
constexpr int kTopkMax = 8;
constexpr uint64_t kSpinNs = 30000000000ull;

constexpr int kErrDispatchWait = 1, kErrL1Wait = 2, kErrCombineWait = 3, kErrRouteWait = 4;
constexpr int kCtrDispatch = 0, kCtrQueue = 1, kCtrL2Done = 2, kCtrErr = 3, kCtrExit = 4, kCtrEpoch = 5;
constexpr int kCtrCompact = 6;  // CTAs done compacting the pool rows
constexpr int kCtrFlag = 8, kCtrL1 = 16;
// Counter regions are sized from the caller's token capacity, not a fixed tile ceiling.
constexpr int kCtrTileX = kCtrL1 + kMaxEl;
constexpr int kMaxGinCtx = 8;
// GIN counter offsets relative to Args::ctr_row_done (even-aligned for uint64_t gin_cum):
// [0..15]: uint64_t gin_cum[8]; [16..23]: ctr_in_send[8]; [24]: ctr_in_rdy; [32..39]: ctr_out_send[8];
// [40..47]: ctr_out_rdy[8]; [48..48 + W*EL): ctr_slot[W*EL].
constexpr int kGinOffCum = 0, kGinOffInSend = 16, kGinOffInRdy = 24, kGinOffOutSend = 32, kGinOffOutRdy = 40, kGinOffSlot = 48;


// a pool row: H E4M3 values, H/128 fp32 scales, then 16 bytes: int source token*8 + k, float top-k weight
// pool row: x, K128 scales (QoQ: + K128 sums of the int8 x), 16 B meta
__host__ __device__ __forceinline__ int pool_rx(int H) { return H + H / 32 + (H20V2_QOQ ? H / 32 : 0) + 16; }

struct Peers {
    uint8_t *pool[kMaxWorld];        // [EL][W][TCAP] pool rows (dest-owned)
    int *recv_flag[kMaxWorld];       // [W] epoch
    __nv_bfloat16 *comb[kMaxWorld];  // [TCAP][TOPK][H] (src-owned)
    int *comb_flag[kMaxWorld];       // [W] epoch
    int *route[kMaxWorld];           // [2][W][EL] by epoch parity (dest-owned)
    int *route_flag[kMaxWorld];      // [W] epoch
};

struct Args {
    const uint8_t *x;          // [T][H] E4M3 (QoQ: int8)
    const __nv_bfloat16 *xb;   // QoQ, EP8: [T][H] bf16 input quantised here (per token int8; x / x_sf unused)
    const float *x_sf;         // [T][H/128]
    const int64_t *topk_ids;   // [T][TOPK] global expert ids (< 0: padding)
    const float *topk_w;       // [T][TOPK]
    __nv_bfloat16 *out;        // [T][H]
    const uint8_t *w13, *w2;   // fused dense tiles
    const float *rs13, *rs2;   // [EL][2I], [EL][H] per-row factors
    uint8_t *inter;            // [EL][W*TCAP][I] E4M3
    float *inter_s;            // [EL][W*TCAP][I/128]
    uint8_t *xd;               // [EL][W*TCAP][H] E4M3: the pool rows compacted per expert (expert-local token order)
    float *xsd;                // [EL][W*TCAP][H/128]
    int *xsumd;                // QoQ [EL][W*TCAP][H/128]: per K128 sum of the int8 x (zero-point term)
    int *inter_sum;            // QoQ [EL][W*TCAP][I/128]: per K128 sum of the int8 FC2 input
    int4 *tinfo;               // [EL][W*TCAP]: source rank, source token*8 + k, top-k weight bits
    int *ctr;
    unsigned long long *stamps;
    Peers peers;
    int T, H, I, EL, W, TOPK, TCAP, rank;
    int Town;                  // EP16: own rows (T = 2 Town: own + the rail peer's); EP8: T
    int ctr_row_done;  // occupy the padding after Town; preserve the original parameter offsets
    deep_gemm::H20Ep16Gin gin; // EP16 NIC window (H20V2_GIN)
    float clamp;
    int tokens_per_expert;  // occupy the original trailing padding
};
static_assert(offsetof(Args, gin) == offsetof(Args, Town) + 8);
static_assert(sizeof(Args) == offsetof(Args, clamp) + 8);

__device__ __forceinline__ uint64_t gtime() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
__device__ __forceinline__ int ld_acquire_sys(const int *p) {
    int v;
    asm volatile("ld.acquire.sys.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ int ld_acquire_gpu(const int *p) {
    int v;
    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint4 ld_cg_u4(const void *p) {
    uint4 r;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
__device__ __forceinline__ long long ld_cg_i64(const void *p) {
    long long r;
    asm volatile("ld.global.cg.s64 %0, [%1];" : "=l"(r) : "l"(p));
    return r;
}
__device__ __forceinline__ float ld_cg_f32(const void *p) {
    float r;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(r) : "l"(p));
    return r;
}
__device__ __forceinline__ void st_flag(int *p, int v) { *reinterpret_cast<volatile int *>(p) = v; }
__device__ __forceinline__ bool wait_ge(const int *p, int v, bool sys) {
    const uint64_t t0 = gtime();
    while ((sys ? ld_acquire_sys(p) : ld_acquire_gpu(p)) < v)
        if (gtime() - t0 > kSpinNs) return false;
    return true;
}
// one CTA polls every peer's flag (a thread per peer) and republishes on a local word the others wait on
__device__ __forceinline__ bool wait_peers(const int *flags, int W, int epoch, int *local, bool poller) {
    if (H20V2_DIRECT) return int(threadIdx.x) >= W || wait_ge(flags + threadIdx.x, epoch, true);
    if (!poller) return threadIdx.x != 0 || wait_ge(local, epoch, false);
    if (threadIdx.x >= 32) return true;
    bool ok = true;
    if (int(threadIdx.x) < W) ok = wait_ge(flags + threadIdx.x, epoch, true);
    if (__all_sync(0xffffffffu, ok) && threadIdx.x == 0) atomicExch(local, epoch);
    return ok;
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
    return r;
}
// one packed word (RF order, braided) -> E4M3 bytes of K 4c..4c+3 (x) and 16+4c.. (y), the K32 group's scale folded in
__device__ __forceinline__ uint2 dq(uint32_t p, uint2 lut) {
    const uint32_t m = p & 0x77777777u;
    uint32_t hi = prmt(lut.x, lut.y, m), lo = prmt(lut.x, lut.y, m >> 16);
    asm("lop3.b32 %0, %0, %1, 0x80808080, 0xf8;" : "+r"(hi) : "r"(p));
    asm("lop3.b32 %0, %0, %1, 0x80808080, 0xf8;" : "+r"(lo) : "r"(p << 4));
    return make_uint2(hi, lo);
}
__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint4 ldcs4(const void *p) {
    uint4 r;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
__device__ __forceinline__ uint32_t ldcs1(const void *p) {
    uint32_t r;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(r) : "l"(p));
    return r;
}

__device__ __forceinline__ uint32_t smem_u32(const void *p) { return uint32_t(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void bar_init(uint64_t *b, int n) {
    asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(smem_u32(b)), "r"(n));
}
__device__ __forceinline__ void bar_arrive(uint64_t *b) {
    asm volatile("mbarrier.arrive.shared.b64 _, [%0];" ::"r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void bar_wait(uint64_t *b, uint32_t ph) {
    asm volatile("{\n .reg .pred P;\n W: mbarrier.try_wait.parity.shared.b64 P, [%0], %1;\n @!P bra W;\n}" ::"r"(smem_u32(b)),
                 "r"(ph) : "memory");
}
__device__ __forceinline__ void bulk_g2s(void *dst, const void *src, uint32_t bytes, uint64_t *b) {
    asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(smem_u32(b)), "r"(bytes) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
                     smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(b)) : "memory");
}
// the math warps only (the producer warp runs ahead on the item queue)
__device__ __forceinline__ void math_sync() { asm volatile("bar.sync 1, %0;" ::"n"(kMathThreads) : "memory"); }
__device__ __forceinline__ void fence_r(uint32_t &r) { asm volatile("" : "+r"(r)::"memory"); }
__device__ __forceinline__ void fence_f(float &r) { asm volatile("" : "+f"(r)::"memory"); }
__device__ __forceinline__ void fence_f(int &r) { asm volatile("" : "+r"(r)::"memory"); }
__device__ __forceinline__ void wgmma_rs(float (&d)[4], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 1, 1, 1;\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
// QoQ: u8 weight codes x s8 activations -> s32
__device__ __forceinline__ void wgmma_rs(int (&d)[4], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k32.s32.u8.s8 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 1;\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
__device__ __forceinline__ void wgmma_rs_first(int (&d)[4], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k32.s32.u8.s8 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 0;\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
// D = A B (the accumulator input is ignored: no zeroing moves)
__device__ __forceinline__ void wgmma_rs_first(float (&d)[4], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 0, 1, 1;\n"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
__device__ __forceinline__ void wgmma_rs(int (&d)[8], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k32.s32.u8.s8 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1;\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
__device__ __forceinline__ void wgmma_rs_first(int (&d)[8], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k32.s32.u8.s8 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 0;\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
__device__ __forceinline__ void wgmma_rs(float (&d)[8], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1;\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
__device__ __forceinline__ void wgmma_rs_first(float (&d)[8], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 0, 1, 1;\n"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
#define DG_O4(c, d, b) c(d[(b) + 0]), c(d[(b) + 1]), c(d[(b) + 2]), c(d[(b) + 3])
#define DG_O12(c, d) DG_O4(c, d, 0), DG_O4(c, d, 4), DG_O4(c, d, 8)
#define DG_O16(c, d) DG_O12(c, d), DG_O4(c, d, 12)
#define DG_O20(c, d) DG_O16(c, d), DG_O4(c, d, 16)
#define DG_O24(c, d) DG_O20(c, d), DG_O4(c, d, 20)
#define DG_O28(c, d) DG_O24(c, d), DG_O4(c, d, 24)
#define DG_O32(c, d) DG_O28(c, d), DG_O4(c, d, 28)

__device__ __forceinline__ void wgmma_rs(int (&d)[12], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k32.s32.u8.s8 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, 1;\n"
                 : DG_O12("+r", d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
__device__ __forceinline__ void wgmma_rs_first(int (&d)[12], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k32.s32.u8.s8 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, 0;\n"
                 : DG_O12("=r", d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
__device__ __forceinline__ void wgmma_rs(float (&d)[12], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, 1, 1, 1;\n"
                 : DG_O12("+f", d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
__device__ __forceinline__ void wgmma_rs_first(float (&d)[12], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, 0, 1, 1;\n"
                 : DG_O12("=f", d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
__device__ __forceinline__ void wgmma_rs(int (&d)[16], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k32.s32.u8.s8 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1;\n"
                 : DG_O16("+r", d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
__device__ __forceinline__ void wgmma_rs_first(int (&d)[16], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k32.s32.u8.s8 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 0;\n"
                 : DG_O16("=r", d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
__device__ __forceinline__ void wgmma_rs(float (&d)[16], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1;\n"
                 : DG_O16("+f", d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
__device__ __forceinline__ void wgmma_rs_first(float (&d)[16], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 0, 1, 1;\n"
                 : DG_O16("=f", d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
__device__ __forceinline__ void wgmma_rs(float (&d)[20], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n40k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, {%20,%21,%22,%23}, %24, 1, 1, 1;\n"
                 : DG_O20("+f", d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
__device__ __forceinline__ void wgmma_rs_first(float (&d)[20], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n40k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, {%20,%21,%22,%23}, %24, 0, 1, 1;\n"
                 : DG_O20("=f", d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
__device__ __forceinline__ void wgmma_rs(int (&d)[24], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n48k32.s32.u8.s8 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, 1;\n"
                 : DG_O24("+r", d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
__device__ __forceinline__ void wgmma_rs_first(int (&d)[24], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n48k32.s32.u8.s8 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, 0;\n"
                 : DG_O24("=r", d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
__device__ __forceinline__ void wgmma_rs(float (&d)[24], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n48k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, 1, 1, 1;\n"
                 : DG_O24("+f", d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
__device__ __forceinline__ void wgmma_rs_first(float (&d)[24], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n48k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, 0, 1, 1;\n"
                 : DG_O24("=f", d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
__device__ __forceinline__ void wgmma_rs(float (&d)[28], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n56k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27}, {%28,%29,%30,%31}, %32, 1, 1, 1;\n"
                 : DG_O28("+f", d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
__device__ __forceinline__ void wgmma_rs_first(float (&d)[28], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n56k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27}, {%28,%29,%30,%31}, %32, 0, 1, 1;\n"
                 : DG_O28("=f", d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
__device__ __forceinline__ void wgmma_rs(int (&d)[32], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.s32.u8.s8 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, 1;\n"
                 : DG_O32("+r", d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
__device__ __forceinline__ void wgmma_rs_first(int (&d)[32], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.s32.u8.s8 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, 0;\n"
                 : DG_O32("=r", d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
__device__ __forceinline__ void wgmma_rs(float (&d)[32], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, 1, 1, 1;\n"
                 : DG_O32("+f", d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
__device__ __forceinline__ void wgmma_rs_first(float (&d)[32], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, 0, 1, 1;\n"
                 : DG_O32("=f", d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
// Hopper s32.u8.s8 lacks native N=40/56: issue 32 + 8 (NT=5) and 32 + 24 (NT=7) sharing the register A operand.
__device__ __forceinline__ void wgmma_step(int (&d)[20], const uint32_t (&a)[4], uint64_t desc, uint64_t desc2) {
    wgmma_rs(reinterpret_cast<int (&)[16]>(d[0]), a, desc);
    wgmma_rs(reinterpret_cast<int (&)[4]>(d[16]), a, desc2);
}
__device__ __forceinline__ void wgmma_step_first(int (&d)[20], const uint32_t (&a)[4], uint64_t desc, uint64_t desc2) {
    wgmma_rs_first(reinterpret_cast<int (&)[16]>(d[0]), a, desc);
    wgmma_rs_first(reinterpret_cast<int (&)[4]>(d[16]), a, desc2);
}
__device__ __forceinline__ void wgmma_step(int (&d)[28], const uint32_t (&a)[4], uint64_t desc, uint64_t desc2) {
    wgmma_rs(reinterpret_cast<int (&)[16]>(d[0]), a, desc);
    wgmma_rs(reinterpret_cast<int (&)[12]>(d[16]), a, desc2);
}
__device__ __forceinline__ void wgmma_step_first(int (&d)[28], const uint32_t (&a)[4], uint64_t desc, uint64_t desc2) {
    wgmma_rs_first(reinterpret_cast<int (&)[16]>(d[0]), a, desc);
    wgmma_rs_first(reinterpret_cast<int (&)[12]>(d[16]), a, desc2);
}
template <typename T, int N>
__device__ __forceinline__ void wgmma_step(T (&d)[N], const uint32_t (&a)[4], uint64_t desc, uint64_t) {
    wgmma_rs(d, a, desc);
}
template <typename T, int N>
__device__ __forceinline__ void wgmma_step_first(T (&d)[N], const uint32_t (&a)[4], uint64_t desc, uint64_t) {
    wgmma_rs_first(d, a, desc);
}

__host__ __device__ constexpr int stages_for(int nt, bool compact) {
    if (nt <= 1) return H20V2_STAGES;
    if (nt <= 3) return 3;
    if (nt == 4) return 7;
    if (nt == 5) return 6;
    if (nt == 6) return compact ? 6 : 5;
    if (nt == 7) return 5;
    return compact ? 5 : 4;
}
__host__ __device__ constexpr int wblk_for(int nt, bool compact) {
    return 256 * (nt <= 2 ? 80 : (compact ? 68 : 80));
}
__host__ __device__ constexpr int stage_bytes_for(int nt, bool compact) {
    return wblk_for(nt, compact) + nt * 1024;
}
__host__ __device__ constexpr int dyn_smem_for(int nt, bool compact) {
    return stages_for(nt, compact) * stage_bytes_for(nt, compact);
}
// K-major 128B-swizzled B tile (8 token rows of 128 B per K128 block, blocks 1 KB apart)
__device__ __forceinline__ uint64_t b_desc(const void *p) {
    return uint64_t((smem_u32(p) >> 4) & 0x3fff) | (uint64_t(1024 >> 4) << 32) | (uint64_t(1) << 62);
}

__device__ __forceinline__ void expect_tx(uint64_t *b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_nx(void *dst, const void *src, uint32_t bytes, uint64_t *b) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
                     smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void tma_2d(void *dst, const CUtensorMap *tm, int c0, int c1, uint64_t *b) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(
                     smem_u32(dst)), "l"(tm), "r"(c0), "r"(c1), "r"(smem_u32(b)) : "memory");
}

// warpgroup GEMM over one 256-row item: fin[j] = rows 128*wg + 64*j + 16*(warp % 4) + {g, g+8}, tokens 2c, 2c+1.
// Consumes KB ring stages (weights + B block; stage counter st, advanced by KB), releasing each once its weight words
// are in registers and its wgmmas are done. xs: the item's 8 token scale rows (stride KB); QoQ: xq the 8 tokens'
// K128 sums (stride KB), fin += (acc - z * sum) * s2 * scale per K128 block (z, s2: bytes 64 / 65 of the row).
template <int NT, bool Compact>
__device__ __forceinline__ void item_gemm(float (&fin)[NT][2][4], int KB, const uint8_t *ring, uint64_t *full,
                                          uint64_t *empty, int &st, const float *xs, const int *xq, const uint2 *lut,
                                          int warp, int lane) {
    constexpr int kStages = stages_for(NT, Compact);
    constexpr int kWBlk = wblk_for(NT, Compact);
    constexpr int kStageBytes = stage_bytes_for(NT, Compact);
    constexpr int kRowGroups = (NT <= 2 || (!H20V2_GIN && NT == 4)) ? 2 : 1;
    const int g = lane / 4, c = lane % 4, wg = warp / 4, wi = warp % 4;
#pragma unroll
    for (int sub = 0; sub < NT; ++sub)
        for (int j = 0; j < 2; ++j)
            for (int i = 0; i < 4; ++i) fin[sub][j][i] = 0.f;
    const float *early_xs = xs + (2 * c) * KB;
#if H20V2_QOQ
    const int *early_xq = xq + (2 * c) * KB;
#endif
    const uint32_t row_off = (wg * 128 + wi * 16 + g) * 80;  // + j * 64 rows; + 8 rows
    const char *lutb = reinterpret_cast<const char *>(lut);
    int d = st % kStages;
    uint32_t ph = (st / kStages) & 1;
#pragma unroll 1
    for (int kb = 0; kb < KB; ++kb, ++st) {
        // For n8, issue scale reads before the ring wait and MMA so their latency overlaps compute.
        float early_sc0 = 0.f, early_sc1 = 0.f;
#if H20V2_QOQ
        int early_sx0 = 0, early_sx1 = 0;
#endif
        if constexpr (NT == 1 && H20V2_SMALL_PIPE) {
            early_sc0 = __ldg(early_xs), early_sc1 = __ldg(early_xs + KB);
            ++early_xs;
#if H20V2_QOQ
            early_sx0 = __ldg(early_xq), early_sx1 = __ldg(early_xq + KB);
            ++early_xq;
#endif
        }
        bar_wait(full + d, ph);
        const uint8_t *sl = ring + d * kStageBytes;
#pragma unroll
        for (int row_base = 0; row_base < 2; row_base += kRowGroups) {
            uint4 w[kRowGroups][2];
            uint32_t sw[kRowGroups][2];
#pragma unroll
            for (int j = 0; j < kRowGroups; ++j) {
                if constexpr (Compact) {
                    const int row = wg * 128 + wi * 16 + g + (row_base + j) * 64;
                    w[j][0] = *reinterpret_cast<const uint4 *>(sl + row * 64 + c * 16);
                    w[j][1] = *reinterpret_cast<const uint4 *>(sl + (row + 8) * 64 + c * 16);
                    const auto *indices = reinterpret_cast<const uint32_t *>(sl + 256 * 64);
                    sw[j][0] = indices[row];
                    sw[j][1] = indices[row + 8];
                } else {
                    const uint8_t *r0 = sl + row_off + (row_base + j) * 64 * 80;
                    w[j][0] = *reinterpret_cast<const uint4 *>(r0 + c * 16);
                    w[j][1] = *reinterpret_cast<const uint4 *>(r0 + 640 + c * 16);
                    sw[j][0] = *reinterpret_cast<const uint32_t *>(r0 + 64);
                    sw[j][1] = *reinterpret_cast<const uint32_t *>(r0 + 704);
                }
            }
            uint32_t af[kRowGroups][4][4];
#pragma unroll
            for (int j = 0; j < kRowGroups; ++j)
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint32_t x0 = q == 0 ? w[j][0].x : q == 1 ? w[j][0].y : q == 2 ? w[j][0].z : w[j][0].w;
                    const uint32_t x1 = q == 0 ? w[j][1].x : q == 1 ? w[j][1].y : q == 2 ? w[j][1].z : w[j][1].w;
#if H20V2_QOQ
                    // high nibbles: K 4c..4c+3, low nibbles: K 16+4c..; the u8 codes go to the IGMMA as they are
                    af[j][q][0] = (x0 >> 4) & 0x0f0f0f0fu, af[j][q][1] = (x1 >> 4) & 0x0f0f0f0fu;
                    af[j][q][2] = x0 & 0x0f0f0f0fu, af[j][q][3] = x1 & 0x0f0f0f0fu;
#else
                    // scale bytes hold the LUT index x 8 (byte offset of its uint2 entry; see h20_v2.py)
                    const uint2 d0 = dq(x0, *reinterpret_cast<const uint2 *>(lutb + __byte_perm(sw[j][0], 0u, 0x4440u + q)));
                    const uint2 d1 = dq(x1, *reinterpret_cast<const uint2 *>(lutb + __byte_perm(sw[j][1], 0u, 0x4440u + q)));
                    af[j][q][0] = d0.x, af[j][q][1] = d1.x, af[j][q][2] = d0.y, af[j][q][3] = d1.y;
#endif
                }
#if H20V2_QOQ
            int acc[kRowGroups][4 * NT];
#else
            float acc[kRowGroups][4 * NT];
#endif
#pragma unroll
            for (int j = 0; j < kRowGroups; ++j)
#pragma unroll
                for (int q = 0; q < 4; ++q)
#pragma unroll
                    for (int i = 0; i < 4; ++i) fence_r(af[j][q][i]);
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            const uint64_t desc = b_desc(sl + kWBlk);
            const uint64_t desc2 = NT > 4 ? b_desc(sl + kWBlk + 4 * 1024) : 0;
#pragma unroll
            for (int j = 0; j < kRowGroups; ++j) wgmma_step_first(acc[j], af[j][0], desc, desc2);
#pragma unroll
            for (int q = 1; q < 4; ++q)
#pragma unroll
                for (int j = 0; j < kRowGroups; ++j) wgmma_step(acc[j], af[j][q], desc + uint64_t(q * 2), desc2 + uint64_t(q * 2));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
#pragma unroll
            for (int j = 0; j < kRowGroups; ++j)
#pragma unroll
                for (int i = 0; i < 4 * NT; ++i) fence_f(acc[j][i]);
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
#pragma unroll
            for (int j = 0; j < kRowGroups; ++j)
#pragma unroll
                for (int i = 0; i < 4 * NT; ++i) fence_f(acc[j][i]);
            // Keep register-source operands live until the asynchronous MMA has retired.
#pragma unroll
            for (int j = 0; j < kRowGroups; ++j)
#pragma unroll
                for (int q = 0; q < 4; ++q)
#pragma unroll
                    for (int i = 0; i < 4; ++i) fence_r(af[j][q][i]);
            if (row_base + kRowGroups == 2 && (H20V2_GIN || NT != 2) && H20V2_SMALL_PIPE) {
                // All shared-memory operands for this K128 block are retired; release the ring slot immediately.
                __syncwarp();
                if (lane == 0) bar_arrive(empty + d);
                if (++d == kStages) d = 0, ph ^= 1u;
            }
#pragma unroll
            for (int sub = 0; sub < NT; ++sub) {
                const float *xs0 = xs + (sub * kTile + 2 * c) * KB + kb;
                const float sc0 = NT == 1 && H20V2_SMALL_PIPE ? early_sc0 : __ldg(xs0);
                const float sc1 = NT == 1 && H20V2_SMALL_PIPE ? early_sc1 : __ldg(xs0 + KB);
#if H20V2_QOQ
                const int *xq0 = xq + (sub * kTile + 2 * c) * KB + kb;
                const int sx0 = NT == 1 && H20V2_SMALL_PIPE ? early_sx0 : __ldg(xq0);
                const int sx1 = NT == 1 && H20V2_SMALL_PIPE ? early_sx1 : __ldg(xq0 + KB);
#endif
#pragma unroll
                for (int j = 0; j < kRowGroups; ++j) {
#if H20V2_QOQ
                    const int z0 = (sw[j][0] >> 8) & 0xff, z1 = (sw[j][1] >> 8) & 0xff;
                    const float s0 = float(sw[j][0] & 0xff), s1 = float(sw[j][1] & 0xff);
                    fin[sub][row_base + j][0] += float(acc[j][sub * 4] - z0 * sx0) * (s0 * sc0);
                    fin[sub][row_base + j][1] += float(acc[j][sub * 4 + 1] - z0 * sx1) * (s0 * sc1);
                    fin[sub][row_base + j][2] += float(acc[j][sub * 4 + 2] - z1 * sx0) * (s1 * sc0);
                    fin[sub][row_base + j][3] += float(acc[j][sub * 4 + 3] - z1 * sx1) * (s1 * sc1);
#else
                    fin[sub][row_base + j][0] += acc[j][sub * 4] * sc0;
                    fin[sub][row_base + j][1] += acc[j][sub * 4 + 1] * sc1;
                    fin[sub][row_base + j][2] += acc[j][sub * 4 + 2] * sc0;
                    fin[sub][row_base + j][3] += acc[j][sub * 4 + 3] * sc1;
#endif
                }
            }
        }
        if constexpr (!((H20V2_GIN || NT != 2) && H20V2_SMALL_PIPE)) {
            __syncwarp();
            if (lane == 0) bar_arrive(empty + d);
            if (++d == kStages) d = 0, ph ^= 1u;
        }
    }
}

struct Map {
    int cnt[H20V2_GIN ? 8 : kMaxWorld][kMaxEl];
    int ne[kMaxEl];
    int tok_prefix[kMaxEl + 1];
    int tiles_prefix[kMaxEl + 1];
    int lag;
};

// the expert whose [prefix[el], prefix[el + 1]) holds v (binary search over EL + 1 ascending entries)
__device__ __forceinline__ int find_expert(const int *prefix, int EL, int v) {
    int lo = 0, hi = EL - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (prefix[mid] <= v) lo = mid; else hi = mid - 1;
    }
    return lo;
}

__device__ __forceinline__ void token_src(const Map &m, int el, int j, int W, int &w, int &i) {
    w = 0;
    i = j;
    while (w < W - 1 && i >= m.cnt[w][el]) {
        i -= m.cnt[w][el];
        ++w;
    }
}

// queue order: FC1 of the first `lag` tiles, then FC1 of tile t + lag followed by FC2 of tile t, then the last FC2s
__device__ __forceinline__ void item_decode(int item, int ntiles, int nblk1, int nblk2, int lag, bool &l1, int &tile_g,
                                            int &rb) {
    const int head = lag * nblk1, per = nblk1 + nblk2, mid = (ntiles - lag) * per;
    if (item < head) {
        l1 = true, tile_g = item / nblk1, rb = item % nblk1;
    } else if (item < head + mid) {
        const int t = (item - head) / per, r = (item - head) % per;
        l1 = r < nblk1;
        tile_g = l1 ? t + lag : t;
        rb = l1 ? r : r - nblk1;
    } else {
        const int j = item - head - mid;
        l1 = false, tile_g = ntiles - lag + j / nblk2, rb = j % nblk2;
    }
}
__device__ __forceinline__ int first_item(unsigned block, unsigned grid) { return int(grid - 1u - block); }

#if H20V2_GIN_DEVICE
__device__ __forceinline__ void gin_put_inline(const void *comm, void *win_p, uint32_t node, int ctx, uint64_t dst,
                                               uint64_t src, uint64_t bytes, uint32_t sig) {
    const ncclDevComm &c = *static_cast<const ncclDevComm *>(comm);
    const ncclWindow_t win = static_cast<ncclWindow_t>(win_p);
    ncclGin(c, ctx).put(ncclTeamWorld(c), int(1u - node), win, dst, win, src, bytes,
                        ncclGin_SignalInc{ncclGinSignal_t(sig)});
}
__device__ __forceinline__ bool gin_wait_inline(const void *comm, int ctx, uint32_t sig, uint64_t target) {
    const ncclDevComm &c = *static_cast<const ncclDevComm *>(comm);
    const uint64_t t0 = gtime();
    while (ncclGin(c, ctx).readSignal(ncclGinSignal_t(sig)) < target)
        if (gtime() - t0 > kSpinNs) return false;
    return true;
}
__device__ __noinline__ void gin_put_call(const void *comm, void *win_p, uint32_t node, int ctx, uint64_t dst,
                                          uint64_t src, uint64_t bytes, uint32_t sig) {
    gin_put_inline(comm, win_p, node, ctx, dst, src, bytes, sig);
}
__device__ __noinline__ bool gin_wait_call(const void *comm, int ctx, uint32_t sig, uint64_t target) {
    return gin_wait_inline(comm, ctx, sig, target);
}
#endif

template <int NT, bool Compact, bool WideCounts = false, bool SmallGin = false>
__global__ void __launch_bounds__(kThreads, NT >= 4 ? 1 : H20V2_CPS)
    h20_v2_mega_moe_kernel(Args a, const __grid_constant__ CUtensorMap tm_x, const __grid_constant__ CUtensorMap tm_inter) {
    static_assert(NT >= 1 && NT <= 8, "8..64 tokens per item");
    constexpr int kStages = stages_for(NT, Compact);
    constexpr int kWeightBytes = 256 * (Compact ? 68 : 80);
    constexpr int kWBlk = wblk_for(NT, Compact);
    constexpr int kStageBytes = stage_bytes_for(NT, Compact);
    constexpr int kEbufSlots = NT == 3 ? 1 : 2;
    constexpr int kT = kTile * NT;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int H = a.H, I = a.I, EL = a.EL, W = a.W, TOPK = a.TOPK, TCAP = a.TCAP;
    __shared__ Map m;
    __shared__ int s_item, s_ok, s_epoch;
    __shared__ unsigned long long s_put_t, s_wait_ns;  // EP16 stamps: last combine put issued, own-row wait sum
    __shared__ uint2 s_lut[128];
    __shared__ uint64_t s_full[kStages], s_empty[kStages];
    __shared__ uint64_t s_mfull[2], s_mempty[2];  // item mailbox: producer -> math warps
    __shared__ int s_mail[2];
    // math -> epilogue warp hand-off: L1 [tok][128] fp32 SwiGLU outputs / L2 [tok][256] bf16 partials,
    // the tokens' info and the item (expert, tile, rb | l1 << 16, valid tokens; expert < 0: no more items)
    __shared__ __align__(16) uint8_t s_ebuf[kEbufSlots][kT * kRowsPerItem * 2];
    __shared__ int4 s_einfo[kEbufSlots][kT], s_eitem[kEbufSlots];
    __shared__ uint64_t s_efull[kEbufSlots], s_eempty[kEbufSlots];
    // dynamic: ring of kStages x (weight K128 block | token K128 blocks, 128B swizzle)
    extern __shared__ __align__(1024) uint8_t ring[];

    // stamps (thread 0, globaltimer ns): 0 start 1 dispatched 10 map 2 rows in 3 work end 4 combine flags 5 end;
    // per-CTA sums: 6 FC1 wait 8 B tile 9 GEMM 11 epilogue; 7 items, 12 first item, 13 last item end;
    // EP16: 14 the peer's rows in, 15 the last combine put issued (0: none), 13 the own-row signal wait sum (ns)
    unsigned long long st_[16] = {gtime()};
    if (threadIdx.x < 128) s_lut[threadIdx.x] = deep_gemm::nvfp4::kE2M1AndE8M0RelToFp8Lut[threadIdx.x];
    if (threadIdx.x == 0) {
        s_epoch = *reinterpret_cast<volatile int *>(a.ctr + kCtrEpoch) + 1;
        s_ok = 1;
        s_put_t = s_wait_ns = 0;
        for (int d = 0; d < kStages; ++d) bar_init(s_full + d, 1), bar_init(s_empty + d, kWarps);
        for (int q = 0; q < 2; ++q) bar_init(s_mfull + q, 1), bar_init(s_mempty + q, kWarps);
        for (int q = 0; q < kEbufSlots; ++q) bar_init(s_efull + q, 1), bar_init(s_eempty + q, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    int st = 0;  // weight ring stages issued (producer) / consumed (math warps)
    const int epoch = s_epoch;

    // ---------------- EP16: multi-QP rail exchange overlapped with local-node own-row dispatch
    {
        int *ctr = a.ctr;
        const int RB = (H + H / 32 + TOPK * 12 + 15) & ~15;  // NIC row plus tail padding
        const uint64_t in_send = 0, in_recv = uint64_t(a.gin.max_own) * RB;
        const int nctx_active = H20V2_GIN ? (a.Town >= 16 ? min(min(int(a.gin.num_contexts), kMaxGinCtx), a.Town) : (a.Town > 0 ? 1 : 0)) : 0;
#if H20V2_GIN_DEVICE
        unsigned long long *gin_cum = reinterpret_cast<unsigned long long *>(ctr + a.ctr_row_done + kGinOffCum);
        const auto gin_put_ctx = [&](int ctx, uint64_t dst, uint64_t src, uint64_t bytes, uint32_t sig) {
            if constexpr (NT <= 3)
                gin_put_inline(a.gin.comm, a.gin.win, a.gin.node, ctx, dst, src, bytes, sig);
            else
                gin_put_call(a.gin.comm, a.gin.win, a.gin.node, ctx, dst, src, bytes, sig);
        };
        const auto gin_wait_ctx = [&](int ctx, uint32_t sig, uint64_t target) -> bool {
            if constexpr (NT <= 3)
                return gin_wait_inline(a.gin.comm, ctx, sig, target);
            else
                return gin_wait_call(a.gin.comm, ctx, sig, target);
        };
        if constexpr (SmallGin) {
            // Exact main multi-warp burst copy across CTAs 0..n_in_ctas-1, using GPU-L2 counter + single system fence!
            const int nx = a.Town * (H / 16), nsf = a.Town * (H / 128), nk = a.Town * TOPK;
            const int nitems = nx + nsf + 2 * nk, gthreads = int(gridDim.x * blockDim.x);
            const int gtid = int(blockIdx.x * blockDim.x + threadIdx.x);
            const int nwarps = (min(nitems, gthreads) + 31) / 32;
            if (gtid / 32 < nwarps) {
                for (int i = gtid; i < nitems; i += gthreads) {
                    if (i < nx) {
                        const int t = i / (H / 16), q = i % (H / 16);
                        reinterpret_cast<uint4 *>(a.gin.base + in_send + uint64_t(t) * RB)[q] =
                            __ldg(reinterpret_cast<const uint4 *>(a.x + size_t(t) * H) + q);
                    } else if (i < nx + nsf) {
                        const int j = i - nx, t = j / (H / 128), q = j % (H / 128);
                        reinterpret_cast<float *>(a.gin.base + in_send + uint64_t(t) * RB + H)[q] = __ldg(a.x_sf + j);
                    } else if (i < nx + nsf + nk) {
                        const int j = i - nx - nsf, t = j / TOPK;
                        reinterpret_cast<long long *>(a.gin.base + in_send + uint64_t(t) * RB + H + H / 32)[j % TOPK] =
                            __ldg(reinterpret_cast<const long long *>(a.topk_ids) + j);
                    } else {
                        const int j = i - nx - nsf - nk, t = j / TOPK;
                        reinterpret_cast<float *>(a.gin.base + in_send + uint64_t(t) * RB + H + H / 32 + TOPK * 8)[j % TOPK] =
                            __ldg(a.topk_w + j);
                    }
                }
                __syncwarp();
                if (lane == 0) {
                    __threadfence();
                    int *cnt_p = ctr + a.ctr_row_done + kGinOffInSend;
                    if (atomicAdd(cnt_p, 1) == nwarps - 1) {
                        *cnt_p = 0;
                        __threadfence_system();
                        gin_put_ctx(0, in_recv, in_send, uint64_t(a.Town) * RB, 0);
                    }
                }
                __syncwarp();
            }
        } else {
            const int gw = int(blockIdx.x * (blockDim.x / 32) + warp);
            if (gw >= 1 && gw < 1 + nctx_active * 32) {
                const int sc = (gw - 1) / 32, lw = (gw - 1) % 32;
                const int r0 = sc * a.Town / nctx_active, r1 = (sc + 1) * a.Town / nctx_active;
                const int nrows_s = r1 - r0, nw_s = min(nrows_s, 32);
                if (lw < nw_s) {
                    for (int t = r0 + lw; t < r1; t += nw_s) {
                        uint8_t *dst_row = a.gin.base + in_send + uint64_t(t) * RB;
                        const uint4 *sx4 = reinterpret_cast<const uint4 *>(a.x + size_t(t) * H);
                        uint4 *dx4 = reinterpret_cast<uint4 *>(dst_row);
                        for (int q = lane; q < H / 16; q += 32) dx4[q] = __ldg(sx4 + q);
                        float *dsf = reinterpret_cast<float *>(dst_row + H);
                        const float *ssf = a.x_sf + size_t(t) * (H / 128);
                        for (int q = lane; q < H / 128; q += 32) dsf[q] = __ldg(ssf + q);
                        if (lane < TOPK) {
                            reinterpret_cast<long long *>(dst_row + H + H / 32)[lane] = __ldg(reinterpret_cast<const long long *>(a.topk_ids) + t * TOPK + lane);
                            reinterpret_cast<float *>(dst_row + H + H / 32 + TOPK * 8)[lane] = __ldg(a.topk_w + t * TOPK + lane);
                        }
                    }
                    __syncwarp();
                    if (lane == 0) {
                        if (nw_s == 1) {
                            __threadfence_system();
                            gin_put_ctx(sc, in_recv + uint64_t(r0) * RB, in_send + uint64_t(r0) * RB, uint64_t(nrows_s) * RB, 0);
                        } else {
                            __threadfence();
                            int *cnt_p = ctr + a.ctr_row_done + kGinOffInSend + sc;
                            if (atomicAdd(cnt_p, 1) == nw_s - 1) {
                                *cnt_p = 0;
                                __threadfence_system();
                                gin_put_ctx(sc, in_recv + uint64_t(r0) * RB, in_send + uint64_t(r0) * RB, uint64_t(nrows_s) * RB, 0);
                            }
                        }
                    }
                }
            }
        }
#endif
    // token t (< Town: own, else the rail peer's row t - Town): rows, scales, node-local expert ids, weights
    const uint8_t *peer_rows = a.gin.base + in_recv;
    const auto tok_x = [&](int t) -> const uint8_t * {
        return (H20V2_GIN && t >= a.Town) ? peer_rows + size_t(t - a.Town) * RB : a.x + size_t(t) * H;
    };
    const auto tok_sf = [&](int t) -> const float * {
        return (H20V2_GIN && t >= a.Town) ? reinterpret_cast<const float *>(peer_rows + size_t(t - a.Town) * RB + H)
                                          : a.x_sf + size_t(t) * (H / 128);
    };
    const auto tok_e = [&](int u) -> int {
        if (!H20V2_GIN) return int(a.topk_ids[u]);
        const int t = u / TOPK;
        const long long e = t < a.Town ? a.topk_ids[u]
                                       : ld_cg_i64(reinterpret_cast<const long long *>(peer_rows + size_t(t - a.Town) * RB + H + H / 32) + u % TOPK);
        const long long first = (long long)a.gin.node * EL * W;
        return (e >= first && e < first + EL * W) ? int(e - first) : -1;
    };
    const auto tok_w = [&](int u) -> float {
        const int t = u / TOPK;
        return (H20V2_GIN && t >= a.Town)
                   ? ld_cg_f32(reinterpret_cast<const float *>(peer_rows + size_t(t - a.Town) * RB + H + H / 32 + TOPK * 8) + u % TOPK)
                   : a.topk_w[u];
    };

#if H20V2_GIN_DEVICE
    // ---------------- EP16 pipelined path (with dedicated SmallGin <= 8 fast path)
    if constexpr (SmallGin) {
        const int route_cta = int(gridDim.x) - 1;
        bool did_push = false;
        // 1) Route CTA counts own routes while NIC transfer is in flight
        if (int(blockIdx.x) == route_cta) {
            for (int u = threadIdx.x; u < W * EL; u += blockDim.x) m.cnt[u / EL][u % EL] = 0;
            __syncthreads();
            for (int u = threadIdx.x; u < a.Town * TOPK; u += blockDim.x) {
                const int e = tok_e(u);
                if (e >= 0) atomicAdd(&m.cnt[e / EL][e % EL], 1);
            }
            __syncthreads();
        }
        __shared__ int s_rowk[kTopkMax], s_dstk[kTopkMax];
        const int RX = pool_rx(H), nq = RX / 16 - 1;
        const auto push_one_tok = [&](int t, bool peer_src) {
            if (warp < TOPK) {
                const int e = tok_e(t * TOPK + warp);
                int slot = 0;
                for (int u = lane; u < t * TOPK; u += 32) slot += (tok_e(u) == e);
#pragma unroll
                for (int o = 16; o; o >>= 1) slot += __shfl_xor_sync(0xffffffffu, slot, o);
                if (lane == 0) {
                    if (e < 0) {
                        s_rowk[warp] = -1;
                    } else {
                        const int dst = e / EL, el = e % EL;
                        const int row = (el * W + a.rank) * TCAP + slot;
                        s_rowk[warp] = row, s_dstk[warp] = dst;
                        uint8_t *rec = a.peers.pool[dst] + size_t(row) * RX;
                        const float wk = tok_w(t * TOPK + warp);
                        *reinterpret_cast<int4 *>(rec + RX - 16) = make_int4(t * 8 + warp, __float_as_int(wk), 0, 0);
                    }
                }
            }
            __syncthreads();
            did_push = true;
            const uint4 *xs4 = reinterpret_cast<const uint4 *>(tok_x(t));
            const uint4 *ss4 = reinterpret_cast<const uint4 *>(tok_sf(t));
#if H20V2_QOQ
            __shared__ __align__(16) int s_xsum[kMaxKb];
            const int one = 0x01010101;
            for (int q0 = 0; q0 < H / 16; q0 += int(blockDim.x)) {
                const int q = q0 + int(threadIdx.x);
                int psum = 0;
                if (q < H / 16) {
                    const uint4 v = peer_src ? ld_cg_u4(xs4 + q) : __ldg(xs4 + q);
                    psum = __dp4a(int(v.x), one, __dp4a(int(v.y), one, __dp4a(int(v.z), one, __dp4a(int(v.w), one, 0))));
                }
                psum += __shfl_xor_sync(0xffffffffu, psum, 1);
                psum += __shfl_xor_sync(0xffffffffu, psum, 2);
                psum += __shfl_xor_sync(0xffffffffu, psum, 4);
                if (q < H / 16 && (lane & 7) == 0) s_xsum[q >> 3] = psum;
            }
            __syncthreads();
#endif
            for (int q = threadIdx.x; q < nq; q += blockDim.x) {
#if H20V2_QOQ
                const uint4 v = q < H / 16                ? (peer_src ? ld_cg_u4(xs4 + q) : __ldg(xs4 + q))
                                : q < H / 16 + H / 512 ? (peer_src ? ld_cg_u4(ss4 + (q - H / 16)) : __ldg(ss4 + (q - H / 16)))
                                                       : reinterpret_cast<const uint4 *>(s_xsum)[q - H / 16 - H / 512];
#else
                const uint4 v = q < H / 16 ? (peer_src ? ld_cg_u4(xs4 + q) : __ldg(xs4 + q))
                                           : (peer_src ? ld_cg_u4(ss4 + (q - H / 16)) : __ldg(ss4 + (q - H / 16)));
#endif
#pragma unroll
                for (int k = 0; k < kTopkMax; ++k) {
                    if (k >= TOPK || s_rowk[k] < 0) continue;
                    reinterpret_cast<uint4 *>(a.peers.pool[s_dstk[k]] + size_t(s_rowk[k]) * RX)[q] = v;
                }
            }
            __syncthreads();
        };
        // 2) Keep memory crossbar quiet during NIC RDMA flight; once peer rows land, push all 2*Town <= 16 rows in 1 CTA wave!
        if (threadIdx.x == 0 && !gin_wait_ctx(0, 0, gin_cum[0] + 1)) {
            atomicExch(ctr + kCtrErr, kErrDispatchWait);
            s_ok = 0;
        }
        __syncthreads();
        st_[14] = gtime();
        if (!s_ok) goto exit_kernel;

        // 3) Route CTA adds peer routes & publishes route counts while CTAs 0..a.T-1 push all rows in 1 parallel wave!
        if (int(blockIdx.x) == route_cta) {
            for (int u = a.Town * TOPK + threadIdx.x; u < a.T * TOPK; u += blockDim.x) {
                const int e = tok_e(u);
                if (e >= 0) atomicAdd(&m.cnt[e / EL][e % EL], 1);
            }
            __syncthreads();
            const int rhalf = (epoch & 1) * W * EL;
            for (int u = threadIdx.x; u < W * EL; u += blockDim.x) {
                const int d = u / EL;
                if (H20V2_RTAG && !WideCounts)
                    st_flag(a.peers.route[d] + rhalf + a.rank * EL + u % EL, int((uint32_t(epoch) << 16) | uint32_t(m.cnt[d][u % EL])));
                else
                    a.peers.route[d][rhalf + a.rank * EL + u % EL] = m.cnt[d][u % EL];
            }
            if (!(H20V2_RTAG && !WideCounts)) {
                __threadfence_system();
                __syncthreads();
                if (int(threadIdx.x) < W) st_flag(a.peers.route_flag[threadIdx.x] + a.rank, epoch);
            }
            __syncthreads();
        }
        if (int(blockIdx.x) < a.T) push_one_tok(int(blockIdx.x), int(blockIdx.x) >= a.Town);

        if (did_push) __threadfence_system();
        __syncthreads();
        st_[1] = gtime();
        if (threadIdx.x == 0) s_item = (atomicAdd(ctr + kCtrDispatch, 1) == int(gridDim.x) - 1);
        __syncthreads();
        if (s_item && int(threadIdx.x) < W) st_flag(a.peers.recv_flag[threadIdx.x] + a.rank, epoch);
        __syncthreads();
    } else {
        const int route_cta = int(gridDim.x) - 1;
        bool did_push = false;
        if (int(blockIdx.x) == route_cta) {
            for (int u = threadIdx.x; u < W * EL; u += blockDim.x) m.cnt[u / EL][u % EL] = 0;
            __syncthreads();
            for (int u = threadIdx.x; u < a.Town * TOPK; u += blockDim.x) {
                const int e = tok_e(u);
                if (e >= 0) atomicAdd(&m.cnt[e / EL][e % EL], 1);
            }
            __syncthreads();
        }

        __shared__ uint8_t *s_vptr[kTopkMax];
        __shared__ int s_nvalid;
        const int RX = pool_rx(H), nq = RX / 16 - 1;
        int *slot_ctr = ctr + a.ctr_row_done + kGinOffSlot;

        const auto push_token_range = [&](int t_begin, int t_end, int cta_begin, int cta_stride) {
            if (int(blockIdx.x) < cta_begin) return;
            for (int t = t_begin + (int(blockIdx.x) - cta_begin); t < t_end; t += cta_stride) {
                const bool peer_src = (t >= a.Town);
                if (warp == 0) {
                    const int e = lane < TOPK ? tok_e(t * TOPK + lane) : -1;
                    const unsigned vmask = __ballot_sync(0xffffffffu, e >= 0);
                    const int nv = __popc(vmask);
                    if (lane == 0) s_nvalid = nv;
                    if (e >= 0) {
                        const int slot = atomicAdd(slot_ctr + e, 1);
                        const int dst = e / EL, el = e % EL;
                        const int row = (el * W + a.rank) * TCAP + slot;
                        const int idx = __popc(vmask & ((1u << lane) - 1u));
                        uint8_t *rec = a.peers.pool[dst] + size_t(row) * RX;
                        s_vptr[idx] = rec;
                        const float wk = tok_w(t * TOPK + lane);
                        *reinterpret_cast<int4 *>(rec + RX - 16) = make_int4(t * 8 + lane, __float_as_int(wk), 0, 0);
                    }
                }
                __syncthreads();
                const int nv = s_nvalid;
                if (nv > 0) {
                    did_push = true;
                    const uint4 *xs4 = reinterpret_cast<const uint4 *>(tok_x(t));
                    const uint4 *ss4 = reinterpret_cast<const uint4 *>(tok_sf(t));
#if H20V2_QOQ
                    __shared__ __align__(16) int s_xsum[kMaxKb];
                    const int one = 0x01010101;
                    for (int q0 = 0; q0 < H / 16; q0 += int(blockDim.x)) {
                        const int q = q0 + int(threadIdx.x);
                        int psum = 0;
                        if (q < H / 16) {
                            const uint4 v = peer_src ? ld_cg_u4(xs4 + q) : __ldg(xs4 + q);
                            psum = __dp4a(int(v.x), one, __dp4a(int(v.y), one, __dp4a(int(v.z), one, __dp4a(int(v.w), one, 0))));
                        }
                        psum += __shfl_xor_sync(0xffffffffu, psum, 1);
                        psum += __shfl_xor_sync(0xffffffffu, psum, 2);
                        psum += __shfl_xor_sync(0xffffffffu, psum, 4);
                        if (q < H / 16 && (lane & 7) == 0) s_xsum[q >> 3] = psum;
                    }
                    __syncthreads();
#endif
                    for (int q = threadIdx.x; q < nq; q += blockDim.x) {
#if H20V2_QOQ
                        const uint4 v = q < H / 16                ? (peer_src ? ld_cg_u4(xs4 + q) : __ldg(xs4 + q))
                                        : q < H / 16 + H / 512 ? (peer_src ? ld_cg_u4(ss4 + (q - H / 16)) : __ldg(ss4 + (q - H / 16)))
                                                               : reinterpret_cast<const uint4 *>(s_xsum)[q - H / 16 - H / 512];
#else
                        const uint4 v = q < H / 16 ? (peer_src ? ld_cg_u4(xs4 + q) : __ldg(xs4 + q))
                                                   : (peer_src ? ld_cg_u4(ss4 + (q - H / 16)) : __ldg(ss4 + (q - H / 16)));
#endif
                        for (int k = 0; k < nv; ++k)
                            reinterpret_cast<uint4 *>(s_vptr[k])[q] = v;
                    }
                }
                __syncthreads();
            }
        };

        if (blockIdx.x == 0 && warp == 0) {
            bool ok = true;
            if (lane < nctx_active) ok = gin_wait_ctx(lane, 0, gin_cum[lane] + 1);
            if (!__all_sync(0xffffffffu, ok) && lane == 0) atomicExch(ctr + kCtrErr, kErrDispatchWait);
            if (lane == 0) {
                __threadfence();
                st_flag(ctr + a.ctr_row_done + kGinOffInRdy, epoch);
            }
        }
        if (a.Town >= 16) {
            if (int(gridDim.x) > 1)
                push_token_range(0, a.Town, 1, int(gridDim.x) - 1);
            else
                push_token_range(0, a.Town, 0, 1);
        }

        if (threadIdx.x == 0) {
            if (!wait_ge(ctr + a.ctr_row_done + kGinOffInRdy, epoch, false) || *reinterpret_cast<volatile int *>(ctr + kCtrErr))
                s_ok = 0;
        }
        __syncthreads();
        st_[14] = gtime();
        if (!s_ok) goto exit_kernel;

        if (int(blockIdx.x) == route_cta) {
            for (int u = a.Town * TOPK + threadIdx.x; u < a.T * TOPK; u += blockDim.x) {
                const int e = tok_e(u);
                if (e >= 0) atomicAdd(&m.cnt[e / EL][e % EL], 1);
            }
            __syncthreads();
            const int rhalf = (epoch & 1) * W * EL;
            for (int u = threadIdx.x; u < W * EL; u += blockDim.x) {
                const int d = u / EL;
                if (H20V2_RTAG && (NT == 1 ? !WideCounts : TCAP <= 65535))
                    st_flag(a.peers.route[d] + rhalf + a.rank * EL + u % EL, int((uint32_t(epoch) << 16) | uint32_t(m.cnt[d][u % EL])));
                else
                    a.peers.route[d][rhalf + a.rank * EL + u % EL] = m.cnt[d][u % EL];
            }
            if (!(H20V2_RTAG && (NT == 1 ? !WideCounts : TCAP <= 65535))) {
                __threadfence_system();
                __syncthreads();
                if (int(threadIdx.x) < W) st_flag(a.peers.route_flag[threadIdx.x] + a.rank, epoch);
            }
            __syncthreads();
        }

        push_token_range(a.Town >= 16 ? a.Town : 0, a.T, 0, int(gridDim.x));

        if (did_push) __threadfence_system();
        __syncthreads();
        st_[1] = gtime();
        if (threadIdx.x == 0) s_item = (atomicAdd(ctr + kCtrDispatch, 1) == int(gridDim.x) - 1);
        __syncthreads();
        if (s_item) {
            for (int e = threadIdx.x; e < W * EL; e += blockDim.x) slot_ctr[e] = 0;
            __threadfence();
        }
        __syncthreads();
        if (s_item && int(threadIdx.x) < W) st_flag(a.peers.recv_flag[threadIdx.x] + a.rank, epoch);
        __syncthreads();
    }
#else
    // ---------------- routing counts first (tiny): every rank learns its experts' load before the rows land
    const int ndisp = min(a.T + 1, int(gridDim.x));
    if (blockIdx.x == ndisp - 1) {
        for (int u = threadIdx.x; u < W * EL; u += blockDim.x) m.cnt[u / EL][u % EL] = 0;
        __syncthreads();
        for (int u = threadIdx.x; u < a.T * TOPK; u += blockDim.x) {
            const int e = tok_e(u);
            if (e >= 0) atomicAdd(&m.cnt[e / EL][e % EL], 1);
        }
        __syncthreads();
        const int rhalf = (epoch & 1) * W * EL;
        for (int u = threadIdx.x; u < W * EL; u += blockDim.x) {
            const int d = u / EL;
            if (H20V2_RTAG && (NT == 1 ? !WideCounts : TCAP <= 65535))
                st_flag(a.peers.route[d] + rhalf + a.rank * EL + u % EL, int((uint32_t(epoch) << 16) | uint32_t(m.cnt[d][u % EL])));
            else
                a.peers.route[d][rhalf + a.rank * EL + u % EL] = m.cnt[d][u % EL];
        }
        if (!(H20V2_RTAG && (NT == 1 ? !WideCounts : TCAP <= 65535))) {
            __threadfence_system();
            __syncthreads();
            if (int(threadIdx.x) < W) st_flag(a.peers.route_flag[threadIdx.x] + a.rank, epoch);
        }
    }

    // ---------------- dispatch: exact main path for NT <= 2 (zero register overhead), O(1) slot for NT >= 3
    {
        __shared__ int s_rowk[kTopkMax], s_dstk[kTopkMax];
        const int RX = pool_rx(H), nq = RX / 16 - 1;  // data + scales; the last 16 B: meta
        for (int t = blockIdx.x; t < a.T; t += gridDim.x) {
            if (warp < TOPK) {
                const int e = tok_e(t * TOPK + warp);
                int slot = 0;
                if constexpr (NT >= 3) {
                    if (lane == 0 && e >= 0) slot = atomicAdd(ctr + a.ctr_row_done + e, 1);
                } else {
                    for (int u = lane; u < t * TOPK; u += 32) slot += (tok_e(u) == e);
#pragma unroll
                    for (int o = 16; o; o >>= 1) slot += __shfl_xor_sync(0xffffffffu, slot, o);
                }
                if (lane == 0) {
                    if (e < 0) {
                        s_rowk[warp] = -1;
                    } else {
                        const int dst = e / EL, el = e % EL;
                        const int row = (el * W + a.rank) * TCAP + slot;
                        s_rowk[warp] = row, s_dstk[warp] = dst;
                        uint8_t *rec = a.peers.pool[dst] + size_t(row) * RX;
                        const float wk = tok_w(t * TOPK + warp);
                        *reinterpret_cast<int4 *>(rec + RX - 16) = make_int4(t * 8 + warp, __float_as_int(wk), 0, 0);
                    }
                }
            }
            __syncthreads();
            const uint4 *xs4 = reinterpret_cast<const uint4 *>(tok_x(t));
            const uint4 *ss4 = reinterpret_cast<const uint4 *>(tok_sf(t));
#if H20V2_QOQ
            __shared__ __align__(16) int s_xsum[kMaxKb];
            __shared__ float s_amax[kThreads / 32];
            if constexpr (NT <= 2) {
                for (int u = threadIdx.x; u < H / 128; u += blockDim.x) s_xsum[u] = 0;
            }
            const int one = 0x01010101;
            if (a.xb) {
                if constexpr (NT >= 3) {
                    for (int u = threadIdx.x; u < H / 128; u += blockDim.x) s_xsum[u] = 0;
                }
                const uint4 *xb4 = reinterpret_cast<const uint4 *>(a.xb + size_t(t) * H);
                float am = 0.f;
                for (int q = threadIdx.x; q < H / 16; q += blockDim.x)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const uint4 u4 = __ldg(xb4 + 2 * q + h);
                        const __nv_bfloat162 *b2 = reinterpret_cast<const __nv_bfloat162 *>(&u4);
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float2 f = __bfloat1622float2(b2[i]);
                            am = fmaxf(am, fmaxf(fabsf(f.x), fabsf(f.y)));
                        }
                    }
#pragma unroll
                for (int o = 16; o; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                if (lane == 0) s_amax[warp] = am;
                __syncthreads();
                am = 0.f;
                for (int w = 0; w < int(blockDim.x) / 32; ++w) am = fmaxf(am, s_amax[w]);
                const float sf = fmaxf(am, 1e-30f) * (1.f / 127.f);
                uint4 *xq4 = reinterpret_cast<uint4 *>(ring);
                float *xsf = reinterpret_cast<float *>(ring + H);
                for (int q = threadIdx.x; q < H / 16; q += blockDim.x) {
                    uint32_t wq[4];
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const uint4 u4 = __ldg(xb4 + 2 * q + h);
                        const __nv_bfloat162 *b2 = reinterpret_cast<const __nv_bfloat162 *>(&u4);
#pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            uint32_t word = 0;
#pragma unroll
                            for (int k = 0; k < 2; ++k) {
                                const float2 f = __bfloat1622float2(b2[2 * i + k]);
                                const int q0 = __float2int_rn(fminf(fmaxf(f.x / sf, -127.f), 127.f));
                                const int q1 = __float2int_rn(fminf(fmaxf(f.y / sf, -127.f), 127.f));
                                word |= (uint32_t(q0 & 0xff) | (uint32_t(q1 & 0xff) << 8)) << (16 * k);
                            }
                            wq[2 * h + i] = word;
                        }
                    }
                    const uint4 v = make_uint4(wq[0], wq[1], wq[2], wq[3]);
                    xq4[q] = v;
                    atomicAdd(s_xsum + q / 8, __dp4a(int(v.x), one, __dp4a(int(v.y), one, __dp4a(int(v.z), one, __dp4a(int(v.w), one, 0)))));
                }
                for (int u = threadIdx.x; u < H / 128; u += blockDim.x) xsf[u] = sf;
                xs4 = xq4;
                ss4 = reinterpret_cast<const uint4 *>(xsf);
            } else if constexpr (NT <= 2) {
                __syncthreads();
                for (int q = threadIdx.x; q < H / 16; q += blockDim.x) {
                    const uint4 v = __ldg(xs4 + q);
                    atomicAdd(s_xsum + q / 8, __dp4a(int(v.x), one, __dp4a(int(v.y), one, __dp4a(int(v.z), one, __dp4a(int(v.w), one, 0)))));
                }
            } else {
                for (int q0 = 0; q0 < H / 16; q0 += int(blockDim.x)) {
                    const int q = q0 + int(threadIdx.x);
                    int psum = 0;
                    if (q < H / 16) {
                        const uint4 v = __ldg(xs4 + q);
                        psum = __dp4a(int(v.x), one, __dp4a(int(v.y), one, __dp4a(int(v.z), one, __dp4a(int(v.w), one, 0))));
                    }
                    psum += __shfl_xor_sync(0xffffffffu, psum, 1);
                    psum += __shfl_xor_sync(0xffffffffu, psum, 2);
                    psum += __shfl_xor_sync(0xffffffffu, psum, 4);
                    if (q < H / 16 && (lane & 7) == 0) s_xsum[q >> 3] = psum;
                }
            }
            __syncthreads();
#endif
            for (int q = threadIdx.x; q < nq; q += blockDim.x) {
#if H20V2_QOQ
                const uint4 v = q < H / 16                ? xs4[q]
                                : q < H / 16 + H / 512 ? ss4[q - H / 16]
                                                       : reinterpret_cast<const uint4 *>(s_xsum)[q - H / 16 - H / 512];
#else
                const uint4 v = q < H / 16 ? __ldg(xs4 + q) : __ldg(ss4 + q - H / 16);
#endif
#pragma unroll
                for (int k = 0; k < kTopkMax; ++k) {
                    if (k >= TOPK || s_rowk[k] < 0) continue;
                    reinterpret_cast<uint4 *>(a.peers.pool[s_dstk[k]] + size_t(s_rowk[k]) * RX)[q] = v;
                }
            }
            __syncthreads();
        }
        if (!H20V2_NOFENCE || int(blockIdx.x) < a.T) __threadfence_system();
        __syncthreads();
        st_[1] = gtime();
        if (threadIdx.x == 0) s_item = (atomicAdd(ctr + kCtrDispatch, 1) == int(gridDim.x) - 1);
        __syncthreads();
        if constexpr (NT >= 3) {
            if (s_item) {
                for (int e = threadIdx.x; e < W * EL; e += blockDim.x) ctr[a.ctr_row_done + e] = 0;
                __threadfence();
            }
            __syncthreads();
        }
        if (s_item && int(threadIdx.x) < W) st_flag(a.peers.recv_flag[threadIdx.x] + a.rank, epoch);
        __syncthreads();
    }
#endif
    }

    // ---------------- per-expert map from the exchanged counts
    if (H20V2_RTAG && (NT == 1 ? !WideCounts : TCAP <= 65535)) {  // every count once it carries this epoch
        const volatile uint32_t *rt = reinterpret_cast<const volatile uint32_t *>(a.peers.route[a.rank] + (epoch & 1) * W * EL);
        const uint64_t t0 = gtime();
        for (int u = threadIdx.x; u < W * EL; u += blockDim.x) {
            uint32_t v;
            while (((v = rt[u]) >> 16) != (uint32_t(epoch) & 0xffffu))
                if (gtime() - t0 > kSpinNs) {
                    atomicExch(a.ctr + kCtrErr, kErrRouteWait);
                    s_ok = 0;
                    break;
                }
            m.cnt[u / EL][u % EL] = int(v & 0xffffu);
        }
        __syncthreads();
        if (!s_ok) goto exit_kernel;
    } else {
        if (!wait_peers(a.peers.route_flag[a.rank], W, epoch, a.ctr + kCtrFlag, blockIdx.x == gridDim.x - 1)) {
            atomicExch(a.ctr + kCtrErr, kErrRouteWait);
            s_ok = 0;
        }
        __syncthreads();
        if (!s_ok) goto exit_kernel;
        for (int u = threadIdx.x; u < W * EL; u += blockDim.x)
            m.cnt[u / EL][u % EL] = __ldcv(a.peers.route[a.rank] + (epoch & 1) * W * EL + u);
        __syncthreads();
    }
    if (warp == 0) {
        int tiles_sum = 0, tiles_max = 0, tok_sum = 0;
        for (int base = 0; base < EL; base += 32) {
            const int el = base + lane;
            int n = 0;
            if (el < EL)
                for (int w = 0; w < W; ++w) n += m.cnt[w][el];
            int incl = (n + kT - 1) / kT, tincl = n;
            tiles_max = max(tiles_max, incl);
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int v = __shfl_up_sync(0xffffffffu, tincl, o);
                if (lane >= o) tincl += v;
            }
            if (el < EL) m.tok_prefix[el + 1] = tok_sum + tincl;
            tok_sum += __shfl_sync(0xffffffffu, tincl, 31);
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int v = __shfl_up_sync(0xffffffffu, incl, o);
                if (lane >= o) incl += v;
            }
            if (el < EL) {
                m.ne[el] = n;
                m.tiles_prefix[el + 1] = tiles_sum + incl;
            }
            tiles_sum += __shfl_sync(0xffffffffu, incl, 31);
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) tiles_max = max(tiles_max, __shfl_xor_sync(0xffffffffu, tiles_max, o));
        if (lane == 0) {
            m.tiles_prefix[0] = 0;
            m.tok_prefix[0] = 0;
            m.lag = H20V2_LAG == 0 ? tiles_sum
                                   : min(tiles_sum, H20V2_LAG * ((int(gridDim.x) + 2 * I / kRowsPerItem - 1) / (2 * I / kRowsPerItem)) +
                                                        tiles_max);
        }
    }
    __syncthreads();
    st_[10] = gtime();
    {
        int *ctr = a.ctr;
        const int nblk1 = 2 * I / kRowsPerItem, nblk2 = H / kRowsPerItem;
        const int ntiles = m.tiles_prefix[EL];
        const int n1 = ntiles * nblk1, n2 = ntiles * nblk2;
        const uint8_t *pool = a.peers.pool[a.rank];
        const int RX = pool_rx(H);
        const int g = lane / 4, c = lane % 4;
        const int TOKE = NT == 1 ? W * TCAP : a.tokens_per_expert;

        if (warp == kWarps) {  // producer: claims the items, streams weight blocks + token blocks into the ring
            if (lane == 0) {
                int item = first_item(blockIdx.x, gridDim.x), pst = st;
                for (int n = 0;; ++n) {
                    const int q = n & 1;
                    if (n >= 2) bar_wait(s_mempty + q, ((n >> 1) - 1) & 1);
                    s_mail[q] = item;
                    bar_arrive(s_mfull + q);
                    if (item >= n1 + n2) break;
                    bool l1;
                    int tile_g, rb;
                    item_decode(item, ntiles, nblk1, nblk2, m.lag, l1, tile_g, rb);
                    const int el = find_expert(m.tiles_prefix, EL, tile_g);
                    const int tile = tile_g - m.tiles_prefix[el];
                    const int KB = (l1 ? H : I) / 128, N = l1 ? 2 * I : H;
                    const uint8_t *tbase = (l1 ? a.w13 : a.w2) + (size_t(el) * (N / 256) + rb) * size_t(KB) * kWeightBytes;
                    const int row0 = el * TOKE + tile * kT;
                    const CUtensorMap *tm = l1 ? &tm_x : &tm_inter;
                    // token rows: compacted by every CTA (FC1) / written by every FC1 item of the tile (FC2). The
                    // weight block of a stage goes out first, its token block once the rows are ready
                    if (n == 0)  // the blocks past the ring into L2 too (first item: DRAM idles until the rows land)
                        for (int kb = kStages; kb < min(KB, kStages + H20V2_PFL2); ++kb)
                            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(tbase + size_t(kb) * kWeightBytes),
                                         "r"(uint32_t(kWeightBytes)) : "memory");
                    bool b_ready = false;
                    for (int kb = 0; kb < KB; ++kb, ++pst) {
                        const int d = pst % kStages, use = pst / kStages;
                        if (use > 0) bar_wait(s_empty + d, (use - 1) & 1);
                        uint8_t *dst = ring + size_t(d) * kStageBytes;
                        expect_tx(s_full + d, kWeightBytes + NT * 1024);
                        bulk_nx(dst, tbase + size_t(kb) * kWeightBytes, kWeightBytes, s_full + d);
                        if (!b_ready) {
                            if (!(l1 ? wait_ge(ctr + kCtrTileX + tile_g, epoch, false)
                                     : wait_ge(ctr + kCtrL1 + el,
                                               ((m.ne[el] + kT - 1) / kT) * nblk1, false)))
                                atomicExch(ctr + kCtrErr, kErrL1Wait);
                            asm volatile("fence.proxy.async.global;" ::: "memory");
                            b_ready = true;
                        }
                        for (int sub = 0; sub < NT; ++sub)
                            tma_2d(dst + kWBlk + sub * 1024, tm, kb * 128, row0 + sub * kTile, s_full + d);
                    }
                    item = int(gridDim.x) + atomicAdd(ctr + kCtrQueue, 1);
                }
            }
            __syncwarp();
        } else if (warp == kWarps + 1) {
            // ---------------- epilogue warp: L1 -> FP8 FC2 input + scale, L2 -> partials pushed to the source ranks
            int l2_items = 0;
            for (int n = 0;; ++n) {
                const int es = kEbufSlots == 2 ? (n & 1) : 0;
                bar_wait(s_efull + es, (kEbufSlots == 2 ? (n >> 1) : n) & 1);
                const int4 it = s_eitem[es];
                if (it.x < 0) break;
                const int el = it.x, tile = it.y, rb = it.z & 0xffff, ntok = it.w;
                if (it.z >> 16) {
                    // per token, the item's 128 outputs = one K128 group, UE8M0 scale ceil(log2(amax / 448))
                    const float *buf = reinterpret_cast<const float *>(s_ebuf[es]);
                    for (int tk = 0; tk < ntok; ++tk) {
                        const float4 v4 = reinterpret_cast<const float4 *>(buf + tk * 128)[lane];
                        const float v[4] = {v4.x, v4.y, v4.z, v4.w};
                        float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
                        for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#if H20V2_QOQ
                        // QoQ: symmetric int8, scale amax / 127, plus the group's int8 sum (FC2 zero-point term)
                        const float sf = amax > 0.f ? amax * (1.f / 127.f) : 1.f, inv = 1.f / sf;
                        uint32_t word = 0;
                        int qsum = 0;
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const int qv = __float2int_rn(fminf(fmaxf(v[q] * inv, -127.f), 127.f));
                            qsum += qv;
                            word |= uint32_t(qv & 0xff) << (8 * q);
                        }
#pragma unroll
                        for (int o = 16; o; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
                        const size_t r = size_t(el) * TOKE + tile * kT + tk;
                        reinterpret_cast<uint32_t *>(a.inter + r * I + rb * 128)[lane] = word;
                        if (lane == 0) a.inter_s[r * (I / 128) + rb] = sf, a.inter_sum[r * (I / 128) + rb] = qsum;
#else
                        const int bits = __float_as_int(amax * (1.f / 448.f));
                        int e = amax > 0.f ? ((bits >> 23) & 0xff) - 127 + ((bits & 0x7fffff) != 0) : -127;
                        e = max(-126, min(127, e));
                        const float inv = __int_as_float((127 - e) << 23), sf = __int_as_float((127 + e) << 23);
                        uint32_t word = 0;
#pragma unroll
                        for (int q = 0; q < 4; ++q)
                            word |= uint32_t(__nv_cvt_float_to_fp8(v[q] * inv, __NV_SATFINITE, __NV_E4M3)) << (8 * q);
                        const size_t r = size_t(el) * TOKE + tile * kT + tk;
                        reinterpret_cast<uint32_t *>(a.inter + r * I + rb * 128)[lane] = word;
                        if (lane == 0) a.inter_s[r * (I / 128) + rb] = sf;
#endif
                    }
                    asm volatile("fence.proxy.async.global;" ::: "memory");  // FC2 reads these rows with TMA
                    __threadfence();
                    __syncwarp();
                    if (lane == 0) atomicAdd(ctr + kCtrL1 + el, 1);
                } else {
                    // token tk -> its source rank's combine slot, 256 bf16 (16 B per lane)
                    const __nv_bfloat16 *buf = reinterpret_cast<const __nv_bfloat16 *>(s_ebuf[es]);
                    for (int tk = 0; tk < ntok; ++tk) {
                        const int4 inf = s_einfo[es][tk];
                        const uint4 v = reinterpret_cast<const uint4 *>(buf + tk * 256)[lane];
                        __nv_bfloat16 *dst = a.peers.comb[inf.x] + (size_t(inf.y / 8) * TOPK + inf.y % 8) * H +
                                             rb * kRowsPerItem + lane * 8;
                        *reinterpret_cast<uint4 *>(dst) = v;
                    }
                    ++l2_items;
                }
                __syncwarp();
                if (lane == 0) bar_arrive(s_eempty + es);
            }
            // this CTA's partials, then its FC2 count; the CTA that completes n2 tells every source rank
            if (l2_items > 0) {
                __threadfence_system();
                __syncwarp();
                int done = 0;
                if (lane == 0) {
                    const int old = atomicAdd(ctr + kCtrL2Done, l2_items);
                    done = old < n2 && old + l2_items >= n2;
                }
                done = __shfl_sync(0xffffffffu, done, 0);
                if (done && lane < W) st_flag(a.peers.comb_flag[lane] + a.rank, epoch);
            }
        } else {
            // ---------------- wait for every source rank's rows (the producer streams weights meanwhile)
            if (!wait_peers(a.peers.recv_flag[a.rank], W, epoch, ctr + kCtrFlag + 1, blockIdx.x == gridDim.x - 1)) {
                atomicExch(ctr + kCtrErr, kErrDispatchWait);
                s_ok = 0;
            }
            math_sync();
            st_[2] = gtime();
            if (!s_ok) goto exit_kernel;
            // ---------------- compact the pool rows per expert (expert-local token order): the TMA B operand. Tile t
            // (8 rows) goes to CTA t % grid, which then posts the tile's epoch flag; FC1 items of a tile wait for
            // that flag only (producer: before its B TMA; math warps: before the tile's token info / scales)
            {
                const int nq = RX / 16;
                for (int t = blockIdx.x; t < ntiles; t += gridDim.x) {
                    const int el = find_expert(m.tiles_prefix, EL, t);
                    const int j0 = (t - m.tiles_prefix[el]) * kT, nrow = min(kT, m.ne[el] - j0);
                    if constexpr (NT <= 2) {
                        for (int u = threadIdx.x; u < nrow * nq; u += kMathThreads) {
                            const int jr = u / nq, qq = u % nq, j = j0 + jr;
                            int w, i;
                            token_src(m, el, j, W, w, i);
                            const uint4 v = *reinterpret_cast<const uint4 *>(pool + ((size_t(el) * W + w) * TCAP + i) * RX + qq * 16);
                            const size_t dr = size_t(el) * TOKE + j;
                            if (qq < H / 16)
                                reinterpret_cast<uint4 *>(a.xd + dr * H)[qq] = v;
                            else if (qq < (H20V2_QOQ ? H / 16 + H / 512 : nq - 1))
                                reinterpret_cast<uint4 *>(a.xsd + dr * (H / 128))[qq - H / 16] = v;
#if H20V2_QOQ
                            else if (qq < nq - 1)
                                reinterpret_cast<uint4 *>(a.xsumd + dr * (H / 128))[qq - H / 16 - H / 512] = v;
#endif
                            else
                                a.tinfo[dr] = make_int4(w, int(v.x), int(v.y), 0);
                        }
                    } else {
                        for (int jr = warp; jr < nrow; jr += kWarps) {
                            const int j = j0 + jr;
                            int w, i;
                            token_src(m, el, j, W, w, i);
                            const uint8_t *src = pool + ((size_t(el) * W + w) * TCAP + i) * RX;
                            const size_t dr = size_t(el) * TOKE + j;
                            for (int qq = lane; qq < H / 16; qq += 32)
                                reinterpret_cast<uint4 *>(a.xd + dr * H)[qq] = *reinterpret_cast<const uint4 *>(src + qq * 16);
                            for (int qq = lane; qq < H / 128; qq += 32)
                                (a.xsd + dr * (H / 128))[qq] = reinterpret_cast<const float *>(src + H)[qq];
#if H20V2_QOQ
                            for (int qq = lane; qq < H / 128; qq += 32)
                                (a.xsumd + dr * (H / 128))[qq] = reinterpret_cast<const int *>(src + H + H / 32)[qq];
#endif
                            if (lane == 0) {
                                const uint4 mv = *reinterpret_cast<const uint4 *>(src + RX - 16);
                                a.tinfo[dr] = make_int4(w, int(mv.x), int(mv.y), 0);
                            }
                        }
                    }
                    asm volatile("fence.proxy.async.global;" ::: "memory");
                    __threadfence();
                    math_sync();
                    if (threadIdx.x == 0) st_flag(ctr + kCtrTileX + t, epoch);
                }
            }
            int nitems = 0;
            for (int n = 0;; ++n) {
                const int q = n & 1;
                bar_wait(s_mfull + q, (n >> 1) & 1);
                const int item = s_mail[q];
                __syncwarp();
                if (lane == 0) bar_arrive(s_mempty + q);
                if (item >= n1 + n2) break;
#if H20V2_STAMPS
                st_[7] += 1;
                unsigned long long ts = gtime();
                if (!st_[12]) st_[12] = ts;
#endif
                bool l1;
                int tile_g, rb;
                item_decode(item, ntiles, nblk1, nblk2, m.lag, l1, tile_g, rb);
                const int el = find_expert(m.tiles_prefix, EL, tile_g);
                const int tile = tile_g - m.tiles_prefix[el];
                const int ntok = min(kT, m.ne[el] - tile * kT);
                const int KB = (l1 ? H : I) / 128;
                const int row0 = el * TOKE + tile * kT;
                // the tile's token info / scales: compacted (FC1) / written by every FC1 item of the tile (FC2)
                if (threadIdx.x == 0 && !(l1 ? wait_ge(ctr + kCtrTileX + tile_g, epoch, false)
                                             : wait_ge(ctr + kCtrL1 + el,
                                               ((m.ne[el] + kT - 1) / kT) * nblk1, false)))
                    atomicExch(ctr + kCtrErr, kErrL1Wait);
                math_sync();
                // Preload token info before item_gemm for NT <= 6 so its HBM/L2 latency overlaps WGMMA
                const int4 pre_info = (NT <= 6 && int(threadIdx.x) < kT) ? a.tinfo[row0 + threadIdx.x] : make_int4(0, 0, 0, 0);
                const float early_wk0 = NT == 1 && H20V2_SMALL_PIPE && l1 ? __int_as_float(a.tinfo[row0 + 2 * c].z) : 0.f;
                const float early_wk1 = NT == 1 && H20V2_SMALL_PIPE && l1 ? __int_as_float(a.tinfo[row0 + 2 * c + 1].z) : 0.f;
#if H20V2_STAMPS
                { const unsigned long long t2 = gtime(); st_[6] += t2 - ts; ts = t2; }
#endif
                const float *xs = l1 ? a.xsd + size_t(row0) * (H / 128) : a.inter_s + size_t(row0) * (I / 128);
                const int *xq = l1 ? a.xsumd + size_t(row0) * (H / 128) : a.inter_sum + size_t(row0) * (I / 128);
                float acc[NT][2][4];
                item_gemm<NT, Compact>(acc, KB, ring, s_full, s_empty, st, xs, xq, s_lut, warp, lane);
#if H20V2_STAMPS
                { const unsigned long long t2 = gtime(); st_[9] += t2 - ts; ts = t2; }
#endif
                // hand off to the epilogue warp
                const int es = kEbufSlots == 2 ? (n & 1) : 0;
                if (n >= kEbufSlots) bar_wait(s_eempty + es, ((kEbufSlots == 2 ? (n >> 1) : n) - 1) & 1);
#pragma unroll
                for (int sub = 0; sub < NT; ++sub) {
                    const float wk0 = NT == 1 && H20V2_SMALL_PIPE ? early_wk0 : l1 ? __int_as_float(a.tinfo[row0 + sub * kTile + 2 * c].z) : 0.f;
                    const float wk1 = NT == 1 && H20V2_SMALL_PIPE ? early_wk1 : l1 ? __int_as_float(a.tinfo[row0 + sub * kTile + 2 * c + 1].z) : 0.f;
                if (l1) {
                    // SwiGLU: block b, rows g (gate) / g+8 (up) -> output col b*8 + g; tokens 2c, 2c+1
                    float *buf = reinterpret_cast<float *>(s_ebuf[es]);
                    const float *rs = a.rs13 + size_t(el) * 2 * I + rb * kRowsPerItem;
#pragma unroll
                    for (int j = 0; j < kNbPerWarp; ++j) {
                        const int b = (warp >> 2) * 8 + j * 4 + (warp & 3), col = b * 8 + g;
                        const float sg = __ldg(rs + b * 16 + g), su = __ldg(rs + b * 16 + 8 + g);
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const int tk = sub * kTile + 2 * c + h;
                            float v = 0.f;
                            if (tk < ntok) {
                                const float gate = fminf(acc[sub][j][h] * sg, a.clamp);
                                const float up = fminf(fmaxf(acc[sub][j][2 + h] * su, -a.clamp), a.clamp);
                                v = gate / (1.f + __expf(-gate)) * up * (h ? wk1 : wk0);
                            }
                            buf[tk * 128 + col] = v;
                        }
                    }
                } else {
                    __nv_bfloat16 *buf = reinterpret_cast<__nv_bfloat16 *>(s_ebuf[es]);
                    const float *rs = a.rs2 + size_t(el) * H + rb * kRowsPerItem;
#pragma unroll
                    for (int j = 0; j < kNbPerWarp; ++j) {
                        const int b = (warp >> 2) * 8 + j * 4 + (warp & 3);
                        const float s0 = __ldg(rs + b * 16 + g), s1 = __ldg(rs + b * 16 + 8 + g);
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            buf[(sub * kTile + 2 * c + h) * 256 + b * 16 + g] = __float2bfloat16_rn(acc[sub][j][h] * s0);
                            buf[(sub * kTile + 2 * c + h) * 256 + b * 16 + 8 + g] = __float2bfloat16_rn(acc[sub][j][2 + h] * s1);
                        }
                    }
                }
                }
                if (int(threadIdx.x) < kT) {
                    if constexpr (NT <= 6)
                        s_einfo[es][threadIdx.x] = pre_info;
                    else
                        s_einfo[es][threadIdx.x] = a.tinfo[row0 + threadIdx.x];
                }
                math_sync();
                if (threadIdx.x == 0) {
                    s_eitem[es] = make_int4(el, tile, rb | (l1 ? 1 << 16 : 0), ntok);
                    bar_arrive(s_efull + es);
                }
                ++nitems;
#if H20V2_STAMPS
                st_[13] = gtime();
                st_[11] += st_[13] - ts;
#endif
#if H20V2_STAMPS && !H20V2_GIN
                if (nitems == 1) {  // EP8 trace: 14 first item end, 15 smid | first item << 8 | second item << 32
                    uint32_t smid;
                    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
                    st_[14] = st_[13], st_[15] = smid | (uint64_t(item) << 8);
                } else if (nitems == 2) {
                    st_[15] |= uint64_t(item) << 32;
                }
#endif
            }
            if (threadIdx.x == 0) {  // no more items for the epilogue warp
                const int es = kEbufSlots == 2 ? (nitems & 1) : 0;
                if (nitems >= kEbufSlots) bar_wait(s_eempty + es, ((kEbufSlots == 2 ? (nitems >> 1) : nitems) - 1) & 1);
                s_eitem[es] = make_int4(-1, 0, 0, 0);
                bar_arrive(s_efull + es);
            }
        }
        st_[3] = gtime();
        if (n2 == 0 && blockIdx.x == 0 && int(threadIdx.x) < W) st_flag(a.peers.comb_flag[threadIdx.x] + a.rank, epoch);
    }

    // ---------------- combine: out[t] = sum_k partial[t][k] (the top-k weight is folded into FC1)
    {
    int *ctr = a.ctr;
    if (!wait_peers(a.peers.comb_flag[a.rank], W, epoch, ctr + kCtrFlag + 2, blockIdx.x == gridDim.x - 1)) {
        atomicExch(ctr + kCtrErr, kErrCombineWait);
        s_ok = 0;
    }
    __syncthreads();
    st_[4] = gtime();
#if H20V2_GIN_DEVICE
    if (s_ok && a.Town > 0) {
        const int RB = (H + H / 32 + TOPK * 12 + 15) & ~15;
        const uint64_t in_recv = uint64_t(a.gin.max_own) * RB;
        const uint64_t y_send = 2ull * a.gin.max_own * RB, y_recv = y_send + uint64_t(a.gin.max_own) * H * 2;
        const int nctx_active = a.Town >= 16 ? min(min(int(a.gin.num_contexts), kMaxGinCtx), a.Town) : 1;
        unsigned long long *gin_cum = reinterpret_cast<unsigned long long *>(ctr + a.ctr_row_done + kGinOffCum);
        const uint8_t *peer_rows = a.gin.base + in_recv;
        const auto tok_e = [&](int u) -> int {
            const int t = u / TOPK;
            const long long e = t < a.Town ? a.topk_ids[u]
                                           : ld_cg_i64(reinterpret_cast<const long long *>(peer_rows + size_t(t - a.Town) * RB + H + H / 32) + u % TOPK);
            const long long first = (long long)a.gin.node * EL * W;
            return (e >= first && e < first + EL * W) ? int(e - first) : -1;
        };
        const auto gin_put_ctx = [&](int ctx, uint64_t dst, uint64_t src, uint64_t bytes, uint32_t sig) {
            if constexpr (NT <= 3)
                gin_put_inline(a.gin.comm, a.gin.win, a.gin.node, ctx, dst, src, bytes, sig);
            else
                gin_put_call(a.gin.comm, a.gin.win, a.gin.node, ctx, dst, src, bytes, sig);
        };
        const auto gin_wait_ctx = [&](int ctx, uint32_t sig, uint64_t target) -> bool {
            if constexpr (NT <= 3)
                return gin_wait_inline(a.gin.comm, ctx, sig, target);
            else
                return gin_wait_call(a.gin.comm, ctx, sig, target);
        };
        // Unified multi-QP bulk combine:
        // unit < Town*nch reduces peer rows -> 1 bulk GIN put per slice;
        // unit >= Town*nch reduces own rows simultaneously on disjoint warps (for T <= 48) or right behind peer rows!
        const __nv_bfloat16 *comb = a.peers.comb[a.rank];
        const int nch = H / 256, half_u = a.Town * nch;
        const int gw = int(blockIdx.x * (blockDim.x / 32) + warp), nw = int(gridDim.x * (blockDim.x / 32));
        if (!SmallGin && gw == 0) {
            if (lane < nctx_active) {
                const unsigned long long w0 = gtime();
                const bool ok = gin_wait_ctx(lane, 1, gin_cum[lane] + 1);
                if (!ok) atomicExch(ctr + kCtrErr, kErrCombineWait);
                __threadfence();
                st_flag(ctr + a.ctr_row_done + kGinOffOutRdy + lane, epoch);
                if (H20V2_STAMPS) atomicAdd(&s_wait_ns, gtime() - w0);
            }
        } else {
            const int nwork = SmallGin ? nw : (nw - 1), wid = SmallGin ? gw : (gw - 1);
            for (int unit = wid; unit < 2 * half_u; unit += nwork) {
                const bool peer = unit < half_u;
                const int u2 = peer ? unit : unit - half_u;
                const int r = u2 / nch, h8 = (u2 % nch) * 256 + lane * 8;
                const int t = peer ? a.Town + r : r;
                const unsigned kmask = __ballot_sync(0xffffffffu, lane < TOPK && tok_e(t * TOPK + lane) >= 0);
                uint4 v[kTopkMax];
#pragma unroll
                for (int k = 0; k < kTopkMax; ++k)
                    if (kmask >> k & 1u) v[k] = *reinterpret_cast<const uint4 *>(comb + (size_t(t) * TOPK + k) * H + h8);
                float s[8] = {};
#pragma unroll
                for (int k = 0; k < kTopkMax; ++k) {
                    if (!(kmask >> k & 1u)) continue;
                    const __nv_bfloat162 *b2 = reinterpret_cast<const __nv_bfloat162 *>(&v[k]);
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float2 f = __bfloat1622float2(b2[q]);
                        s[2 * q] += f.x, s[2 * q + 1] += f.y;
                    }
                }
                if (peer) {
                    uint32_t pk[4];
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const __nv_bfloat162 b2 = __floats2bfloat162_rn(s[2 * q], s[2 * q + 1]);
                        pk[q] = *reinterpret_cast<const uint32_t *>(&b2);
                    }
                    *reinterpret_cast<uint4 *>(a.gin.base + y_send + (size_t(r) * H + h8) * 2) =
                        make_uint4(pk[0], pk[1], pk[2], pk[3]);
                    __syncwarp();
                    if (lane == 0) {
                        int sc = 0;
                        if constexpr (!SmallGin) {
                            while (sc + 1 < nctx_active && r >= (sc + 1) * a.Town / nctx_active) ++sc;
                        }
                        const int r0 = SmallGin ? 0 : sc * a.Town / nctx_active;
                        const int r1 = SmallGin ? a.Town : (sc + 1) * a.Town / nctx_active;
                        const int need = (r1 - r0) * nch;
                        __threadfence();
                        int *done = ctr + a.ctr_row_done + kGinOffOutSend + sc;
                        if (atomicAdd(done, 1) == need - 1) {
                            *done = 0;
                            __threadfence_system();
                            const uint64_t off = uint64_t(r0) * H * 2;
                            gin_put_ctx(sc, y_recv + off, y_send + off, uint64_t(r1 - r0) * H * 2, 1);
                            if (H20V2_STAMPS) atomicMax(&s_put_t, gtime());
                        }
                    }
                    __syncwarp();
                } else {
                    if (lane == 0) {
                        if constexpr (SmallGin) {
                            if (!gin_wait_ctx(0, 1, gin_cum[0] + 1)) atomicExch(ctr + kCtrErr, kErrCombineWait);
                        } else {
                            int sc = 0;
                            while (sc + 1 < nctx_active && r >= (sc + 1) * a.Town / nctx_active) ++sc;
                            const unsigned long long w0 = H20V2_STAMPS ? gtime() : 0;
                            if (!wait_ge(ctr + a.ctr_row_done + kGinOffOutRdy + sc, epoch, false))
                                atomicExch(ctr + kCtrErr, kErrCombineWait);
                            if (H20V2_STAMPS) atomicAdd(&s_wait_ns, gtime() - w0);
                        }
                    }
                    __syncwarp();
                    const uint4 u = ld_cg_u4(a.gin.base + y_recv + (size_t(r) * H + h8) * 2);
                    const __nv_bfloat162 *b2 = reinterpret_cast<const __nv_bfloat162 *>(&u);
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float2 f = __bfloat1622float2(b2[q]);
                        s[2 * q] += f.x, s[2 * q + 1] += f.y;
                    }
                    uint32_t pk[4];
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const __nv_bfloat162 b2o = __floats2bfloat162_rn(s[2 * q], s[2 * q + 1]);
                        pk[q] = *reinterpret_cast<const uint32_t *>(&b2o);
                    }
                    *reinterpret_cast<uint4 *>(a.out + size_t(r) * H + h8) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
                }
            }
        }
    }
#else
    if (s_ok) {
        const __nv_bfloat16 *comb = a.peers.comb[a.rank];
        const int nvec = a.T * H / 8;
        for (int v = blockIdx.x * blockDim.x + threadIdx.x; v < nvec; v += gridDim.x * blockDim.x) {
            const int t = v / (H / 8), h8 = (v % (H / 8)) * 8;
            // every top-k partial's load in flight at once, then the sum
            float s[8] = {};
            uint4 u[kTopkMax];
#pragma unroll
            for (int k = 0; k < kTopkMax; ++k)
                u[k] = k < TOPK && __ldg(a.topk_ids + t * TOPK + k) >= 0
                           ? *reinterpret_cast<const uint4 *>(comb + (size_t(t) * TOPK + k) * H + h8)
                           : make_uint4(0, 0, 0, 0);
#pragma unroll
            for (int k = 0; k < kTopkMax; ++k) {
                const __nv_bfloat162 *b2 = reinterpret_cast<const __nv_bfloat162 *>(&u[k]);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const float2 f = __bfloat1622float2(b2[r]);
                    s[2 * r] += f.x;
                    s[2 * r + 1] += f.y;
                }
            }
            uint32_t pk[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const __nv_bfloat162 b2 = __floats2bfloat162_rn(s[2 * r], s[2 * r + 1]);
                pk[r] = *reinterpret_cast<const uint32_t *>(&b2);
            }
            *reinterpret_cast<uint4 *>(a.out + size_t(t) * H + h8) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
        }
    }
#endif
    }

exit_kernel:
    __syncthreads();
    st_[5] = gtime();
#if H20V2_GIN_DEVICE
    st_[15] = s_put_t;
    st_[13] = s_wait_ns;
#endif
    if (H20V2_STAMPS && a.stamps && threadIdx.x == 0)
        for (int u = 0; u < 16; ++u) a.stamps[blockIdx.x * 16 + u] = st_[u];
    if (threadIdx.x == 0) {
        int *ctr = a.ctr;
        __threadfence();
        const int done = atomicAdd(ctr + kCtrExit, 1);
        if (done == int(gridDim.x) - 1) {  // last CTA out: advance the epoch, reset the per-call counters
#if H20V2_GIN_DEVICE
            if (*reinterpret_cast<volatile int *>(ctr + kCtrErr) == 0 && a.Town > 0) {
                const int nctx_active = a.Town >= 16 ? min(min(int(a.gin.num_contexts), kMaxGinCtx), a.Town) : 1;
                unsigned long long *gin_cum = reinterpret_cast<unsigned long long *>(ctr + a.ctr_row_done + kGinOffCum);
                for (int x = 0; x < nctx_active; ++x) gin_cum[x] += 1;
            }
#endif
            ctr[kCtrEpoch] = epoch;
            ctr[kCtrDispatch] = 0;
            ctr[kCtrQueue] = 0;
            ctr[kCtrL2Done] = 0;
            ctr[kCtrCompact] = 0;
            for (int i = 0; i < EL; ++i) ctr[kCtrL1 + i] = 0;
            __threadfence();
            ctr[kCtrExit] = 0;
        }
    }
}

// ------------------------------------------------------------------------------------------------ host
namespace {
struct Workspace {
    uint8_t *inter = nullptr, *xd = nullptr;
    float *inter_s = nullptr, *xsd = nullptr;
    int *xsumd = nullptr, *inter_sum = nullptr;
    int4 *tinfo = nullptr;
    CUtensorMap tm_x, tm_inter;
};
struct State : Workspace {
    int rank = 0, world = 0, EL = 0, TCAP = 0, H = 0, I = 0, TOPK = 0;
    int tile_capacity = 0, ctr_row_done = 0, ctr_ints = 0, tokens_per_expert = 0;
    size_t off_pool = 0, off_rflag = 0, off_comb = 0, off_cflag = 0, off_route = 0, off_rtflag = 0, total = 0;
    void *local_alloc = nullptr;
    void *peer_base[kMaxWorld] = {};
    int *ctr = nullptr;
    int grid[2][kMaxNt + 1] = {};
    int grid_small_gin[2] = {};
    int last_grid = 0;
    // Tiny default n8 inputs retain main's compact allocation and TMA dimensions.
    // The optional wide workspace keeps explicit n16/n32 overrides graph-safe.
    Workspace wide;
} g;
}  // namespace

// [rows][cols] E4M3, box = 8 rows x 128 B, 128B swizzle (the wgmma B operand of one K128 block)
static CUtensorMap make_rows_map(void *base, int rows, int cols) {
    static PFN_cuTensorMapEncodeTiled_v12000 enc = nullptr;
    if (!enc) {
        cudaDriverEntryPointQueryResult q;
        CHECK_CUDA(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", reinterpret_cast<void **>(&enc), cudaEnableDefault, &q));
        TORCH_CHECK(q == cudaDriverEntryPointSuccess && enc, "cuTensorMapEncodeTiled not found");
    }
    CUtensorMap m;
    const cuuint64_t dims[2] = {cuuint64_t(cols), cuuint64_t(rows)};
    const cuuint64_t strides[1] = {cuuint64_t(cols)};
    const cuuint32_t box[2] = {128, uint32_t(kTile)}, es[2] = {1, 1};
    const CUresult r = enc(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, base, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                           CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", int(r));
    return m;
}
static void allocate_workspace(Workspace &w, size_t rows, int H, int I) {
    CHECK_CUDA(cudaMalloc(&w.inter, rows * I));
    CHECK_CUDA(cudaMalloc(&w.inter_s, rows * (I / 128) * 4));
    CHECK_CUDA(cudaMalloc(&w.xd, rows * H));
    CHECK_CUDA(cudaMalloc(&w.xsd, rows * (H / 128) * 4));
    CHECK_CUDA(cudaMalloc(&w.tinfo, rows * sizeof(int4)));
    if (H20V2_QOQ) {
        CHECK_CUDA(cudaMalloc(&w.xsumd, rows * (H / 128) * 4));
        CHECK_CUDA(cudaMalloc(&w.inter_sum, rows * (I / 128) * 4));
    }
    w.tm_x = make_rows_map(w.xd, int(rows), int(H));
    w.tm_inter = make_rows_map(w.inter, int(rows), int(I));
}

template <int NT, bool Compact, bool WideCounts = false, bool SmallGin = false>
static int grid_for(int sms) {
    const int dsmem = dyn_smem_for(NT, Compact);
    CHECK_CUDA(cudaFuncSetAttribute(h20_v2_mega_moe_kernel<NT, Compact, WideCounts, SmallGin>, cudaFuncAttributeMaxDynamicSharedMemorySize, dsmem));
    int occ = 0;
    CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, h20_v2_mega_moe_kernel<NT, Compact, WideCounts, SmallGin>, kThreads, dsmem));
    TORCH_CHECK(occ >= 1, "h20_v2: no resident CTA");
    return occ * sms;
}
template <bool Compact>
static void init_grids(int sms) {
    int *grid = g.grid[Compact];
    grid[1] = g.TCAP <= 65535 ? grid_for<1, Compact>(sms) : grid_for<1, Compact, true>(sms);
    grid[2] = grid_for<2, Compact>(sms);
    grid[3] = grid_for<3, Compact>(sms);
    grid[4] = grid_for<4, Compact>(sms);
    grid[5] = grid_for<5, Compact>(sms);
    grid[6] = grid_for<6, Compact>(sms);
    grid[7] = grid_for<7, Compact>(sms);
    grid[8] = grid_for<8, Compact>(sms);
    if (H20V2_GIN) g.grid_small_gin[Compact] = grid_for<1, Compact, false, true>(sms);
}
static size_t align_up(size_t v) { return (v + 255) & ~size_t(255); }

torch::Tensor init(int64_t rank, int64_t world, int64_t EL, int64_t TCAP, int64_t H, int64_t I, int64_t TOPK) {
    TORCH_CHECK(world <= kMaxWorld && EL <= kMaxEl && TOPK <= kTopkMax, "world / experts / top-k out of range");
    TORCH_CHECK(world > 0 && EL > 0 && TCAP > 0 && TCAP <= INT_MAX / kMaxWorld / kTopkMax && TOPK > 0,
                "invalid workspace dimensions or token capacity beyond int32 indexing");
    // Keep n8 rows compact with the original W * TCAP address arithmetic.
    // EP8/EP16 node groups already satisfy this; smaller groups need capacity padding.
    const int64_t capacity_alignment = kTile / std::gcd(world, int64_t(kTile));
    TCAP = (TCAP + capacity_alignment - 1) / capacity_alignment * capacity_alignment;
    // Every source token can visit at most TOPK local experts. Round each expert's last tile up.
    const int64_t tiles = EL + world * TCAP * TOPK / kTile;
    const int64_t gin_extra = H20V2_GIN ? (kGinOffSlot + world * EL + 2) : (world * EL + 2);
    TORCH_CHECK(tiles < INT_MAX - kCtrTileX - gin_extra && world * TCAP < INT_MAX / EL - 64,
                "workspace indices exceed int32 range");
    g.tile_capacity = int(tiles);
    g.ctr_row_done = (kCtrTileX + g.tile_capacity + 1) & ~1;
    g.ctr_ints = g.ctr_row_done + int(gin_extra);
    g.tokens_per_expert = int((world * TCAP + 63) / 64 * 64);
    TORCH_CHECK(H > 0 && I > 0 && H <= kMaxKb * 128 && I <= kMaxKb * 128 &&
                H % kRowsPerItem == 0 && (2 * I) % kRowsPerItem == 0 && H / 128 <= kMaxKb && I / 128 <= kMaxKb,
                "unsupported hidden / intermediate size");
    g.rank = int(rank), g.world = int(world), g.EL = int(EL), g.TCAP = int(TCAP), g.H = int(H), g.I = int(I),
    g.TOPK = int(TOPK);
    const bool tiny_capacity = world * TCAP < 64;
    const size_t rows = size_t(EL) * (tiny_capacity ? world * TCAP : g.tokens_per_expert);
    size_t o = 0;
    g.off_pool = o; o = align_up(o + size_t(EL) * world * TCAP * pool_rx(int(H)));
    g.off_rflag = o; o = align_up(o + size_t(world) * 4);
    g.off_comb = o; o = align_up(o + size_t(TCAP) * TOPK * H * 2);
    g.off_cflag = o; o = align_up(o + size_t(world) * 4);
    g.off_route = o; o = align_up(o + 2 * size_t(world) * EL * 4 + 2 * size_t(world) * 8);
    g.off_rtflag = o; o = align_up(o + size_t(world) * 4);
    g.total = o;
    CHECK_CUDA(cudaMalloc(&g.local_alloc, g.total));
    CHECK_CUDA(cudaMemset(g.local_alloc, 0, g.total));
    allocate_workspace(g, rows, int(H), int(I));
    CHECK_CUDA(cudaMalloc(&g.ctr, size_t(g.ctr_ints) * sizeof(int)));
    CHECK_CUDA(cudaMemset(g.ctr, 0, size_t(g.ctr_ints) * sizeof(int)));
    int dev;
    CHECK_CUDA(cudaGetDevice(&dev));
    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
    init_grids<false>(prop.multiProcessorCount);
    init_grids<true>(prop.multiProcessorCount);
    if (tiny_capacity)
        allocate_workspace(g.wide, size_t(EL) * g.tokens_per_expert, int(H), int(I));
    cudaIpcMemHandle_t h;
    CHECK_CUDA(cudaIpcGetMemHandle(&h, g.local_alloc));
    auto t = torch::empty({int64_t(sizeof(h))}, torch::dtype(torch::kUInt8));
    std::memcpy(t.data_ptr(), &h, sizeof(h));
    return t;
}

void open_peers(std::vector<torch::Tensor> handles) {
    for (int w = 0; w < g.world; ++w) {
        if (w == g.rank) {
            g.peer_base[w] = g.local_alloc;
            continue;
        }
        cudaIpcMemHandle_t h;
        std::memcpy(&h, handles[w].data_ptr(), sizeof(h));
        CHECK_CUDA(cudaIpcOpenMemHandle(&g.peer_base[w], h, cudaIpcMemLazyEnablePeerAccess));
    }
}

std::vector<int64_t> grid_sizes(bool compact) {
    const int *grid = g.grid[compact];
    return {grid[1], grid[2], grid[3], grid[4], grid[5], grid[6], grid[7], grid[8]};
}

std::vector<int64_t> counters() {
    std::vector<int> h(g.ctr_ints);
    CHECK_CUDA(cudaMemcpy(h.data(), g.ctr, size_t(g.ctr_ints) * sizeof(int), cudaMemcpyDeviceToHost));
    return std::vector<int64_t>(h.begin(), h.end());
}

template <bool Compact>
static void launch(const Args &a, int nt, const Workspace &workspace, cudaStream_t stream) {
    const int *grid = g.grid[Compact];
    switch (nt) {
        case 8: h20_v2_mega_moe_kernel<8, Compact><<<grid[8], kThreads, dyn_smem_for(8, Compact), stream>>>(a, workspace.tm_x, workspace.tm_inter); break;
        case 7: h20_v2_mega_moe_kernel<7, Compact><<<grid[7], kThreads, dyn_smem_for(7, Compact), stream>>>(a, workspace.tm_x, workspace.tm_inter); break;
        case 6: h20_v2_mega_moe_kernel<6, Compact><<<grid[6], kThreads, dyn_smem_for(6, Compact), stream>>>(a, workspace.tm_x, workspace.tm_inter); break;
        case 5: h20_v2_mega_moe_kernel<5, Compact><<<grid[5], kThreads, dyn_smem_for(5, Compact), stream>>>(a, workspace.tm_x, workspace.tm_inter); break;
        case 4: h20_v2_mega_moe_kernel<4, Compact><<<grid[4], kThreads, dyn_smem_for(4, Compact), stream>>>(a, workspace.tm_x, workspace.tm_inter); break;
        case 3: h20_v2_mega_moe_kernel<3, Compact><<<grid[3], kThreads, dyn_smem_for(3, Compact), stream>>>(a, workspace.tm_x, workspace.tm_inter); break;
        case 2: h20_v2_mega_moe_kernel<2, Compact><<<grid[2], kThreads, dyn_smem_for(2, Compact), stream>>>(a, workspace.tm_x, workspace.tm_inter); break;
        default:
            if (H20V2_GIN && a.Town <= 8 && g.TCAP <= 65535)
                h20_v2_mega_moe_kernel<1, Compact, false, true><<<g.grid_small_gin[Compact], kThreads, dyn_smem_for(1, Compact), stream>>>(a, workspace.tm_x, workspace.tm_inter);
            else if (g.TCAP <= 65535)
                h20_v2_mega_moe_kernel<1, Compact><<<grid[1], kThreads, dyn_smem_for(1, Compact), stream>>>(a, workspace.tm_x, workspace.tm_inter);
            else
                h20_v2_mega_moe_kernel<1, Compact, true><<<grid[1], kThreads, dyn_smem_for(1, Compact), stream>>>(a, workspace.tm_x, workspace.tm_inter);
    }
}

void run(torch::Tensor x, torch::Tensor x_sf, torch::Tensor topk_ids, torch::Tensor topk_w, torch::Tensor out,
         torch::Tensor w13, torch::Tensor rs13, torch::Tensor w2, torch::Tensor rs2, double clamp, int64_t tile_tokens,
         c10::optional<torch::Tensor> stamps, std::vector<int64_t> gin) {
    TORCH_CHECK(topk_ids.scalar_type() == torch::kInt64 && topk_w.scalar_type() == torch::kFloat32 &&
                (x.scalar_type() == torch::kBFloat16 || x_sf.scalar_type() == torch::kFloat32),
                "topk_ids int64, topk_w / x_sf fp32");
    Args a{};
    if (x.scalar_type() == torch::kBFloat16) {
        TORCH_CHECK(H20V2_QOQ && !H20V2_GIN, "bf16 input: the QoQ EP8 build only");
        a.xb = reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr());
    } else {
        a.x = reinterpret_cast<const uint8_t *>(x.data_ptr());
        a.x_sf = x_sf.data_ptr<float>();
    }
    a.topk_ids = topk_ids.data_ptr<int64_t>();
    a.topk_w = topk_w.data_ptr<float>();
    a.out = reinterpret_cast<__nv_bfloat16 *>(out.data_ptr());
    const int64_t l1_rows = int64_t(g.EL) * (2 * g.I) * (g.H / 128);
    const int64_t l2_rows = int64_t(g.EL) * g.H * (g.I / 128);
    const bool compact = w13.numel() == l1_rows * 68;
    const int row_bytes = compact ? 68 : 80;
    TORCH_CHECK(w13.element_size() == 1 && w2.element_size() == 1 && w13.is_contiguous() && w2.is_contiguous() &&
                w13.numel() == l1_rows * row_bytes && w2.numel() == l2_rows * row_bytes,
                "FC1 and FC2 require matching contiguous H20 weight layouts");
    a.w13 = reinterpret_cast<const uint8_t *>(w13.data_ptr());
    a.w2 = reinterpret_cast<const uint8_t *>(w2.data_ptr());
    a.rs13 = rs13.data_ptr<float>();
    a.rs2 = rs2.data_ptr<float>();
    a.inter = g.inter;
    a.inter_s = g.inter_s;
    a.xd = g.xd, a.xsd = g.xsd, a.tinfo = g.tinfo;
    a.xsumd = g.xsumd, a.inter_sum = g.inter_sum;
    a.ctr = g.ctr;
    a.ctr_row_done = g.ctr_row_done;
    a.tokens_per_expert = g.tokens_per_expert;
    TORCH_CHECK(!stamps.has_value() || H20V2_STAMPS, "phase stamps require a developer build with H20V2_STAMPS=1");
    a.stamps = stamps.has_value() ? reinterpret_cast<unsigned long long *>(stamps->data_ptr()) : nullptr;
    for (int w = 0; w < g.world; ++w) {
        uint8_t *b = static_cast<uint8_t *>(g.peer_base[w]);
        a.peers.pool[w] = b + g.off_pool;
        a.peers.recv_flag[w] = reinterpret_cast<int *>(b + g.off_rflag);
        a.peers.comb[w] = reinterpret_cast<__nv_bfloat16 *>(b + g.off_comb);
        a.peers.comb_flag[w] = reinterpret_cast<int *>(b + g.off_cflag);
        a.peers.route[w] = reinterpret_cast<int *>(b + g.off_route);
        a.peers.route_flag[w] = reinterpret_cast<int *>(b + g.off_rtflag);
    }
    a.T = a.Town = int(x.size(0));
    if (!gin.empty()) {  // [dev_comm, win, base, node, max_own, contexts]: EP16 over 2T rows
        TORCH_CHECK(H20V2_GIN && gin.size() == 6, "EP16 needs the GIN build and its 6 session values");
        a.gin = deep_gemm::H20Ep16Gin{reinterpret_cast<const void *>(gin[0]), reinterpret_cast<void *>(gin[1]),
                                      reinterpret_cast<uint8_t *>(gin[2]), uint32_t(gin[3]), uint32_t(a.Town),
                                      uint32_t(gin[4]), uint32_t(gin[5])};
        TORCH_CHECK(a.Town <= int(gin[4]), "EP16: own rows exceed the allocated window");
        a.T = 2 * a.Town;
    }
    TORCH_CHECK(a.T <= g.TCAP, "T exceeds TCAP");
    a.H = g.H, a.I = g.I, a.EL = g.EL, a.W = g.world, a.TOPK = g.TOPK, a.TCAP = g.TCAP, a.rank = g.rank;
    a.clamp = float(clamp);
    const float per_expert = float(H20V2_GIN ? a.Town : a.T) * a.TOPK / a.EL;
    int nt = per_expert > 56 ? 8 : per_expert > 48 ? 7 : per_expert > 40 ? 6 : per_expert > 32 ? 5
           : per_expert > 24 ? 4 : per_expert > 16 ? 3 : per_expert > 8 ? 2 : 1;
    // Preserve exact main small-T crossovers on EP8 (Town <= 64) for all shapes (including arbitrary off-grid T).
    if (a.W == 8 && !H20V2_GIN && a.Town <= 64) {
        if (a.H == 4096 && a.I == 1536 && a.EL == 80 && a.TOPK == 8) {
            nt = 1;
        } else {
            nt = per_expert >= 32 ? 4 : per_expert >= 16 ? 2 : 1;
            if (a.H == 5120 && a.I == 2304 && a.EL == 48 && a.TOPK == 6 && a.Town == 64) nt = 2;
            if (a.H == 4096 && a.I == 2048 && a.EL == 32 && a.TOPK == 6 && a.Town == 40) nt = 2;
        }
    }
    if (tile_tokens > 0) nt = int(tile_tokens / kTile);
    TORCH_CHECK((nt >= 1 && nt <= 8) && (tile_tokens <= 0 || tile_tokens == nt * kTile),
                "tile_tokens: 8, 16, 24, 32, 40, 48, 56 or 64");
    const Workspace &workspace = nt > 1 && g.wide.xd ? g.wide : static_cast<const Workspace &>(g);
    a.inter = workspace.inter, a.inter_s = workspace.inter_s;
    a.xd = workspace.xd, a.xsd = workspace.xsd, a.tinfo = workspace.tinfo;
    a.xsumd = workspace.xsumd, a.inter_sum = workspace.inter_sum;
    auto stream = c10::cuda::getCurrentCUDAStream();
    g.last_grid = (H20V2_GIN && nt == 1 && a.Town <= 8 && g.TCAP <= 65535) ? g.grid_small_gin[compact] : g.grid[compact][nt];
    if (compact)
        launch<true>(a, nt, workspace, stream);
    else
        launch<false>(a, nt, workspace, stream);
    CHECK_CUDA(cudaGetLastError());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("init", &init);
    m.def("open_peers", &open_peers);
    m.def("grid_sizes", &grid_sizes, pybind11::arg("compact") = false);
    m.def("last_grid", []() { return g.last_grid; });
    m.def("counters", &counters);
    m.def("run", &run);
}
