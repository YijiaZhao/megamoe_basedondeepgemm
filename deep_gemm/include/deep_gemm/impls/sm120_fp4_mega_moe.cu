/**
 * SM120 decode MegaMoE, W4A4 (FP4 weights x FP4 activations) and W4A8 (MXFP4 weights x MXFP8 activations), EP over
 * PCIe P2P, one persistent kernel per rank.
 * Dataflow: dispatch (FP4 quant + P2P push) -> FC1 +
 * SwiGLU (swap-AB mma.sync) -> FC2 -> P2P push back -> top-k combine, epoch-tagged flags, no cross-rank barriers.
 * One format per build (SM120_FP4_NV):
 *   0 MXFP4: E2M1, UE8M0 scale per 32 values; mma.sync kind::mxf4nvf4 scale_vec::2X m16n8k64.
 *   1 NVFP4: E2M1, UE4M3 scale per 16 values and fp32 global scales (per expert for the weights, per tensor for the
 *            FC1 / FC2 inputs, all dequant factors); mma.sync kind::mxf4nvf4 scale_vec::4X m16n8k64.
 * One MMA covers K64 and the expert inputs are half the bytes of W4A8.
 * SM120_FP4_A8 = 1 builds W4A8 instead: activations E4M3 with a UE8M0 scale per 32, two mma.sync kind::mxf8f6f4
 * m16n8k32 per K64, weights in the W4A8 kernel's layout (`sm120.py` transform; lane word pairs {x, y} / {z, w} = K32
 * steps, a byte = row g's nibble | row g+8's << 4).
 *
 * Weight layout (offline): per expert [rows/16 blocks][K/64][32 lanes] uint4; lane (g, c) holds {row g, k c*8..c*8+7},
 * {row g+8, same k}, {row g, k 32+c*8..}, {row g+8, same k}, 8 E2M1 per word, low nibble first (the MMA A fragment).
 * W13 block b = gate rows 8b..8b+7 then up rows 8b..8b+7 (SwiGLU pairs land in one thread: acc rows g and g+8).
 * Scales [blocks][K/kSfWordK][16 rows] u32, byte s = scale of the s-th K group of the word (4 groups per word).
 * Every spin wait times out after kSpinNs and reports through the error word; the last CTA out then traps (the
 * process gets a CUDA error) instead of carrying the out-of-step state into the next call.
 *
 * NIC transport (SM120_FP4_GIN=1, NCCL Device API): the buffer is one NCCL symmetric window (the same layout on every
 * rank) and the ranks in Gin::mask (e.g. on another host) are reached with GIN puts through the NIC instead of P2P
 * stores. A payload is staged in this rank's window first, then put to the peer's receive region: the token rows
 * (values, scales, metadata) for one GIN peer packed in (its local expert, slot) order and put once, after the whole
 * dispatch (one put per row was bound by the NIC's message rate); the partials of a finished FC2 tile go back as one
 * put per GIN source, its rows packed the same way. Each put adds its rows (1 for the routing
 * counts) to a signal of the receiver, one per source and kind; the receiver knows how many rows to expect and waits
 * for the cumulative signal instead of a flag.
 *
 * Which pairs use P2P and which GIN is a per-pair transport table (deep_gemm/mega/sm120_fp4_transport.py, the rules of
 * FlashInfer's Cake SM120 MegaMoE); the GIN build also carries Cake's setup-time transport probe (`probe_round`), which
 * times one all-to-all round over a candidate table in the window's pool (inbox) and GIN staging (source) regions.
 */
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <chrono>
#include <climits>
#include <cstdint>
#include <cstring>
#include <thread>
#include <type_traits>
#include <vector>

#ifndef SM120_FP4_GIN
#define SM120_FP4_GIN 0
#endif
// GIN code is device-pass only: NCCL's device headers do not compile in nvcc's host pass
#if SM120_FP4_GIN && defined(__CUDA_ARCH__)
#define SM120_FP4_GIN_DEVICE 1
#include <nccl_device.h>
#else
#define SM120_FP4_GIN_DEVICE 0
#endif

#define CHECK_CUDA(x)                                                                      \
    do {                                                                                   \
        cudaError_t e_ = (x);                                                              \
        TORCH_CHECK(e_ == cudaSuccess, "CUDA error: ", cudaGetErrorString(e_), " @ ", #x); \
    } while (0)

#ifndef SM120_FP4_NV
#define SM120_FP4_NV 0
#endif
#ifndef SM120_FP4_A8
#define SM120_FP4_A8 0
#endif
#ifndef SM120_XRING
#define SM120_XRING 1
#endif
constexpr bool kNv = SM120_FP4_NV;
constexpr bool kA8 = SM120_FP4_A8;
static_assert(!(kNv && kA8));
constexpr int kXB = kA8 ? 1 : 2;       // activation values per byte
constexpr int kSfVec = kNv ? 16 : 32;  // values per block scale
constexpr int kSfWordK = 4 * kSfVec;   // K covered by one u32 of scales
constexpr int kQW = kSfVec / (4 * kXB);  // u32 per quantized scale group

constexpr int kWarps = 8;
constexpr int kNbPerWarp = 1;
constexpr int kRowsPerItem = kWarps * kNbPerWarp * 16;  // 128 weight rows per work item
constexpr int kTile = 8;                                // tokens per MMA (N); an item takes NT of them
constexpr int kMaxNt = 8;
constexpr size_t kPf0Bytes = size_t(64) << 20;          // t=0 L2 prefetch budget over the locally known experts
constexpr int kUnroll = 4;
// group size: the default build takes up to 16 ranks; deep_gemm/mega/sm120_fp4.py builds groups of 17 to 32 ranks with
// -DSM120_FP4_MAX_WORLD=32 (the '_w32' build, EP32: 4 hosts x 8 GPUs)
#ifndef SM120_FP4_MAX_WORLD
#define SM120_FP4_MAX_WORLD 16
#endif
constexpr int kMaxWorld = SM120_FP4_MAX_WORLD;
constexpr int kMaxEl = 4096 / kMaxWorld;  // local experts: 256 (128 in the 32-rank build), Map::cnt keeps its size
constexpr uint64_t kSpinNs = 30000000000ull;

constexpr int kErrDispatchWait = 1, kErrL1Wait = 2, kErrCombineWait = 3, kErrRouteWait = 4;
constexpr int kCtrDispatch = 0, kCtrQueue = 1, kCtrL2Done = 2, kCtrErr = 3, kCtrExit = 4, kCtrEpoch = 5;
constexpr int kCtrFlag = 8, kCtrL1 = 16;  // kCtrFlag: local copies (epoch) of the route / rows / combine flags
// GIN rows in chunks: chunks landed from every GIN source (reset per call), the lock of the CTA that polls them
constexpr int kCtrRdy = 12, kCtrRdyLock = 13;
#ifndef SM120_DISP_CHUNKS
#define SM120_DISP_CHUNKS 4
#endif
// GIN dispatch: a peer's rows go in kDispChunks puts, chunk g its local experts [g EL / G, (g + 1) EL / G), each on
// its own signal; an FC1 item waits for its expert's chunk from every GIN source instead of for every row, so the
// FC1s start while the rows still stream in. Only for a pair with n W rows of at least kChunkBytesW (n its rows of
// pool_rx bytes; DeepSeek-V4.1 W4A8: ~86 tokens per rank at top-6, balanced, W4A4 twice that): with fewer the dispatch
// is short and the chunk waits cost more than they overlap (DeepSeek-V4.1 at EP32, W4A8 8-64 tokens per rank: +4-8 %,
// W4A4 96: +5 %; W4A8 96-512: -2 to -21 %). The value is the HLJ EP8-32 crossover, not tuned beyond. The host turns
// it into rows (Args::chunk_rows): a byte product in the kernel costs 15-20 % at 1-64 tokens per rank (code generation)
constexpr int kDispChunks = SM120_DISP_CHUNKS, kMaxChunks = 16;
constexpr long long kChunkBytesW = 512ll * (5120 + 5120 / 32 + 16);  // 512 W4A8 rows of H 5120
static_assert(kDispChunks >= 1 && kDispChunks <= kMaxChunks);
// GIN: FC2 items done per tile (reset per call), cumulative signal totals received per kind and source (u64, kept)
constexpr int kMaxTiles = 16640;  // sum over local experts of ceil(rows / 8): EL + W * TCAP * TOPK / 8 (TCAP 1024 at EP16, top-8)
constexpr int kCtrTile = kCtrL1 + kMaxEl, kCtrCum = kCtrTile + kMaxTiles;
constexpr int kCtrInts = kCtrCum + 2 * (3 + kMaxChunks) * kMaxWorld;
static_assert(kCtrCum % 2 == 0, "the cumulative GIN totals must be 8-byte aligned");
constexpr int kSigRoute = 0, kSigRows = kMaxWorld, kSigComb = 2 * kMaxWorld;  // GIN signal ids, + source rank
// transport probe: GIN data signals [kSigProbe, + kMaxWorld), barrier signals [kSigProbe + kMaxWorld, + kMaxWorld)
// (sm120_fp4_mega_moe_gin.cu: (5 + kMaxChunks) kMaxWorld); the window's probe LSA signal slots: data [0, kMaxWorld),
// barrier [kMaxWorld, 2 kMaxWorld) by source rank, kProbeSigStride u32 apart
constexpr int kSigProbe = 3 * kMaxWorld, kProbeSigStride = 32;
constexpr int kSigChunk = 5 * kMaxWorld;  // + chunk * kMaxWorld + source rank
__host__ __device__ __forceinline__ int chunk_first(int g, int EL) { return g * EL / kDispChunks; }  // its first expert
__host__ __device__ __forceinline__ bool chunked(int n, int W, int chunk_rows) { return n * W >= chunk_rows; }

// a pool row: H/kXB E2M1 / E4M3 values, H/kSfVec scale bytes (padded, sf_rx), then 16 bytes holding the int source token*8 + k
// (the scale bytes padded to 16, so rows stay 16 B aligned: H / kSfVec need not be a multiple of 16, e.g. H 3840)
__host__ __device__ __forceinline__ int sf_rx(int H) { return (H / kSfVec + 15) / 16 * 16; }
__host__ __device__ __forceinline__ int pool_rx(int H) { return H / kXB + sf_rx(H) + 16; }
// a combine (FC2 partial) row: H bf16, or (kComb != 0) H int8 / FP8 E4M3 then one fp32 scale per kRowsPerItem columns (one FC2
// item's columns: the item quantizes its own block), padded to 16 B. int8 halves the bytes that go back over PCIe /
// the NIC: from ~128 tokens per rank the all-to-all, not the weight stream, sets the layer's time (README shape EP8:
// 2.06 us per token per rank at 192-256 = 34 GB/s, the every-GPU-to-7-peers P2P bandwidth)
__host__ __device__ __forceinline__ int comb_rx(int H, bool q8) {
    return q8 ? H + (H / kRowsPerItem * 4 + 15) / 16 * 16 : H * 2;
}

struct Peers {
    uint8_t *pool[kMaxWorld];       // [EL][W][TCAP] pool rows                    (dest-owned)
    int *recv_flag[kMaxWorld];      // [W] epoch
    uint8_t *comb[kMaxWorld];       // [TCAP][TOPK] combine rows (comb_rx)  (src-owned)
    int *comb_flag[kMaxWorld];      // [W] epoch
    int *route[kMaxWorld];          // [2][W][EL]: tokens each source rank sends to each expert, by epoch parity (dest-owned)
    int *route_flag[kMaxWorld];     // [W] epoch
};

// NIC transport: window offsets of the receive regions (the P2P layout) and of this rank's staging regions, and the
// staging pointers. mask 0 (always without SM120_FP4_GIN): every peer over P2P.
struct Gin {
    const void *comm;  // ncclDevComm const * (device memory)
    void *win;         // ncclWindow_t of the whole buffer
    uint32_t mask;     // bit w: rank w is reached with GIN puts
    int nctx;          // GIN contexts: CTA b posts on context b % nctx; a signal is the sum over them
    size_t off_pool, off_route, off_rcomb, st_route, st_row, st_comb, off_rrow;
    int *s_route;           // [2][W][EL] this rank's token counts for each GIN peer's experts, by epoch parity
    uint8_t *s_row;         // [W][TCAP*TOPK] pool rows of the copies to each GIN peer, packed (its local expert, slot)
    const uint8_t *r_row;   // [W][TCAP*TOPK] pool rows from each GIN source, packed the same way
    uint8_t *s_comb;  // [W][TCAP*TOPK] combine rows: partials for each GIN source, packed (local expert, slot)
    uint8_t *r_comb;  // [W][TCAP*TOPK] combine rows: partials from each GIN expert rank, packed the same way
    int *cidx;              // [TCAP][TOPK] packed index at the GIN expert rank of copy (t, k)
};

struct Args {
    const __nv_bfloat16 *x;   // [T][H]
    const int *topk_ids;      // [T][TOPK] global expert ids
    const float *topk_w;      // [T][TOPK]
    __nv_bfloat16 *out;       // [T][H]
    const uint4 *w13;         // [EL] packed
    const uint32_t *ws13;
    const uint4 *w2;
    const uint32_t *ws2;
    const float *gscale;      // NVFP4: [0] FC1 input, [1] FC2 input, [2, 2+EL) W13, [2+EL, 2+2EL) W2; MXFP4: unused
    uint8_t *inter;           // [EL][W*TCAP][I/kXB] E2M1 / E4M3 (local)
    uint32_t *inter_s;        // [EL][W*TCAP][I/kSfWordK]
    int *ctr;                 // kCtrInts
    unsigned long long *stamps;  // optional [grid][16] globaltimer stamps (debug)
    Peers peers;
    Gin gin;
    int T, H, I, EL, W, TOPK, TCAP, rank;
    int chunk_rows;           // n W rows from which a GIN pair's rows go in chunks (chunked(); INT_MAX: never)
    float swiglu_limit;
    bool xring;               // token rows 16 B aligned: items of >= 32 tokens stage them in shared memory
};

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
// flag store; every caller has fenced its data with __threadfence_system first (a release store costs ~1 us more)
__device__ __forceinline__ void st_release_sys(int *p, int v) { *reinterpret_cast<volatile int *>(p) = v; }
__device__ __forceinline__ bool wait_ge(const int *p, int v, bool sys) {
    const uint64_t t0 = gtime();
    while ((sys ? ld_acquire_sys(p) : ld_acquire_gpu(p)) < v)
        if (gtime() - t0 > kSpinNs) return false;
    return true;
}

__device__ __forceinline__ unsigned long long *gin_cum(int *ctr) {  // [3 kinds][kMaxWorld sources]
    return reinterpret_cast<unsigned long long *>(ctr + kCtrCum);
}
#if SM120_FP4_GIN_DEVICE
__device__ __forceinline__ bool is_gin(const Args &a, int w) { return (a.gin.mask >> w) & 1u; }
// the puts spread over the contexts' queue pairs by CTA and peer: the puts one CTA posts to several peers at once (a
// thread per peer) go out in parallel instead of queueing on one context
// (ctx >= 0: that context, which the receiver can tell from the pair alone)
__device__ __forceinline__ void gin_put(const Args &a, int peer, size_t dst_off, size_t src_off, size_t bytes, int sig,
                                        int add, int ctx = -1) {
    const ncclDevComm &c = *static_cast<const ncclDevComm *>(a.gin.comm);
    const ncclWindow_t win = static_cast<ncclWindow_t>(a.gin.win);
    ncclGin(c, ctx >= 0 ? ctx : (int(blockIdx.x) + peer) % a.gin.nctx)
        .put(ncclTeamWorld(c), peer, win, dst_off, win, src_off, bytes,
             ncclGin_WeakSignalAdd{ncclGinSignal_t(sig), uint64_t(add)});
}
// thread spins until GIN signal sig, summed over the contexts, reaches target (64-bit rolling compare)
__device__ __forceinline__ bool gin_wait(const Args &a, int sig, unsigned long long target) {
    const ncclDevComm &c = *static_cast<const ncclDevComm *>(a.gin.comm);
    const uint64_t t0 = gtime();
    while (true) {
        unsigned long long v = 0;
        for (int x = 0; x < a.gin.nctx; ++x) v += ncclGin(c, x).readSignal(static_cast<ncclGinSignal_t>(sig));
        if (static_cast<long long>(v - target) >= 0) return true;
        if (gtime() - t0 > kSpinNs) return false;
    }
}
#else
__device__ __forceinline__ constexpr bool is_gin(const Args &, int) { return false; }
#endif

// Wait for every peer's flag (written over PCIe), or for a GIN peer's signal to reach target(w). One CTA polls them,
// a thread per peer, and republishes on a local word that the other CTAs wait on: with every CTA polling, the loads
// delay the flags' arrival by microseconds.
template <class Target>
__device__ __forceinline__ bool wait_peers(const Args &a, const int *flags, int W, int epoch, int *local, bool poller,
                                           int sig, Target target) {
    if (!poller) return threadIdx.x != 0 || wait_ge(local, epoch, false);
    if (threadIdx.x >= 32) return true;
    const int w = threadIdx.x;
    bool ok = true;
    if (w < W) {
#if SM120_FP4_GIN_DEVICE
        if (is_gin(a, w))
            ok = gin_wait(a, sig + w, target(w));
        else
#endif
            ok = wait_ge(flags + w, epoch, true);
    }
    if (__all_sync(0xffffffffu, ok) && threadIdx.x == 0) atomicExch(local, epoch);
    return ok;
}

// D[16 x 8] += A[16 x 64] B[64 x 8], E2M1 x E2M1 with block scales (A row g's from lane c even, g+8's from c odd,
// B column g's from every lane of the quad; byte s = K group s)
__device__ __forceinline__ void mma_fp4(float (&d)[4], const uint4 &a, uint32_t b0, uint32_t b1, uint32_t sfa,
                                        uint32_t sfb) {
#if SM120_FP4_NV
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
#else
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
#endif
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "r"(sfa), "h"(uint16_t{0}), "h"(uint16_t{0}),
          "r"(sfb), "h"(uint16_t{0}), "h"(uint16_t{0}));
}

__device__ __forceinline__ void mma_w4a8(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t sfa,
                                         uint16_t byte_a, uint32_t sfb, uint16_t byte_b) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3."
        "f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"(byte_a), "h"(uint16_t{0}),
          "r"(sfb), "h"(byte_b), "h"(uint16_t{0}));
}
__device__ __forceinline__ void expand(uint32_t w, uint32_t &lo, uint32_t &hi) {  // packed E2M1 -> one per byte
    lo = (w & 0x0F0F0F0Fu) << 2;
    hi = (w >> 2) & 0x3C3C3C3Cu;
}

__device__ __forceinline__ uint32_t sm_u32(const void *p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
    uint32_t ok;
    do {
        asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}"
                     : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
    } while (!ok);
}

// Activation ring (W4A8 items of 32 / 64 tokens, W4A4 of 64): the item's token rows reach shared memory a K256 step at a time, once per
// CTA for its 8 warps (each read them from L1 / L2 before). Every warp copies its 1/8 of a stage with 16 B cp.async
// (per-row TMA bulk copies are too slow at 128-256 B a row) and arrives on the stage's full barrier when they land;
// every warp arrives on the stage's empty barrier once its MMAs are done with it, and a stage is refilled only after
// all 8 have: no CTA-wide sync, a warp may run ahead of the slowest by up to S - 2 steps. Padding rows are not
// copied (their MMA columns are never stored). Overlays s_tile.
constexpr int kXRowB = 256 / kXB;   // one token row's bytes per K256 step
constexpr int kXPad = kXRowB + 16;  // stage row stride
__host__ __device__ constexpr int xstages(int nt) {
    // W4A4 32-token items too: they are the EP16 width at e >= 32 for H 4096 (HLJ: 2-12 % faster than 64-token items)
    return SM120_XRING ? (nt >= 8 ? (kA8 ? 3 : 4) : nt >= 4 ? 3 : 0) : 0;
}
__host__ __device__ constexpr int xring_bytes(int nt) { return xstages(nt) * nt * kTile * kXPad; }
struct XRing {
    char *st;                    // [S][kT][kXPad]
    uint64_t *full, *empty;      // [S] each
    uint32_t seq;                // stage uses so far (the barriers' phases), the same in every thread
    int ntok;                    // the item's tokens: the stage rows past it (padding) are not copied
    bool on;                     // the rows are 16 B aligned (else the item reads them from global memory)
};
// item_gemm with the activation ring (xg.on, NT >= 4); the weights stay a register stream
template <int NT>
__device__ __forceinline__ void item_gemm_ring(float (&acc)[kNbPerWarp][NT][4], const uint4 *W, const uint32_t *WS,
                                               int nb0, int K, const uint32_t *const (&xrow)[NT],
                                               const uint32_t *const (&xsrow)[NT], int lane, XRing &xg) {
    constexpr int kS = xstages(NT), kT = NT * kTile;
    const int warp = threadIdx.x / 32, g = lane / 4, c = lane % 4;
    const int kch = K / 64, kw = K / kSfWordK, nst = kch / kUnroll;
    const uint4 *wp[kNbPerWarp];
    const uint32_t *sp[kNbPerWarp];
#pragma unroll
    for (int j = 0; j < kNbPerWarp; ++j) {
        wp[j] = W + size_t(nb0 + j) * kch * 32 + lane;
        sp[j] = WS + size_t(nb0 + j) * kw * 16 + g + (lane & 1) * 8;
    }
#pragma unroll
    for (int j = 0; j < kNbPerWarp; ++j)
#pragma unroll
        for (int s = 0; s < NT; ++s) acc[j][s][0] = acc[j][s][1] = acc[j][s][2] = acc[j][s][3] = 0.f;
    constexpr int kSw = kNv ? kUnroll : kUnroll / 2;
    uint4 wv[kNbPerWarp][kUnroll];
    uint32_t sfa[kNbPerWarp][kSw];
    auto load = [&](int k0, uint4 (&w)[kNbPerWarp][kUnroll], uint32_t (&sf)[kNbPerWarp][kSw]) {
#pragma unroll
        for (int u = 0; u < kUnroll; ++u)
#pragma unroll
            for (int j = 0; j < kNbPerWarp; ++j) w[j][u] = __ldcs(wp[j] + (k0 + u) * 32);
#pragma unroll
        for (int q = 0; q < kSw; ++q)
#pragma unroll
            for (int j = 0; j < kNbPerWarp; ++j) sf[j][q] = __ldg(sp[j] + (k0 * kSw / kUnroll + q) * 16);
    };
    // every warp fills its NT rows of each stage (rows warp * NT .., all of sub-tile warp * NT / 8) with 16 B cp.async:
    // lane chunk m is the warp's row (lane + 32 m) / kCpr, 16 B column lane % kCpr
    constexpr int kCpr = kXRowB / 16, kM = NT * kCpr / 32;
    static_assert(32 % kCpr == 0 && kM >= 1, "chunks per lane");
    const uint32_t *xw = xrow[0];
#pragma unroll
    for (int s = 1; s < NT; ++s)
        if (s == warp * NT / kTile) xw = xrow[s];
    const char *src[kM];
    uint32_t doff[kM];
    bool real[kM];
#pragma unroll
    for (int m = 0; m < kM; ++m) {
        const int k = (lane + 32 * m) / kCpr, gq = (warp * NT) % kTile + k;  // the row's token in sub-tile warp*NT/8
        src[m] = reinterpret_cast<const char *>(__shfl_sync(0xffffffffu, reinterpret_cast<unsigned long long>(xw), gq * 4)) +
                 (lane % kCpr) * 16;
        doff[m] = (warp * NT + k) * kXPad + (lane % kCpr) * 16;
        real[m] = warp * NT + k < xg.ntok;
    }
    const uint32_t seq = xg.seq;
    auto issue = [&](int i) {  // this warp's share of K256 step i -> stage use seq + i
        const uint32_t u = seq + uint32_t(i), slot = u % kS;
        if (u >= uint32_t(kS)) mbar_wait(sm_u32(xg.empty + slot), (u / kS - 1) & 1);
        const uint32_t base = sm_u32(xg.st + slot * (kT * kXPad));
#pragma unroll
        for (int m = 0; m < kM; ++m)
            if (real[m])
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(base + doff[m]),
                             "l"(src[m] + size_t(i) * kXRowB)
                             : "memory");
        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(sm_u32(xg.full + slot)) : "memory");
    };
    for (int i = 0; i < min(kS - 1, nst); ++i) issue(i);
#pragma unroll 2
    for (int i = 0; i < nst; ++i) {
        const int k0 = i * kUnroll;
        load(k0, wv, sfa);
        const uint32_t u = seq + uint32_t(i), slot = u % kS;
        mbar_wait(sm_u32(xg.full + slot), (u / kS) & 1);
        const char *xst = xg.st + slot * (kT * kXPad);
        uint4 av[kA8 ? 1 : NT][2];
        uint32_t asf[kA8 ? 1 : NT][kSw];
        if constexpr (!kA8) {
#pragma unroll
            for (int s = 0; s < NT; ++s) {
                const uint4 *x4 = reinterpret_cast<const uint4 *>(xst + (s * kTile + g) * kXPad) + c * 2;
                av[s][0] = x4[0];
                av[s][1] = x4[1];
                if constexpr (kNv) {
                    const uint4 t = *reinterpret_cast<const uint4 *>(xsrow[s] + k0);
                    asf[s][0] = t.x, asf[s][1] = t.y, asf[s][2 % kSw] = t.z, asf[s][3 % kSw] = t.w;
                } else {
                    const uint2 t = *reinterpret_cast<const uint2 *>(xsrow[s] + k0 / 2);
                    asf[s][0] = t.x, asf[s][1 % kSw] = t.y;
                }
            }
        }
#pragma unroll
        for (int u4 = 0; u4 < kUnroll; ++u4) {
            const int kc = k0 + u4;
            if constexpr (kA8) {
                uint4 xv[NT];
#pragma unroll
                for (int s = 0; s < NT; ++s)
                    xv[s] = *reinterpret_cast<const uint4 *>(xst + (s * kTile + g) * kXPad + (c * 16 + u4 * 4) * 4);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int step = kc * 2 + h;
                    const uint16_t sel = uint16_t(step & 3);
                    uint32_t b0[NT], b1[NT], sfb[NT];
#pragma unroll
                    for (int s = 0; s < NT; ++s) {
                        b0[s] = h ? xv[s].z : xv[s].x;
                        b1[s] = h ? xv[s].w : xv[s].y;
                        sfb[s] = xsrow[s][kc / 2];
                    }
#pragma unroll
                    for (int j = 0; j < kNbPerWarp; ++j) {
                        uint32_t wa[4];
                        expand(h ? wv[j][u4].z : wv[j][u4].x, wa[0], wa[1]);
                        expand(h ? wv[j][u4].w : wv[j][u4].y, wa[2], wa[3]);
#pragma unroll
                        for (int s = 0; s < NT; ++s)
                            mma_w4a8(acc[j][s], wa, b0[s], b1[s], sfa[j][u4 / 2], sel, sfb[s], sel);
                    }
                }
                continue;
            }
            uint32_t b0[NT], b1[NT], sfb[NT];
#pragma unroll
            for (int s = 0; s < NT; ++s) {
                b0[s] = u4 & 1 ? av[s][u4 / 2].z : av[s][u4 / 2].x;
                b1[s] = u4 & 1 ? av[s][u4 / 2].w : av[s][u4 / 2].y;
                sfb[s] = kNv ? asf[s][u4] : asf[s][u4 / 2] >> ((u4 & 1) * 16);
            }
#pragma unroll
            for (int j = 0; j < kNbPerWarp; ++j) {
                const uint32_t sa = kNv ? sfa[j][u4] : sfa[j][u4 / 2] >> ((u4 & 1) * 16);
#pragma unroll
                for (int s = 0; s < NT; ++s) mma_fp4(acc[j][s], wv[j][u4], b0[s], b1[s], sa, sfb[s]);
            }
        }
        __syncwarp();
        if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(sm_u32(xg.empty + slot)) : "memory");
        if (i + kS - 1 < nst) issue(i + kS - 1);
    }
    xg.seq = seq + uint32_t(nst);
}

// warp GEMM over one 128-row item and NT n8 token sub-tiles: acc[j][s] = rows (nb0+j)*16 + {g, g+8}, cols = tokens
// s*8 + 2c, 2c+1. Each weight fragment is loaded once (streaming load) and feeds NT MMAs.
// xrow[s]: this lane's token row of sub-tile s (K/kXB bytes, as words), xsrow[s]: its scale words (K/kSfWordK).
template <int NT>
__device__ __forceinline__ void item_gemm(float (&acc)[kNbPerWarp][NT][4], const uint4 *W, const uint32_t *WS, int nb0,
                                          int K, const uint32_t *const (&xrow)[NT], const uint32_t *const (&xsrow)[NT],
                                          int lane, XRing &xg) {
    constexpr int kS = xstages(NT);
    if constexpr (kS > 0) {
        if (xg.on) return item_gemm_ring<NT>(acc, W, WS, nb0, K, xrow, xsrow, lane, xg);
    }
    const int g = lane / 4, c = lane % 4;
    const int kch = K / 64, kw = K / kSfWordK;
    const uint4 *wp[kNbPerWarp];
    const uint32_t *sp[kNbPerWarp];
#pragma unroll
    for (int j = 0; j < kNbPerWarp; ++j) {
        wp[j] = W + size_t(nb0 + j) * kch * 32 + lane;
        sp[j] = WS + size_t(nb0 + j) * kw * 16 + g + (lane & 1) * 8;
    }
#pragma unroll
    for (int j = 0; j < kNbPerWarp; ++j)
#pragma unroll
        for (int s = 0; s < NT; ++s) acc[j][s][0] = acc[j][s][1] = acc[j][s][2] = acc[j][s][3] = 0.f;
    constexpr int kSw = kNv ? kUnroll : kUnroll / 2;  // scale words per unrolled step
    // cold L2: the loop waits on DRAM. With one MMA per weight fragment (NT 1) the next step's weights and scales are
    // loaded explicitly while this step's MMAs run; with NT MMAs per fragment two unrolled steps cover the latency,
    // and a second buffer only costs registers
    constexpr bool kDb = NT == 1;
    uint4 wv[kNbPerWarp][kUnroll], wn[kNbPerWarp][kUnroll];
    uint32_t sfa[kNbPerWarp][kSw], sfn[kNbPerWarp][kSw];
    auto load = [&](int k0, uint4 (&w)[kNbPerWarp][kUnroll], uint32_t (&sf)[kNbPerWarp][kSw]) {
#pragma unroll
        for (int u = 0; u < kUnroll; ++u)
#pragma unroll
            for (int j = 0; j < kNbPerWarp; ++j) w[j][u] = __ldcs(wp[j] + (k0 + u) * 32);
#pragma unroll
        for (int q = 0; q < kSw; ++q)
#pragma unroll
            for (int j = 0; j < kNbPerWarp; ++j) sf[j][q] = __ldg(sp[j] + (k0 * kSw / kUnroll + q) * 16);
    };
    if constexpr (kDb) load(0, wv, sfa);
#pragma unroll 2
    for (int k0 = 0; k0 < kch; k0 += kUnroll) {
        if constexpr (kDb) {
            if (k0 + kUnroll < kch) load(k0 + kUnroll, wn, sfn);
        } else {
            load(k0, wv, sfa);
        }
        // W4A4: this step's activations (aperm order): lane c's 8 words of the K256 block in two 16 B loads, the scale
        // words in one 16 B (NVFP4) / 8 B (MXFP4) load
        uint4 av[kA8 ? 1 : NT][2];
        uint32_t asf[kA8 ? 1 : NT][kSw];
        if constexpr (!kA8) {
#pragma unroll
            for (int s = 0; s < NT; ++s) {
                const uint4 *x4 = reinterpret_cast<const uint4 *>(xrow[s]) + (k0 / 4) * 8 + c * 2;
                av[s][0] = x4[0];
                av[s][1] = x4[1];
                if constexpr (kNv) {
                    const uint4 t = *reinterpret_cast<const uint4 *>(xsrow[s] + k0);
                    asf[s][0] = t.x, asf[s][1] = t.y, asf[s][2 % kSw] = t.z, asf[s][3 % kSw] = t.w;
                } else {
                    const uint2 t = *reinterpret_cast<const uint2 *>(xsrow[s] + k0 / 2);
                    asf[s][0] = t.x, asf[s][1 % kSw] = t.y;
                }
            }
        }
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const int kc = k0 + u;
            if constexpr (kA8) {
                uint4 xv[NT];  // this lane's 4 words of the K64 chunk (aperm order), one 16 B load
#pragma unroll
                for (int s = 0; s < NT; ++s)
                    xv[s] = *reinterpret_cast<const uint4 *>(xrow[s] + (kc >> 2) * 64 + c * 16 + (kc & 3) * 4);
#pragma unroll
                for (int h = 0; h < 2; ++h) {  // the two K32 steps of the fragment
                    const int step = kc * 2 + h;
                    const uint16_t sel = uint16_t(step & 3);
                    uint32_t b0[NT], b1[NT], sfb[NT];
#pragma unroll
                    for (int s = 0; s < NT; ++s) {
                        b0[s] = h ? xv[s].z : xv[s].x;
                        b1[s] = h ? xv[s].w : xv[s].y;
                        sfb[s] = xsrow[s][kc / 2];
                    }
#pragma unroll
                    for (int j = 0; j < kNbPerWarp; ++j) {
                        uint32_t wa[4];
                        expand(h ? wv[j][u].z : wv[j][u].x, wa[0], wa[1]);
                        expand(h ? wv[j][u].w : wv[j][u].y, wa[2], wa[3]);
#pragma unroll
                        for (int s = 0; s < NT; ++s)
                            mma_w4a8(acc[j][s], wa, b0[s], b1[s], sfa[j][u / 2], sel, sfb[s], sel);
                    }
                }
                continue;
            }
            uint32_t b0[NT], b1[NT], sfb[NT];
#pragma unroll
            for (int s = 0; s < NT; ++s) {
                b0[s] = u & 1 ? av[s][u / 2].z : av[s][u / 2].x;
                b1[s] = u & 1 ? av[s][u / 2].w : av[s][u / 2].y;
                sfb[s] = kNv ? asf[s][u] : asf[s][u / 2] >> ((u & 1) * 16);
            }
#pragma unroll
            for (int j = 0; j < kNbPerWarp; ++j) {
                const uint32_t sa = kNv ? sfa[j][u] : sfa[j][u / 2] >> ((u & 1) * 16);
#pragma unroll
                for (int s = 0; s < NT; ++s) mma_fp4(acc[j][s], wv[j][u], b0[s], b1[s], sa, sfb[s]);
            }
        }
        if constexpr (kDb) {
#pragma unroll
            for (int j = 0; j < kNbPerWarp; ++j) {
#pragma unroll
                for (int u = 0; u < kUnroll; ++u) wv[j][u] = wn[j][u];
#pragma unroll
                for (int q = 0; q < kSw; ++q) sfa[j][q] = sfn[j][q];
            }
        }
    }
}

// 8 fp32 -> 8 E2M1 (round to nearest even, saturating), v[0] in the low nibble
__device__ __forceinline__ uint32_t cvt_e2m1x8(const float *v) {
    uint32_t r;
    asm volatile(
        "{\n.reg .b8 b0, b1, b2, b3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
        "mov.b32 %0, {b0, b1, b2, b3};\n}"
        : "=r"(r)
        : "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]));
    return r;
}

// quantize kSfVec values with one block scale; returns the scale byte.
// MXFP4: 2^ceil(log2(amax/6)). NVFP4: E4M3(amax/6 / g), `ginv` = 1/g (g: the tensor's global dequant scale).
// W4A8: E4M3 values, scale 2^ceil(log2(amax/448)).
__device__ __forceinline__ uint8_t quant_fp4(float (&v)[kSfVec], uint32_t (&q)[kQW], float ginv) {
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < kSfVec; ++i) amax = fmaxf(amax, fabsf(v[i]));
    float inv;
    uint8_t sc;
    if constexpr (kA8) {
        const int bits = __float_as_int(__fdiv_rn(amax, 448.f));
        int e = amax > 0.f ? ((bits >> 23) & 0xff) - 127 + ((bits & 0x7fffff) != 0) : -127;
        e = max(-126, min(127, e));
        inv = __int_as_float((127 - e) << 23);
#pragma unroll
        for (int w = 0; w < kQW; ++w) {
            uint32_t word = 0;
#pragma unroll
            for (int b = 0; b < 4; ++b)
                word |= uint32_t(__nv_cvt_float_to_fp8(v[w * 4 + b] * inv, __NV_SATFINITE, __NV_E4M3)) << (8 * b);
            q[w] = word;
        }
        return uint8_t(e + 127);
    }
    if constexpr (kNv) {
        const __nv_fp8_storage_t s8 = __nv_cvt_float_to_fp8(__fdiv_rn(amax, 6.f) * ginv, __NV_SATFINITE, __NV_E4M3);
        const float s = __half2float(__half(__nv_cvt_fp8_to_halfraw(s8, __NV_E4M3)));
        inv = s > 0.f ? __fdiv_rn(ginv, s) : 0.f;  // IEEE divisions: fast-math ones move rounding boundaries
        sc = s8;
    } else {  // exact ceil(log2(amax / 6)) from the bits (fast-math log2f is off by one at powers of two)
        const int bits = __float_as_int(__fdiv_rn(amax, 6.f));
        int e = amax > 0.f ? ((bits >> 23) & 0xff) - 127 + ((bits & 0x7fffff) != 0) : -127;
        e = max(-126, min(127, e));
        inv = __int_as_float((127 - e) << 23);
        sc = uint8_t(e + 127);
    }
#pragma unroll
    for (int i = 0; i < kSfVec; ++i) v[i] *= inv;
#pragma unroll
    for (int w = 0; w < kSfVec / 8; ++w) q[w] = cvt_e2m1x8(v + 8 * w);
    return sc;
}

__device__ __forceinline__ void store_q(uint8_t *dst, const uint32_t (&q)[kQW]) {  // kSfVec / kXB bytes
    if constexpr (kNv) {
        *reinterpret_cast<uint2 *>(dst) = make_uint2(q[0], q[1]);
    } else {
#pragma unroll
        for (int w = 0; w < kQW / 4; ++w)
            reinterpret_cast<uint4 *>(dst)[w] = make_uint4(q[4 * w], q[4 * w + 1], q[4 * w + 2], q[4 * w + 3]);
    }
}

// Activation rows (the staged token rows and the FC1 output) in the GEMM lane's read order, per K256 block.
// W4A4 (32 words): word kc * 8 + h * 4 + c of the MMA order (K64 chunk kc, half h, quad lane c) at c * 8 + kc * 2 + h,
// a lane's 8 words of a step in two 16 B loads instead of 8 scalar ones. W4A8 (64 words, E4M3): word t * 8 + h * 4 + c
// (K32 step t, half h) at c * 16 + t * 2 + h, a lane's 4 words of a K64 chunk in one 16 B load instead of 4
__device__ __forceinline__ int aperm(int w) {
    if constexpr (kA8) {
        const int wl = w & 63;
        return (w - wl) + (wl & 3) * 16 + (wl >> 3) * 2 + ((wl >> 2) & 1);
    }
    const int wl = w & 31;
    return (w - wl) + (wl & 3) * 8 + (wl >> 3) * 2 + ((wl >> 2) & 1);
}
__device__ __forceinline__ void store_q_perm(uint32_t *row, int w0, const uint32_t (&q)[kQW]) {
#pragma unroll
    for (int j = 0; j < kQW; ++j) row[aperm(w0 + j)] = q[j];
}

struct Map {  // per-expert token bookkeeping, built identically by every CTA after the routing exchange
    int cnt[kMaxWorld][kMaxEl];
    int ne[kMaxEl];
    int tiles_prefix[kMaxEl + 1];
    int lag;  // queue: FC2 of tile t follows FC1 of tile t + lag
};

#if SM120_FP4_GIN_DEVICE
// warp: wait until GIN row chunk c has landed from every GIN source; returns the chunks landed (> c), -1 on timeout.
// Whoever holds the lock reads the signals (lane w: source w) and publishes the leading chunks landed on kCtrRdy; the
// others wait on that word.
__device__ __noinline__ int wait_chunk(const Args &a, const Map &m, int c, int lane) {
    int *ctr = a.ctr;
    const ncclDevComm &gc = *static_cast<const ncclDevComm *>(a.gin.comm);
    const uint64_t tw0 = gtime();
    while (true) {
        const int r = __shfl_sync(0xffffffffu, lane == 0 ? ld_acquire_gpu(ctr + kCtrRdy) : 0, 0);
        if (r > c) return r;
        if (gtime() - tw0 > kSpinNs) return -1;
        if (!__shfl_sync(0xffffffffu, lane == 0 ? atomicCAS(ctr + kCtrRdyLock, 0, 1) == 0 : 0, 0)) {
            __nanosleep(256);
            continue;
        }
        // the chunks still out, all at once: relaxed reads of the one context source lane put them on, one fence after
        uint32_t landed = 0;  // bit g: chunk g has landed from this lane's source
        int n = 0;  // rows from this lane's source
        for (int e = 0; e < a.EL && lane < a.W; ++e) n += m.cnt[lane][e];
        if (lane < a.W && is_gin(a, lane) && chunked(n, a.W, a.chunk_rows)) {
            ncclGin gin(gc, (lane + a.rank) % a.gin.nctx);
#pragma unroll
            for (int g = 0; g < kDispChunks; ++g) {
                if (g < r) continue;
                int rows = 0;
                for (int e = chunk_first(g, a.EL); e < chunk_first(g + 1, a.EL); ++e) rows += m.cnt[lane][e];
                const unsigned long long v =
                    gin.readSignal(ncclGinSignal_t(kSigChunk + g * kMaxWorld + lane), 64, cuda::memory_order_relaxed);
                if (static_cast<long long>(v - gin_cum(ctr)[(3 + g) * kMaxWorld + lane] - rows) >= 0) landed |= 1u << g;
            }
        } else {
            landed = ~0u;
        }
        __threadfence();  // the rows of the chunks seen landed are read after this (by the CTAs kCtrRdy releases)
        int nr = r;
        while (nr < kDispChunks && __all_sync(0xffffffffu, (landed >> nr) & 1u)) ++nr;
        if (lane == 0) {
            if (nr > r) {
                __threadfence();
                atomicMax(ctr + kCtrRdy, nr);
            }
            atomicExch(ctr + kCtrRdyLock, 0);
        }
    }
}
#endif

__device__ __forceinline__ void token_src(const Map &m, int el, int j, int W, int &w, int &i) {
    w = 0;
    i = j;
    while (w < W - 1 && i >= m.cnt[w][el]) {
        i -= m.cnt[w][el];
        ++w;
    }
}

// Queue order over the tiles (a tile = one expert's kT tokens; nblk1 FC1 items, nblk2 FC2 items): FC1 of the first
// `lag` tiles, then FC1 of tile t + lag followed by FC2 of tile t, then the last FC2s. The partials leave over PCIe
// during the whole weight stream instead of after the last FC1 (the link, not DRAM, bounds a late FC2 burst), and FC1
// of a tile has finished when its FC2 is claimed.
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
#if SM120_FP4_GIN_DEVICE
// warp: an FC1 item of an expert in row chunk c >= rdy (the chunks this CTA knows landed) waits for that chunk;
// returns the chunks known landed, -1 on timeout
__device__ __noinline__ int gate_item(const Args &a, const Map &m, int item, int nblk1, int nblk2, int rdy, int lane) {
    bool l1;
    int tile_g, rb;
    item_decode(item, m.tiles_prefix[a.EL], nblk1, nblk2, m.lag, l1, tile_g, rb);
    if (!l1) return rdy;
    int el = 0;
    while (m.tiles_prefix[el + 1] <= tile_g) ++el;
    int c = 0;
    while (c + 1 < kDispChunks && chunk_first(c + 1, a.EL) <= el) ++c;
    return c < rdy ? rdy : wait_chunk(a, m, c, lane);
}
#endif

// A CTA's first item is static. The first CTAs dispatch this rank's tokens (and exchange the routing) and reach the
// queue last, so the head of the queue goes to the last CTAs.
__device__ __forceinline__ int first_item(unsigned block, unsigned grid) { return int(grid - 1 - block); }

// kComb: the combine (FC2 partial) rows, 0 bf16 / 1 int8 / 2 FP8 E4M3 (the buffer's comb_dtype); a template parameter,
// so the bf16 kernels are main's code
template <int NT, bool kGate, int kComb>  // tokens per item: NT x 8
// two CTAs per SM (the grid is sized from the occupancy): the register budget is 128, which the unrolled weight loop
// uses to keep loads in flight. 64 tokens per item: one CTA per SM, 255 registers (at 128 the accumulators and the
// step's activations spill)
// kGate (GIN, this rank's T TOPK rows reach kChunkBytesW): an FC1 item waits at its claim for its expert's row chunk from the
// GIN sources that send in chunks. Without, their chunks are all waited for before the queue: the gate's call in the
// queue loop costs ~3 % at 1-32 tokens per rank even when not taken (the loop's registers around the call)
__global__ void __launch_bounds__(kWarps * 32, NT >= 8 ? 1 : 2) sm120_fp4_mega_moe_kernel(Args a) {
    constexpr int kT = kTile * NT;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int H = a.H, I = a.I, EL = a.EL, W = a.W, TOPK = a.TOPK, TCAP = a.TCAP;
    __shared__ Map m;
    __shared__ int s_item, s_ok, s_epoch, s_last, s_rdy;  // s_rdy: GIN row chunks this CTA has seen land
    // L1: [tok][64 inter] / L2: [tok][128 hidden] fp32 / dispatch: one FP4 token row (H/2 + H/kSfVec bytes)
    extern __shared__ __align__(16) float s_dyn[];  // [kT][kRowsPerItem]: tile_smem(NT) bytes at launch
    float (*s_tile)[kRowsPerItem] = reinterpret_cast<float (*)[kRowsPerItem]>(s_dyn);

    unsigned long long st_[16] = {gtime()};  // 0 start 1 pushed 2 flags 3 work end 4 comb flags 5 end 6 L1-wait ns 7 items 8 route-push 9 route-ok 10 map 11 pf 12 flag-sent 13 last FC1 14 first FC2 15 comb release
    __shared__ __align__(8) uint64_t s_xfull[xstages(NT) > 0 ? xstages(NT) : 1], s_xempty[xstages(NT) > 0 ? xstages(NT) : 1];
    XRing xg{reinterpret_cast<char *>(s_dyn), s_xfull, s_xempty, 0u, 0, a.xring};
    if (threadIdx.x == 0) {
        s_epoch = *reinterpret_cast<volatile int *>(a.ctr + kCtrEpoch) + 1;
        s_ok = 1;  // cleared by a timed-out wait
        s_rdy = 0;
        for (int st = 0; st < xstages(NT); ++st) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(sm_u32(&s_xfull[st])), "r"(kWarps * 32));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(sm_u32(&s_xempty[st])), "r"(kWarps));
        }
        if (xstages(NT) > 0) asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    const int epoch = s_epoch;
    int *ctr = a.ctr;
#if SM120_FP4_GIN_DEVICE
    __shared__ int s_ncopy[kMaxWorld];  // this rank's copies to each rank (GIN signal counts), counted by the whole CTA
    if (a.gin.mask) {
        for (int w = threadIdx.x; w < W; w += blockDim.x) s_ncopy[w] = 0;
        __syncthreads();
        for (int u = threadIdx.x; u < a.T * a.TOPK; u += blockDim.x)
            if (a.topk_ids[u] >= 0) atomicAdd(&s_ncopy[a.topk_ids[u] / a.EL], 1);
        __syncthreads();
    }
#endif
    const float ginv1 = kNv ? __frcp_rn(a.gscale[0]) : 1.f, ginv2 = kNv ? __frcp_rn(a.gscale[1]) : 1.f;

    // ---------------- routing exchange first (tiny): every rank learns its experts' load before the rows land. A
    // rank sends each peer the number of its tokens per expert of that peer (the rows of one source are in token order)
    const int ndisp = min(a.T + 1, int(gridDim.x));  // CTAs busy with the exchange and the dispatch
    if (blockIdx.x == ndisp - 1) {
        for (int u = threadIdx.x; u < W * EL; u += blockDim.x) m.cnt[u / EL][u % EL] = 0;
        __syncthreads();
        for (int u = threadIdx.x; u < a.T * TOPK; u += blockDim.x) {
            const int e = a.topk_ids[u];
            if (e >= 0) atomicAdd(&m.cnt[e / EL][e % EL], 1);
        }
        __syncthreads();
        // the counts go to the half of the peer's route region this call's epoch parity picks: a peer that sends this
        // rank nothing need not wait for it, finishes the call and posts its next call's counts while this rank may not
        // have read these yet (it cannot get two calls ahead: the next call waits for every rank's counts)
        const int rhalf = (epoch & 1) * W * EL;
        for (int u = threadIdx.x; u < W * EL; u += blockDim.x) {
            const int d = u / EL;
            *(is_gin(a, d) ? a.gin.s_route + rhalf + u : a.peers.route[d] + rhalf + a.rank * EL + u % EL) = m.cnt[d][u % EL];
        }
        __threadfence_system();
        __syncthreads();
        if (threadIdx.x < W) {  // a thread per peer
            const int d = threadIdx.x;
#if SM120_FP4_GIN_DEVICE
            if (is_gin(a, d))
                gin_put(a, d, a.gin.off_route + (size_t(rhalf) + size_t(a.rank) * EL) * 4,
                        a.gin.st_route + (size_t(rhalf) + size_t(d) * EL) * 4, EL * 4, kSigRoute + a.rank, 1);
            else
#endif
                st_release_sys(a.peers.route_flag[d] + a.rank, epoch);
        }
        st_[8] = gtime();
    }

    // ---------------- t=0: pull the locally known experts' FC1 weights into L2 (budget kPf0Bytes), on the CTAs that
    // do not dispatch: the rows and their flags must not wait for it
    const int nfree = int(gridDim.x) - ndisp;
    if (kPf0Bytes > 0 && EL <= 64 && int(blockIdx.x) >= ndisp) {
        __shared__ unsigned long long s_known;
        if (threadIdx.x == 0) s_known = 0;
        __syncthreads();
        for (int u = threadIdx.x; u < a.T * TOPK; u += blockDim.x) {
            const int e = a.topk_ids[u];
            if (e >= 0 && e / EL == a.rank) atomicOr(&s_known, 1ull << (e % EL));
        }
        __syncthreads();
        const unsigned long long known = s_known;
        const int nk = __popcll(known);
        if (nk > 0) {  // whole experts in ascending order: the order the FC1 items consume them
            const size_t per = size_t(2 * I) * H / 2;
            const size_t lines = min(kPf0Bytes, per * nk) / 128;
            const size_t first = size_t(blockIdx.x - ndisp) * blockDim.x + threadIdx.x;
            for (size_t l = first; l < lines; l += size_t(nfree) * blockDim.x) {
                const int ki = int(l / (per / 128));
                unsigned long long rest = known;
                for (int q = 0; q < ki; ++q) rest &= rest - 1;
                const int el = __ffsll(rest) - 1;
                const char *p = reinterpret_cast<const char *>(a.w13) + el * per + (l % (per / 128)) * 128;
                asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
            }
        }
    }

    // ---------------- dispatch: one CTA per token: quantize once in smem, push TOPK copies with every thread. The
    // token goes in chunks of kDispGroups scale groups (values, then scale bytes), so any H fits s_tile
    {
        constexpr int kDispGroups = (kTile * kRowsPerItem * 4 / (kSfVec / kXB + 1)) / 16 * 16;
        uint8_t *s_q = reinterpret_cast<uint8_t *>(&s_tile[0][0]);  // [chunk values], then [chunk scale bytes]
        uint8_t *s_sc = s_q + kDispGroups * kSfVec / kXB;
        __shared__ int s_rowk[8], s_dstk[8], s_pk[8];
        // the GIN copies' packed-index scan below reads the whole routing per copy: from shared memory (Map's storage,
        // built after the dispatch; the route CTA is done with its counts) instead of a global load per entry (EP32,
        // 512 tokens per rank: dispatch 100 -> 65 us). The P2P-only build keeps the global loads: its slot scan reads
        // t TOPK entries, and the copy first costs 3-4 % at 160-224 tokens per rank (EP8)
        const int *ids = a.topk_ids;
#if SM120_FP4_GIN_DEVICE
        if (int(blockIdx.x) < a.T && a.T * TOPK * sizeof(int) <= sizeof(m.cnt)) {
            int *s_ids = reinterpret_cast<int *>(&m.cnt[0][0]);
            for (int u = threadIdx.x; u < a.T * TOPK; u += blockDim.x) s_ids[u] = a.topk_ids[u];
            __syncthreads();
            ids = s_ids;
        }
#endif
        for (int t = blockIdx.x; t < a.T; t += gridDim.x) {
            if (warp < TOPK) {  // warp k: destination row of copy k (slot = tokens t' < t routed to the same expert)
                const int e = ids[t * TOPK + warp];  // < 0: padding token, nothing to send
                int slot = 0;
                for (int u = lane; u < t * TOPK; u += 32) slot += (ids[u] == e);
#pragma unroll
                for (int o = 16; o; o >>= 1) slot += __shfl_xor_sync(0xffffffffu, slot, o);
#if SM120_FP4_GIN_DEVICE
                if (e >= 0 && is_gin(a, e / EL)) {  // packed index of this copy's partial: routes to lower experts there
                    int pre = 0;
                    for (int u = lane; u < a.T * TOPK; u += 32) {
                        const int e2 = ids[u];  // a lower expert of the same rank
                        pre += e2 >= e - e % EL && e2 < e;
                    }
#pragma unroll
                    for (int o = 16; o; o >>= 1) pre += __shfl_xor_sync(0xffffffffu, pre, o);
                    if (lane == 0) a.gin.cidx[t * TOPK + warp] = s_pk[warp] = pre + slot;
                }
#endif
                if (lane == 0) {
                    if (e < 0) {
                        s_rowk[warp] = -1;
                    } else {
                        const int dst = e / EL, el = e % EL;
                        const int row = (el * W + a.rank) * TCAP + slot;
                        s_rowk[warp] = row;
                        s_dstk[warp] = dst;
                        uint8_t *rec = is_gin(a, dst) ? a.gin.s_row + (size_t(dst) * TCAP * TOPK + s_pk[warp]) * pool_rx(H)
                                                      : a.peers.pool[dst] + size_t(row) * pool_rx(H);
                        *reinterpret_cast<int *>(rec + H / kXB + sf_rx(H)) = t * 8 + warp;
                    }
                }
            }
            for (int g0 = 0; g0 < H / kSfVec; g0 += kDispGroups) {
                const int ng = min(kDispGroups, H / kSfVec - g0);
                for (int gi = threadIdx.x; gi < ng; gi += blockDim.x) {  // one thread per scale group
                    const uint4 *s4 = reinterpret_cast<const uint4 *>(a.x + size_t(t) * H + (g0 + gi) * kSfVec);
                    float v[kSfVec];
#pragma unroll
                    for (int q = 0; q < kSfVec / 8; ++q) {
                        const uint4 u = s4[q];
                        const __nv_bfloat162 *b2 = reinterpret_cast<const __nv_bfloat162 *>(&u);
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const float2 f = __bfloat1622float2(b2[r]);
                            v[q * 8 + r * 2] = f.x;
                            v[q * 8 + r * 2 + 1] = f.y;
                        }
                    }
                    uint32_t q4[kQW];
                    s_sc[gi] = quant_fp4(v, q4, ginv1);
                    // the chunk starts on a K256 block (kDispGroups groups)
                    store_q_perm(reinterpret_cast<uint32_t *>(s_q), gi * kQW, q4);
                }
                __syncthreads();
                const int nq = ng * kSfVec / kXB / 16, per = nq + (ng + 15) / 16;  // uint4 per copy: data + scales (padded)
                const int oq = g0 * kSfVec / kXB / 16, os = g0 / 16;      // the chunk's uint4 offsets in the row
                for (int u = threadIdx.x; u < TOPK * per; u += blockDim.x) {
                    const int k = u / per, q = u % per;
                    if (s_rowk[k] < 0) continue;
                    // a GIN copy goes to its packed staging row, put with the peer's others after the dispatch
                    uint8_t *dx = is_gin(a, s_dstk[k])
                                      ? a.gin.s_row + (size_t(s_dstk[k]) * TCAP * TOPK + s_pk[k]) * pool_rx(H)
                                      : a.peers.pool[s_dstk[k]] + size_t(s_rowk[k]) * pool_rx(H);
                    uint8_t *ds = dx + H / kXB;
                    if (q < nq)
                        reinterpret_cast<uint4 *>(dx)[oq + q] = reinterpret_cast<const uint4 *>(s_q)[q];
                    else
                        reinterpret_cast<uint4 *>(ds)[os + q - nq] = reinterpret_cast<const uint4 *>(s_sc)[q - nq];
                }
                __syncthreads();
            }
        }
    }
    __threadfence_system();
    __syncthreads();
    st_[1] = gtime();
    if (threadIdx.x == 0) s_item = (atomicAdd(ctr + kCtrDispatch, 1) == int(gridDim.x) - 1);
    __syncthreads();
    if (s_item && threadIdx.x < W) {  // last CTA out of the dispatch: rows fenced -> flag, or the GIN peer's rows
        const int d = threadIdx.x;
        if (!is_gin(a, d)) {
            st_release_sys(a.peers.recv_flag[d] + a.rank, epoch);
        } else {
#if SM120_FP4_GIN_DEVICE
            const int n = s_ncopy[d];
            const size_t rx = pool_rx(H), r0 = size_t(a.rank) * TCAP * TOPK * rx, s0 = size_t(d) * TCAP * TOPK * rx;
            if (!chunked(n, W, a.chunk_rows)) {
                if (n > 0) gin_put(a, d, a.gin.off_rrow + r0, a.gin.st_row + s0, size_t(n) * rx, kSigRows + a.rank, n);
            } else if (n > 0) {  // the counts per expert of d: the route CTA's staged ones (fenced before the dispatch)
                const int *cnt = a.gin.s_route + (epoch & 1) * W * EL + d * EL;
                int p = 0;
                for (int c = 0; c < kDispChunks; ++c) {
                    int rows = 0;
                    for (int el = chunk_first(c, EL); el < chunk_first(c + 1, EL); ++el) rows += __ldcv(cnt + el);
                    if (rows > 0)
                        gin_put(a, d, a.gin.off_rrow + r0 + p * rx, a.gin.st_row + s0 + p * rx, size_t(rows) * rx,
                                kSigChunk + c * kMaxWorld + a.rank, rows, (a.rank + d) % a.gin.nctx);
                    p += rows;
                }
            }
#endif
        }
        st_[12] = gtime();
    }
    __syncthreads();

    // ---------------- per-expert map from the exchanged token counts (same slot order as the dispatch)
    const bool poller = blockIdx.x == gridDim.x - 1;
    if (!wait_peers(a, a.peers.route_flag[a.rank], W, epoch, ctr + kCtrFlag, poller, kSigRoute,
                    [&](int w) { return gin_cum(ctr)[w] + 1; })) {
        atomicExch(ctr + kCtrErr, kErrRouteWait);
        s_ok = 0;
    }
    __syncthreads();
    st_[9] = gtime();
    if (!s_ok) goto exit_kernel;
    for (int u = threadIdx.x; u < W * EL; u += blockDim.x)
        m.cnt[u / EL][u % EL] = __ldcv(a.peers.route[a.rank] + (epoch & 1) * W * EL + u);
    __syncthreads();
    if (warp == 0) {
        int tiles_sum = 0, tiles_max = 0;
        for (int base = 0; base < EL; base += 32) {
            const int el = base + lane;
            int n = 0;
            if (el < EL)
                for (int w = 0; w < W; ++w) n += m.cnt[w][el];
            int incl = (n + kT - 1) / kT;
            tiles_max = max(tiles_max, incl);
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
        if (lane == 0) {  // lag: one wave of CTAs (their static first items are FC1) + an expert's own later tiles;
            // beyond 16 ranks one wave only: the last `lag` tiles' FC2 partials leave over the NIC after the weight
            // stream, and the shorter burst ends the layer 1-5 % earlier at 64-224 tokens per rank (HLJ EP32)
            m.tiles_prefix[0] = 0;
            m.lag = min(tiles_sum, (int(gridDim.x) + 2 * I / kRowsPerItem - 1) / (2 * I / kRowsPerItem) +
                                       (W > 16 ? 0 : tiles_max));
        }
    }
    __syncthreads();
    st_[10] = gtime();
    {  // this CTA's first item is static: pull this warp's share of its weights and scales into L2 now. The item is
        // FC1 while the queue head lasts; with few tokens the later CTAs start on FC2 items, whose weights then arrive
        // while FC1 runs. At any tile count (1 token per rank: the weights arrive between the expert map and the rows,
        // -4 to -6 %)
        const int nblk1 = 2 * I / kRowsPerItem, nblk2 = H / kRowsPerItem;
        const int ntiles = m.tiles_prefix[EL];
        const int item = first_item(blockIdx.x, gridDim.x);
        if (item < ntiles * (nblk1 + nblk2)) {
            bool l1;
            int tile_g, rb;
            item_decode(item, ntiles, nblk1, nblk2, m.lag, l1, tile_g, rb);
            int el = 0;
            while (m.tiles_prefix[el + 1] <= tile_g) ++el;
            const int K = l1 ? H : I;
            const size_t nb = size_t(el) * (l1 ? 2 * I / 16 : H / 16) + (rb * kRowsPerItem) / 16 + warp * kNbPerWarp;
            const char *wb = reinterpret_cast<const char *>((l1 ? a.w13 : a.w2) + nb * (K / 64) * 32);
            const char *sb = reinterpret_cast<const char *>((l1 ? a.ws13 : a.ws2) + nb * (K / kSfWordK) * 16);
            for (int off = lane * 128; off < kNbPerWarp * (K / 64) * 512; off += 32 * 128)
                asm volatile("prefetch.global.L2 [%0];" ::"l"(wb + off));
            for (int off = lane * 128; off < kNbPerWarp * (K / kSfWordK) * 64; off += 32 * 128)
                asm volatile("prefetch.global.L2 [%0];" ::"l"(sb + off));
        }
    }
    st_[11] = gtime();

    // ---------------- wait for every source rank's rows (a GIN source's rows in chunks: their targets here are met;
    // with kGate the FC1 items wait for the chunks, without the poller waits for them all first)
#if SM120_FP4_GIN_DEVICE
    if (!kGate && poller && int(threadIdx.x) < W && is_gin(a, threadIdx.x)) {
        const int w = threadIdx.x;
        int n = 0;
        for (int el = 0; el < EL; ++el) n += m.cnt[w][el];
        for (int c = 0; c < kDispChunks && chunked(n, W, a.chunk_rows); ++c) {
            int rows = 0;
            for (int el = chunk_first(c, EL); el < chunk_first(c + 1, EL); ++el) rows += m.cnt[w][el];
            if (!gin_wait(a, kSigChunk + c * kMaxWorld + w, gin_cum(ctr)[(3 + c) * kMaxWorld + w] + rows)) {
                atomicExch(ctr + kCtrErr, kErrDispatchWait);
                s_ok = 0;
                break;
            }
        }
    }
#endif
    if (!wait_peers(a, a.peers.recv_flag[a.rank], W, epoch, ctr + kCtrFlag + 1, poller, kSigRows, [&](int w) {
            int n = 0;  // rows from w
            for (int el = 0; el < EL; ++el) n += m.cnt[w][el];
            return gin_cum(ctr)[kMaxWorld + w] + (unsigned long long)(chunked(n, W, a.chunk_rows) ? 0 : n);
        })) {
        atomicExch(ctr + kCtrErr, kErrDispatchWait);
        s_ok = 0;
    }
    __syncthreads();
    st_[2] = gtime();
    if (!s_ok) goto exit_kernel;
    {
        const int nblk1 = 2 * I / kRowsPerItem, nblk2 = H / kRowsPerItem;
        const int ntiles = m.tiles_prefix[EL];
        const int n1 = ntiles * nblk1, n2 = ntiles * nblk2;
        const uint8_t *pool = a.peers.pool[a.rank];
        const int RX = pool_rx(H);
        // token row i of source w for local expert el: the pool, or the packed rows from a GIN source
        auto row_ptr = [&](int el, int w, int i) -> const uint8_t * {
            if (!is_gin(a, w)) return pool + ((size_t(el) * W + w) * TCAP + i) * RX;
            int pk = i;
            for (int e2 = 0; e2 < el; ++e2) pk += m.cnt[w][e2];
            return a.gin.r_row + (size_t(w) * TCAP * TOPK + pk) * RX;
        };
        auto meta_of = [&](int el, int w, int i) { return *reinterpret_cast<const int *>(row_ptr(el, w, i) + H / kXB + sf_rx(H)); };
        const int g = lane / 4, c = lane % 4;
        const size_t w13_expert = size_t(2 * I / 16) * (H / 64) * 32, ws13_expert = size_t(2 * I / 16) * (H / kSfWordK) * 16;
        const size_t w2_expert = size_t(H / 16) * (I / 64) * 32, ws2_expert = size_t(H / 16) * (I / kSfWordK) * 16;
        const int TOKE = W * TCAP;

        bool first = true;
        bool chunks = false;  // kGate, warp 0: a GIN source sends its rows in chunks
        if (kGate && warp == 0) {
            int n = 0;
            for (int e = 0; e < EL && lane < W; ++e) n += m.cnt[lane][e];
            chunks = __any_sync(0xffffffffu, lane < W && is_gin(a, lane) && chunked(n, W, a.chunk_rows));
        }
        while (true) {
            if (!kGate) {
                if (threadIdx.x == 0)
                    s_item = first ? first_item(blockIdx.x, gridDim.x) : int(gridDim.x) + atomicAdd(ctr + kCtrQueue, 1);
            } else if (warp == 0) {
                int it = __shfl_sync(0xffffffffu, lane == 0 ? (first ? first_item(blockIdx.x, gridDim.x)
                                                                     : int(gridDim.x) + atomicAdd(ctr + kCtrQueue, 1))
                                                            : 0, 0);
#if SM120_FP4_GIN_DEVICE
                // an FC1 item waits here, at the claim, for its expert's chunk from the GIN sources that send in chunks
                // (a wait in the item's body costs the GEMM loop ~15 % at 1 token per rank, even when not taken)
                if (chunks && it < n1 + n2) {
                    const int r = gate_item(a, m, it, nblk1, nblk2, s_rdy, lane);
                    if (lane == 0) {
                        if (r < 0) {
                            atomicExch(ctr + kCtrErr, kErrDispatchWait);
                            s_ok = 0;
                            it = n1 + n2;
                        } else {
                            s_rdy = r;
                        }
                    }
                }
#endif
                if (lane == 0) s_item = it;
            }
            first = false;
            __syncthreads();
            const int item = s_item;
            if (item >= n1 + n2) break;
            st_[7] += 1;
            bool l1;
            int tile_g, rb;
            item_decode(item, ntiles, nblk1, nblk2, m.lag, l1, tile_g, rb);
            int el = 0;
            while (m.tiles_prefix[el + 1] <= tile_g) ++el;
            const int tile = tile_g - m.tiles_prefix[el];
            const int ntok = min(kT, m.ne[el] - tile * kT);
            xg.ntok = ntok;
            int js[NT];  // this lane's token of sub-tile s (B column g; past the end: the tile's first token)
#pragma unroll
            for (int s = 0; s < NT; ++s) js[s] = tile * kT + (s * kTile + g < ntok ? s * kTile + g : 0);

            if (!l1) {  // FC2 needs every FC1 item of this expert
                const unsigned long long tw0 = gtime();
                if (threadIdx.x == 0) {
                    const int need = ((m.ne[el] + kT - 1) / kT) * nblk1;
                    if (!wait_ge(ctr + kCtrL1 + el, need, false)) {
                        atomicExch(ctr + kCtrErr, kErrL1Wait);
                        s_ok = 0;
                    }
                }
                __syncthreads();
                st_[6] += gtime() - tw0;
                if (!st_[14]) st_[14] = gtime();
                if (!s_ok) goto exit_kernel;
            }
            float acc[kNbPerWarp][NT][4];
            const uint32_t *xr[NT], *xs[NT];
            const int nb0 = (rb * kRowsPerItem) / 16 + warp * kNbPerWarp;
            if (l1) {
#pragma unroll
                for (int s = 0; s < NT; ++s) {
                    int w, i;
                    token_src(m, el, js[s], W, w, i);
                    const uint8_t *row = row_ptr(el, w, i);
                    xr[s] = reinterpret_cast<const uint32_t *>(row);
                    xs[s] = reinterpret_cast<const uint32_t *>(row + H / kXB);
                }
                item_gemm<NT>(acc, a.w13 + el * w13_expert, a.ws13 + el * ws13_expert, nb0, H, xr, xs, lane, xg);
                if (xstages(NT) > 0) __syncthreads();  // every warp is done with the ring (s_tile overlays it)
                const float alpha = kNv ? a.gscale[0] * a.gscale[2 + el] : 1.f;
                // SwiGLU: acc rows g (gate) / g+8 (up) of block nb -> inter col nb*8+g; tokens 2c, 2c+1
                constexpr int kItemInter = kRowsPerItem / 2;
                constexpr int kGroups = kItemInter / kSfVec;
#pragma unroll
                for (int jb = 0; jb < kNbPerWarp; ++jb) {
                    const int col = (warp * kNbPerWarp + jb) * 8 + g;
#pragma unroll
                    for (int s = 0; s < NT; ++s)
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const float gate = fminf(acc[jb][s][h] * alpha, a.swiglu_limit);
                            const float up = fminf(fmaxf(acc[jb][s][2 + h] * alpha, -a.swiglu_limit), a.swiglu_limit);
                            s_tile[s * kTile + 2 * c + h][col] = gate / (1.f + __expf(-gate)) * up;
                        }
                }
                __syncthreads();
                if (threadIdx.x < kT * kGroups) {  // one thread per (token, scale group)
                    const int tk = threadIdx.x / kGroups, gi = threadIdx.x % kGroups;
                    float v[kSfVec];
#pragma unroll
                    for (int u = 0; u < kSfVec; ++u) v[u] = s_tile[tk][gi * kSfVec + u];
                    uint32_t q4[kQW];
                    const uint8_t sc = quant_fp4(v, q4, ginv2);
                    if (tk < ntok) {
                        const size_t r = size_t(el) * TOKE + tile * kT + tk;
                        const int col0 = rb * kItemInter + gi * kSfVec;
                        store_q_perm(reinterpret_cast<uint32_t *>(a.inter + r * (I / kXB)), col0 / (4 * kXB), q4);
                        reinterpret_cast<uint8_t *>(a.inter_s + r * (I / kSfWordK))[col0 / kSfVec] = sc;
                    }
                }
                __threadfence();
                __syncthreads();
                if (threadIdx.x == 0) atomicAdd(ctr + kCtrL1 + el, 1);
                st_[13] = gtime();
            } else {
#pragma unroll
                for (int s = 0; s < NT; ++s) {
                    const size_t r = size_t(el) * TOKE + js[s];
                    xr[s] = reinterpret_cast<const uint32_t *>(a.inter + r * (I / kXB));
                    xs[s] = a.inter_s + r * (I / kSfWordK);
                }
                item_gemm<NT>(acc, a.w2 + el * w2_expert, a.ws2 + el * ws2_expert, nb0, I, xr, xs, lane, xg);
                if (xstages(NT) > 0) __syncthreads();
                const float alpha = kNv ? a.gscale[1] * a.gscale[2 + EL + el] : 1.f;
#pragma unroll
                for (int jb = 0; jb < kNbPerWarp; ++jb) {
                    const int col = (warp * kNbPerWarp + jb) * 16 + g;
#pragma unroll
                    for (int s = 0; s < NT; ++s)
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            s_tile[s * kTile + 2 * c + h][col] = acc[jb][s][h] * alpha;
                            s_tile[s * kTile + 2 * c + h][col + 8] = acc[jb][s][2 + h] * alpha;
                        }
                }
                __syncthreads();
                // push: token tk of this tile -> its source rank's combine slot, kRowsPerItem bf16 in 16 B stores; a
                // GIN source's rows go to its staging region at their packed index, put once the tile is done
                __shared__ int s_tw[kT], s_tp[kT];
                if (threadIdx.x < ntok) {
                    int w, i;
                    token_src(m, el, tile * kT + threadIdx.x, W, w, i);
                    int p = i;  // packed index at the source: its rows to lower experts of this rank first
                    if (is_gin(a, w))
                        for (int e2 = 0; e2 < el; ++e2) p += m.cnt[w][e2];
                    s_tw[threadIdx.x] = w, s_tp[threadIdx.x] = p;
                }
                __syncthreads();
                // 16 B per thread: 8 bf16 columns, or 16 int8 columns (8 threads per token row, aligned groups of 8
                // lanes: they reduce the block's amax among themselves)
                constexpr int kVec = kComb != 0 ? kRowsPerItem / 16 : kRowsPerItem / 8;
                for (int u = threadIdx.x; u < ntok * kVec; u += blockDim.x) {
                    const int tk = u / kVec, q = u % kVec;
                    int w, i;
                    token_src(m, el, tile * kT + tk, W, w, i);
                    const int meta = meta_of(el, w, i);
                    const int st = meta / 8, sk = meta % 8;
                    uint32_t pk[4];
                    if constexpr (kComb == 0) {  // main's code, address arithmetic included (W4A8 sits at 128 registers)
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const __nv_bfloat162 b2 =
                                __floats2bfloat162_rn(s_tile[tk][q * 8 + 2 * p], s_tile[tk][q * 8 + 2 * p + 1]);
                            pk[p] = *reinterpret_cast<const uint32_t *>(&b2);
                        }
                        __nv_bfloat16 *dst =
                            (is_gin(a, w) ? reinterpret_cast<__nv_bfloat16 *>(a.gin.s_comb) + (size_t(w) * TCAP * TOPK + s_tp[tk]) * H
                                          : reinterpret_cast<__nv_bfloat16 *>(a.peers.comb[w]) + (size_t(st) * TOPK + sk) * H) +
                            rb * kRowsPerItem + q * 8;
                        *reinterpret_cast<uint4 *>(dst) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
                    } else {
                        const int CB = comb_rx(H, true);
                        uint8_t *row = is_gin(a, w) ? a.gin.s_comb + (size_t(w) * TCAP * TOPK + s_tp[tk]) * CB
                                                    : a.peers.comb[w] + (size_t(st) * TOPK + sk) * CB;
                        float v[16];
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const float4 f = reinterpret_cast<const float4 *>(&s_tile[tk][q * 16])[p];
                            v[4 * p] = f.x, v[4 * p + 1] = f.y, v[4 * p + 2] = f.z, v[4 * p + 3] = f.w;
                        }
                        float amax = 0.f;
#pragma unroll
                        for (int j = 0; j < 16; ++j) amax = fmaxf(amax, fabsf(v[j]));
                        // the warp's lanes in this pass, by construction (not __activemask: token_src / meta_of may
                        // leave the lanes diverged here); whole groups of 8, as ntok * 8 and blockDim.x divide by 8
                        const int nl = ntok * kVec - (u - lane);
                        const unsigned grp = nl >= 32 ? 0xffffffffu : (1u << nl) - 1u;
#pragma unroll
                        for (int o = 1; o < 8; o <<= 1) amax = fmaxf(amax, __shfl_xor_sync(grp, amax, o));
                        // int8: amax -> 127. FP8 E4M3: amax -> 448 (its largest finite value)
                        const float qmax = kComb == 2 ? 448.f : 127.f;
                        const float inv = amax > 0.f ? __fdiv_rn(qmax, amax) : 0.f;
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            uint32_t word = 0;
#pragma unroll
                            for (int b = 0; b < 4; ++b) {
                                const float x = v[4 * p + b] * inv;
                                const uint32_t code = kComb == 2
                                    ? uint32_t(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3))
                                    : uint32_t(max(-127, min(127, __float2int_rn(x)))) & 0xffu;
                                word |= code << (8 * b);
                            }
                            pk[p] = word;
                        }
                        *reinterpret_cast<uint4 *>(row + rb * kRowsPerItem + q * 16) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
                        if (q == 0) reinterpret_cast<float *>(row + H)[rb] = __fdiv_rn(amax, qmax);
                    }
                }
                __threadfence_system();
                __syncthreads();
#if SM120_FP4_GIN_DEVICE
                if (a.gin.mask) {  // the tile's last FC2 item: each GIN source's run of rows (contiguous), one put
                    if (threadIdx.x == 0) s_last = atomicAdd(ctr + kCtrTile + tile_g, 1) == nblk2 - 1;
                    __syncthreads();
                    if (s_last && threadIdx.x < ntok && is_gin(a, s_tw[threadIdx.x]) &&
                        (threadIdx.x == 0 || s_tw[threadIdx.x - 1] != s_tw[threadIdx.x])) {
                        const int w = s_tw[threadIdx.x];
                        int n = 1;
                        while (threadIdx.x + n < ntok && s_tw[threadIdx.x + n] == w) ++n;
                        const size_t row0 = size_t(w) * TCAP * TOPK + s_tp[threadIdx.x];  // [W][TCAP*TOPK] rows
                        // the row bytes: main's H * 2 for bf16 (a comb_rx() call here grew the GIN W4A8 kernels' stack
                        // 136 -> 344 B and slowed them by 12-22 % at 1-32 tokens per rank, bf16 included)
                        if constexpr (kComb == 0) {
                            gin_put(a, w, a.gin.off_rcomb + (size_t(a.rank) * TCAP * TOPK + s_tp[threadIdx.x]) * H * 2,
                                    a.gin.st_comb + row0 * H * 2, size_t(n) * H * 2, kSigComb + a.rank, n);
                        } else {
                            const size_t cb = size_t(comb_rx(H, true));
                            gin_put(a, w, a.gin.off_rcomb + (size_t(a.rank) * TCAP * TOPK + s_tp[threadIdx.x]) * cb,
                                    a.gin.st_comb + row0 * cb, size_t(n) * cb, kSigComb + a.rank, n);
                        }
                    }
                }
#endif
                if (threadIdx.x == 0) s_item = atomicAdd(ctr + kCtrL2Done, 1) == n2 - 1;
                __syncthreads();
                if (s_item && threadIdx.x < W && !is_gin(a, threadIdx.x)) {  // last FC2 item: tell every source rank
                    st_release_sys(a.peers.comb_flag[threadIdx.x] + a.rank, epoch);
                    st_[15] = gtime();
                }
            }
            __syncthreads();
        }
        if (!s_ok) goto exit_kernel;
        st_[3] = gtime();
        if (n2 == 0 && blockIdx.x == 0 && threadIdx.x < W && !is_gin(a, threadIdx.x))  // no work: still release
            st_release_sys(a.peers.comb_flag[threadIdx.x] + a.rank, epoch);
    }

    // ---------------- combine: wait for every expert rank, out[t] = sum_k w[t][k] * partial[t][k]
    if (!wait_peers(a, a.peers.comb_flag[a.rank], W, epoch, ctr + kCtrFlag + 2, poller, kSigComb, [&](int w) {
#if SM120_FP4_GIN_DEVICE
            const int n = s_ncopy[w];  // this rank's copies at w: their partial rows
#else
            const int n = 0;
#endif
            return gin_cum(ctr)[2 * kMaxWorld + w] + (unsigned long long)n;
        })) {
        atomicExch(ctr + kCtrErr, kErrCombineWait);
        s_ok = 0;
    }
    __syncthreads();
    st_[4] = gtime();
    if (s_ok) {
        const uint8_t *comb = a.peers.comb[a.rank];
        const int nvec = a.T * H / 8;
        for (int v = blockIdx.x * blockDim.x + threadIdx.x; v < nvec; v += gridDim.x * blockDim.x) {
            const int t = v / (H / 8), h8 = (v % (H / 8)) * 8;
            float s[8] = {};
            for (int k = 0; k < TOPK; ++k) {
                if (a.topk_ids[t * TOPK + k] < 0) continue;  // padding: never dispatched
                const float wk = a.topk_w[t * TOPK + k];
                const int d = a.topk_ids[t * TOPK + k] / EL;  // a GIN expert rank's partial: at its packed index
                if constexpr (kComb == 0) {  // main's code
                    const __nv_bfloat16 *src =
                        is_gin(a, d) ? reinterpret_cast<const __nv_bfloat16 *>(a.gin.r_comb) + (size_t(d) * TCAP * TOPK + a.gin.cidx[t * TOPK + k]) * H
                                     : reinterpret_cast<const __nv_bfloat16 *>(comb) + (size_t(t) * TOPK + k) * H;
                    const uint4 u = *reinterpret_cast<const uint4 *>(src + h8);
                    const __nv_bfloat162 *b2 = reinterpret_cast<const __nv_bfloat162 *>(&u);
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const float2 f = __bfloat1622float2(b2[r]);
                        s[2 * r] += wk * f.x;
                        s[2 * r + 1] += wk * f.y;
                    }
                } else {
                    const int CB = comb_rx(H, true);
                    const uint8_t *src = is_gin(a, d) ? a.gin.r_comb + (size_t(d) * TCAP * TOPK + a.gin.cidx[t * TOPK + k]) * CB
                                                      : comb + (size_t(t) * TOPK + k) * CB;
                    const uint2 u = *reinterpret_cast<const uint2 *>(src + h8);
                    const float ws = wk * reinterpret_cast<const float *>(src + H)[h8 / kRowsPerItem];
                    if constexpr (kComb == 2) {
#pragma unroll
                        for (int r = 0; r < 8; r += 2) {  // two E4M3 codes -> half2 -> float2
                            const uint16_t two = uint16_t(((r < 4 ? u.x : u.y) >> (8 * (r % 4))) & 0xffffu);
                            const float2 f = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(two, __NV_E4M3)));
                            s[r] += ws * f.x;
                            s[r + 1] += ws * f.y;
                        }
                    } else {
#pragma unroll
                        for (int r = 0; r < 8; ++r)
                            s[r] += ws * float(int8_t(((r < 4 ? u.x : u.y) >> (8 * (r % 4))) & 0xffu));
                    }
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

exit_kernel:
    __syncthreads();
    st_[5] = gtime();
    if (a.stamps && threadIdx.x == 0)
        for (int u = 0; u < 16; ++u) a.stamps[blockIdx.x * 16 + u] = st_[u];
    if (threadIdx.x == 0) {
        __threadfence();
        const int done = atomicAdd(ctr + kCtrExit, 1);
        if (done == int(gridDim.x) - 1) {  // last CTA out: advance the epoch, reset the per-call counters
            // a timed-out wait: the peers' flags and signals no longer match this rank's epoch and totals, and the
            // CTAs that left early have not built the expert map (m), so stop instead of starting the next call on
            // them (every later call would time out per layer, or the tile reset write past the counters)
            if (*reinterpret_cast<volatile int *>(ctr + kCtrErr) != 0) __trap();
            ctr[kCtrEpoch] = epoch;
#if SM120_FP4_GIN_DEVICE
            for (int w = 0; w < W; ++w)  // the GIN signal totals of this call (see the waits)
                if (is_gin(a, w)) {
                    int rows = 0;
                    for (int el = 0; el < EL; ++el) rows += m.cnt[w][el];
                    const bool ch = chunked(rows, W, a.chunk_rows);
                    gin_cum(ctr)[w] += 1;
                    gin_cum(ctr)[kMaxWorld + w] += ch ? 0 : rows;
                    gin_cum(ctr)[2 * kMaxWorld + w] += s_ncopy[w];
                    for (int c = 0; c < kDispChunks && ch; ++c)
                        for (int el = chunk_first(c, EL); el < chunk_first(c + 1, EL); ++el)
                            gin_cum(ctr)[(3 + c) * kMaxWorld + w] += m.cnt[w][el];
                }
            ctr[kCtrRdy] = 0;
            if (a.gin.mask)
                for (int u = 0; u < m.tiles_prefix[EL]; ++u) ctr[kCtrTile + u] = 0;
#endif
            ctr[kCtrDispatch] = 0;
            ctr[kCtrQueue] = 0;
            ctr[kCtrL2Done] = 0;
            for (int el = 0; el < EL; ++el) ctr[kCtrL1 + el] = 0;
            __threadfence();
            ctr[kCtrExit] = 0;
        }
    }
}


// ------------------------------------------------------------------------------------------------ transport probe
// Ported from FlashInfer's Cake SM120 MegaMoE (cake_sm120_megamoe_binding.cu, `probe` namespace; Apache-2.0): one CTA
// per destination; LSA destinations stream 8 KB blocks with a 3-stage cp.async.bulk ring, GIN destinations issue
// chunked ncclGin puts from one elected thread. The last CTA (blockIdx.x == world - 1) is the waiter: it first runs a
// device-side rendezvous with every peer it talks to this round (a 4-byte ping on a dedicated barrier signal over that
// pair's own transport), takes a %globaltimer stamp, releases the senders through a device-global `go` flag, and
// stamps again once every sender CTA finished and every receive signal arrived. Inter-rank launch skew is therefore
// outside the measured window.
namespace probe {

constexpr int kSelf = 0, kLsa = 1, kGin = 2;
constexpr int kStageBytes = 8192, kStages = 3, kCopyWarps = 4;  // 4 copier warps x 3 stages x 8 KB per destination
constexpr int kBlockWarps = 8;

struct ProbeArgs {
    const void *comm;               // ncclDevComm const *
    const unsigned char *src;       // local GIN staging region (window)
    void *win;                      // ncclWindow_t of the whole buffer
    size_t src_off, dst_off0;       // window offsets: source region, inbox (pool) region
    unsigned long long dst_ptr[kMaxWorld];   // LSA-mapped peer inbox (0 = unmapped)
    unsigned long long peer_sig[kMaxWorld];  // LSA-mapped peer probe signal slots
    uint32_t *my_sig;                        // local probe signal slots
    int row[kMaxWorld];                      // transport per destination
    int rank, world;
    unsigned long long bytes_per_dest, dst_slot_bytes;
    uint32_t epoch;                          // expected cumulative LSA signal value after this round
    unsigned chunk_bytes;                    // GIN put granularity
    const unsigned long long *gin_targets;          // per-source cumulative data-signal target
    const unsigned long long *gin_barrier_targets;  // per-source cumulative barrier target
    unsigned int *go_flag, *done_ctas;              // device scratch, host-zeroed each round
    unsigned long long *elapsed_ns_out;
};

__device__ __forceinline__ uint32_t smem_u32(const void *p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void st_release_sys_u32(uint32_t *p, uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t *p) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void st_release_gpu_u32(uint32_t *p, uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint32_t ld_acquire_gpu_u32(const uint32_t *p) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

extern __shared__ __align__(1024) unsigned char probe_smem[];

__global__ void probe_send(ProbeArgs a) {
#if SM120_FP4_GIN_DEVICE
    const ncclDevComm &comm = *static_cast<const ncclDevComm *>(a.comm);
    const ncclWindow_t win = static_cast<ncclWindow_t>(a.win);
    const int sig_data = kSigProbe, sig_bar = kSigProbe + kMaxWorld;
    const unsigned long long dst_off = static_cast<unsigned long long>(a.rank) * a.dst_slot_bytes;
    if (blockIdx.x == static_cast<unsigned>(a.world) - 1) {
        const int w = threadIdx.x / 32;
        __shared__ int recv_done;  // every warp finishes its receive waits before warp 0 stamps t1
        if (threadIdx.x == 0) recv_done = 0;
        __syncthreads();
        if (threadIdx.x % 32) return;
        unsigned long long t0 = 0;
        if (w == 0) {
            for (int p = 0; p < a.world; ++p) {  // rendezvous 1: ping every peer of this round over its transport
                if (p == a.rank) continue;
                if (a.row[p] == kLsa) {
                    uint32_t *dst4 = reinterpret_cast<uint32_t *>(reinterpret_cast<unsigned char *>(a.dst_ptr[p]) + dst_off);
                    *dst4 = *reinterpret_cast<const uint32_t *>(a.src);
                    __threadfence_system();
                    st_release_sys_u32(reinterpret_cast<uint32_t *>(a.peer_sig[p]) + (kMaxWorld + a.rank) * kProbeSigStride,
                                       a.epoch);
                } else if (a.row[p] == kGin) {
                    ncclGin gin(comm, 0);
                    gin.put(ncclTeamWorld(comm), p, win, a.dst_off0 + dst_off, win, a.src_off, 4,
                            ncclGin_StrongSignalAdd{static_cast<ncclGinSignal_t>(sig_bar + a.rank), 1}, ncclGin_None{},
                            ncclCoopThread());
                }
            }
            for (int p = 0; p < a.world; ++p) {  // rendezvous 2: wait for their pings
                if (p == a.rank) continue;
                if (a.row[p] == kLsa) {
                    const uint32_t *sig = a.my_sig + (kMaxWorld + p) * kProbeSigStride;
                    while (static_cast<int32_t>(ld_acquire_sys_u32(sig) - a.epoch) < 0) {
                    }
                } else if (a.row[p] == kGin) {
                    ncclGin gin(comm, 0);
                    gin.waitSignal(ncclCoopThread(), static_cast<ncclGinSignal_t>(sig_bar + p), a.gin_barrier_targets[p],
                                   64, cuda::memory_order_acquire);
                }
            }
            t0 = gtime();
            __threadfence();
            st_release_gpu_u32(a.go_flag, 1u);
        }
        for (int src = w; src < a.world; src += kBlockWarps) {  // receive waits: warp w owns sources w, w + 8, ...
            if (src == a.rank) continue;
            if (a.row[src] == kLsa) {
                const uint32_t *sig = a.my_sig + src * kProbeSigStride;
                while (static_cast<int32_t>(ld_acquire_sys_u32(sig) - a.epoch) < 0) {
                }
            } else if (a.row[src] == kGin) {
                ncclGin gin(comm, 0);
                gin.waitSignal(ncclCoopThread(), static_cast<ncclGinSignal_t>(sig_data + src), a.gin_targets[src], 64,
                               cuda::memory_order_acquire);
            }
        }
        atomicAdd(&recv_done, 1);
        if (w == 0) {
            while (atomicAdd(&recv_done, 0) < kBlockWarps) {
            }
            while (atomicAdd(a.done_ctas, 0u) < static_cast<unsigned>(a.world - 1)) {
            }
            *a.elapsed_ns_out = gtime() - t0;
        }
        return;
    }

    const int dest = (a.rank + 1 + blockIdx.x) % a.world;
    const int kind = a.row[dest];
    const int w = threadIdx.x / 32;
    __shared__ int done;
    if (threadIdx.x == 0) done = 0;
    __syncthreads();
    if (threadIdx.x % 32) return;
    if (w >= kCopyWarps) return;
    while (ld_acquire_gpu_u32(a.go_flag) == 0) {
    }  // the first transfer waits for the rendezvous
    if (kind == kLsa) {
        unsigned char *my = probe_smem + static_cast<size_t>(w) * kStages * kStageBytes;
        uint64_t *bars = reinterpret_cast<uint64_t *>(probe_smem + static_cast<size_t>(kCopyWarps) * kStages * kStageBytes) +
                         w * kStages;
        for (int st = 0; st < kStages; ++st)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(&bars[st])), "r"(1));
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        __threadfence_block();
        unsigned char *dst = reinterpret_cast<unsigned char *>(a.dst_ptr[dest]) + dst_off;
        unsigned n = 0;
        for (unsigned long long off = static_cast<unsigned long long>(w) * kStageBytes; off < a.bytes_per_dest;
             off += static_cast<unsigned long long>(kCopyWarps) * kStageBytes, ++n) {
            const unsigned len = static_cast<unsigned>(min(static_cast<unsigned long long>(kStageBytes), a.bytes_per_dest - off));
            const int st = n % kStages;
            const unsigned phase = (n / kStages) & 1;
            unsigned char *buf = my + static_cast<size_t>(st) * kStageBytes;
            if (n >= static_cast<unsigned>(kStages)) asm volatile("cp.async.bulk.wait_group.read 2;" ::: "memory");
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(&bars[st])), "r"(len)
                         : "memory");
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
                             smem_u32(buf)),
                         "l"(a.src + off), "r"(len), "r"(smem_u32(&bars[st]))
                         : "memory");
            asm volatile(
                "{\n .reg .pred p;\n PROBE_WAIT:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n "
                "@!p bra PROBE_WAIT;\n}" ::"r"(smem_u32(&bars[st])),
                "r"(phase)
                : "memory");
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(dst + off), "r"(smem_u32(buf)),
                         "r"(len)
                         : "memory");
            asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        }
        asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
        __threadfence_system();
        atomicAdd(&done, 1);
        if (w == 0) {
            while (atomicAdd(&done, 0) < kCopyWarps) {
            }
            __threadfence_system();
            st_release_sys_u32(reinterpret_cast<uint32_t *>(a.peer_sig[dest]) + a.rank * kProbeSigStride,
                               a.epoch);
            atomicAdd(a.done_ctas, 1u);
        }
    } else if (kind == kGin) {
        if (w == 0) {
            ncclGin gin(comm, 0);
            for (unsigned long long off = 0; off < a.bytes_per_dest; off += a.chunk_bytes) {
                const size_t len = static_cast<size_t>(min(static_cast<unsigned long long>(a.chunk_bytes), a.bytes_per_dest - off));
                __threadfence_system();
                gin.put(ncclTeamWorld(comm), dest, win, a.dst_off0 + dst_off + off, win, a.src_off + off, len,
                        ncclGin_StrongSignalAdd{static_cast<ncclGinSignal_t>(sig_data + a.rank), 1}, ncclGin_None{},
                        ncclCoopThread());
            }
            atomicAdd(a.done_ctas, 1u);
        }
    } else if (w == 0) {
        atomicAdd(a.done_ctas, 1u);  // SELF this round: still counts, so the waiter's gate is satisfiable
    }
#endif
}

__global__ void probe_read_gin_signals(const void *comm, int signal_base, int world, unsigned long long *out) {
#if SM120_FP4_GIN_DEVICE
    if (threadIdx.x >= static_cast<unsigned>(world)) return;
    ncclGin gin(*static_cast<const ncclDevComm *>(comm), 0);
    out[threadIdx.x] = gin.readSignal(static_cast<ncclGinSignal_t>(signal_base + threadIdx.x), 64, cuda::memory_order_acquire);
#endif
}

}  // namespace probe

// ------------------------------------------------------------------------------------------------ host
struct State {
    int rank = 0, world = 0, EL = 0, TCAP = 0, H = 0, I = 0, TOPK = 0;
    int comb_mode = 0;
    void *local_alloc = nullptr;  // every peer-visible buffer: one cudaMalloc (P2P) or the NCCL window
    size_t off_pool, off_rflag, off_comb, off_cflag, off_route, off_rtflag;
    size_t st_route, st_row, st_comb, off_rcomb, st_cidx, off_rrow, off_psig, total;  // GIN staging / receive, probe
                                                                           // (window only)
    void *peer_base[kMaxWorld] = {};  // nullptr: a GIN peer
    uint32_t gin_mask = 0;
    const void *gin_comm = nullptr;
    void *gin_win = nullptr;
    int gin_nctx = 0;
    uint8_t *inter = nullptr;
    uint32_t *inter_s = nullptr;
    int *ctr = nullptr;
    int grid[kMaxNt + 1] = {};  // per tile width (NT)
};
static State g;

constexpr int tile_smem(int nt) {  // the kernel's s_tile, the activation ring overlaid
    return nt * kTile * kRowsPerItem * 4 > xring_bytes(nt) ? nt * kTile * kRowsPerItem * 4 : xring_bytes(nt);
}

template <int NT>
static int grid_for(int sms) {
    int occ = -1;
    for (auto k : {sm120_fp4_mega_moe_kernel<NT, false, 0>, sm120_fp4_mega_moe_kernel<NT, true, 0>,
                   sm120_fp4_mega_moe_kernel<NT, false, 1>, sm120_fp4_mega_moe_kernel<NT, true, 1>,
                   sm120_fp4_mega_moe_kernel<NT, false, 2>, sm120_fp4_mega_moe_kernel<NT, true, 2>}) {
        CHECK_CUDA(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, tile_smem(NT)));
        int o = 0;
        CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, k, kWarps * 32, tile_smem(NT)));
        TORCH_CHECK(occ < 0 || o == occ, "the kernel variants' occupancy differs");
        occ = o;
    }
    return occ * sms;
}

static size_t align_up(size_t v) { return (v + 255) & ~size_t(255); }

// the buffer's layout (the same on every rank); with `window`, the GIN staging regions follow
static void layout(int rank, int world, int EL, int TCAP, int H, int I, int TOPK, int comb_mode, bool window) {
    TORCH_CHECK(world <= kMaxWorld && EL <= kMaxEl && TOPK <= 8, "world / experts / top-k out of range");
    // K256 steps of the GEMM loop (and the W4A4 activation vector loads): H and I multiples of 256
    TORCH_CHECK(H % kRowsPerItem == 0 && I % kRowsPerItem == 0 && H % 256 == 0 && I % 256 == 0,
                "unsupported hidden / intermediate size");
    g.rank = rank, g.world = world, g.EL = EL, g.TCAP = TCAP, g.H = H, g.I = I, g.TOPK = TOPK, g.comb_mode = comb_mode;
    const size_t rows = size_t(EL) * world * TCAP, cb = size_t(comb_rx(H, comb_mode != 0));
    size_t o = 0;
    g.off_pool = o; o = align_up(o + rows * pool_rx(H));
    g.off_rflag = o; o = align_up(o + size_t(world) * 4);
    g.off_comb = o; o = align_up(o + size_t(TCAP) * TOPK * cb);
    g.off_cflag = o; o = align_up(o + size_t(world) * 4);
    g.off_route = o; o = align_up(o + 2 * size_t(world) * EL * 4);  // two halves, by epoch parity
    g.off_rtflag = o; o = align_up(o + size_t(world) * 4);
    if (window) {
        TORCH_CHECK(EL + world * TCAP * TOPK / kTile <= kMaxTiles, "the NIC transport's tile table holds ", kMaxTiles,
                    " tiles: local experts + ranks x max tokens per rank x top-k / 8 exceeds it");
        g.st_route = o; o = align_up(o + 2 * size_t(world) * EL * 4);
        g.st_row = o; o = align_up(o + size_t(world) * TCAP * TOPK * pool_rx(H));
        g.st_comb = o; o = align_up(o + size_t(world) * TCAP * TOPK * cb);
        g.off_rcomb = o; o = align_up(o + size_t(world) * TCAP * TOPK * cb);
        g.st_cidx = o; o = align_up(o + size_t(TCAP) * TOPK * 4);
        g.off_rrow = o; o = align_up(o + size_t(world) * TCAP * TOPK * pool_rx(H));
        g.off_psig = o; o = align_up(o + size_t(2) * kMaxWorld * kProbeSigStride * 4);
    }
    g.total = o;
}

// the rank-local buffers and the grid sizes
static void setup_local() {
    const size_t rows = size_t(g.EL) * g.world * g.TCAP;
    CHECK_CUDA(cudaMalloc(&g.inter, rows * g.I / kXB));
    CHECK_CUDA(cudaMalloc(&g.inter_s, rows * (g.I / kSfWordK) * 4));
    CHECK_CUDA(cudaMalloc(&g.ctr, kCtrInts * 4));
    CHECK_CUDA(cudaMemset(g.ctr, 0, kCtrInts * 4));
    int dev;
    CHECK_CUDA(cudaGetDevice(&dev));
    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
    const int sms = prop.multiProcessorCount;
    g.grid[1] = grid_for<1>(sms), g.grid[2] = grid_for<2>(sms), g.grid[4] = grid_for<4>(sms), g.grid[8] = grid_for<8>(sms);
}

// P2P transport: one cudaMalloc, shared over cudaIpc; returns this rank's handle bytes (open_peers takes everyone's)
torch::Tensor init(int rank, int world, int EL, int TCAP, int H, int I, int TOPK, int comb_mode) {
    layout(rank, world, EL, TCAP, H, I, TOPK, comb_mode, false);
    CHECK_CUDA(cudaMalloc(&g.local_alloc, g.total));
    CHECK_CUDA(cudaMemset(g.local_alloc, 0, g.total));
    setup_local();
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

// window transport: bytes of the NCCL window to allocate
int64_t window_bytes(int rank, int world, int EL, int TCAP, int H, int I, int TOPK, int comb_mode) {
    layout(rank, world, EL, TCAP, H, I, TOPK, comb_mode, true);
    return int64_t(g.total);
}

// window transport: `base` this rank's NCCL window (zeroed), `peers` every rank's load/store pointer to its window
// (0: reached over GIN, bit set in `mask`), `comm` the device ncclDevComm *, `win` the ncclWindow_t
void init_window(int rank, int world, int EL, int TCAP, int H, int I, int TOPK, int comb_mode, int64_t base,
                 std::vector<int64_t> peers, int64_t mask, int64_t comm, int64_t win, int nctx) {
    layout(rank, world, EL, TCAP, H, I, TOPK, comb_mode, true);
    TORCH_CHECK(int(peers.size()) == world, "one peer pointer per rank");
    TORCH_CHECK(mask == 0 || (SM120_FP4_GIN && comm != 0 && nctx > 0), "GIN peers need the GIN build and a device "
                "communicator with GIN contexts");
    g.local_alloc = reinterpret_cast<void *>(base);
    for (int w = 0; w < world; ++w) {
        TORCH_CHECK(((mask >> w) & 1) == (peers[w] == 0), "rank ", w, ": a GIN peer has no pointer, a P2P peer has one");
        g.peer_base[w] = w == rank ? g.local_alloc : reinterpret_cast<void *>(peers[w]);
    }
    g.gin_mask = uint32_t(mask), g.gin_comm = reinterpret_cast<const void *>(comm);
    g.gin_win = reinterpret_cast<void *>(win), g.gin_nctx = nctx;
    setup_local();
}

int grid_size(int nt) { return g.grid[nt]; }

std::vector<int64_t> counters() {
    std::vector<int> h(kCtrInts);
    CHECK_CUDA(cudaMemcpy(h.data(), g.ctr, kCtrInts * 4, cudaMemcpyDeviceToHost));
    return std::vector<int64_t>(h.begin(), h.end());
}

void run(torch::Tensor x, torch::Tensor topk_ids, torch::Tensor topk_w, torch::Tensor out, torch::Tensor w13,
         torch::Tensor ws13, torch::Tensor w2, torch::Tensor ws2, c10::optional<torch::Tensor> gscale,
         double swiglu_limit, int64_t tile_tokens, c10::optional<torch::Tensor> stamps) {
    Args a{};
    a.x = reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr());
    a.topk_ids = topk_ids.data_ptr<int>();
    a.topk_w = topk_w.data_ptr<float>();
    a.out = reinterpret_cast<__nv_bfloat16 *>(out.data_ptr());
    a.w13 = reinterpret_cast<const uint4 *>(w13.data_ptr());
    a.ws13 = reinterpret_cast<const uint32_t *>(ws13.data_ptr());
    a.w2 = reinterpret_cast<const uint4 *>(w2.data_ptr());
    a.ws2 = reinterpret_cast<const uint32_t *>(ws2.data_ptr());
    if (kNv) {
        TORCH_CHECK(gscale.has_value() && gscale->scalar_type() == torch::kFloat32 && gscale->numel() == 2 + 2 * g.EL,
                    "NVFP4 needs the packed global scales [2 + 2 * local experts] fp32");
        a.gscale = gscale->data_ptr<float>();
    }
    a.inter = g.inter;
    a.inter_s = g.inter_s;
    a.ctr = g.ctr;
    a.stamps = stamps.has_value() ? reinterpret_cast<unsigned long long *>(stamps->data_ptr()) : nullptr;
    for (int w = 0; w < g.world; ++w) {
        if (!g.peer_base[w]) continue;  // GIN peer
        uint8_t *b = static_cast<uint8_t *>(g.peer_base[w]);
        a.peers.pool[w] = b + g.off_pool;
        a.peers.recv_flag[w] = reinterpret_cast<int *>(b + g.off_rflag);
        a.peers.comb[w] = b + g.off_comb;
        a.peers.comb_flag[w] = reinterpret_cast<int *>(b + g.off_cflag);
        a.peers.route[w] = reinterpret_cast<int *>(b + g.off_route);
        a.peers.route_flag[w] = reinterpret_cast<int *>(b + g.off_rtflag);
    }
    if (g.gin_mask) {
        uint8_t *b = static_cast<uint8_t *>(g.local_alloc);
        a.gin = Gin{g.gin_comm, g.gin_win, g.gin_mask, g.gin_nctx, g.off_pool, g.off_route, g.off_rcomb, g.st_route,
                    g.st_row, g.st_comb, g.off_rrow, reinterpret_cast<int *>(b + g.st_route), b + g.st_row,
                    b + g.off_rrow, b + g.st_comb, b + g.off_rcomb, reinterpret_cast<int *>(b + g.st_cidx)};
        // a buffer of at most 256 tokens per rank posts on and polls the session's first 2 contexts only. A signal is
        // the sum over the contexts, so 2 are half the loads per poll: W4A8 1-3 % faster at 2-64 tokens per rank, W4A4
        // 0.5-5 % at 2-256 (HLJ EP8 / 16 / 32); larger buffers keep them all. Every rank has the same TCAP, so both
        // ends of a pair agree
        if (g.TCAP <= 256 && a.gin.nctx > 2) a.gin.nctx = 2;
    }
    a.T = int(x.size(0));
    TORCH_CHECK(a.T <= g.TCAP, "T exceeds TCAP");
    a.H = g.H, a.I = g.I, a.EL = g.EL, a.W = g.world, a.TOPK = g.TOPK, a.TCAP = g.TCAP, a.rank = g.rank;
    a.chunk_rows = kDispChunks > 1 ? int((kChunkBytesW + pool_rx(g.H) - 1) / pool_rx(g.H)) : INT_MAX;
    a.swiglu_limit = float(swiglu_limit);
    a.xring = pool_rx(g.H) % 16 == 0;
    // tokens per item: 0 = from the expected tokens per local expert e (this rank's T, uniform routing)
    int nt = int(tile_tokens) / kTile;
    if (tile_tokens <= 0) {
        const float e = float(a.T) * a.TOPK / a.EL;
        if (kA8) {
            // W4A8: an empirical default, not the optimum (as W4A4 below; docs/SM120_MEGAMOE_RESULTS.md). At EP8
            // the I >= 2048 shapes take W4A4's widths, the I 1280 shape 64 from e 48 (32 is not faster than 16
            // there). Beyond 8 ranks 16-token items hold out to e 48 (the FP8 rows are twice the bytes per token),
            // except for experts of H >= 5120 (DeepSeek-V4.1-Flash, 17.7 MB each), whose second pass of the weights
            // costs more than the wider item from e 16: 32-token items there (EP16 / EP32, CX8 and HLJ hosts; the H 4096
            // shapes gain nothing from them; the docs' "Tokens per item"). Beyond 16 ranks 32-token items also from e 48
            // (I >= 2048): 64-token items hold the NIC peers' FC2 partials back longer (HLJ EP32, 64-256 tokens per rank)
            if (a.W <= 8) {  // 32-token items up to e 96 (EP8, HLJ and .20: 2-9 % faster than 64 / 16 at e 20-64); the
                // I 1280 shape with every peer over P2P (.20) keeps 16 up to e 48 there
                if (a.I >= 2048) nt = e <= 8.f ? 1 : e < 16.f ? 2 : e < 96.f ? 4 : 8;
                else if (a.gin.mask) nt = e < 10.f ? 1 : e < 20.f ? 2 : e < 96.f ? 4 : 8;
                else nt = e < 10.f ? 1 : e < 48.f ? 2 : 8;
            } else {
                // up to 16 ranks 32-token items also for H 4096 from e 32 and for the I 1280 shape at e 40-96 (HLJ EP16:
                // 2-16 % faster than 16 / 64 there)
                if (a.I >= 2048)
                    nt = e <= 12.f ? 1
                         : e < 16.f ? 2
                         : e < 48.f ? (a.H >= 5120 || (a.W <= 16 && e >= 32.f) ? 4 : 2)
                         : a.W > 16 || a.H < 5120 ? 4 : 8;
                else nt = e < 32.f ? 1 : e < 96.f ? (a.W <= 16 && e >= 40.f ? 4 : 2) : 8;
            }
        } else {
            // W4A4: an empirical default, not the optimum. Swept on 6000D (two CX8 hosts), cold L2, balanced routing,
            // 8 / 16 / 32 / 64 forced at 1-1024 tokens per rank for four shapes (docs/SM120_MEGAMOE_RESULTS.md);
            // re-sweep for another model, EP size, network or routing. Experts of I >= 2048 gain from wide items
            // (fewer passes of the expert's weights through L2); the I 1280 shape is bound by the weight stream.
            // Beyond 8 ranks most peers are NIC peers, whose FC2 partials leave only once a whole item's tile is
            // done: wide items lengthen that tail
            if (a.W <= 8) {
                if (a.I >= 2048) nt = e <= 8.f ? 1 : e < 16.f ? 2 : e < 32.f ? 4 : 8;
                else nt = e < 16.f ? 1 : e < 48.f ? 2 : 4;
            } else {
                // beyond 8 ranks, H 4096: 16-token items up to e 32, then up to 16 ranks 32-token items from e 36 (64 at
                // e 32-36: 1.5 % faster there), beyond 16 ranks 16 up to e 80; experts of H >= 5120: 16 below e 16, 32
                // below e 32 (HLJ EP16 / EP32 sweeps, 2-12 % faster than 64-token items there)
                if (a.I >= 2048)
                    nt = e <= 8.f ? 1
                         : a.H >= 5120 ? (e < 16.f ? 2 : e < 32.f ? 4 : 8)
                                       : e < 32.f ? 2 : a.W <= 16 ? (e < 36.f ? 8 : 4) : e < 80.f ? 2 : 8;
                // int8 partials beyond 16 ranks: 32-token items from e 72 (README shape EP32, HLJ: 3-13 % faster than
                // 16 at 112-256 tokens per rank; bf16 partials there are slower with them, the NIC tail grows)
                else nt = e < 16.f ? 1 : (g.comb_mode != 0 && a.W > 16 && e >= 72.f) ? 4 : 2;
            }
        }
    }
    TORCH_CHECK((nt == 1 || nt == 2 || nt == 4 || nt == 8) && (tile_tokens <= 0 || tile_tokens == nt * kTile),
                "tile_tokens: 8, 16, 32 or 64");
    auto stream = c10::cuda::getCurrentCUDAStream();
    const bool gate = a.gin.mask && chunked(a.T * a.TOPK, 1, a.chunk_rows);  // this rank's copies: likely its rows in chunks too
    auto launch = [&](auto k, int nt_) { k<<<g.grid[nt_], kWarps * 32, tile_smem(nt_), stream>>>(a); };
    auto by_tile = [&](auto comb) {
        constexpr int C = decltype(comb)::value;
        switch (nt * 2 + gate) {
            case 2: launch(sm120_fp4_mega_moe_kernel<1, false, C>, 1); break;
            case 3: launch(sm120_fp4_mega_moe_kernel<1, true, C>, 1); break;
            case 4: launch(sm120_fp4_mega_moe_kernel<2, false, C>, 2); break;
            case 5: launch(sm120_fp4_mega_moe_kernel<2, true, C>, 2); break;
            case 8: launch(sm120_fp4_mega_moe_kernel<4, false, C>, 4); break;
            case 9: launch(sm120_fp4_mega_moe_kernel<4, true, C>, 4); break;
            case 16: launch(sm120_fp4_mega_moe_kernel<8, false, C>, 8); break;
            default: launch(sm120_fp4_mega_moe_kernel<8, true, C>, 8); break;
        }
    };
    switch (g.comb_mode) {
        case 0: by_tile(std::integral_constant<int, 0>{}); break;
        case 1: by_tile(std::integral_constant<int, 1>{}); break;
        default: by_tile(std::integral_constant<int, 2>{}); break;
    }
    CHECK_CUDA(cudaGetLastError());
}


// window regions the transport probe uses: [pool (inbox) offset, bytes, GIN staging (source) offset, bytes, probe
// signal slots offset] (window layout, after window_bytes / init_window)
std::vector<int64_t> probe_regions() {
    return {int64_t(g.off_pool), int64_t(g.off_rflag - g.off_pool), int64_t(g.st_comb), int64_t(g.off_rcomb - g.st_comb),
            int64_t(g.off_psig)};
}

// One probe round (see `probe`): `row` [world] transport per destination, `dst_ptrs` / `sig_ptrs` [world] the peers'
// LSA-mapped inbox / probe-signal pointers (0 = unmapped), `gin_targets` / `gin_barrier_targets` CUDA int64 [world]
// cumulative expectations, `scratch` CUDA int64 [3] (go, done, elapsed; zeroed here). Returns {device ms, host ms}.
std::vector<double> probe_round(int64_t comm, int64_t win, int64_t src, int64_t src_off, int64_t dst_off0,
                                std::vector<int64_t> dst_ptrs, std::vector<int64_t> sig_ptrs, int64_t my_sig,
                                std::vector<int64_t> row, int64_t rank, int64_t world, int64_t bytes_per_dest,
                                int64_t dst_slot_bytes, int64_t epoch, int64_t chunk_bytes, torch::Tensor gin_targets,
                                torch::Tensor gin_barrier_targets, torch::Tensor scratch) {
    using namespace probe;
    TORCH_CHECK(SM120_FP4_GIN, "the transport probe needs the GIN build");
    TORCH_CHECK(world >= 2 && world <= kMaxWorld && int64_t(row.size()) == world && int64_t(dst_ptrs.size()) == world &&
                    int64_t(sig_ptrs.size()) == world, "probe arguments do not match world");
    TORCH_CHECK(chunk_bytes > 0 && chunk_bytes <= UINT32_MAX, "probe chunk_bytes out of range");
    ProbeArgs a{};
    a.comm = reinterpret_cast<const void *>(comm);
    a.win = reinterpret_cast<void *>(win);
    a.src = reinterpret_cast<const unsigned char *>(src);
    a.src_off = size_t(src_off), a.dst_off0 = size_t(dst_off0);
    for (int i = 0; i < world; ++i) {
        a.dst_ptr[i] = static_cast<unsigned long long>(dst_ptrs[i]);
        a.peer_sig[i] = static_cast<unsigned long long>(sig_ptrs[i]);
        a.row[i] = int(row[i]);
        TORCH_CHECK(a.row[i] != kLsa || (dst_ptrs[i] && sig_ptrs[i]), "LSA destination ", i, " is not mapped");
    }
    a.my_sig = reinterpret_cast<uint32_t *>(my_sig);
    a.rank = int(rank), a.world = int(world);
    a.bytes_per_dest = static_cast<unsigned long long>(bytes_per_dest);
    a.dst_slot_bytes = static_cast<unsigned long long>(dst_slot_bytes);
    a.epoch = static_cast<uint32_t>(epoch);
    a.chunk_bytes = static_cast<unsigned>(chunk_bytes);
    a.gin_targets = reinterpret_cast<const unsigned long long *>(gin_targets.data_ptr());
    a.gin_barrier_targets = reinterpret_cast<const unsigned long long *>(gin_barrier_targets.data_ptr());
    auto *sc = reinterpret_cast<unsigned long long *>(scratch.data_ptr());
    CHECK_CUDA(cudaMemset(sc, 0, 3 * sizeof(unsigned long long)));
    a.go_flag = reinterpret_cast<unsigned int *>(sc);
    a.done_ctas = reinterpret_cast<unsigned int *>(sc + 1);
    a.elapsed_ns_out = sc + 2;
    const size_t smem = size_t(kCopyWarps) * kStages * kStageBytes + kCopyWarps * kStages * sizeof(uint64_t) + 1024;
    CHECK_CUDA(cudaFuncSetAttribute(probe_send, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem)));
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    cudaEvent_t e0, e1;
    CHECK_CUDA(cudaEventCreate(&e0));
    CHECK_CUDA(cudaEventCreate(&e1));
    CHECK_CUDA(cudaEventRecord(e0, stream));
    probe_send<<<unsigned(world), 32 * kBlockWarps, smem, stream>>>(a);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaEventRecord(e1, stream));
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    cudaError_t status;
    while ((status = cudaStreamQuery(stream)) == cudaErrorNotReady) {
        TORCH_CHECK(std::chrono::steady_clock::now() < deadline, "transport probe round timed out");
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    CHECK_CUDA(status);
    float host_ms = 0.f;
    CHECK_CUDA(cudaEventElapsedTime(&host_ms, e0, e1));
    CHECK_CUDA(cudaEventDestroy(e0));
    CHECK_CUDA(cudaEventDestroy(e1));
    unsigned long long ns = 0;
    CHECK_CUDA(cudaMemcpy(&ns, sc + 2, sizeof(ns), cudaMemcpyDeviceToHost));
    return {double(ns) / 1e6, double(host_ms)};
}

// the cumulative GIN signal values [base, base + world) (probe targets start from them)
std::vector<int64_t> probe_read_gin_signals(int64_t comm, int64_t base, int64_t world) {
    TORCH_CHECK(SM120_FP4_GIN, "the transport probe needs the GIN build");
    auto out = torch::zeros({world}, torch::dtype(torch::kInt64).device(torch::kCUDA));
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    probe::probe_read_gin_signals<<<1, unsigned((world + 31) / 32 * 32), 0, stream>>>(
        reinterpret_cast<const void *>(comm), int(base), int(world), reinterpret_cast<unsigned long long *>(out.data_ptr()));
    CHECK_CUDA(cudaGetLastError());
    auto h = out.cpu();
    return std::vector<int64_t>(h.data_ptr<int64_t>(), h.data_ptr<int64_t>() + world);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("init", &init);
    m.def("open_peers", &open_peers);
    m.def("window_bytes", &window_bytes);
    m.def("init_window", &init_window);
    m.def("grid_size", &grid_size);
    m.def("counters", &counters);
    m.def("run", &run);
    m.def("probe_regions", &probe_regions);
    m.def("probe_round", &probe_round);
    m.def("probe_read_gin_signals", &probe_read_gin_signals);
    m.attr("probe_signal_base") = kSigProbe;
    m.attr("probe_signal_stride") = kProbeSigStride;
    m.attr("max_world") = kMaxWorld;
    m.attr("nvfp4") = bool(kNv);
}
