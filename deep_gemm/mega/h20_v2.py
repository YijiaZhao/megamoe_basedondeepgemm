# H20 decode MegaMoE on the SM120 kernel's dataflow (several independent CTAs per SM, epoch flags, no cross-rank
# barriers): kernel `include/deep_gemm/impls/sm90_fp4_mega_moe_h20_v2.cu`, a torch extension built on first use for
# sm_90a (2 CTAs per SM, 4 weight slots per CTA). Weights: the fused MXFP4 tiles of `transform_mxfp4_weights_for_mega_moe_fused` (dense tiles, row factors);
# inputs: E4M3 rows with one fp32 scale per 128 (per_token_cast_to_fp8(gran_k=128)), int64 top-k ids, fp32 weights.
# EP over NVLink P2P (cudaIpc), one buffer per process.

import os

import torch
import torch.distributed as dist

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_ROOT, 'include', 'deep_gemm', 'impls', 'sm90_fp4_mega_moe_h20_v2.cu')
_EXT = {}
_KEY = {}


def _ext(gin_type: int = 0, qoq: bool = False):
    # gin_type: the NCCL GIN type of the rail communicator (2 proxy, 3 GDAKI) for the EP16 build, 0 = EP8 (P2P only);
    # qoq: the QServe W4A8 build (uint4 codes + per K128 z / s2, int8 activations)
    # Production configuration is fixed to the validated H20 defaults.
    key = (gin_type, qoq)
    if key not in _EXT:
        import hashlib
        from torch.utils.cpp_extension import load
        flags = ['-gencode=arch=compute_90a,code=sm_90a', '-O3', '-std=c++17', '--use_fast_math',
                 f'-DH20V2_QOQ={int(qoq)}']
        if gin_type:
            import nvidia.nccl
            include = [os.path.join(_ROOT, 'include'), os.path.join(list(nvidia.nccl.__path__)[0], 'include')]
            flags += ['-DH20V2_GIN=1', '-D_CCCL_ATOMIC_UNSAFE_AUTOMATIC_STORAGE', '-DNCCL_GIN_GPI_ENABLE=0',
                      f'-DNCCL_GIN_PROXY_ENABLE={int(gin_type == 2)}', f'-DNCCL_GIN_GDAKI_ENABLE={int(gin_type == 3)}']
        else:
            include = [os.path.join(_ROOT, 'include')]
        h = hashlib.sha256()
        with open(_SRC, 'rb') as f:
            h.update(f.read())
        h.update(' '.join(flags).encode())
        tag = h.hexdigest()[:12]
        name = f'h20_mega_moe_{tag}'
        build_dir = os.path.join(os.path.expanduser('~'), '.deep_gemm', 'h20_v2', name)
        os.makedirs(build_dir, exist_ok=True)
        _EXT[key] = load(name=name, sources=[_SRC], build_directory=build_dir, extra_include_paths=include,
                         extra_cuda_cflags=flags)
    return _EXT[key]


# H, I, global experts, top-k, EP, format -> measured tile width and weight layout by tokens/rank.
_MEASURED = {
    (4096, 1536, 640, 8, 8, 'mxfp4'): {
        **dict.fromkeys((2,), (8, False)),
        **dict.fromkeys((1, 4, 8, 16, 32, 40, 64), (8, True)),
        **dict.fromkeys((96, 112, 128, 160), (16, True)),
        **dict.fromkeys((192, 224), (24, True)),
        **dict.fromkeys((256, 288), (32, True)),
    },
    (4096, 1536, 640, 8, 8, 'qoq'): {
        **dict.fromkeys((1, 4), (8, False)),
        **dict.fromkeys((2, 8, 16, 32, 40, 64), (8, True)),
        **dict.fromkeys((96, 112, 128, 160), (16, True)),
        **dict.fromkeys((192, 224), (24, True)),
        **dict.fromkeys((256, 288), (32, True)),
    },
    (4096, 1536, 640, 8, 16, 'mxfp4'): {
        **dict.fromkeys((1, 2, 4, 8, 16, 32, 40), (8, True)),
        **dict.fromkeys((64,), (16, True)),
        **dict.fromkeys((96, 112), (24, True)),
        **dict.fromkeys((128, 160), (32, True)),
        **dict.fromkeys((192,), (40, True)),
        **dict.fromkeys((224,), (48, True)),
        **dict.fromkeys((256,), (56, True)),
        **dict.fromkeys((288,), (64, True)),
    },
    (4096, 1536, 640, 8, 16, 'qoq'): {
        **dict.fromkeys((1, 2, 4, 8, 16, 32, 40), (8, True)),
        **dict.fromkeys((64,), (16, True)),
        **dict.fromkeys((96, 112), (24, False)),
        **dict.fromkeys((128, 160), (32, True)),
        **dict.fromkeys((192,), (40, True)),
        **dict.fromkeys((224,), (48, True)),
        **dict.fromkeys((256,), (56, True)),
        **dict.fromkeys((288,), (64, True)),
    },
    (4096, 2048, 256, 6, 8, 'mxfp4'): {
        **dict.fromkeys((1, 2, 4, 8, 16, 32), (8, False)),
        **dict.fromkeys((40,), (16, False)),
        **dict.fromkeys((64,), (16, True)),
        **dict.fromkeys((96,), (24, True)),
        **dict.fromkeys((112, 128), (32, True)),
        **dict.fromkeys((160,), (40, True)),
        **dict.fromkeys((192,), (48, True)),
        **dict.fromkeys((224,), (56, True)),
        **dict.fromkeys((256,), (64, True)),
    },
    (4096, 2048, 256, 6, 8, 'qoq'): {
        **dict.fromkeys((64,), (16, True)),
        **dict.fromkeys((1, 2, 4, 8, 16, 32), (8, True)),
        **dict.fromkeys((40,), (16, False)),
        **dict.fromkeys((96,), (24, True)),
        **dict.fromkeys((112, 128), (32, True)),
        **dict.fromkeys((160,), (40, True)),
        **dict.fromkeys((192,), (48, True)),
        **dict.fromkeys((224,), (56, True)),
        **dict.fromkeys((256,), (32, True)),
    },
    (4096, 2048, 256, 6, 16, 'mxfp4'): {
        **dict.fromkeys((1, 2, 4, 8), (8, False)),
        **dict.fromkeys((16, 32, 40), (16, True)),
        **dict.fromkeys((64,), (24, True)),
        **dict.fromkeys((96,), (40, True)),
        **dict.fromkeys((112, 128, 192), (48, True)),
        **dict.fromkeys((224, 256), (56, True)),
    },
    (4096, 2048, 256, 6, 16, 'qoq'): {
        **dict.fromkeys((1,), (8, False)),
        **dict.fromkeys((2, 4, 8, 16), (8, True)),
        **dict.fromkeys((32, 40), (16, True)),
        **dict.fromkeys((64,), (24, True)),
        **dict.fromkeys((96,), (40, True)),
        **dict.fromkeys((112, 128, 192), (48, True)),
        **dict.fromkeys((224, 256), (56, True)),
    },
    (5120, 2304, 384, 6, 8, 'mxfp4'): {
        **dict.fromkeys((1, 2, 4, 8, 16, 32, 40), (8, False)),
        **dict.fromkeys((64,), (16, False)),
        **dict.fromkeys((96,), (16, True)),
        **dict.fromkeys((112, 128), (24, True)),
        **dict.fromkeys((160, 192), (32, True)),
        **dict.fromkeys((224,), (40, True)),
        **dict.fromkeys((256,), (48, True)),
    },
    (5120, 2304, 384, 6, 8, 'qoq'): {
        **dict.fromkeys((1, 2, 4, 8, 16, 32, 40), (8, True)),
        **dict.fromkeys((64, 96), (16, True)),
        **dict.fromkeys((112, 128), (24, True)),
        **dict.fromkeys((160, 192), (32, True)),
        **dict.fromkeys((224,), (40, True)),
        **dict.fromkeys((256,), (48, True)),
    },
    (5120, 2304, 384, 6, 16, 'mxfp4'): {
        **dict.fromkeys((1, 2, 4, 8), (8, False)),
        **dict.fromkeys((16,), (8, True)),
        **dict.fromkeys((40,), (16, True)),
        **dict.fromkeys((32, 64, 96), (24, True)),
        **dict.fromkeys((112, 128), (32, True)),
        **dict.fromkeys((192,), (48, True)),
        **dict.fromkeys((224,), (56, True)),
        **dict.fromkeys((256,), (64, True)),
    },
    (5120, 2304, 384, 6, 16, 'qoq'): {
        **dict.fromkeys((1,), (8, False)),
        **dict.fromkeys((2, 4, 8, 16), (8, True)),
        **dict.fromkeys((32, 40), (16, True)),
        **dict.fromkeys((64, 96), (24, True)),
        **dict.fromkeys((112, 128), (32, True)),
        **dict.fromkeys((192,), (48, True)),
        **dict.fromkeys((224,), (56, True)),
        **dict.fromkeys((256,), (64, True)),
    },
    (4096, 2048, 256, 8, 8, 'mxfp4'): {
        **dict.fromkeys((1, 2, 4, 8, 16, 32, 40), (8, False)),
        **dict.fromkeys((64,), (16, False)),
        **dict.fromkeys((96,), (24, True)),
        **dict.fromkeys((112, 128), (32, True)),
        **dict.fromkeys((160,), (40, True)),
        **dict.fromkeys((192,), (48, True)),
        **dict.fromkeys((224,), (56, True)),
        **dict.fromkeys((256,), (64, True)),
    },
    (4096, 2048, 256, 8, 8, 'qoq'): {
        **dict.fromkeys((40,), (8, False)),
        **dict.fromkeys((1, 2, 4, 8, 16, 32), (8, True)),
        **dict.fromkeys((64,), (16, False)),
        **dict.fromkeys((96,), (24, True)),
        **dict.fromkeys((112, 128), (32, True)),
        **dict.fromkeys((160,), (40, True)),
        **dict.fromkeys((192,), (48, True)),
        **dict.fromkeys((224,), (56, True)),
        **dict.fromkeys((256,), (32, True)),
    },
    (4096, 2048, 256, 8, 16, 'mxfp4'): {
        **dict.fromkeys((1, 2, 4, 8), (8, False)),
        **dict.fromkeys((16, 32), (16, True)),
        **dict.fromkeys((40,), (24, True)),
        **dict.fromkeys((64,), (32, True)),
        **dict.fromkeys((96, 192), (48, True)),
        **dict.fromkeys((112, 224), (56, True)),
        **dict.fromkeys((128, 256), (64, True)),
    },
    (4096, 2048, 256, 8, 16, 'qoq'): {
        **dict.fromkeys((1,), (8, False)),
        **dict.fromkeys((2, 4, 8), (8, True)),
        **dict.fromkeys((16, 32), (16, True)),
        **dict.fromkeys((40,), (24, True)),
        **dict.fromkeys((64,), (32, True)),
        **dict.fromkeys((96, 192), (48, True)),
        **dict.fromkeys((112, 224), (56, True)),
        **dict.fromkeys((128, 256), (64, True)),
    },
}


class H20V2Buffer:
    """Symmetric P2P buffer: pools for `num_max_tokens_per_rank` tokens from every rank, combine slots, flags.
    Counter storage grows with token capacity; expert-local rows are padded for 32-token work items.
    Capacity is bounded by available memory and index representation, not a fixed expert-tile count.
    EP16 (`H20V2EP16`): `group` is the node's 8 ranks, `num_experts` the node's, the rows per rank 2T."""

    def __init__(self, group, num_experts: int, num_max_tokens_per_rank: int, topk: int, hidden: int,
                 intermediate: int, gin_type: int = 0, quant: str = 'mxfp4'):
        world, rank = group.size(), group.rank()
        assert num_experts % world == 0
        assert quant in ('mxfp4', 'qoq')
        self.quant = quant
        nodes = 2 if gin_type else 1
        shape = (hidden, intermediate, num_experts * nodes, topk, world * nodes, quant)
        self.nodes = nodes
        self.shape = shape
        self.measured = _MEASURED.get(shape, {})
        self.default_compact = True
        self.ext = _ext(gin_type, quant == 'qoq')
        self.gin_args = []
        key = (world, num_experts, num_max_tokens_per_rank, topk, hidden, intermediate, quant, gin_type)
        assert not _KEY or _KEY['key'] == key, 'one H20V2Buffer configuration per process'
        if not _KEY:
            handle = self.ext.init(rank, world, num_experts // world, num_max_tokens_per_rank, hidden, intermediate, topk)
            handles = [None] * world
            dist.all_gather_object(handles, handle, group=group)
            self.ext.open_peers(handles)
            dist.barrier(group=group)
            _KEY['key'] = key
        self.group = group

    def weight_config(self, tokens, tile_tokens):
        if tokens in self.measured:
            tile, compact = self.measured[tokens]
        else:
            tile = 0
            compact = self.default_compact
            # Non-compact 80B/128 layout on regimes where planar 68B/128 has extra index-load overhead
            if self.shape == (4096, 1536, 640, 8, 8, 'qoq') and tokens <= 4:
                compact = False
            elif self.shape == (4096, 1536, 640, 8, 16, 'qoq') and 80 < tokens <= 120:
                compact = False
            elif self.nodes == 2 and self.shape[2] != 640 and tokens <= 8 and self.quant == 'mxfp4':
                compact = False
            elif self.nodes == 1 and self.shape[2] != 640 and tokens <= 40 and self.quant == 'mxfp4':
                compact = False
        return int(tile_tokens or tile), compact


def _v2_tiles(fused: torch.Tensor, compact: bool = False, qoq: bool = False) -> torch.Tensor:
    """Prepare and cache either planar codes/metadata or interleaved MXFP4 LUT offsets."""
    if qoq and not compact:
        return fused
    attr = '_h20_compact_qoq_tiles' if qoq else ('_h20_compact_mx_tiles' if compact else '_h20_mx_tiles')
    tiles = getattr(fused, attr, None)
    if tiles is None:
        rows = fused.view(-1, 256, 80)
        metadata = rows[:, :, 64:68]
        if not qoq:
            assert int(metadata.max()) < 32
            metadata = metadata * 8
        if compact:
            tiles = fused.new_empty((rows.size(0), 256 * 68))
            tiles[:, :256 * 64].view(-1, 256, 64).copy_(rows[:, :, :64])
            tiles[:, 256 * 64:].view(-1, 256, 4).copy_(metadata)
        else:
            tiles = fused.clone()
            tiles.view(-1, 256, 80)[:, :, 64:68].copy_(metadata)
        setattr(fused, attr, tiles)
    return tiles


def mxfp4_mega_moe_h20_v2(y, x, x_sf, topk_ids, topk_w, l1, l2, buffer: H20V2Buffer, activation_clamp=10.0,
                          tile_tokens=0, stamps=None):
    """y[T, H] bf16 = sum_k w[t, k] * FFN_{e(t, k)}(x[t]); l1 / l2 = (fused tiles, tile-major scales, row factors)."""
    assert buffer.quant == 'mxfp4'
    tile, compact = buffer.weight_config(x.size(0), tile_tokens)
    buffer.ext.run(x, x_sf, topk_ids, topk_w, y, _v2_tiles(l1[0], compact), l1[2],
                   _v2_tiles(l2[0], compact), l2[2], float(activation_clamp), tile, stamps, buffer.gin_args)


def qoq_mega_moe_h20_v2(y, x, x_sf, topk_ids, topk_w, l1, l2, buffer: H20V2Buffer, activation_clamp=10.0,
                        tile_tokens=0, stamps=None):
    """QServe W4A8: x int8 [T, H] (any 1-byte dtype) with one scale per token repeated per K128 (x_sf [T, H/128]),
    or x bf16 [T, H] (EP8; x_sf ignored): quantised to per token int8 inside the launch;
    l1 / l2 = deep_gemm.transform_qoq_weights_for_mega_moe_fused (fused tiles, tile-major [s2, z], s1 per row)."""
    assert buffer.quant == 'qoq'
    if x.dtype == torch.bfloat16 and x_sf is None:
        x_sf = torch.empty(0, dtype=torch.float32, device=x.device)
    tile, compact = buffer.weight_config(x.size(0), tile_tokens) if x.dtype != torch.bfloat16 else (int(tile_tokens), False)
    buffer.ext.run(x, x_sf, topk_ids, topk_w, y, _v2_tiles(l1[0], compact, qoq=True), l1[2],
                   _v2_tiles(l2[0], compact, qoq=True), l2[2], float(activation_clamp), tile, stamps, buffer.gin_args)


class H20V2EP16:
    """Two-node EP16: global rank r = node * 8 + local, expert e on rank e // (E / 16). Each rank exchanges its T rows
    with its rail peer r ^ 8 inside the v2 launch (NCCL GIN, one 2-rank communicator per rail pair, the NIC buffers one
    symmetric window on it; deep_gemm/mega/ep16.py's session) and runs the node's experts over 2T rows. Call as
    `mxfp4_mega_moe_h20_v2(y, x, x_sf, topk_ids, topk_w, l1, l2, ep16.buffer)` with this rank's T rows and global
    top-k ids; the weights are this rank's E / 16 experts."""

    def __init__(self, world_group, node_group, num_experts: int, t: int, topk: int, hidden: int, intermediate: int,
                 quant: str = 'mxfp4'):
        from .ep16 import _gin_session
        assert world_group.size() == 16 and node_group.size() == 8 and num_experts % 16 == 0 and t > 0
        self.rank = world_group.rank()
        self.node = self.rank // 8
        local = self.rank % 8
        for i in range(8):  # every rank creates every rail communicator
            g = dist.new_group([i, i + 8])
            if i == local:
                rail = g
        dist.barrier(group=rail)  # ProcessGroupNCCL creates its communicator lazily
        comm = int(rail._get_backend(torch.device('cuda'))._comm_ptr())
        session = _gin_session()
        contexts = 4
        # Match the kernel's 16-byte NIC row stride (top-6 needs tail padding).
        row = (hidden + hidden // 128 * 4 + topk * 12 + 15) & ~15
        nbytes = 2 * t * row + 2 * t * hidden * 2 + 16  # layout/h20_ep16_gin.cuh (+ epoch, send counter)
        self._gin = (session, session.create(comm, self.node, 2, nbytes, contexts, t))
        base, win, dev_comm, ctx, gin_type = (int(v) for v in session.info(self._gin[1]))
        assert ctx >= 1 and gin_type in (2, 3), f'NCCL GIN type {gin_type}: needs proxy (2) or GDAKI (3)'
        self.rail = rail
        dist.barrier(group=rail)
        self.buffer = H20V2Buffer(node_group, num_experts // 2, 2 * t, topk, hidden, intermediate, gin_type, quant)
        self.buffer.gin_args = [dev_comm, win, base, self.node, t, ctx]
        # both nodes past the extension build before the first launch (its input wait times out after 30 s)
        dist.barrier(group=world_group)

    def destroy(self):
        if self._gin is None:
            return
        torch.cuda.synchronize()
        self._gin[0].destroy(self._gin[1])
        self._gin = None
