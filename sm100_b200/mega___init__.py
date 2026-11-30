import torch
from typing import Tuple, Optional
from ..utils.math import align

# noinspection PyBroadException
try:
    # noinspection PyProtectedMember
    import torch.distributed._symmetric_memory as symm_mem
    import torch.distributed as dist
except Exception as exception:
    print(f'Failed to load mega kernels, please check your PyTorch version: {exception}')

from .. import _C


class SymmBuffer:
    def __init__(self, group: dist.ProcessGroup,
                 # MoE arguments
                 num_experts: int,
                 num_max_tokens_per_rank: int, num_topk: int,
                 hidden: int, intermediate_hidden: int,
                 use_fp8_dispatch: bool = True,
                 activation: str = 'swiglu',
                 act_format: str = 'fp8'):
        # `act_format`: 'fp8' (per-32 UE8M0), 'mxfp4' (packed E2M1, per-32 UE8M0), 'nvfp4' (packed E2M1, per-16 UE4M3)
        assert act_format in ('fp8', 'mxfp4', 'nvfp4')
        self.act_format = act_format
        self.act_sf_vec_size = {'fp8': 0, 'mxfp4': 32, 'nvfp4': 16}[act_format]
        self.group = group
        self.num_experts = num_experts
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.num_topk = num_topk
        self.hidden = hidden
        self.intermediate_hidden = intermediate_hidden

        # Allocate a symmetric buffer
        num_bytes, slice_input_buffers = _C.get_symm_buffer_size_for_mega_moe(
            group.size(), num_experts,
            num_max_tokens_per_rank, num_topk,
            hidden, intermediate_hidden,
            use_fp8_dispatch, activation, self.act_sf_vec_size
        )
        self.buffer = symm_mem.empty(num_bytes, dtype=torch.int8, device='cuda')
        self.handle = symm_mem.rendezvous(self.buffer, group=group)
        self.buffer.zero_()
        self.group.barrier()
        torch.cuda.synchronize()

        # Create input buffer views
        (self.x, self.x_sf,
         self.topk_idx, self.topk_weights,
         self.l1_acts, self.l1_acts_sf,
         self.l2_acts, self.l2_acts_sf) = slice_input_buffers(self.buffer)

    def destroy(self):
        self.handle = None
        self.buffer = None
        self.group = None
        self.x = None
        self.x_sf = None


def get_symm_buffer_for_mega_moe(group: dist.ProcessGroup,
                                 num_experts: int,
                                 num_max_tokens_per_rank: int, num_topk: int,
                                 hidden: int, intermediate_hidden: int,
                                 use_fp8_dispatch: bool = True,
                                 activation: str = 'swiglu',
                                 act_format: str = 'fp8') -> SymmBuffer:
    # SM100 full push pool: the parity-rotated push pool gives each local expert `pool / (2 * experts_per_rank)` rows,
    # sized from `ranks * capacity * topk`, so push (and its barrier-free path) would turn off once `ranks * tokens` exceeds
    # that stride (T = 64 / rank at capacity 128). Inflate the allocation so the stride holds `ranks * capacity` rows: push
    # stays on for every token count up to the requested capacity.
    if torch.cuda.get_device_capability()[0] == 10:
        num_experts_per_rank = num_experts // group.size()
        num_max_tokens_per_rank = -(-num_max_tokens_per_rank * 2 * num_experts_per_rank // min(num_topk, num_experts_per_rank))
    # Token count must be aligned to block sizes
    num_max_tokens_per_rank = align(num_max_tokens_per_rank, _C.get_token_alignment_for_mega_moe())

    return SymmBuffer(
        group, num_experts,
        num_max_tokens_per_rank, num_topk,
        hidden, intermediate_hidden,
        use_fp8_dispatch, activation, act_format
    )


def _interleave_l1_weights(l1_weights: Tuple[torch.Tensor, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
    # [gate: 0..7, up: 0..7, gate: 8..15, up: 8..15, ...] instead of [gate | up]
    def interleave(t, gran: int = 8) -> torch.Tensor:
        g, n, *rest = t.shape
        half = n // 2
        gate = t[:, :half].reshape(g, half // gran, gran, *rest)
        up = t[:, half:].reshape(g, half // gran, gran, *rest)
        return torch.empty_like(t).copy_(torch.stack([gate, up], dim=2).reshape(g, n, *rest))

    return interleave(l1_weights[0]), interleave(l1_weights[1])


def _transpose_sf_for_utccp(sf: torch.Tensor) -> torch.Tensor:
    num_groups, mn, packed_sf_k = sf.shape
    assert sf.dtype == torch.int and mn % 128 == 0
    result = (sf.reshape(num_groups, -1, 4, 32, packed_sf_k)
                .transpose(2, 3)
                .reshape(num_groups, mn, packed_sf_k))
    return torch.empty_like(sf).copy_(result)


def transform_weights_for_mega_moe(
    l1_weights: Tuple[torch.Tensor, torch.Tensor],
    l2_weights: Tuple[torch.Tensor, torch.Tensor]
) -> Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
    # L1: interleave gate/up, then transpose SF for UTCCP
    l1_interleaved = _interleave_l1_weights(l1_weights)
    l1_weights = (l1_interleaved[0], _transpose_sf_for_utccp(l1_interleaved[1]))
    # L2: only transpose SF for UTCCP
    l2_weights = (l2_weights[0], _transpose_sf_for_utccp(l2_weights[1]))
    return l1_weights, l2_weights


def relayout_weights_k128_for_mega_moe(
    l1_weights: Tuple[torch.Tensor, torch.Tensor],
    l2_weights: Tuple[torch.Tensor, torch.Tensor],
    atom_bytes: int = 64
) -> Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
    """Reorder transformed FP4 weight bytes `[E, N, K / 2]` into the K-atom layout `[E, K / (2 * atom_bytes), N, atom_bytes]`
    (same tensor shape, gc-moe layout), so that one TMA box of a weight tile is contiguous in global memory. Apply after
    `transform_weights_for_mega_moe`; scale factors are unchanged. On SM100, `fp8_fp4_mega_moe` expects `atom_bytes=64`
    (K128) and `fp4_fp4_mega_moe` expects `atom_bytes=128` (K256)."""
    def k128(w: torch.Tensor) -> torch.Tensor:
        e, n, kb = w.shape
        assert kb % atom_bytes == 0
        return w.view(e, n, kb // atom_bytes, atom_bytes).permute(0, 2, 1, 3).contiguous().view(e, n, kb)
    return (k128(l1_weights[0]), l1_weights[1]), (k128(l2_weights[0]), l2_weights[1])


def choose_nvfp4_block_n_for_mega_moe_sm90(
    num_tokens: int,
    num_topk: int,
    num_experts_per_rank: int,
    intermediate_hidden: int,
    family_threshold: int = 256,
) -> int:
    """Select the SM90 NVFP4 MegaMoE kernel family for one forward.

    BN256 is the fused small-M family and BN128 is the split L1/L2 family.
    ``M`` is the per-source-rank token count before top-k expansion. The
    measured H20/H200 production boundary is raw ``M <= family_threshold``;
    larger workloads use the split bigM implementation.

    ``intermediate_hidden`` remains in the public signature for compatibility
    with the original deployment-time selector; it no longer changes policy.
    """
    del intermediate_hidden
    if num_tokens < 0:
        raise ValueError("num_tokens must be non-negative")
    if num_topk <= 0 or num_experts_per_rank <= 0:
        raise ValueError("num_topk and num_experts_per_rank must be positive")
    if family_threshold <= 0:
        raise ValueError("family_threshold must be positive")
    return 256 if num_tokens <= family_threshold else 128


def _braid_nvfp4_mode2_signs(fused_weight: torch.Tensor) -> torch.Tensor:
    """Arrange FP4 sign bits for the SM90 Mode2 decoders."""
    if fused_weight.dtype != torch.uint8 or fused_weight.dim() != 3:
        raise ValueError("fused NVFP4 weight must be a 3-D uint8 tensor")
    experts, rows, storage_k = fused_weight.shape
    if storage_k % 80 != 0:
        raise ValueError(
            "fused NVFP4 K storage must contain 80-byte BK128 tiles")

    fused_rows = fused_weight.view(
        experts, rows, storage_k // 80, 80).clone()
    packed = fused_rows[..., :64].view(
        experts, rows, storage_k // 80, 16, 4)
    codes = torch.cat(((packed >> 4) & 0x0f, packed & 0x0f), dim=-1)
    magnitudes = codes & 0x07
    signs = codes >> 3
    braided_signs = torch.stack(
        (
            signs[..., 4], signs[..., 0],
            signs[..., 5], signs[..., 1],
            signs[..., 6], signs[..., 2],
            signs[..., 7], signs[..., 3],
        ),
        dim=-1,
    )
    braided_nibbles = magnitudes | (braided_signs << 3)
    fused_rows[..., :64] = (
        braided_nibbles[..., 0::2] |
        (braided_nibbles[..., 1::2] << 4)
    ).reshape(experts, rows, storage_k // 80, 64)
    return fused_rows.view(experts, rows, storage_k).contiguous()


def transform_nvfp4_weights_for_mega_moe_sm90(
    l1_weights: Tuple[torch.Tensor, torch.Tensor],
    l2_weights: Tuple[torch.Tensor, torch.Tensor],
    block_n: int = 128,
    block_k: int = 128,
    group_size: int = 16,
) -> Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
    """Prepack NVFP4 weights for the SM90 NVFP4 MegaMoE kernel.

    Input scale tensors are row-major ``(E, N, K/16)`` UE4M3. Returned scale
    tensors are tile-major ``(E, N/block_n, K/128, block_n, 8)`` and should be
    cached at weight-load time rather than rebuilt per forward pass. BN128 and
    BN256 both produce the same row-major fused packed-B bytes and use the
    common Mode2 braided sign layout. ``block_n`` controls only the retained
    scale-metadata view; the runtime selects fused or split independently.
    """
    from ..quantization_nvfp4 import (
        nvfp4_fuse_packed_with_scale_tile_major,
        nvfp4_scale_to_tile_major,
    )
    l1_packed, l1_scale = l1_weights
    l2_packed, l2_scale = l2_weights
    assert l1_packed.dtype == torch.uint8 and l2_packed.dtype == torch.uint8
    assert l1_scale.dtype == torch.uint8 and l2_scale.dtype == torch.uint8
    assert l1_packed.dim() == 3 and l2_packed.dim() == 3
    assert l1_scale.dim() == 3 and l2_scale.dim() == 3

    if block_n not in (128, 256):
        raise ValueError("SM90 NVFP4 block_n must be 128 or 256")

    l1_packed_il, l1_scale_il = _interleave_l1_weights((l1_packed, l1_scale))
    l1_scale_tm = nvfp4_scale_to_tile_major(l1_scale_il, block_n=block_n, block_k=block_k, group_size=group_size)
    l2_scale_tm = nvfp4_scale_to_tile_major(l2_scale, block_n=block_n, block_k=block_k, group_size=group_size)
    l1_packed_out = nvfp4_fuse_packed_with_scale_tile_major(
        l1_packed_il.contiguous(), l1_scale_tm, block_k=block_k)
    l2_packed_out = nvfp4_fuse_packed_with_scale_tile_major(
        l2_packed.contiguous(), l2_scale_tm, block_k=block_k)
    l1_packed_out = _braid_nvfp4_mode2_signs(l1_packed_out)
    l2_packed_out = _braid_nvfp4_mode2_signs(l2_packed_out)
    return (
        l1_packed_out,
        l1_scale_tm,
    ), (
        l2_packed_out,
        l2_scale_tm,
    )

def fp8_fp4_mega_moe(y: torch.Tensor,
                     l1_weights: Tuple[torch.Tensor, torch.Tensor],
                     l2_weights: Tuple[torch.Tensor, torch.Tensor],
                     sym_buffer: SymmBuffer,
                     cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
                     recipe: Tuple[int, int, int] = (1, 1, 32),
                     activation: str = 'swiglu',
                     activation_clamp: Optional[float] = None,
                     fast_math: bool = True):
    _C.fp8_fp4_mega_moe(
        y,
        l1_weights, l2_weights,
        cumulative_local_expert_recv_stats,
        sym_buffer.buffer,
        sym_buffer.handle.buffer_ptrs, sym_buffer.group.rank(),
        sym_buffer.num_max_tokens_per_rank,
        sym_buffer.num_experts, sym_buffer.num_topk,
        recipe,
        activation, activation_clamp,
        fast_math
    )


def fp4_fp4_mega_moe(y: torch.Tensor,
                     l1_weights: Tuple[torch.Tensor, torch.Tensor],
                     l2_weights: Tuple[torch.Tensor, torch.Tensor],
                     sym_buffer: SymmBuffer,
                     cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
                     recipe: Optional[Tuple[int, int, int]] = None,
                     activation: str = 'swiglu',
                     activation_clamp: Optional[float] = None,
                     fast_math: bool = True):
    """SM100 W4A4 MegaMoE (packed E2M1 activations + weights).

    The symmetric buffer must be created with `act_format='mxfp4'` (recipe (1, 1, 32), UE8M0 per 32)
    or `act_format='nvfp4'` (recipe (1, 1, 16), UE4M3 per 16). Weights: `(packed int8 [E, N, K/2],
    SF int32 [E, N, K/(4*vec)] MN-major)` after `transform_weights_for_mega_moe`.
    """
    assert sym_buffer.act_format in ('mxfp4', 'nvfp4'), 'buffer must be created with act_format mxfp4/nvfp4'
    if recipe is None:
        recipe = (1, 1, sym_buffer.act_sf_vec_size)
    assert recipe[2] == sym_buffer.act_sf_vec_size
    _C.fp4_fp4_mega_moe(
        y,
        l1_weights, l2_weights,
        cumulative_local_expert_recv_stats,
        sym_buffer.buffer,
        sym_buffer.handle.buffer_ptrs, sym_buffer.group.rank(),
        sym_buffer.num_max_tokens_per_rank,
        sym_buffer.num_experts, sym_buffer.num_topk,
        recipe,
        activation, activation_clamp,
        fast_math
    )


def nvfp4_mega_moe(y: torch.Tensor,
                  l1_weights: Tuple[torch.Tensor, torch.Tensor],
                  l2_weights: Tuple[torch.Tensor, torch.Tensor],
                  sym_buffer: SymmBuffer,
                  cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
                  l1_global_scales: Optional[torch.Tensor] = None,
                  l2_global_scales: Optional[torch.Tensor] = None,
                  recipe: Tuple[int, int, int] = (128, 128, 128),
                  activation: str = 'swiglu',
                  activation_clamp: Optional[float] = None,
                  fast_math: bool = True,
                  kernel_family: str = 'auto',
                  family_threshold: int = 256):
    """SM90 (Hopper) NVFP4 MegaMoE entry.

    Weight tensors are packed E2M1 FP4. Use
    ``transform_nvfp4_weights_for_mega_moe_sm90`` at weight-load time to apply
    the L1 gate/up interleave and prepack UE4M3 scales into
    ``(E, N/block_n, K/128, block_n, 8)``. Both layouts use Mode2 braided
    signs. The packed weights are shared by both kernel families. With
    ``kernel_family='auto'`` selects BN256 fused for raw per-source-rank
    ``M <= family_threshold`` and BN128 split above that threshold. The fused
    side then applies the
    architecture-specific M-range portfolio
    (dev-m dynamic, dynamic+RS mode5, or KF 424 static-RS). The split family
    remains the fixed bigM mode4+remap L1 followed by L2 scatter.
    """
    family_to_block_n = {
        'auto': 0,
        'split': 128,
        'fused': 256,
    }
    if kernel_family not in family_to_block_n:
        raise ValueError(
            "kernel_family must be one of 'auto', 'fused', or 'split'"
        )
    if family_threshold <= 0:
        raise ValueError("family_threshold must be positive")
    _C.nvfp4_mega_moe(
        y, l1_weights, l2_weights,
        cumulative_local_expert_recv_stats,
        l1_global_scales, l2_global_scales,
        sym_buffer.buffer,
        sym_buffer.handle.buffer_ptrs, sym_buffer.group.rank(),
        sym_buffer.num_max_tokens_per_rank,
        sym_buffer.num_experts, sym_buffer.num_topk,
        recipe, activation, activation_clamp, fast_math,
        family_to_block_n[kernel_family], family_threshold,
    )
