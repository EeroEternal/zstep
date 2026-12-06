# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""Shared FP32 Rotary Position Embedding primitives (`rope.interleaved_fp32_pairs` & `rope.neox_half_rotary_fp32`).

Enforces 64-bit pointer arithmetic and strict mask bounds so unrotated pass-through slices
(`[rotary_dim:head_dim]`) and adjacent heads are never overwritten (FlashAttention-3 `#append_kv` invariant).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _interleaved_rope_fp32_kernel(
    x_ptr,
    cos_ptr,
    sin_ptr,
    stride_x_tok,
    stride_x_head,
    stride_cs_tok,
    NUM_HEADS: tl.constexpr,
    HALF_ROT: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    d = tl.arange(0, BLOCK_HALF)
    mask = d < HALF_ROT

    cs_base = tok * stride_cs_tok.to(tl.int64) + d
    c = tl.load(cos_ptr + cs_base, mask=mask, other=1.0).to(tl.float32)
    s = tl.load(sin_ptr + cs_base, mask=mask, other=0.0).to(tl.float32)

    x_base = x_ptr + tok * stride_x_tok.to(tl.int64) + head * stride_x_head.to(tl.int64)
    x_even = tl.load(x_base + 2 * d, mask=mask, other=0.0).to(tl.float32)
    x_odd = tl.load(x_base + 2 * d + 1, mask=mask, other=0.0).to(tl.float32)

    y_even = (x_even * c - x_odd * s).to(tl.bfloat16)
    y_odd = (x_odd * c + x_even * s).to(tl.bfloat16)
    tl.store(x_base + 2 * d, y_even, mask=mask)
    tl.store(x_base + 2 * d + 1, y_odd, mask=mask)


@triton.jit
def _neox_half_rotary_fp32_kernel(
    x_ptr,
    cos_ptr,
    sin_ptr,
    stride_x_tok,
    stride_x_head,
    stride_cs_tok,
    HALF_ROT: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    d = tl.arange(0, BLOCK_HALF)
    mask = d < HALF_ROT

    cs_base = tok * stride_cs_tok.to(tl.int64) + d
    c = tl.load(cos_ptr + cs_base, mask=mask, other=1.0).to(tl.float32)
    s = tl.load(sin_ptr + cs_base, mask=mask, other=0.0).to(tl.float32)

    x_base = x_ptr + tok * stride_x_tok.to(tl.int64) + head * stride_x_head.to(tl.int64)
    x0 = tl.load(x_base + d, mask=mask, other=0.0).to(tl.float32)
    x1 = tl.load(x_base + HALF_ROT + d, mask=mask, other=0.0).to(tl.float32)

    y0 = (x0 * c - x1 * s).to(tl.bfloat16)
    y1 = (x1 * c + x0 * s).to(tl.bfloat16)
    tl.store(x_base + d, y0, mask=mask)
    tl.store(x_base + HALF_ROT + d, y1, mask=mask)


def apply_interleaved_rope_inplace(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    rotary_dim: int | None = None,
) -> torch.Tensor:
    """In-place GLM/DeepSeek/Hy4 interleaved `(2d, 2d+1)` FP32 RoPE (`rope.interleaved_fp32_pairs`)."""
    orig_ndim = x.ndim
    x_3d = x.unsqueeze(1) if orig_ndim == 2 else x
    tokens, num_heads, head_dim = x_3d.shape
    eff_rot = head_dim if rotary_dim is None else rotary_dim
    half_rot = eff_rot // 2
    if tokens > 0 and num_heads > 0 and half_rot > 0:
        block_half = triton.next_power_of_2(half_rot)
        _interleaved_rope_fp32_kernel[(tokens, num_heads)](
            x_3d,
            cos,
            sin,
            x_3d.stride(0),
            x_3d.stride(1),
            cos.stride(0),
            NUM_HEADS=num_heads,
            HALF_ROT=half_rot,
            BLOCK_HALF=block_half,
            num_warps=4,
        )
    return x


def apply_neox_rope_inplace(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    rotary_dim: int | None = None,
) -> torch.Tensor:
    """In-place NeoX split-half partial/full FP32 RoPE (`rope.neox_half_rotary_fp32`)."""
    orig_ndim = x.ndim
    x_3d = x.unsqueeze(1) if orig_ndim == 2 else x
    tokens, num_heads, head_dim = x_3d.shape
    eff_rot = head_dim if rotary_dim is None else rotary_dim
    half_rot = eff_rot // 2
    if tokens > 0 and num_heads > 0 and half_rot > 0:
        block_half = triton.next_power_of_2(half_rot)
        _neox_half_rotary_fp32_kernel[(tokens, num_heads)](
            x_3d,
            cos,
            sin,
            x_3d.stride(0),
            x_3d.stride(1),
            cos.stride(0),
            HALF_ROT=half_rot,
            BLOCK_HALF=block_half,
            num_warps=4,
        )
    return x
