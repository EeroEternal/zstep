# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""Shared SM120 RMSNorm primitives with strict algebraic separation.

Maintains two distinct Ring-0 mathematical primitives rather than boolean-flag merging:
1. `norm.rmsnorm_gemma_unit_offset`: `(x_f32 * rsqrt(mean(x^2) + eps)) * (1.0 + w_f32) -> bf16`
   (used by `Qwen3.5` and `Qwen4` in both ungrouped and 4-stream grouped forms).
2. `norm.rmsnorm_t5_bf16_mul`: `(x_f32 * rsqrt(mean(x^2) + eps)).to(bf16) * w_bf16`
   (used by `Hy4-flash` / T5 / LLaMA checkpoints where normalized activations round to BF16
   prior to multiplying by `BF16` weights).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_gemma_unit_offset_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    stride_x_row,
    stride_out_row,
    eps,
    HIDDEN_SIZE: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    NUM_CHUNKS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    x_base = x_ptr + row * stride_x_row.to(tl.int64)
    out_base = out_ptr + row * stride_out_row.to(tl.int64)
    cols = tl.arange(0, CHUNK_SIZE)

    if NUM_CHUNKS == 1:
        mask = cols < HIDDEN_SIZE
        x = tl.load(x_base + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / HIDDEN_SIZE) + eps)
        y = (x * inv_rms) * (1.0 + w)
        tl.store(out_base + cols, y.to(tl.bfloat16), mask=mask)
    else:
        sq_sum = 0.0
        for c in tl.static_range(0, NUM_CHUNKS):
            offs = c * CHUNK_SIZE + cols
            mask = offs < HIDDEN_SIZE
            xc = tl.load(x_base + offs, mask=mask, other=0.0).to(tl.float32)
            sq_sum += tl.sum(xc * xc, axis=0)
        inv_rms = tl.rsqrt(sq_sum * (1.0 / HIDDEN_SIZE) + eps)
        for c in tl.static_range(0, NUM_CHUNKS):
            offs = c * CHUNK_SIZE + cols
            mask = offs < HIDDEN_SIZE
            xc = tl.load(x_base + offs, mask=mask, other=0.0).to(tl.float32)
            wc = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            yc = (xc * inv_rms) * (1.0 + wc)
            tl.store(out_base + offs, yc.to(tl.bfloat16), mask=mask)


@triton.jit
def _fused_add_rmsnorm_gemma_unit_offset_kernel(
    x_ptr,
    residual_ptr,
    w_ptr,
    normed_out_ptr,
    stride_row,
    eps,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < HIDDEN_SIZE
    off = row * stride_row.to(tl.int64) + cols
    x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
    res = tl.load(residual_ptr + off, mask=mask, other=0.0).to(tl.float32)
    summed_bf16 = (x + res).to(tl.bfloat16)
    tl.store(residual_ptr + off, summed_bf16, mask=mask)
    summed_f32 = summed_bf16.to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(summed_f32 * summed_f32, axis=0) * (1.0 / HIDDEN_SIZE) + eps)
    y = (summed_f32 * inv_rms) * (1.0 + w)
    tl.store(normed_out_ptr + off, y.to(tl.bfloat16), mask=mask)


@triton.jit
def _grouped_rmsnorm_gemma_unit_offset_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    stride_x_row,
    stride_out_row,
    eps,
    GROUP_DIM: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1).to(tl.int64)
    cols_local = tl.arange(0, BLOCK_G)
    mask = cols_local < GROUP_DIM
    cols = group * GROUP_DIM + cols_local
    x = tl.load(x_ptr + row * stride_x_row.to(tl.int64) + cols, mask=mask, other=0.0).to(
        tl.float32
    )
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / GROUP_DIM) + eps)
    y = (x * inv_rms) * (1.0 + w)
    tl.store(out_ptr + row * stride_out_row.to(tl.int64) + cols, y.to(tl.bfloat16), mask=mask)


@triton.jit
def _rmsnorm_t5_bf16_mul_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    stride_x_row,
    stride_out_row,
    eps,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < HIDDEN_SIZE
    x = tl.load(x_ptr + row * stride_x_row.to(tl.int64) + cols, mask=mask, other=0.0).to(
        tl.float32
    )
    w_bf16 = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.bfloat16)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / HIDDEN_SIZE) + eps)
    norm_bf16 = (x * inv_rms).to(tl.bfloat16)
    y = norm_bf16 * w_bf16
    tl.store(out_ptr + row * stride_out_row.to(tl.int64) + cols, y, mask=mask)


@triton.jit
def _fused_add_rmsnorm_t5_bf16_mul_kernel(
    x_ptr,
    residual_ptr,
    w_ptr,
    normed_out_ptr,
    stride_row,
    eps,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < HIDDEN_SIZE
    off = row * stride_row.to(tl.int64) + cols
    x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
    res = tl.load(residual_ptr + off, mask=mask, other=0.0).to(tl.float32)
    summed_bf16 = (x + res).to(tl.bfloat16)
    tl.store(residual_ptr + off, summed_bf16, mask=mask)
    summed_f32 = summed_bf16.to(tl.float32)
    w_bf16 = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.bfloat16)
    inv_rms = tl.rsqrt(tl.sum(summed_f32 * summed_f32, axis=0) * (1.0 / HIDDEN_SIZE) + eps)
    norm_bf16 = (summed_f32 * inv_rms).to(tl.bfloat16)
    tl.store(normed_out_ptr + off, norm_bf16 * w_bf16, mask=mask)


def rmsnorm_gemma_unit_offset(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Zero-centered Gemma/Qwen RMSNorm (`norm.rmsnorm_gemma_unit_offset`)."""
    orig_shape = x.shape
    x_2d = x.view(-1, orig_shape[-1])
    rows, hidden_size = x_2d.shape
    out_2d = (
        torch.empty_like(x_2d, dtype=torch.bfloat16)
        if out is None
        else out.view(-1, hidden_size)
    )
    if rows > 0:
        if hidden_size <= 4096:
            chunk_size = triton.next_power_of_2(hidden_size)
            num_chunks = 1
        else:
            chunk_size = 2048
            num_chunks = (hidden_size + chunk_size - 1) // chunk_size
        _rmsnorm_gemma_unit_offset_kernel[(rows,)](
            x_2d,
            weight,
            out_2d,
            x_2d.stride(0),
            out_2d.stride(0),
            eps,
            HIDDEN_SIZE=hidden_size,
            CHUNK_SIZE=chunk_size,
            NUM_CHUNKS=num_chunks,
            num_warps=8,
        )
    return out_2d.view(orig_shape) if out is None else out


def fused_add_rmsnorm_gemma_unit_offset(
    delta: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    *,
    normed_out: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """In-place `residual += delta` (BF16) + zero-centered Gemma/Qwen RMSNorm."""
    rows, hidden_size = delta.shape
    if rows > 0:
        block_n = triton.next_power_of_2(hidden_size)
        _fused_add_rmsnorm_gemma_unit_offset_kernel[(rows,)](
            delta,
            residual,
            weight,
            normed_out,
            residual.stride(0),
            eps,
            HIDDEN_SIZE=hidden_size,
            BLOCK_N=block_n,
            num_warps=8,
        )
    return normed_out


def grouped_rmsnorm_gemma_unit_offset(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    num_groups: int = 4,
    out: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Grouped zero-centered Gemma/Qwen RMSNorm across `num_groups` streams (`[rows, num_groups * D]`)."""
    rows, total_dim = x.shape
    if total_dim % num_groups != 0:
        raise ValueError(f"total_dim={total_dim} must be divisible by num_groups={num_groups}")
    group_dim = total_dim // num_groups
    out_t = torch.empty_like(x, dtype=torch.bfloat16) if out is None else out
    if rows > 0:
        block_g = triton.next_power_of_2(group_dim)
        _grouped_rmsnorm_gemma_unit_offset_kernel[(rows, num_groups)](
            x,
            weight,
            out_t,
            x.stride(0),
            out_t.stride(0),
            eps,
            GROUP_DIM=group_dim,
            BLOCK_G=block_g,
            num_warps=4 if block_g <= 2048 else 8,
        )
    return out_t


def rmsnorm_t5_bf16_mul(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    """T5/Hunyuan pre-cast BF16 RMSNorm (`norm.rmsnorm_t5_bf16_mul`)."""
    orig_shape = x.shape
    x_2d = x.view(-1, orig_shape[-1])
    rows, hidden_size = x_2d.shape
    out_2d = (
        torch.empty_like(x_2d, dtype=torch.bfloat16)
        if out is None
        else out.view(-1, hidden_size)
    )
    if rows > 0:
        block_n = triton.next_power_of_2(hidden_size)
        _rmsnorm_t5_bf16_mul_kernel[(rows,)](
            x_2d,
            weight,
            out_2d,
            x_2d.stride(0),
            out_2d.stride(0),
            eps,
            HIDDEN_SIZE=hidden_size,
            BLOCK_N=block_n,
            num_warps=8,
        )
    return out_2d.view(orig_shape) if out is None else out


def fused_add_rmsnorm_t5_bf16_mul(
    delta: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    *,
    normed_out: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    """In-place `residual += delta` (BF16) + T5/Hunyuan pre-cast BF16 RMSNorm."""
    rows, hidden_size = delta.shape
    if rows > 0:
        block_n = triton.next_power_of_2(hidden_size)
        _fused_add_rmsnorm_t5_bf16_mul_kernel[(rows,)](
            delta,
            residual,
            weight,
            normed_out,
            residual.stride(0),
            eps,
            HIDDEN_SIZE=hidden_size,
            BLOCK_N=block_n,
            num_warps=8,
        )
    return normed_out
