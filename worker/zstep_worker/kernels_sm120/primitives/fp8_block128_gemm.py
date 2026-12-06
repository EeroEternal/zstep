# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""Shared Block-128 FP8 E4M3 GEMM & Ragged MoE GEMV Primitives (`sm_120`).

Implements the exact cross-model native-FP8 algebra shared across `DeepSeek-V4.1`,
`Qwen3.5-FP8`, and `Hy4-flash-FP8`:
- `gemm.fp8_e4m3_block128.bf16_out`: `[1, 128]` per-token FP32 activation scale x `[128, 128]`
  FP32 weight block scale with FP32 Tensor Core accumulation -> BF16.
- `gemm.grouped_moe_fp8_e4m3_block128.bf16_out`: CUDA-Graph-safe ragged/decode MoE expert
  Block-128 FP8 GEMV with weighted expert accumulation.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _quantize_act_fp8_per_token_128_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    stride_x_row,
    stride_q_row,
    stride_s_row,
):
    row = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1).to(tl.int64)
    cols = blk * 128 + tl.arange(0, 128)
    x = tl.load(x_ptr + row * stride_x_row.to(tl.int64) + cols).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=0)
    scale = tl.maximum(amax * (1.0 / 448.0), 1.0e-12)
    q = tl.clamp(x / scale, -448.0, 448.0).to(tl.float8e4nv)
    tl.store(q_ptr + row * stride_q_row.to(tl.int64) + cols, q)
    tl.store(s_ptr + row * stride_s_row.to(tl.int64) + blk, scale)


@triton.jit(do_not_specialize=["m_rows"])
def _fp8_block128_matmul_kernel(
    a_ptr,
    a_s_ptr,
    b_ptr,
    b_s_ptr,
    c_ptr,
    m_rows,
    stride_am,
    stride_asm,
    stride_bn,
    stride_bsn,
    stride_cm,
    N_COLS: tl.constexpr,
    K_COLS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < m_rows
    mask_n = offs_n < N_COLS
    offs_k = tl.arange(0, 128)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    n_blk_offs = (offs_n // 128).to(tl.int64)
    num_k_blocks = K_COLS // 128

    for kb in range(0, num_k_blocks):
        k_cols = kb * 128 + offs_k
        a_ptrs = a_ptr + offs_m[:, None].to(tl.int64) * stride_am.to(tl.int64) + k_cols[None, :]
        b_ptrs = b_ptr + offs_n[:, None].to(tl.int64) * stride_bn.to(tl.int64) + k_cols[None, :]
        a_tile = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
        b_tile = tl.load(b_ptrs, mask=mask_n[:, None], other=0.0)

        a_s = tl.load(
            a_s_ptr + offs_m.to(tl.int64) * stride_asm.to(tl.int64) + kb,
            mask=mask_m,
            other=0.0,
        ).to(tl.float32)
        b_s = tl.load(
            b_s_ptr + n_blk_offs * stride_bsn.to(tl.int64) + kb,
            mask=mask_n,
            other=0.0,
        ).to(tl.float32)

        dot_tile = tl.dot(a_tile, tl.trans(b_tile), out_dtype=tl.float32)
        acc += dot_tile * (a_s[:, None] * b_s[None, :])

    c_ptrs = c_ptr + offs_m[:, None].to(tl.int64) * stride_cm.to(tl.int64) + offs_n[None, :]
    tl.store(c_ptrs, acc.to(tl.bfloat16), mask=mask_m[:, None] & mask_n[None, :])


@triton.jit(do_not_specialize=["num_tokens"])
def _grouped_moe_fp8_block128_gemv_kernel(
    x_q_ptr,
    x_s_ptr,
    w_q_ptr,
    w_s_ptr,
    topk_ids_ptr,
    topk_weights_ptr,
    out_ptr,
    num_tokens,
    stride_xm,
    stride_xsm,
    stride_we,
    stride_wn,
    stride_wse,
    stride_wsn,
    stride_tid_m,
    stride_tw_m,
    stride_out_m,
    NUM_EXPERTS: tl.constexpr,
    TOPK: tl.constexpr,
    N_COLS: tl.constexpr,
    K_COLS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    if tok >= num_tokens:
        return

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N_COLS
    n_blk_offs = (offs_n // 128).to(tl.int64)
    offs_k = tl.arange(0, 128)
    num_k_blocks = K_COLS // 128

    total = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for slot in range(0, TOPK):
        exp_id = tl.load(topk_ids_ptr + tok * stride_tid_m.to(tl.int64) + slot).to(tl.int64)
        valid_exp = (exp_id >= 0) & (exp_id < NUM_EXPERTS)
        safe_exp = tl.where(valid_exp, exp_id, 0)
        rw = tl.load(topk_weights_ptr + tok * stride_tw_m.to(tl.int64) + slot).to(tl.float32)
        rw = tl.where(valid_exp, rw, 0.0)

        acc_e = tl.zeros((BLOCK_N,), dtype=tl.float32)
        w_exp_base = w_q_ptr + safe_exp * stride_we.to(tl.int64)
        ws_exp_base = w_s_ptr + safe_exp * stride_wse.to(tl.int64)
        for kb in range(0, num_k_blocks):
            k_cols = kb * 128 + offs_k
            xq = tl.load(x_q_ptr + tok * stride_xm.to(tl.int64) + k_cols).to(tl.float32)
            xs = tl.load(x_s_ptr + tok * stride_xsm.to(tl.int64) + kb).to(tl.float32)
            w_ptrs = (
                w_exp_base
                + offs_n[:, None].to(tl.int64) * stride_wn.to(tl.int64)
                + k_cols[None, :]
            )
            wq = tl.load(w_ptrs, mask=mask_n[:, None], other=0.0).to(tl.float32)
            ws = tl.load(
                ws_exp_base + n_blk_offs * stride_wsn.to(tl.int64) + kb,
                mask=mask_n,
                other=0.0,
            ).to(tl.float32)
            acc_e += tl.sum(wq * xq[None, :], axis=1) * (xs * ws)
        total += acc_e * rw

    tl.store(
        out_ptr + tok * stride_out_m.to(tl.int64) + offs_n,
        total.to(tl.bfloat16),
        mask=mask_n,
    )


def quantize_activation_fp8_per_token_128(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D BF16/FP32 `[M, K]` into `float8_e4m3fn` `[M, K]` + FP32 scale `[M, K // 128]`."""
    rows, k_cols = x.shape
    if k_cols % 128 != 0:
        raise ValueError(f"K={k_cols} must be divisible by 128")
    k_blocks = k_cols // 128
    q_out = torch.empty((rows, k_cols), device=x.device, dtype=torch.float8_e4m3fn)
    s_out = torch.empty((rows, k_blocks), device=x.device, dtype=torch.float32)
    if rows > 0:
        _quantize_act_fp8_per_token_128_kernel[(rows, k_blocks)](
            x,
            q_out,
            s_out,
            x.stride(0),
            q_out.stride(0),
            s_out.stride(0),
            num_warps=4,
        )
    return q_out, s_out


def fp8_block128_linear(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale_block128: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Piecewise-bucketed Block-128 FP8 E4M3 linear projection (`gemm.fp8_e4m3_block128.bf16_out`)."""
    orig_shape = x.shape
    x_2d = x.view(-1, orig_shape[-1])
    rows, k_cols = x_2d.shape
    n_cols, wk_cols = w_fp8.shape
    if k_cols != wk_cols or k_cols % 128 != 0:
        raise ValueError(f"Incompatible shapes x={tuple(x_2d.shape)} vs w_fp8={tuple(w_fp8.shape)}")

    out_2d = (
        torch.empty((rows, n_cols), device=x.device, dtype=torch.bfloat16)
        if out is None
        else out.view(rows, n_cols)
    )
    if rows == 0:
        return out_2d.view(*orig_shape[:-1], n_cols) if out is None else out

    a_q, a_s = quantize_activation_fp8_per_token_128(x_2d)
    if rows <= 16:
        block_m = 16
    elif rows <= 64:
        block_m = 64
    else:
        block_m = 128
    block_n = 64 if n_cols < 128 else 128
    grid = (triton.cdiv(rows, block_m), triton.cdiv(n_cols, block_n))
    _fp8_block128_matmul_kernel[grid](
        a_q,
        a_s,
        w_fp8,
        w_scale_block128,
        out_2d,
        rows,
        a_q.stride(0),
        a_s.stride(0),
        w_fp8.stride(0),
        w_scale_block128.stride(0),
        out_2d.stride(0),
        N_COLS=n_cols,
        K_COLS=k_cols,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4 if block_m <= 16 else 8,
        num_stages=3,
    )
    return out_2d.view(*orig_shape[:-1], n_cols) if out is None else out


def grouped_moe_fp8_block128_gemv(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale_block128: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """CUDA-Graph-safe ragged/decode MoE Block-128 FP8 GEMV (`gemm.grouped_moe_fp8_e4m3_block128.bf16_out`)."""
    rows, k_cols = x.shape
    num_experts, n_cols, _ = w_fp8.shape
    topk = topk_ids.shape[1]
    out_t = (
        torch.empty((rows, n_cols), device=x.device, dtype=torch.bfloat16)
        if out is None
        else out
    )
    if rows == 0:
        return out_t
    x_q, x_s = quantize_activation_fp8_per_token_128(x)
    block_n = 64 if n_cols < 128 else 128
    grid = (rows, triton.cdiv(n_cols, block_n))
    _grouped_moe_fp8_block128_gemv_kernel[grid](
        x_q,
        x_s,
        w_fp8,
        w_scale_block128,
        topk_ids,
        topk_weights,
        out_t,
        rows,
        x_q.stride(0),
        x_s.stride(0),
        w_fp8.stride(0),
        w_fp8.stride(1),
        w_scale_block128.stride(0),
        w_scale_block128.stride(1),
        topk_ids.stride(0),
        topk_weights.stride(0),
        out_t.stride(0),
        NUM_EXPERTS=num_experts,
        TOPK=topk,
        N_COLS=n_cols,
        K_COLS=k_cols,
        BLOCK_N=block_n,
        num_warps=4,
    )
    return out_t
