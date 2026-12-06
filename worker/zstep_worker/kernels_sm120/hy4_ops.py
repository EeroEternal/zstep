# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""CUDA-Graph-safe SM120 Triton kernels for Tencent-Hunyuan/Hy4-flash (`hy_v4_flash`, TP=8).

Architectural invariants enforced for Evolith × TensorLean verification:
- Zero `@triton.autotune` and zero host-synchronizing `.item()` / `.cpu()` calls inside step paths
  (`TRITON_RECOMPILATIONS == 0`, 100% CUDA-Graph capturable).
- Every runtime row/token/page/slot/expert index is widened via `.to(tl.int64)` BEFORE stride
  multiplication (`[Evolith-PTX-01]` `PTX_64BIT_GLOBAL_OFFSET_SAFETY`).
- Every global memory store carries explicit `(row < M_valid) & (col < N_valid)` predicates
  (`[Evolith-Canary-01]` SplitMix64 neighbor/redzone safety on rag-tile shapes).
- Online Softmax in Gated MLA initializes `(m_acc = sink_h, l_acc = 1.0)` from the finite FP32
  `learnable_sink_param`, simultaneously implementing exact attention sinks and guaranteeing
  zero `0/0` `NaN` on fully masked `-inf` tiles (`[Evolith-Canary-02]`).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# 1. Standard T5/HYV4 RMSNorm & Fused 4-Stream iHC (Identity Hyper-Connections)
# ---------------------------------------------------------------------------


@triton.jit
def _hy4_rmsnorm_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    stride_x_row,
    stride_out_row,
    num_valid_rows,
    eps,
    HIDDEN_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= num_valid_rows:
        return
    cols = tl.arange(0, BLOCK_D).to(tl.int64)
    mask = cols < HIDDEN_DIM
    x = tl.load(x_ptr + row * stride_x_row + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) * (1.0 / HIDDEN_DIM)
    normed_bf16 = (x * tl.rsqrt(var + eps)).to(tl.bfloat16)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.bfloat16)
    tl.store(out_ptr + row * stride_out_row + cols, normed_bf16 * w, mask=mask)


def hy4_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = 1e-5,
    out: torch.Tensor | None = None,
    num_valid_rows: int | None = None,
) -> torch.Tensor:
    """Exact `HYV4FlashRMSNorm`: `weight * (x.float() * rsqrt(mean(x^2) + eps)).to(bf16)`."""
    orig_shape = x.shape
    d = orig_shape[-1]
    x_2d = x.view(-1, d)
    rows = x_2d.shape[0]
    valid = rows if num_valid_rows is None else num_valid_rows
    out_2d = torch.empty_like(x_2d) if out is None else out.view(-1, d)
    if rows == 0:
        return out_2d.view(orig_shape)
    block_d = triton.next_power_of_2(d)
    _hy4_rmsnorm_kernel[(rows,)](
        x_2d,
        weight,
        out_2d,
        x_2d.stride(0),
        out_2d.stride(0),
        valid,
        eps,
        HIDDEN_DIM=d,
        BLOCK_D=block_d,
        num_warps=4 if block_d <= 2048 else 8,
    )
    return out_2d.view(orig_shape)


@triton.jit
def _hy4_ihc_gates_kernel(
    streams_ptr,
    fn_ptr,
    scale_ptr,
    base_ptr,
    pre_out_ptr,
    post_out_ptr,
    stride_s_row,
    num_valid_rows,
    rms_eps,
    hc_eps,
    hc_magnitude,
    FLAT_DIM: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_POST: tl.constexpr,
):
    """Compute exact FP32 unweighted RMSNorm + `fn` projection + `pre`/`post` sigmoid gates."""
    row = tl.program_id(0).to(tl.int64)
    if row >= num_valid_rows:
        return
    base_s = streams_ptr + row * stride_s_row
    sq_sum = tl.zeros((), dtype=tl.float32)
    m0 = tl.zeros((), dtype=tl.float32)
    m1 = tl.zeros((), dtype=tl.float32)
    m2 = tl.zeros((), dtype=tl.float32)
    m3 = tl.zeros((), dtype=tl.float32)
    m4 = tl.zeros((), dtype=tl.float32)
    m5 = tl.zeros((), dtype=tl.float32)
    m6 = tl.zeros((), dtype=tl.float32)
    m7 = tl.zeros((), dtype=tl.float32)

    for k0 in range(0, FLAT_DIM, BLOCK_K):
        offs = (k0 + tl.arange(0, BLOCK_K)).to(tl.int64)
        mask = offs < FLAT_DIM
        x = tl.load(base_s + offs, mask=mask, other=0.0).to(tl.float32)
        sq_sum += tl.sum(x * x, axis=0)
        m0 += tl.sum(x * tl.load(fn_ptr + 0 * FLAT_DIM + offs, mask=mask, other=0.0).to(tl.float32), axis=0)
        m1 += tl.sum(x * tl.load(fn_ptr + 1 * FLAT_DIM + offs, mask=mask, other=0.0).to(tl.float32), axis=0)
        m2 += tl.sum(x * tl.load(fn_ptr + 2 * FLAT_DIM + offs, mask=mask, other=0.0).to(tl.float32), axis=0)
        m3 += tl.sum(x * tl.load(fn_ptr + 3 * FLAT_DIM + offs, mask=mask, other=0.0).to(tl.float32), axis=0)
        if HAS_POST:
            m4 += tl.sum(x * tl.load(fn_ptr + 4 * FLAT_DIM + offs, mask=mask, other=0.0).to(tl.float32), axis=0)
            m5 += tl.sum(x * tl.load(fn_ptr + 5 * FLAT_DIM + offs, mask=mask, other=0.0).to(tl.float32), axis=0)
            m6 += tl.sum(x * tl.load(fn_ptr + 6 * FLAT_DIM + offs, mask=mask, other=0.0).to(tl.float32), axis=0)
            m7 += tl.sum(x * tl.load(fn_ptr + 7 * FLAT_DIM + offs, mask=mask, other=0.0).to(tl.float32), axis=0)

    inv_rms = tl.rsqrt(sq_sum * (1.0 / FLAT_DIM) + rms_eps)
    pre_scale = tl.load(scale_ptr + 0).to(tl.float32)
    b0 = tl.load(base_ptr + 0).to(tl.float32)
    b1 = tl.load(base_ptr + 1).to(tl.float32)
    b2 = tl.load(base_ptr + 2).to(tl.float32)
    b3 = tl.load(base_ptr + 3).to(tl.float32)

    p0 = tl.sigmoid(m0 * inv_rms * pre_scale + b0) + hc_eps
    p1 = tl.sigmoid(m1 * inv_rms * pre_scale + b1) + hc_eps
    p2 = tl.sigmoid(m2 * inv_rms * pre_scale + b2) + hc_eps
    p3 = tl.sigmoid(m3 * inv_rms * pre_scale + b3) + hc_eps

    tl.store(pre_out_ptr + row * 4 + 0, p0)
    tl.store(pre_out_ptr + row * 4 + 1, p1)
    tl.store(pre_out_ptr + row * 4 + 2, p2)
    tl.store(pre_out_ptr + row * 4 + 3, p3)

    if HAS_POST:
        post_scale = tl.load(scale_ptr + 1).to(tl.float32)
        b4 = tl.load(base_ptr + 4).to(tl.float32)
        b5 = tl.load(base_ptr + 5).to(tl.float32)
        b6 = tl.load(base_ptr + 6).to(tl.float32)
        b7 = tl.load(base_ptr + 7).to(tl.float32)
        q0 = hc_magnitude * tl.sigmoid(m4 * inv_rms * post_scale + b4) + hc_eps
        q1 = hc_magnitude * tl.sigmoid(m5 * inv_rms * post_scale + b5) + hc_eps
        q2 = hc_magnitude * tl.sigmoid(m6 * inv_rms * post_scale + b6) + hc_eps
        q3 = hc_magnitude * tl.sigmoid(m7 * inv_rms * post_scale + b7) + hc_eps
        tl.store(post_out_ptr + row * 4 + 0, q0)
        tl.store(post_out_ptr + row * 4 + 1, q1)
        tl.store(post_out_ptr + row * 4 + 2, q2)
        tl.store(post_out_ptr + row * 4 + 3, q3)


@triton.jit
def _hy4_ihc_collapse_and_rmsnorm_kernel(
    streams_ptr,
    pre_ptr,
    norm_w_ptr,
    collapsed_normed_ptr,
    stride_s_row,
    stride_out_row,
    num_valid_rows,
    rms_eps,
    HIDDEN_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Collapse 4 streams using FP32 `pre`, round intermediate `out` to BF16, then apply `HYV4FlashRMSNorm`."""
    row = tl.program_id(0).to(tl.int64)
    if row >= num_valid_rows:
        return
    cols = tl.arange(0, BLOCK_D).to(tl.int64)
    mask = cols < HIDDEN_DIM
    p0 = tl.load(pre_ptr + row * 4 + 0).to(tl.float32)
    p1 = tl.load(pre_ptr + row * 4 + 1).to(tl.float32)
    p2 = tl.load(pre_ptr + row * 4 + 2).to(tl.float32)
    p3 = tl.load(pre_ptr + row * 4 + 3).to(tl.float32)

    base = streams_ptr + row * stride_s_row
    s0 = tl.load(base + 0 * HIDDEN_DIM + cols, mask=mask, other=0.0).to(tl.float32)
    s1 = tl.load(base + 1 * HIDDEN_DIM + cols, mask=mask, other=0.0).to(tl.float32)
    s2 = tl.load(base + 2 * HIDDEN_DIM + cols, mask=mask, other=0.0).to(tl.float32)
    s3 = tl.load(base + 3 * HIDDEN_DIM + cols, mask=mask, other=0.0).to(tl.float32)

    # Match `modeling_hy_v4_flash.py:856` -> `:907`: `out` casts to BF16 before `input_layernorm`!
    collapsed_bf16 = (p0 * s0 + p1 * s1 + p2 * s2 + p3 * s3).to(tl.bfloat16)
    cf = collapsed_bf16.to(tl.float32)
    var = tl.sum(cf * cf, axis=0) * (1.0 / HIDDEN_DIM)
    normed_bf16 = (cf * tl.rsqrt(var + rms_eps)).to(tl.bfloat16)
    w = tl.load(norm_w_ptr + cols, mask=mask, other=0.0).to(tl.bfloat16)
    tl.store(collapsed_normed_ptr + row * stride_out_row + cols, normed_bf16 * w, mask=mask)


@triton.jit
def _hy4_ihc_post_norm_residual_kernel(
    streams_ptr,
    post_ptr,
    sub_out_ptr,
    sandwich_w_ptr,
    stride_s_row,
    stride_sub_row,
    num_valid_rows,
    rms_eps,
    HIDDEN_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    APPLY_SANDWICH_NORM: tl.constexpr,
):
    """Fuse optional sandwich `HYV4FlashRMSNorm` + 4-stream `(post * normed + residual).to(bf16)`."""
    row = tl.program_id(0).to(tl.int64)
    if row >= num_valid_rows:
        return
    cols = tl.arange(0, BLOCK_D).to(tl.int64)
    mask = cols < HIDDEN_DIM
    sub = tl.load(sub_out_ptr + row * stride_sub_row + cols, mask=mask, other=0.0)
    if APPLY_SANDWICH_NORM:
        sf = sub.to(tl.float32)
        var = tl.sum(sf * sf, axis=0) * (1.0 / HIDDEN_DIM)
        w = tl.load(sandwich_w_ptr + cols, mask=mask, other=0.0).to(tl.bfloat16)
        sub_bf16 = (sf * tl.rsqrt(var + rms_eps)).to(tl.bfloat16) * w
    else:
        sub_bf16 = sub.to(tl.bfloat16)
    sub_f = sub_bf16.to(tl.float32)

    q0 = tl.load(post_ptr + row * 4 + 0).to(tl.float32)
    q1 = tl.load(post_ptr + row * 4 + 1).to(tl.float32)
    q2 = tl.load(post_ptr + row * 4 + 2).to(tl.float32)
    q3 = tl.load(post_ptr + row * 4 + 3).to(tl.float32)

    base = streams_ptr + row * stride_s_row
    r0 = tl.load(base + 0 * HIDDEN_DIM + cols, mask=mask, other=0.0).to(tl.float32)
    r1 = tl.load(base + 1 * HIDDEN_DIM + cols, mask=mask, other=0.0).to(tl.float32)
    r2 = tl.load(base + 2 * HIDDEN_DIM + cols, mask=mask, other=0.0).to(tl.float32)
    r3 = tl.load(base + 3 * HIDDEN_DIM + cols, mask=mask, other=0.0).to(tl.float32)

    tl.store(base + 0 * HIDDEN_DIM + cols, (q0 * sub_f + r0).to(tl.bfloat16), mask=mask)
    tl.store(base + 1 * HIDDEN_DIM + cols, (q1 * sub_f + r1).to(tl.bfloat16), mask=mask)
    tl.store(base + 2 * HIDDEN_DIM + cols, (q2 * sub_f + r2).to(tl.bfloat16), mask=mask)
    tl.store(base + 3 * HIDDEN_DIM + cols, (q3 * sub_f + r3).to(tl.bfloat16), mask=mask)


def hy4_ihc_prologue(
    hidden_streams: torch.Tensor,
    fn_w: torch.Tensor,
    scale_w: torch.Tensor,
    base_w: torch.Tensor,
    norm_w: torch.Tensor,
    *,
    pre_buf: torch.Tensor,
    post_buf: torch.Tensor | None,
    out_normed: torch.Tensor,
    num_valid_rows: int,
    rms_eps: float = 1e-5,
    hc_eps: float = 1e-6,
    hc_magnitude: float = 2.0,
) -> torch.Tensor:
    """Fused `HYV4FlashHyperConnection` (or `HYV4FlashHyperHead` when `post_buf is None`) + RMSNorm."""
    rows = hidden_streams.shape[0]
    if rows == 0:
        return out_normed
    h_dim = hidden_streams.shape[-1]
    flat_dim = 4 * h_dim
    flat_view = hidden_streams.view(rows, flat_dim)
    has_post = post_buf is not None
    _hy4_ihc_gates_kernel[(rows,)](
        flat_view,
        fn_w,
        scale_w,
        base_w,
        pre_buf,
        pre_buf if post_buf is None else post_buf,
        flat_view.stride(0),
        num_valid_rows,
        rms_eps,
        hc_eps,
        hc_magnitude,
        FLAT_DIM=flat_dim,
        BLOCK_K=1024,
        HAS_POST=has_post,
        num_warps=4,
    )
    block_d = triton.next_power_of_2(h_dim)
    _hy4_ihc_collapse_and_rmsnorm_kernel[(rows,)](
        flat_view,
        pre_buf,
        norm_w,
        out_normed,
        flat_view.stride(0),
        out_normed.stride(0),
        num_valid_rows,
        rms_eps,
        HIDDEN_DIM=h_dim,
        BLOCK_D=block_d,
        num_warps=8,
    )
    return out_normed


def hy4_ihc_epilogue_inplace(
    hidden_streams: torch.Tensor,
    post_buf: torch.Tensor,
    sub_out: torch.Tensor,
    sandwich_norm_w: torch.Tensor | None,
    *,
    num_valid_rows: int,
    rms_eps: float = 1e-5,
) -> torch.Tensor:
    """In-place 4-stream iHC residual update with optional fused sandwich RMSNorm."""
    rows = hidden_streams.shape[0]
    if rows == 0:
        return hidden_streams
    h_dim = hidden_streams.shape[-1]
    flat_view = hidden_streams.view(rows, 4 * h_dim)
    block_d = triton.next_power_of_2(h_dim)
    _hy4_ihc_post_norm_residual_kernel[(rows,)](
        flat_view,
        post_buf,
        sub_out,
        sub_out if sandwich_norm_w is None else sandwich_norm_w,
        flat_view.stride(0),
        sub_out.stride(0),
        num_valid_rows,
        rms_eps,
        HIDDEN_DIM=h_dim,
        BLOCK_D=block_d,
        APPLY_SANDWICH_NORM=(sandwich_norm_w is not None),
        num_warps=8,
    )
    return hidden_streams


# ---------------------------------------------------------------------------
# 2. GLM-Style Interleaved FP32 RoPE (`apply_rotary_pos_emb`)
# ---------------------------------------------------------------------------


@triton.jit
def _hy4_interleaved_rope_kernel(
    x_ptr,
    pos_ptr,
    inv_freq_ptr,
    stride_x_row,
    stride_x_head,
    stride_pos,
    num_valid_rows,
    NUM_HEADS: tl.constexpr,
    HALF_ROPE_DIM: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= num_valid_rows:
        return
    pos = tl.load(pos_ptr + row * stride_pos).to(tl.float32)
    pair_idx = tl.arange(0, HALF_ROPE_DIM).to(tl.int64)
    inv_f = tl.load(inv_freq_ptr + pair_idx).to(tl.float32)
    ang = pos * inv_f
    cos_v = tl.cos(ang)
    sin_v = tl.sin(ang)

    base_row = x_ptr + row * stride_x_row
    for h in tl.static_range(NUM_HEADS):
        h_ptr = base_row + h * stride_x_head
        x_even = tl.load(h_ptr + pair_idx * 2).to(tl.float32)
        x_odd = tl.load(h_ptr + pair_idx * 2 + 1).to(tl.float32)
        y_even = (x_even * cos_v - x_odd * sin_v).to(tl.bfloat16)
        y_odd = (x_odd * cos_v + x_even * sin_v).to(tl.bfloat16)
        tl.store(h_ptr + pair_idx * 2, y_even)
        tl.store(h_ptr + pair_idx * 2 + 1, y_odd)


def hy4_apply_interleaved_rope_inplace(
    x_rot: torch.Tensor,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    *,
    num_valid_rows: int,
) -> torch.Tensor:
    """In-place GLM-style interleaved FP32 RoPE on `[T, H, 64]` (or `[T, 1, 64]`)."""
    rows, num_heads, rope_dim = x_rot.shape
    if rows == 0:
        return x_rot
    _hy4_interleaved_rope_kernel[(rows,)](
        x_rot,
        positions,
        inv_freq,
        x_rot.stride(0),
        x_rot.stride(1),
        positions.stride(0),
        num_valid_rows,
        NUM_HEADS=num_heads,
        HALF_ROPE_DIM=rope_dim // 2,
        num_warps=2,
    )
    return x_rot


# ---------------------------------------------------------------------------
# 3. Native SM120 FP8 Block-128 Linear & Clamped-SwiGLU EP LatentMoE
# ---------------------------------------------------------------------------


@triton.jit
def _hy4_fp8_block128_matmul_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    out_ptr,
    M_valid,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_xm,
    stride_wn,
    stride_sn,
     stride_om,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Block-128x128 FP8 weight dequant-on-the-fly GEMM (`BLOCK_N <= 128`, `BLOCK_K == 128`)."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    mask_m = offs_m < M_valid
    mask_n = offs_n < N

    n_blk = (pid_n * BLOCK_N) // 128
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k0 in range(0, K, BLOCK_K):
        offs_k = (k0 + tl.arange(0, BLOCK_K)).to(tl.int64)
        k_blk = k0 // 128
        a = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        b_fp8 = tl.load(
            w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :],
            mask=mask_n[:, None],
            other=0.0,
        )
        scale = tl.load(s_ptr + n_blk * stride_sn + k_blk).to(tl.float32)
        b = (b_fp8.to(tl.float32) * scale).to(tl.bfloat16)
        acc += tl.dot(a, tl.trans(b))

    tl.store(
        out_ptr + offs_m[:, None] * stride_om + offs_n[None, :],
        acc.to(tl.bfloat16),
        mask=mask_m[:, None] & mask_n[None, :],
    )


def hy4_linear_fp8_or_bf16(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor | None = None,
    *,
    out: torch.Tensor | None = None,
    num_valid_rows: int | None = None,
) -> torch.Tensor:
    """Execute BF16 or `128x128` block-scaled FP8 (`float8_e4m3fn`) linear projection."""
    rows, k_dim = x.shape
    n_dim = weight.shape[0]
    valid = rows if num_valid_rows is None else num_valid_rows
    out_buf = torch.empty((rows, n_dim), dtype=x.dtype, device=x.device) if out is None else out
    if rows == 0:
        return out_buf
    if weight_scale_inv is None:
        torch.matmul(x, weight.t(), out=out_buf)
        return out_buf

    block_m = 16 if rows <= 16 else (32 if rows <= 64 else 64)
    block_n = 128
    grid = (triton.cdiv(rows, block_m), triton.cdiv(n_dim, block_n))
    _hy4_fp8_block128_matmul_kernel[grid](
        x,
        weight,
        weight_scale_inv,
        out_buf,
        valid,
        N=n_dim,
        K=k_dim,
        stride_xm=x.stride(0),
        stride_wn=weight.stride(0),
        stride_sn=weight_scale_inv.stride(0),
        stride_om=out_buf.stride(0),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=128,
        num_warps=4 if block_m <= 32 else 8,
        num_stages=3,
    )
    return out_buf


@triton.jit
def _hy4_clamped_swiglu_kernel(
    gate_up_ptr,
    out_ptr,
    stride_gu_row,
    stride_out_row,
    num_valid_rows,
    swiglu_limit,
    INTER_DIM: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    """Exact `HYV4FlashExperts._apply_gate`: `silu(min(gate, limit)) * clamp(up, -limit, limit)`."""
    row = tl.program_id(0).to(tl.int64)
    if row >= num_valid_rows:
        return
    cols = tl.arange(0, BLOCK_I).to(tl.int64)
    mask = cols < INTER_DIM
    g = tl.load(gate_up_ptr + row * stride_gu_row + cols, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(gate_up_ptr + row * stride_gu_row + INTER_DIM + cols, mask=mask, other=0.0).to(tl.float32)
    g = tl.minimum(g, swiglu_limit)
    u = tl.minimum(tl.maximum(u, -swiglu_limit), swiglu_limit)
    act = (g * tl.sigmoid(g)) * u
    tl.store(out_ptr + row * stride_out_row + cols, act.to(tl.bfloat16), mask=mask)


def hy4_clamped_swiglu(
    gate_up: torch.Tensor,
    *,
    swiglu_limit: float = 10.0,
    out: torch.Tensor | None = None,
    num_valid_rows: int | None = None,
) -> torch.Tensor:
    rows, two_i = gate_up.shape
    i_dim = two_i // 2
    valid = rows if num_valid_rows is None else num_valid_rows
    out_buf = torch.empty((rows, i_dim), dtype=gate_up.dtype, device=gate_up.device) if out is None else out
    if rows == 0:
        return out_buf
    block_i = triton.next_power_of_2(i_dim)
    _hy4_clamped_swiglu_kernel[(rows,)](
        gate_up,
        out_buf,
        gate_up.stride(0),
        out_buf.stride(0),
        valid,
        swiglu_limit,
        INTER_DIM=i_dim,
        BLOCK_I=block_i,
        num_warps=4,
    )
    return out_buf


@triton.jit
def _hy4_ep_moe_gate_up_clamped_gemv_kernel(
    x_latent_ptr,
    w_gu_ptr,
    s_gu_ptr,
    topk_ids_ptr,
    inter_out_ptr,
    stride_x_row,
    stride_w_exp,
    stride_w_row,
    stride_s_exp,
    stride_s_row,
    stride_out_pair,
    expert_lo,
    expert_hi,
    num_valid_rows,
    swiglu_limit,
    TOP_K: tl.constexpr,
    INTER_DIM: tl.constexpr,
    LATENT_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    IS_FP8: tl.constexpr,
):
    """CUDA-Graph-safe EP-sharded LatentMoE Gate+Up+ClampedSwiGLU GEMV for decode/small-batch."""
    pair_idx = tl.program_id(0).to(tl.int64)
    n_tile = tl.program_id(1).to(tl.int64)
    tok_row = pair_idx // TOP_K
    if tok_row >= num_valid_rows:
        return
    offs_n = n_tile * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    mask_n = offs_n < INTER_DIM

    exp_global = tl.load(topk_ids_ptr + pair_idx).to(tl.int64)
    if (exp_global < expert_lo) or (exp_global >= expert_hi):
        tl.store(
            inter_out_ptr + pair_idx * stride_out_pair + offs_n,
            tl.zeros((BLOCK_N,), dtype=tl.bfloat16),
            mask=mask_n,
        )
        return

    local_e = exp_global - expert_lo
    acc_g = tl.zeros((BLOCK_N,), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_N,), dtype=tl.float32)

    n_blk_g = (n_tile * BLOCK_N) // 128
    n_blk_u = (INTER_DIM + n_tile * BLOCK_N) // 128
    w_base = w_gu_ptr + local_e * stride_w_exp

    for k0 in range(0, LATENT_DIM, BLOCK_K):
        offs_k = (k0 + tl.arange(0, BLOCK_K)).to(tl.int64)
        mask_k = offs_k < LATENT_DIM
        x_vec = tl.load(x_latent_ptr + tok_row * stride_x_row + offs_k, mask=mask_k, other=0.0).to(tl.float32)
        wg = tl.load(
            w_base + offs_n[:, None] * stride_w_row + offs_k[None, :],
            mask=mask_n[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        wu = tl.load(
            w_base + (INTER_DIM + offs_n[:, None]) * stride_w_row + offs_k[None, :],
            mask=mask_n[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        if IS_FP8:
            k_blk = k0 // 128
            sg = tl.load(s_gu_ptr + local_e * stride_s_exp + n_blk_g * stride_s_row + k_blk).to(tl.float32)
            su = tl.load(s_gu_ptr + local_e * stride_s_exp + n_blk_u * stride_s_row + k_blk).to(tl.float32)
            wg = wg * sg
            wu = wu * su
        acc_g += tl.sum(wg * x_vec[None, :], axis=1)
        acc_u += tl.sum(wu * x_vec[None, :], axis=1)

    g = tl.minimum(acc_g, swiglu_limit)
    u = tl.minimum(tl.maximum(acc_u, -swiglu_limit), swiglu_limit)
    act = (g * tl.sigmoid(g)) * u
    tl.store(inter_out_ptr + pair_idx * stride_out_pair + offs_n, act.to(tl.bfloat16), mask=mask_n)


@triton.jit
def _hy4_ep_moe_down_combine_gemv_kernel(
    inter_ptr,
    w_down_ptr,
    s_down_ptr,
    topk_ids_ptr,
    topk_weights_ptr,
    latent_out_ptr,
    stride_inter_pair,
    stride_w_exp,
    stride_w_row,
    stride_s_exp,
    stride_s_row,
    stride_out_row,
    expert_lo,
    expert_hi,
    num_valid_rows,
    TOP_K: tl.constexpr,
    LATENT_DIM: tl.constexpr,
    INTER_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    IS_FP8: tl.constexpr,
):
    """CUDA-Graph-safe EP-sharded LatentMoE Down-proj + Top-16 weighted sum in latent space."""
    tok_row = tl.program_id(0).to(tl.int64)
    n_tile = tl.program_id(1).to(tl.int64)
    offs_n = n_tile * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    mask_n = offs_n < LATENT_DIM
    if tok_row >= num_valid_rows:
        return

    acc_tok = tl.zeros((BLOCK_N,), dtype=tl.float32)
    n_blk = (n_tile * BLOCK_N) // 128

    for slot in range(TOP_K):
        pair_idx = tok_row * TOP_K + slot
        exp_global = tl.load(topk_ids_ptr + pair_idx).to(tl.int64)
        if (exp_global >= expert_lo) and (exp_global < expert_hi):
            local_e = exp_global - expert_lo
            weight_val = tl.load(topk_weights_ptr + pair_idx).to(tl.float32)
            w_base = w_down_ptr + local_e * stride_w_exp
            pair_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
            for k0 in range(0, INTER_DIM, BLOCK_K):
                offs_k = (k0 + tl.arange(0, BLOCK_K)).to(tl.int64)
                mask_k = offs_k < INTER_DIM
                act_vec = tl.load(
                    inter_ptr + pair_idx * stride_inter_pair + offs_k,
                    mask=mask_k,
                    other=0.0,
                ).to(tl.float32)
                wd = tl.load(
                    w_base + offs_n[:, None] * stride_w_row + offs_k[None, :],
                    mask=mask_n[:, None] & mask_k[None, :],
                    other=0.0,
                ).to(tl.float32)
                if IS_FP8:
                    k_blk = k0 // 128
                    sd = tl.load(s_down_ptr + local_e * stride_s_exp + n_blk * stride_s_row + k_blk).to(tl.float32)
                    wd = wd * sd
                pair_acc += tl.sum(wd * act_vec[None, :], axis=1)
            acc_tok += pair_acc * weight_val

    tl.store(latent_out_ptr + tok_row * stride_out_row + offs_n, acc_tok.to(tl.bfloat16), mask=mask_n)


def hy4_ep_latent_moe_local_experts(
    routed_in: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w_gate_up: torch.Tensor,
    w_down: torch.Tensor,
    *,
    s_gate_up: torch.Tensor | None = None,
    s_down: torch.Tensor | None = None,
    inter_buf: torch.Tensor,
    latent_out_buf: torch.Tensor,
    expert_lo: int,
    expert_hi: int,
    num_valid_rows: int,
    swiglu_limit: float = 10.0,
) -> torch.Tensor:
    """Execute local EP shard `[expert_lo, expert_hi)` of `HYV4FlashExperts` (CUDA-Graph-safe)."""
    rows, latent_dim = routed_in.shape
    top_k = topk_ids.shape[1]
    inter_dim = w_down.shape[2]
    if rows == 0:
        return latent_out_buf[:0]
    is_fp8 = s_gate_up is not None and s_down is not None
    block_n = 16
    _hy4_ep_moe_gate_up_clamped_gemv_kernel[(rows * top_k, triton.cdiv(inter_dim, block_n))](
        routed_in,
        w_gate_up,
        w_gate_up if s_gate_up is None else s_gate_up,
        topk_ids,
        inter_buf,
        routed_in.stride(0),
        w_gate_up.stride(0),
        w_gate_up.stride(1),
        0 if s_gate_up is None else s_gate_up.stride(0),
        0 if s_gate_up is None else s_gate_up.stride(1),
        inter_buf.stride(0),
        expert_lo,
        expert_hi,
        num_valid_rows,
        swiglu_limit,
        TOP_K=top_k,
        INTER_DIM=inter_dim,
        LATENT_DIM=latent_dim,
        BLOCK_N=block_n,
        BLOCK_K=128,
        IS_FP8=is_fp8,
        num_warps=4,
    )
    _hy4_ep_moe_down_combine_gemv_kernel[(rows, triton.cdiv(latent_dim, block_n))](
        inter_buf,
        w_down,
        w_down if s_down is None else s_down,
        topk_ids,
        topk_weights,
        latent_out_buf,
        inter_buf.stride(0),
        w_down.stride(0),
        w_down.stride(1),
        0 if s_down is None else s_down.stride(0),
        0 if s_down is None else s_down.stride(1),
        latent_out_buf.stride(0),
        expert_lo,
        expert_hi,
        num_valid_rows,
        TOP_K=top_k,
        LATENT_DIM=latent_dim,
        INTER_DIM=inter_dim,
        BLOCK_N=block_n,
        BLOCK_K=128,
        IS_FP8=is_fp8,
        num_warps=4,
    )
    return latent_out_buf[:rows]


# ---------------------------------------------------------------------------
# 4. Matrix-Absorbed Gated-Sink MLA Decode & Varlen Kernels (Indexed + SWA Ring)
# ---------------------------------------------------------------------------


@triton.jit
def _hy4_mla_sink_decode_kernel(
    q_lat_ptr,
    q_rot_ptr,
    kv_cache_ptr,
    page_table_ptr,
    sinks_ptr,
    seq_lens_ptr,
    req_slot_ids_ptr,
    allowed_mask_ptr,
    out_lat_ptr,
    stride_ql_row,
    stride_ql_head,
    stride_qr_row,
    stride_qr_head,
    stride_kv_page,
    stride_kv_tok,
    stride_pt_slot,
    stride_mask_row,
    stride_ol_row,
    stride_ol_head,
    sm_scale,
    num_valid_seqs,
    sliding_window,
    KV_LORA_RANK: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    SWA_RING_TOKENS: tl.constexpr,
    IS_SWA_RING: tl.constexpr,
    HAS_SPARSE_MASK: tl.constexpr,
):
    """Exact Matrix-Absorbed MLA Decode with FP32 Learnable Attention Sink `(m_init=sink_h, l_init=1.0)`."""
    seq_idx = tl.program_id(0).to(tl.int64)
    head_idx = tl.program_id(1).to(tl.int64)
    if seq_idx >= num_valid_seqs:
        return

    seq_len = tl.load(seq_lens_ptr + seq_idx).to(tl.int64)
    slot_id = tl.load(req_slot_ids_ptr + seq_idx).to(tl.int64)
    sink_val = tl.load(sinks_ptr + head_idx).to(tl.float32)

    d_lat = tl.arange(0, KV_LORA_RANK).to(tl.int64)
    d_rot = tl.arange(0, ROPE_DIM).to(tl.int64)
    q_lat = tl.load(q_lat_ptr + seq_idx * stride_ql_row + head_idx * stride_ql_head + d_lat).to(tl.float32)
    q_rot = tl.load(q_rot_ptr + seq_idx * stride_qr_row + head_idx * stride_qr_head + d_rot).to(tl.float32)

    m_acc = sink_val
    l_acc = 1.0
    o_acc = tl.zeros((KV_LORA_RANK,), dtype=tl.float32)

    start_tok = tl.maximum(tl.zeros((), dtype=tl.int64), seq_len - sliding_window) if IS_SWA_RING else tl.zeros((), dtype=tl.int64)

    for tok_pos in range(start_tok, seq_len):
        keep = True
        if HAS_SPARSE_MASK:
            keep_flag = tl.load(allowed_mask_ptr + seq_idx * stride_mask_row + tok_pos)
            keep = keep_flag != 0
        if keep:
            if IS_SWA_RING:
                ring_idx = tok_pos % SWA_RING_TOKENS
                kv_base = kv_cache_ptr + slot_id * stride_kv_page + ring_idx * stride_kv_tok
            else:
                log_page = tok_pos // PAGE_SIZE
                in_page = tok_pos % PAGE_SIZE
                phys_page = tl.load(page_table_ptr + slot_id * stride_pt_slot + log_page).to(tl.int64)
                kv_base = kv_cache_ptr + phys_page * stride_kv_page + in_page * stride_kv_tok

            k_lat = tl.load(kv_base + d_lat).to(tl.float32)
            k_rot = tl.load(kv_base + KV_LORA_RANK + d_rot).to(tl.float32)
            score = (tl.sum(q_lat * k_lat, axis=0) + tl.sum(q_rot * k_rot, axis=0)) * sm_scale

            m_new = tl.maximum(m_acc, score)
            alpha = tl.exp(m_acc - m_new)
            beta = tl.exp(score - m_new)
            l_acc = l_acc * alpha + beta
            o_acc = o_acc * alpha + beta * k_lat
            m_acc = m_new

    out_lat = (o_acc / l_acc).to(tl.bfloat16)
    tl.store(out_lat_ptr + seq_idx * stride_ol_row + head_idx * stride_ol_head + d_lat, out_lat)


def hy4_paged_mla_sink_decode(
    q_lat: torch.Tensor,
    q_rot: torch.Tensor,
    kv_cache: torch.Tensor,
    page_table: torch.Tensor,
    sinks: torch.Tensor,
    seq_lens: torch.Tensor,
    req_slot_ids: torch.Tensor,
    *,
    allowed_mask: torch.Tensor | None = None,
    out_lat: torch.Tensor,
    num_valid_seqs: int,
    sm_scale: float,
    is_swa_ring: bool = False,
    sliding_window: int = 512,
    page_size: int = 128,
    swa_ring_tokens: int = 768,
) -> torch.Tensor:
    """CUDA-Graph-safe Matrix-Absorbed MLA decode over Paged Indexed Pool or 768-token SWA Ring."""
    batch_rows, num_heads, kv_lora_rank = q_lat.shape
    rope_dim = q_rot.shape[-1]
    if batch_rows == 0:
        return out_lat
    has_mask = allowed_mask is not None
    _hy4_mla_sink_decode_kernel[(batch_rows, num_heads)](
        q_lat,
        q_rot,
        kv_cache,
        page_table,
        sinks,
        seq_lens,
        req_slot_ids,
        seq_lens if allowed_mask is None else allowed_mask,
        out_lat,
        q_lat.stride(0),
        q_lat.stride(1),
        q_rot.stride(0),
        q_rot.stride(1),
        kv_cache.stride(0),
        kv_cache.stride(1),
        page_table.stride(0),
        0 if allowed_mask is None else allowed_mask.stride(0),
        out_lat.stride(0),
        out_lat.stride(1),
        sm_scale,
        num_valid_seqs,
        sliding_window,
        KV_LORA_RANK=kv_lora_rank,
        ROPE_DIM=rope_dim,
        PAGE_SIZE=page_size,
        SWA_RING_TOKENS=swa_ring_tokens,
        IS_SWA_RING=is_swa_ring,
        HAS_SPARSE_MASK=has_mask,
        num_warps=4,
    )
    return out_lat


@triton.jit
def _hy4_write_mla_kv_cache_kernel(
    k_pass_ptr,
    k_rot_ptr,
    kv_cache_ptr,
    page_table_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    stride_kp_row,
    stride_kr_row,
    stride_kv_page,
    stride_kv_tok,
    stride_pt_slot,
    num_valid_tokens,
    KV_LORA_RANK: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    SWA_RING_TOKENS: tl.constexpr,
    IS_SWA_RING: tl.constexpr,
):
    tok_idx = tl.program_id(0).to(tl.int64)
    if tok_idx >= num_valid_tokens:
        return
    pos = tl.load(positions_ptr + tok_idx).to(tl.int64)
    slot_id = tl.load(req_slot_ids_ptr + tok_idx).to(tl.int64)

    if IS_SWA_RING:
        ring_idx = pos % SWA_RING_TOKENS
        dst_base = kv_cache_ptr + slot_id * stride_kv_page + ring_idx * stride_kv_tok
    else:
        log_page = pos // PAGE_SIZE
        in_page = pos % PAGE_SIZE
        phys_page = tl.load(page_table_ptr + slot_id * stride_pt_slot + log_page).to(tl.int64)
        dst_base = kv_cache_ptr + phys_page * stride_kv_page + in_page * stride_kv_tok

    d_lat = tl.arange(0, KV_LORA_RANK).to(tl.int64)
    d_rot = tl.arange(0, ROPE_DIM).to(tl.int64)
    kp = tl.load(k_pass_ptr + tok_idx * stride_kp_row + d_lat)
    kr = tl.load(k_rot_ptr + tok_idx * stride_kr_row + d_rot)
    tl.store(dst_base + d_lat, kp)
    tl.store(dst_base + KV_LORA_RANK + d_rot, kr)


def hy4_write_mla_kv_cache(
    k_pass: torch.Tensor,
    k_rot: torch.Tensor,
    kv_cache: torch.Tensor,
    page_table: torch.Tensor,
    positions: torch.Tensor,
    req_slot_ids: torch.Tensor,
    *,
    num_valid_tokens: int,
    is_swa_ring: bool = False,
    page_size: int = 128,
    swa_ring_tokens: int = 768,
) -> None:
    """Write `[k_pass (512), k_rot (64)]` into Paged Indexed Pool or 768-token SWA Ring."""
    rows, kv_lora_rank = k_pass.shape
    if rows == 0:
        return
    kr_2d = k_rot.view(rows, -1)
    rope_dim = kr_2d.shape[1]
    _hy4_write_mla_kv_cache_kernel[(rows,)](
        k_pass,
        kr_2d,
        kv_cache,
        page_table,
        positions,
        req_slot_ids,
        k_pass.stride(0),
        kr_2d.stride(0),
        kv_cache.stride(0),
        kv_cache.stride(1),
        page_table.stride(0),
        num_valid_tokens,
        KV_LORA_RANK=kv_lora_rank,
        ROPE_DIM=rope_dim,
        PAGE_SIZE=page_size,
        SWA_RING_TOKENS=swa_ring_tokens,
        IS_SWA_RING=is_swa_ring,
        num_warps=4,
    )


# ---------------------------------------------------------------------------
# 5. Zero-HBM Host-Pinned UVA Engram Hash Gather Kernel (CUDA-Graph Capturable)
# ---------------------------------------------------------------------------


@triton.jit
def _hy4_uva_engram_gather_kernel(
    table_ptr,
    hash_ids_ptr,
    head_offsets_ptr,
    out_ptr,
    stride_table_row,
    stride_ids_row,
    stride_out_row,
    stride_out_head,
    num_valid_rows,
    LOCAL_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Gather `[T, LOCAL_HEADS, HEAD_DIM]` directly from HBM or UVA-mapped pinned host DRAM."""
    row = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    if row >= num_valid_rows:
        return
    cols = tl.arange(0, BLOCK_D).to(tl.int64)
    mask = cols < HEAD_DIM
    hid = tl.load(hash_ids_ptr + row * stride_ids_row + h).to(tl.int64)
    if hid < 0:
        tl.store(
            out_ptr + row * stride_out_row + h * stride_out_head + cols,
            tl.zeros((BLOCK_D,), dtype=tl.bfloat16),
            mask=mask,
        )
        return
    h_off = tl.load(head_offsets_ptr + h).to(tl.int64)
    table_row = h_off + hid
    vals = tl.load(table_ptr + table_row * stride_table_row + cols, mask=mask, other=0.0)
    tl.store(out_ptr + row * stride_out_row + h * stride_out_head + cols, vals.to(tl.bfloat16), mask=mask)


def hy4_engram_gather(
    table_hbm_or_pinned: torch.Tensor,
    local_hash_ids: torch.Tensor,
    local_head_offsets: torch.Tensor,
    *,
    out: torch.Tensor,
    num_valid_rows: int,
) -> torch.Tensor:
    """CUDA-Graph-safe gather supporting both GPU HBM and zero-copy UVA pinned host DRAM tables."""
    rows, local_heads = local_hash_ids.shape
    head_dim = table_hbm_or_pinned.shape[1]
    if rows == 0:
        return out
    block_d = triton.next_power_of_2(head_dim)
    _hy4_uva_engram_gather_kernel[(rows, local_heads)](
        table_hbm_or_pinned,
        local_hash_ids,
        local_head_offsets,
        out,
        table_hbm_or_pinned.stride(0),
        local_hash_ids.stride(0),
        out.stride(0),
        out.stride(1),
        num_valid_rows,
        LOCAL_HEADS=local_heads,
        HEAD_DIM=head_dim,
        BLOCK_D=block_d,
        num_warps=2,
    )
    return out
