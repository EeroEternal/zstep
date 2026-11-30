# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""SAIL / PPU-ZW810E Triton & PyTorch kernels for Qwen3.8-Flash-Next (`qwen4_exp`).

Covers:
- Zero-centered RMSNorm & grouped zero-centered RMSNorm (`1.0 + weight`)
- Gated Residual (Hyper-Connections) pre-mix and post-injection
- Gated DeltaNet (`linear_attention`, 2 K-heads / 6 V-heads per TP=8 rank,
  head_dim=128, conv_k=4, sigmoid output gate)
- Per-Layer Embedding (PLE) dilated depthwise conv1d (`k=4, dilation=3, state_len=9`)
- Qwen Sparse Attention (QSA): partial RoPE (rotary_dim=64), paged GQA (3 Q / 1 KV
  per TP=8 rank, head_dim=256), sigmoid output gate, and block-4 top-512 QSA indexer
- BF16 512-expert Top-10 MoE + sigmoid-gated shared expert (`inter_local=80` at TP=8)
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

_INV_SQRT_128 = 1.0 / math.sqrt(128.0)
_INV_SQRT_256 = 1.0 / math.sqrt(256.0)
_INV_SQRT_2560 = 1.0 / math.sqrt(2560.0)


# ---------------------------------------------------------------------------
# 1. Zero-centered RMSNorm (`(x * rsqrt(mean(x^2) + eps)) * (1.0 + w)`)
# ---------------------------------------------------------------------------


@triton.jit
def _qwen4_group_rmsnorm_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    eps,
    N_GROUPS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < GROUP_SIZE
    row_off = row * (N_GROUPS * GROUP_SIZE) + g * GROUP_SIZE + offs
    w_off = g * GROUP_SIZE + offs

    x = tl.load(x_ptr + row_off, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + w_off, mask=mask, other=0.0).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / GROUP_SIZE) + eps)
    y = x * inv_rms * (1.0 + w)
    tl.store(out_ptr + row_off, y.to(tl.bfloat16), mask=mask)


def group_zero_centered_rmsnorm(
    x: torch.Tensor,
    w: torch.Tensor,
    *,
    group_size: int,
    eps: float = 1e-6,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    rows, total_d = x.shape
    n_groups = total_d // group_size
    if out is None:
        out = torch.empty_like(x)
    block_d = triton.next_power_of_2(group_size)
    _qwen4_group_rmsnorm_kernel[(rows, n_groups)](
        x,
        w,
        out,
        eps,
        N_GROUPS=n_groups,
        GROUP_SIZE=group_size,
        BLOCK_D=block_d,
        num_warps=4 if block_d <= 2048 else 8,
    )
    return out


# ---------------------------------------------------------------------------
# 2. Gated Residual (Hyper-Connections, hc_count=4, hidden_size=2560)
# ---------------------------------------------------------------------------


@triton.jit
def _gated_residual_mix_mean_kernel(
    mix_raw_ptr,
    normed_ptr,
    mixed_out_ptr,
    HC_COUNT: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    h_blk = tl.program_id(1).to(tl.int64)
    offs = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs < HIDDEN
    base = row * (HC_COUNT * HIDDEN)
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    for s in tl.static_range(0, HC_COUNT):
        m = tl.load(mix_raw_ptr + base + s * HIDDEN + offs, mask=mask, other=0.0).to(tl.float32)
        n = tl.load(normed_ptr + base + s * HIDDEN + offs, mask=mask, other=0.0).to(tl.float32)
        acc += tl.sigmoid(m) * n
    acc = acc * (1.0 / HC_COUNT)
    tl.store(mixed_out_ptr + row * HIDDEN + offs, acc.to(tl.bfloat16), mask=mask)


def gated_residual_mix_mean(
    mix_raw: torch.Tensor,
    normed: torch.Tensor,
    *,
    hc_count: int = 4,
    hidden: int = 2560,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    rows = mix_raw.shape[0]
    if out is None:
        out = torch.empty((rows, hidden), dtype=mix_raw.dtype, device=mix_raw.device)
    block_h = 256
    _gated_residual_mix_mean_kernel[(rows, triton.cdiv(hidden, block_h))](
        mix_raw,
        normed,
        out,
        HC_COUNT=hc_count,
        HIDDEN=hidden,
        BLOCK_H=block_h,
        num_warps=4,
    )
    return out


@triton.jit
def _gated_residual_inject_kernel(
    hyper_in_ptr,
    sub_out_ptr,
    inj_w_ptr,
    hyper_out_ptr,
    HC_COUNT: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    h_blk = tl.program_id(1).to(tl.int64)
    offs = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs < HIDDEN
    sub = tl.load(sub_out_ptr + row * HIDDEN + offs, mask=mask, other=0.0).to(tl.float32)
    base_hyper = row * (HC_COUNT * HIDDEN)
    for s in tl.static_range(0, HC_COUNT):
        w = tl.load(inj_w_ptr + row * HC_COUNT + s).to(tl.float32)
        h_in = tl.load(hyper_in_ptr + base_hyper + s * HIDDEN + offs, mask=mask, other=0.0).to(
            tl.float32
        )
        tl.store(
            hyper_out_ptr + base_hyper + s * HIDDEN + offs,
            (h_in + sub * w).to(tl.bfloat16),
            mask=mask,
        )


def gated_residual_inject(
    hyper_in: torch.Tensor,
    sub_out: torch.Tensor,
    inj_weights: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    rows, hidden = sub_out.shape
    hc_count = inj_weights.shape[1]
    if out is None:
        out = hyper_in
    block_h = 256
    _gated_residual_inject_kernel[(rows, triton.cdiv(hidden, block_h))](
        hyper_in,
        sub_out,
        inj_weights,
        out,
        HC_COUNT=hc_count,
        HIDDEN=hidden,
        BLOCK_H=block_h,
        num_warps=4,
    )
    return out


# ---------------------------------------------------------------------------
# 3. Gated DeltaNet (`linear_attention`, 2 K-heads / 6 V-heads per TP=8 rank)
#    qkv_conv: [T, 1280] = Q(256) | K(256) | V(768)
#    qkvzba:   [T, 2060] = QKV(1280) | Z(768) | B(6) | A(6)
# ---------------------------------------------------------------------------


@triton.jit
def _qwen4_causal_conv1d_decode_kernel(
    qkvzba_ptr,
    conv_state_ptr,
    conv_w_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    qkv_out_ptr,
    stride_in_row,
    stride_state_slot,
    num_active_rows,
    CONV_DIM: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    c_blk = tl.program_id(1).to(tl.int64)
    c = c_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = c < CONV_DIM

    if row >= num_active_rows:
        tl.store(qkv_out_ptr + row * CONV_DIM + c, tl.zeros([BLOCK_C], dtype=tl.bfloat16), mask=mask)
        return

    slot = tl.load(req_slot_ids_ptr + row).to(tl.int64)
    pos = tl.load(positions_ptr + row).to(tl.int32)
    x = tl.load(qkvzba_ptr + row * stride_in_row + c, mask=mask, other=0.0).to(tl.float32)

    state_base = conv_state_ptr + slot * stride_state_slot + c * 3
    if pos == 0:
        s0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s2 = tl.zeros([BLOCK_C], dtype=tl.float32)
    else:
        s0 = tl.load(state_base + 0, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(state_base + 1, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(state_base + 2, mask=mask, other=0.0).to(tl.float32)

    tl.store(state_base + 0, s1.to(tl.bfloat16), mask=mask)
    tl.store(state_base + 1, s2.to(tl.bfloat16), mask=mask)
    tl.store(state_base + 2, x.to(tl.bfloat16), mask=mask)

    w0 = tl.load(conv_w_ptr + c * 4 + 0, mask=mask, other=0.0).to(tl.float32)
    w1 = tl.load(conv_w_ptr + c * 4 + 1, mask=mask, other=0.0).to(tl.float32)
    w2 = tl.load(conv_w_ptr + c * 4 + 2, mask=mask, other=0.0).to(tl.float32)
    w3 = tl.load(conv_w_ptr + c * 4 + 3, mask=mask, other=0.0).to(tl.float32)

    acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x
    y = acc * tl.sigmoid(acc)
    tl.store(qkv_out_ptr + row * CONV_DIM + c, y.to(tl.bfloat16), mask=mask)


@triton.jit
def _qwen4_causal_conv1d_prefill_varlen_kernel(
    qkvzba_ptr,
    conv_state_ptr,
    conv_w_ptr,
    query_start_loc_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    qkv_out_ptr,
    stride_in_row,
    stride_state_slot,
    CONV_DIM: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    seq_idx = tl.program_id(0).to(tl.int64)
    c_blk = tl.program_id(1).to(tl.int64)
    c = c_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = c < CONV_DIM

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    if q_start >= q_end:
        return

    slot = tl.load(req_slot_ids_ptr + q_start).to(tl.int64)
    start_pos = tl.load(positions_ptr + q_start).to(tl.int32)
    state_base = conv_state_ptr + slot * stride_state_slot + c * 3

    if start_pos == 0:
        s0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s2 = tl.zeros([BLOCK_C], dtype=tl.float32)
    else:
        s0 = tl.load(state_base + 0, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(state_base + 1, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(state_base + 2, mask=mask, other=0.0).to(tl.float32)

    w0 = tl.load(conv_w_ptr + c * 4 + 0, mask=mask, other=0.0).to(tl.float32)
    w1 = tl.load(conv_w_ptr + c * 4 + 1, mask=mask, other=0.0).to(tl.float32)
    w2 = tl.load(conv_w_ptr + c * 4 + 2, mask=mask, other=0.0).to(tl.float32)
    w3 = tl.load(conv_w_ptr + c * 4 + 3, mask=mask, other=0.0).to(tl.float32)

    for row in range(q_start, q_end):
        x = tl.load(qkvzba_ptr + row * stride_in_row + c, mask=mask, other=0.0).to(tl.float32)
        acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x
        y = acc * tl.sigmoid(acc)
        tl.store(qkv_out_ptr + row * CONV_DIM + c, y.to(tl.bfloat16), mask=mask)
        s0 = s1
        s1 = s2
        s2 = x

    tl.store(state_base + 0, s0.to(tl.bfloat16), mask=mask)
    tl.store(state_base + 1, s1.to(tl.bfloat16), mask=mask)
    tl.store(state_base + 2, s2.to(tl.bfloat16), mask=mask)


@triton.jit
def _qwen4_gated_delta_decode_kernel(
    qkv_conv_ptr,
    qkvzba_ptr,
    a_log_ptr,
    dt_bias_ptr,
    ssm_state_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    attn_out_ptr,
    stride_qkvzba_row,
    stride_ssm_slot,
    stride_ssm_head,
    num_active_rows,
    BLOCK_V: tl.constexpr,
):
    # qkv_conv row (1280): [0:256] Q (2 heads*128), [256:512] K (2 heads*128), [512:1280] V (6 heads*128)
    # qkvzba row (2060):   [1280:2048] Z (6*128), [2048:2054] B (6), [2054:2060] A (6)
    row = tl.program_id(0).to(tl.int64)
    hv_tile = tl.program_id(1).to(tl.int64)
    v_head = hv_tile // (128 // BLOCK_V)
    v_blk = hv_tile % (128 // BLOCK_V)
    k_head = v_head // 3

    offs_k = tl.arange(0, 128)
    offs_v = v_blk * BLOCK_V + tl.arange(0, BLOCK_V)

    if row >= num_active_rows:
        tl.store(attn_out_ptr + row * 768 + v_head * 128 + offs_v, tl.zeros([BLOCK_V], dtype=tl.bfloat16))
        return

    slot = tl.load(req_slot_ids_ptr + row).to(tl.int64)
    pos = tl.load(positions_ptr + row).to(tl.int32)

    q = tl.load(qkv_conv_ptr + row * 1280 + k_head * 128 + offs_k).to(tl.float32)
    k = tl.load(qkv_conv_ptr + row * 1280 + 256 + k_head * 128 + offs_k).to(tl.float32)
    v = tl.load(qkv_conv_ptr + row * 1280 + 512 + v_head * 128 + offs_v).to(tl.float32)

    q = q * tl.rsqrt(tl.sum(q * q, axis=0) + 1.0e-6) * 0.08838834764831845
    k = k * tl.rsqrt(tl.sum(k * k, axis=0) + 1.0e-6)

    b_raw = tl.load(qkvzba_ptr + row * stride_qkvzba_row + 2048 + v_head).to(tl.float32)
    a_raw = tl.load(qkvzba_ptr + row * stride_qkvzba_row + 2054 + v_head).to(tl.float32)
    a_log = tl.load(a_log_ptr + v_head).to(tl.float32)
    dt_bias = tl.load(dt_bias_ptr + v_head).to(tl.float32)

    beta = tl.sigmoid(b_raw)
    sp_in = a_raw + dt_bias
    softplus = tl.where(sp_in > 20.0, sp_in, tl.log(1.0 + tl.exp(sp_in)))
    decay = tl.exp(-tl.exp(a_log) * softplus)

    ssm_ptrs = (
        ssm_state_ptr
        + slot * stride_ssm_slot
        + v_head * stride_ssm_head
        + offs_v[None, :] * 128
        + offs_k[:, None]
    )
    if pos == 0:
        state = tl.zeros([128, BLOCK_V], dtype=tl.float32)
    else:
        state = tl.load(ssm_ptrs)

    state = state * decay
    kv_mem = tl.sum(state * k[:, None], axis=0)
    delta = (v - kv_mem) * beta
    state = state + k[:, None] * delta[None, :]
    out_v = tl.sum(state * q[:, None], axis=0)

    tl.store(ssm_ptrs, state)
    tl.store(attn_out_ptr + row * 768 + v_head * 128 + offs_v, out_v.to(tl.bfloat16))


@triton.jit
def _qwen4_gated_delta_prefill_varlen_kernel(
    qkv_conv_ptr,
    qkvzba_ptr,
    a_log_ptr,
    dt_bias_ptr,
    ssm_state_ptr,
    query_start_loc_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    attn_out_ptr,
    stride_qkvzba_row,
    stride_ssm_slot,
    stride_ssm_head,
    BLOCK_V: tl.constexpr,
):
    seq_idx = tl.program_id(0).to(tl.int64)
    hv_tile = tl.program_id(1).to(tl.int64)
    v_head = hv_tile // (128 // BLOCK_V)
    v_blk = hv_tile % (128 // BLOCK_V)
    k_head = v_head // 3

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    if q_start >= q_end:
        return

    slot = tl.load(req_slot_ids_ptr + q_start).to(tl.int64)
    start_pos = tl.load(positions_ptr + q_start).to(tl.int32)
    offs_k = tl.arange(0, 128)
    offs_v = v_blk * BLOCK_V + tl.arange(0, BLOCK_V)

    ssm_ptrs = (
        ssm_state_ptr
        + slot * stride_ssm_slot
        + v_head * stride_ssm_head
        + offs_v[None, :] * 128
        + offs_k[:, None]
    )
    if start_pos == 0:
        state = tl.zeros([128, BLOCK_V], dtype=tl.float32)
    else:
        state = tl.load(ssm_ptrs)

    neg_a = -tl.exp(tl.load(a_log_ptr + v_head).to(tl.float32))
    dt_bias = tl.load(dt_bias_ptr + v_head).to(tl.float32)

    for row in range(q_start, q_end):
        q = tl.load(qkv_conv_ptr + row * 1280 + k_head * 128 + offs_k).to(tl.float32)
        k = tl.load(qkv_conv_ptr + row * 1280 + 256 + k_head * 128 + offs_k).to(tl.float32)
        v = tl.load(qkv_conv_ptr + row * 1280 + 512 + v_head * 128 + offs_v).to(tl.float32)

        q = q * tl.rsqrt(tl.sum(q * q, axis=0) + 1.0e-6) * 0.08838834764831845
        k = k * tl.rsqrt(tl.sum(k * k, axis=0) + 1.0e-6)

        b_raw = tl.load(qkvzba_ptr + row * stride_qkvzba_row + 2048 + v_head).to(tl.float32)
        a_raw = tl.load(qkvzba_ptr + row * stride_qkvzba_row + 2054 + v_head).to(tl.float32)
        beta = tl.sigmoid(b_raw)
        sp_in = a_raw + dt_bias
        softplus = tl.where(sp_in > 20.0, sp_in, tl.log(1.0 + tl.exp(sp_in)))
        decay = tl.exp(neg_a * softplus)

        state = state * decay
        kv_mem = tl.sum(state * k[:, None], axis=0)
        delta = (v - kv_mem) * beta
        state = state + k[:, None] * delta[None, :]
        out_v = tl.sum(state * q[:, None], axis=0)
        tl.store(attn_out_ptr + row * 768 + v_head * 128 + offs_v, out_v.to(tl.bfloat16))

    tl.store(ssm_ptrs, state)


@triton.jit
def _qwen4_rmsnorm_gated_sigmoid_kernel(
    x_ptr,
    qkvzba_ptr,
    w_ptr,
    out_ptr,
    stride_qkvzba_row,
    eps,
    num_active_rows,
):
    row = tl.program_id(0).to(tl.int64)
    v_head = tl.program_id(1).to(tl.int64)
    d = tl.arange(0, 128)

    if row >= num_active_rows:
        tl.store(out_ptr + row * 768 + v_head * 128 + d, tl.zeros([128], dtype=tl.bfloat16))
        return

    x = tl.load(x_ptr + row * 768 + v_head * 128 + d).to(tl.float32)
    z = tl.load(qkvzba_ptr + row * stride_qkvzba_row + 1280 + v_head * 128 + d).to(tl.float32)
    w = tl.load(w_ptr + d).to(tl.float32)

    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / 128.0) + eps)
    # Exact match to Qwen4ExpTextRMSNormGated(activation="sigmoid"):
    # hidden = self.weight * (x * inv_rms).to(bf16) * sigmoid(z.float())
    normed = (x * inv_rms).to(tl.bfloat16).to(tl.float32) * w
    gate = tl.sigmoid(z)
    tl.store(out_ptr + row * 768 + v_head * 128 + d, (normed * gate).to(tl.bfloat16))


def qwen4_linear_attn_decode(
    qkvzba: torch.Tensor,
    conv_state: torch.Tensor,
    conv_w: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_state: torch.Tensor,
    gated_norm_w: torch.Tensor,
    positions: torch.Tensor,
    req_slot_ids: torch.Tensor,
    *,
    num_active_rows: int,
    qkv_conv_buf: torch.Tensor,
    attn_raw_buf: torch.Tensor,
    attn_normed_buf: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    rows = qkvzba.shape[0]
    _qwen4_causal_conv1d_decode_kernel[(rows, 10)](
        qkvzba,
        conv_state,
        conv_w,
        positions,
        req_slot_ids,
        qkv_conv_buf,
        qkvzba.stride(0),
        conv_state.stride(0),
        num_active_rows,
        CONV_DIM=1280,
        BLOCK_C=128,
        num_warps=4,
    )
    _qwen4_gated_delta_decode_kernel[(rows, 6 * 4)](
        qkv_conv_buf,
        qkvzba,
        a_log,
        dt_bias,
        ssm_state,
        positions,
        req_slot_ids,
        attn_raw_buf,
        qkvzba.stride(0),
        ssm_state.stride(0),
        ssm_state.stride(1),
        num_active_rows,
        BLOCK_V=32,
        num_warps=4,
    )
    _qwen4_rmsnorm_gated_sigmoid_kernel[(rows, 6)](
        attn_raw_buf,
        qkvzba,
        gated_norm_w,
        attn_normed_buf,
        qkvzba.stride(0),
        eps,
        num_active_rows,
        num_warps=4,
    )
    return attn_normed_buf[:rows]


def qwen4_linear_attn_prefill_varlen(
    qkvzba: torch.Tensor,
    conv_state: torch.Tensor,
    conv_w: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_state: torch.Tensor,
    gated_norm_w: torch.Tensor,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    req_slot_ids: torch.Tensor,
    *,
    num_seqs: int,
    qkv_conv_buf: torch.Tensor,
    attn_raw_buf: torch.Tensor,
    attn_normed_buf: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    rows = qkvzba.shape[0]
    _qwen4_causal_conv1d_prefill_varlen_kernel[(num_seqs, 10)](
        qkvzba,
        conv_state,
        conv_w,
        query_start_loc,
        positions,
        req_slot_ids,
        qkv_conv_buf,
        qkvzba.stride(0),
        conv_state.stride(0),
        CONV_DIM=1280,
        BLOCK_C=128,
        num_warps=4,
    )
    _qwen4_gated_delta_prefill_varlen_kernel[(num_seqs, 6 * 4)](
        qkv_conv_buf,
        qkvzba,
        a_log,
        dt_bias,
        ssm_state,
        query_start_loc,
        positions,
        req_slot_ids,
        attn_raw_buf,
        qkvzba.stride(0),
        ssm_state.stride(0),
        ssm_state.stride(1),
        BLOCK_V=32,
        num_warps=4,
    )
    _qwen4_rmsnorm_gated_sigmoid_kernel[(rows, 6)](
        attn_raw_buf,
        qkvzba,
        gated_norm_w,
        attn_normed_buf,
        qkvzba.stride(0),
        eps,
        rows,
        num_warps=4,
    )
    return attn_normed_buf[:rows]


# ---------------------------------------------------------------------------
# 4. PLE Dilated Depthwise Conv1d (`kernel=4, dilation=3, state_len=9, C=10240`)
# ---------------------------------------------------------------------------


@triton.jit
def _qwen4_ple_dilated_conv_decode_kernel(
    x_norm_ptr,
    res_ptr,
    conv_state_ptr,
    conv_w_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    out_ptr,
    stride_state_slot,
    num_active_rows,
    CHANNELS: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    c_blk = tl.program_id(1).to(tl.int64)
    c = c_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = c < CHANNELS
    if row >= num_active_rows:
        return

    slot = tl.load(req_slot_ids_ptr + row).to(tl.int64)
    pos = tl.load(positions_ptr + row).to(tl.int32)
    x = tl.load(x_norm_ptr + row * CHANNELS + c, mask=mask, other=0.0).to(tl.float32)
    res = tl.load(res_ptr + row * CHANNELS + c, mask=mask, other=0.0).to(tl.float32)

    st = conv_state_ptr + slot * stride_state_slot + c * 9
    if pos == 0:
        s0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s3 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s4 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s5 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s6 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s7 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s8 = tl.zeros([BLOCK_C], dtype=tl.float32)
    else:
        s0 = tl.load(st + 0, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(st + 1, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(st + 2, mask=mask, other=0.0).to(tl.float32)
        s3 = tl.load(st + 3, mask=mask, other=0.0).to(tl.float32)
        s4 = tl.load(st + 4, mask=mask, other=0.0).to(tl.float32)
        s5 = tl.load(st + 5, mask=mask, other=0.0).to(tl.float32)
        s6 = tl.load(st + 6, mask=mask, other=0.0).to(tl.float32)
        s7 = tl.load(st + 7, mask=mask, other=0.0).to(tl.float32)
        s8 = tl.load(st + 8, mask=mask, other=0.0).to(tl.float32)

    w0 = tl.load(conv_w_ptr + c * 4 + 0, mask=mask, other=0.0).to(tl.float32)
    w1 = tl.load(conv_w_ptr + c * 4 + 1, mask=mask, other=0.0).to(tl.float32)
    w2 = tl.load(conv_w_ptr + c * 4 + 2, mask=mask, other=0.0).to(tl.float32)
    w3 = tl.load(conv_w_ptr + c * 4 + 3, mask=mask, other=0.0).to(tl.float32)

    # Taps at t-9 (s0), t-6 (s3), t-3 (s6), t (x)
    acc = w0 * s0 + w1 * s3 + w2 * s6 + w3 * x
    y = res + acc * tl.sigmoid(acc)
    tl.store(out_ptr + row * CHANNELS + c, y.to(tl.bfloat16), mask=mask)

    tl.store(st + 0, s1.to(tl.bfloat16), mask=mask)
    tl.store(st + 1, s2.to(tl.bfloat16), mask=mask)
    tl.store(st + 2, s3.to(tl.bfloat16), mask=mask)
    tl.store(st + 3, s4.to(tl.bfloat16), mask=mask)
    tl.store(st + 4, s5.to(tl.bfloat16), mask=mask)
    tl.store(st + 5, s6.to(tl.bfloat16), mask=mask)
    tl.store(st + 6, s7.to(tl.bfloat16), mask=mask)
    tl.store(st + 7, s8.to(tl.bfloat16), mask=mask)
    tl.store(st + 8, x.to(tl.bfloat16), mask=mask)


@triton.jit
def _qwen4_ple_dilated_conv_prefill_kernel(
    x_norm_ptr,
    res_ptr,
    conv_state_ptr,
    conv_w_ptr,
    query_start_loc_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    out_ptr,
    stride_state_slot,
    CHANNELS: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    seq_idx = tl.program_id(0).to(tl.int64)
    c_blk = tl.program_id(1).to(tl.int64)
    c = c_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = c < CHANNELS

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    if q_start >= q_end:
        return

    slot = tl.load(req_slot_ids_ptr + q_start).to(tl.int64)
    start_pos = tl.load(positions_ptr + q_start).to(tl.int32)
    st = conv_state_ptr + slot * stride_state_slot + c * 9

    if start_pos == 0:
        s0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s3 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s4 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s5 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s6 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s7 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s8 = tl.zeros([BLOCK_C], dtype=tl.float32)
    else:
        s0 = tl.load(st + 0, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(st + 1, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(st + 2, mask=mask, other=0.0).to(tl.float32)
        s3 = tl.load(st + 3, mask=mask, other=0.0).to(tl.float32)
        s4 = tl.load(st + 4, mask=mask, other=0.0).to(tl.float32)
        s5 = tl.load(st + 5, mask=mask, other=0.0).to(tl.float32)
        s6 = tl.load(st + 6, mask=mask, other=0.0).to(tl.float32)
        s7 = tl.load(st + 7, mask=mask, other=0.0).to(tl.float32)
        s8 = tl.load(st + 8, mask=mask, other=0.0).to(tl.float32)

    w0 = tl.load(conv_w_ptr + c * 4 + 0, mask=mask, other=0.0).to(tl.float32)
    w1 = tl.load(conv_w_ptr + c * 4 + 1, mask=mask, other=0.0).to(tl.float32)
    w2 = tl.load(conv_w_ptr + c * 4 + 2, mask=mask, other=0.0).to(tl.float32)
    w3 = tl.load(conv_w_ptr + c * 4 + 3, mask=mask, other=0.0).to(tl.float32)

    for row in range(q_start, q_end):
        x = tl.load(x_norm_ptr + row * CHANNELS + c, mask=mask, other=0.0).to(tl.float32)
        res = tl.load(res_ptr + row * CHANNELS + c, mask=mask, other=0.0).to(tl.float32)
        acc = w0 * s0 + w1 * s3 + w2 * s6 + w3 * x
        y = res + acc * tl.sigmoid(acc)
        tl.store(out_ptr + row * CHANNELS + c, y.to(tl.bfloat16), mask=mask)
        s0 = s1
        s1 = s2
        s2 = s3
        s3 = s4
        s4 = s5
        s5 = s6
        s6 = s7
        s7 = s8
        s8 = x

    tl.store(st + 0, s0.to(tl.bfloat16), mask=mask)
    tl.store(st + 1, s1.to(tl.bfloat16), mask=mask)
    tl.store(st + 2, s2.to(tl.bfloat16), mask=mask)
    tl.store(st + 3, s3.to(tl.bfloat16), mask=mask)
    tl.store(st + 4, s4.to(tl.bfloat16), mask=mask)
    tl.store(st + 5, s5.to(tl.bfloat16), mask=mask)
    tl.store(st + 6, s6.to(tl.bfloat16), mask=mask)
    tl.store(st + 7, s7.to(tl.bfloat16), mask=mask)
    tl.store(st + 8, s8.to(tl.bfloat16), mask=mask)


def qwen4_ple_dilated_conv(
    x_norm: torch.Tensor,
    res: torch.Tensor,
    conv_state: torch.Tensor,
    conv_w: torch.Tensor,
    positions: torch.Tensor,
    req_slot_ids: torch.Tensor,
    *,
    is_decode: bool,
    num_active_rows: int,
    query_start_loc: torch.Tensor | None = None,
    num_seqs: int = 0,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    rows, channels = x_norm.shape
    if out is None:
        out = torch.empty_like(x_norm)
    block_c = 128
    n_blks = triton.cdiv(channels, block_c)
    if is_decode:
        _qwen4_ple_dilated_conv_decode_kernel[(rows, n_blks)](
            x_norm,
            res,
            conv_state,
            conv_w,
            positions,
            req_slot_ids,
            out,
            conv_state.stride(0),
            num_active_rows,
            CHANNELS=channels,
            BLOCK_C=block_c,
            num_warps=4,
        )
    else:
        assert query_start_loc is not None
        _qwen4_ple_dilated_conv_prefill_kernel[(num_seqs, n_blks)](
            x_norm,
            res,
            conv_state,
            conv_w,
            query_start_loc,
            positions,
            req_slot_ids,
            out,
            conv_state.stride(0),
            CHANNELS=channels,
            BLOCK_C=block_c,
            num_warps=4,
        )
    return out


# ---------------------------------------------------------------------------
# 5. QSA Full Attention (3 Q heads / 1 KV head per TP=8 rank, head_dim=256,
#    rotary_dim=64, paged KV block_size=16, sigmoid gate)
# ---------------------------------------------------------------------------


@triton.jit
def _qwen4_attn_prologue_kernel(
    qkv_ptr,
    q_norm_w_ptr,
    k_norm_w_ptr,
    cos_ptr,
    sin_ptr,
    positions_ptr,
    slot_mapping_ptr,
    q_out_ptr,
    gate_out_ptr,
    k_cache_ptr,
    v_cache_ptr,
    stride_qkv_row,
    stride_kv_page,
    stride_kv_tok,
    eps,
    num_active_rows,
    N_Q_HEADS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    # qkv row (2048): [0:1536] Q+gate (3 heads * 512), [1536:1792] K (256), [1792:2048] V (256)
    row = tl.program_id(0).to(tl.int64)
    item = tl.program_id(1).to(tl.int64)
    if row >= num_active_rows:
        return

    pos = tl.load(positions_ptr + row).to(tl.int64)
    d = tl.arange(0, 256)
    half_d = tl.arange(0, 32)

    if item < N_Q_HEADS:
        base = qkv_ptr + row * stride_qkv_row + item * 512
        q = tl.load(base + d).to(tl.float32)
        g = tl.load(base + 256 + d)
        qw = tl.load(q_norm_w_ptr + d).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(q * q, axis=0) * (1.0 / 256.0) + eps)
        q = q * inv_rms * (1.0 + qw)

        out_base = q_out_ptr + row * (N_Q_HEADS * 256) + item * 256
        tl.store(out_base + d, q.to(tl.bfloat16))
        tl.store(gate_out_ptr + row * (N_Q_HEADS * 256) + item * 256 + d, g)

        # Apply partial RoPE (rotary_dim=64, rotate_half on [0:32], [32:64])
        q0 = tl.load(out_base + half_d).to(tl.float32)
        q1 = tl.load(out_base + 32 + half_d).to(tl.float32)
        c0 = tl.load(cos_ptr + pos * 64 + half_d).to(tl.float32)
        s0 = tl.load(sin_ptr + pos * 64 + half_d).to(tl.float32)
        c1 = tl.load(cos_ptr + pos * 64 + 32 + half_d).to(tl.float32)
        s1 = tl.load(sin_ptr + pos * 64 + 32 + half_d).to(tl.float32)
        tl.store(out_base + half_d, (q0 * c0 - q1 * s0).to(tl.bfloat16))
        tl.store(out_base + 32 + half_d, (q1 * c1 + q0 * s1).to(tl.bfloat16))
    else:
        kv_slot = tl.load(slot_mapping_ptr + row).to(tl.int64)
        if kv_slot < 0:
            return
        page_id = kv_slot // PAGE_SIZE
        page_off = kv_slot % PAGE_SIZE
        k_base = qkv_ptr + row * stride_qkv_row + N_Q_HEADS * 512
        v_base = k_base + 256

        k = tl.load(k_base + d).to(tl.float32)
        kw = tl.load(k_norm_w_ptr + d).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(k * k, axis=0) * (1.0 / 256.0) + eps)
        k = k * inv_rms * (1.0 + kw)

        k_dst = k_cache_ptr + page_id * stride_kv_page + page_off * stride_kv_tok
        v_dst = v_cache_ptr + page_id * stride_kv_page + page_off * stride_kv_tok
        tl.store(k_dst + d, k.to(tl.bfloat16))
        tl.store(v_dst + d, tl.load(v_base + d))

        k0 = tl.load(k_dst + half_d).to(tl.float32)
        k1 = tl.load(k_dst + 32 + half_d).to(tl.float32)
        c0 = tl.load(cos_ptr + pos * 64 + half_d).to(tl.float32)
        s0 = tl.load(sin_ptr + pos * 64 + half_d).to(tl.float32)
        c1 = tl.load(cos_ptr + pos * 64 + 32 + half_d).to(tl.float32)
        s1 = tl.load(sin_ptr + pos * 64 + 32 + half_d).to(tl.float32)
        tl.store(k_dst + half_d, (k0 * c0 - k1 * s0).to(tl.bfloat16))
        tl.store(k_dst + 32 + half_d, (k1 * c1 + k0 * s1).to(tl.bfloat16))


def qwen4_attn_prologue(
    qkv: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *,
    num_active_rows: int,
    q_out: torch.Tensor,
    gate_out: torch.Tensor,
    page_size: int = 16,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = qkv.shape[0]
    _qwen4_attn_prologue_kernel[(rows, 4)](
        qkv,
        q_norm_w,
        k_norm_w,
        cos,
        sin,
        positions,
        slot_mapping,
        q_out,
        gate_out,
        k_cache,
        v_cache,
        qkv.stride(0),
        k_cache.stride(0),
        k_cache.stride(1),
        eps,
        num_active_rows,
        N_Q_HEADS=3,
        PAGE_SIZE=page_size,
        num_warps=4,
    )
    return q_out[:rows], gate_out[:rows]


@triton.jit
def _qwen4_paged_gqa_decode_splitk_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    block_table_ptr,
    seq_lens_ptr,
    partial_out_ptr,
    partial_lse_ptr,
    stride_bt_row,
    stride_kv_page,
    stride_kv_tok,
    num_active_rows,
    N_Q_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    split_id = tl.program_id(2).to(tl.int64)
    d = tl.arange(0, 256)
    p_offs = tl.arange(0, PAGE_SIZE)

    lse_slot = (row * N_Q_HEADS + head) * NUM_SPLITS + split_id
    out_base = partial_out_ptr + lse_slot * 256

    if row >= num_active_rows:
        tl.store(partial_lse_ptr + lse_slot, -1.0e30)
        tl.store(out_base + d, tl.zeros([256], dtype=tl.float32))
        return

    seq_len = tl.load(seq_lens_ptr + row).to(tl.int64)
    num_pages = (seq_len + PAGE_SIZE - 1) // PAGE_SIZE
    pages_per_split = (num_pages + NUM_SPLITS - 1) // NUM_SPLITS
    p_start = split_id * pages_per_split
    p_end = tl.minimum(num_pages, p_start + pages_per_split)
    if p_start >= p_end:
        tl.store(partial_lse_ptr + lse_slot, -1.0e30)
        tl.store(out_base + d, tl.zeros([256], dtype=tl.float32))
        return

    q = tl.load(q_ptr + (row * N_Q_HEADS + head) * 256 + d).to(tl.float32) * 0.0625
    m_i = -1.0e30
    l_i = 0.0
    acc = tl.zeros([256], dtype=tl.float32)

    for p_idx in range(p_start, p_end):
        phys_page = tl.load(block_table_ptr + row * stride_bt_row + p_idx).to(tl.int64)
        tok_pos = p_idx * PAGE_SIZE + p_offs
        valid = tok_pos < seq_len
        k_ptrs = (
            k_cache_ptr
            + phys_page * stride_kv_page
            + p_offs[:, None] * stride_kv_tok
            + d[None, :]
        )
        v_ptrs = (
            v_cache_ptr
            + phys_page * stride_kv_page
            + p_offs[:, None] * stride_kv_tok
            + d[None, :]
        )
        k = tl.load(k_ptrs, mask=valid[:, None], other=0.0).to(tl.float32)
        v = tl.load(v_ptrs, mask=valid[:, None], other=0.0).to(tl.float32)
        scores = tl.sum(k * q[None, :], axis=1)
        scores = tl.where(valid, scores, -1.0e30)
        m_ij = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(valid, tl.exp(scores - m_new), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    tl.store(out_base + d, acc * inv_l)
    tl.store(partial_lse_ptr + lse_slot, tl.where(l_i > 0.0, m_i + tl.log(l_i), -1.0e30))


@triton.jit
def _qwen4_paged_gqa_decode_reduce_gated_kernel(
    partial_out_ptr,
    partial_lse_ptr,
    gate_ptr,
    out_ptr,
    num_active_rows,
    N_Q_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    d = tl.arange(0, 256)
    out_base = out_ptr + (row * N_Q_HEADS + head) * 256
    if row >= num_active_rows:
        tl.store(out_base + d, tl.zeros([256], dtype=tl.bfloat16))
        return

    s_offs = tl.arange(0, NUM_SPLITS)
    lse_base = (row * N_Q_HEADS + head) * NUM_SPLITS
    lses = tl.load(partial_lse_ptr + lse_base + s_offs)
    m = tl.max(lses, axis=0)
    w = tl.where(lses > -1.0e20, tl.exp(lses - m), 0.0)
    w_sum = tl.sum(w, axis=0)
    w_norm = tl.where(w_sum > 0.0, w / w_sum, 0.0)

    acc = tl.zeros([256], dtype=tl.float32)
    for s in tl.static_range(0, NUM_SPLITS):
        lse_s = tl.load(partial_lse_ptr + lse_base + s)
        ws = tl.where(lse_s > -1.0e20, tl.exp(lse_s - m) / tl.maximum(w_sum, 1.0e-30), 0.0)
        p_out = tl.load(partial_out_ptr + (lse_base + s) * 256 + d)
        acc += ws * p_out
    _ = w_norm

    g = tl.load(gate_ptr + (row * N_Q_HEADS + head) * 256 + d).to(tl.float32)
    tl.store(out_base + d, (acc * tl.sigmoid(g)).to(tl.bfloat16))


def qwen4_paged_gqa_decode_gated(
    q: torch.Tensor,
    gate: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    num_active_rows: int,
    partial_out_buf: torch.Tensor,
    partial_lse_buf: torch.Tensor,
    out_buf: torch.Tensor,
    num_splits: int = 8,
    page_size: int = 16,
) -> torch.Tensor:
    rows = q.shape[0]
    _qwen4_paged_gqa_decode_splitk_kernel[(rows, 3, num_splits)](
        q,
        k_cache,
        v_cache,
        block_table,
        seq_lens,
        partial_out_buf,
        partial_lse_buf,
        block_table.stride(0),
        k_cache.stride(0),
        k_cache.stride(1),
        num_active_rows,
        N_Q_HEADS=3,
        NUM_SPLITS=num_splits,
        PAGE_SIZE=page_size,
        num_warps=4,
    )
    _qwen4_paged_gqa_decode_reduce_gated_kernel[(rows, 3)](
        partial_out_buf,
        partial_lse_buf,
        gate,
        out_buf,
        num_active_rows,
        N_Q_HEADS=3,
        NUM_SPLITS=num_splits,
        num_warps=4,
    )
    return out_buf[:rows]


@triton.jit
def _qwen4_paged_gqa_prefill_varlen_gated_kernel(
    q_ptr,
    gate_ptr,
    k_cache_ptr,
    v_cache_ptr,
    block_table_ptr,
    query_start_loc_ptr,
    positions_ptr,
    out_ptr,
    stride_bt_row,
    stride_kv_page,
    stride_kv_tok,
    N_Q_HEADS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    # Find seq_idx via binary/linear scan? We pass row_seq_ids directly via query_start_loc_ptr!
    seq_idx = tl.load(query_start_loc_ptr + row).to(tl.int64)
    pos = tl.load(positions_ptr + row).to(tl.int64)
    kv_len = pos + 1
    num_pages = (kv_len + PAGE_SIZE - 1) // PAGE_SIZE

    d = tl.arange(0, 256)
    p_offs = tl.arange(0, PAGE_SIZE)
    q = tl.load(q_ptr + (row * N_Q_HEADS + head) * 256 + d).to(tl.float32) * 0.0625
    m_i = -1.0e30
    l_i = 0.0
    acc = tl.zeros([256], dtype=tl.float32)

    for p_idx in range(0, num_pages):
        phys_page = tl.load(block_table_ptr + seq_idx * stride_bt_row + p_idx).to(tl.int64)
        tok_pos = p_idx * PAGE_SIZE + p_offs
        valid = tok_pos < kv_len
        k_ptrs = (
            k_cache_ptr
            + phys_page * stride_kv_page
            + p_offs[:, None] * stride_kv_tok
            + d[None, :]
        )
        v_ptrs = (
            v_cache_ptr
            + phys_page * stride_kv_page
            + p_offs[:, None] * stride_kv_tok
            + d[None, :]
        )
        k = tl.load(k_ptrs, mask=valid[:, None], other=0.0).to(tl.float32)
        v = tl.load(v_ptrs, mask=valid[:, None], other=0.0).to(tl.float32)
        scores = tl.sum(k * q[None, :], axis=1)
        scores = tl.where(valid, scores, -1.0e30)
        m_ij = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(valid, tl.exp(scores - m_new), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    g = tl.load(gate_ptr + (row * N_Q_HEADS + head) * 256 + d).to(tl.float32)
    out = (acc * inv_l) * tl.sigmoid(g)
    tl.store(out_ptr + (row * N_Q_HEADS + head) * 256 + d, out.to(tl.bfloat16))


def qwen4_paged_gqa_prefill_varlen_gated(
    q: torch.Tensor,
    gate: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    row_seq_ids: torch.Tensor,
    positions: torch.Tensor,
    *,
    out_buf: torch.Tensor,
    page_size: int = 16,
) -> torch.Tensor:
    rows = q.shape[0]
    _qwen4_paged_gqa_prefill_varlen_gated_kernel[(rows, 3)](
        q,
        gate,
        k_cache,
        v_cache,
        block_table,
        row_seq_ids,
        positions,
        out_buf,
        block_table.stride(0),
        k_cache.stride(0),
        k_cache.stride(1),
        N_Q_HEADS=3,
        PAGE_SIZE=page_size,
        num_warps=4,
    )
    return out_buf[:rows]


# ---------------------------------------------------------------------------
# 6. BF16 512-Expert Top-10 MoE (`inter_local = 80` per TP=8 rank, hidden=2560)
#    - Decode (rows <= 16): BLOCK_N=8, BLOCK_K=256 fused GEMV
#    - Batched / Prefill (rows > 16): 100% GPU Triton Grouped Tensor-Core GEMM
# ---------------------------------------------------------------------------


def max_qwen4_moe_tiles(rows: int, top_k: int = 10, num_experts: int = 512, block_m: int = 16) -> int:
    pairs = rows * top_k
    return min(pairs, (pairs // block_m) + num_experts)


@triton.jit
def _qwen4_moe_gate_up_silu_gemv_kernel(
    x_ptr,
    w_gu_ptr,
    topk_ids_ptr,
    mid_ptr,
    stride_w_e,
    stride_w_n,
    TOP_K: tl.constexpr,
    INTER_LOCAL: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Grid: (rows * TOP_K, INTER_LOCAL // BLOCK_N)
    pair = tl.program_id(0).to(tl.int64)
    n_blk = tl.program_id(1).to(tl.int64)
    row = pair // TOP_K
    e_id = tl.load(topk_ids_ptr + pair).to(tl.int64)

    n_offs = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    acc_g = tl.zeros([BLOCK_N], dtype=tl.float32)
    acc_u = tl.zeros([BLOCK_N], dtype=tl.float32)
    x_base = x_ptr + row * HIDDEN
    w_base = w_gu_ptr + e_id * stride_w_e

    for k0 in range(0, HIDDEN, BLOCK_K):
        k_offs = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(x_base + k_offs).to(tl.float32)
        wg = tl.load(w_base + n_offs[:, None] * stride_w_n + k_offs[None, :]).to(tl.float32)
        wu = tl.load(w_base + (INTER_LOCAL + n_offs[:, None]) * stride_w_n + k_offs[None, :]).to(
            tl.float32
        )
        acc_g += tl.sum(wg * x[None, :], axis=1)
        acc_u += tl.sum(wu * x[None, :], axis=1)

    val = (acc_g * tl.sigmoid(acc_g)) * acc_u
    tl.store(mid_ptr + pair * INTER_LOCAL + n_offs, val.to(tl.bfloat16))


@triton.jit
def _qwen4_moe_down_combine_gemv_kernel(
    mid_ptr,
    w_down_ptr,
    topk_ids_ptr,
    topk_w_ptr,
    shared_out_ptr,
    out_ptr,
    stride_w_e,
    stride_w_h,
    TOP_K: tl.constexpr,
    INTER_LOCAL: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    h_blk = tl.program_id(1).to(tl.int64)
    h_offs = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < HIDDEN
    i_offs = tl.arange(0, BLOCK_I)
    i_mask = i_offs < INTER_LOCAL

    acc = tl.load(shared_out_ptr + row * HIDDEN + h_offs, mask=h_mask, other=0.0).to(tl.float32)
    for k_idx in range(0, TOP_K):
        pair = row * TOP_K + k_idx
        e_id = tl.load(topk_ids_ptr + pair).to(tl.int64)
        rw = tl.load(topk_w_ptr + pair).to(tl.float32)
        mid = tl.load(mid_ptr + pair * INTER_LOCAL + i_offs, mask=i_mask, other=0.0).to(tl.float32)
        w = tl.load(
            w_down_ptr + e_id * stride_w_e + h_offs[:, None] * stride_w_h + i_offs[None, :],
            mask=h_mask[:, None] & i_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += rw * tl.sum(w * mid[None, :], axis=1)

    tl.store(out_ptr + row * HIDDEN + h_offs, acc.to(tl.bfloat16), mask=h_mask)


@triton.jit
def _qwen4_moe_count_kernel(
    topk_ids_ptr,
    counts_ptr,
    num_pairs,
    BLOCK_P: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_P + tl.arange(0, BLOCK_P)
    mask = offs < num_pairs
    e = tl.load(topk_ids_ptr + offs, mask=mask, other=0)
    tl.atomic_add(counts_ptr + e, 1, mask=mask)


@triton.jit
def _qwen4_moe_prefix_tiles_kernel(
    counts_ptr,
    tile_beg_ptr,
    tile_cnt_ptr,
    cursor_ptr,
    num_valid_tiles_ptr,
    NUM_EXPERTS: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    e = tl.arange(0, NUM_EXPERTS)
    c = tl.load(counts_ptr + e)
    tiles = (c + BLOCK_M - 1) // BLOCK_M
    tile_end = tl.cumsum(tiles, axis=0)
    tile_beg = tile_end - tiles
    tl.store(tile_beg_ptr + e, tile_beg)
    tl.store(tile_cnt_ptr + e, tiles)
    tl.store(cursor_ptr + e, tl.zeros([NUM_EXPERTS], dtype=tl.int32))
    tl.store(num_valid_tiles_ptr, tl.sum(tiles, axis=0))


@triton.jit
def _qwen4_moe_fill_tiles_kernel(
    tile_beg_ptr,
    tile_cnt_ptr,
    sorted_pair_ids_ptr,
    expert_ids_per_tile_ptr,
    BLOCK_M: tl.constexpr,
):
    e = tl.program_id(0).to(tl.int64)
    tb = tl.load(tile_beg_ptr + e).to(tl.int64)
    nt = tl.load(tile_cnt_ptr + e).to(tl.int64)
    offs_m = tl.arange(0, BLOCK_M)
    neg_ones = tl.full([BLOCK_M], -1, dtype=tl.int32)
    for t in range(0, nt):
        tid = tb + t
        tl.store(expert_ids_per_tile_ptr + tid, e.to(tl.int32))
        tl.store(sorted_pair_ids_ptr + tid * BLOCK_M + offs_m, neg_ones)


@triton.jit
def _qwen4_moe_scatter_pairs_kernel(
    topk_ids_ptr,
    tile_beg_ptr,
    cursor_ptr,
    sorted_pair_ids_ptr,
    num_pairs,
    BLOCK_M: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_P + tl.arange(0, BLOCK_P)
    mask = offs < num_pairs
    e = tl.load(topk_ids_ptr + offs, mask=mask, other=0).to(tl.int64)
    pos = tl.atomic_add(cursor_ptr + e, 1, mask=mask).to(tl.int64)
    tb = tl.load(tile_beg_ptr + e, mask=mask, other=0).to(tl.int64)
    slot = tb * BLOCK_M + pos
    tl.store(sorted_pair_ids_ptr + slot, offs.to(tl.int32), mask=mask)


@triton.jit
def _qwen4_moe_grouped_gate_up_silu_kernel(
    x_ptr,
    w_gu_ptr,
    sorted_pair_ids_ptr,
    expert_ids_per_tile_ptr,
    num_valid_tiles_ptr,
    moe_inter_ptr,
    stride_x_row,
    stride_we,
    stride_wn,
    TOP_K: tl.constexpr,
    INTER_LOCAL: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    tile_id = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1).to(tl.int64)

    num_valid = tl.load(num_valid_tiles_ptr).to(tl.int64)
    if tile_id >= num_valid:
        return

    expert_id = tl.load(expert_ids_per_tile_ptr + tile_id).to(tl.int64)
    offs_m = tl.arange(0, BLOCK_M)
    pair_ids = tl.load(sorted_pair_ids_ptr + tile_id * BLOCK_M + offs_m).to(tl.int64)
    valid_m = pair_ids >= 0
    safe_pairs = tl.where(valid_m, pair_ids, 0)
    tok_ids = safe_pairs // TOP_K

    offs_n = col_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    w_expert_base = w_gu_ptr + expert_id * stride_we

    acc_g = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    acc_u = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

    for k0 in range(0, HIDDEN, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        x_tile = tl.load(
            x_ptr + tok_ids[:, None] * stride_x_row + offs_k[None, :],
            mask=valid_m[:, None],
            other=0.0,
        )
        wg_tile = tl.load(w_expert_base + offs_n[:, None] * stride_wn + offs_k[None, :])
        wu_tile = tl.load(
            w_expert_base + (INTER_LOCAL + offs_n[:, None]) * stride_wn + offs_k[None, :]
        )
        acc_g += tl.dot(x_tile, tl.trans(wg_tile))
        acc_u += tl.dot(x_tile, tl.trans(wu_tile))

    act = (acc_g * tl.sigmoid(acc_g)) * acc_u
    tl.store(
        moe_inter_ptr + safe_pairs[:, None] * INTER_LOCAL + offs_n[None, :],
        act.to(tl.bfloat16),
        mask=valid_m[:, None],
    )


@triton.jit
def _qwen4_moe_grouped_down_kernel(
    moe_inter_ptr,
    w_down_ptr,
    topk_weights_ptr,
    sorted_pair_ids_ptr,
    expert_ids_per_tile_ptr,
    num_valid_tiles_ptr,
    pair_out_ptr,
    stride_we,
    stride_wn,
    INTER_LOCAL: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    tile_id = tl.program_id(0).to(tl.int64)
    n_blk = tl.program_id(1).to(tl.int64)

    num_valid = tl.load(num_valid_tiles_ptr).to(tl.int64)
    if tile_id >= num_valid:
        return

    expert_id = tl.load(expert_ids_per_tile_ptr + tile_id).to(tl.int64)
    offs_m = tl.arange(0, BLOCK_M)
    pair_ids = tl.load(sorted_pair_ids_ptr + tile_id * BLOCK_M + offs_m).to(tl.int64)
    valid_m = pair_ids >= 0
    safe_pairs = tl.where(valid_m, pair_ids, 0)

    offs_n = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    w_base = w_down_ptr + expert_id * stride_we

    # INTER_LOCAL = 80 = 64 + 16: two Tensor-Core dot tiles!
    k0 = tl.arange(0, 64)
    inter0 = tl.load(
        moe_inter_ptr + safe_pairs[:, None] * INTER_LOCAL + k0[None, :],
        mask=valid_m[:, None],
        other=0.0,
    )
    wd0 = tl.load(w_base + offs_n[:, None] * stride_wn + k0[None, :])
    acc = tl.dot(inter0, tl.trans(wd0))

    k1 = 64 + tl.arange(0, 16)
    inter1 = tl.load(
        moe_inter_ptr + safe_pairs[:, None] * INTER_LOCAL + k1[None, :],
        mask=valid_m[:, None],
        other=0.0,
    )
    wd1 = tl.load(w_base + offs_n[:, None] * stride_wn + k1[None, :])
    acc += tl.dot(inter1, tl.trans(wd1))

    weights = tl.load(topk_weights_ptr + safe_pairs, mask=valid_m, other=0.0).to(tl.float32)
    out_tile = acc * weights[:, None]
    tl.store(
        pair_out_ptr + safe_pairs[:, None] * HIDDEN + offs_n[None, :],
        out_tile.to(tl.bfloat16),
        mask=valid_m[:, None],
    )


@triton.jit
def _qwen4_moe_combine_top10_and_shared_kernel(
    pair_out_ptr,
    shared_out_ptr,
    out_ptr,
    TOP_K: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_COL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1).to(tl.int64)
    cols = col_blk * BLOCK_COL + tl.arange(0, BLOCK_COL)
    acc = tl.load(shared_out_ptr + row * HIDDEN + cols).to(tl.float32)
    pair_base = pair_out_ptr + row * TOP_K * HIDDEN + cols
    for k in tl.static_range(0, TOP_K):
        acc += tl.load(pair_base + k * HIDDEN).to(tl.float32)
    tl.store(out_ptr + row * HIDDEN + cols, acc.to(tl.bfloat16))


def qwen4_bf16_moe_tp8_forward(
    x: torch.Tensor,
    w_router_shared_gu: torch.Tensor,
    w_shared_down: torch.Tensor,
    w_experts_gu: torch.Tensor,
    w_experts_down: torch.Tensor,
    *,
    top_k: int = 10,
    mid_buf: torch.Tensor | None = None,
    out_buf: torch.Tensor | None = None,
    moe_ws: dict[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    """TP=8 BF16 512-expert Top-10 MoE + sigmoid-gated shared expert (CUDA-Graph safe)."""
    rows, hidden = x.shape
    num_experts = w_experts_down.shape[0]
    inter_local = w_experts_down.shape[2]

    # Single fused GEMM for router (512) + shared_gate (1) + shared_gate_up (160)
    rsgu = F.linear(x, w_router_shared_gu)
    router_logits = rsgu[:, :num_experts]
    s_gate = torch.sigmoid(rsgu[:, num_experts : num_experts + 1])
    s_g = rsgu[:, num_experts + 1 : num_experts + 1 + inter_local]
    s_u = rsgu[:, num_experts + 1 + inter_local :]
    shared_out = (F.linear(F.silu(s_g) * s_u, w_shared_down) * s_gate).contiguous()

    # Router: softmax(fp32) -> top-10 -> normalize
    router_probs = F.softmax(router_logits, dim=-1, dtype=torch.float32)
    topk_w, topk_ids = torch.topk(router_probs, top_k, dim=-1)
    topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True)).to(x.dtype).contiguous()
    topk_ids_i32 = topk_ids.to(torch.int32).contiguous()

    out = torch.empty_like(x) if out_buf is None else out_buf[:rows]
    num_pairs = rows * top_k

    if rows <= 16:
        mid = (
            torch.empty((num_pairs, inter_local), dtype=x.dtype, device=x.device)
            if (mid_buf is None or mid_buf.shape[0] < num_pairs)
            else mid_buf[:num_pairs]
        )
        block_n = 4 if rows <= 4 else 8
        _qwen4_moe_gate_up_silu_gemv_kernel[(num_pairs, inter_local // block_n)](
            x,
            w_experts_gu,
            topk_ids_i32.reshape(-1),
            mid,
            w_experts_gu.stride(0),
            w_experts_gu.stride(1),
            TOP_K=top_k,
            INTER_LOCAL=inter_local,
            HIDDEN=hidden,
            BLOCK_N=block_n,
            BLOCK_K=256,
            num_warps=4,
        )
        block_h = 64
        _qwen4_moe_down_combine_gemv_kernel[(rows, triton.cdiv(hidden, block_h))](
            mid,
            w_experts_down,
            topk_ids_i32.reshape(-1),
            topk_w.reshape(-1),
            shared_out,
            out,
            w_experts_down.stride(0),
            w_experts_down.stride(1),
            TOP_K=top_k,
            INTER_LOCAL=inter_local,
            HIDDEN=hidden,
            BLOCK_H=block_h,
            BLOCK_I=triton.next_power_of_2(inter_local),
            num_warps=4,
        )
        return out

    # Batched / Prefill (rows > 16): 100% GPU Triton Grouped Tensor-Core MoE GEMM
    block_m = 16
    max_tiles = max_qwen4_moe_tiles(rows, top_k=top_k, num_experts=num_experts, block_m=block_m)
    assert moe_ws is not None
    counts = moe_ws["counts"]
    tile_beg = moe_ws["tile_beg"]
    tile_cnt = moe_ws["tile_cnt"]
    cursor = moe_ws["cursor"]
    num_valid_tiles = moe_ws["num_valid_tiles"]
    sorted_pair_ids = moe_ws["sorted_pair_ids"]
    expert_ids_per_tile = moe_ws["expert_ids_per_tile"]
    moe_inter = moe_ws["moe_inter"]
    pair_out = moe_ws["pair_out"]

    flat_ids = topk_ids_i32.reshape(-1)
    counts.zero_()
    _qwen4_moe_count_kernel[(triton.cdiv(num_pairs, 256),)](
        flat_ids, counts, num_pairs, BLOCK_P=256, num_warps=4
    )
    _qwen4_moe_prefix_tiles_kernel[(1,)](
        counts,
        tile_beg,
        tile_cnt,
        cursor,
        num_valid_tiles,
        NUM_EXPERTS=num_experts,
        BLOCK_M=block_m,
        num_warps=8,
    )
    _qwen4_moe_fill_tiles_kernel[(num_experts,)](
        tile_beg,
        tile_cnt,
        sorted_pair_ids,
        expert_ids_per_tile,
        BLOCK_M=block_m,
        num_warps=2,
    )
    _qwen4_moe_scatter_pairs_kernel[(triton.cdiv(num_pairs, 256),)](
        flat_ids,
        tile_beg,
        cursor,
        sorted_pair_ids,
        num_pairs,
        BLOCK_M=block_m,
        BLOCK_P=256,
        num_warps=4,
    )
    _qwen4_moe_grouped_gate_up_silu_kernel[(max_tiles, inter_local // 16)](
        x,
        w_experts_gu,
        sorted_pair_ids,
        expert_ids_per_tile,
        num_valid_tiles,
        moe_inter,
        x.stride(0),
        w_experts_gu.stride(0),
        w_experts_gu.stride(1),
        TOP_K=top_k,
        INTER_LOCAL=inter_local,
        HIDDEN=hidden,
        BLOCK_M=block_m,
        BLOCK_N=16,
        BLOCK_K=64,
        num_warps=4,
    )
    _qwen4_moe_grouped_down_kernel[(max_tiles, hidden // 64)](
        moe_inter,
        w_experts_down,
        topk_w.reshape(-1),
        sorted_pair_ids,
        expert_ids_per_tile,
        num_valid_tiles,
        pair_out,
        w_experts_down.stride(0),
        w_experts_down.stride(1),
        INTER_LOCAL=inter_local,
        HIDDEN=hidden,
        BLOCK_M=block_m,
        BLOCK_N=64,
        num_warps=4,
    )
    _qwen4_moe_combine_top10_and_shared_kernel[(rows, hidden // 64)](
        pair_out,
        shared_out,
        out,
        TOP_K=top_k,
        HIDDEN=hidden,
        BLOCK_COL=64,
        num_warps=4,
    )
    return out
