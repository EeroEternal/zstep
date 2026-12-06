# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""Symbolic Absorbed Multi-head Latent Attention (`MLA`) Primitives (`sm_120`).

Supports both:
- `attn.mla_absorbed_latent` (`DeepSeek-V4.1`: `KV_LORA=512, D_ROPE=64`, standard softmax)
- `attn.mla_absorbed_gated_sink` (`Hy4-flash`: `KV_LORA=256, D_ROPE=64`, learnable attention
  sinks `exp(sink_h - m)` + post-attention `sigmoid(gate)`).

Enforces 64-bit page-table pointer arithmetic, masks negative padding slots (`slot < 0`) so
redzones/dummy pages stay untouched, and guards `m == -inf` online-softmax reductions so
zero-length / all-masked rows never emit `-inf - (-inf) = NaN`.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _write_mla_kv_cache_kernel(
    k_lat_ptr,
    k_rot_ptr,
    kv_cache_ptr,
    slot_mapping_ptr,
    stride_lat_tok,
    stride_rot_tok,
    stride_cache_page,
    stride_cache_pos,
    PAGE_SIZE: tl.constexpr,
    KV_LORA: tl.constexpr,
    D_ROPE: tl.constexpr,
    BLOCK_LORA: tl.constexpr,
    BLOCK_ROPE: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    slot = tl.load(slot_mapping_ptr + tok).to(tl.int64)
    if slot < 0:
        return
    page_idx = slot // PAGE_SIZE
    page_off = slot % PAGE_SIZE
    dst_base = (
        kv_cache_ptr
        + page_idx * stride_cache_page.to(tl.int64)
        + page_off * stride_cache_pos.to(tl.int64)
    )

    offs_l = tl.arange(0, BLOCK_LORA)
    mask_l = offs_l < KV_LORA
    v_lat = tl.load(k_lat_ptr + tok * stride_lat_tok.to(tl.int64) + offs_l, mask=mask_l, other=0.0)
    tl.store(dst_base + offs_l, v_lat.to(tl.bfloat16), mask=mask_l)

    offs_r = tl.arange(0, BLOCK_ROPE)
    mask_r = offs_r < D_ROPE
    v_rot = tl.load(k_rot_ptr + tok * stride_rot_tok.to(tl.int64) + offs_r, mask=mask_r, other=0.0)
    tl.store(dst_base + KV_LORA + offs_r, v_rot.to(tl.bfloat16), mask=mask_r)


@triton.jit
def _paged_mla_absorbed_decode_kernel(
    q_nope_ptr,
    q_rot_ptr,
    kv_cache_ptr,
    page_table_ptr,
    seq_lens_ptr,
    sinks_ptr,
    gate_ptr,
    out_ptr,
    sm_scale,
    stride_qn_b,
    stride_qn_h,
    stride_qr_b,
    stride_qr_h,
    stride_kv_page,
    stride_kv_pos,
    stride_pt_b,
    stride_gb,
    stride_gh,
    stride_ob,
    stride_oh,
    PAGE_SIZE: tl.constexpr,
    KV_LORA: tl.constexpr,
    D_ROPE: tl.constexpr,
    BLOCK_LORA: tl.constexpr,
    BLOCK_ROPE: tl.constexpr,
    HAS_SINKS: tl.constexpr,
    HAS_GATE: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)

    seq_len = tl.load(seq_lens_ptr + b).to(tl.int32)
    offs_l = tl.arange(0, BLOCK_LORA)
    mask_l = offs_l < KV_LORA
    offs_r = tl.arange(0, BLOCK_ROPE)
    mask_r = offs_r < D_ROPE

    qn = tl.load(
        q_nope_ptr + b * stride_qn_b.to(tl.int64) + h * stride_qn_h.to(tl.int64) + offs_l,
        mask=mask_l,
        other=0.0,
    ).to(tl.float32)
    qr = tl.load(
        q_rot_ptr + b * stride_qr_b.to(tl.int64) + h * stride_qr_h.to(tl.int64) + offs_r,
        mask=mask_r,
        other=0.0,
    ).to(tl.float32)

    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros((BLOCK_LORA,), dtype=tl.float32)

    for pos in range(0, seq_len):
        page_col = pos // PAGE_SIZE
        page_off = pos % PAGE_SIZE
        phys_page = tl.load(page_table_ptr + b * stride_pt_b.to(tl.int64) + page_col).to(tl.int64)
        kv_base = (
            kv_cache_ptr
            + phys_page * stride_kv_page.to(tl.int64)
            + page_off * stride_kv_pos.to(tl.int64)
        )
        kl = tl.load(kv_base + offs_l, mask=mask_l, other=0.0).to(tl.float32)
        kr = tl.load(kv_base + KV_LORA + offs_r, mask=mask_r, other=0.0).to(tl.float32)
        score = (tl.sum(qn * kl, axis=0) + tl.sum(qr * kr, axis=0)) * sm_scale

        m_new = tl.maximum(m_i, score)
        alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - m_new))
        p = tl.where(m_new == -float("inf"), 0.0, tl.exp(score - m_new))
        l_i = l_i * alpha + p
        acc = acc * alpha + p * kl
        m_i = m_new

    if HAS_SINKS:
        sink_val = tl.load(sinks_ptr + h).to(tl.float32)
        m_final = tl.maximum(m_i, sink_val)
        alpha_s = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - m_final))
        sink_exp = tl.where(m_final == -float("inf"), 0.0, tl.exp(sink_val - m_final))
        l_i = l_i * alpha_s + sink_exp
        acc = acc * alpha_s

    denom = tl.where(l_i > 0.0, l_i, 1.0)
    out_vec = acc / denom
    if HAS_GATE:
        g_val = tl.load(
            gate_ptr + b * stride_gb.to(tl.int64) + h * stride_gh.to(tl.int64) + offs_l,
            mask=mask_l,
            other=0.0,
        ).to(tl.float32)
        out_vec = out_vec * tl.sigmoid(g_val)

    tl.store(
        out_ptr + b * stride_ob.to(tl.int64) + h * stride_oh.to(tl.int64) + offs_l,
        out_vec.to(tl.bfloat16),
        mask=mask_l,
    )


def write_mla_kv_cache(
    k_lat: torch.Tensor,
    k_rot: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> torch.Tensor:
    """Write `[tokens, KV_LORA]` + `[tokens, D_ROPE]` into paged `[pages, page_size, KV_LORA + D_ROPE]`."""
    tokens, kv_lora = k_lat.shape
    _, d_rope = k_rot.shape
    page_size = kv_cache.shape[1]
    if tokens > 0:
        _write_mla_kv_cache_kernel[(tokens,)](
            k_lat,
            k_rot,
            kv_cache,
            slot_mapping,
            k_lat.stride(0),
            k_rot.stride(0),
            kv_cache.stride(0),
            kv_cache.stride(1),
            PAGE_SIZE=page_size,
            KV_LORA=kv_lora,
            D_ROPE=d_rope,
            BLOCK_LORA=triton.next_power_of_2(kv_lora),
            BLOCK_ROPE=triton.next_power_of_2(d_rope),
            num_warps=4,
        )
    return kv_cache


def paged_mla_absorbed_decode(
    q_nope: torch.Tensor,
    q_rot: torch.Tensor,
    kv_cache: torch.Tensor,
    page_table: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    sm_scale: float,
    sinks: torch.Tensor | None = None,
    gate: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Symbolic absorbed MLA decode (`attn.mla_absorbed_latent` & `attn.mla_absorbed_gated_sink`)."""
    batch, num_heads, kv_lora = q_nope.shape
    d_rope = q_rot.shape[-1]
    page_size = kv_cache.shape[1]
    out_t = (
        torch.empty((batch, num_heads, kv_lora), device=q_nope.device, dtype=torch.bfloat16)
        if out is None
        else out
    )
    if batch == 0 or num_heads == 0:
        return out_t
    has_sinks = sinks is not None
    has_gate = gate is not None
    dummy_ptr = q_nope
    _paged_mla_absorbed_decode_kernel[(batch, num_heads)](
        q_nope,
        q_rot,
        kv_cache,
        page_table,
        seq_lens,
        sinks if has_sinks else dummy_ptr,
        gate if has_gate else dummy_ptr,
        out_t,
        sm_scale,
        q_nope.stride(0),
        q_nope.stride(1),
        q_rot.stride(0),
        q_rot.stride(1),
        kv_cache.stride(0),
        kv_cache.stride(1),
        page_table.stride(0),
        gate.stride(0) if has_gate else 0,
        gate.stride(1) if has_gate else 0,
        out_t.stride(0),
        out_t.stride(1),
        PAGE_SIZE=page_size,
        KV_LORA=kv_lora,
        D_ROPE=d_rope,
        BLOCK_LORA=triton.next_power_of_2(kv_lora),
        BLOCK_ROPE=triton.next_power_of_2(d_rope),
        HAS_SINKS=has_sinks,
        HAS_GATE=has_gate,
        num_warps=4,
    )
    return out_t
