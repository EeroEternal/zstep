# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""SM120 FP8 Tensor-Core candidate-sparse MQA logits kernel for DeepSeek-V4.1 prefill.

On DeepSeek-V4.1-Flash, indexer layer 20 selects ``candidate_topk_blocks = 2048``
candidate blocks of ``candidate_block_size = 8`` keys (``16,384`` keys per query row),
and the 4 downstream indexer layers (24, 28, 32, 36) only attend to those candidate
keys. Stock vLLM computes dense ``fp8_fp4_mqa_logits`` over all ``K`` keys (up to
128K), masks out non-candidate columns via ``_mask_candidates_kernel``, and runs
``top_k_per_row_prefill`` over all ``K`` columns.

This module computes exact FP8 E4M3 MQA logits *only* over the ``2048 * 8 = 16,384``
candidate keys per query row using ``mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32``
(matching ``Q[32 heads, 128] x K[8 keys, 128]^T = [32, 8]`` with zero wasted lanes),
runs ``top_k_per_row_prefill`` on the compact ``16,384``-wide logits, and remaps the
winning compact indices back to request-local key IDs.
"""

from __future__ import annotations

from collections.abc import Callable
import inspect
import logging
import os
import types
from typing import Any

import torch

_LOG = logging.getLogger(__name__)

_EXT: Any | None = None
_SCRATCH: dict[int, dict[str, torch.Tensor]] = {}
_LOGGED_FIRST_FIRE: bool = False

# evolith#51 P0: piecewise policy dispatch point. Both backends are exact
# (candidate-sparse Top-K has 100% parity with stock dense masked prefill), so a
# validated policy may choose either per regime. The hook (installed by the
# runner) resolves the policy, records the decision in the exec auditor and
# returns the backend that will actually execute. ``None`` keeps the incumbent
# behaviour with zero overhead.
CANDIDATE_MQA_OP = "sm120_candidate_mqa"
CANDIDATE_MQA_BACKEND = "candidate_mqa_v2"
DENSE_MQA_BACKEND = "dense_mqa"
CANDIDATE_MQA_BACKENDS: tuple[str, ...] = (CANDIDATE_MQA_BACKEND, DENSE_MQA_BACKEND)
_PIECEWISE_POLICY_HOOK: Any = None


def set_candidate_mqa_policy_hook(hook: Any) -> None:
    """Install (or clear with ``None``) the piecewise policy hook for candidate MQA."""
    global _PIECEWISE_POLICY_HOOK
    _PIECEWISE_POLICY_HOOK = hook


def resolve_candidate_mqa_backend(*, batch_tokens: int, seq_len: int) -> str:
    """Return the backend to execute for one candidate-eligible prefill call (CPU only)."""
    hook = _PIECEWISE_POLICY_HOOK
    if hook is None:
        return CANDIDATE_MQA_BACKEND
    return hook(
        CANDIDATE_MQA_OP,
        "prefill",
        int(batch_tokens),
        int(seq_len),
        CANDIDATE_MQA_BACKEND,
        CANDIDATE_MQA_BACKENDS,
    )

_CUDA_SRC = r"""
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <cstdint>

namespace {

__device__ __forceinline__ void mma_m16n8k32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0, %1, %2, %3}, "
      "{%4, %5, %6, %7}, "
      "{%8, %9}, "
      "{%10, %11, %12, %13};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

template <int BLOCKS_PER_CTA>
__global__ void candidate_fp8_mqa_logits_kernel(
    const uint8_t* __restrict__ q_ptr,          // [M, 32, 128] float8_e4m3fn
    const uint8_t* __restrict__ k_ptr,          // [K_total, 128] float8_e4m3fn
    const float* __restrict__ k_scale_ptr,      // [K_total] fp32
    const float* __restrict__ w_ptr,            // [M, 32] fp32
    const int32_t* __restrict__ cand_ptr,       // [M, num_cand_blocks] int32
    const int32_t* __restrict__ ks_ptr,         // [M] int32
    const int32_t* __restrict__ ke_ptr,         // [M] int32
    float* __restrict__ out_logits,             // [M, num_cand_blocks * 8] fp32
    int32_t num_rows,
    int32_t k_total,
    int32_t num_cand_blocks,
    int64_t cand_stride_row,
    int64_t out_stride_row) {
  const int row = blockIdx.x;
  const int tile = blockIdx.y;
  if (row >= num_rows) return;

  __shared__ uint32_t s_q[32][32];  // [32 heads, 128 bytes = 32 uint32]
  __shared__ float s_w[32];

  const int tid = threadIdx.x;  // 0..127
  const int warp_id = tid >> 5; // 0..3
  const int lane = tid & 31;    // 0..31

  const uint4* q_row_u4 = reinterpret_cast<const uint4*>(q_ptr + (int64_t)row * 4096);
  uint4* sq_u4 = reinterpret_cast<uint4*>(&s_q[0][0]);
  #pragma unroll
  for (int i = tid; i < 256; i += 128) {
    sq_u4[i] = q_row_u4[i];
  }
  if (tid < 32) {
    s_w[tid] = w_ptr[(int64_t)row * 32 + tid];
  }
  __syncthreads();

  const int32_t start = ks_ptr[row];
  const int32_t end = ke_ptr[row];
  const int32_t limit = (end < k_total) ? end : k_total;

  const int g = lane >> 2;  // 0..7
  const int t = lane & 3;   // 0..3

  uint32_t q_reg[2][4][4];
  #pragma unroll
  for (int m_tile = 0; m_tile < 2; ++m_tile) {
    const int h0 = m_tile * 16 + g;
    const int h1 = h0 + 8;
    #pragma unroll
    for (int k_step = 0; k_step < 4; ++k_step) {
      const int k_u32 = k_step * 8 + t;
      q_reg[m_tile][k_step][0] = s_q[h0][k_u32];
      q_reg[m_tile][k_step][1] = s_q[h1][k_u32];
      q_reg[m_tile][k_step][2] = s_q[h0][k_u32 + 4];
      q_reg[m_tile][k_step][3] = s_q[h1][k_u32 + 4];
    }
  }

  const float w0_0 = s_w[g];
  const float w0_1 = s_w[g + 8];
  const float w1_0 = s_w[16 + g];
  const float w1_1 = s_w[24 + g];

  const int b_base = tile * BLOCKS_PER_CTA;
  const int b_end = min(b_base + BLOCKS_PER_CTA, num_cand_blocks);
  float* out_row = out_logits + (int64_t)row * out_stride_row;
  const int32_t* cand_row = cand_ptr + (int64_t)row * cand_stride_row;

  for (int bi = b_base + warp_id; bi < b_end; bi += 4) {
    const int32_t blk = cand_row[bi];
    const int32_t col_base = start + blk * 8;
    if (blk < 0 || col_base >= limit) {
      if (lane < 8) {
        out_row[bi * 8 + lane] = -INFINITY;
      }
      continue;
    }

    const int32_t my_col = col_base + g;
    const bool my_valid = (my_col < limit);
    const uint32_t* k_row_u32 = my_valid
        ? reinterpret_cast<const uint32_t*>(k_ptr + (int64_t)my_col * 128)
        : nullptr;

    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;

    #pragma unroll
    for (int k_step = 0; k_step < 4; ++k_step) {
      uint32_t b0 = 0u, b1 = 0u;
      if (my_valid) {
        b0 = k_row_u32[k_step * 8 + t];
        b1 = k_row_u32[k_step * 8 + t + 4];
      }
      mma_m16n8k32_e4m3(
          d0_0, d0_1, d0_2, d0_3,
          q_reg[0][k_step][0], q_reg[0][k_step][1], q_reg[0][k_step][2], q_reg[0][k_step][3],
          b0, b1,
          d0_0, d0_1, d0_2, d0_3);
      mma_m16n8k32_e4m3(
          d1_0, d1_1, d1_2, d1_3,
          q_reg[1][k_step][0], q_reg[1][k_step][1], q_reg[1][k_step][2], q_reg[1][k_step][3],
          b0, b1,
          d1_0, d1_1, d1_2, d1_3);
    }

    float sum_even = fmaxf(d0_0, 0.0f) * w0_0 + fmaxf(d0_2, 0.0f) * w0_1
                   + fmaxf(d1_0, 0.0f) * w1_0 + fmaxf(d1_2, 0.0f) * w1_1;
    float sum_odd  = fmaxf(d0_1, 0.0f) * w0_0 + fmaxf(d0_3, 0.0f) * w0_1
                   + fmaxf(d1_1, 0.0f) * w1_0 + fmaxf(d1_3, 0.0f) * w1_1;

    sum_even += __shfl_xor_sync(0xffffffff, sum_even, 4);
    sum_even += __shfl_xor_sync(0xffffffff, sum_even, 8);
    sum_even += __shfl_xor_sync(0xffffffff, sum_even, 16);

    sum_odd += __shfl_xor_sync(0xffffffff, sum_odd, 4);
    sum_odd += __shfl_xor_sync(0xffffffff, sum_odd, 8);
    sum_odd += __shfl_xor_sync(0xffffffff, sum_odd, 16);

    if (g == 0) {
      const int32_t c_even = col_base + t * 2;
      const int32_t c_odd  = c_even + 1;
      out_row[bi * 8 + t * 2]     = (c_even < limit) ? (sum_even * k_scale_ptr[c_even]) : -INFINITY;
      out_row[bi * 8 + t * 2 + 1] = (c_odd  < limit) ? (sum_odd  * k_scale_ptr[c_odd])  : -INFINITY;
    }
  }
}

__global__ void remap_candidate_topk_kernel(
    const int32_t* __restrict__ compact_topk,   // [M, topk] in 0..(num_cand*8 - 1) or -1
    const int32_t* __restrict__ cand_ptr,       // [M, num_cand_blocks]
    const int32_t* __restrict__ ks_ptr,         // [M] int32
    const int32_t* __restrict__ ke_ptr,         // [M] int32
    int32_t* __restrict__ out_topk,             // [M, topk] request-local key ids or -1
    int32_t num_rows,
    int32_t topk,
    int32_t k_total,
    int64_t cand_stride_row,
    int64_t out_stride_row) {
  const int row = blockIdx.x;
  const int col = threadIdx.x + blockIdx.y * blockDim.x;
  if (row >= num_rows || col >= topk) return;
  const int32_t idx = compact_topk[(int64_t)row * topk + col];
  if (idx < 0) {
    out_topk[(int64_t)row * out_stride_row + col] = -1;
    return;
  }
  const int32_t bi = idx >> 3;
  const int32_t o  = idx & 7;
  const int32_t blk = cand_ptr[(int64_t)row * cand_stride_row + bi];
  const int32_t start = ks_ptr[row];
  const int32_t end = ke_ptr[row];
  const int32_t limit = (end < k_total) ? end : k_total;
  const int32_t local_key = blk * 8 + o;
  out_topk[(int64_t)row * out_stride_row + col] =
      (blk >= 0 && (start + local_key) < limit) ? local_key : -1;
}

}  // namespace

void candidate_fp8_mqa_logits(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor k_scale,
    torch::Tensor w,
    torch::Tensor cand_blocks,
    torch::Tensor ks,
    torch::Tensor ke,
    torch::Tensor out_logits) {
  const int32_t num_rows = static_cast<int32_t>(q.size(0));
  const int32_t k_total = static_cast<int32_t>(k.size(0));
  const int32_t num_cand_blocks = static_cast<int32_t>(cand_blocks.size(1));
  if (num_rows <= 0 || num_cand_blocks <= 0) return;
  dim3 block(128);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  if (num_rows >= 64) {
    constexpr int BLOCKS_PER_CTA = 256;
    const int num_tiles = (num_cand_blocks + BLOCKS_PER_CTA - 1) / BLOCKS_PER_CTA;
    dim3 grid(num_rows, num_tiles);
    candidate_fp8_mqa_logits_kernel<BLOCKS_PER_CTA><<<grid, block, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(q.data_ptr()),
        reinterpret_cast<const uint8_t*>(k.data_ptr()),
        k_scale.data_ptr<float>(),
        w.data_ptr<float>(),
        cand_blocks.data_ptr<int32_t>(),
        ks.data_ptr<int32_t>(),
        ke.data_ptr<int32_t>(),
        out_logits.data_ptr<float>(),
        num_rows,
        k_total,
        num_cand_blocks,
        cand_blocks.stride(0),
        out_logits.stride(0));
  } else {
    constexpr int BLOCKS_PER_CTA = 64;
    const int num_tiles = (num_cand_blocks + BLOCKS_PER_CTA - 1) / BLOCKS_PER_CTA;
    dim3 grid(num_rows, num_tiles);
    candidate_fp8_mqa_logits_kernel<BLOCKS_PER_CTA><<<grid, block, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(q.data_ptr()),
        reinterpret_cast<const uint8_t*>(k.data_ptr()),
        k_scale.data_ptr<float>(),
        w.data_ptr<float>(),
        cand_blocks.data_ptr<int32_t>(),
        ks.data_ptr<int32_t>(),
        ke.data_ptr<int32_t>(),
        out_logits.data_ptr<float>(),
        num_rows,
        k_total,
        num_cand_blocks,
        cand_blocks.stride(0),
        out_logits.stride(0));
  }
}

void remap_candidate_topk(
    torch::Tensor compact_topk,
    torch::Tensor cand_blocks,
    torch::Tensor ks,
    torch::Tensor ke,
    torch::Tensor out_topk,
    int64_t k_total) {
  const int32_t num_rows = static_cast<int32_t>(compact_topk.size(0));
  const int32_t topk = static_cast<int32_t>(compact_topk.size(1));
  if (num_rows <= 0 || topk <= 0) return;
  dim3 block(256);
  dim3 grid(num_rows, (topk + 255) / 256);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  remap_candidate_topk_kernel<<<grid, block, 0, stream>>>(
      compact_topk.data_ptr<int32_t>(),
      cand_blocks.data_ptr<int32_t>(),
      ks.data_ptr<int32_t>(),
      ke.data_ptr<int32_t>(),
      out_topk.data_ptr<int32_t>(),
      num_rows,
      topk,
      static_cast<int32_t>(k_total),
      cand_blocks.stride(0),
      out_topk.stride(0));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("candidate_fp8_mqa_logits", &candidate_fp8_mqa_logits);
  m.def("remap_candidate_topk", &remap_candidate_topk);
}
"""


def is_sm120_candidate_mqa_enabled() -> bool:
    from zstep_worker.env_config import WorkerRuntimeConfig

    if not WorkerRuntimeConfig.from_env().enable_sm120_candidate_mqa:
        return False
    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability() == (12, 0)


def get_sm120_candidate_mqa_extension() -> Any | None:
    global _EXT
    if _EXT is not None:
        return _EXT
    if not is_sm120_candidate_mqa_enabled():
        return None
    from torch.utils.cpp_extension import load_inline

    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0")
    _EXT = load_inline(
        name="zstep_sm120_candidate_mqa_v2",
        cpp_sources="",
        cuda_sources=_CUDA_SRC,
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_120a,code=sm_120a"],
        verbose=False,
    )
    return _EXT


def _get_scratch(
    device: torch.device,
    num_rows: int,
    compact_width: int,
    topk: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    entry = _SCRATCH.get(dev_idx)
    if (
        entry is None
        or entry["logits"].shape[0] < num_rows
        or entry["logits"].shape[1] < compact_width
        or entry["topk"].shape[1] < topk
    ):
        cap_rows = max(num_rows, entry["logits"].shape[0] if entry else 0)
        cap_w = max(compact_width, entry["logits"].shape[1] if entry else 0)
        cap_k = max(topk, entry["topk"].shape[1] if entry else 0)
        entry = {
            "logits": torch.empty((cap_rows, cap_w), device=device, dtype=torch.float32),
            "ks": torch.zeros((cap_rows,), device=device, dtype=torch.int32),
            "ke": torch.full((cap_rows,), cap_w, device=device, dtype=torch.int32),
            "topk": torch.empty((cap_rows, cap_k), device=device, dtype=torch.int32),
            "ke_val": torch.tensor([cap_w], dtype=torch.int32),
        }
        _SCRATCH[dev_idx] = entry
    if int(entry["ke_val"][0]) != compact_width:
        entry["ke"].fill_(compact_width)
        entry["ke_val"][0] = compact_width
    return (
        entry["logits"][:num_rows, :compact_width],
        entry["ks"][:num_rows],
        entry["ke"][:num_rows],
        entry["topk"][:num_rows, :topk],
    )


def run_candidate_sparse_prefill_topk(
    *,
    q_slice: torch.Tensor,
    q_scale: torch.Tensor | None = None,
    k_quant: torch.Tensor,
    k_scale: torch.Tensor,
    weights: torch.Tensor,
    chunk_candidates: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    prefill_topk: torch.Tensor,
    topk_tokens: int,
    candidate_block_size: int,
    local_total_seq_lens: int,
) -> bool:
    """Attempt the SM120 FP8 TC candidate-sparse prefill path.

    Returns True if executed, False if ineligible (caller should run stock path).
    """
    if q_scale is not None:
        return False
    ext = get_sm120_candidate_mqa_extension()
    if ext is None:
        return False
    if candidate_block_size != 8:
        return False
    if q_slice.ndim != 3 or q_slice.shape[1] != 32 or q_slice.shape[2] != 128:
        return False
    if k_quant.ndim != 2 or k_quant.shape[1] != 128:
        return False
    num_rows = int(q_slice.shape[0])
    if num_rows <= 0 or weights.shape != (num_rows, 32):
        return False
    if q_slice.dtype != torch.float8_e4m3fn or k_quant.dtype != torch.float8_e4m3fn:
        return False
    num_cand_blocks = int(chunk_candidates.shape[1])
    if num_cand_blocks <= 0:
        return False
    compact_width = num_cand_blocks * 8
    if local_total_seq_lens <= compact_width:
        return False
    if prefill_topk.stride(1) != 1:
        return False

    from vllm import _custom_ops as ops

    q_contig = q_slice if q_slice.is_contiguous() else q_slice.contiguous()
    k_contig = k_quant if k_quant.is_contiguous() else k_quant.contiguous()
    ks_f32 = k_scale if (k_scale.dtype == torch.float32 and k_scale.is_contiguous()) else k_scale.contiguous().view(torch.float32).squeeze(-1)
    w_contig = weights if (weights.dtype == torch.float32 and weights.is_contiguous()) else weights.to(torch.float32).contiguous()
    cand_i32 = chunk_candidates if (chunk_candidates.dtype == torch.int32 and chunk_candidates.stride(1) == 1) else chunk_candidates.to(torch.int32).contiguous()
    ks_i32 = cu_seqlen_ks if (cu_seqlen_ks.dtype == torch.int32 and cu_seqlen_ks.is_contiguous()) else cu_seqlen_ks.to(torch.int32).contiguous()
    ke_i32 = cu_seqlen_ke if (cu_seqlen_ke.dtype == torch.int32 and cu_seqlen_ke.is_contiguous()) else cu_seqlen_ke.to(torch.int32).contiguous()

    compact_logits, compact_ks, compact_ke, compact_topk = _get_scratch(
        q_contig.device, num_rows, compact_width, topk_tokens
    )
    ext.candidate_fp8_mqa_logits(
        q_contig,
        k_contig,
        ks_f32,
        w_contig,
        cand_i32,
        ks_i32,
        ke_i32,
        compact_logits,
    )
    ops.top_k_per_row_prefill(
        compact_logits,
        compact_ks,
        compact_ke,
        compact_topk,
        num_rows,
        compact_logits.stride(0),
        compact_logits.stride(1),
        topk_tokens,
    )
    ext.remap_candidate_topk(
        compact_topk,
        cand_i32,
        ks_i32,
        ke_i32,
        prefill_topk,
        int(k_contig.shape[0]),
    )
    global _LOGGED_FIRST_FIRE
    if not _LOGGED_FIRST_FIRE:
        _LOGGED_FIRST_FIRE = True
        _LOG.info(
            "zstep_sm120_candidate_mqa: FIRED (rows=%d, k_total=%d, cand_blocks=%d, topk=%d)",
            num_rows,
            int(k_contig.shape[0]),
            num_cand_blocks,
            topk_tokens,
        )
    return True


def call_sparse_attn_indexer_compat(
    fn: Callable[..., torch.Tensor],
    indexer_mod: Any,
    hidden_states: torch.Tensor,
    q_vals: torch.Tensor,
    q_sc: torch.Tensor | None,
    k: torch.Tensor | None,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Invoke `sparse_attn_indexer` across both vLLM 0.31.0 and vLLM 0.34.0+ signatures."""
    import vllm.model_executor.layers.sparse_attn_indexer as sai

    params = inspect.signature(fn).parameters
    encode_name = getattr(sai, "_encode_layer_name", lambda name: name)
    cp_interleave = getattr(
        indexer_mod,
        "cp_kv_cache_interleave_size",
        getattr(
            getattr(indexer_mod, "_parallel_config", None),
            "cp_kv_cache_interleave_size",
            1,
        ),
    )
    if "pcp_shard_decode_requests" in params:
        kwargs: dict[str, Any] = {
            "candidate_blocks": indexer_mod.candidate_blocks,
            "candidate_block_size": indexer_mod.candidate_block_size,
            "candidate_write": getattr(indexer_mod, "candidate_write", False),
            "topk_backend": getattr(indexer_mod, "topk_backend", "auto"),
        }
        if "logits_dtype" in params:
            kwargs["logits_dtype"] = getattr(indexer_mod, "logits_dtype", torch.float32)
        if "dcp_direct_topk_max_rows" in params:
            kwargs["dcp_direct_topk_max_rows"] = getattr(
                indexer_mod, "dcp_direct_topk_max_rows", 0
            )
        return fn(
            hidden_states,
            encode_name(indexer_mod.k_cache.prefix),
            indexer_mod.k_cache.kv_cache,
            q_vals,
            q_sc,
            k,
            weights,
            indexer_mod.quant_block_size,
            indexer_mod.scale_fmt,
            indexer_mod.topk_tokens,
            indexer_mod.head_dim,
            indexer_mod.max_model_len,
            indexer_mod.max_total_seq_len,
            indexer_mod.topk_indices_buffer,
            indexer_mod.skip_k_cache_insert,
            indexer_mod.use_pcp,
            getattr(indexer_mod, "pcp_shard_decode_requests", False),
            encode_name(indexer_mod.dense_mha_metadata_layer_name),
            getattr(indexer_mod, "use_fp4_cache", False),
            indexer_mod.dcp_rank,
            indexer_mod.dcp_world_size,
            cp_interleave,
            getattr(indexer_mod, "skip_topk_buffer_clear", False),
            **kwargs,
        )
    return fn(
        hidden_states,
        encode_name(indexer_mod.k_cache.prefix),
        indexer_mod.k_cache.kv_cache,
        q_vals,
        q_sc,
        k,
        weights,
        indexer_mod.quant_block_size,
        indexer_mod.scale_fmt,
        indexer_mod.topk_tokens,
        indexer_mod.head_dim,
        indexer_mod.max_model_len,
        indexer_mod.max_total_seq_len,
        indexer_mod.topk_indices_buffer,
        indexer_mod.skip_k_cache_insert,
        indexer_mod.use_pcp,
        encode_name(indexer_mod.dense_mha_metadata_layer_name),
        getattr(indexer_mod, "use_fp4_cache", False),
        indexer_mod.dcp_rank,
        indexer_mod.dcp_world_size,
        cp_interleave,
        getattr(indexer_mod, "skip_topk_buffer_clear", False),
        indexer_mod.candidate_blocks,
        indexer_mod.candidate_block_size,
        getattr(indexer_mod, "candidate_write", False),
        getattr(indexer_mod, "topk_backend", "auto"),
    )


_FP8_FP4_MQA_SUPPORTS_MAX_SEQLEN_K: bool | None = None


def compute_prefill_mqa_logits_compat(
    fp8_fp4_mqa_logits_fn: Any,
    q: tuple[torch.Tensor, torch.Tensor | None],
    kv: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    max_seqlen_k: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Call ``fp8_fp4_mqa_logits`` across vLLM 0.31.0 (uncompressed) and 0.34.0+ (compressed).

    Returns ``(logits, row_starts_or_none, row_ends)`` where ``row_starts_or_none``
    is ``None`` (left-aligned rows starting at column 0) on vLLM 0.34.0+ and
    ``cu_seqlen_ks`` on vLLM 0.31.0.
    """
    global _FP8_FP4_MQA_SUPPORTS_MAX_SEQLEN_K
    if _FP8_FP4_MQA_SUPPORTS_MAX_SEQLEN_K is None:
        _FP8_FP4_MQA_SUPPORTS_MAX_SEQLEN_K = (
            "max_seqlen_k" in inspect.signature(fp8_fp4_mqa_logits_fn).parameters
        )
    if _FP8_FP4_MQA_SUPPORTS_MAX_SEQLEN_K:
        eff_max_k = (
            int(max_seqlen_k) if max_seqlen_k is not None else int(kv[0].shape[0])
        )
        logits = fp8_fp4_mqa_logits_fn(
            q,
            kv,
            weights,
            cu_seqlen_ks,
            cu_seqlen_ke,
            eff_max_k,
        )
        return logits, None, cu_seqlen_ke - cu_seqlen_ks
    logits = fp8_fp4_mqa_logits_fn(
        q,
        kv,
        weights,
        cu_seqlen_ks,
        cu_seqlen_ke,
        clean_logits=False,
    )
    return logits, cu_seqlen_ks, cu_seqlen_ke


def install_sm120_candidate_mqa_prefill_patch(model: Any | None = None) -> bool:
    """Patch vLLM's stock ``sparse_attn_indexer`` prefill loop for SM120 candidate-sparse FP8 MQA.

    Safe to call regardless of ``ZSTEP_ENABLE_SM120_DSA_DECODE``: when ``DSA_DECODE=1``,
    ``b12x_dsv41.py`` also calls ``run_candidate_sparse_prefill_topk`` directly.
    """
    if get_sm120_candidate_mqa_extension() is None:
        return False

    import vllm.model_executor.layers.sparse_attn_indexer as sai

    if getattr(sai, "_zstep_sm120_candidate_mqa_patched", False):
        return True

    orig_sparse_attn_indexer = sai.sparse_attn_indexer
    has_pcp_shard = (
        "pcp_shard_decode_requests" in inspect.signature(orig_sparse_attn_indexer).parameters
    )

    def _run_candidate_mqa_core(
        orig_args: tuple[Any, ...],
        orig_kwargs: dict[str, Any],
        *,
        hidden_states: torch.Tensor,
        k_cache_prefix: Any,
        kv_cache: torch.Tensor,
        q_quant: torch.Tensor,
        q_scale: torch.Tensor | None,
        k: torch.Tensor | None,
        weights: torch.Tensor,
        quant_block_size: int,
        scale_fmt: str | None,
        topk_tokens: int,
        head_dim: int,
        max_model_len: int,
        total_seq_lens: int,
        topk_indices_buffer: torch.Tensor,
        skip_k_cache_insert: bool,
        use_pcp: bool,
        pcp_shard_decode_requests: bool,
        dense_mha_metadata_layer_name: Any,
        use_fp4_cache: bool,
        dcp_rank: int,
        dcp_world_size: int,
        cp_kv_cache_interleave_size: int,
        skip_topk_buffer_clear: bool,
        candidate_blocks: torch.Tensor | None,
        candidate_block_size: int,
        candidate_write: bool,
        topk_backend: str,
        extra_kwargs: dict[str, Any],
    ) -> torch.Tensor:
        def _call_orig_fallback() -> torch.Tensor:
            return orig_sparse_attn_indexer(*orig_args, **orig_kwargs)

        # Only intercept FP8 candidate-masked (non-write) prefill with dcp=1, use_pcp=False.
        if (
            use_fp4_cache
            or use_pcp
            or dcp_world_size != 1
            or candidate_blocks is None
            or candidate_write
            or candidate_block_size != 8
            or head_dim != 128
            or torch.cuda.is_current_stream_capturing()
        ):
            return _call_orig_fallback()

        from vllm import _custom_ops as ops
        from vllm.config import CUDAGraphMode
        from vllm.forward_context import get_forward_context
        from vllm.platforms import current_platform
        from vllm.utils.torch_utils import _resolve_layer_name
        from vllm.v1.worker.workspace import current_workspace_manager

        forward_context = get_forward_context()
        attn_metadata = forward_context.attn_metadata
        if not isinstance(attn_metadata, dict):
            return _call_orig_fallback()

        resolved_prefix = _resolve_layer_name(k_cache_prefix)
        attn_meta = attn_metadata.get(resolved_prefix)
        if attn_meta is None or getattr(attn_meta, "prefill", None) is None:
            return _call_orig_fallback()

        prefill_metadata = attn_meta.prefill
        has_decode = getattr(attn_meta, "decode", None) is not None
        if not any(
            c.local_total_seq_lens > candidate_blocks.shape[1] * 8
            for c in prefill_metadata.chunks
        ):
            return _call_orig_fallback()

        if _PIECEWISE_POLICY_HOOK is not None and resolve_candidate_mqa_backend(
            batch_tokens=int(hidden_states.shape[0]),
            seq_len=max(int(c.local_total_seq_lens) for c in prefill_metadata.chunks),
        ) == DENSE_MQA_BACKEND:
            return _call_orig_fallback()

        # Prefill (and mixed prefill+decode) on candidate-masked FP8 layer with seq_len > 16384!
        slot_mapping = attn_meta.slot_mapping
        if not skip_k_cache_insert:
            assert k is not None and scale_fmt is not None
            ops.indexer_k_quant_and_cache(
                k[: slot_mapping.shape[0]],
                kv_cache,
                slot_mapping,
                quant_block_size,
                scale_fmt,
            )

        if forward_context.cudagraph_runtime_mode != CUDAGraphMode.FULL:
            dense_mha_layer = _resolve_layer_name(dense_mha_metadata_layer_name)
            if dense_mha_layer:
                mla_metadata = attn_metadata.get(dense_mha_layer)
                mla_prefill = getattr(mla_metadata, "prefill", None)
                if (
                    getattr(mla_prefill, "use_dense_mha", False)
                    and getattr(mla_metadata, "num_decode_tokens", -1) == 0
                ):
                    return topk_indices_buffer

        if not skip_topk_buffer_clear:
            topk_indices_buffer[: hidden_states.shape[0]] = -1

        fp8_dtype = current_platform.fp8_dtype()
        values_spec, scales_spec = sai._gather_workspace_shapes(
            total_seq_lens, head_dim, fp8_dtype, False
        )
        k_quant_full, k_scale_full = current_workspace_manager().get_simultaneous(
            values_spec, scales_spec
        )
        from vllm.model_executor.kernels.attention.dsa.candidate_blocks import (
            apply_candidate_mask as _apply_candidate_mask,
        )
        from vllm.utils.deep_gemm import fp8_fp4_mqa_logits

        for chunk in prefill_metadata.chunks:
            cu_seqlen_ks = chunk.cu_seqlen_ks
            cu_seqlen_ke = chunk.cu_seqlen_ke
            k_quant = k_quant_full[: chunk.max_local_total_seq_lens]
            k_scale = k_scale_full[: chunk.max_local_total_seq_lens]
            if not chunk.skip_kv_gather and chunk.local_total_seq_lens > 0:
                ops.cp_gather_indexer_k_quant_cache(
                    kv_cache,
                    k_quant,
                    k_scale,
                    chunk.block_table,
                    chunk.local_cu_seq_lens,
                )
            q_slice = q_quant[chunk.token_start : chunk.token_end]
            topk_indices = topk_indices_buffer[
                chunk.token_start : chunk.token_end, :topk_tokens
            ]
            if chunk.local_total_seq_lens == 0 or q_slice.shape[0] == 0:
                topk_indices.fill_(-1)
                continue
            chunk_candidates = candidate_blocks[chunk.token_start : chunk.token_end]
            k_scale_cast = k_scale.view(torch.float32).squeeze(-1)
            used_fast = run_candidate_sparse_prefill_topk(
                q_slice=q_slice,
                k_quant=k_quant,
                k_scale=k_scale_cast,
                weights=weights[chunk.token_start : chunk.token_end],
                chunk_candidates=chunk_candidates,
                cu_seqlen_ks=cu_seqlen_ks,
                cu_seqlen_ke=cu_seqlen_ke,
                prefill_topk=topk_indices,
                topk_tokens=topk_tokens,
                candidate_block_size=candidate_block_size,
                local_total_seq_lens=int(chunk.local_total_seq_lens),
            )
            if not used_fast:
                logits, row_starts, row_ends = compute_prefill_mqa_logits_compat(
                    fp8_fp4_mqa_logits,
                    (q_slice, None),
                    (k_quant, k_scale_cast),
                    weights[chunk.token_start : chunk.token_end],
                    cu_seqlen_ks,
                    cu_seqlen_ke,
                    getattr(chunk, "max_seqlen_k", None),
                )
                _apply_candidate_mask(
                    logits,
                    row_starts,
                    row_ends,
                    chunk_candidates,
                    candidate_block_size,
                )
                ops.top_k_per_row_prefill(
                    logits,
                    torch.zeros_like(row_ends) if row_starts is None else row_starts,
                    row_ends,
                    topk_indices,
                    logits.shape[0],
                    logits.stride(0),
                    logits.stride(1),
                    topk_tokens,
                )
        if has_decode:
            saved_prefill = attn_meta.prefill
            saved_num_prefills = attn_meta.num_prefills
            attn_meta.prefill = None
            attn_meta.num_prefills = 0
            try:
                if has_pcp_shard:
                    return orig_sparse_attn_indexer(
                        hidden_states,
                        k_cache_prefix,
                        kv_cache,
                        q_quant,
                        q_scale,
                        k,
                        weights,
                        quant_block_size,
                        scale_fmt,
                        topk_tokens,
                        head_dim,
                        max_model_len,
                        total_seq_lens,
                        topk_indices_buffer,
                        True,  # skip_k_cache_insert (already inserted above)
                        use_pcp,
                        pcp_shard_decode_requests,
                        dense_mha_metadata_layer_name,
                        use_fp4_cache,
                        dcp_rank,
                        dcp_world_size,
                        cp_kv_cache_interleave_size,
                        True,  # skip_topk_buffer_clear (prefill rows already filled above)
                        candidate_blocks=candidate_blocks,
                        candidate_block_size=candidate_block_size,
                        candidate_write=candidate_write,
                        topk_backend=topk_backend,
                        **extra_kwargs,
                    )
                return orig_sparse_attn_indexer(
                    hidden_states,
                    k_cache_prefix,
                    kv_cache,
                    q_quant,
                    q_scale,
                    k,
                    weights,
                    quant_block_size,
                    scale_fmt,
                    topk_tokens,
                    head_dim,
                    max_model_len,
                    total_seq_lens,
                    topk_indices_buffer,
                    True,  # skip_k_cache_insert (already inserted above)
                    use_pcp,
                    dense_mha_metadata_layer_name,
                    use_fp4_cache,
                    dcp_rank,
                    dcp_world_size,
                    cp_kv_cache_interleave_size,
                    True,  # skip_topk_buffer_clear (prefill rows already filled above)
                    candidate_blocks,
                    candidate_block_size,
                    candidate_write,
                    topk_backend,
                )
            finally:
                attn_meta.prefill = saved_prefill
                attn_meta.num_prefills = saved_num_prefills
        return topk_indices_buffer

    def _patched_sparse_attn_indexer_v34(
        hidden_states: torch.Tensor,
        k_cache_prefix: Any,
        kv_cache: torch.Tensor,
        q_quant: torch.Tensor,
        q_scale: torch.Tensor | None,
        k: torch.Tensor | None,
        weights: torch.Tensor,
        quant_block_size: int,
        scale_fmt: str | None,
        topk_tokens: int,
        head_dim: int,
        max_model_len: int,
        total_seq_lens: int,
        topk_indices_buffer: torch.Tensor,
        skip_k_cache_insert: bool,
        use_pcp: bool,
        pcp_shard_decode_requests: bool,
        dense_mha_metadata_layer_name: Any,
        use_fp4_cache: bool = False,
        dcp_rank: int = 0,
        dcp_world_size: int = 1,
        cp_kv_cache_interleave_size: int = 1,
        skip_topk_buffer_clear: bool = False,
        candidate_blocks: torch.Tensor | None = None,
        candidate_block_size: int = 0,
        candidate_write: bool = False,
        topk_backend: str = "auto",
        **extra_kwargs: Any,
    ) -> torch.Tensor:
        return _run_candidate_mqa_core(
            (
                hidden_states,
                k_cache_prefix,
                kv_cache,
                q_quant,
                q_scale,
                k,
                weights,
                quant_block_size,
                scale_fmt,
                topk_tokens,
                head_dim,
                max_model_len,
                total_seq_lens,
                topk_indices_buffer,
                skip_k_cache_insert,
                use_pcp,
                pcp_shard_decode_requests,
                dense_mha_metadata_layer_name,
                use_fp4_cache,
                dcp_rank,
                dcp_world_size,
                cp_kv_cache_interleave_size,
                skip_topk_buffer_clear,
            ),
            {
                "candidate_blocks": candidate_blocks,
                "candidate_block_size": candidate_block_size,
                "candidate_write": candidate_write,
                "topk_backend": topk_backend,
                **extra_kwargs,
            },
            hidden_states=hidden_states,
            k_cache_prefix=k_cache_prefix,
            kv_cache=kv_cache,
            q_quant=q_quant,
            q_scale=q_scale,
            k=k,
            weights=weights,
            quant_block_size=quant_block_size,
            scale_fmt=scale_fmt,
            topk_tokens=topk_tokens,
            head_dim=head_dim,
            max_model_len=max_model_len,
            total_seq_lens=total_seq_lens,
            topk_indices_buffer=topk_indices_buffer,
            skip_k_cache_insert=skip_k_cache_insert,
            use_pcp=use_pcp,
            pcp_shard_decode_requests=pcp_shard_decode_requests,
            dense_mha_metadata_layer_name=dense_mha_metadata_layer_name,
            use_fp4_cache=use_fp4_cache,
            dcp_rank=dcp_rank,
            dcp_world_size=dcp_world_size,
            cp_kv_cache_interleave_size=cp_kv_cache_interleave_size,
            skip_topk_buffer_clear=skip_topk_buffer_clear,
            candidate_blocks=candidate_blocks,
            candidate_block_size=candidate_block_size,
            candidate_write=candidate_write,
            topk_backend=topk_backend,
            extra_kwargs=extra_kwargs,
        )

    def _patched_sparse_attn_indexer_v31(
        hidden_states: torch.Tensor,
        k_cache_prefix: Any,
        kv_cache: torch.Tensor,
        q_quant: torch.Tensor,
        q_scale: torch.Tensor | None,
        k: torch.Tensor | None,
        weights: torch.Tensor,
        quant_block_size: int,
        scale_fmt: str | None,
        topk_tokens: int,
        head_dim: int,
        max_model_len: int,
        total_seq_lens: int,
        topk_indices_buffer: torch.Tensor,
        skip_k_cache_insert: bool,
        use_pcp: bool,
        dense_mha_metadata_layer_name: Any,
        use_fp4_cache: bool = False,
        dcp_rank: int = 0,
        dcp_world_size: int = 1,
        cp_kv_cache_interleave_size: int = 1,
        skip_topk_buffer_clear: bool = False,
        candidate_blocks: torch.Tensor | None = None,
        candidate_block_size: int = 0,
        candidate_write: bool = False,
        topk_backend: str = "auto",
    ) -> torch.Tensor:
        return _run_candidate_mqa_core(
            (
                hidden_states,
                k_cache_prefix,
                kv_cache,
                q_quant,
                q_scale,
                k,
                weights,
                quant_block_size,
                scale_fmt,
                topk_tokens,
                head_dim,
                max_model_len,
                total_seq_lens,
                topk_indices_buffer,
                skip_k_cache_insert,
                use_pcp,
                dense_mha_metadata_layer_name,
                use_fp4_cache,
                dcp_rank,
                dcp_world_size,
                cp_kv_cache_interleave_size,
                skip_topk_buffer_clear,
                candidate_blocks,
                candidate_block_size,
                candidate_write,
                topk_backend,
            ),
            {},
            hidden_states=hidden_states,
            k_cache_prefix=k_cache_prefix,
            kv_cache=kv_cache,
            q_quant=q_quant,
            q_scale=q_scale,
            k=k,
            weights=weights,
            quant_block_size=quant_block_size,
            scale_fmt=scale_fmt,
            topk_tokens=topk_tokens,
            head_dim=head_dim,
            max_model_len=max_model_len,
            total_seq_lens=total_seq_lens,
            topk_indices_buffer=topk_indices_buffer,
            skip_k_cache_insert=skip_k_cache_insert,
            use_pcp=use_pcp,
            pcp_shard_decode_requests=False,
            dense_mha_metadata_layer_name=dense_mha_metadata_layer_name,
            use_fp4_cache=use_fp4_cache,
            dcp_rank=dcp_rank,
            dcp_world_size=dcp_world_size,
            cp_kv_cache_interleave_size=cp_kv_cache_interleave_size,
            skip_topk_buffer_clear=skip_topk_buffer_clear,
            candidate_blocks=candidate_blocks,
            candidate_block_size=candidate_block_size,
            candidate_write=candidate_write,
            topk_backend=topk_backend,
            extra_kwargs={},
        )

    _patched_sparse_attn_indexer: Callable[..., torch.Tensor] = (
        _patched_sparse_attn_indexer_v34 if has_pcp_shard else _patched_sparse_attn_indexer_v31
    )

    sai.sparse_attn_indexer = _patched_sparse_attn_indexer
    # Also update the registered custom op implementation so torch.ops.vllm.sparse_attn_indexer uses it
    try:
        orig_fwd = sai.SparseAttnIndexer.forward_cuda

        def _fwd_cuda_with_cand_mqa(
            self,
            hidden_states: torch.Tensor,
            q_quant: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
            k: torch.Tensor | None,
            weights: torch.Tensor,
        ) -> torch.Tensor:
            if (
                not self.use_fp4_cache
                and not self.use_pcp
                and self.dcp_world_size == 1
                and self.candidate_blocks is not None
                and not self.candidate_write
                and self.candidate_block_size == 8
                and self.head_dim == 128
                and not torch.cuda.is_current_stream_capturing()
            ):
                q_vals, q_sc = (q_quant[0], q_quant[1]) if isinstance(q_quant, tuple) else (q_quant, None)
                return call_sparse_attn_indexer_compat(
                    _patched_sparse_attn_indexer,
                    self,
                    hidden_states,
                    q_vals,
                    q_sc,
                    k,
                    weights,
                )
            return orig_fwd(self, hidden_states, q_quant, k, weights)

        if not getattr(sai.SparseAttnIndexer, "_zstep_sm120_dsa_patched", False):
            sai.SparseAttnIndexer.forward_cuda = _fwd_cuda_with_cand_mqa
            if model is not None:
                rebound = 0
                for mod in model.modules():
                    if isinstance(mod, sai.SparseAttnIndexer):
                        mod._forward_method = types.MethodType(_fwd_cuda_with_cand_mqa, mod)
                        rebound += 1
                _LOG.info(
                    "zstep_sm120_candidate_mqa: rebound %d SparseAttnIndexer modules",
                    rebound,
                )
    except Exception as exc:
        _LOG.warning("Failed to hook SparseAttnIndexer.forward_cuda for candidate MQA: %s", exc)

    sai._zstep_sm120_candidate_mqa_patched = True
    return True
