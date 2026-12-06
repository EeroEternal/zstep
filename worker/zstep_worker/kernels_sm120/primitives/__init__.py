# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""Shared, Ring-0-pinned SM120 operator primitives across model families.

Each module implements a mathematically exact `PrimitiveAlgebraId` contract with:
- 64-bit (`tl.int64`) global pointer arithmetic on all runtime row/page/expert indices;
- Static shape-bucket specialization (zero `Triton runtime autotuning`, zero host syncs);
- Strict separation of non-equivalent algebras (e.g. Gemma `(1 + w)` FP32 RMSNorm vs
  T5 `bf16(norm) * w` RMSNorm; `mHC` vs `Qwen4-HC` vs `iHC` kept separate).
"""

from __future__ import annotations

import importlib

from zstep_worker.kernels_sm120.primitives.manifest import REGISTERED_PRIMITIVES

_SUBMODULES: frozenset[str] = frozenset(
    {
        "fp8_block128_gemm",
        "manifest",
        "mla_absorbed",
        "rmsnorm",
        "rope",
        "stream_widen",
    }
)

__all__ = [
    "REGISTERED_PRIMITIVES",
    "fp8_block128_gemm",
    "manifest",
    "mla_absorbed",
    "rmsnorm",
    "rope",
    "stream_widen",
    "watched_primitive_triton_kernels",
]


def watched_primitive_triton_kernels() -> list[tuple[str, object]]:
    """Return shared SM120 Triton kernels monitored for zero runtime recompilations."""
    from zstep_worker.kernels_sm120.primitives import (
        fp8_block128_gemm,
        mla_absorbed,
        rmsnorm,
        rope,
        stream_widen,
    )

    return [
        ("prim_rmsnorm_gemma", rmsnorm._rmsnorm_gemma_unit_offset_kernel),
        ("prim_fused_add_rmsnorm_gemma", rmsnorm._fused_add_rmsnorm_gemma_unit_offset_kernel),
        ("prim_grouped_rmsnorm_gemma", rmsnorm._grouped_rmsnorm_gemma_unit_offset_kernel),
        ("prim_rmsnorm_t5", rmsnorm._rmsnorm_t5_bf16_mul_kernel),
        ("prim_fused_add_rmsnorm_t5", rmsnorm._fused_add_rmsnorm_t5_bf16_mul_kernel),
        ("prim_widen_4x", stream_widen._widen_streams_4x_kernel),
        ("prim_rope_interleaved", rope._interleaved_rope_fp32_kernel),
        ("prim_rope_neox", rope._neox_half_rotary_fp32_kernel),
        ("prim_fp8_quant_128", fp8_block128_gemm._quantize_act_fp8_per_token_128_kernel),
        ("prim_fp8_b128_gemm", fp8_block128_gemm._fp8_block128_matmul_kernel),
        ("prim_fp8_b128_moe_gemv", fp8_block128_gemm._grouped_moe_fp8_block128_gemv_kernel),
        ("prim_mla_write_kv", mla_absorbed._write_mla_kv_cache_kernel),
        ("prim_mla_absorbed_decode", mla_absorbed._paged_mla_absorbed_decode_kernel),
    ]


def __getattr__(name: str):
    if name in _SUBMODULES:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
