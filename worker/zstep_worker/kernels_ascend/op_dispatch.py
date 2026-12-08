# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""Per-operator runtime capability probing and dispatch table for Ascend 910C.

Probes vendor operator availability (`torch_npu` / `cann_ops_transformer`) and
signature compatibility once at startup, selecting per-op backends automatically:
- On CANN 9.2/9.3+ (`no_aclnn=False`): keeps fast `aclnn` / `MegaMoE` / `FIA`
  paths with zero performance regression.
- On older CANN 8.x / 9.1 installations (`no_aclnn=False`, zero env config):
  automatically falls back per-operator to self-contained AOT Ascend C kernels
  whenever a vendor op or required keyword argument (e.g. `pertoken_scale`,
  `limit`, `rotary_mode`, `sparse_mode`) is absent.
- With `ZSTEP_ASCEND_NO_ACLNN=1` (`no_aclnn=True`): forces self-contained AOT
  Ascend C across all covered operators without importing `torch_npu`.
"""

from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass
import importlib.util
import inspect
import sys
from typing import Any, Literal

OpBackend3 = Literal["aclnn", "ascendc", "torch"]
OpBackend2 = Literal["aclnn", "ascendc"]

_UNSET: Any = object()


def _has_callable(mod: Any, name: str) -> bool:
    if mod is None:
        return False
    return callable(getattr(mod, name, None))


def _ext_supports(ext: Any, method_name: str) -> bool:
    if ext is None:
        return False
    fn = getattr(ext, method_name, None)
    if callable(fn):
        with suppress(Exception):
            return bool(fn())
    return False


def _op_supports_kwarg(fn: Any, kwarg: str) -> bool:
    """Return True if `fn` accepts `kwarg` (checks PyTorch C++ `_schema` first, then `inspect`)."""
    if fn is None:
        return False

    # PyTorch OpOverload / OpOverloadPacket exposes authoritative C++ FunctionSchema.
    for candidate in (fn, getattr(fn, "default", None)):
        schema = getattr(candidate, "_schema", None)
        args = getattr(schema, "arguments", None)
        if args is not None:
            return any(getattr(arg, "name", None) == kwarg for arg in args)

    try:
        sig = inspect.signature(fn)
    except (ValueError, TypeError):
        # Opaque C builtin without schema or Python signature: conservatively assume supported.
        return True

    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == kwarg:
            return True
    return False


@dataclass(frozen=True)
class AscendOpDispatchTable:
    """Immutable per-operator dispatch decisions probed once at startup."""

    no_aclnn_forced: bool
    has_torch_npu: bool
    has_aot_ext: bool
    rmsnorm: OpBackend3
    swiglu_limited: OpBackend3
    dynamic_quant: OpBackend3
    dense_bf16_gemm: OpBackend2
    dense_w8a8_gemm: OpBackend3
    rope_large: OpBackend2
    nz_format_cast: bool
    mega_moe: bool
    grouped_matmul: bool
    grouped_matmul_swiglu_quant: bool
    fia_attn: bool
    fia_sparse_mode: bool
    chunk_gdn: bool

    def format_summary(self) -> str:
        return (
            f"no_aclnn={int(self.no_aclnn_forced)} aot={int(self.has_aot_ext)} "
            f"rmsnorm={self.rmsnorm} swiglu={self.swiglu_limited} "
            f"dynquant={self.dynamic_quant} bf16_gemm={self.dense_bf16_gemm} "
            f"w8a8_gemm={self.dense_w8a8_gemm} rope={self.rope_large} "
            f"nz={int(self.nz_format_cast)} mega_moe={int(self.mega_moe)} "
            f"gmm={int(self.grouped_matmul)} "
            f"gmm_swiq={int(self.grouped_matmul_swiglu_quant)} "
            f"fia={int(self.fia_attn)} fia_sparse={int(self.fia_sparse_mode)} "
            f"chunk_gdn={int(self.chunk_gdn)}"
        )


def probe_ascend_op_dispatch(
    *,
    no_aclnn: bool = False,
    torch_npu_mod: Any = _UNSET,
    aot_ext: Any = _UNSET,
    has_cann_mega_moe: bool | None = None,
) -> AscendOpDispatchTable:
    """Probe per-operator Ascend capabilities and return an immutable dispatch table."""
    forced = bool(no_aclnn)

    if torch_npu_mod is _UNSET:
        tn: Any = None
        if not forced:
            if "torch_npu" in sys.modules:
                tn = sys.modules["torch_npu"]
            elif importlib.util.find_spec("torch_npu") is not None:
                with suppress(Exception):
                    import torch_npu as _imported_tn

                    tn = _imported_tn
    else:
        tn = torch_npu_mod

    if aot_ext is _UNSET:
        ext: Any = None
        if importlib.util.find_spec("torch") is not None:
            with suppress(Exception):
                from zstep_worker.kernels_ascend.dsv41_ascend_ops import (
                    get_ascend_ops_extension,
                )

                ext = get_ascend_ops_extension()
    else:
        ext = aot_ext

    if has_cann_mega_moe is None:
        mega_pkg = (not forced) and (importlib.util.find_spec("cann_ops_transformer") is not None)
    else:
        mega_pkg = (not forced) and bool(has_cann_mega_moe)

    has_tn = tn is not None
    has_ext = ext is not None

    # 1. RMSNorm
    if not forced and _has_callable(tn, "npu_rms_norm"):
        rmsnorm: OpBackend3 = "aclnn"
    elif _ext_supports(ext, "has_rmsnorm_bf16"):
        rmsnorm = "ascendc"
    else:
        rmsnorm = "torch"

    # 2. Clamped SwiGLU
    if (
        not forced
        and _has_callable(tn, "npu_clipped_swiglu")
        and _op_supports_kwarg(tn.npu_clipped_swiglu, "limit")
    ):
        swiglu_limited: OpBackend3 = "aclnn"
    elif _ext_supports(ext, "has_swiglu_limited_bf16"):
        swiglu_limited = "ascendc"
    else:
        swiglu_limited = "torch"

    # 3. Per-row Dynamic INT8 Quantization
    if not forced and _has_callable(tn, "npu_dynamic_quant"):
        dynamic_quant: OpBackend3 = "aclnn"
    elif _ext_supports(ext, "has_dynamic_quant_i8"):
        dynamic_quant = "ascendc"
    else:
        dynamic_quant = "torch"

    # 4. Dense BF16 GEMM / BMM
    if (forced or not has_tn) and _ext_supports(ext, "has_cube_bf16_gemm"):
        dense_bf16_gemm: OpBackend2 = "ascendc"
    else:
        dense_bf16_gemm = "aclnn"

    # 5. Dense W8A8 Quantized MatMul (requires per-token dynamic scaling support)
    if (
        not forced
        and _has_callable(tn, "npu_quant_matmul")
        and _op_supports_kwarg(tn.npu_quant_matmul, "pertoken_scale")
    ):
        dense_w8a8_gemm: OpBackend3 = "aclnn"
    elif _ext_supports(ext, "has_mix_w8a8_gemm"):
        dense_w8a8_gemm = "ascendc"
    else:
        dense_w8a8_gemm = "torch"

    # 6. Large-prefill Interleaved RoPE
    if (
        not forced
        and _has_callable(tn, "npu_rotary_mul")
        and _op_supports_kwarg(tn.npu_rotary_mul, "rotary_mode")
    ):
        rope_large: OpBackend2 = "aclnn"
    else:
        rope_large = "ascendc"

    # 7. Optional vendor format / MoE / Attention / GDN acceleration ops
    nz_format_cast = (not forced) and _has_callable(tn, "npu_format_cast")
    grouped_matmul = (
        (not forced)
        and _has_callable(tn, "npu_grouped_matmul")
        and _has_callable(tn, "npu_moe_init_routing_v2")
    )
    grouped_matmul_swiglu_quant = grouped_matmul and _has_callable(
        tn, "npu_grouped_matmul_swiglu_quant"
    )
    fia_attn = (not forced) and _has_callable(tn, "npu_fused_infer_attention_score")
    fia_sparse_mode = fia_attn and _op_supports_kwarg(
        tn.npu_fused_infer_attention_score, "sparse_mode"
    )
    chunk_gdn = (not forced) and _has_callable(tn, "npu_chunk_gated_delta_rule")

    return AscendOpDispatchTable(
        no_aclnn_forced=forced,
        has_torch_npu=has_tn,
        has_aot_ext=has_ext,
        rmsnorm=rmsnorm,
        swiglu_limited=swiglu_limited,
        dynamic_quant=dynamic_quant,
        dense_bf16_gemm=dense_bf16_gemm,
        dense_w8a8_gemm=dense_w8a8_gemm,
        rope_large=rope_large,
        nz_format_cast=nz_format_cast,
        mega_moe=mega_pkg,
        grouped_matmul=grouped_matmul,
        grouped_matmul_swiglu_quant=grouped_matmul_swiglu_quant,
        fia_attn=fia_attn,
        fia_sparse_mode=fia_sparse_mode,
        chunk_gdn=chunk_gdn,
    )
