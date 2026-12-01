# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""Centralized vLLM compatibility adapter and dependency boundary for `zstep_worker`.

Only `DeepSeekV41StepRunner` (SM120) and its SM120 DeepSeek-V4.1 kernel/drafter helpers
rely on vLLM internals (model loader, forward context, workspace manager, and SM120 page
alignment patches). All other runners (`Qwen35MoeStepRunner`, `DeepSeekV41SailStepRunner`,
`Qwen4ExpSailStepRunner`) and core runtime modules (`shm_bridge`, `runtime_loop`, `sampler`)
are strictly vLLM-free and guarded by `worker/tests/test_hotpath_ast_guards.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib
from importlib import metadata as importlib_metadata
from typing import Any

#: Pinned vLLM release verified with `DeepSeekV41StepRunner` on SM120.
TESTED_VLLM_VERSION: str = "0.31.0"

#: Explicit allowlist of `zstep_worker` modules permitted to import `vllm` internals.
#: Enforced statically by `worker/tests/test_hotpath_ast_guards.py`.
ALLOWED_VLLM_IMPORT_FILES: frozenset[str] = frozenset(
    {
        "vllm_compat.py",
        "models/deepseek_v41.py",
        "models/_deepseek_v41_vllm_patches.py",
        "kernels_sm120/b12x_dsv41.py",
        "kernels_sm120/candidate_mqa.py",
        "kernels_sail/dsv41_sail_ops.py",
    }
)


@dataclass(frozen=True)
class VllmSymbolSpec:
    """One audited vLLM internal module/symbol dependency."""

    module: str
    symbols: tuple[str, ...]
    purpose: str
    required_by: tuple[str, ...]


#: Complete inventory of vLLM internal APIs used by `zstep_worker` (Issue #106 P0-A).
VLLM_DEPENDENCY_INVENTORY: tuple[VllmSymbolSpec, ...] = (
    VllmSymbolSpec(
        module="vllm.config",
        symbols=("CUDAGraphMode", "set_current_vllm_config", "get_current_vllm_config"),
        purpose="Model config context and CUDA Graph mode enum",
        required_by=("DeepSeekV41StepRunner",),
    ),
    VllmSymbolSpec(
        module="vllm.forward_context",
        symbols=("set_forward_context", "get_forward_context", "in_piecewise_cudagraph"),
        purpose="Attention/workspace forward context scoping",
        required_by=("DeepSeekV41StepRunner",),
    ),
    VllmSymbolSpec(
        module="vllm.v1.worker.workspace",
        symbols=("init_workspace_manager", "current_workspace_manager", "lock_workspace"),
        purpose="FlashInfer/DSA scratch workspace allocation",
        required_by=("DeepSeekV41StepRunner",),
    ),
    VllmSymbolSpec(
        module="vllm.distributed",
        symbols=(
            "init_distributed_environment",
            "initialize_model_parallel",
            "tensor_model_parallel_all_reduce",
        ),
        purpose="TP/PP process group setup for DeepSeek-V4.1 model weights",
        required_by=("DeepSeekV41StepRunner",),
    ),
    VllmSymbolSpec(
        module="vllm.model_executor.model_loader",
        symbols=("get_model",),
        purpose="Real-weight DeepSeek-V4.1 checkpoint loading",
        required_by=("DeepSeekV41StepRunner",),
    ),
    VllmSymbolSpec(
        module="vllm.models.deepseek_v41.attention",
        symbols=("DeepseekV4IndexerCache",),
        purpose="SM120 64-token page & 512B TMA alignment patch",
        required_by=("DeepSeekV41StepRunner",),
    ),
    VllmSymbolSpec(
        module="vllm.models.deepseek_v41.nvidia.flashinfer_sparse",
        symbols=("DeepseekV4FlashInferSM120Attention",),
        purpose="SM120 sparse attention page alignment patch",
        required_by=("DeepSeekV41StepRunner",),
    ),
    VllmSymbolSpec(
        module="vllm.v1.attention.backends.mla.sparse_swa",
        symbols=("DeepseekV4SWACache",),
        purpose="SM120 SWA 64-token page & zero-init bind patch",
        required_by=("DeepSeekV41StepRunner",),
    ),
)


class VllmCompatError(RuntimeError):
    """Raised when a required vLLM compatibility symbol or version is unavailable."""


@dataclass(frozen=True)
class VllmRuntimeProbe:
    """Result of probing the installed vLLM runtime without importing heavy GPU modules."""

    installed: bool
    version: str | None
    matches_tested: bool
    tested_version: str = TESTED_VLLM_VERSION
    missing_symbols: tuple[str, ...] = ()

    def summary(self) -> str:
        if not self.installed:
            return f"vllm=not-installed (tested={self.tested_version})"
        status = "matched" if self.matches_tested else f"DRIFT(tested={self.tested_version})"
        missing = f", missing={len(self.missing_symbols)}" if self.missing_symbols else ""
        return f"vllm={self.version} [{status}{missing}]"


def probe_vllm_runtime(*, verify_symbols: bool = False) -> VllmRuntimeProbe:
    """Inspect installed `vllm` metadata (and optionally verify internal symbol presence)."""
    try:
        version = importlib_metadata.version("vllm")
    except importlib_metadata.PackageNotFoundError:
        return VllmRuntimeProbe(
            installed=False,
            version=None,
            matches_tested=False,
        )

    missing: list[str] = []
    if verify_symbols:
        for spec in VLLM_DEPENDENCY_INVENTORY:
            try:
                mod = importlib.import_module(spec.module)
            except Exception:
                missing.append(spec.module)
                continue
            for sym in spec.symbols:
                if not hasattr(mod, sym):
                    missing.append(f"{spec.module}.{sym}")

    return VllmRuntimeProbe(
        installed=True,
        version=version,
        matches_tested=(version == TESTED_VLLM_VERSION),
        missing_symbols=tuple(missing),
    )


def require_vllm_symbol(module_name: str, symbol_name: str) -> Any:
    """Import one symbol from vLLM with a clear compatibility error on drift."""
    try:
        mod = importlib.import_module(module_name)
    except Exception as exc:
        raise VllmCompatError(
            f"failed to import vLLM compatibility module `{module_name}` "
            f"(tested with vllm=={TESTED_VLLM_VERSION}): {exc}"
        ) from exc
    if not hasattr(mod, symbol_name):
        raise VllmCompatError(
            f"vLLM compatibility symbol `{module_name}.{symbol_name}` is missing "
            f"(tested with vllm=={TESTED_VLLM_VERSION}); update zstep_worker.vllm_compat"
        )
    return getattr(mod, symbol_name)


def get_forward_context_api() -> tuple[Any, Any]:
    """Return `(CUDAGraphMode, set_forward_context)` from the vLLM compatibility layer."""
    cuda_graph_mode = require_vllm_symbol("vllm.config", "CUDAGraphMode")
    set_forward_context = require_vllm_symbol("vllm.forward_context", "set_forward_context")
    return cuda_graph_mode, set_forward_context
