# Copyright (c) 2026 zstep Contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Explicit real-weight model runners and orthogonal `(backend, model_type)` dispatch."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from zstep_worker.env_config import WorkerRuntimeConfig

SUPPORTED_MODEL_BACKENDS: dict[tuple[str, str], str] = {
    ("sm120", "deepseek_v41"): "DeepSeekV41StepRunner",
    ("sm120", "qwen3_5_moe_text"): "Qwen35MoeStepRunner",
    ("sm120", "qwen35_moe"): "Qwen35MoeStepRunner",
    ("sail", "deepseek_v41"): "DeepSeekV41SailStepRunner",
    ("sail", "qwen4_exp"): "Qwen4ExpSailStepRunner",
    ("sail", "qwen4_exp_text"): "Qwen4ExpSailStepRunner",
}

__all__ = [
    "DeepSeekV41SailStepRunner",
    "DeepSeekV41StepRunner",
    "Qwen35MoeStepRunner",
    "Qwen4ExpSailStepRunner",
    "SUPPORTED_MODEL_BACKENDS",
    "instantiate_step_runner",
    "resolve_step_runner_spec",
]


def resolve_step_runner_spec(
    model_type: str,
    runtime_config: WorkerRuntimeConfig,
    *,
    device_capability: tuple[int, int] | None = None,
) -> tuple[str, str]:
    """Resolve `(backend_kind, runner_class_name)` with explicit capability boundaries."""
    use_sail = runtime_config.is_sail_backend(device_capability)
    backend_kind = "sail" if use_sail else "sm120"
    if backend_kind == "sail":
        if model_type == "deepseek_v41":
            return ("sail", "DeepSeekV41SailStepRunner")
        if model_type in ("qwen4_exp", "qwen4_exp_text"):
            return ("sail", "Qwen4ExpSailStepRunner")
        raise RuntimeError(
            f"SAIL backend does not support model_type={model_type!r} "
            "(supported on T-Head PPU-ZW810E: 'deepseek_v41', 'qwen4_exp')"
        )

    if model_type == "deepseek_v41":
        return ("sm120", "DeepSeekV41StepRunner")
    return ("sm120", "Qwen35MoeStepRunner")


def instantiate_step_runner(
    *,
    model_type: str,
    model_dir: Path,
    rank: int,
    bridge: object,
    dist_init_file: str,
    allreduce_name: str,
    allreduce_blocks: int,
    allreduce_threads: int,
    num_kv_pages: int,
    runtime_config: WorkerRuntimeConfig,
    device_capability: tuple[int, int] | None = None,
) -> object:
    backend_kind, cls_name = resolve_step_runner_spec(
        model_type, runtime_config, device_capability=device_capability
    )
    runner_cls = __getattr__(cls_name)
    common_kwargs = {
        "model_dir": model_dir,
        "rank": rank,
        "bridge": bridge,
        "dist_init_file": dist_init_file,
        "allreduce_name": allreduce_name,
        "allreduce_blocks": allreduce_blocks,
        "allreduce_threads": allreduce_threads,
        "num_kv_pages": num_kv_pages,
    }
    if backend_kind == "sail":
        return runner_cls(**common_kwargs, runtime_config=runtime_config)
    return runner_cls(**common_kwargs)


def __getattr__(name: str):
    if name == "DeepSeekV41StepRunner":
        from zstep_worker.models.deepseek_v41 import DeepSeekV41StepRunner

        return DeepSeekV41StepRunner
    if name == "DeepSeekV41SailStepRunner":
        from zstep_worker.models.deepseek_v41_sail import DeepSeekV41SailStepRunner

        return DeepSeekV41SailStepRunner
    if name == "Qwen35MoeStepRunner":
        from zstep_worker.models.qwen35_moe import Qwen35MoeStepRunner

        return Qwen35MoeStepRunner
    if name == "Qwen4ExpSailStepRunner":
        from zstep_worker.models.qwen4_exp_sail import Qwen4ExpSailStepRunner

        return Qwen4ExpSailStepRunner
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
