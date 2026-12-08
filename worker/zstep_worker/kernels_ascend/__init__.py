# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""Huawei Ascend 910C (thin `aclrt` runtime + Ascend C AOT kernels) for zstep."""

from __future__ import annotations

from typing import Any

__all__ = [
    "AscendCapabilities",
    "AscendHcclCollectives",
    "AscendOpDispatchTable",
    "AscendThinRuntime",
    "FileP2pBootstrap",
    "NpuArenaAllocator",
    "NpuBuffer",
    "get_ascend_op_dispatch",
    "get_ascend_ops_extension",
    "is_ascendc_available",
    "parse_cann_major_version",
    "probe_ascend_capabilities",
    "probe_ascend_op_dispatch",
]


def __getattr__(name: str) -> Any:
    if name in ("get_ascend_op_dispatch", "get_ascend_ops_extension", "is_ascendc_available"):
        from zstep_worker.kernels_ascend import dsv41_ascend_ops

        return getattr(dsv41_ascend_ops, name)
    if name in ("AscendOpDispatchTable", "probe_ascend_op_dispatch"):
        from zstep_worker.kernels_ascend import op_dispatch

        return getattr(op_dispatch, name)
    if name == "AscendHcclCollectives":
        from zstep_worker.kernels_ascend.hccl_collectives import AscendHcclCollectives

        return AscendHcclCollectives
    if name in (
        "AscendCapabilities",
        "AscendThinRuntime",
        "FileP2pBootstrap",
        "NpuArenaAllocator",
        "NpuBuffer",
        "parse_cann_major_version",
        "probe_ascend_capabilities",
    ):
        from zstep_worker.kernels_ascend import aclrt_runtime

        return getattr(aclrt_runtime, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
