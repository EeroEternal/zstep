# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""Huawei Ascend 910C (`torch_npu` + Ascend C + HCCL) kernels for zstep."""

from __future__ import annotations

from zstep_worker.kernels_ascend.dsv41_ascend_ops import (
    get_ascend_ops_extension,
    is_ascendc_available,
)
from zstep_worker.kernels_ascend.hccl_collectives import AscendHcclCollectives

__all__ = [
    "AscendHcclCollectives",
    "get_ascend_ops_extension",
    "is_ascendc_available",
]
