# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""SM120 GPU Lossless Multi-Plane KV-Cache rANS Codec & re-exports of `kv_lossless_codec`."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from torch.utils.cpp_extension import load_inline

from zstep_worker.kv_lossless_codec import (
    KV_PKT_MAGIC as KV_PKT_MAGIC,
    KvCodecStats as KvCodecStats,
    decode_lossless_kv_packet as decode_lossless_kv_packet,
    encode_lossless_kv_packet as encode_lossless_kv_packet,
    split_kv_planes_host as split_kv_planes_host,
    unsplit_kv_planes_host as unsplit_kv_planes_host,
)

_CSRC_DIR = Path(__file__).resolve().parent / "csrc"
_CPP_SOURCE: str = (_CSRC_DIR / "kv_rans_codec.cpp").read_text(encoding="utf-8")
_CUDA_SOURCE: str = (_CSRC_DIR / "kv_rans_codec_kernels.cu").read_text(encoding="utf-8")

_EXTENSION: Any = None


def get_kv_rans_codec_extension() -> Any:
    """Build or load the SM120 GPU lossless rANS + Page-Split CUDA extension."""
    global _EXTENSION
    if _EXTENSION is None:
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0")
        _EXTENSION = load_inline(
            name="zstep_kv_rans_codec_sm120_v1_ext",
            cpp_sources=[_CPP_SOURCE],
            cuda_sources=[_CUDA_SOURCE],
            functions=[
                "kv_rans_slot_stride",
                "launch_kv_page_split",
                "launch_kv_rans32_encode",
                "launch_kv_rans32_decode",
            ],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_120,code=sm_120"],
            with_cuda=True,
            verbose=False,
        )
    return _EXTENSION
