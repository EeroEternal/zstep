# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""ModelOpt MXFP8 dense projections for mixed-precision Qwen4 checkpoints."""

import torch


def decode_mxfp8(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Expand E8M0 block scales before TP slicing (80 columns can straddle blocks)."""
    if weight.ndim != 2 or weight.dtype != torch.float8_e4m3fn:
        raise ValueError("MXFP8 requires a rank-2 E4M3 matrix")
    rows, cols = weight.shape
    if cols % 32 or scale.shape != (rows, cols // 32) or scale.dtype != torch.uint8:
        raise ValueError("MXFP8 requires one U8 E8M0 scale per 32 columns")
    if (scale == 255).any():
        raise ValueError("MXFP8 E8M0 scale contains NaN")
    factors = torch.exp2(scale.float() - 127.0)
    return (weight.float().view(rows, cols // 32, 32) * factors.unsqueeze(-1)).view(
        rows, cols
    ).bfloat16()
