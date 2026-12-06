# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""Shared lossless 4-stream widening primitive (`hc4.widen_streams_4x`).

Shared outer prologue across 4-stream Hyper-Connection models (`DeepSeek-V4.1` `H=5120`,
`Qwen4` `H=2048`, `Hy4-flash` `H=3072`), while keeping each model's distinct stream-mixing
algebra (`mHC` Sinkhorn vs `Qwen4` low-rank gated HC vs `Hy4` `iHC`) in its own Ring-0 kernel.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _widen_streams_4x_kernel(
    embed_ptr,
    out_ptr,
    stride_in_row,
    stride_out_row,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < HIDDEN_SIZE
    x = tl.load(embed_ptr + row * stride_in_row.to(tl.int64) + cols, mask=mask, other=0.0)
    out_base = out_ptr + row * stride_out_row.to(tl.int64)
    for b in tl.static_range(0, 4):
        tl.store(out_base + b * HIDDEN_SIZE + cols, x, mask=mask)


def widen_streams_4x(
    embed: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Broadcast `[rows, H]` token embeddings into `[rows, 4 * H]` (or `[rows, 4, H]`)."""
    rows, hidden_size = embed.shape
    if out is None:
        out = torch.empty((rows, 4 * hidden_size), device=embed.device, dtype=embed.dtype)
    out_2d = out.view(rows, 4 * hidden_size)
    if rows > 0:
        block_h = triton.next_power_of_2(hidden_size)
        _widen_streams_4x_kernel[(rows,)](
            embed,
            out_2d,
            embed.stride(0),
            out_2d.stride(0),
            HIDDEN_SIZE=hidden_size,
            BLOCK_H=block_h,
            num_warps=8,
        )
    return out
