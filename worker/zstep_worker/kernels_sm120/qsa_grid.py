# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""SM120 Block-4 QSA score grid and bounded workspace planning."""

from __future__ import annotations

QSA_PREFILL_SCORE_TILE_ROWS: int = 256


def compute_qsa_score_workspace_rows(
    max_step_tokens: int,
    decode_capacity: int,
    *,
    prefill_tile_rows: int = QSA_PREFILL_SCORE_TILE_ROWS,
) -> int:
    """Compute bounded row count for `qsa_scores_buf` (`[rows, max_blocks_per_seq]` FP32).

    Decode/verify requires at least `decode_capacity` contiguous rows for single-launch CUDA
    Graphs, while long-context prefill tiles `Score -> Top-512` across `prefill_tile_rows`
    (default 256) instead of allocating full `max_step_tokens` rows (saving 937.5 MiB/GPU at
    256K / `max_step_tokens=4096`).
    """
    mt = max(1, int(max_step_tokens))
    dc = max(1, int(decode_capacity))
    tile = max(16, int(prefill_tile_rows))
    return max(dc, min(mt, tile))


def decode_score_splits(rows: int, score_capacity: int) -> int:
    """Select Split-K blocks for `_qsa_score_decode_splitk_kernel` using static capture shape."""
    if rows == 4 and score_capacity >= 16384:
        return 128
    return 64 if rows <= 4 else 32


def prefill_score_splits(rows: int, max_kv_len: int) -> int:
    """Select Split-K blocks for `_qsa_score_prefill_tiled_kernel`."""
    if rows >= 4096 and 0 < max_kv_len <= 65536:
        return 16
    return 32
