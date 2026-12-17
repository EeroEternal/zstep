# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""Exact batch sizes for the batched draft front, within the graph budget."""

from collections.abc import Sequence


def front_batches(buckets: Sequence[int], depth: int, row_limit: int) -> list[int]:
    remaining = 64
    batches: list[int] = []
    for n in buckets:
        cost = min(row_limit, n * (depth + 1)) - n + 1
        if not 0 < cost <= remaining:
            break
        batches.append(n)
        remaining -= cost

    # Keep the full original bucket ranges first. Tail batches reuse the larger
    # bucket's autoregressive graph, so only the exact front needs capturing.
    for n in range(2, max(batches, default=1)):
        if n in buckets:
            continue
        cost = min(row_limit, n * (depth + 1)) - n + 1
        if 0 < cost <= remaining:
            batches.append(n)
            remaining -= cost
    return batches
