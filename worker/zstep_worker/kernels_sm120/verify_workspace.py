# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""Keep Verify workspace geometry independent of the prefill token budget."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Generic, TypeVar

_W = TypeVar("_W")


@dataclass(frozen=True, slots=True)
class VerifyWorkspace(Generic[_W]):
    capacity: int
    storage: _W

    def select(self, rows: int, *, is_verify: bool, default: _W) -> _W:
        return self.storage if is_verify and 8 < rows <= self.capacity else default


def plan_verify_workspace(
    allocate: Callable[[int], _W],
    *,
    buckets: Sequence[int],
    depth: int,
    max_rows: int,
    default: _W,
) -> VerifyWorkspace[_W]:
    capacity = max(buckets, default=0) * (depth + 1)
    # The direct-micro kernel owns up to eight rows. Full steps already fit the default.
    if not 8 < capacity < max_rows:
        return VerifyWorkspace(0, default)
    return VerifyWorkspace(capacity, allocate(capacity))
