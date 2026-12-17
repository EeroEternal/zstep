# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

import pytest

from zstep_worker.kernels_sm120.verify_workspace import plan_verify_workspace


@pytest.mark.parametrize("depth", [1, 2, 3, 4])
@pytest.mark.parametrize("limit", [16, 32, 128, 4096])
@pytest.mark.parametrize("buckets", [[], [1], [1, 2, 4], [1, 2, 4, 8, 16]])
def test_verify_workspace_dispatch(depth, limit, buckets):
    calls = []

    def allocate(n):
        calls.append(n)
        return n

    plan = plan_verify_workspace(
        allocate, buckets=buckets, depth=depth, max_rows=limit, default=limit
    )
    rows = max(buckets, default=0) * (1 + depth)
    assert calls == ([rows] if 8 < rows < limit else [])
    for n in range(1, limit + 1):
        assert plan.select(n, is_verify=False, default=limit) == limit
        actual = plan.select(n, is_verify=True, default=limit)
        assert actual == (rows if 8 < n <= rows < limit else limit)
        assert actual >= n
