# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""SWA page identity & residency safety tests (evolith#51 P1).

Covers speculative cross-page straddling, partial acceptance, request
cancellation, and slot/page reuse against ``_SwaPagePool`` without using
per-sequence page count as a proxy for page identity.
"""

from __future__ import annotations

import ast
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import pytest


def _load_swa_pool_class() -> type:
    """Extract ``_SwaPagePool`` cleanly without importing torch/vllm on CPU CI."""
    src = Path(__file__).resolve().parents[1] / "zstep_worker" / "models" / "deepseek_v41.py"
    tree = ast.parse(src.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "_SwaPagePool":
            mod = ast.Module(body=[node], type_ignores=[])
            ns: dict[str, Any] = {"OrderedDict": OrderedDict, "np": np}
            exec(compile(mod, str(src), "exec"), ns)
            return ns["_SwaPagePool"]
    raise RuntimeError("_SwaPagePool not found in deepseek_v41.py")


_SwaPagePool = _load_swa_pool_class()


def test_swa_pool_identity_across_spec_straddle_partial_accept_cancel_and_reuse() -> None:
    pool = _SwaPagePool(num_swa_pages=12, mla_dummy_vb=100)
    # 4 slots, 8 logical page columns (128 tokens per page)
    pt = np.full((4, 8), 99, dtype=np.int32)

    # Slot 0: prefill 256 tokens -> MLA pages [1, 2]
    pt[0, 0:2] = [1, 2]
    swa_pt, alloc = pool.map_active_windows(
        pt[0:1] + 1,
        np.array([0]),
        np.array([255]),
        np.array([0]),
        active_slots=np.array([0]),
    )
    assert alloc is True
    pool.assert_identity_invariants()
    assert pool.resident_mla_for_swa(int(swa_pt[0, 1])) == 3  # raw 2 -> 1-based MLA page 3

    # Speculative verify straddling boundary: pos_min=254, pos_max=260 -> spans
    # p_lo=(254-127)//128=0, col=1, p_hi=260//128=2 (3 pages pinned simultaneously).
    pt[0, 2] = 3
    swa_pt2, _ = pool.map_active_windows(
        pt[0:1] + 1,
        np.array([254]),
        np.array([260]),
        np.array([256]),
        active_slots=np.array([0]),
    )
    pool.assert_identity_invariants()
    assert pool.observed_max_pinned_per_seq == 3
    for col, raw_mla in ((0, 1), (1, 2), (2, 3)):
        sp = int(swa_pt2[0, col])
        assert sp > 0 and pool.resident_mla_for_swa(sp) == raw_mla + 1

    # Partial accept: only 2 tokens accepted -> next step starts at pos=256 (col 2),
    # lookback reaches col 1 (pos 129), both pages must remain resident with exact identity.
    swa_pt3, _ = pool.map_active_windows(
        pt[0:1] + 1,
        np.array([256]),
        np.array([261]),
        np.array([256]),
        active_slots=np.array([0]),
    )
    pool.assert_identity_invariants()
    assert pool.resident_mla_for_swa(int(swa_pt3[0, 1])) == 3
    assert pool.resident_mla_for_swa(int(swa_pt3[0, 2])) == 4

    # Cancel slot 0 (reset col 0 to dummy=99) and prune; then reuse slot 0 with brand new pages.
    pt[0, :] = 99
    pool.prune_inactive_slots(pt)
    assert 0 not in pool._slot_tails
    pool.assert_identity_invariants()

    # Fill remaining slots 1..3 + reused slot 0 with distinct pages to force LRU eviction.
    next_mla = 10
    for _round_idx in range(4):
        for s in range(4):
            pt[s, 0:2] = [next_mla, next_mla + 1]
            next_mla += 2
        swa_out, _ = pool.map_active_windows(
            pt + 1,
            np.full(4, 0),
            np.full(4, 255),
            np.full(4, 0),
            active_slots=np.arange(4),
        )
        pool.assert_identity_invariants()
        for s in range(4):
            for c in (0, 1):
                sp = int(swa_out[s, c])
                assert pool.resident_mla_for_swa(sp) == int(pt[s, c]) + 1


def test_swa_pool_raises_on_evicted_readonly_prefix_page() -> None:
    pool = _SwaPagePool(num_swa_pages=4, mla_dummy_vb=50)
    pt = np.full((2, 4), 49, dtype=np.int32)
    pt[0, 0] = 1
    pt[0, 1] = 2
    # Page 1 (col 0 < w_lo=1) was never allocated/resident -> must fail closed, never alias.
    with pytest.raises(RuntimeError, match="SWA pool miss on read-only prefix page"):
        pool.map_active_windows(
            pt[0:1] + 1,
            np.array([128]),
            np.array([133]),
            np.array([128]),
            active_slots=np.array([0]),
        )
