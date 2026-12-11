"""Unit tests for DeepSeek-V4.1 decoupled `_SwaPagePool`."""

from __future__ import annotations

import numpy as np
import pytest


def test_swa_page_pool_pinning_lru_eviction_and_fail_stop() -> None:
    try:
        from zstep_worker.models.deepseek_v41 import _SwaPagePool
    except ImportError as exc:
        pytest.skip(f"_SwaPagePool import skipped: {exc}")

    # 3 physical SWA pages (1..3); global dummy=10 -> swa_dummy_vb=4.
    pool = _SwaPagePool(num_swa_pages=3, mla_dummy_vb=10)

    # Seq 1 prefills tokens 0..255 (global pages 1, 2; active window cols 0..1).
    pt1, alloc1 = pool.map_active_windows(
        np.array([[1, 2, 10, 10]], dtype=np.int64),
        seq_pos_min=np.array([0], dtype=np.int64),
        seq_pos_max=np.array([255], dtype=np.int64),
        allow_alloc_from=np.array([0], dtype=np.int64),
    )
    assert alloc1 is True
    assert pool.epoch == 1
    assert np.array_equal(pt1, np.array([[1, 2, 4, 4]], dtype=np.int32))
    assert np.array_equal(pool.lookup(np.array([1, 2, 10])), np.array([1, 2, 4], dtype=np.int32))

    # Steady-state hit does not bump epoch.
    _, alloc1_hit = pool.map_active_windows(
        np.array([[1, 2, 10, 10]], dtype=np.int64),
        seq_pos_min=np.array([128], dtype=np.int64),
        seq_pos_max=np.array([255], dtype=np.int64),
        allow_alloc_from=np.array([128], dtype=np.int64),
    )
    assert alloc1_hit is False
    assert pool.epoch == 1

    # Seq 2 prefills tokens 0..127 (global page 3) -> fills capacity 3.
    pt2, alloc2 = pool.map_active_windows(
        np.array([[3, 10, 10, 10]], dtype=np.int64),
        seq_pos_min=np.array([0], dtype=np.int64),
        seq_pos_max=np.array([127], dtype=np.int64),
        allow_alloc_from=np.array([0], dtype=np.int64),
    )
    assert alloc2 is True
    assert int(pt2[0, 0]) == 3

    # Seq 1 advances to pos 256..300 (active window cols 1..2: global pages 2, 4),
    # unpinning global page 1 (LRU) while keeping page 2 pinned; Seq 2 stays at pos 127 (page 3).
    pt_next, alloc3 = pool.map_active_windows(
        np.array([[1, 2, 4, 10], [3, 10, 10, 10]], dtype=np.int64),
        seq_pos_min=np.array([256, 127], dtype=np.int64),
        seq_pos_max=np.array([300, 127], dtype=np.int64),
        allow_alloc_from=np.array([256, 127], dtype=np.int64),
    )
    assert alloc3 is True
    # Global page 4 evicted global page 1 and reused physical SWA page 1.
    assert int(pt_next[0, 2]) == 1
    assert int(pt_next[0, 0]) == 0  # evicted global page 1 cleared in LUT

    # Read-only prefix page missing from SWA pool inside active window (col=0 < w_lo=1) must fail loudly.
    with pytest.raises(RuntimeError, match="SWA pool miss on read-only prefix page"):
        pool.map_active_windows(
            np.array([[1, 2, 10, 10]], dtype=np.int64),
            seq_pos_min=np.array([128], dtype=np.int64),
            seq_pos_max=np.array([128], dtype=np.int64),
            allow_alloc_from=np.array([128], dtype=np.int64),
        )

    # Explicitly invalidated SWA-skipped DRAM reload page maps cleanly to null_block=0 during replay.
    pool.invalidate_mla_pages([1])
    pt_replay, _ = pool.map_active_windows(
        np.array([[1, 2, 10, 10]], dtype=np.int64),
        seq_pos_min=np.array([128], dtype=np.int64),
        seq_pos_max=np.array([128], dtype=np.int64),
        allow_alloc_from=np.array([128], dtype=np.int64),
    )
    assert int(pt_replay[0, 0]) == 0
    assert int(pt_replay[0, 1]) > 0
    pool.assert_identity_invariants()

    # Under allow_swa_branch_replay=True, missing read-only prefix page is permitted ONLY on
    # prefill (allow_replay_miss=True) and still fails loudly on decode/verify (allow_replay_miss=False).
    replay_pool = _SwaPagePool(num_swa_pages=2, mla_dummy_vb=10, allow_swa_branch_replay=True)
    replay_pool.map_active_windows(
        np.array([[1, 2, 10]], dtype=np.int64),
        seq_pos_min=np.array([0], dtype=np.int64),
        seq_pos_max=np.array([255], dtype=np.int64),
        allow_alloc_from=np.array([0], dtype=np.int64),
    )
    # Evict page 1 by allocating page 3.
    replay_pool.map_active_windows(
        np.array([[2, 3, 10]], dtype=np.int64),
        seq_pos_min=np.array([128], dtype=np.int64),
        seq_pos_max=np.array([255], dtype=np.int64),
        allow_alloc_from=np.array([128], dtype=np.int64),
    )
    with pytest.raises(RuntimeError, match="SWA pool miss on read-only prefix page"):
        replay_pool.map_active_windows(
            np.array([[1, 2, 10]], dtype=np.int64),
            seq_pos_min=np.array([128], dtype=np.int64),
            seq_pos_max=np.array([128], dtype=np.int64),
            allow_alloc_from=np.array([128], dtype=np.int64),
            allow_replay_miss=False,
        )
    pt_branch_replay, _ = replay_pool.map_active_windows(
        np.array([[1, 2, 10]], dtype=np.int64),
        seq_pos_min=np.array([128], dtype=np.int64),
        seq_pos_max=np.array([128], dtype=np.int64),
        allow_alloc_from=np.array([128], dtype=np.int64),
        allow_replay_miss=True,
    )
    assert int(pt_branch_replay[0, 0]) == 0
    assert int(pt_branch_replay[0, 1]) > 0
    replay_pool.assert_identity_invariants()

    # Pool exhaustion when all 3 physical pages (2, 4, 3) are pinned in active windows [0, 1] and we need page 5.
    with pytest.raises(RuntimeError, match="SWA pool exhausted"):
        pool.map_active_windows(
            np.array([[2, 4, 10, 10], [3, 5, 10, 10]], dtype=np.int64),
            seq_pos_min=np.array([128, 128], dtype=np.int64),
            seq_pos_max=np.array([255, 255], dtype=np.int64),
            allow_alloc_from=np.array([0, 0], dtype=np.int64),
        )


def test_swa_page_pool_slot_tail_pinning_and_prune_on_retire() -> None:
    try:
        from zstep_worker.models.deepseek_v41 import _SwaPagePool
    except ImportError as exc:
        pytest.skip(f"_SwaPagePool import skipped: {exc}")

    # 3 physical SWA pages (1..3); global dummy raw=9 -> mla_dummy_vb=10.
    pool = _SwaPagePool(num_swa_pages=3, mla_dummy_vb=10)

    # Slot 0 prefills page 1, Slot 2 prefills page 2 -> both tails pinned.
    pool.map_active_windows(
        np.array([[1, 10], [2, 10]], dtype=np.int64),
        seq_pos_min=np.array([0, 0], dtype=np.int64),
        seq_pos_max=np.array([10, 10], dtype=np.int64),
        allow_alloc_from=np.array([0, 0], dtype=np.int64),
        active_slots=np.array([0, 2], dtype=np.int64),
    )
    assert set(pool._slot_tails.keys()) == {0, 2}

    # Slot 0 runs a step writing page 3; Slot 2 is idle in this step.
    # Passing full global_kv_page_table(max_seqs) keeps active Slot 2 pinned.
    pool.prune_inactive_slots(np.array([[0, 2], [9, 9], [1, 9]], dtype=np.int32))
    assert set(pool._slot_tails.keys()) == {0, 2}
    pt1, _ = pool.map_active_windows(
        np.array([[1, 3]], dtype=np.int64),
        seq_pos_min=np.array([128], dtype=np.int64),
        seq_pos_max=np.array([130], dtype=np.int64),
        allow_alloc_from=np.array([128], dtype=np.int64),
        active_slots=np.array([0], dtype=np.int64),
    )
    assert int(pt1[0, 1]) == 3
    assert int(pool.lookup(np.array([2]))[0]) > 0  # Slot 2's idle tail stays pinned

    # Retire Slot 2 (row 2 cleared to dummy=9 in global_kv_page_table).
    pool.prune_inactive_slots(np.array([[0, 2], [9, 9], [9, 9]], dtype=np.int32))
    assert set(pool._slot_tails.keys()) == {0}

    # Now Slot 0 can evict Slot 2's unpinned page 2 when allocating page 4.
    pt2, _ = pool.map_active_windows(
        np.array([[1, 3, 4]], dtype=np.int64),
        seq_pos_min=np.array([256], dtype=np.int64),
        seq_pos_max=np.array([260], dtype=np.int64),
        allow_alloc_from=np.array([256], dtype=np.int64),
        active_slots=np.array([0], dtype=np.int64),
    )
    assert int(pt2[0, 2]) > 0
    assert int(pool.lookup(np.array([2]))[0]) == 0


def test_swa_page_pool_tail_bound_on_prefill_vs_straddling_verify() -> None:
    try:
        from zstep_worker.models.deepseek_v41 import _SwaPagePool
    except ImportError as exc:
        pytest.skip(f"_SwaPagePool import skipped: {exc}")

    pool = _SwaPagePool(num_swa_pages=4, mla_dummy_vb=10)

    # Multi-page prefill (pos 0..300 -> 3 pages): only last 2 tail pages are pinned.
    pool.map_active_windows(
        np.array([[1, 2, 3]], dtype=np.int64),
        seq_pos_min=np.array([0], dtype=np.int64),
        seq_pos_max=np.array([300], dtype=np.int64),
        allow_alloc_from=np.array([0], dtype=np.int64),
        active_slots=np.array([0], dtype=np.int64),
    )
    assert pool._slot_tails[0] == (2, 3)

    # Straddling decode/verify window (pos 252..256 -> p_lo=0, p_hi=2): pins all 3 pages.
    pool.map_active_windows(
        np.array([[1, 2, 3]], dtype=np.int64),
        seq_pos_min=np.array([252], dtype=np.int64),
        seq_pos_max=np.array([256], dtype=np.int64),
        allow_alloc_from=np.array([252], dtype=np.int64),
        active_slots=np.array([0], dtype=np.int64),
    )
    assert pool._slot_tails[0] == (1, 2, 3)


def test_gpu_bt_cache_rejects_middle_page_reuse_and_invalidation() -> None:
    try:
        from zstep_worker.models.deepseek_v41 import DeepSeekV41StepRunner
    except ImportError as exc:
        pytest.skip(f"DeepSeekV41StepRunner import skipped: {exc}")

    runner = DeepSeekV41StepRunner.__new__(DeepSeekV41StepRunner)
    runner.max_seqs = 4
    runner._gpu_bt_cache_key = None
    runner._gpu_bt_raw_pt = None

    slots = np.array([0, 2], dtype=np.int64)
    c_hi = np.array([2, 2], dtype=np.int64)
    pt_np = np.array(
        [
            [10, 11, 12, 99],
            [0, 0, 0, 99],
            [20, 21, 22, 99],
            [0, 0, 0, 99],
        ],
        dtype=np.int32,
    )
    key = (2, 1, (0, 2), (1, 1), (2, 2), (12, 22), (10, 20))
    assert not runner._matches_gpu_bt_cache(key, pt_np, slots, c_hi)

    runner._store_gpu_bt_cache(key, pt_np, slots)
    assert runner._matches_gpu_bt_cache(key, pt_np, slots, c_hi)

    # Middle block pt_np[0, 1] changes while pt_np[0, 0] and pt_np[0, c_hi] stay identical.
    pt_mutated = pt_np.copy()
    pt_mutated[0, 1] = 77
    assert not runner._matches_gpu_bt_cache(key, pt_mutated, slots, c_hi)

    # Invalidation via epoch bump or key reset.
    assert not runner._matches_gpu_bt_cache((2, 2, *key[2:]), pt_np, slots, c_hi)
    runner._gpu_bt_cache_key = None
    assert not runner._matches_gpu_bt_cache(key, pt_np, slots, c_hi)
