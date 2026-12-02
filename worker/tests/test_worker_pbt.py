# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""Zero-dependency deterministic property-based tests with shrinking for zstep_worker.

Runs in lightweight CPU-only CI (pure Python + NumPy) with zero extra package
dependencies, and additionally exercises torch-backed runner primitives when torch
is available.
"""

from __future__ import annotations

import random

import numpy as np
import pytest

from zstep_worker.shm_bridge import DECODE_GRAPH_BUCKETS, select_decode_bucket
from zstep_worker.spec_decode import seq_results, verify_batch, verify_greedy


def _shrink_int_pair(predicate, a: int, b: int) -> tuple[int, int]:
    """Monotonically shrink a failing (a, b) pair toward minimal boundary inputs."""
    cur_a, cur_b = a, b
    for _ in range(32):
        progressed = False
        for cand_a in (cur_a // 2, cur_a - 1):
            if cand_a >= 0 and cand_a < cur_a and not predicate(cand_a, cur_b):
                cur_a = cand_a
                progressed = True
                break
        if progressed:
            continue
        for cand_b in (cur_b // 2, cur_b - 1):
            if cand_b >= 1 and cand_b < cur_b and not predicate(cur_a, cand_b):
                cur_b = cand_b
                progressed = True
                break
        if not progressed:
            break
    return cur_a, cur_b


def test_pbt_select_decode_bucket_minimality_idempotence_monotonicity() -> None:
    rng = random.Random(20261202)
    max_defined = DECODE_GRAPH_BUCKETS[-1]

    def holds(num_seqs: int, max_bucket: int) -> bool:
        if num_seqs <= 0 or max_bucket <= 0 or num_seqs > max_bucket:
            try:
                select_decode_bucket(num_seqs, max_bucket)
            except ValueError:
                return True
            return False
        allowed = sorted({b for b in DECODE_GRAPH_BUCKETS if b <= max_bucket} | {max_bucket})
        b = select_decode_bucket(num_seqs, max_bucket)
        if b < num_seqs or b not in allowed:
            return False
        # Minimality
        if any(cand < b and cand >= num_seqs for cand in allowed):
            return False
        # Idempotence
        if select_decode_bucket(b, max_bucket) != b:
            return False
        # Monotonicity
        if num_seqs < max_bucket and select_decode_bucket(num_seqs + 1, max_bucket) < b:
            return False
        return True

    for trial in range(400):
        num_seqs = rng.randint(0, max_defined + 32)
        max_bucket = rng.choice([1, 4, 16, 32, 64, 128, 256, rng.randint(1, max_defined + 16)])
        if not holds(num_seqs, max_bucket):
            sa, sb = _shrink_int_pair(holds, num_seqs, max_bucket)
            pytest.fail(
                f"select_decode_bucket PBT failed on trial {trial}: "
                f"shrunk=(num_seqs={sa}, max_bucket={sb})"
            )


def test_pbt_verify_greedy_and_varlen_batch_invariants() -> None:
    rng = random.Random(20261203)

    for trial in range(250):
        num_seqs = rng.randint(1, 6)
        qsl = [0]
        preds: list[int] = []
        lp_bits: list[int] = []
        toks: list[int] = []
        sample_rows: list[int] = []
        req_slots: list[int] = []
        expected_slots: list[tuple[int, int, list[int]]] = []

        used_slots = rng.sample(range(1, 64), k=num_seqs)
        for batch_idx, slot in enumerate(used_slots):
            is_partial = rng.random() < 0.25
            width = rng.randint(1, 6)
            base = qsl[-1]
            seq_toks = [rng.randint(1, 12) for _ in range(width)]
            # Construct predictions with controllable match prefix
            seq_preds = []
            for j in range(width):
                if j + 1 < width and rng.random() < 0.6:
                    seq_preds.append(seq_toks[j + 1])
                else:
                    seq_preds.append(rng.randint(1, 12))
            seq_lps = [rng.randint(0, 10_000) for _ in range(width)]

            toks.extend(seq_toks)
            req_slots.extend([slot] * width)
            qsl.append(base + width)

            if not is_partial:
                sample_rows.extend(range(base, base + width))
                preds.extend(seq_preds)
                lp_bits.extend(seq_lps)
                exp_acc = verify_greedy(seq_preds, seq_toks)
                # Direct verify_greedy invariants
                assert 1 <= len(exp_acc) <= width
                for k in range(len(exp_acc) - 1):
                    assert exp_acc[k] == seq_toks[k + 1]
                if len(exp_acc) < width:
                    assert exp_acc[-1] != seq_toks[len(exp_acc)]
                expected_slots.append((slot, batch_idx, exp_acc))

        verified = verify_batch(
            predictions=np.array(preds, dtype=np.int32),
            logprob_bits=np.array(lp_bits, dtype=np.int32),
            token_ids=np.array(toks, dtype=np.int32),
            sample_rows=np.array(sample_rows, dtype=np.int32),
            query_start_loc=np.array(qsl, dtype=np.int32),
            req_slot_ids=np.array(req_slots, dtype=np.int32),
        )
        assert len(verified) == len(expected_slots), f"trial {trial} count mismatch"
        for item, (slot, bidx, exp_acc) in zip(verified, expected_slots, strict=True):
            assert item.req_slot == slot
            assert item.batch_index == bidx
            assert item.accepted_tokens == exp_acc
            assert len(item.accepted_logprobs_bits) == len(exp_acc)

        drafts = {item.req_slot: [99, 100] for item in verified if item.req_slot % 2 == 0}
        res = seq_results(verified, drafts)
        assert len(res) == len(verified)
        for r, item in zip(res, verified, strict=True):
            assert r.req_slot == item.req_slot
            assert r.accepted_tokens == item.accepted_tokens
            assert r.next_draft_tokens == drafts.get(item.req_slot, [])


def test_pbt_swa_page_pool_and_tbo_slices_when_torch_available() -> None:
    try:
        from zstep_worker.models.deepseek_v41 import DeepSeekV41StepRunner, _SwaPagePool
    except ImportError as exc:
        pytest.skip(f"torch-backed deepseek_v41 import skipped: {exc}")

    rng = random.Random(20261204)
    # 1. Randomized _SwaPagePool pinning & conservation checks.
    for _ in range(50):
        num_seqs = rng.randint(1, 4)
        # Guarantee enough capacity for active SWA windows (3 pages/seq) + headroom.
        num_swa = num_seqs * 3 + rng.randint(1, 4)
        mla_dummy = 64
        pool = _SwaPagePool(num_swa_pages=num_swa, mla_dummy_vb=mla_dummy)
        bt_w = 8
        active_pt = np.full((num_seqs, bt_w), mla_dummy, dtype=np.int64)
        next_page = 1
        for i in range(num_seqs):
            n_pages = rng.randint(1, 6)
            for c in range(n_pages):
                active_pt[i, c] = next_page
                next_page += 1
        pos_max = np.array(
            [rng.randint(0, int((active_pt[i] != mla_dummy).sum()) * 128 - 1) for i in range(num_seqs)],
            dtype=np.int64,
        )
        pos_min = np.array([rng.randint(0, int(pm)) for pm in pos_max], dtype=np.int64)
        allow_from = np.zeros(num_seqs, dtype=np.int64)

        swa_pt, _ = pool.map_active_windows(active_pt, pos_min, pos_max, allow_from)
        # Every active window page must map to a valid physical SWA page in 1..num_swa.
        for i in range(num_seqs):
            p_lo = max(0, (int(pos_min[i]) - 127) // 128)
            p_hi = min(bt_w - 1, int(pos_max[i]) // 128)
            for col in range(p_lo, p_hi + 1):
                mp = int(active_pt[i, col])
                if 0 < mp < mla_dummy:
                    sp = int(swa_pt[i, col])
                    assert 1 <= sp <= num_swa
                    assert int(pool.lookup(np.array([mp]))[0]) == sp
        assert int(pool.lookup(np.array([mla_dummy]))[0]) == pool.swa_dummy_vb

    # 2. Randomized _compute_tbo_microbatch_slices lossless partition invariant.
    for _ in range(100):
        num_seqs = rng.randint(1, 8)
        lens = [rng.randint(2, 512) for _ in range(num_seqs)]
        total_tokens = sum(lens)
        qsl = np.zeros(num_seqs + 1, dtype=np.int64)
        np.cumsum(lens, out=qsl[1:])
        starts = [rng.randint(0, 200) for _ in lens]
        pos = np.concatenate(
            [np.arange(start, start + ln, dtype=np.int64) for ln, start in zip(lens, starts, strict=True)]
        )
        u0, u1 = DeepSeekV41StepRunner._compute_tbo_microbatch_slices(total_tokens, num_seqs, qsl, pos)
        lo0, hi0, _, _, u0_qsl, _, _, _, _ = u0
        lo1, hi1, _, _, u1_qsl, _, _, _, _ = u1
        assert lo0 == 0 and hi0 == lo1 and hi1 == total_tokens
        assert u0_qsl[0] == 0 and u0_qsl[-1] == hi0 - lo0
        assert u1_qsl[0] == 0 and u1_qsl[-1] == hi1 - lo1
        assert all(u0_qsl[k] < u0_qsl[k + 1] for k in range(len(u0_qsl) - 1))
        assert all(u1_qsl[k] < u1_qsl[k + 1] for k in range(len(u1_qsl) - 1))
