# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""Deterministic CPU unit tests & regression ratchets for Qwen4 SAIL MTP-3
high-concurrency verify/tail CUDA graphs, buffer sizing, and fallback policy."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from zstep_worker.env_config import WorkerRuntimeConfig
from zstep_worker.models._qwen4_sail_mtp_policy import (
    DEFAULT_QWEN4_MTP_MAX_BATCH_SIZE,
    QWEN4_MTP_TAIL_BUCKETS,
    QWEN4_VERIFY_GRAPH_BUCKETS,
    are_qwen4_save_slots_chunk_aligned,
    compute_qwen4_active_pages,
    compute_qwen4_sample_capacity,
    is_qwen4_verify_graph_eligible,
    resolve_qwen4_mtp_max_batch_size,
    select_qwen4_mtp_full_bucket,
    select_qwen4_mtp_tail_bucket,
    select_qwen4_verify_bucket,
    update_qwen4_mtp_bypass_state,
)

MODELS_DIR = Path(__file__).resolve().parents[1] / "zstep_worker" / "models"
QWEN4_SAIL_PATH = MODELS_DIR / "qwen4_exp_sail.py"
QWEN4_MTP_SAIL_PATH = MODELS_DIR / "qwen4_mtp_sail.py"


def test_sample_capacity_covers_high_concurrency_spec_verify() -> None:
    # c=32 with MTP-3 produces 128 verify rows; c=64 produces 256 verify rows.
    cap = compute_qwen4_sample_capacity(
        max_seqs=64,
        max_step_tokens=16384,
        spec_method="mtp",
        num_spec_tokens=3,
    )
    assert cap == 256
    assert cap >= 32 * 4
    assert cap >= 64 * 4

    # Non-speculative keeps >= max(max_seqs, 128).
    assert (
        compute_qwen4_sample_capacity(
            max_seqs=64,
            max_step_tokens=16384,
            spec_method="none",
            num_spec_tokens=0,
        )
        == 128
    )
    assert (
        compute_qwen4_sample_capacity(
            max_seqs=256,
            max_step_tokens=16384,
            spec_method="none",
            num_spec_tokens=0,
        )
        == 256
    )

    # Tight max_step_tokens clamps capacity cleanly.
    assert (
        compute_qwen4_sample_capacity(
            max_seqs=64,
            max_step_tokens=96,
            spec_method="mtp",
            num_spec_tokens=3,
        )
        == 96
    )


def test_verify_and_tail_bucket_selection_covers_1_to_64_without_gaps() -> None:
    assert QWEN4_VERIFY_GRAPH_BUCKETS == (1, 2, 4, 8, 12, 16, 24, 32, 48, 64)
    assert QWEN4_MTP_TAIL_BUCKETS == QWEN4_VERIFY_GRAPH_BUCKETS

    captured = {b: object() for b in QWEN4_VERIFY_GRAPH_BUCKETS}
    for num_seqs in range(1, 65):
        v_b = select_qwen4_verify_bucket(num_seqs, captured)
        t_b = select_qwen4_mtp_tail_bucket(num_seqs, captured)
        assert v_b == t_b
        assert v_b >= num_seqs
        assert v_b in captured

    # Exact & padded boundary checks (c=3, 5, 16, 17, 32, 33, 64, 65)
    assert select_qwen4_verify_bucket(0, captured) == 0
    assert select_qwen4_verify_bucket(-1, captured) == 0
    assert select_qwen4_verify_bucket(3, captured) == 4
    assert select_qwen4_verify_bucket(5, captured) == 8
    assert select_qwen4_verify_bucket(9, captured) == 12
    assert select_qwen4_verify_bucket(16, captured) == 16
    assert select_qwen4_verify_bucket(17, captured) == 24
    assert select_qwen4_verify_bucket(32, captured) == 32
    assert select_qwen4_verify_bucket(33, captured) == 48
    assert select_qwen4_verify_bucket(64, captured) == 64
    assert select_qwen4_verify_bucket(65, captured) == 0

    # Partial captured subset (e.g., max_batch_size=16)
    partial = (1, 2, 4, 8, 12, 16)
    assert select_qwen4_verify_bucket(15, partial) == 16
    assert select_qwen4_verify_bucket(17, partial) == 0
    assert select_qwen4_mtp_tail_bucket(17, partial) == 0


def test_resolve_mtp_max_batch_size_defaults_and_overrides() -> None:
    # Auto mode caps at min(max_seqs, max_step_tokens // (1+K), DEFAULT_QWEN4_MTP_MAX_BATCH_SIZE)
    assert DEFAULT_QWEN4_MTP_MAX_BATCH_SIZE == 64
    assert (
        resolve_qwen4_mtp_max_batch_size(
            max_seqs=128, max_step_tokens=16384, num_spec_tokens=3
        )
        == 64
    )
    assert (
        resolve_qwen4_mtp_max_batch_size(
            max_seqs=64, max_step_tokens=16384, num_spec_tokens=3
        )
        == 64
    )
    assert (
        resolve_qwen4_mtp_max_batch_size(
            max_seqs=8, max_step_tokens=16384, num_spec_tokens=3
        )
        == 8
    )
    # Explicit override lowers or raises the active MTP cap within the hard step cap
    assert (
        resolve_qwen4_mtp_max_batch_size(
            max_seqs=64,
            max_step_tokens=16384,
            num_spec_tokens=3,
            configured_max_batch=16,
        )
        == 16
    )
    assert (
        resolve_qwen4_mtp_max_batch_size(
            max_seqs=128,
            max_step_tokens=16384,
            num_spec_tokens=3,
            configured_max_batch=96,
        )
        == 96
    )
    # Tight max_step_tokens limits hard cap
    assert (
        resolve_qwen4_mtp_max_batch_size(
            max_seqs=64,
            max_step_tokens=48,
            num_spec_tokens=3,
            configured_max_batch=32,
        )
        == 12
    )


def test_mtp_bypass_state_transitions_are_kv_safe_and_recover_cleanly() -> None:
    bypassed: set[int] = set()

    # 1. Normal concurrency within cap -> no bypass
    out = update_qwen4_mtp_bypass_state(
        step_slots=[0, 1, 2, 3],
        start_positions=[0, 0, 0, 0],
        verified_slots=[0, 1, 2, 3],
        bypassed_slots=bypassed,
        max_batch_size=16,
    )
    assert out == set()
    assert bypassed == set()

    # 2. Spike above max_batch_size (18 active, including 1 chunked prefill slot=17)
    spike_slots = list(range(18))
    out = update_qwen4_mtp_bypass_state(
        step_slots=spike_slots,
        start_positions=[10] * 17 + [0],
        verified_slots=list(range(17)),
        bypassed_slots=bypassed,
        max_batch_size=16,
    )
    assert out == set(spike_slots)
    assert bypassed == set(spike_slots)

    # 3. Draining wave (concurrency drops to 8, all slots were previously bypassed):
    #    must stay bypassed so no KV-gapped slot re-enters MTP.
    draining = list(range(8))
    out = update_qwen4_mtp_bypass_state(
        step_slots=draining,
        start_positions=[25] * 8,
        verified_slots=draining,
        bypassed_slots=bypassed,
        max_batch_size=16,
    )
    assert out == set(draining)

    # 4. Chunked prefill continuation on an already-bypassed slot stays skipped.
    out = update_qwen4_mtp_bypass_state(
        step_slots=[17],
        start_positions=[16384],
        verified_slots=[],
        bypassed_slots=bypassed,
        max_batch_size=16,
    )
    assert out == {17}

    # 5. Fresh request arrives at start_pos=0 on reused slot=10 while bypassed slot=0 drains:
    #    slot=10 clears its bypass mark and resumes MTP; slot=0 stays bypassed.
    out = update_qwen4_mtp_bypass_state(
        step_slots=[0, 10],
        start_positions=[40, 0],
        verified_slots=[0, 10],
        bypassed_slots=bypassed,
        max_batch_size=16,
    )
    assert out == {0}
    assert 10 not in bypassed
    assert 0 in bypassed

    # 6. Once slot=0 finishes, fresh traffic runs full MTP cleanly.
    out = update_qwen4_mtp_bypass_state(
        step_slots=[10],
        start_positions=[512],
        verified_slots=[10],
        bypassed_slots=bypassed,
        max_batch_size=16,
    )
    assert out == set()


def test_env_config_qwen4_mtp_max_batch_size() -> None:
    cfg_default = WorkerRuntimeConfig.from_env({})
    assert cfg_default.qwen4_mtp_max_batch_size == 0

    cfg_override = WorkerRuntimeConfig.from_env({"ZSTEP_QWEN4_MTP_MAX_BATCH_SIZE": "24"})
    assert cfg_override.qwen4_mtp_max_batch_size == 24

    with pytest.raises(ValueError, match="ZSTEP_QWEN4_MTP_MAX_BATCH_SIZE"):
        WorkerRuntimeConfig.from_env({"ZSTEP_QWEN4_MTP_MAX_BATCH_SIZE": "-1"})


def test_qwen4_sail_slots_buffers_sized_to_max_step_tokens_ratchet() -> None:
    """Guard against reverting `slots_cpu`/`slots_gpu` back to `max_b` (which
    overflows when `num_sample = active_seqs * (1 + K) > max_seqs`)."""
    tree = ast.parse(QWEN4_SAIL_PATH.read_text(encoding="utf-8"), filename=str(QWEN4_SAIL_PATH))
    found: dict[str, str] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        tgt = node.targets[0]
        if (
            isinstance(tgt, ast.Attribute)
            and isinstance(tgt.value, ast.Name)
            and tgt.value.id == "self"
            and tgt.attr in {"slots_cpu", "slots_gpu"}
            and isinstance(node.value, ast.Call)
            and node.value.args
        ):
            found[tgt.attr] = ast.unparse(node.value.args[0])

    assert found == {"slots_cpu": "max_t", "slots_gpu": "max_t"}, (
        "[ZStep-Qwen4-MTP-01] `self.slots_cpu` and `self.slots_gpu` in `qwen4_exp_sail.py` "
        f"must be sized to `max_t` (found {found!r}) "
        "| sizing them to `max_b` crashes MTP verify when `active_seqs * (1 + K) > max_seqs` "
        "| Fix: allocate `torch.zeros(max_t, dtype=torch.int64, ...)` for both buffers."
    )


def test_qwen4_sail_dummy_kv_page_isolation_ratchet() -> None:
    """Verify both backbone and MTP drafter isolate padded graph rows onto `dummy_kv_page`."""
    sail_src = QWEN4_SAIL_PATH.read_text(encoding="utf-8")
    mtp_src = QWEN4_MTP_SAIL_PATH.read_text(encoding="utf-8")

    assert "self.dummy_kv_page = self.num_kv_pages" in sail_src
    assert "kv_alloc_pages = self.num_kv_pages + 1" in sail_src
    assert "bt_c[num_seqs:copy_seqs] = self.dummy_kv_page" in sail_src
    assert "bt_c[num_seqs:bucket] = self.dummy_kv_page" in sail_src
    assert "capture_multi_hidden=capture_mtp_h" in sail_src

    assert "bt_t[n_active:b] = self.dummy_kv_page" in mtp_src
    assert "bt_t[n_active:b] = 0" not in mtp_src
    assert "update_qwen4_mtp_bypass_state(" in mtp_src


def test_ragged_verify_graph_eligibility_and_active_pages() -> None:
    # Uniform and ragged tail batches (1 <= q_len <= width) stay on CUDA Graph
    assert is_qwen4_verify_graph_eligible([4, 4, 4, 4], width=4)
    assert is_qwen4_verify_graph_eligible([4, 4, 3, 2, 1], width=4)
    assert is_qwen4_verify_graph_eligible([1], width=4)
    # Empty, zero-length, or prefill-length sequences (> width) reject verify graph
    assert not is_qwen4_verify_graph_eligible([], width=4)
    assert not is_qwen4_verify_graph_eligible([4, 0], width=4)
    assert not is_qwen4_verify_graph_eligible([4, 5], width=4)
    assert not is_qwen4_verify_graph_eligible([1], width=1)

    # Active page-table prefix sizing clamps safely to [1, max_pages_per_seq]
    assert compute_qwen4_active_pages(512, 16, 8192) == 34
    assert compute_qwen4_active_pages(512, 16, 8192, extra_tokens=4) == 34
    assert compute_qwen4_active_pages(0, 16, 8192) == 2
    assert compute_qwen4_active_pages(131072, 16, 8192) == 8192
    assert compute_qwen4_active_pages(100, 16, 4) == 4


def test_mtp_full_graph_bucket_selection_and_ratchet() -> None:
    captured = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64)
    # Normal verify steps (1 <= max_m <= K+1) hit fused full MTP graphs
    assert (
        select_qwen4_mtp_full_bucket(
            num_active=1,
            max_m=2,
            max_last_pos=512,
            num_draft_tokens=3,
            max_ctx=131072,
            captured_buckets=captured,
        )
        == 1
    )
    assert (
        select_qwen4_mtp_full_bucket(
            num_active=29,
            max_m=4,
            max_last_pos=8192,
            num_draft_tokens=3,
            max_ctx=131072,
            captured_buckets=captured,
        )
        == 32
    )
    # Post-prefill chunks (max_m > K+1) or boundary near max_ctx fall back cleanly
    assert (
        select_qwen4_mtp_full_bucket(
            num_active=16,
            max_m=512,
            max_last_pos=512,
            num_draft_tokens=3,
            max_ctx=131072,
            captured_buckets=captured,
        )
        == 0
    )
    assert (
        select_qwen4_mtp_full_bucket(
            num_active=16,
            max_m=4,
            max_last_pos=131070,
            num_draft_tokens=3,
            max_ctx=131072,
            captured_buckets=captured,
        )
        == 0
    )

    # Ratchet: fused rollback, varlen PLE n-gram, and sliced page-table staging stay wired
    sail_src = QWEN4_SAIL_PATH.read_text(encoding="utf-8")
    mtp_src = QWEN4_MTP_SAIL_PATH.read_text(encoding="utf-8")
    assert "qwen4_batch_rollback_states(" in sail_src
    assert "qwen4_ple_ngram_varlen(" in sail_src
    assert "is_qwen4_verify_graph_eligible(" in sail_src
    assert "pt_np[:, :mtp_active_pages].copy()" in sail_src
    assert "pt_np=pt_np.copy()" not in sail_src
    assert "select_qwen4_mtp_full_bucket(" in mtp_src
    assert "self.block_table_gpu[:b, :pt_cols].copy_(" in mtp_src
    assert "and (verify_width == 0)" in sail_src
    assert "output=self.target_multi_hidden_buf[:rows_pad]" in sail_src
    # Ratchet: Issue #196 Qwen4 SAIL APC recurrent checkpoint save/restore stays wired
    assert "self.num_recurrent_checkpoints" in sail_src
    assert "plan.compressor_slot_ids(num_seqs)" in sail_src
    assert "are_qwen4_save_slots_chunk_aligned(" in sail_src
    assert "apc_restored_seq_indices=step.restored_seq_indices" in sail_src
    assert "apc_restored_seq_indices:" in mtp_src


def test_qwen4_apc_chunk_alignment_and_restored_bypass_reset() -> None:
    # 1. Pure 128-token APC checkpoints in a 256-token prefill -> chunk-aligned (64)
    saves_256 = [-1] * 256
    saves_256[127] = 0
    saves_256[255] = 1
    assert are_qwen4_save_slots_chunk_aligned(saves_256, [0, 256], chunk_size=64)

    # 2. Mixed batch: seq 0 decode (1 tok, no save) + seq 1 prefill (150 tok, save at 127)
    saves_mixed = [-1] * 151
    saves_mixed[1 + 127] = 3
    assert are_qwen4_save_slots_chunk_aligned(saves_mixed, [0, 1, 151], chunk_size=64)

    # 3. Unaligned mid-chunk save (e.g. row 50 in a 150-token prefill) -> False (falls back to varlen)
    saves_unaligned = [-1] * 150
    saves_unaligned[50] = 2
    assert not are_qwen4_save_slots_chunk_aligned(saves_unaligned, [0, 150], chunk_size=64)

    # 4. Save on the exact final row of a sequence -> aligned with last_row of final chunk
    saves_tail = [-1] * 100
    saves_tail[99] = 4
    assert are_qwen4_save_slots_chunk_aligned(saves_tail, [0, 100], chunk_size=64)

    # 5. Fresh APC-restored sequence (start_pos=8192 > 0) clears stale bypass mark on reused slot
    bypassed = {3, 7}
    out = update_qwen4_mtp_bypass_state(
        step_slots=[3, 7],
        start_positions=[8192, 40],
        verified_slots=[3, 7],
        bypassed_slots=bypassed,
        max_batch_size=64,
        restored_slots=[3],
    )
    assert out == {7}
    assert 3 not in bypassed
    assert 7 in bypassed
