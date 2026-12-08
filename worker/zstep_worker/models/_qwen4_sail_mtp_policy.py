# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""Pure CPU-testable bucket selection, buffer sizing, and high-concurrency fallback
policy for Qwen4 SAIL MTP speculative decoding."""

from __future__ import annotations

from collections.abc import Iterable

QWEN4_VERIFY_GRAPH_BUCKETS: tuple[int, ...] = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64)
QWEN4_MTP_TAIL_BUCKETS: tuple[int, ...] = QWEN4_VERIFY_GRAPH_BUCKETS
DEFAULT_QWEN4_MTP_MAX_BATCH_SIZE: int = 64


def select_qwen4_verify_bucket(num_seqs: int, captured_buckets: Iterable[int]) -> int:
    """Return the smallest captured verify CUDA Graph bucket >= `num_seqs`, or 0."""
    if num_seqs <= 0:
        return 0
    for b in sorted(captured_buckets):
        if b >= num_seqs:
            return b
    return 0


def select_qwen4_mtp_tail_bucket(
    num_active: int,
    captured_buckets: Iterable[int],
) -> int:
    """Return the smallest captured MTP tail CUDA Graph bucket >= `num_active`, or 0."""
    if num_active <= 0:
        return 0
    for b in sorted(captured_buckets):
        if b >= num_active:
            return b
    return 0


def is_qwen4_verify_graph_eligible(q_lens: Iterable[int], width: int) -> bool:
    """Return True when a ragged or uniform verify batch fits the varlen verify CUDA Graph.

    All sequences must have `1 <= q_len <= width`, allowing tail steps near `max_tokens`
    (where some sequences have fewer than `K` drafts remaining) to stay on CUDA Graph
    instead of falling back to eager execution.
    """
    if width <= 1:
        return False
    seen = False
    for q_len in q_lens:
        seen = True
        if q_len < 1 or q_len > width:
            return False
    return seen


def select_qwen4_mtp_full_bucket(
    *,
    num_active: int,
    max_m: int,
    max_last_pos: int,
    num_draft_tokens: int,
    max_ctx: int,
    captured_buckets: Iterable[int],
) -> int:
    """Select a fused batched MTP (Step 0 accept + Steps 1..K-1 tail) CUDA Graph bucket."""
    if (
        num_active <= 0
        or max_m <= 0
        or num_draft_tokens <= 0
        or max_m > num_draft_tokens + 1
        or max_last_pos + num_draft_tokens > max_ctx
    ):
        return 0
    return select_qwen4_mtp_tail_bucket(num_active, captured_buckets)


def compute_qwen4_active_pages(
    max_pos_or_len: int,
    page_block_tokens: int,
    max_pages_per_seq: int,
    *,
    extra_tokens: int = 0,
) -> int:
    """Return the active KV page-table column prefix needed for H2D staging."""
    if max_pages_per_seq <= 0:
        return 0
    blk = max(1, page_block_tokens)
    needed = max(1, (max(0, max_pos_or_len) + max(0, extra_tokens)) // blk + 2)
    return min(max_pages_per_seq, needed)


def compute_qwen4_sample_capacity(
    *,
    max_seqs: int,
    max_step_tokens: int,
    spec_method: str,
    num_spec_tokens: int,
) -> int:
    """Return sample staging row capacity covering full speculative verify batches."""
    width = num_spec_tokens + 1 if (spec_method == "mtp" and num_spec_tokens > 0) else 1
    return min(max_step_tokens, max(max_seqs * width, max_seqs, 128))


def resolve_qwen4_mtp_max_batch_size(
    *,
    max_seqs: int,
    max_step_tokens: int,
    num_spec_tokens: int,
    configured_max_batch: int = 0,
    default_max_batch: int = DEFAULT_QWEN4_MTP_MAX_BATCH_SIZE,
) -> int:
    """Resolve the active batch size cap for SAIL Qwen4 MTP speculative decoding.

    When `configured_max_batch == 0` (auto), defaults to `default_max_batch`
    (64, covering all captured fused verify + MTP-3 CUDA Graph buckets
    `(1, 2, 4, 8, 12, 16, 24, 32, 48, 64)` on 8x PPU-ZW810E). Setting
    `ZSTEP_QWEN4_MTP_MAX_BATCH_SIZE` overrides this cap (e.g. `16` to restrict
    speculative verify to low concurrency, or higher up to the step token cap).
    """
    width = max(1, num_spec_tokens + 1)
    hard_cap = max(1, min(max_seqs, max_step_tokens // width))
    if configured_max_batch > 0:
        return min(hard_cap, configured_max_batch)
    return min(hard_cap, default_max_batch)


def are_qwen4_save_slots_chunk_aligned(
    save_slot_ids: Iterable[int],
    query_start_loc: Iterable[int],
    *,
    chunk_size: int = 64,
) -> bool:
    """Return True iff every non-negative checkpoint save row sits at a WY chunk end.

    The fast Chunked WY GDN recurrence and tiled conv1d checkpoint saver emit saved
    states at `last_row = min(q_start + (ci + 1) * chunk_size, q_end) - 1`. Checking
    that every `save_slot >= 0` lands on `(row - q_start + 1) % chunk_size == 0` or
    `row == q_end - 1` guarantees bit-exact equivalence with the scalar varlen path
    without sacrificing Chunked WY prefill speed.
    """
    if chunk_size <= 0:
        return False
    saves = tuple(int(s) for s in save_slot_ids)
    qsl = tuple(int(q) for q in query_start_loc)
    if len(qsl) < 2:
        return True
    for seq_idx in range(len(qsl) - 1):
        beg = qsl[seq_idx]
        end = min(qsl[seq_idx + 1], len(saves))
        for row in range(beg, end):
            if saves[row] >= 0:
                rel_len = row - beg + 1
                if (rel_len % chunk_size != 0) and (row != end - 1):
                    return False
    return True


def update_qwen4_mtp_bypass_state(
    *,
    step_slots: Iterable[int],
    start_positions: Iterable[int],
    verified_slots: Iterable[int],
    bypassed_slots: set[int],
    max_batch_size: int,
    restored_slots: Iterable[int] = (),
) -> set[int]:
    """Update per-slot MTP bypass state and return slots bypassed for this step.

    Fresh sequences starting at position 0 (or admitted via an APC prefix restore)
    clear any prior bypass mark on their reused `req_slot`. When verified concurrency
    exceeds `max_batch_size`, all slots in the step are marked bypassed so the batch
    transitions cleanly to CUDA-Graphed non-speculative decode without introducing
    partial MTP KV gaps. Once concurrency drops back within `max_batch_size`,
    already-bypassed slots finish on non-speculative decode while newly arrived
    sequences resume MTP.
    """
    all_step_slots = tuple(step_slots)
    restored_set = set(restored_slots)
    for slot, start_pos in zip(all_step_slots, start_positions, strict=True):
        if start_pos == 0 or slot in restored_set:
            bypassed_slots.discard(slot)

    active_verified = tuple(verified_slots)
    if max_batch_size <= 0 or len(active_verified) > max_batch_size:
        bypassed_slots.update(all_step_slots)
        return set(all_step_slots)

    return {slot for slot in all_step_slots if slot in bypassed_slots}
