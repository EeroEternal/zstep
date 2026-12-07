# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""Pure CPU-testable bucket selection, buffer sizing, and high-concurrency fallback
policy for Qwen4 SAIL MTP speculative decoding."""

from __future__ import annotations

from collections.abc import Iterable

QWEN4_VERIFY_GRAPH_BUCKETS: tuple[int, ...] = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64)
QWEN4_MTP_TAIL_BUCKETS: tuple[int, ...] = QWEN4_VERIFY_GRAPH_BUCKETS
DEFAULT_QWEN4_MTP_MAX_BATCH_SIZE: int = 16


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
    (16, the measured crossover on 8x PPU-ZW810E where CUDA-Graphed 1-token
    decode overtakes MTP-3 verify in aggregate throughput and tail latency).
    Setting `ZSTEP_QWEN4_MTP_MAX_BATCH_SIZE` up to 64 enables graphed MTP-3
    buckets `(24, 32, 48, 64)`.
    """
    width = max(1, num_spec_tokens + 1)
    hard_cap = max(1, min(max_seqs, max_step_tokens // width))
    if configured_max_batch > 0:
        return min(hard_cap, configured_max_batch)
    return min(hard_cap, default_max_batch)


def update_qwen4_mtp_bypass_state(
    *,
    step_slots: Iterable[int],
    start_positions: Iterable[int],
    verified_slots: Iterable[int],
    bypassed_slots: set[int],
    max_batch_size: int,
) -> set[int]:
    """Update per-slot MTP bypass state and return slots bypassed for this step.

    Fresh sequences starting at position 0 clear any prior bypass mark on their
    reused `req_slot`. When verified concurrency exceeds `max_batch_size`, all
    slots in the step are marked bypassed so the batch transitions cleanly to
    CUDA-Graphed non-speculative decode without introducing partial MTP KV gaps.
    Once concurrency drops back within `max_batch_size`, already-bypassed slots
    finish on non-speculative decode while newly arrived sequences resume MTP.
    """
    all_step_slots = tuple(step_slots)
    for slot, start_pos in zip(all_step_slots, start_positions, strict=True):
        if start_pos == 0:
            bypassed_slots.discard(slot)

    active_verified = tuple(verified_slots)
    if max_batch_size <= 0 or len(active_verified) > max_batch_size:
        bypassed_slots.update(all_step_slots)
        return set(all_step_slots)

    return {slot for slot in all_step_slots if slot in bypassed_slots}
