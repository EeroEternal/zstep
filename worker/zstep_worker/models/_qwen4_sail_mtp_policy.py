# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""Pure CPU-testable bucket selection, buffer sizing, and high-concurrency fallback
policy for Qwen4 SAIL MTP speculative decoding."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import TypeVar

_GraphT = TypeVar("_GraphT")

QWEN4_VERIFY_GRAPH_BUCKETS: tuple[int, ...] = (
    1,
    2,
    4,
    8,
    12,
    16,
    20,
    24,
    28,
    32,
    36,
    40,
    48,
    56,
    64,
    80,
    96,
    112,
    128,
)
QWEN4_MTP_TAIL_BUCKETS: tuple[int, ...] = QWEN4_VERIFY_GRAPH_BUCKETS
DEFAULT_QWEN4_MTP_MAX_BATCH_SIZE: int = 128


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


def resolve_qwen4_verify_scratch_stride(num_spec_tokens: int) -> int:
    """Return per-sequence recurrent rollback scratch slot stride for speculative verify.

    Each verified sequence stores intermediate recurrent states for positions
    `0 .. num_drafts - 1` (`<= num_spec_tokens`). Sizing strictly to
    `max(1, num_spec_tokens)` instead of a hardcoded `8` cuts TP=2 FP32/BF16
    MTP verify SSM scratch HBM by `8 / K` (`2.67x` for `K=3`).
    """
    return max(1, int(num_spec_tokens))


def resolve_sail_gdn_state_dtype_name(configured: str, *, world_size: int) -> str:
    """Resolve effective SAIL GDN recurrent state dtype (`'bf16'` or `'fp32'`).

    In `'auto'` mode, keeps `'fp32'` on `TP >= 8` (preserving 8-card baselines)
    and selects `'bf16'` on `TP <= 4` where each rank owns 2x-4x more GDN
    V-heads, halving SSM HBM footprint and per-step GDN state memory traffic.
    """
    mode = configured.strip().lower()
    if mode == "bf16":
        return "bf16"
    if mode == "fp32":
        return "fp32"
    if mode == "auto":
        return "bf16" if world_size <= 4 else "fp32"
    raise ValueError(f"Unsupported sail_gdn_state_dtype={configured!r}")


def resolve_sail_ple_offload(
    mode: str,
    *,
    world_size: int,
    local_ple_bytes: int,
    auto_threshold_bytes: int = 8 * 1024 * 1024 * 1024,
) -> bool:
    """Resolve whether to offload SAIL PLE n-gram shards to UVA pinned host RAM.

    In `'auto'` mode, offloads only on `TP <= 2` when the local PLE shard is at
    least `8 GiB` so 2-card deployments preserve HBM for the KV cache pool while
    8-card deployments keep PLE shards resident in HBM.
    """
    norm = mode.strip().lower()
    if norm in ("on", "1", "true", "yes"):
        return True
    if norm in ("off", "0", "false", "no"):
        return False
    if norm == "auto":
        return world_size <= 2 and local_ple_bytes >= auto_threshold_bytes
    raise ValueError(f"Unsupported qwen4_ple_offload={mode!r}")


def resolve_sail_sp_hc_min_rows(world_size: int) -> int:
    """Return minimum prefill token count to enable Sequence-Parallel HC on SAIL.

    On `TP >= 4` (`128` tokens), 4x-8x HC compute/HBM reduction amortizes the
    extra `all_gather + reduce_scatter` per layer. On `TP == 2`, SP-HC only
    halves HC work and measured PPU-ZW810E PCCL AG+RS latency breaks even at
    `2048` tokens (regressing `+18.4 ms` at `1024` tokens), so gating at `2048`
    avoids 160 collectives on 1K-token prefills.
    """
    return 2048 if world_size <= 2 else 128


def compute_sail_ipc_buffer_bytes(
    *,
    world_size: int,
    ar_algo: str,
    max_bf16_ar_elements: int,
    max_f32_ar_elements: int,
    max_bf16_ag_input_elements: int,
    max_top2_rows: int,
) -> int:
    """Compute exact per-rank `PpuIcnCollectives` IPC HBM allocation in bytes."""
    num_ring_slots = 4
    max_ranks = 8
    header_bytes = 524288
    top2_header_bytes = 8192

    def align_up(v: int, a: int) -> int:
        return (v + a - 1) & ~(a - 1)

    use_ring4 = ar_algo == "ring4_icn" and world_size == 8
    bf16_inbox = align_up(align_up(max_bf16_ar_elements, 64) * 2, 4096)
    if use_ring4:
        bf16_stride = 5 * bf16_inbox
    elif world_size == 2:
        bf16_stride = bf16_inbox
    else:
        bf16_stride = 2 * world_size * bf16_inbox
    bf16_ar_bytes = align_up(header_bytes + num_ring_slots * bf16_stride, 65536)

    f32_inbox = align_up(align_up(max_f32_ar_elements, 64) * 4, 4096)
    f32_stride = 3 * f32_inbox if use_ring4 else 2 * world_size * f32_inbox
    f32_ar_bytes = align_up(header_bytes + num_ring_slots * f32_stride, 65536)

    ag_inbox = align_up(align_up(max_bf16_ag_input_elements, 64) * 2, 4096)
    bf16_ag_bytes = align_up(header_bytes + num_ring_slots * world_size * ag_inbox, 65536)

    top2_rows = max(64, max_top2_rows)
    top2_bytes = align_up(top2_header_bytes + num_ring_slots * max_ranks * (top2_rows * 2) * 8, 65536)

    small_inbox = align_up(65536, 4096)
    small_stride = small_inbox if world_size == 2 else 2 * world_size * small_inbox
    small_ar_bytes = align_up(header_bytes + num_ring_slots * small_stride, 65536)

    total = bf16_ar_bytes + f32_ar_bytes + bf16_ag_bytes + top2_bytes + small_ar_bytes
    if use_ring4:
        med_inbox = align_up(524288, 4096)
        total += align_up(header_bytes + num_ring_slots * 2 * max_ranks * med_inbox, 65536)
        f32_small_inbox = align_up(262144, 4096)
        total += align_up(header_bytes + num_ring_slots * 2 * max_ranks * f32_small_inbox, 65536)
    return total


def estimate_qwen4_sail_kv_bytes_per_page(
    *,
    num_full_layers: int,
    has_mtp: bool,
    page_block_tokens: int,
    head_dim: int = 256,
    indexer_head_dim: int = 128,
    indexer_compress_ratio: int = 4,
) -> int:
    """Return per-rank BF16 KV + QSA compressed-indexer bytes for one physical KV page."""
    total_layers = max(0, num_full_layers) + (1 if has_mtp else 0)
    kv_elems_per_layer = page_block_tokens * head_dim * 2
    idx_elems_per_layer = (page_block_tokens // max(1, indexer_compress_ratio)) * indexer_head_dim
    return total_layers * (kv_elems_per_layer + idx_elems_per_layer) * 2


def resolve_qwen4_longctx_seq_tiers(
    max_model_len: int,
    *,
    indexer_budget: int = 2048,
) -> tuple[int, ...]:
    """Return sorted sequence-length capture tiers for QSA long-context CUDA Graphs.

    Splitting 1M capture into ``(16384, 147456, 1048576)`` avoids launching 1M-width
    indexer score/gather grids during 8K/32K/128K serving while leaving 16K tokens
    of output headroom above 128K prompts so 128K+output decoding never overflows
    into the batch-8 1M tier.
    """
    if max_model_len <= indexer_budget:
        return ()
    tiers: list[int] = []
    for cap in (16_384, 147_456):
        if indexer_budget < cap < max_model_len:
            tiers.append(cap)
    tiers.append(max_model_len)
    return tuple(tiers)


def qwen4_longctx_tier_max_batch(tier_len: int, max_batch: int) -> int:
    """Cap long-context graph capture batch sizes to match realistic KV-pool occupancy."""
    if tier_len > 262_144:
        return min(max_batch, 8)
    if tier_len > 65_536:
        return min(max_batch, 64)
    return max_batch


def select_qwen4_longctx_graph(
    num_seqs: int,
    max_seq_len: int,
    graphs_by_tier: Mapping[int, Mapping[int, _GraphT]],
) -> tuple[int, int, _GraphT] | None:
    """Select ``(tier_len, batch_bucket, graph)`` covering ``(num_seqs, max_seq_len)``."""
    if num_seqs <= 0:
        return None
    for tier_len in sorted(graphs_by_tier.keys()):
        if max_seq_len > tier_len:
            continue
        tier_graphs = graphs_by_tier[tier_len]
        for b in sorted(tier_graphs.keys()):
            if b >= num_seqs:
                return tier_len, b, tier_graphs[b]
    return None


def find_qwen4_spec_verify_seq_indices(
    query_start_loc: Sequence[int],
    sample_rows: Sequence[int],
    *,
    is_speculative: bool,
    is_decode: bool,
) -> list[int]:
    """Identify sequence indices in a pure-verify or mixed step that require rollback checkpoints.

    In both pure speculative verify steps and mixed (verify + chunked prefill) steps, a
    sequence is a multi-token speculative verification sequence iff ``is_speculative`` is
    active, the step is not decode-only, the sequence spans more than 1 token, and its
    first token row ``begin`` is in ``sample_rows`` (prefill sequences with ``len > 1``
    never sample ``begin``; they sample either no rows or only ``end - 1``).
    """
    if not is_speculative or is_decode:
        return []
    num_seqs = len(query_start_loc) - 1
    if num_seqs <= 0 or len(sample_rows) == 0:
        return []
    total_tokens = int(query_start_loc[-1])
    if len(sample_rows) == total_tokens:
        return [
            seq_idx
            for seq_idx in range(num_seqs)
            if int(query_start_loc[seq_idx + 1]) - int(query_start_loc[seq_idx]) > 1
        ]
    sample_set = {int(r) for r in sample_rows}
    out: list[int] = []
    for seq_idx in range(num_seqs):
        beg = int(query_start_loc[seq_idx])
        end = int(query_start_loc[seq_idx + 1])
        if end - beg > 1 and beg in sample_set:
            out.append(seq_idx)
    return out


def find_qwen4_mixed_short_prefix_split(
    q_lens: Sequence[int],
    *,
    short_max_len: int = 8,
    long_min_len: int = 64,
) -> tuple[int, int, int] | None:
    """Return ``(n_short, short_max_q, long_max_q)`` for a mixed step with a contiguous
    prefix of short verify/decode sequences (``len <= short_max_len``) followed by one or
    more long prefill sequences (``max_len >= long_min_len``).

    Splitting Region 0 (short verify/decode) from Region 1 (long prefill) lets GDN run the
    register-resident varlen recurrence on Region 0 and chunk-64 WY on Region 1, and lets
    QSA run split-K grouped verify on Region 0 and tiled prefill on Region 1 with zero
    padded/empty CTAs across heterogeneous lengths.
    """
    n = len(q_lens)
    if n < 2:
        return None
    n_short = 0
    short_max = 0
    while n_short < n:
        lv = int(q_lens[n_short])
        if lv > short_max_len:
            break
        if lv > short_max:
            short_max = lv
        n_short += 1
    if n_short == 0 or n_short == n:
        return None
    long_max = max(int(q_lens[i]) for i in range(n_short, n))
    if long_max < long_min_len:
        return None
    return n_short, short_max, long_max
