# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""Unit & structural ratchet tests for SM120 DeepSeek-V4.1 Wave-10 & vLLM 0.31/0.34 compat."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


def test_compute_prefill_mqa_logits_compat_vllm_031_and_034() -> None:
    torch = pytest.importorskip("torch")
    from zstep_worker.kernels_sm120 import candidate_mqa

    ks = torch.tensor([0, 4], dtype=torch.int32)
    ke = torch.tensor([4, 10], dtype=torch.int32)
    q = (torch.zeros((2, 32, 128), dtype=torch.float32), None)
    kv = (torch.zeros((10, 128), dtype=torch.float32), torch.ones((10,), dtype=torch.float32))
    weights = torch.ones((2, 32), dtype=torch.float32)

    # vLLM 0.31.0 signature: clean_logits=False, uncompressed [M, total_k]
    calls_031: list[dict] = []

    def fn_031(q_arg, kv_arg, w_arg, cu_ks, cu_ke, clean_logits=True):
        calls_031.append({"clean_logits": clean_logits})
        return torch.zeros((2, 10), dtype=torch.float32)

    candidate_mqa._FP8_FP4_MQA_SUPPORTS_MAX_SEQLEN_K = None
    logits_031, rs_031, re_031 = candidate_mqa.compute_prefill_mqa_logits_compat(
        fn_031, q, kv, weights, ks, ke, max_seqlen_k=6
    )
    assert calls_031 == [{"clean_logits": False}]
    assert logits_031.shape == (2, 10)
    assert rs_031 is ks
    assert re_031 is ke

    # vLLM 0.34.0 signature: max_seqlen_k, compressed left-aligned [M, max_seqlen_k]
    calls_034: list[int] = []

    def fn_034(q_arg, kv_arg, w_arg, cu_ks, cu_ke, max_seqlen_k, logits_dtype=torch.float32):
        calls_034.append(max_seqlen_k)
        return torch.zeros((2, max_seqlen_k), dtype=logits_dtype)

    candidate_mqa._FP8_FP4_MQA_SUPPORTS_MAX_SEQLEN_K = None
    logits_034, rs_034, re_034 = candidate_mqa.compute_prefill_mqa_logits_compat(
        fn_034, q, kv, weights, ks, ke, max_seqlen_k=6
    )
    assert calls_034 == [6]
    assert logits_034.shape == (2, 6)
    assert rs_034 is None
    assert torch.equal(re_034, torch.tensor([4, 6], dtype=torch.int32))
    candidate_mqa._FP8_FP4_MQA_SUPPORTS_MAX_SEQLEN_K = None


def test_call_sparse_attn_indexer_compat_vllm_031_and_034() -> None:
    torch = pytest.importorskip("torch")
    from zstep_worker.kernels_sm120 import candidate_mqa

    captured_031: list[tuple] = []

    def sai_031(
        hidden_states,
        k_cache_prefix,
        kv_cache,
        q_vals,
        q_sc,
        k,
        weights,
        quant_block_size,
        scale_fmt,
        topk_tokens,
        head_dim,
        max_model_len,
        max_total_seq_len,
        topk_indices_buffer,
        skip_k_cache_insert,
        use_pcp,
        dense_mha_metadata_layer_name,
        use_fp4_cache,
        dcp_rank,
        dcp_world_size,
        cp_kv_cache_interleave_size,
        skip_topk_buffer_clear,
        candidate_blocks,
        candidate_block_size,
        candidate_write,
        topk_backend,
    ):
        captured_031.append((cp_kv_cache_interleave_size, topk_backend))
        return "ok_031"

    captured_034: list[tuple] = []

    def sai_034(
        hidden_states,
        k_cache_prefix,
        kv_cache,
        q_vals,
        q_sc,
        k,
        weights,
        quant_block_size,
        scale_fmt,
        topk_tokens,
        head_dim,
        max_model_len,
        max_total_seq_len,
        topk_indices_buffer,
        skip_k_cache_insert,
        use_pcp,
        pcp_shard_decode_requests,
        dense_mha_metadata_layer_name,
        use_fp4_cache,
        dcp_rank,
        dcp_world_size,
        cp_kv_cache_interleave_size,
        skip_topk_buffer_clear,
        candidate_blocks=None,
        candidate_block_size=8,
        candidate_write=False,
        topk_backend="auto",
        logits_dtype=None,
        dcp_direct_topk_max_rows=0,
    ):
        captured_034.append(
            (pcp_shard_decode_requests, cp_kv_cache_interleave_size, logits_dtype)
        )
        return "ok_034"

    indexer = SimpleNamespace(
        k_cache=SimpleNamespace(prefix="layer.0", kv_cache=torch.empty(0)),
        quant_block_size=128,
        scale_fmt="ue8m0",
        topk_tokens=2048,
        head_dim=128,
        max_model_len=32768,
        max_total_seq_len=4096,
        topk_indices_buffer=torch.empty(0),
        skip_k_cache_insert=False,
        use_pcp=False,
        pcp_shard_decode_requests=True,
        dense_mha_metadata_layer_name="layer.0.attn",
        use_fp4_cache=False,
        dcp_rank=0,
        dcp_world_size=1,
        _parallel_config=SimpleNamespace(cp_kv_cache_interleave_size=2),
        skip_topk_buffer_clear=False,
        candidate_blocks=None,
        candidate_block_size=8,
        candidate_write=False,
        topk_backend="auto",
        logits_dtype=torch.float32,
        dcp_direct_topk_max_rows=0,
    )

    h = torch.empty(0)
    assert (
        candidate_mqa.call_sparse_attn_indexer_compat(
            sai_031, indexer, h, h, None, None, h
        )
        == "ok_031"
    )
    assert captured_031 == [(2, "auto")]
    assert (
        candidate_mqa.call_sparse_attn_indexer_compat(
            sai_034, indexer, h, h, None, None, h
        )
        == "ok_034"
    )
    assert captured_034 == [(True, 2, torch.float32)]


def test_shm_v5_ar_mhc_decode_header_layout_disjoint_from_abort_flag() -> None:
    """Ratchet: PAIR4=0 and PAIR4=1 flag ranges must stay disjoint and preserve abort slot."""
    shm_py = (
        Path(__file__).resolve().parents[1]
        / "zstep_worker"
        / "kernels_sm120"
        / "shm_allreduce.py"
    ).read_text(encoding="utf-8")
    assert "SHM_V5_HEADER_BYTES = 131072" in shm_py
    assert "SHM_V5_ABORT_OFFSET = 98304" in shm_py
    shm_v5_header_bytes = 131072
    shm_v5_abort_offset = 98304

    # PAIR4=1 (128 CTAs x 4 same-parity peers x 64B = 32768B per phase)
    p1_p2_end = 128 * 4 * 64
    p1_p3_end = 32768 + 128 * 4 * 64
    p1_done_end = 65536 + 128 * 4 * 64
    assert p1_p2_end == 32768
    assert p1_p3_end == 65536
    assert p1_done_end == shm_v5_abort_offset == 98304

    # PAIR4=0 (16 CTAs max x 8 ranks x 64B = 8192B per phase), placed after [98304, 98368)
    p0_ready_start = 98368
    p0_ready_end = p0_ready_start + 16 * 8 * 64
    p0_done_start = 106560
    p0_done_end = p0_done_start + 16 * 8 * 64
    assert p0_ready_start >= shm_v5_abort_offset + 64
    assert p0_ready_end == p0_done_start
    assert p0_done_end <= shm_v5_header_bytes

    cu_src = (
        Path(__file__).resolve().parents[1]
        / "zstep_worker"
        / "kernels_sm120"
        / "csrc"
        / "shm_allreduce_kernels.cu"
    ).read_text(encoding="utf-8")
    assert "98368 + (b * 8 +" in cu_src
    assert "106560 + (b * 8 +" in cu_src
    assert "local_top2_bf16_vec1024_kernel" in cu_src
    assert "dspark_markov_top2_bf16_kernel" in cu_src
    assert "sm120_mhc_post_collapse_rmsnorm_320_kernel" in cu_src


def test_argmax_gather_top2_from_local_delegates_to_extension() -> None:
    torch = pytest.importorskip("torch")
    from zstep_worker.kernels_sm120.shm_allreduce import HostMappedShmArgmax

    ext = MagicMock()
    ch = HostMappedShmArgmax.__new__(HostMappedShmArgmax)
    ch.device = torch.device("cpu")
    ch._extension = ext
    ch.step_counter = torch.zeros(1, dtype=torch.int64)
    ch._dev_addr = 0x1000
    ch.max_rows_per_step = 32
    ch.rank = 3
    ch.world_size = 8

    # Guard zero-row no-op
    ch.gather_top2_from_local(
        0,
        local_top2_vals_buf=torch.empty(0),
        local_top2_ids_buf=torch.empty(0, dtype=torch.int32),
        out_tokens=torch.empty(0, dtype=torch.int32),
        out_logprob_bits=torch.empty(0, dtype=torch.int32),
        vocab_per_rank=16160,
        all_ranks=True,
    )
    ext.launch_tp8_argmax_gather_shm.assert_not_called()


def test_tbo_allreduce_records_comm_stream_and_warmup_barriers_before_tbo() -> None:
    dsv41_src = (
        Path(__file__).resolve().parents[1]
        / "zstep_worker"
        / "models"
        / "deepseek_v41.py"
    ).read_text(encoding="utf-8")

    # Multi-stream caching-allocator safety: TBO AllReduce on comm_s must record comm_s on t_c.
    ar_idx = dsv41_src.index("def _launch_ar(t: torch.Tensor, u_idx: int)")
    ar_block = dsv41_src[ar_idx : ar_idx + 500]
    assert "t_c.record_stream(comm_s)" in ar_block

    # Warmup race guard: drain default stream & barrier across all ranks before _run_prefill_tbo.
    tbo_call_idx = dsv41_src.index("tbo_hidden = self._run_prefill_tbo(")
    pre_tbo_block = dsv41_src[tbo_call_idx - 450 : tbo_call_idx]
    assert "torch.cuda.synchronize(self.device)" in pre_tbo_block
    assert "dist.barrier(group=self.exchange_group)" in pre_tbo_block


def test_b12x_linear_scratch_per_stream_isolation_source_ratchet() -> None:
    """Ratchet: b12x linear scratch arenas must be isolated per raw CUDA stream handle."""
    b12x_src = (
        Path(__file__).resolve().parents[1]
        / "zstep_worker"
        / "kernels_sm120"
        / "b12x_dsv41.py"
    ).read_text(encoding="utf-8")

    assert "def _collect_model_linear_stream_ids(" in b12x_src
    assert 'getattr(mod, "aux_stream_list", None)' in b12x_src
    assert "_b12x_fast_plans_by_stream" in b12x_src
    assert "_b12x_ensure_stream_arena" in b12x_src
    assert "Unregistered CUDA stream" in b12x_src

