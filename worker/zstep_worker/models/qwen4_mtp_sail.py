# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""Native Qwen4 (`qwen4_moe` / `qwen4_exp`) 1-layer QSA+MoE Multi-Token Predictor on SAIL.

Matches `Qwen4ExpMultiTokenPredictor` (`residual_linear_shared` fusion):
  1. `e_norm = GemmaRMSNorm(embed(input_ids), pre_fc_norm_embedding)` (`[T, H]`)
  2. `h_norm = GemmaRMSNorm(multi_hidden, pre_fc_norm_hidden)` (`[T, hc_count * H]`)
  3. `fc_emb = F.linear(e_norm, fc_embedding_w)` (`[T, H]`)
  4. `fc_hid = F.linear(h_norm.view(T, hc_count, H), fc_hidden_w)` (`[T, hc_count, H]`)
  5. `hyper = (fc_hid + fc_emb.unsqueeze(1)).reshape(T, hc_count * H)`
  6. `mtp.layers.0`: full QSA (with Block-4 sparse indexer) + Zero-AllToAll EP MoE + HC
  7. `mtp.hyper_connection_mixer` (`use_combine=False`) -> `(sample_hidden [T, H], multi_hidden [T, hc_count * H])`
  8. Shared target `lm_head` -> next draft token; `multi_hidden` feeds the next autoregressive draft step.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

from zstep_worker.kernels_sail.qwen4_exp_ops import (
    gated_residual_inject_and_rmsnorm,
    group_zero_centered_rmsnorm,
    qwen4_attn_prologue,
    qwen4_attn_prologue_with_idx_decode,
    qwen4_bf16_moe_ep8_forward,
    qwen4_paged_gqa_decode_gated,
    qwen4_paged_gqa_decode_sparse_gated,
    qwen4_paged_gqa_prefill_sparse_varlen_gated,
    qwen4_paged_gqa_prefill_varlen_gated,
    qwen4_qsa_idx_compress_prefill,
)
from zstep_worker.spec_decode import VerifiedSequence


class Qwen4MtpSailDrafter:
    """1-layer QSA+MoE Multi-Token Predictor for Qwen4-35B-A3B on PPU-ZW810E (TP=2/4/8)."""

    def __init__(self, runner: Any) -> None:
        self.runner = runner
        self.cfg = runner.cfg
        self.device = runner.device
        self.rank: int = runner.rank
        self.world_size: int = runner.world_size
        self.num_draft_tokens: int = int(runner.num_spec_tokens)
        self.eps: float = float(self.cfg.rms_norm_eps)
        self.sm_scale: float = 1.0 / math.sqrt(self.cfg.head_dim)
        self.idx_sm_scale: float = 1.0 / math.sqrt(self.cfg.indexer_head_dim)

        # Dedicated 1-layer KV + QSA indexer caches for MTP
        num_pages = runner.num_kv_pages + 1
        blk = runner.page_block_tokens
        hd = self.cfg.head_dim
        self.k_cache = torch.zeros((num_pages, blk, hd), dtype=torch.bfloat16, device=self.device)
        self.v_cache = torch.zeros((num_pages, blk, hd), dtype=torch.bfloat16, device=self.device)
        self.idx_k_comp_cache = torch.zeros(
            (num_pages, blk // self.cfg.indexer_compress_ratio, self.cfg.indexer_head_dim),
            dtype=torch.bfloat16,
            device=self.device,
        )
        self.idx_k_raw_tail = torch.zeros(
            (runner.max_seqs, self.cfg.indexer_compress_ratio - 1, self.cfg.indexer_head_dim),
            dtype=torch.bfloat16,
            device=self.device,
        )

        self._load_weights()

        # Pre-allocated staging & workspace buffers
        mt = runner.max_step_tokens
        max_b = runner.max_seqs
        k = self.num_draft_tokens
        h = self.cfg.hidden_size
        hc = self.cfg.hc_count

        self.tokens_cpu = torch.zeros(mt, dtype=torch.int64, pin_memory=True)
        self.positions_cpu = torch.zeros(mt, dtype=torch.int32, pin_memory=True)
        self.req_slots_cpu = torch.zeros(mt, dtype=torch.int32, pin_memory=True)
        self.slot_mapping_cpu = torch.zeros(mt, dtype=torch.int64, pin_memory=True)
        self.block_table_cpu = torch.zeros(
            (1, runner.max_pages_per_seq), dtype=torch.int32, pin_memory=True
        )
        self.seq_lens_cpu = torch.zeros(1, dtype=torch.int32, pin_memory=True)
        self.qsl_cpu = torch.zeros(2, dtype=torch.int32, pin_memory=True)
        self.row_seq_ids_cpu = torch.zeros(mt, dtype=torch.int32, pin_memory=True)

        self.tokens_gpu = torch.zeros(mt, dtype=torch.int64, device=self.device)
        self.positions_gpu = torch.zeros(mt, dtype=torch.int32, device=self.device)
        self.req_slots_gpu = torch.zeros(mt, dtype=torch.int32, device=self.device)
        self.slot_mapping_gpu = torch.zeros(mt, dtype=torch.int64, device=self.device)
        self.block_table_gpu = torch.zeros(
            (1, runner.max_pages_per_seq), dtype=torch.int32, device=self.device
        )
        self.seq_lens_gpu = torch.zeros(1, dtype=torch.int32, device=self.device)
        self.qsl_gpu = torch.zeros(2, dtype=torch.int32, device=self.device)
        self.row_seq_ids_gpu = torch.zeros(mt, dtype=torch.int32, device=self.device)

        self.hyper_buf = torch.empty((mt, hc * h), dtype=torch.bfloat16, device=self.device)
        self.hc_norm_buf = torch.empty((mt, hc * h), dtype=torch.bfloat16, device=self.device)
        self.accept_multi_h_buf = torch.empty(
            (k + 1, hc * h), dtype=torch.bfloat16, device=self.device
        )
        self.step_multi_h_buf = torch.empty((1, hc * h), dtype=torch.bfloat16, device=self.device)
        tail_n = max(1, k - 1)
        self.tail_positions_cpu = torch.zeros(tail_n, dtype=torch.int32, pin_memory=True)
        self.tail_positions_gpu = torch.zeros(tail_n, dtype=torch.int32, device=self.device)
        self.tail_slot_mapping_cpu = torch.zeros(tail_n, dtype=torch.int64, pin_memory=True)
        self.tail_slot_mapping_gpu = torch.zeros(tail_n, dtype=torch.int64, device=self.device)
        self.tail_seq_lens_cpu = torch.zeros(tail_n, dtype=torch.int32, pin_memory=True)
        self.tail_seq_lens_gpu = torch.zeros(tail_n, dtype=torch.int32, device=self.device)
        self.tail_draft_out_gpu = torch.zeros((k,), dtype=torch.int32, device=self.device)
        self.draft_tokens_gpu = torch.zeros((max_b, k), dtype=torch.int32, device=self.device)
        self.draft_tokens_cpu = torch.zeros((max_b, k), dtype=torch.int32, pin_memory=True)
        self._draft_done_event = torch.cuda.Event()
        self._pending_chunk_tail: dict[int, tuple[int, torch.Tensor]] = {}
        self.mtp_accept_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.mtp_tail_graph: torch.cuda.CUDAGraph | None = None

        if self.rank == 0:
            print(
                f"[MTP] Qwen4MtpSailDrafter loaded (k={self.num_draft_tokens}, "
                f"kv_pages={num_pages}, TP={self.world_size})",
                flush=True,
            )

    def _load_weights(self) -> None:
        from zstep_worker.models.qwen4_exp_sail import (
            _FullLayerWeights,
            _GatedResidualWeights,
            _MoeWeights,
        )

        runner = self.runner
        r = self.rank
        idx_path = Path(runner.model_dir) / "model.safetensors.index.json"
        weight_map: dict[str, str] = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        handles: dict[str, Any] = {}

        def get_slice(name: str) -> Any:
            fname = weight_map[name]
            h = handles.get(fname)
            if h is None:
                h = safe_open(str(Path(runner.model_dir) / fname), framework="pt", device="cpu")
                handles[fname] = h
            return h.get_slice(name)

        def load_full(name: str, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
            return runner._pinned_to_gpu(get_slice(name)[:].to(dtype))

        def load_hc(prefix: str, *, use_combine: bool) -> _GatedResidualWeights:
            w_down_cpu = get_slice(f"{prefix}.input_mix_weight_down.weight")[:].to(torch.bfloat16)
            if use_combine:
                w_inj_cpu = get_slice(f"{prefix}.block_inject_weight.weight")[:].to(torch.bfloat16)
                w_down_inj = runner._pinned_to_gpu(torch.cat([w_down_cpu, w_inj_cpu], dim=0))
            else:
                w_down_inj = runner._pinned_to_gpu(w_down_cpu)
            return _GatedResidualWeights(
                hc_norm_w=load_full(f"{prefix}.hc_norm.weight"),
                w_down_inj=w_down_inj,
                w_up=load_full(f"{prefix}.input_mix_weight_up.weight"),
                has_inject=use_combine,
            )

        self.pre_fc_norm_embedding = load_full("mtp.pre_fc_norm_embedding.weight")
        self.pre_fc_norm_hidden = load_full("mtp.pre_fc_norm_hidden.weight")
        self.fc_embedding_w = load_full("mtp.fc_embedding.weight")
        self.fc_hidden_w = load_full("mtp.fc_hidden.weight")
        self.final_hc = load_hc("mtp.hyper_connection_mixer", use_combine=False)

        lpfx = "mtp.layers.0"
        attn_hc = load_hc(f"{lpfx}.attn_hyper_connection", use_combine=True)
        mlp_hc = load_hc(f"{lpfx}.mlp_hyper_connection", use_combine=True)

        # MoE weights (identical Zero-AllToAll EP sharding to backbone)
        mpfx = f"{lpfx}.mlp"
        shared_local = self.cfg.shared_expert_intermediate_size // self.world_size
        e_start = r * runner.experts_per_rank
        e_end = e_start + runner.experts_per_rank
        w_gate_cpu = get_slice(f"{mpfx}.gate.weight")[:].to(torch.bfloat16)
        w_sgate_cpu = get_slice(f"{mpfx}.shared_expert_gate.weight")[:].to(torch.bfloat16)
        s_g = get_slice(f"{mpfx}.shared_expert.gate_proj.weight")[
            r * shared_local : (r + 1) * shared_local
        ].to(torch.bfloat16)
        s_u = get_slice(f"{mpfx}.shared_expert.up_proj.weight")[
            r * shared_local : (r + 1) * shared_local
        ].to(torch.bfloat16)
        w_router_shared_gu = runner._pinned_to_gpu(
            torch.cat([w_gate_cpu, w_sgate_cpu, s_g, s_u], dim=0)
        )
        w_shared_down = runner._pinned_to_gpu(
            get_slice(f"{mpfx}.shared_expert.down_proj.weight")[
                :, r * shared_local : (r + 1) * shared_local
            ].to(torch.bfloat16)
        )
        w_experts_gu = runner._pinned_to_gpu(
            get_slice(f"{mpfx}.experts.gate_up_proj")[e_start:e_end].to(torch.bfloat16)
        )
        w_experts_down = runner._pinned_to_gpu(
            get_slice(f"{mpfx}.experts.down_proj")[e_start:e_end].to(torch.bfloat16)
        )
        e2l = torch.full((self.cfg.num_experts,), -1, dtype=torch.int32, device=self.device)
        e2l[e_start:e_end] = torch.arange(
            runner.experts_per_rank, dtype=torch.int32, device=self.device
        )
        moe = _MoeWeights(
            w_router_shared_gu=w_router_shared_gu,
            w_shared_down=w_shared_down,
            w_experts_gu=w_experts_gu,
            w_experts_down=w_experts_down,
            expert_to_local=e2l,
        )

        # QSA weights (identical TP sharding to backbone full_attention layers)
        apfx = f"{lpfx}.self_attn"
        qp_l = runner.q_proj_local_dim
        qo_l = runner.q_out_local_dim
        hd = self.cfg.head_dim
        kv_head_idx = (
            r // max(1, self.world_size // self.cfg.num_key_value_heads)
        ) % self.cfg.num_key_value_heads
        wq = get_slice(f"{apfx}.q_proj.weight")[r * qp_l : (r + 1) * qp_l]
        wk = get_slice(f"{apfx}.k_proj.weight")[kv_head_idx * hd : (kv_head_idx + 1) * hd]
        wv = get_slice(f"{apfx}.v_proj.weight")[kv_head_idx * hd : (kv_head_idx + 1) * hd]
        w_idx_qk = get_slice(f"{apfx}.indexer.index_qk_proj.weight")[:]
        w_qkv_idx = runner._pinned_to_gpu(
            torch.cat([wq, wk, wv, w_idx_qk], dim=0).to(torch.bfloat16)
        )
        self.layer = _FullLayerWeights(
            layer_idx=self.cfg.num_hidden_layers,
            kv_idx=0,
            attn_hc=attn_hc,
            mlp_hc=mlp_hc,
            w_qkv_idx=w_qkv_idx,
            q_norm_w=load_full(f"{apfx}.q_norm.weight"),
            k_norm_w=load_full(f"{apfx}.k_norm.weight"),
            idx_q_norm_w=load_full(f"{apfx}.indexer.q_layernorm.weight"),
            idx_k_norm_w=load_full(f"{apfx}.indexer.k_layernorm.weight"),
            w_o_proj=runner._pinned_to_gpu(
                get_slice(f"{apfx}.o_proj.weight")[:, r * qo_l : (r + 1) * qo_l].to(torch.bfloat16)
            ),
            moe=moe,
        )
        handles.clear()

    def reset_caches(self) -> None:
        self.k_cache.zero_()
        self.v_cache.zero_()
        self.idx_k_comp_cache.zero_()
        self.idx_k_raw_tail.zero_()
        self._pending_chunk_tail.clear()

    def capture_graphs(
        self, graph_pool: Any, capture_stream: torch.cuda.Stream
    ) -> None:
        """Capture CUDA Graphs for MTP accept-update (m=1..K+1) and K-1 autoregressive tail."""
        runner = self.runner
        k = self.num_draft_tokens
        self.block_table_gpu.zero_()
        self.req_slots_gpu[: k + 1].zero_()
        self.row_seq_ids_gpu[: k + 1].zero_()
        self.tokens_gpu[: k + 1].zero_()
        self.accept_multi_h_buf.zero_()
        self.step_multi_h_buf.zero_()

        for m in range(1, k + 2):
            self.positions_gpu[:m].copy_(
                torch.arange(1, m + 1, dtype=torch.int32, device=self.device)
            )
            self.slot_mapping_gpu[:m].copy_(
                torch.arange(1, m + 1, dtype=torch.int64, device=self.device)
            )
            self.seq_lens_gpu.fill_(m + 1)
            self.qsl_gpu[0] = 0
            self.qsl_gpu[1] = m
            with torch.cuda.stream(capture_stream):
                for _ in range(2):
                    sh, mh = self._forward_mtp(
                        tokens_gpu=self.tokens_gpu[:m],
                        positions_gpu=self.positions_gpu[:m],
                        req_slots_gpu=self.req_slots_gpu[:m],
                        slot_mapping_gpu=self.slot_mapping_gpu[:m],
                        block_table_gpu=self.block_table_gpu,
                        seq_lens_gpu=self.seq_lens_gpu,
                        query_start_loc_gpu=self.qsl_gpu,
                        row_seq_ids_gpu=self.row_seq_ids_gpu[:m],
                        multi_hidden_in=self.accept_multi_h_buf[:m],
                        rows=m,
                        is_decode=(m == 1),
                        max_seq_len=m,
                    )
                    runner._sample_rows_into_argmax(sh[-1:], None, 1, all_ranks=True)
                    self.tail_draft_out_gpu[0].copy_(runner.out_tokens_gpu[0, 0])
                    self.step_multi_h_buf.copy_(mh[-1:])
            capture_stream.synchronize()

            g_acc = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_acc, pool=graph_pool, stream=capture_stream):
                sh, mh = self._forward_mtp(
                    tokens_gpu=self.tokens_gpu[:m],
                    positions_gpu=self.positions_gpu[:m],
                    req_slots_gpu=self.req_slots_gpu[:m],
                    slot_mapping_gpu=self.slot_mapping_gpu[:m],
                    block_table_gpu=self.block_table_gpu,
                    seq_lens_gpu=self.seq_lens_gpu,
                    query_start_loc_gpu=self.qsl_gpu,
                    row_seq_ids_gpu=self.row_seq_ids_gpu[:m],
                    multi_hidden_in=self.accept_multi_h_buf[:m],
                    rows=m,
                    is_decode=(m == 1),
                    max_seq_len=m,
                )
                runner._sample_rows_into_argmax(sh[-1:], None, 1, all_ranks=True)
                self.tail_draft_out_gpu[0].copy_(runner.out_tokens_gpu[0, 0])
                self.step_multi_h_buf.copy_(mh[-1:])
            capture_stream.synchronize()
            self.mtp_accept_graphs[m] = g_acc

        if k > 1:
            self.tail_positions_gpu.copy_(
                torch.arange(2, k + 1, dtype=torch.int32, device=self.device)
            )
            self.tail_slot_mapping_gpu.copy_(
                torch.arange(2, k + 1, dtype=torch.int64, device=self.device)
            )
            self.tail_seq_lens_gpu.copy_(
                torch.arange(3, k + 2, dtype=torch.int32, device=self.device)
            )
            self.qsl_gpu[0] = 0
            self.qsl_gpu[1] = 1

            def _run_tail() -> None:
                for step in range(1, k):
                    self.tokens_gpu[:1].copy_(runner.out_tokens_gpu[:1, 0].to(torch.int64))
                    sh_s, mh_s = self._forward_mtp(
                        tokens_gpu=self.tokens_gpu[:1],
                        positions_gpu=self.tail_positions_gpu[step - 1 : step],
                        req_slots_gpu=self.req_slots_gpu[:1],
                        slot_mapping_gpu=self.tail_slot_mapping_gpu[step - 1 : step],
                        block_table_gpu=self.block_table_gpu,
                        seq_lens_gpu=self.tail_seq_lens_gpu[step - 1 : step],
                        query_start_loc_gpu=self.qsl_gpu,
                        row_seq_ids_gpu=self.row_seq_ids_gpu[:1],
                        multi_hidden_in=self.step_multi_h_buf,
                        rows=1,
                        is_decode=True,
                        max_seq_len=1,
                    )
                    runner._sample_rows_into_argmax(sh_s, None, 1, all_ranks=True)
                    self.tail_draft_out_gpu[step].copy_(runner.out_tokens_gpu[0, 0])
                    self.step_multi_h_buf.copy_(mh_s)

            with torch.cuda.stream(capture_stream):
                for _ in range(2):
                    _run_tail()
            capture_stream.synchronize()

            g_tail = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_tail, pool=graph_pool, stream=capture_stream):
                _run_tail()
            capture_stream.synchronize()
            self.mtp_tail_graph = g_tail

        self.reset_caches()
        if self.rank == 0:
            print(
                f"[MTP] captured accept_graphs={sorted(self.mtp_accept_graphs.keys())}, "
                f"tail_graph={self.mtp_tail_graph is not None}",
                flush=True,
            )

    def _forward_mtp(
        self,
        *,
        tokens_gpu: torch.Tensor,
        positions_gpu: torch.Tensor,
        req_slots_gpu: torch.Tensor,
        slot_mapping_gpu: torch.Tensor,
        block_table_gpu: torch.Tensor,
        seq_lens_gpu: torch.Tensor,
        query_start_loc_gpu: torch.Tensor,
        row_seq_ids_gpu: torch.Tensor,
        multi_hidden_in: torch.Tensor,
        rows: int,
        is_decode: bool,
        max_seq_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        runner = self.runner
        h = self.cfg.hidden_size
        hc = self.cfg.hc_count
        layer = self.layer

        # 1. Pre-FC norms + residual_linear_shared fusion
        embed = F.embedding(tokens_gpu, runner.embed_tokens_w)
        e_norm = group_zero_centered_rmsnorm(
            embed, self.pre_fc_norm_embedding, group_size=h, eps=self.eps
        )
        h_norm = group_zero_centered_rmsnorm(
            multi_hidden_in, self.pre_fc_norm_hidden, group_size=hc * h, eps=self.eps
        )
        fc_emb = F.linear(e_norm, self.fc_embedding_w)  # [rows, H]
        fc_hid = F.linear(h_norm.view(rows, hc, h), self.fc_hidden_w)  # [rows, hc, H]
        hyper = self.hyper_buf[:rows]
        hyper.copy_((fc_hid + fc_emb.unsqueeze(1)).reshape(rows, hc * h))

        # 2. Attention HC mix -> QSA -> O-proj -> AllReduce
        x_attn, attn_inj = runner._run_gated_residual_pre(hyper, layer.attn_hc, pre_normed=None)
        assert attn_inj is not None

        qkv_idx = F.linear(x_attn, layer.w_qkv_idx)
        is_longctx = (
            not runner._disable_sparse_indexer and max_seq_len > self.cfg.indexer_budget
        )
        if is_decode:
            q, gate, idx_q = qwen4_attn_prologue_with_idx_decode(
                qkv_idx,
                layer.q_norm_w,
                layer.k_norm_w,
                layer.idx_q_norm_w,
                layer.idx_k_norm_w,
                runner.cos_gpu,
                runner.sin_gpu,
                positions_gpu,
                req_slots_gpu,
                slot_mapping_gpu,
                self.k_cache,
                self.v_cache,
                self.idx_k_comp_cache,
                self.idx_k_raw_tail,
                num_active_rows=rows,
                q_out=runner.q_buf,
                gate_out=runner.gate_buf,
                idx_q_out=runner.idx_q_buf,
                write_idx_q=is_longctx,
                page_size=runner.page_block_tokens,
                eps=self.eps,
                n_q_heads=runner.n_q_heads_local,
            )
            if is_longctx:
                attn_out = qwen4_paged_gqa_decode_sparse_gated(
                    q,
                    gate,
                    idx_q,
                    self.k_cache,
                    self.v_cache,
                    self.idx_k_comp_cache,
                    block_table_gpu,
                    seq_lens_gpu,
                    num_active_rows=rows,
                    max_seq_len=max_seq_len,
                    scores_buf=runner.idx_scores_buf,
                    partial_out_buf=runner.gqa_partial_out,
                    partial_lse_buf=runner.gqa_partial_lse,
                    out_buf=runner.attn_out_buf,
                    hist_buf=runner.idx_hist_buf,
                    meta_buf=runner.idx_meta_buf,
                    topk_buf=runner.idx_topk_buf,
                    topk_blocks=self.cfg.indexer_budget // self.cfg.indexer_compress_ratio,
                    budget=self.cfg.indexer_budget,
                    page_size=runner.page_block_tokens,
                    n_q_heads=runner.n_q_heads_local,
                )
            else:
                attn_out = qwen4_paged_gqa_decode_gated(
                    q,
                    gate,
                    self.k_cache,
                    self.v_cache,
                    block_table_gpu,
                    seq_lens_gpu,
                    num_active_rows=rows,
                    partial_out_buf=runner.gqa_partial_out,
                    partial_lse_buf=runner.gqa_partial_lse,
                    out_buf=runner.attn_out_buf,
                    page_size=runner.page_block_tokens,
                    n_q_heads=runner.n_q_heads_local,
                )
        else:
            q, gate = qwen4_attn_prologue(
                qkv_idx,
                layer.q_norm_w,
                layer.k_norm_w,
                runner.cos_gpu,
                runner.sin_gpu,
                positions_gpu,
                slot_mapping_gpu,
                self.k_cache,
                self.v_cache,
                num_active_rows=rows,
                q_out=runner.q_buf,
                gate_out=runner.gate_buf,
                page_size=runner.page_block_tokens,
                eps=self.eps,
                n_q_heads=runner.n_q_heads_local,
            )
            qwen4_qsa_idx_compress_prefill(
                qkv_idx,
                layer.idx_k_norm_w,
                runner.cos_gpu,
                runner.sin_gpu,
                query_start_loc_gpu,
                positions_gpu,
                req_slots_gpu,
                block_table_gpu,
                self.idx_k_comp_cache,
                self.idx_k_raw_tail,
                num_seqs=1,
                max_seq_len=rows,
                eps=self.eps,
                n_q_heads=runner.n_q_heads_local,
            )
            if is_longctx:
                attn_out = qwen4_paged_gqa_prefill_sparse_varlen_gated(
                    q,
                    gate,
                    qkv_idx,
                    layer.idx_q_norm_w,
                    runner.cos_gpu,
                    runner.sin_gpu,
                    self.k_cache,
                    self.v_cache,
                    self.idx_k_comp_cache,
                    block_table_gpu,
                    query_start_loc_gpu,
                    positions_gpu,
                    num_seqs=1,
                    max_seq_len=rows,
                    max_kv_pos=max_seq_len - 1,
                    tile_q_buf=runner.idx_q_buf,
                    out_buf=runner.attn_out_buf,
                    topk_blocks=self.cfg.indexer_budget // self.cfg.indexer_compress_ratio,
                    budget=self.cfg.indexer_budget,
                    page_size=runner.page_block_tokens,
                    n_q_heads=runner.n_q_heads_local,
                )
            else:
                attn_out = qwen4_paged_gqa_prefill_varlen_gated(
                    q,
                    gate,
                    self.k_cache,
                    self.v_cache,
                    block_table_gpu,
                    row_seq_ids_gpu,
                    positions_gpu,
                    out_buf=runner.attn_out_buf,
                    page_size=runner.page_block_tokens,
                    query_start_loc=query_start_loc_gpu,
                    num_seqs=1,
                    max_seq_len=rows,
                    n_q_heads=runner.n_q_heads_local,
                )

        attn_partial = F.linear(
            attn_out.reshape(rows, runner.q_out_local_dim), layer.w_o_proj
        )
        attn_out = runner.icn_comm.all_reduce_bf16(attn_partial, output=runner.ar_out_buf[:rows])

        # 3. Inject attn_out + MLP HC mix -> MoE -> AllReduce
        hyper, mlp_normed = gated_residual_inject_and_rmsnorm(
            hyper,
            attn_out,
            attn_inj,
            layer.mlp_hc.hc_norm_w,
            eps=self.eps,
            normed_out=self.hc_norm_buf[:rows],
        )
        mx, mlp_inj = runner._run_gated_residual_pre(hyper, layer.mlp_hc, pre_normed=mlp_normed)
        assert mlp_inj is not None

        moe_partial = qwen4_bf16_moe_ep8_forward(
            mx,
            layer.moe.w_router_shared_gu,
            layer.moe.w_shared_down,
            layer.moe.w_experts_gu,
            layer.moe.w_experts_down,
            expert_to_local=layer.moe.expert_to_local,
            num_global_experts=self.cfg.num_experts,
            top_k=self.cfg.num_experts_per_tok,
            mid_buf=runner.moe_mid_buf,
            out_buf=runner.moe_out_buf,
            moe_ws=runner.moe_ws,
        )
        moe_out = runner.icn_comm.all_reduce_bf16(moe_partial, output=runner.ar_out_buf[:rows])

        # 4. Inject mlp_out + final hyper_connection_mixer (use_combine=False)
        multi_hidden_out, final_normed = gated_residual_inject_and_rmsnorm(
            hyper,
            moe_out,
            mlp_inj,
            self.final_hc.hc_norm_w,
            eps=self.eps,
            normed_out=self.hc_norm_buf[:rows],
        )
        sample_hidden, _ = runner._run_gated_residual_pre(
            multi_hidden_out, self.final_hc, pre_normed=final_normed
        )
        return sample_hidden, multi_hidden_out

    def _stage_and_run_seq(
        self,
        *,
        tokens: np.ndarray,
        positions: np.ndarray,
        req_slot: int,
        page_table_row: np.ndarray,
        multi_hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows = int(tokens.shape[0])
        runner = self.runner
        self.tokens_cpu[:rows].numpy()[:] = tokens.astype(np.int64, copy=False)
        pos_i32 = positions.astype(np.int32, copy=False)
        self.positions_cpu[:rows].numpy()[:] = pos_i32
        self.req_slots_cpu[:rows].fill_(req_slot)

        pos_i64 = positions.astype(np.int64, copy=False)
        p_col = np.clip(pos_i64 // runner.page_block_tokens, 0, runner.max_pages_per_seq - 1)
        phys_p = page_table_row[p_col].astype(np.int64)
        self.slot_mapping_cpu[:rows].numpy()[:] = (
            phys_p * runner.page_block_tokens + (pos_i64 % runner.page_block_tokens)
        )
        self.block_table_cpu[0].numpy()[:] = page_table_row
        max_seq_len = int(pos_i64[-1]) + 1
        self.seq_lens_cpu[0] = max_seq_len
        self.qsl_cpu[0] = 0
        self.qsl_cpu[1] = rows
        self.row_seq_ids_cpu[:rows].zero_()

        self.tokens_gpu[:rows].copy_(self.tokens_cpu[:rows], non_blocking=True)
        self.positions_gpu[:rows].copy_(self.positions_cpu[:rows], non_blocking=True)
        self.req_slots_gpu[:rows].copy_(self.req_slots_cpu[:rows], non_blocking=True)
        self.slot_mapping_gpu[:rows].copy_(self.slot_mapping_cpu[:rows], non_blocking=True)
        self.block_table_gpu[0].copy_(self.block_table_cpu[0], non_blocking=True)
        self.seq_lens_gpu.copy_(self.seq_lens_cpu, non_blocking=True)
        self.qsl_gpu.copy_(self.qsl_cpu, non_blocking=True)
        self.row_seq_ids_gpu[:rows].copy_(self.row_seq_ids_cpu[:rows], non_blocking=True)

        return self._forward_mtp(
            tokens_gpu=self.tokens_gpu[:rows],
            positions_gpu=self.positions_gpu[:rows],
            req_slots_gpu=self.req_slots_gpu[:rows],
            slot_mapping_gpu=self.slot_mapping_gpu[:rows],
            block_table_gpu=self.block_table_gpu,
            seq_lens_gpu=self.seq_lens_gpu,
            query_start_loc_gpu=self.qsl_gpu,
            row_seq_ids_gpu=self.row_seq_ids_gpu[:rows],
            multi_hidden_in=multi_hidden,
            rows=rows,
            is_decode=(rows == 1),
            max_seq_len=max_seq_len,
        )

    @torch.inference_mode()
    def draft(
        self,
        verified: list[VerifiedSequence],
        *,
        token_ids: np.ndarray,
        positions: np.ndarray,
        req_slot_ids: np.ndarray,
        query_start_loc: np.ndarray,
        page_table_np: np.ndarray,
        target_multi_hidden: torch.Tensor,
    ) -> dict[int, list[int]]:
        """Update MTP KV cache for accepted tokens and draft K future tokens per sequence."""
        runner = self.runner
        by_seq = {seq.batch_index: seq for seq in verified}
        k = self.num_draft_tokens
        max_ctx = min(
            int(runner.max_model_len),
            int(runner.max_pages_per_seq * runner.page_block_tokens),
        )
        drafted_slots: list[tuple[int, int]] = []  # (req_slot, num_drafted)

        for seq_idx in range(len(query_start_loc) - 1):
            begin = int(query_start_loc[seq_idx])
            end = int(query_start_loc[seq_idx + 1])
            if end <= begin:
                continue
            sequence = by_seq.get(seq_idx)
            req_slot = int(req_slot_ids[begin])
            pt_row = page_table_np[req_slot]
            start_pos = int(positions[begin])
            is_continuing_prefill = start_pos > 0 and (
                sequence is None or len(sequence.rows) == 1
            )

            # Partial chunked prefill: shift tokens left by 1 against target_multi_hidden
            if sequence is None:
                prev_tail = self._pending_chunk_tail.pop(req_slot, None)
                if (
                    prev_tail is not None
                    and is_continuing_prefill
                    and prev_tail[0] + 1 == start_pos
                    and prev_tail[0] < max_ctx
                ):
                    prev_pos, prev_h = prev_tail
                    self._stage_and_run_seq(
                        tokens=np.array([token_ids[begin]], dtype=np.int64),
                        positions=np.array([prev_pos], dtype=np.int32),
                        req_slot=req_slot,
                        page_table_row=pt_row,
                        multi_hidden=prev_h,
                    )
                if end - begin > 1:
                    self._stage_and_run_seq(
                        tokens=token_ids[begin + 1 : end],
                        positions=positions[begin : end - 1],
                        req_slot=req_slot,
                        page_table_row=pt_row,
                        multi_hidden=target_multi_hidden[begin : end - 1],
                    )
                self._pending_chunk_tail[req_slot] = (
                    int(positions[end - 1]),
                    target_multi_hidden[end - 1 : end].clone(),
                )
                continue

            prev_tail = self._pending_chunk_tail.pop(req_slot, None)
            if (
                prev_tail is not None
                and is_continuing_prefill
                and prev_tail[0] + 1 == start_pos
                and prev_tail[0] < max_ctx
            ):
                prev_pos, prev_h = prev_tail
                self._stage_and_run_seq(
                    tokens=np.array([token_ids[begin]], dtype=np.int64),
                    positions=np.array([prev_pos], dtype=np.int32),
                    req_slot=req_slot,
                    page_table_row=pt_row,
                    multi_hidden=prev_h,
                )

            if len(sequence.rows) == 1 and end - begin > 1:
                # Full / final prefill chunk: `[p_1, ..., p_{L-1}, t_0]` paired with `h[0..L-1]`
                mtp_tokens = np.empty(end - begin, dtype=np.int64)
                mtp_tokens[:-1] = token_ids[begin + 1 : end]
                mtp_tokens[-1] = sequence.accepted_tokens[0]
                mtp_positions = positions[begin:end].astype(np.int32, copy=False)
                mtp_hidden = target_multi_hidden[begin:end]
            else:
                # Verify or 1-token decode: `accepted_tokens` are already shifted +1
                m_acc = len(sequence.accepted_tokens)
                mtp_tokens = np.asarray(sequence.accepted_tokens, dtype=np.int64)
                acc_rows = sequence.rows[:m_acc]
                r0 = acc_rows[0]
                if acc_rows == tuple(range(r0, r0 + m_acc)):
                    mtp_positions = positions[r0 : r0 + m_acc].astype(np.int32, copy=False)
                    mtp_hidden = target_multi_hidden[r0 : r0 + m_acc]
                else:
                    row_list = list(acc_rows)
                    mtp_positions = positions[row_list].astype(np.int32, copy=False)
                    mtp_hidden = target_multi_hidden[
                        torch.tensor(row_list, dtype=torch.int64, device=self.device)
                    ]

            valid_ctx = (mtp_positions >= 0) & (mtp_positions < max_ctx)
            if not bool(np.all(valid_ctx)):
                if not bool(np.any(valid_ctx)):
                    continue
                mtp_tokens = mtp_tokens[valid_ctx]
                mtp_positions = mtp_positions[valid_ctx]
                mtp_hidden = mtp_hidden[
                    torch.from_numpy(np.flatnonzero(valid_ctx)).to(self.device)
                ]

            m = int(mtp_tokens.shape[0])
            last_pos = int(mtp_positions[-1])
            out_idx = len(drafted_slots)
            if m in self.mtp_accept_graphs and last_pos + 1 <= self.cfg.indexer_budget:
                self.tokens_cpu[:m].numpy()[:] = mtp_tokens.astype(np.int64, copy=False)
                self.positions_cpu[:m].numpy()[:] = mtp_positions.astype(np.int32, copy=False)
                self.req_slots_cpu[:m].fill_(req_slot)
                pos_i64 = mtp_positions.astype(np.int64, copy=False)
                p_col = np.clip(
                    pos_i64 // runner.page_block_tokens, 0, runner.max_pages_per_seq - 1
                )
                phys_p = pt_row[p_col].astype(np.int64)
                self.slot_mapping_cpu[:m].numpy()[:] = (
                    phys_p * runner.page_block_tokens + (pos_i64 % runner.page_block_tokens)
                )
                self.block_table_cpu[0].numpy()[:] = pt_row
                self.seq_lens_cpu[0] = last_pos + 1
                self.qsl_cpu[0] = 0
                self.qsl_cpu[1] = m
                self.row_seq_ids_cpu[:m].zero_()

                self.tokens_gpu[:m].copy_(self.tokens_cpu[:m], non_blocking=True)
                self.positions_gpu[:m].copy_(self.positions_cpu[:m], non_blocking=True)
                self.req_slots_gpu[:m].copy_(self.req_slots_cpu[:m], non_blocking=True)
                self.slot_mapping_gpu[:m].copy_(self.slot_mapping_cpu[:m], non_blocking=True)
                self.block_table_gpu[0].copy_(self.block_table_cpu[0], non_blocking=True)
                self.seq_lens_gpu.copy_(self.seq_lens_cpu, non_blocking=True)
                self.qsl_gpu.copy_(self.qsl_cpu, non_blocking=True)
                self.row_seq_ids_gpu[:m].copy_(self.row_seq_ids_cpu[:m], non_blocking=True)
                self.accept_multi_h_buf[:m].copy_(mtp_hidden)

                self.mtp_accept_graphs[m].replay()
                self.draft_tokens_gpu[out_idx, 0].copy_(self.tail_draft_out_gpu[0])
            else:
                sample_h, multi_h = self._stage_and_run_seq(
                    tokens=mtp_tokens,
                    positions=mtp_positions,
                    req_slot=req_slot,
                    page_table_row=pt_row,
                    multi_hidden=mtp_hidden,
                )
                runner._sample_rows_into_argmax(sample_h[-1:], None, 1, all_ranks=True)
                self.draft_tokens_gpu[out_idx, 0].copy_(runner.out_tokens_gpu[0, 0])
                self.step_multi_h_buf.copy_(multi_h[-1:])

            n_drafted = 1
            if (
                k > 1
                and self.mtp_tail_graph is not None
                and last_pos + k <= min(max_ctx, self.cfg.indexer_budget)
            ):
                tail_pos = np.arange(last_pos + 1, last_pos + k, dtype=np.int64)
                p_col_t = np.clip(
                    tail_pos // runner.page_block_tokens, 0, runner.max_pages_per_seq - 1
                )
                phys_p_t = pt_row[p_col_t].astype(np.int64)
                self.tail_positions_cpu[: k - 1].numpy()[:] = tail_pos.astype(np.int32)
                self.tail_slot_mapping_cpu[: k - 1].numpy()[:] = (
                    phys_p_t * runner.page_block_tokens + (tail_pos % runner.page_block_tokens)
                )
                self.tail_seq_lens_cpu[: k - 1].numpy()[:] = (tail_pos + 1).astype(np.int32)
                self.tail_positions_gpu[: k - 1].copy_(
                    self.tail_positions_cpu[: k - 1], non_blocking=True
                )
                self.tail_slot_mapping_gpu[: k - 1].copy_(
                    self.tail_slot_mapping_cpu[: k - 1], non_blocking=True
                )
                self.tail_seq_lens_gpu[: k - 1].copy_(
                    self.tail_seq_lens_cpu[: k - 1], non_blocking=True
                )
                self.mtp_tail_graph.replay()
                self.draft_tokens_gpu[out_idx, 1:k].copy_(self.tail_draft_out_gpu[1:k])
                n_drafted = k
            else:
                for step in range(1, k):
                    next_pos = last_pos + step
                    if next_pos >= max_ctx:
                        break
                    # Feed previous draft token directly from GPU (zero host sync between steps)
                    self.tokens_gpu[:1].copy_(runner.out_tokens_gpu[:1, 0].to(torch.int64))
                    self.positions_cpu[0] = next_pos
                    p_col = min(
                        next_pos // runner.page_block_tokens, runner.max_pages_per_seq - 1
                    )
                    phys_p = int(pt_row[p_col])
                    self.slot_mapping_cpu[0] = (
                        phys_p * runner.page_block_tokens + (next_pos % runner.page_block_tokens)
                    )
                    self.seq_lens_cpu[0] = next_pos + 1
                    self.positions_gpu[:1].copy_(self.positions_cpu[:1], non_blocking=True)
                    self.slot_mapping_gpu[:1].copy_(self.slot_mapping_cpu[:1], non_blocking=True)
                    self.seq_lens_gpu.copy_(self.seq_lens_cpu, non_blocking=True)

                    sample_h_s, multi_h_s = self._forward_mtp(
                        tokens_gpu=self.tokens_gpu[:1],
                        positions_gpu=self.positions_gpu[:1],
                        req_slots_gpu=self.req_slots_gpu[:1],
                        slot_mapping_gpu=self.slot_mapping_gpu[:1],
                        block_table_gpu=self.block_table_gpu,
                        seq_lens_gpu=self.seq_lens_gpu,
                        query_start_loc_gpu=self.qsl_gpu,
                        row_seq_ids_gpu=self.row_seq_ids_gpu[:1],
                        multi_hidden_in=self.step_multi_h_buf,
                        rows=1,
                        is_decode=True,
                        max_seq_len=next_pos + 1,
                    )
                    runner._sample_rows_into_argmax(sample_h_s, None, 1, all_ranks=True)
                    self.draft_tokens_gpu[out_idx, step].copy_(runner.out_tokens_gpu[0, 0])
                    self.step_multi_h_buf.copy_(multi_h_s)
                    n_drafted += 1

            drafted_slots.append((req_slot, n_drafted))

        if not drafted_slots:
            return {}

        n_out = len(drafted_slots)
        self.draft_tokens_cpu[:n_out].copy_(self.draft_tokens_gpu[:n_out], non_blocking=True)
        self._draft_done_event.record()
        self._draft_done_event.synchronize()
        drafts_np = self.draft_tokens_cpu[:n_out].numpy()
        return {
            req_slot: [int(drafts_np[i, j]) for j in range(n_d)]
            for i, (req_slot, n_d) in enumerate(drafted_slots)
        }
