# Copyright (c) 2026 zstep Contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""DeepSeek-V4.1 native auxiliary-hidden DSpark drafting (CUDA-Graphed, zero NCCL)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from zstep_worker.env_config import WorkerRuntimeConfig
from zstep_worker.kernels_sm120.shm_allreduce import (
    get_host_mapped_allreduce_extension,
)
from zstep_worker.shm_bridge import DECODE_GRAPH_BUCKETS, SeqResult, select_decode_bucket
from zstep_worker.spec_decode import VerifiedSequence


class DeepSeekV41DSparkDrafter:
    def __init__(self, runner: Any) -> None:
        self.runner = runner
        self.model = runner.dspark_model
        config = runner.vllm_config.speculative_config.draft_model_config.hf_config
        self.noise_token_id: int = int(config.dspark_noise_token_id)
        self.num_draft_tokens: int = runner.num_spec_tokens
        self.layer_list: list[str] = list(self.model.get_draft_kv_cache_layer_names())
        self.layer_names: set[str] = set(self.layer_list)
        self.num_draft_layers: int = len(self.layer_list)

        vpr = runner.vocab_per_rank
        rank = getattr(runner, "tp_rank", runner.rank)
        markov_head = self.model.model.markov_head
        self.markov_w1_weight: torch.Tensor = markov_head.markov_w1.weight
        self.markov_w2_shard: torch.Tensor = markov_head.markov_w2.weight[
            rank * vpr : (rank + 1) * vpr
        ].contiguous()
        self.markov_w2_shard_t: torch.Tensor = self.markov_w2_shard.t()

        k = self.num_draft_tokens
        max_draft_rows = min(
            max(256, min(runner.max_graph_bucket, 64) * k),
            runner.max_step_tokens,
        )
        self.draft_buckets: list[int] = [
            b
            for b in DECODE_GRAPH_BUCKETS
            if b <= runner.max_graph_bucket and b * k <= max_draft_rows
        ]
        max_b = self.draft_buckets[-1] if self.draft_buckets else max(1, runner.max_seqs)
        max_rows = max_b * k
        # Every per-batch draft buffer below is sized for ``max_b`` sequences; larger
        # eligible sets must be split (see ``_draft_batch_capped``).
        self.max_draft_batch: int = max_b

        self.draft_qsl_cpu: torch.Tensor = (
            torch.arange(max_b + 1, dtype=torch.int32) * k
        )
        self.draft_qsl_gpu: torch.Tensor = self.draft_qsl_cpu.to(runner.device)
        self.draft_tokens_cpu: torch.Tensor = torch.full(
            (max_rows,), self.noise_token_id, dtype=torch.int32, pin_memory=True
        )
        self.draft_tokens_gpu: torch.Tensor = torch.full(
            (max_rows,), self.noise_token_id, dtype=torch.int32, device=runner.device
        )
        self.draft_positions_cpu: torch.Tensor = torch.zeros(
            max_rows, dtype=torch.int64, pin_memory=True
        )
        self.draft_positions_gpu: torch.Tensor = torch.zeros(
            max_rows, dtype=torch.int64, device=runner.device
        )
        self.draft_slot_mapping_cpu: torch.Tensor = torch.full(
            (max_rows,), -1, dtype=torch.int64, pin_memory=True
        )
        self.draft_slot_mapping_gpu: torch.Tensor = torch.full(
            (max_rows,), -1, dtype=torch.int64, device=runner.device
        )
        self.ctx_positions_cpu: torch.Tensor = torch.zeros(
            max(runner.max_step_tokens, 8192), dtype=torch.int64, pin_memory=True
        )
        self.ctx_positions_gpu: torch.Tensor = torch.zeros(
            max(runner.max_step_tokens, 8192), dtype=torch.int64, device=runner.device
        )
        self.ctx_slot_mapping_cpu: torch.Tensor = torch.full(
            (max(runner.max_step_tokens, 8192),), -1, dtype=torch.int64, pin_memory=True
        )
        self.ctx_slot_mapping_gpu: torch.Tensor = torch.full(
            (max(runner.max_step_tokens, 8192),),
            -1,
            dtype=torch.int64,
            device=runner.device,
        )
        self.ctx_rows_cpu: torch.Tensor = torch.zeros(
            max(runner.max_step_tokens, 8192), dtype=torch.int64, pin_memory=True
        )
        self.ctx_rows_gpu: torch.Tensor = torch.zeros(
            max(runner.max_step_tokens, 8192), dtype=torch.int64, device=runner.device
        )

        self.markov_vec_buf: torch.Tensor = torch.empty(
            (max_b, self.markov_w1_weight.shape[1]),
            dtype=self.markov_w1_weight.dtype,
            device=runner.device,
        )
        self.markov_embeds_buf: torch.Tensor = torch.empty(
            (max_b, k, self.markov_w1_weight.shape[1]),
            dtype=self.markov_w1_weight.dtype,
            device=runner.device,
        )
        self.step_logits_buf: torch.Tensor = torch.empty(
            (max_b, vpr), dtype=torch.bfloat16, device=runner.device
        )
        self.markov_partial_vals: torch.Tensor = torch.empty(
            (max_b * 156 * 2,), dtype=torch.float32, device=runner.device
        )
        self.markov_partial_ids: torch.Tensor = torch.empty(
            (max_b * 156 * 2,), dtype=torch.int32, device=runner.device
        )
        self.markov_done_cnt: torch.Tensor = torch.zeros(
            (max_b,), dtype=torch.int32, device=runner.device
        )
        self._empty_markov_emb: torch.Tensor = torch.empty(
            (0, self.markov_w1_weight.shape[1]),
            dtype=self.markov_w1_weight.dtype,
            device=runner.device,
        )
        self.draft_out_tokens_gpu: torch.Tensor = torch.zeros(
            (k, max_b, 2), dtype=torch.int32, device=runner.device
        )
        self.draft_out_logprobs_gpu: torch.Tensor = torch.zeros(
            (k, max_b, 2), dtype=torch.int32, device=runner.device
        )
        self.draft_out_tokens_cpu: torch.Tensor = torch.zeros(
            (k, max_b), dtype=torch.int32, pin_memory=True
        )
        self.draft_out_tokens_pinned: torch.Tensor = torch.zeros(
            (2, k, max_b), dtype=torch.int32, pin_memory=True
        )
        self.draft_seq_lens_gpu: torch.Tensor = torch.zeros(
            max_b, dtype=torch.int32, device=runner.device
        )
        self.has_confidence_head: bool = (
            getattr(self.model.model, "confidence_head", None) is not None
        )
        self.conf_threshold: float = float(runner.runtime_config.dspark_conf_threshold)
        self.draft_conf_probs_gpu: torch.Tensor = torch.ones(
            (max_b, k), dtype=torch.float32, device=runner.device
        )
        self.draft_conf_probs_cpu: torch.Tensor = torch.ones(
            (2, max_b, k), dtype=torch.float32, pin_memory=True
        )
        self.spec_seq_meta_cpu: torch.Tensor = torch.zeros(
            (max_b, 4), dtype=torch.int64, pin_memory=True
        )
        self.spec_seq_meta_gpu: torch.Tensor = torch.zeros(
            (max_b, 4), dtype=torch.int64, device=runner.device
        )
        self.spec_acc_lens_gpu: torch.Tensor = torch.zeros(
            max_b, dtype=torch.int32, device=runner.device
        )
        self.spec_acc_lens_cpu: torch.Tensor = torch.zeros(
            (2, max_b), dtype=torch.int32, pin_memory=True
        )
        self._ext = get_host_mapped_allreduce_extension()
        self._can_use_fused_markov: bool = (
            self.markov_w1_weight.dtype == torch.bfloat16
            and self.markov_w1_weight.shape[1] == 256
            and self.markov_w1_weight.is_contiguous()
            and self.markov_w2_shard.dtype == torch.bfloat16
            and self.markov_w2_shard.shape[1] == 256
            and self.markov_w2_shard.is_contiguous()
            and vpr % 8 == 0
            and hasattr(self._ext, "launch_dspark_markov_top2_bf16")
        )
        self.draft_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.ctx_store_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.ctx_store_long_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.post_verify_draft_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.post_verify_long_draft_graphs: dict[int, torch.cuda.CUDAGraph] = {}

    def _run_draft_forward_and_markov(self, b: int) -> None:
        runner = self.runner
        k = self.num_draft_tokens
        vpr = runner.vocab_per_rank
        rows = b * k

        head_hidden = self.model(
            input_ids=self.draft_tokens_gpu[:rows],
            positions=self.draft_positions_gpu[:rows],
        )
        normed = self.model.model.norm(head_hidden)
        base_logits = runner.model.compute_logits_local(normed).view(b, k, vpr)
        step_logits = self.step_logits_buf[:b]
        w2_t = self.markov_w2_shard_t
        local_vals = runner.local_max_vals_buf[:b]
        local_ids = runner.local_max_ids_buf[:b]
        prev_tok = self.draft_tokens_gpu[0:rows:k]
        need_conf = self.has_confidence_head and self.conf_threshold > 0.0
        if b <= 12 and self._can_use_fused_markov:
            stream_handle = torch.cuda.current_stream(runner.device).cuda_stream
            for step_idx in range(k):
                emb_out = (
                    self.markov_embeds_buf[:b, step_idx, :]
                    if need_conf
                    else self._empty_markov_emb
                )
                self._ext.launch_dspark_markov_top2_bf16(
                    self.markov_w1_weight,
                    self.markov_w2_shard,
                    base_logits[:, step_idx, :],
                    prev_tok,
                    emb_out,
                    self.markov_partial_vals,
                    self.markov_partial_ids,
                    self.markov_done_cnt,
                    local_vals,
                    local_ids,
                    stream_handle,
                )
                runner.argmax_channel.gather_top2_from_local(
                    b,
                    local_top2_vals_buf=local_vals,
                    local_top2_ids_buf=local_ids,
                    out_tokens=self.draft_out_tokens_gpu[step_idx, :b],
                    out_logprob_bits=self.draft_out_logprobs_gpu[step_idx, :b],
                    vocab_per_rank=vpr,
                    all_ranks=True,
                )
                prev_tok = self.draft_out_tokens_gpu[step_idx, :b, 0]
        else:
            for step_idx in range(k):
                markov_vec = self.markov_embeds_buf[:b, step_idx, :]
                torch.index_select(self.markov_w1_weight, 0, prev_tok, out=markov_vec)
                torch.addmm(
                    base_logits[:, step_idx, :],
                    markov_vec,
                    w2_t,
                    out=step_logits,
                )
                runner.argmax_channel.gather_top2_from_logits(
                    step_logits,
                    local_top2_vals_buf=local_vals,
                    local_top2_ids_buf=local_ids,
                    out_tokens=self.draft_out_tokens_gpu[step_idx, :b],
                    out_logprob_bits=self.draft_out_logprobs_gpu[step_idx, :b],
                    vocab_per_rank=vpr,
                    all_ranks=True,
                )
                prev_tok = self.draft_out_tokens_gpu[step_idx, :b, 0]
        if need_conf:
            conf = self.model.compute_confidence(
                head_hidden,
                self.markov_embeds_buf[:b].reshape(rows, -1),
            )
            self.draft_conf_probs_gpu[:b, :k].copy_(conf.view(b, k))

    def launch_gpu_verify_and_prep(self, b: int, width: int) -> None:
        runner = self.runner
        v_rows = b * width
        d_rows = b * self.num_draft_tokens
        verify_swa = (
            runner.swa_slot_mapping_gpu[:v_rows]
            if getattr(runner, "_swa_pool", None) is not None
            else runner.slot_mapping_gpu[:v_rows]
        )
        stream_handle = torch.cuda.current_stream(runner.device).cuda_stream
        self._ext.launch_dspark_verify_prep(
            runner.out_tokens_gpu[:v_rows],
            runner.token_ids_gpu[:v_rows],
            runner.positions_gpu[:v_rows],
            verify_swa,
            self.spec_seq_meta_gpu[:b],
            self.spec_acc_lens_gpu[:b],
            self.ctx_slot_mapping_gpu[:v_rows],
            self.draft_tokens_gpu[:d_rows],
            self.draft_positions_gpu[:d_rows],
            self.draft_slot_mapping_gpu[:d_rows],
            self.draft_seq_lens_gpu[:b],
            b,
            width,
            self.num_draft_tokens,
            self.noise_token_id,
            stream_handle,
        )

    def has_fused_post_verify_graph(
        self, v_bucket: int, *, is_long: bool = False
    ) -> bool:
        graphs = (
            self.post_verify_long_draft_graphs
            if is_long
            else self.post_verify_draft_graphs
        )
        return v_bucket in graphs

    def build_fused_seq_results(
        self,
        *,
        parity: int,
        num_seqs: int,
        width: int,
        seq_slots_np: np.ndarray,
        pos_starts_np: np.ndarray,
        max_ctx: int,
        seq_max_ctx_np: np.ndarray | None = None,
    ) -> list[SeqResult]:
        k = self.num_draft_tokens
        out_tok_np = self.runner._out_tokens_np[parity]
        out_lp_np = self.runner._out_logprobs_np[parity]
        acc_np = self.spec_acc_lens_cpu[parity, :num_seqs].numpy()
        draft_tok_np = self.draft_out_tokens_pinned[parity, :, :num_seqs].numpy()
        use_conf = (
            self.has_confidence_head
            and self.conf_threshold > 0.0
            and num_seqs >= 8
        )
        conf_np = (
            self.draft_conf_probs_cpu[parity, :num_seqs, :k].numpy()
            if use_conf
            else None
        )
        outputs: list[SeqResult] = []
        for s in range(num_seqs):
            acc = max(1, min(width, int(acc_np[s])))
            v_base = s * width
            accepted = [int(out_tok_np[v_base + j, 0]) for j in range(acc)]
            logprobs = [
                int(out_lp_np[v_base + j, 0]) & 0xFFFF_FFFF for j in range(acc)
            ]
            pos_next = int(pos_starts_np[s]) + acc
            seq_limit = (
                int(seq_max_ctx_np[s]) if seq_max_ctx_np is not None else max_ctx
            )
            max_k = max(0, min(k, seq_limit - pos_next))
            if use_conf and conf_np is not None and max_k > 1:
                keep_k = 1
                cum_p = float(conf_np[s, 0])
                for j in range(1, max_k):
                    cum_p *= float(conf_np[s, j])
                    if cum_p < self.conf_threshold:
                        break
                    keep_k = j + 1
                max_k = keep_k
            next_drafts = [int(draft_tok_np[j, s]) for j in range(max_k)]
            outputs.append(
                SeqResult(
                    req_slot=int(seq_slots_np[s]),
                    accepted_token=accepted[0],
                    accepted_logprob_bits=logprobs[0],
                    accepted_tokens=accepted,
                    accepted_logprobs_bits=logprobs,
                    next_draft_tokens=next_drafts,
                    runner_up_token=int(out_tok_np[v_base, 1]),
                    runner_up_logprob_bits=int(out_lp_np[v_base, 1]) & 0xFFFF_FFFF,
                )
            )
        return outputs

    @torch.inference_mode()
    def capture_graphs(
        self,
        graph_pool: Any,
        capture_stream: torch.cuda.Stream,
    ) -> None:
        if WorkerRuntimeConfig.from_env().disable_draft_graphs:
            return
        from zstep_worker.vllm_compat import get_forward_context_api

        CUDAGraphMode, set_forward_context = get_forward_context_api()

        runner = self.runner
        k = self.num_draft_tokens
        runner.mla_bt_gpu.zero_()
        runner.swa_bt_gpu.zero_()
        runner.comp_bt_gpu.fill_(runner.dummy_comp_block)

        for b in self.draft_buckets:
            rows = b * k
            self.draft_tokens_gpu[:rows].fill_(self.noise_token_id)
            self.draft_tokens_gpu[0:rows:k].zero_()
            self.draft_positions_gpu[:rows].copy_(
                torch.arange(rows, dtype=torch.int64, device=runner.device) % k
            )
            self.draft_slot_mapping_gpu[:rows].fill_(-1)
            self.draft_seq_lens_gpu[:b].fill_(k)
            self.draft_seq_lens_gpu[b:].zero_()
            sl_cpu = torch.full((b,), k, dtype=torch.int32)

            with torch.cuda.stream(capture_stream):
                for w_idx in range(2):
                    attn_meta = runner._build_step_attn_metadata(
                        num_reqs=b,
                        num_tokens=rows,
                        max_query_len=k,
                        max_seq_len=runner.max_model_len,
                        qsl_gpu=self.draft_qsl_gpu[: b + 1],
                        qsl_cpu=self.draft_qsl_cpu[: b + 1],
                        seq_lens_gpu=self.draft_seq_lens_gpu[:b],
                        seq_lens_cpu=sl_cpu,
                        positions_gpu=self.draft_positions_gpu[:rows],
                        slot_mapping_gpu=self.draft_slot_mapping_gpu[:rows],
                        is_prefilling_cpu=runner.decode_is_prefilling_cpu[:b],
                        for_capture=(w_idx == 0),
                        causal=False,
                        only_layer_names=self.layer_names,
                    )
                    with set_forward_context(
                        attn_meta,
                        runner.vllm_config,
                        num_tokens=rows,
                        cudagraph_runtime_mode=CUDAGraphMode.NONE,
                    ):
                        self._run_draft_forward_and_markov(b)
            capture_stream.synchronize()
            dist.barrier(group=getattr(runner, "tp_cpu_group", runner.exchange_group))

            with torch.cuda.stream(capture_stream):
                attn_meta = runner._build_step_attn_metadata(
                    num_reqs=b,
                    num_tokens=rows,
                    max_query_len=k,
                    max_seq_len=runner.max_model_len,
                    qsl_gpu=self.draft_qsl_gpu[: b + 1],
                    qsl_cpu=self.draft_qsl_cpu[: b + 1],
                    seq_lens_gpu=self.draft_seq_lens_gpu[:b],
                    seq_lens_cpu=sl_cpu,
                    positions_gpu=self.draft_positions_gpu[:rows],
                    slot_mapping_gpu=self.draft_slot_mapping_gpu[:rows],
                    is_prefilling_cpu=runner.decode_is_prefilling_cpu[:b],
                    for_capture=True,
                    causal=False,
                    only_layer_names=self.layer_names,
                )
            capture_stream.synchronize()
            g = torch.cuda.CUDAGraph()
            with set_forward_context(
                attn_meta,
                runner.vllm_config,
                num_tokens=rows,
                cudagraph_runtime_mode=CUDAGraphMode.NONE,
            ):
                with torch.cuda.graph(g, pool=graph_pool, stream=capture_stream):
                    runner._build_step_attn_metadata(
                        num_reqs=b,
                        num_tokens=rows,
                        max_query_len=k,
                        max_seq_len=runner.max_model_len,
                        qsl_gpu=self.draft_qsl_gpu[: b + 1],
                        qsl_cpu=self.draft_qsl_cpu[: b + 1],
                        seq_lens_gpu=self.draft_seq_lens_gpu[:b],
                        seq_lens_cpu=sl_cpu,
                        positions_gpu=self.draft_positions_gpu[:rows],
                        slot_mapping_gpu=self.draft_slot_mapping_gpu[:rows],
                        is_prefilling_cpu=runner.decode_is_prefilling_cpu[:b],
                        for_capture=False,
                        causal=False,
                        only_layer_names=self.layer_names,
                    )
                    self._run_draft_forward_and_markov(b)
            capture_stream.synchronize()
            dist.barrier(group=getattr(runner, "tp_cpu_group", runner.exchange_group))
            self.draft_graphs[b] = g

        # Capture fused combine_hidden_states + precompute_and_store_context_kv graphs
        # and fused post-verify draft graphs for both short (`<= decode_graph_max_seq_len`)
        # and long (`<= max_model_len`) verify graph sets.
        width = k + 1
        aux_variants = (
            (
                getattr(runner, "verify_graph_aux", {}),
                self.ctx_store_graphs,
                self.post_verify_draft_graphs,
                runner.decode_graph_max_seq_len,
            ),
            (
                getattr(runner, "long_verify_graph_aux", {}),
                self.ctx_store_long_graphs,
                self.post_verify_long_draft_graphs,
                runner.max_model_len,
            ),
        )
        for aux_map, ctx_dst, post_dst, cap_max_seq in aux_variants:
            for v_bucket, raw_aux in aux_map.items():
                if raw_aux is None:
                    continue
                v_rows = v_bucket * width
                if v_rows > self.ctx_slot_mapping_gpu.shape[0]:
                    continue
                runner.positions_gpu[:v_rows].copy_(
                    torch.arange(v_rows, dtype=torch.int64, device=runner.device)
                    % width
                )
                self.ctx_slot_mapping_gpu[:v_rows].fill_(-1)
                slot_view = self.ctx_slot_mapping_gpu[:v_rows]
                with torch.cuda.stream(capture_stream):
                    for _ in range(2):
                        main_x = self.model.combine_hidden_states(
                            torch.cat(raw_aux, dim=-1)
                        )
                        self.model.precompute_and_store_context_kv(
                            main_x,
                            runner.positions_gpu[:v_rows],
                            [slot_view] * self.num_draft_layers,
                        )
                capture_stream.synchronize()
                dist.barrier(
                    group=getattr(runner, "tp_cpu_group", runner.exchange_group)
                )
                ctx_g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(ctx_g, pool=graph_pool, stream=capture_stream):
                    main_x = self.model.combine_hidden_states(
                        torch.cat(raw_aux, dim=-1)
                    )
                    self.model.precompute_and_store_context_kv(
                        main_x,
                        runner.positions_gpu[:v_rows],
                        [slot_view] * self.num_draft_layers,
                    )
                capture_stream.synchronize()
                dist.barrier(
                    group=getattr(runner, "tp_cpu_group", runner.exchange_group)
                )
                ctx_dst[v_bucket] = ctx_g

            if (
                runner.pp_size == 1
                and runner.runtime_config.enable_fused_spec_graph
                and not runner.runtime_config.disable_verify_graphs
            ):
                fused_buckets = [
                    b for b in runner.verify_buckets if b in self.draft_buckets
                ]
                for b in fused_buckets:
                    raw_aux = aux_map.get(b)
                    if raw_aux is None:
                        continue
                    v_rows = b * width
                    d_rows = b * k
                    d_sl_cpu = torch.full((b,), k, dtype=torch.int32)
                    runner.mla_bt_gpu.zero_()
                    runner.swa_bt_gpu.zero_()
                    runner.comp_bt_gpu.fill_(runner.dummy_comp_block)
                    runner.token_ids_gpu[:v_rows].zero_()
                    runner.positions_gpu[:v_rows].copy_(
                        torch.arange(v_rows, dtype=torch.int64, device=runner.device)
                        % width
                    )
                    runner.slot_mapping_gpu[:v_rows].fill_(-1)
                    if getattr(runner, "_swa_pool", None) is not None:
                        runner.swa_slot_mapping_gpu[:v_rows].fill_(-1)
                    self.spec_seq_meta_gpu[:b].zero_()
                    self.ctx_slot_mapping_gpu[:v_rows].fill_(-1)
                    self.draft_tokens_gpu[:d_rows].fill_(self.noise_token_id)
                    self.draft_tokens_gpu[0:d_rows:k].zero_()
                    self.draft_positions_gpu[:d_rows].copy_(
                        torch.arange(d_rows, dtype=torch.int64, device=runner.device)
                        % k
                    )
                    self.draft_slot_mapping_gpu[:d_rows].fill_(-1)
                    self.draft_seq_lens_gpu[:b].fill_(k)

                    with torch.cuda.stream(capture_stream):
                        for w_idx in range(2):
                            self.launch_gpu_verify_and_prep(b, width)
                            mx_w = self.model.combine_hidden_states(
                                torch.cat(raw_aux, dim=-1)
                            )
                            self.model.precompute_and_store_context_kv(
                                mx_w,
                                runner.positions_gpu[:v_rows],
                                [self.ctx_slot_mapping_gpu[:v_rows]]
                                * self.num_draft_layers,
                            )
                            d_meta = runner._build_step_attn_metadata(
                                num_reqs=b,
                                num_tokens=d_rows,
                                max_query_len=k,
                                max_seq_len=cap_max_seq,
                                qsl_gpu=self.draft_qsl_gpu[: b + 1],
                                qsl_cpu=self.draft_qsl_cpu[: b + 1],
                                seq_lens_gpu=self.draft_seq_lens_gpu[:b],
                                seq_lens_cpu=d_sl_cpu,
                                positions_gpu=self.draft_positions_gpu[:d_rows],
                                slot_mapping_gpu=self.draft_slot_mapping_gpu[:d_rows],
                                is_prefilling_cpu=runner.decode_is_prefilling_cpu[:b],
                                for_capture=(w_idx == 0),
                                causal=False,
                                only_layer_names=self.layer_names,
                            )
                            with set_forward_context(
                                d_meta,
                                runner.vllm_config,
                                num_tokens=d_rows,
                                cudagraph_runtime_mode=CUDAGraphMode.NONE,
                            ):
                                self._run_draft_forward_and_markov(b)
                    capture_stream.synchronize()
                    dist.barrier(group=runner.exchange_group)

                    with torch.cuda.stream(capture_stream):
                        d_meta_cap = runner._build_step_attn_metadata(
                            num_reqs=b,
                            num_tokens=d_rows,
                            max_query_len=k,
                            max_seq_len=cap_max_seq,
                            qsl_gpu=self.draft_qsl_gpu[: b + 1],
                            qsl_cpu=self.draft_qsl_cpu[: b + 1],
                            seq_lens_gpu=self.draft_seq_lens_gpu[:b],
                            seq_lens_cpu=d_sl_cpu,
                            positions_gpu=self.draft_positions_gpu[:d_rows],
                            slot_mapping_gpu=self.draft_slot_mapping_gpu[:d_rows],
                            is_prefilling_cpu=runner.decode_is_prefilling_cpu[:b],
                            for_capture=True,
                            causal=False,
                            only_layer_names=self.layer_names,
                        )
                    capture_stream.synchronize()

                    post_g = torch.cuda.CUDAGraph()
                    with set_forward_context(
                        d_meta_cap,
                        runner.vllm_config,
                        num_tokens=d_rows,
                        cudagraph_runtime_mode=CUDAGraphMode.NONE,
                    ):
                        with torch.cuda.graph(
                            post_g, pool=graph_pool, stream=capture_stream
                        ):
                            self.launch_gpu_verify_and_prep(b, width)
                            mx_c = self.model.combine_hidden_states(
                                torch.cat(raw_aux, dim=-1)
                            )
                            self.model.precompute_and_store_context_kv(
                                mx_c,
                                runner.positions_gpu[:v_rows],
                                [self.ctx_slot_mapping_gpu[:v_rows]]
                                * self.num_draft_layers,
                            )
                            runner._build_step_attn_metadata(
                                num_reqs=b,
                                num_tokens=d_rows,
                                max_query_len=k,
                                max_seq_len=cap_max_seq,
                                qsl_gpu=self.draft_qsl_gpu[: b + 1],
                                qsl_cpu=self.draft_qsl_cpu[: b + 1],
                                seq_lens_gpu=self.draft_seq_lens_gpu[:b],
                                seq_lens_cpu=d_sl_cpu,
                                positions_gpu=self.draft_positions_gpu[:d_rows],
                                slot_mapping_gpu=self.draft_slot_mapping_gpu[:d_rows],
                                is_prefilling_cpu=runner.decode_is_prefilling_cpu[:b],
                                for_capture=False,
                                causal=False,
                                only_layer_names=self.layer_names,
                            )
                            self._run_draft_forward_and_markov(b)
                    capture_stream.synchronize()
                    dist.barrier(group=runner.exchange_group)
                    post_dst[b] = post_g

    def close(self) -> None:
        self.draft_graphs.clear()
        self.ctx_store_graphs.clear()
        self.ctx_store_long_graphs.clear()
        self.post_verify_draft_graphs.clear()
        self.post_verify_long_draft_graphs.clear()

    def _store_contexts_batched(
        self,
        *,
        main_x: torch.Tensor,
        ctx_rows: np.ndarray,
        ctx_slots: np.ndarray,
        positions: np.ndarray,
        page_table: np.ndarray,
    ) -> None:
        n_ctx = int(ctx_rows.shape[0])
        if n_ctx == 0:
            return
        max_ctx = min(self.runner.max_model_len, page_table.shape[1] * 128)
        ctx_pos_i64 = positions[ctx_rows].astype(np.int64)
        valid = (
            (ctx_pos_i64 >= 0)
            & (ctx_pos_i64 < max_ctx)
            & ((ctx_pos_i64 // 128) < page_table.shape[1])
        )
        if not bool(np.all(valid)):
            ctx_rows = ctx_rows[valid]
            ctx_slots = ctx_slots[valid]
            ctx_pos_i64 = ctx_pos_i64[valid]
            n_ctx = int(ctx_rows.shape[0])
            if n_ctx == 0:
                return
        physical = page_table[ctx_slots, ctx_pos_i64 // 128].astype(np.int64) + 1
        swa_pool = getattr(self.runner, "_swa_pool", None)
        if swa_pool is not None:
            physical = swa_pool.lookup(physical).astype(np.int64)
        slots_i64 = physical * 128 + (ctx_pos_i64 % 128)

        np.copyto(self.ctx_positions_cpu[:n_ctx].numpy(), ctx_pos_i64)
        np.copyto(self.ctx_slot_mapping_cpu[:n_ctx].numpy(), slots_i64)
        self.ctx_positions_gpu[:n_ctx].copy_(
            self.ctx_positions_cpu[:n_ctx], non_blocking=True
        )
        self.ctx_slot_mapping_gpu[:n_ctx].copy_(
            self.ctx_slot_mapping_cpu[:n_ctx], non_blocking=True
        )
        if n_ctx == main_x.shape[0] and bool(np.all(ctx_rows == np.arange(n_ctx))):
            ctx_main_x = main_x
        else:
            np.copyto(self.ctx_rows_cpu[:n_ctx].numpy(), ctx_rows)
            self.ctx_rows_gpu[:n_ctx].copy_(
                self.ctx_rows_cpu[:n_ctx], non_blocking=True
            )
            ctx_main_x = main_x[self.ctx_rows_gpu[:n_ctx]]
        slot_view = self.ctx_slot_mapping_gpu[:n_ctx]
        self.model.precompute_and_store_context_kv(
            ctx_main_x,
            self.ctx_positions_gpu[:n_ctx],
            [slot_view] * self.num_draft_layers,
        )

    @torch.inference_mode()
    def store_prefill_microbatch_ctx(
        self,
        aux_u: list[torch.Tensor],
        positions_gpu: torch.Tensor,
        slot_mapping_gpu: torch.Tensor,
    ) -> None:
        """Store DSpark context KV directly for a prefill batch/microbatch on GPU."""
        total_rows = int(aux_u[0].shape[0])
        if total_rows == 0:
            return
        if total_rows <= 8192:
            main_x = self.model.combine_hidden_states(torch.cat(aux_u, dim=-1))
            self.model.precompute_and_store_context_kv(
                main_x,
                positions_gpu,
                [slot_mapping_gpu] * self.num_draft_layers,
            )
            return
        for lo in range(0, total_rows, 8192):
            hi = min(total_rows, lo + 8192)
            main_x = self.model.combine_hidden_states(
                torch.cat([a[lo:hi] for a in aux_u], dim=-1)
            )
            self.model.precompute_and_store_context_kv(
                main_x,
                positions_gpu[lo:hi],
                [slot_mapping_gpu[lo:hi]] * self.num_draft_layers,
            )

    def _draft_batch_capped(
        self,
        sequences: list[VerifiedSequence],
        *,
        positions: np.ndarray,
        page_table: np.ndarray,
    ) -> dict[int, list[int]]:
        """Run ``_draft_batch`` in slices of at most ``max_draft_batch`` sequences.

        The pinned/device draft buffers hold ``max_draft_batch * k`` rows. Before
        evolith#51 an eager batch with more eligible sequences (e.g. 53 > 48 at K=5
        under long+short mixed traffic) overflowed them and faulted the engine.
        """
        cap = max(1, int(self.max_draft_batch))
        if len(sequences) <= cap:
            return self._draft_batch(sequences, positions=positions, page_table=page_table)
        merged: dict[int, list[int]] = {}
        for start in range(0, len(sequences), cap):
            if start > 0 and (
                not getattr(self.runner, "is_result_rank", self.runner.rank == 0)
                and self.runner.device.type == "cuda"
            ):
                torch.cuda.current_stream(self.runner.device).synchronize()
            merged.update(
                self._draft_batch(
                    sequences[start : start + cap], positions=positions, page_table=page_table
                )
            )
        return merged

    def _draft_batch(
        self,
        sequences: list[VerifiedSequence],
        *,
        positions: np.ndarray,
        page_table: np.ndarray,
    ) -> dict[int, list[int]]:
        from zstep_worker.vllm_compat import get_forward_context_api

        CUDAGraphMode, set_forward_context = get_forward_context_api()

        n = len(sequences)
        if n == 0:
            return {}
        runner = self.runner
        k = self.num_draft_tokens
        max_ctx = min(runner.max_model_len, page_table.shape[1] * 128)
        sequences = [
            seq
            for seq in sequences
            if int(positions[seq.rows[len(seq.accepted_tokens) - 1]]) + 1 < max_ctx
        ]
        n = len(sequences)
        if n == 0:
            return {}
        req_slots = np.array([seq.req_slot for seq in sequences], dtype=np.intp)
        anchors = np.array(
            [seq.accepted_tokens[-1] for seq in sequences], dtype=np.int32
        )
        pos_next = np.array(
            [
                int(positions[seq.rows[len(seq.accepted_tokens) - 1]]) + 1
                for seq in sequences
            ],
            dtype=np.int64,
        )
        seq_lens_np = np.minimum(pos_next + k, max_ctx).astype(np.int32)
        max_s_len = int(seq_lens_np.max())

        bucket = (
            select_decode_bucket(n, self.draft_buckets[-1])
            if self.draft_buckets and n <= self.draft_buckets[-1]
            else 0
        )
        use_graph = (
            bucket in self.draft_graphs and max_s_len <= runner.max_model_len
        )
        eff_b = bucket if use_graph else n
        rows = eff_b * k
        actual_rows = n * k

        q_pos_2d = pos_next[:, None] + np.arange(k, dtype=np.int64)[None, :]
        in_bounds = (q_pos_2d < max_ctx) & ((q_pos_2d // 128) < page_table.shape[1])
        safe_cols = np.where(in_bounds, q_pos_2d // 128, 0)
        mla_2d = page_table[req_slots[:, None], safe_cols] + 1
        swa_pool = getattr(runner, "_swa_pool", None)

        sig_match = getattr(runner, "_last_verify_bt_sig", None) == (
            eff_b,
            tuple(int(s) for s in req_slots),
        )
        bt_cached = False
        if sig_match:
            if swa_pool is None:
                phys_2d = mla_2d.astype(np.int64)
                bt_cached = True
            else:
                # Fast-path: check if all active draft-window pages (p_lo..p_hi) are
                # already resident in _swa_pool without touching the full 1024-col table.
                c_lo = np.maximum(0, (pos_next - 127) // 128)
                lo_mla = page_table[req_slots, c_lo] + 1
                hi_phys = swa_pool.lookup(mla_2d)
                lo_phys = swa_pool.lookup(lo_mla)
                if bool(np.all(hi_phys > 0)) and bool(np.all(lo_phys > 0)):
                    phys_2d = hi_phys.astype(np.int64)
                    bt_cached = True

        if not bt_cached:
            active_pt = page_table[req_slots, :] + 1
            if swa_pool is not None:
                swa_pt, _ = swa_pool.map_active_windows(
                    active_pt,
                    pos_next,
                    np.minimum(pos_next + k - 1, max_ctx - 1),
                    pos_next,
                    active_slots=req_slots,
                )
            else:
                swa_pt = active_pt
            phys_2d = swa_pt[np.arange(n)[:, None], safe_cols].astype(np.int64)

            mla_bt_np = runner.mla_bt_cpu[:eff_b].numpy()
            mla_bt_np[:n] = active_pt
            if eff_b > n:
                mla_bt_np[n:eff_b] = 0

            swa_bt_np = runner.swa_bt_cpu[:eff_b].numpy()
            swa_bt_np[:n, 0::2] = swa_pt * 2
            swa_bt_np[:n, 1::2] = swa_pt * 2 + 1
            if eff_b > n:
                swa_bt_np[n:eff_b] = 0

            comp_bt_np = runner.comp_bt_cpu[:eff_b, 0].numpy()
            comp_bt_np[:n] = req_slots + 1
            if eff_b > n:
                comp_bt_np[n:eff_b] = runner.dummy_comp_block
            runner._last_verify_bt_sig = None
            runner._gpu_bt_cache_key = None

        sl_cpu_np = runner.seq_lens_cpu[:eff_b].numpy()
        sl_cpu_np[:n] = seq_lens_np
        if eff_b > n:
            sl_cpu_np[n:eff_b] = k

        tok_np = self.draft_tokens_cpu[:rows].numpy()
        tok_np[:rows] = self.noise_token_id
        tok_np[0:actual_rows:k] = anchors
        if eff_b > n:
            tok_np[actual_rows:rows:k] = 0

        pos_cpu_np = self.draft_positions_cpu[:rows].numpy()
        pos_cpu_np[:actual_rows] = np.minimum(q_pos_2d, max_ctx - 1).reshape(-1)
        if eff_b > n:
            pos_cpu_np[actual_rows:rows] = (
                np.arange(rows - actual_rows, dtype=np.int64) % k
            )

        slots_2d = np.where(in_bounds, phys_2d * 128 + (q_pos_2d % 128), -1)
        sm_cpu_np = self.draft_slot_mapping_cpu[:rows].numpy()
        sm_cpu_np[:actual_rows] = slots_2d.reshape(-1)
        if eff_b > n:
            sm_cpu_np[actual_rows:rows] = -1

        if not bt_cached:
            runner.mla_bt_gpu[:eff_b].copy_(runner.mla_bt_cpu[:eff_b], non_blocking=True)
            runner.swa_bt_gpu[:eff_b].copy_(runner.swa_bt_cpu[:eff_b], non_blocking=True)
            runner.comp_bt_gpu[:eff_b].copy_(runner.comp_bt_cpu[:eff_b], non_blocking=True)
        draft_sl_gpu = getattr(self, "draft_seq_lens_gpu", runner.seq_lens_gpu)
        draft_sl_gpu[:eff_b].copy_(
            runner.seq_lens_cpu[:eff_b], non_blocking=True
        )
        self.draft_tokens_gpu[:rows].copy_(
            self.draft_tokens_cpu[:rows], non_blocking=True
        )
        self.draft_positions_gpu[:rows].copy_(
            self.draft_positions_cpu[:rows], non_blocking=True
        )
        self.draft_slot_mapping_gpu[:rows].copy_(
            self.draft_slot_mapping_cpu[:rows], non_blocking=True
        )

        if use_graph:
            self.draft_graphs[eff_b].replay()
        else:
            attn_meta = runner._build_step_attn_metadata(
                num_reqs=eff_b,
                num_tokens=rows,
                max_query_len=k,
                max_seq_len=max_s_len,
                qsl_gpu=self.draft_qsl_gpu[: eff_b + 1],
                qsl_cpu=self.draft_qsl_cpu[: eff_b + 1],
                seq_lens_gpu=draft_sl_gpu[:eff_b],
                seq_lens_cpu=runner.seq_lens_cpu[:eff_b],
                positions_gpu=self.draft_positions_gpu[:rows],
                slot_mapping_gpu=self.draft_slot_mapping_gpu[:rows],
                is_prefilling_cpu=runner.decode_is_prefilling_cpu[:eff_b],
                for_capture=False,
                causal=False,
                only_layer_names=self.layer_names,
            )
            with set_forward_context(
                attn_meta,
                runner.vllm_config,
                num_tokens=rows,
                cudagraph_runtime_mode=CUDAGraphMode.NONE,
            ):
                self._run_draft_forward_and_markov(eff_b)

        if not getattr(runner, "is_result_rank", runner.rank == 0):
            return {}
        self.draft_out_tokens_cpu[:, :n].copy_(
            self.draft_out_tokens_gpu[:, :n, 0], non_blocking=True
        )
        if runner.device.type == "cuda":
            torch.cuda.current_stream(runner.device).synchronize()
        # `draft_out_tokens_cpu[:, :n]` has shape `[k, n]`; transpose to `[n, k]`.
        draft_matrix = self.draft_out_tokens_cpu[:, :n].numpy().T.tolist()
        return {
            sequences[i].req_slot: [
                int(tok)
                for tok in draft_matrix[i][: min(k, max_ctx - int(pos_next[i]))]
            ]
            for i in range(n)
        }

    def draft(
        self,
        verified: list[VerifiedSequence],
        *,
        aux_hidden_states: list[torch.Tensor] | None,
        positions: np.ndarray,
        req_slot_ids: np.ndarray,
        query_start_loc: np.ndarray,
        page_table: np.ndarray,
        ctx_prestored: bool = False,
    ) -> dict[int, list[int]]:
        max_ctx = min(self.runner.max_model_len, page_table.shape[1] * 128)
        ctx_v_bucket = getattr(self.runner, "_last_verify_graph_bucket", None)
        ctx_graphs = (
            getattr(self, "ctx_store_long_graphs", {})
            if getattr(self.runner, "_last_verify_graph_is_long", False)
            else getattr(self, "ctx_store_graphs", {})
        )
        if ctx_prestored:
            pass
        elif (
            ctx_v_bucket is not None
            and ctx_v_bucket in ctx_graphs
            and len(verified) == len(query_start_loc) - 1
        ):
            v_rows = ctx_v_bucket * (self.num_draft_tokens + 1)
            dst_sm = self.ctx_slot_mapping_cpu[:v_rows].numpy()
            dst_sm[:] = -1
            src_sm_tensor = (
                self.runner.swa_slot_mapping_cpu
                if getattr(self.runner, "_swa_pool", None) is not None
                else self.runner.slot_mapping_cpu
            )
            src_sm = src_sm_tensor[:v_rows].numpy()
            has_valid_ctx = False
            for sequence in verified:
                acc = len(sequence.accepted_tokens)
                for row_idx in sequence.rows[:acc]:
                    pos_val = int(positions[row_idx])
                    if 0 <= pos_val < max_ctx and (pos_val // 128) < page_table.shape[1]:
                        dst_sm[row_idx] = src_sm[row_idx]
                        has_valid_ctx = True
            if has_valid_ctx:
                self.ctx_slot_mapping_gpu[:v_rows].copy_(
                    self.ctx_slot_mapping_cpu[:v_rows], non_blocking=True
                )
                ctx_graphs[ctx_v_bucket].replay()
        else:
            total_aux_rows = int(aux_hidden_states[0].shape[0])
            if total_aux_rows <= 8192:
                main_x = self.model.combine_hidden_states(
                    torch.cat(aux_hidden_states, dim=-1)
                )
            else:
                main_x = torch.cat(
                    [
                        self.model.combine_hidden_states(
                            torch.cat(
                                [a[lo : lo + 8192] for a in aux_hidden_states],
                                dim=-1,
                            )
                        )
                        for lo in range(0, total_aux_rows, 8192)
                    ],
                    dim=0,
                )
            by_seq = {sequence.batch_index: sequence for sequence in verified}
            ctx_row_parts: list[np.ndarray] = []
            ctx_slot_parts: list[np.ndarray] = []
            for seq_idx in range(len(query_start_loc) - 1):
                begin = int(query_start_loc[seq_idx])
                end = int(query_start_loc[seq_idx + 1])
                if end <= begin:
                    continue
                sequence = by_seq.get(seq_idx)
                if sequence is None or len(sequence.rows) == 1:
                    rows_arr = np.arange(begin, end, dtype=np.intp)
                    req_slot = (
                        int(req_slot_ids[begin])
                        if sequence is None
                        else sequence.req_slot
                    )
                else:
                    accepted_count = len(sequence.accepted_tokens)
                    rows_arr = np.asarray(
                        sequence.rows[:accepted_count], dtype=np.intp
                    )
                    req_slot = sequence.req_slot
                if rows_arr.size > 0:
                    ctx_row_parts.append(rows_arr)
                    ctx_slot_parts.append(
                        np.full(rows_arr.size, req_slot, dtype=np.intp)
                    )

            if ctx_row_parts:
                self._store_contexts_batched(
                    main_x=main_x,
                    ctx_rows=np.concatenate(ctx_row_parts),
                    ctx_slots=np.concatenate(ctx_slot_parts),
                    positions=positions,
                    page_table=page_table,
                )

        eligible = [
            seq
            for seq in verified
            if int(positions[seq.rows[len(seq.accepted_tokens) - 1]]) + 1 < max_ctx
        ]
        if not eligible:
            return {}

        # Guard against two sequences sharing the dummy overflow page if a draft window
        # crosses an unallocated 128-token boundary before the next step's page allocation.
        if len(eligible) > 1:
            dummy_page = self.runner.num_kv_pages
            safe_seqs: list[VerifiedSequence] = []
            ovf_seqs: list[VerifiedSequence] = []
            for seq in eligible:
                pos_next_seq = (
                    int(positions[seq.rows[len(seq.accepted_tokens) - 1]]) + 1
                )
                last_in_bounds_pos = (
                    min(pos_next_seq + self.num_draft_tokens, max_ctx) - 1
                )
                page_col = last_in_bounds_pos // 128
                if (
                    page_col >= page_table.shape[1]
                    or page_table[seq.req_slot, page_col] >= dummy_page
                ):
                    ovf_seqs.append(seq)
                else:
                    safe_seqs.append(seq)
            if len(ovf_seqs) > 1:
                # Batch all non-overflowing sequences together with the first overflowing
                # sequence (at most 1 sequence touches dummy_page per batch), and only
                # run the remaining overflowing sequences individually.
                merged = self._draft_batch_capped(
                    safe_seqs + [ovf_seqs[0]],
                    positions=positions,
                    page_table=page_table,
                )
                for seq in ovf_seqs[1:]:
                    if (
                        not getattr(self.runner, "is_result_rank", self.runner.rank == 0)
                        and self.runner.device.type == "cuda"
                    ):
                        torch.cuda.current_stream(self.runner.device).synchronize()
                    merged.update(
                        self._draft_batch([seq], positions=positions, page_table=page_table)
                    )
                return merged

        return self._draft_batch_capped(eligible, positions=positions, page_table=page_table)
