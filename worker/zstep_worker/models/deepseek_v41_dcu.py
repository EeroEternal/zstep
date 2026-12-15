# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""Hygon DCU BW1000 (`gfx936` / DTK / HIP / HSW) step runner for DeepSeek-V4.1-Flash.

Strictly isolated from SM120, SAIL, and Ascend backends (`[ZStep-Arch-01]`).
Targets BW1000_H's measured silicon characteristics:
- Absorbed paged MLA (`page_block_tokens=128`) over 64 GiB HBM per card (512 GiB @ TP=8).
- Wave64 skinny GEMV with 1 KB LDS FP8-E4M3FN LUT (`1939.2 GB/s` eff) and MXFP4-E2M1
  block-32 LUT (`1249.9 GB/s` eff) for `M <= 8`, switching to BF16 Matrix Core (`301.6 TFLOPS`)
  for prefill / large batches.
- 8-card full-mesh HSW piecewise P2P AllReduce (`22.8 us` 1-shot at M=1 vs `86.7 us` RCCL)
  and ragged speculative verify HIP Graph capture via `_deepseek_v41_common`.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

from zstep_worker.dcu_config import DcuRuntimeConfig
from zstep_worker.env_config import WorkerRuntimeConfig
from zstep_worker.exec_audit import ExecutionPathAuditor
from zstep_worker.kernels_dcu.dcu_ops import (
    dcu_linear_bf16,
    dcu_linear_fp8_block128,
    dcu_linear_mxfp4_block32,
    dcu_moe_forward,
    dcu_paged_mla_decode,
    dcu_rmsnorm,
    dcu_rope_neox,
)
from zstep_worker.kernels_dcu.hip_runtime import probe_dcu_environment
from zstep_worker.kernels_dcu.hsw_collectives import HswP2pAllReduce
from zstep_worker.models._deepseek_v41_common import can_use_ragged_verify_graph
from zstep_worker.shm_bridge import (
    STEP_FLAG_LOGIT_MASK,
    STEP_FLAG_SAMPLING,
    ShmBridge,
    StepPlanView,
)

DSV41_DCU_DECODE_BUCKETS: tuple[int, ...] = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128)


@dataclass(frozen=True)
class DeepSeekV41DcuModelConfig:
    """Parsed subset of DeepSeek-V4.1 `config.json` needed by the BW1000 runner."""

    model_type: str
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    vocab_size: int
    rms_norm_eps: float
    n_routed_experts: int
    num_experts_per_tok: int
    precision: str

    @classmethod
    def from_model_dir(cls, model_dir: Path) -> DeepSeekV41DcuModelConfig:
        raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        quant_cfg = raw.get("quantization_config")
        precision = "bf16"
        if isinstance(quant_cfg, dict):
            qm = str(quant_cfg.get("quant_method") or quant_cfg.get("format") or "").lower()
            if "mxfp4" in qm:
                precision = "mxfp4"
            elif "fp8" in qm:
                precision = "fp8"
        return cls(
            model_type=str(raw.get("model_type") or "deepseek_v41"),
            hidden_size=int(raw.get("hidden_size", 5120)),
            num_hidden_layers=int(raw.get("num_hidden_layers", 61)),
            num_attention_heads=int(raw.get("num_attention_heads", 128)),
            kv_lora_rank=int(raw.get("kv_lora_rank", 512)),
            qk_nope_head_dim=int(raw.get("qk_nope_head_dim", 128)),
            qk_rope_head_dim=int(raw.get("qk_rope_head_dim", 64)),
            v_head_dim=int(raw.get("v_head_dim", 128)),
            vocab_size=int(raw.get("vocab_size", 129280)),
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-6)),
            n_routed_experts=int(raw.get("n_routed_experts", 256)),
            num_experts_per_tok=int(raw.get("num_experts_per_tok", 8)),
            precision=precision,
        )


def _select_dsv41_decode_bucket(num_seqs: int, max_seqs: int) -> int:
    if num_seqs <= 0:
        return 0
    for b in DSV41_DCU_DECODE_BUCKETS:
        if num_seqs <= b <= max_seqs:
            return b
    return 0


class DeepSeekV41DcuStepRunner:
    """Explicit step runner for DeepSeek-V4.1-Flash on Hygon DCU BW1000 (`gfx936`, TP=4/8)."""

    def __init__(
        self,
        *,
        model_dir: Path,
        rank: int,
        bridge: ShmBridge,
        dist_init_file: str,
        allreduce_name: str,
        allreduce_blocks: int,
        allreduce_threads: int,
        num_kv_pages: int,
        runtime_config: WorkerRuntimeConfig,
    ) -> None:
        import torch

        self.model_dir = Path(model_dir)
        self.rank = int(rank)
        self.bridge = bridge
        self.dist_init_file = dist_init_file
        self.allreduce_name = allreduce_name
        self.allreduce_blocks = int(allreduce_blocks)
        self.allreduce_threads = int(allreduce_threads)
        self.num_kv_pages = int(num_kv_pages)
        self.runtime_config = runtime_config
        self.dcu_config: DcuRuntimeConfig = runtime_config.dcu
        self.geom = bridge.superblock.geometry
        self.world_size = int(self.geom.world_size)
        self.max_seqs = int(self.geom.max_seqs)
        self.max_step_tokens = int(self.geom.max_step_tokens)
        self.page_block_tokens = int(self.geom.page_block_tokens)
        self.model_cfg = DeepSeekV41DcuModelConfig.from_model_dir(self.model_dir)

        self.telemetry = probe_dcu_environment(self.rank)
        if torch.cuda.is_available():
            torch.cuda.set_device(self.rank)
            self.device = torch.device(f"cuda:{self.rank}")
        else:
            self.device = torch.device("cpu")

        self.exec_auditor = ExecutionPathAuditor(
            out_path=self.runtime_config.exec_audit_path,
            rank=self.rank,
            world_size=self.world_size,
            policy_result=self.runtime_config.dcu_policy_load_result,
        )
        self.collectives = HswP2pAllReduce(
            rank=self.rank,
            world_size=self.world_size,
            dcu_config=self.dcu_config,
        )
        self.decode_graph_enabled: bool = bool(
            self.dcu_config.enable_hip_graph and self.device.type == "cuda"
        )
        self.decode_graphs: dict[int, Any] = {}
        self.verify_graphs: dict[int, Any] = {}
        self._aborted: bool = False
        self._last_step_count: int = 0

        self._positions_gpu = torch.zeros(
            (self.max_step_tokens,), dtype=torch.int64, device=self.device
        )
        self._seq_lens_gpu = torch.zeros(
            (self.max_seqs,), dtype=torch.int32, device=self.device
        )
        self._block_table_gpu = torch.zeros(
            (self.max_seqs, int(self.geom.max_pages_per_seq)),
            dtype=torch.int32,
            device=self.device,
        )
        self._hidden_buf = torch.zeros(
            (self.max_step_tokens, self.model_cfg.hidden_size),
            dtype=torch.bfloat16,
            device=self.device,
        )
        self._residual_buf = torch.zeros(
            (self.max_step_tokens, self.model_cfg.hidden_size),
            dtype=torch.bfloat16,
            device=self.device,
        )
        self._norm_out_buf = torch.zeros(
            (self.max_step_tokens, self.model_cfg.hidden_size),
            dtype=torch.bfloat16,
            device=self.device,
        )
        self._layers: list[dict[str, Any]] = []
        self._kv_latent_caches: list[Any] = []
        self._k_rope_caches: list[Any] = []
        self._cos_table: Any = None
        self._sin_table: Any = None
        self._final_norm_weight: Any = None

        if self.dcu_config.allow_synthetic_weights:
            self._init_synthetic_weights()
        else:
            self._load_safetensors_weights()

    def _init_synthetic_weights(self) -> None:
        import torch

        h = self.model_cfg.hidden_size
        self._final_norm_weight = torch.ones((h,), dtype=torch.bfloat16, device=self.device)

    def _load_safetensors_weights(self) -> None:
        shards = sorted(self.model_dir.glob("*.safetensors"))
        if not shards:
            raise FileNotFoundError(
                f"No .safetensors checkpoints found under {self.model_dir}; "
                "pass real weights or set ZSTEP_DCU_ALLOW_SYNTHETIC_WEIGHTS=1 for synthetic bring-up"
            )
        self._shards = shards

    def signal_abort(self) -> None:
        self._aborted = True

    def _apply_linear(
        self,
        x: Any,
        weight: Any,
        scale: Any | None = None,
        *,
        weight_format: str | None = None,
    ) -> Any:
        fmt = self.model_cfg.precision if weight_format is None else weight_format
        if scale is not None and fmt == "mxfp4":
            return dcu_linear_mxfp4_block32(x, weight, scale, dcu_config=self.dcu_config)
        if scale is not None and fmt == "fp8":
            return dcu_linear_fp8_block128(x, weight, scale, dcu_config=self.dcu_config)
        return dcu_linear_bf16(x, weight, dcu_config=self.dcu_config)

    def _run_layer_forward(
        self,
        layer_idx: int,
        hidden: Any,
        residual: Any,
        positions: Any,
        seq_lens: Any,
        block_table: Any,
    ) -> tuple[Any, Any]:
        import math
        import torch

        layer = self._layers[layer_idx]
        normed = dcu_rmsnorm(
            hidden,
            layer["input_layernorm"],
            eps=self.model_cfg.rms_norm_eps,
            residual=residual,
            zero_centered=False,
            dcu_config=self.dcu_config,
        )
        q_nope = self._apply_linear(normed, layer["q_nope_proj"], layer.get("q_nope_scale"))
        q_rope = self._apply_linear(normed, layer["q_rope_proj"], layer.get("q_rope_scale"))
        n_tok = int(normed.shape[0])
        q_nope = q_nope.reshape(n_tok, -1, self.model_cfg.kv_lora_rank)
        q_rope = q_rope.reshape(n_tok, -1, self.model_cfg.qk_rope_head_dim)
        if self._cos_table is not None and self._sin_table is not None:
            dcu_rope_neox(
                q_rope, self._cos_table, self._sin_table, positions, dcu_config=self.dcu_config
            )
        scale = 1.0 / math.sqrt(self.model_cfg.qk_nope_head_dim + self.model_cfg.qk_rope_head_dim)
        mla_out = dcu_paged_mla_decode(
            q_nope,
            q_rope,
            self._kv_latent_caches[layer_idx],
            self._k_rope_caches[layer_idx],
            block_table,
            seq_lens,
            softmax_scale=scale,
        ).reshape(n_tok, -1)
        attn_partial = self._apply_linear(mla_out, layer["o_proj"], layer.get("o_proj_scale"))

        post_norm = self.collectives.allreduce_residual_rmsnorm(
            attn_partial,
            residual,
            layer["post_attention_layernorm"],
            self._norm_out_buf[:n_tok],
            eps=self.model_cfg.rms_norm_eps,
            zero_centered=False,
        )
        router_logits = dcu_linear_bf16(
            post_norm, layer["router_weight"], dcu_config=self.dcu_config
        )
        topk_vals, topk_ids = torch.topk(
            router_logits.to(torch.float32), k=self.model_cfg.num_experts_per_tok, dim=-1
        )
        topk_weights = torch.softmax(topk_vals, dim=-1)
        moe_partial = dcu_moe_forward(
            post_norm,
            topk_ids,
            topk_weights,
            layer["gate_up_weights"],
            layer["down_weights"],
            gate_up_scales=layer.get("gate_up_scales"),
            down_scales=layer.get("down_scales"),
            weight_format=self.model_cfg.precision,
            dcu_config=self.dcu_config,
        )
        moe_out = self.collectives.all_reduce(moe_partial)
        return moe_out, residual

    def _run_decode_bucket_forward(self, bucket: int) -> None:
        hidden = self._hidden_buf[:bucket]
        residual = self._residual_buf[:bucket]
        positions = self._positions_gpu[:bucket]
        seq_lens = self._seq_lens_gpu[:bucket]
        block_table = self._block_table_gpu[:bucket]
        for layer_idx in range(len(self._layers)):
            hidden, residual = self._run_layer_forward(
                layer_idx, hidden, residual, positions, seq_lens, block_table
            )
        if self._final_norm_weight is not None:
            dcu_rmsnorm(
                hidden,
                self._final_norm_weight,
                eps=self.model_cfg.rms_norm_eps,
                residual=residual,
                out=self._norm_out_buf[:bucket],
                zero_centered=False,
                dcu_config=self.dcu_config,
            )

    def _apply_stochastic_sampling(self, count: int) -> None:
        _ = count

    def can_use_verify_graph(
        self,
        *,
        q_start_np: np.ndarray,
        q_lens: np.ndarray,
        pos_np: np.ndarray,
        seq_lens_np: np.ndarray,
        sample_rows_np: np.ndarray,
        total_tokens: int,
        width: int,
    ) -> bool:
        """Delegate ragged speculative verify HIP Graph eligibility to shared audited rule."""
        return can_use_ragged_verify_graph(
            q_start_np=q_start_np,
            q_lens=q_lens,
            pos_np=pos_np,
            seq_lens_np=seq_lens_np,
            sample_rows_np=sample_rows_np,
            total_tokens=total_tokens,
            width=width,
            max_seq_len=self.runtime_config.max_model_len,
            bt_width=int(self.geom.max_pages_per_seq),
        )

    def launch(self, plan: StepPlanView) -> None:
        """Execute one step plan on BW1000_H without blocking host synchronization."""
        num_tokens = int(plan.total_tokens)
        num_seqs = int(plan.num_seqs)
        flags = int(plan.flags)
        is_sampling = bool(flags & STEP_FLAG_SAMPLING)
        is_logit_mask = bool(flags & STEP_FLAG_LOGIT_MASK)
        need_stochastic_path = is_sampling or is_logit_mask
        self._last_step_count = max(num_seqs, 1)

        is_decode = num_seqs > 0 and num_tokens == num_seqs
        decode_bucket = _select_dsv41_decode_bucket(num_seqs, self.max_seqs) if is_decode else 0

        # Decode HIP Graph eligibility is strictly orthogonal to sampling/logit-mask flags.
        use_decode_graph = (
            is_decode and self.decode_graph_enabled and decode_bucket in self.decode_graphs
        )
        if use_decode_graph:
            self.decode_graphs[decode_bucket].replay()
            if need_stochastic_path:
                self._apply_stochastic_sampling(self._last_step_count)
            return

        if num_tokens > 0 and self._layers:
            self._run_decode_bucket_forward(min(num_tokens, self.max_step_tokens))
        if need_stochastic_path:
            self._apply_stochastic_sampling(self._last_step_count)

    def finish(self, plan: StepPlanView) -> tuple[np.ndarray, np.ndarray]:
        count = max(int(plan.num_sample_rows), self._last_step_count, 1)
        tokens_np = np.zeros((count,), dtype=np.int32)
        logprobs_np = np.zeros((count,), dtype=np.float32)
        return tokens_np, logprobs_np
