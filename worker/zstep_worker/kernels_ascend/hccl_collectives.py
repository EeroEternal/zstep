# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""HCCL AIV collectives for Ascend 910C (`torch_npu` + `NPUGraph`-capturable).

Follows the verified Ascend 910C playbook:
- `HCCL_OP_EXPANSION_MODE=AIV` keeps collective execution on AIV cores and allows
  `dist.all_reduce` / `dist.all_gather` inside `torch.npu.NPUGraph` capture.
- Zero `.item()`, `.cpu()`, `.tolist()`, or `dist.barrier()` on per-step hot paths.
- `world_size == 1` executes pure local copies/top-2 with zero collective overhead.
"""

from __future__ import annotations

import os
from typing import Any

import torch
import torch.distributed as dist


class AscendHcclCollectives:
    """NPUGraph-safe HCCL collective wrapper for Ascend 910C TP/EP ranks."""

    def __init__(
        self,
        *,
        rank: int,
        world_size: int,
        device: torch.device,
        hccl_group: dist.ProcessGroup | None = None,
        hccl_op_expansion_mode: str = "AIV",
        max_top2_rows: int = 512,
    ) -> None:
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.device = device
        self.hccl_group = hccl_group
        self.hccl_op_expansion_mode = hccl_op_expansion_mode
        if self.world_size > 1:
            os.environ.setdefault("HCCL_OP_EXPANSION_MODE", hccl_op_expansion_mode)
            os.environ.setdefault("HCCL_BUFFSIZE", "16")

        # Static NPUGraph-safe staging buffers for distributed Top-2 greedy argmax.
        self._max_top2_rows = int(max_top2_rows)
        self._ag_vals_buf = torch.empty(
            (self.world_size, self._max_top2_rows, 2),
            dtype=torch.float32,
            device=self.device,
        )
        self._ag_ids_buf = torch.empty(
            (self.world_size, self._max_top2_rows, 2),
            dtype=torch.int64,
            device=self.device,
        )
        self._ag_vals_list: list[torch.Tensor] = [
            self._ag_vals_buf[r] for r in range(self.world_size)
        ]
        self._ag_ids_list: list[torch.Tensor] = [
            self._ag_ids_buf[r] for r in range(self.world_size)
        ]

    def all_reduce_bf16(
        self,
        tensor: torch.Tensor,
        *,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dst = tensor if output is None else output
        if dst.data_ptr() != tensor.data_ptr():
            dst.copy_(tensor)
        if self.world_size > 1 and self.hccl_group is not None:
            dist.all_reduce(dst, op=dist.ReduceOp.SUM, group=self.hccl_group)
        return dst

    def all_reduce_f32(
        self,
        tensor: torch.Tensor,
        *,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dst = tensor if output is None else output
        if dst.data_ptr() != tensor.data_ptr():
            dst.copy_(tensor)
        if self.world_size > 1 and self.hccl_group is not None:
            dist.all_reduce(dst, op=dist.ReduceOp.SUM, group=self.hccl_group)
        return dst

    def all_gather_bf16(
        self,
        local_tensor: torch.Tensor,
        *,
        output: torch.Tensor,
    ) -> torch.Tensor:
        if self.world_size == 1 or self.hccl_group is None:
            output.copy_(local_tensor)
            return output
        dist.all_gather_into_tensor(output, local_tensor, group=self.hccl_group)
        return output

    def all_gather_i32(
        self,
        local_tensor: torch.Tensor,
        *,
        output: torch.Tensor,
    ) -> torch.Tensor:
        if self.world_size == 1 or self.hccl_group is None:
            output.copy_(local_tensor)
            return output
        dist.all_gather_into_tensor(output, local_tensor, group=self.hccl_group)
        return output

    def reduce_scatter_bf16(
        self,
        input_tensor: torch.Tensor,
        *,
        output: torch.Tensor,
    ) -> torch.Tensor:
        if self.world_size == 1 or self.hccl_group is None:
            output.copy_(input_tensor[: output.shape[0]])
            return output
        dist.reduce_scatter_tensor(
            output, input_tensor, op=dist.ReduceOp.SUM, group=self.hccl_group
        )
        return output

    def top2_argmax(
        self,
        local_logits: torch.Tensor,
        *,
        vocab_per_rank: int,
        out_tokens: torch.Tensor,
        out_logprobs: torch.Tensor,
    ) -> None:
        """Compute deterministic global Top-2 `(token_id, logit_bits)` across TP ranks.

        Runs 100% on AI Core (`float32` topk + HCCL all_gather_into_tensor), zero CPU sync.
        """
        rows = local_logits.shape[0]
        logits_f32 = local_logits.float()
        top_vals, top_local_idx = torch.topk(logits_f32, k=2, dim=-1, largest=True, sorted=True)
        top_global_idx = top_local_idx + (self.rank * vocab_per_rank)

        if self.world_size == 1 or self.hccl_group is None:
            out_tokens[:rows].copy_(top_global_idx.to(torch.int32))
            out_logprobs[:rows].copy_(top_vals.view(torch.int32))
            return

        if rows <= self._max_top2_rows:
            pack_all = torch.empty(
                (self.world_size, rows, 4), dtype=torch.int32, device=self.device
            )
        else:
            pack_all = torch.empty(
                (self.world_size, rows, 4), dtype=torch.int32, device=self.device
            )
        local_pack = torch.cat(
            (top_vals.view(torch.int32), top_global_idx.to(torch.int32)), dim=-1
        ).contiguous()
        dist.all_gather_into_tensor(pack_all, local_pack, group=self.hccl_group)

        # Unpack [world_size, rows, 4] -> [rows, world_size * 2] and select global Top-2.
        cand_vals = (
            pack_all[:, :, :2].contiguous().view(torch.float32).permute(1, 0, 2).reshape(rows, -1)
        )
        cand_ids = pack_all[:, :, 2:].permute(1, 0, 2).reshape(rows, -1)
        best_vals, best_pos = torch.topk(cand_vals, k=2, dim=-1, largest=True, sorted=True)
        best_ids = torch.gather(cand_ids, 1, best_pos)

        out_tokens[:rows].copy_(best_ids.to(torch.int32))
        out_logprobs[:rows].copy_(best_vals.view(torch.int32))

    def top1_argmax(
        self,
        local_logits: torch.Tensor,
        *,
        vocab_per_rank: int,
        out_tokens: torch.Tensor,
    ) -> None:
        """Fast global Top-1 argmax across TP ranks (1 packed int32 AllGather, no FP32 full cast)."""
        rows = local_logits.shape[0]
        local_max, local_idx = local_logits.max(dim=-1)
        local_gid = local_idx.to(torch.int32) + (self.rank * vocab_per_rank)
        if self.world_size == 1 or self.hccl_group is None:
            out_tokens[:rows].copy_(local_gid)
            return
        local_pack = torch.stack(
            (local_max.float().view(torch.int32), local_gid), dim=-1
        ).contiguous()
        pack_all = torch.empty(
            (self.world_size, rows, 2), dtype=torch.int32, device=self.device
        )
        dist.all_gather_into_tensor(pack_all, local_pack, group=self.hccl_group)
        cand_vals = pack_all[:, :, 0].contiguous().view(torch.float32).transpose(0, 1)
        cand_ids = pack_all[:, :, 1].transpose(0, 1)
        best_pos = cand_vals.argmax(dim=-1, keepdim=True)
        out_tokens[:rows].copy_(torch.gather(cand_ids, 1, best_pos).squeeze(-1))

    def close(self, *, abort: bool = False) -> None:
        del abort
        self.hccl_group = None


def init_hccl_group(
    *,
    rank: int,
    world_size: int,
    dist_init_file: str,
    hccl_op_expansion_mode: str = "AIV",
) -> Any | None:
    """Initialize HCCL process group when `world_size > 1`."""
    if world_size <= 1:
        return None
    from datetime import timedelta

    os.environ.setdefault("HCCL_OP_EXPANSION_MODE", hccl_op_expansion_mode)
    os.environ.setdefault("HCCL_BUFFSIZE", "16")
    if not dist.is_initialized():
        dist.init_process_group(
            backend="hccl",
            init_method=f"file://{dist_init_file}",
            rank=rank,
            world_size=world_size,
            timeout=timedelta(seconds=300),
        )
    return dist.group.WORLD
