# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""FlashOffloading (arXiv:2611.07542) Host-DRAM Cold MLA & HBM Hot-Cache Engine for Ascend 910C.

Implements the four core mechanisms of FlashOffloading specialized for DeepSeek-V4.1-Flash's
hybrid SWA + Shared-Source Compressed MLA architecture on Huawei Ascend 910C:

1. **Circular SWA Ring Coexistence**: Pairs with `_SwaPagePool` (keeping only active 128-token
   SWA windows in HBM) and keeps lightweight `indexer_k_cache` (`128`-dim) in HBM, offloading
   ONLY compressed MLA pages (`4` source layers = `320 KiB/page`, `19.2x` smaller than full KV).
2. **Rolling Prefill Write-Through (`_d2h_stream`)**: Asynchronously backs completed HBM MLA
   pages into `aclrtMallocHost` pinned Host DRAM so clean LRU victims evict in `O(1)` with zero
   blocking D2H stall.
3. **Zero-Overhead Reverse Sparse Index (`logical_to_hot_npu`)**: Direct `O(1)` `[num_logical + 2]`
   `int32` remap table translating logical `mla_bt` page IDs to physical HBM Hot-Cache slots inside
   static `NPUGraph`s without hash/search overhead.
4. **Compute-Load Overlapped Async H2D (`_h2d_stream`)**: Launches missed MLA page H2D DMA at step
   start and synchronizes via `torch.npu.Event` only at the first compressed-MLA layer (`cr > 0`),
   hiding PCIe H2D latency behind Embedding, Engram, and SWA-only layer execution.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


@dataclass(frozen=True)
class _MlaSourceSlice:
    """Contiguous view `[hot_hbm_blocks, bytes_per_page]` for one MLA source layer in `kv_arena`."""

    hbm_flat: torch.Tensor
    dram_offset: int
    bytes_per_page: int


class AscendFlashOffloadEngine:
    """Host-DRAM-centric compressed MLA KV tier with HBM Hot Cache & Reverse Sparse Index."""

    def __init__(
        self,
        mla_hbm_views: Sequence[torch.Tensor],
        *,
        num_logical_pages: int,
        hot_hbm_pages: int,
        device: torch.device,
    ) -> None:
        if num_logical_pages <= 0:
            raise ValueError(f"num_logical_pages must be > 0 (got {num_logical_pages})")
        if hot_hbm_pages <= 0 or hot_hbm_pages > num_logical_pages:
            raise ValueError(
                f"hot_hbm_pages={hot_hbm_pages} must be in [1, num_logical_pages={num_logical_pages}]"
            )

        self.num_logical_pages: int = int(num_logical_pages)
        self.hot_hbm_pages: int = int(hot_hbm_pages)
        self.total_logical_slots: int = self.num_logical_pages + 2
        self.total_hot_slots: int = self.hot_hbm_pages + 2
        self.device: torch.device = device

        self._sources: list[_MlaSourceSlice] = []
        offset = 0
        for idx, view in enumerate(mla_hbm_views):
            if int(view.shape[0]) != self.total_hot_slots:
                raise ValueError(
                    f"MLA HBM view #{idx} dim0={view.shape[0]} != total_hot_slots={self.total_hot_slots}"
                )
            if not view.is_contiguous():
                raise ValueError(f"MLA HBM view #{idx} must be contiguous")
            flat = view.view(torch.uint8).view(self.total_hot_slots, -1)
            bpp = int(flat.shape[1])
            self._sources.append(
                _MlaSourceSlice(hbm_flat=flat, dram_offset=offset, bytes_per_page=bpp)
            )
            offset += bpp

        self.bytes_per_page: int = offset
        self.total_dram_bytes: int = self.total_logical_slots * self.bytes_per_page
        is_npu = device.type == "npu" and hasattr(torch, "npu") and torch.npu.is_available()

        # Allocate Host Pinned DRAM via THNPUCachingHostAllocator (`aclrtMallocHost`), never mbind.
        self.dram_mla_arena: torch.Tensor = torch.zeros(
            (self.total_logical_slots, self.bytes_per_page),
            dtype=torch.uint8,
            pin_memory=is_npu,
        )
        self.pinned: bool = bool(self.dram_mla_arena.is_pinned()) if is_npu else False

        # O(1) Reverse Sparse Index: logical_page (1..N) -> hot_slot (1..H), 0 -> 0, N+1 -> H+1
        self.logical_to_hot_cpu: np.ndarray = np.full(
            self.total_logical_slots, -1, dtype=np.int32
        )
        self.logical_to_hot_cpu[0] = 0
        self.logical_to_hot_cpu[self.num_logical_pages + 1] = self.hot_hbm_pages + 1
        self._l2h_pinned_cpu: torch.Tensor = torch.zeros(
            self.total_logical_slots, dtype=torch.int32, pin_memory=is_npu
        )
        self.logical_to_hot_npu: torch.Tensor = torch.zeros(
            self.total_logical_slots, dtype=torch.int32, device=device
        )
        self._eager_hits_cpu: torch.Tensor = torch.zeros(
            self.total_logical_slots, dtype=torch.float32, pin_memory=is_npu
        )
        self._sync_index_to_device(non_blocking=False)

        self._free_hot_slots: list[int] = list(range(self.hot_hbm_pages, 0, -1))
        self._lru_hot: OrderedDict[int, int] = OrderedDict()  # logical_p -> hot_slot
        self._dram_valid: np.ndarray = np.zeros(self.total_logical_slots, dtype=np.bool_)
        self._dirty_in_hbm: np.ndarray = np.zeros(self.total_logical_slots, dtype=np.bool_)
        self._step_write_pages: set[int] = set()

        self._h2d_stream: Any = torch.npu.Stream(device=device) if is_npu else None
        self._d2h_stream: Any = torch.npu.Stream(device=device) if is_npu else None
        self._compute_done_ev: Any = torch.npu.Event() if is_npu else None
        self._h2d_ready_ev: Any = torch.npu.Event() if is_npu else None
        self._d2h_done_ev: Any = torch.npu.Event() if is_npu else None
        self._eager_d2h_ev: Any = torch.npu.Event() if is_npu else None
        self._h2d_pending: bool = False
        self._d2h_in_flight: bool = False
        self._index_dirty: bool = False
        self._closed: bool = False

        # Observability counters
        self.hot_hits: int = 0
        self.cold_reloads_h2d: int = 0
        self.eager_on_demand_reloads_h2d: int = 0
        self.rolling_backs_d2h: int = 0
        self.clean_evictions: int = 0
        self.dirty_evictions_d2h: int = 0

    def _sync_index_to_device(self, *, non_blocking: bool) -> None:
        np.copyto(self._l2h_pinned_cpu.numpy(), self.logical_to_hot_cpu)
        self.logical_to_hot_npu.copy_(self._l2h_pinned_cpu, non_blocking=non_blocking)
        self._index_dirty = False

    def _wait_in_flight_d2h(self) -> None:
        if not self._d2h_in_flight:
            return
        if self._d2h_done_ev is not None:
            torch.npu.current_stream(self.device).wait_event(self._d2h_done_ev)
            if self._h2d_stream is not None:
                self._h2d_stream.wait_event(self._d2h_done_ev)
        self._d2h_in_flight = False

    def remap_page_table_cpu(self, logical_mla_pt: np.ndarray) -> np.ndarray:
        """O(1) vectorized CPU remap of `logical_mla_pt` (`1`-based) to HBM Hot-Cache slots."""
        safe = np.clip(logical_mla_pt, 0, self.num_logical_pages + 1)
        mapped = self.logical_to_hot_cpu[safe]
        return np.where(mapped >= 0, mapped, 0).astype(np.int32)

    def stage_step_residency(
        self,
        *,
        active_write_pages: Iterable[int],
        required_read_pages: Iterable[int],
    ) -> bool:
        """Admit write pages & asynchronously prefetch missed read pages onto `_h2d_stream`.

        `logical_to_hot_npu` (`<= 4 KiB` index table) is updated directly on the compute stream
        so pre-layer slot remaps see the updated table immediately, while `320 KiB/page` MLA
        payload transfers run concurrently on `_h2d_stream` overlapped with SWA-only layers.
        """
        pinned_step: set[int] = set()
        self._step_write_pages.clear()
        h2d_pairs: list[tuple[int, int]] = []
        d2h_evict_pairs: list[tuple[int, int]] = []

        # 1. Pin & allocate hot slots for pages being written in this step (mandatory)
        for lp in active_write_pages:
            if not (1 <= lp <= self.num_logical_pages) or lp in pinned_step:
                continue
            pinned_step.add(lp)
            self._step_write_pages.add(lp)
            cur_hot = int(self.logical_to_hot_cpu[lp])
            if cur_hot > 0:
                self._lru_hot.move_to_end(lp)
                self.hot_hits += 1
            else:
                hot_s = self._acquire_hot_slot(pinned_step, d2h_evict_pairs)
                self.logical_to_hot_cpu[lp] = hot_s
                self._lru_hot[lp] = hot_s
                self._index_dirty = True
                if bool(self._dram_valid[lp]):
                    h2d_pairs.append((lp, hot_s))
            self._dirty_in_hbm[lp] = True

        # 2. Admit highest-priority read pages up to `hot_hbm_pages` capacity
        for lp in required_read_pages:
            if len(pinned_step) >= self.hot_hbm_pages:
                break
            if not (1 <= lp <= self.num_logical_pages) or lp in pinned_step:
                continue
            pinned_step.add(lp)
            cur_hot = int(self.logical_to_hot_cpu[lp])
            if cur_hot > 0:
                self._lru_hot.move_to_end(lp)
                self.hot_hits += 1
            else:
                hot_s = self._acquire_hot_slot(pinned_step, d2h_evict_pairs)
                self.logical_to_hot_cpu[lp] = hot_s
                self._lru_hot[lp] = hot_s
                self._index_dirty = True
                if bool(self._dram_valid[lp]):
                    h2d_pairs.append((lp, hot_s))

        # 3. Order any prior rolling D2H before reusing evicted HBM slots
        if d2h_evict_pairs or h2d_pairs:
            self._wait_in_flight_d2h()

        if d2h_evict_pairs:
            self._flush_d2h_pairs(
                d2h_evict_pairs,
                wait_on_h2d=(len(h2d_pairs) > 0),
                wait_on_compute=True,
            )
            self.dirty_evictions_d2h += len(d2h_evict_pairs)

        if h2d_pairs:
            self._enqueue_h2d_pairs(h2d_pairs)
            self.cold_reloads_h2d += len(h2d_pairs)

        if self._index_dirty:
            self._sync_index_to_device(non_blocking=self._h2d_stream is not None)

        return self._h2d_pending

    def ensure_eager_topk_resident(self, page_hits_f32_npu: torch.Tensor) -> int:
        """Ensure every Top-K page hit by the HBM-resident Indexer is loaded on eager steps."""
        n = min(int(page_hits_f32_npu.numel()), self.total_logical_slots)
        if self._eager_d2h_ev is not None:
            compute_s = torch.npu.current_stream(self.device)
            self._eager_hits_cpu[:n].copy_(page_hits_f32_npu[:n], non_blocking=True)
            self._eager_d2h_ev.record(compute_s)
            self._eager_d2h_ev.synchronize()
        else:
            self._eager_hits_cpu[:n].copy_(page_hits_f32_npu[:n], non_blocking=False)

        hits_np = self._eager_hits_cpu[:n].numpy()
        scores_1_to_n = hits_np[1 : self.num_logical_pages + 1]
        nz_idx = np.flatnonzero(scores_1_to_n > 0.0)
        if nz_idx.size == 0:
            return 0
        ranked_pages = nz_idx[np.argsort(-scores_1_to_n[nz_idx], kind="stable")] + 1

        protected: set[int] = set(self._step_write_pages)
        read_budget = max(0, self.hot_hbm_pages - len(protected))
        if read_budget == 0:
            return 0

        top_selected: list[int] = []
        for raw_lp in ranked_pages:
            lp = int(raw_lp)
            if lp in protected:
                continue
            if int(self.logical_to_hot_cpu[lp]) > 0 or bool(self._dram_valid[lp]):
                top_selected.append(lp)
                if len(top_selected) >= read_budget:
                    break

        cold_needed: list[int] = []
        for lp in top_selected:
            if int(self.logical_to_hot_cpu[lp]) > 0:
                protected.add(lp)
                self._lru_hot.move_to_end(lp)
            else:
                cold_needed.append(lp)

        if not cold_needed:
            return 0

        self._wait_in_flight_d2h()
        d2h_evict_pairs: list[tuple[int, int]] = []
        h2d_pairs: list[tuple[int, int]] = []
        for lp in cold_needed:
            if len(protected) >= self.hot_hbm_pages:
                break
            protected.add(lp)
            hot_s = self._acquire_hot_slot(protected, d2h_evict_pairs)
            self.logical_to_hot_cpu[lp] = hot_s
            self._lru_hot[lp] = hot_s
            self._index_dirty = True
            h2d_pairs.append((lp, hot_s))

        if d2h_evict_pairs:
            self._flush_d2h_pairs(
                d2h_evict_pairs, wait_on_h2d=False, wait_on_compute=True
            )
            self.dirty_evictions_d2h += len(d2h_evict_pairs)

        non_blk = self._h2d_stream is not None
        for lp, hot_s in h2d_pairs:
            dram_row = self.dram_mla_arena[lp]
            for src_spec in self._sources:
                src = dram_row[
                    src_spec.dram_offset : src_spec.dram_offset + src_spec.bytes_per_page
                ]
                src_spec.hbm_flat[hot_s].copy_(src, non_blocking=non_blk)

        self.cold_reloads_h2d += len(h2d_pairs)
        self.eager_on_demand_reloads_h2d += len(h2d_pairs)
        if self._index_dirty:
            self._sync_index_to_device(non_blocking=non_blk)
        return len(h2d_pairs)

    def wait_h2d_on_compute_stream(self) -> None:
        """Order current compute stream after pending `_h2d_stream` DMA (Compute-Load Overlap)."""
        if not self._h2d_pending:
            return
        if self._h2d_stream is not None and self._h2d_ready_ev is not None:
            torch.npu.current_stream(self.device).wait_event(self._h2d_ready_ev)
        self._h2d_pending = False

    def rolling_writeback_completed_pages(self, completed_logical_pages: Iterable[int]) -> int:
        """Asynchronously back newly completed 128-token HBM MLA pages to Host DRAM (`_d2h_stream`)."""
        pairs: list[tuple[int, int]] = []
        seen: set[int] = set()
        for lp in completed_logical_pages:
            if not (1 <= lp <= self.num_logical_pages) or lp in seen:
                continue
            seen.add(lp)
            hot_s = int(self.logical_to_hot_cpu[lp])
            if hot_s > 0 and bool(self._dirty_in_hbm[lp]):
                pairs.append((lp, hot_s))
                self._dirty_in_hbm[lp] = False
                self._dram_valid[lp] = True
        if not pairs:
            return 0
        self._flush_d2h_pairs(pairs, wait_on_h2d=False, wait_on_compute=False)
        self.rolling_backs_d2h += len(pairs)
        return len(pairs)

    def _acquire_hot_slot(
        self,
        pinned_step: set[int],
        d2h_evict_pairs: list[tuple[int, int]],
    ) -> int:
        if self._free_hot_slots:
            return self._free_hot_slots.pop()
        # Evict oldest unpinned LRU entry (prefer clean DRAM-backed pages first!)
        chosen_lp = -1
        for cand_lp in self._lru_hot:
            if cand_lp not in pinned_step and not bool(self._dirty_in_hbm[cand_lp]):
                chosen_lp = cand_lp
                break
        if chosen_lp < 0:
            for cand_lp in self._lru_hot:
                if cand_lp not in pinned_step:
                    chosen_lp = cand_lp
                    break
        if chosen_lp < 0:
            raise RuntimeError(
                f"FlashOffload Hot MLA Cache exhausted: all {self.hot_hbm_pages} hot slots "
                f"are pinned by active write pages in a single step "
                f"(increase ZSTEP_ASCEND_FLASH_HOT_PAGES or lower --max-prefill-chunk)"
            )
        hot_s = self._lru_hot.pop(chosen_lp)
        self.logical_to_hot_cpu[chosen_lp] = -1
        if bool(self._dirty_in_hbm[chosen_lp]):
            d2h_evict_pairs.append((chosen_lp, hot_s))
            self._dirty_in_hbm[chosen_lp] = False
            self._dram_valid[chosen_lp] = True
        else:
            self.clean_evictions += 1
        return hot_s

    def _flush_d2h_pairs(
        self,
        pairs: list[tuple[int, int]],
        *,
        wait_on_h2d: bool,
        wait_on_compute: bool,
    ) -> None:
        if self._d2h_stream is not None and self._compute_done_ev is not None:
            compute_s = torch.npu.current_stream(self.device)
            self._compute_done_ev.record(compute_s)
            self._d2h_stream.wait_event(self._compute_done_ev)
            with torch.npu.stream(self._d2h_stream):
                for lp, hot_s in pairs:
                    dram_row = self.dram_mla_arena[lp]
                    for src_spec in self._sources:
                        dst = dram_row[
                            src_spec.dram_offset : src_spec.dram_offset + src_spec.bytes_per_page
                        ]
                        dst.copy_(src_spec.hbm_flat[hot_s], non_blocking=True)
                self._d2h_done_ev.record(self._d2h_stream)
            if wait_on_h2d and self._h2d_stream is not None:
                self._h2d_stream.wait_event(self._d2h_done_ev)
            if wait_on_compute:
                compute_s.wait_event(self._d2h_done_ev)
                self._d2h_in_flight = False
            else:
                self._d2h_in_flight = True
        else:
            for lp, hot_s in pairs:
                dram_row = self.dram_mla_arena[lp]
                for src_spec in self._sources:
                    dst = dram_row[
                        src_spec.dram_offset : src_spec.dram_offset + src_spec.bytes_per_page
                    ]
                    dst.copy_(src_spec.hbm_flat[hot_s], non_blocking=False)

    def _enqueue_h2d_pairs(self, pairs: list[tuple[int, int]]) -> None:
        if self._h2d_stream is not None and self._compute_done_ev is not None:
            compute_s = torch.npu.current_stream(self.device)
            self._compute_done_ev.record(compute_s)
            self._h2d_stream.wait_event(self._compute_done_ev)
            with torch.npu.stream(self._h2d_stream):
                for lp, hot_s in pairs:
                    dram_row = self.dram_mla_arena[lp]
                    for src_spec in self._sources:
                        src = dram_row[
                            src_spec.dram_offset : src_spec.dram_offset + src_spec.bytes_per_page
                        ]
                        src_spec.hbm_flat[hot_s].copy_(src, non_blocking=True)
                self._h2d_ready_ev.record(self._h2d_stream)
            self._h2d_pending = True
        else:
            for lp, hot_s in pairs:
                dram_row = self.dram_mla_arena[lp]
                for src_spec in self._sources:
                    src = dram_row[
                        src_spec.dram_offset : src_spec.dram_offset + src_spec.bytes_per_page
                    ]
                    src_spec.hbm_flat[hot_s].copy_(src, non_blocking=False)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for s in (self._h2d_stream, self._d2h_stream):
            if s is not None:
                s.synchronize()
        self._h2d_stream = None
        self._d2h_stream = None
        self._compute_done_ev = None
        self._h2d_ready_ev = None
        self._d2h_done_ev = None
        self._eager_d2h_ev = None
