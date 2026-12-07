# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""Certified Exact-Argmax LM Head for SM120/SM90 (INT8 screen + Cauchy-Schwarz BF16 rescore).

Adapted from SpecPilot's `SPECPILOT_D4` certified argmax head for zstep's TP-sharded
and single-GPU decode/verify paths:
1. Screen: stream an INT8 per-row quantized copy `q` of BF16 `lm_head.weight` (1 byte/weight,
   ~2x less HBM traffic than BF16) to compute approximate logits `l_tilde[r, v] = s_v * (h_r . q_v)`
   and per-row `||h_r||_2`.
2. Certificate: each vocab row `v` stores `eb_v = (||W_v - s_v q_v||_2 + c_acc * ||W_v||_2) * (1 + 2^-20)`.
   By Cauchy-Schwarz, `|l_exact - l_tilde| <= b_rv = ||h_r||_2 * eb_v`.
   Row lower-bound max `T_r = max_v (l_tilde[r, v] - b_rv)` prunes every vocab row whose
   upper bound `l_tilde[r, v] + b_rv < T_r - tie_ulp_r`.
3. Rescore: exact BF16 dot products (`h_r . W_v`, FP32 accumulate rounded to BF16) are
   evaluated only on surviving candidates `C_r` (typically 1-8 rows out of 32K-248K).
4. Overflow Fallback: rows with `|C_r| > kmax` fall back on-device to exact BF16 GEMM
   with zero host synchronization (100% CUDA-Graph safe).

Pure-NumPy exact reference functions live alongside the lazy-imported Triton kernels so
CPU-only CI validates the Cauchy-Schwarz certificate without requiring PyTorch or CUDA.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

# Relative FP32 summation slack factor gamma_K (factor 2 covers screen + rescore rounding).
_FP32_UNIT_ROUNDOFF: float = 2.0**-23
_NORM_SLACK: float = 1.0 + 2.0**-20
_BF16_ULP_RATIO: float = 0.0078125  # 2^-7


def c_acc_for_hidden_dim(hidden_dim: int) -> float:
    """Worst-case relative FP32 dot-product accumulation slack for dimension `K`."""
    return float(max(1, int(hidden_dim))) * _FP32_UNIT_ROUNDOFF * 2.0


def bf16_round_numpy(values: np.ndarray) -> np.ndarray:
    """Round a NumPy array to IEEE-754 bfloat16 (round-to-nearest-even) returned as float32."""
    f32 = np.ascontiguousarray(values, dtype=np.float32)
    u32 = f32.view(np.uint32)
    nan_mask = (u32 & np.uint32(0x7FFF_FFFF)) > np.uint32(0x7F80_0000)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = (u32 + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF_0000)
    out_u32 = np.where(nan_mask, (u32 & np.uint32(0xFFFF_0000)) | np.uint32(0x0040_0000), rounded)
    return out_u32.view(np.float32)


def _tie_threshold_numpy(t_val: np.ndarray, h_norm: np.ndarray, eb_max: float) -> np.ndarray:
    return t_val - ((np.abs(t_val) + 2.0 * h_norm * eb_max) * _BF16_ULP_RATIO + 1e-30)


@dataclass(frozen=True)
class Int8ScreenTable:
    """Precomputed per-row INT8 quantization and Cauchy-Schwarz error bounds for `lm_head`."""

    q_int8: np.ndarray  # [V, K] int8
    scale: np.ndarray  # [V] float32
    error_bound: np.ndarray  # [V] float32
    error_bound_max: float


@dataclass(frozen=True)
class CertifiedArgmaxResult:
    """Certified exact argmax result over local or full vocabulary."""

    argmax_ids: np.ndarray  # [M] int64 (offset by `vocab_offset`)
    argmax_logits_bf16: np.ndarray  # [M] float32 (BF16-rounded exact logit)
    candidate_counts: np.ndarray  # [M] int32
    overflow_mask: np.ndarray  # [M] bool


def build_int8_screen_numpy(
    weight: np.ndarray,
    *,
    c_acc: float | None = None,
) -> Int8ScreenTable:
    """Build per-row INT8 screen and Cauchy-Schwarz error bounds from `[V, K]` BF16 weights."""
    w_bf16 = bf16_round_numpy(weight)
    if w_bf16.ndim != 2:
        raise ValueError(f"Expected 2D weight [V, K], got shape {w_bf16.shape}")
    _, hidden_dim = w_bf16.shape
    acc_slack = c_acc_for_hidden_dim(hidden_dim) if c_acc is None else float(c_acc)

    absmax = np.maximum(np.max(np.abs(w_bf16), axis=1), np.float32(1e-30))
    scale = (absmax / np.float32(127.0)).astype(np.float32)
    q_f32 = np.clip(np.rint(w_bf16 / scale[:, None]), -127.0, 127.0)
    q_int8 = q_f32.astype(np.int8)

    w_f64 = w_bf16.astype(np.float64)
    deq_f64 = q_f32.astype(np.float64) * scale[:, None].astype(np.float64)
    quant_err = np.linalg.norm(w_f64 - deq_f64, axis=1)
    w_norm = np.linalg.norm(w_f64, axis=1)
    eb = ((quant_err + acc_slack * w_norm) * _NORM_SLACK).astype(np.float32)
    eb_max = float(np.max(eb)) if eb.size > 0 else 0.0
    return Int8ScreenTable(
        q_int8=q_int8,
        scale=scale,
        error_bound=eb,
        error_bound_max=eb_max,
    )


def certified_argmax_numpy(
    hidden: np.ndarray,
    weight: np.ndarray,
    screen: Int8ScreenTable,
    *,
    kmax: int = 128,
    vocab_offset: int = 0,
) -> CertifiedArgmaxResult:
    """Pure-NumPy exact reference for Certified Exact-Argmax LM Head (`D4`)."""
    h_bf16 = bf16_round_numpy(hidden)
    w_bf16 = bf16_round_numpy(weight)
    if h_bf16.ndim != 2 or w_bf16.ndim != 2 or h_bf16.shape[1] != w_bf16.shape[1]:
        raise ValueError(
            f"Incompatible shapes hidden={h_bf16.shape}, weight={w_bf16.shape}"
        )
    num_rows = h_bf16.shape[0]

    # Phase 1: INT8 screen + ||h_r||_2
    h_f32 = h_bf16.astype(np.float32)
    h_norm = (
        np.sqrt(np.sum(h_f32 * h_f32, axis=1, dtype=np.float32)) * np.float32(_NORM_SLACK)
    ).astype(np.float32)
    l_tilde = (h_f32 @ screen.q_int8.astype(np.float32).T) * screen.scale[None, :]
    bounds = h_norm[:, None] * screen.error_bound[None, :]
    t_lower = np.max(l_tilde - bounds, axis=1)
    thresh = _tie_threshold_numpy(t_lower, h_norm, screen.error_bound_max)

    # Phase 2-4: Candidate select, exact BF16 rescore, and overflow fallback
    out_ids = np.zeros((num_rows,), dtype=np.int64)
    out_logits = np.zeros((num_rows,), dtype=np.float32)
    cand_counts = np.zeros((num_rows,), dtype=np.int32)
    overflow = np.zeros((num_rows,), dtype=np.bool_)

    for r in range(num_rows):
        cand_idx = np.flatnonzero(l_tilde[r] + bounds[r] >= thresh[r])
        cnt = int(cand_idx.shape[0])
        cand_counts[r] = cnt
        if cnt == 0 or cnt > kmax:
            overflow[r] = cnt > kmax
            exact_row = bf16_round_numpy(w_bf16 @ h_f32[r])
            best_local = int(np.argmax(exact_row))
            out_ids[r] = int(vocab_offset) + best_local
            out_logits[r] = float(exact_row[best_local])
        else:
            exact_sub = bf16_round_numpy(w_bf16[cand_idx] @ h_f32[r])
            best_pos = int(np.argmax(exact_sub))
            best_local = int(cand_idx[best_pos])
            out_ids[r] = int(vocab_offset) + best_local
            out_logits[r] = float(exact_sub[best_pos])

    return CertifiedArgmaxResult(
        argmax_ids=out_ids,
        argmax_logits_bf16=out_logits,
        candidate_counts=cand_counts,
        overflow_mask=overflow,
    )


def exact_bf16_argmax_numpy(
    hidden: np.ndarray,
    weight: np.ndarray,
    *,
    vocab_offset: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Reference exact argmax (first-index tie break) over BF16-rounded `h @ W^T`."""
    h_bf16 = bf16_round_numpy(hidden)
    w_bf16 = bf16_round_numpy(weight)
    logits = bf16_round_numpy(h_bf16 @ w_bf16.T)
    ids = np.argmax(logits, axis=1).astype(np.int64)
    vals = logits[np.arange(logits.shape[0]), ids]
    return ids + int(vocab_offset), vals


# ---------------------------------------------------------------------------
# Lazy-imported CUDA-Graph-safe Triton implementation (zero host syncs)
# ---------------------------------------------------------------------------

_TRITON_KERNELS: dict[str, Any] | None = None


def _load_triton_kernels() -> dict[str, Any]:
    global _TRITON_KERNELS
    if _TRITON_KERNELS is not None:
        return _TRITON_KERNELS
    import triton
    import triton.language as tl

    @triton.jit
    def _tie_threshold_tl(t_val, hn, ebmax):
        return t_val - ((tl.abs(t_val) + 2.0 * hn * ebmax) * 0.0078125 + 1e-30)

    @triton.jit
    def _sortable_bf16_key_tl(val_bf16, v_idx):
        # Pack (sortable uint16 bf16 bits, ~v_idx) into int64 so atomic_max selects
        # highest BF16 logit with deterministic lowest-index tie break.
        u = val_bf16.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
        s = tl.where((u & 0x8000) != 0, 0xFFFF - u, u | 0x8000)
        return (s.to(tl.int64) << 32) | (0x7FFF_FFFF - v_idx).to(tl.int64)

    @triton.jit
    def _certified_screen_kernel(
        h_ptr,
        q_ptr,
        s_ptr,
        eb_ptr,
        ebmax_ptr,
        hn_ptr,
        l_ptr,
        u_ptr,
        t_ptr,
        M,
        V,
        K,
        stride_h,
        stride_q,
        stride_l,
        stride_u,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BM: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        n0 = pid * BLOCK_N
        m0 = tl.program_id(1).to(tl.int64) * BM
        offs_m = m0 + tl.arange(0, BM)
        offs_n = n0 + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        mmask = offs_m < M
        nmask = offs_n < V

        acc = tl.zeros((BLOCK_N, BM), dtype=tl.float32)
        hsq = tl.zeros((BLOCK_K, BM), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            k_idx = k0 + offs_k
            kmask = k_idx < K
            ht = tl.load(
                h_ptr + offs_m[None, :] * stride_h + k_idx[:, None],
                mask=mmask[None, :] & kmask[:, None],
                other=0.0,
            )
            w_i8 = tl.load(
                q_ptr + offs_n[:, None] * stride_q + k_idx[None, :],
                mask=nmask[:, None] & kmask[None, :],
                other=0,
            )
            acc = tl.dot(w_i8.to(tl.bfloat16), ht, acc)
            hf = ht.to(tl.float32)
            hsq += hf * hf

        hn = tl.sqrt(tl.sum(hsq, axis=0)) * 1.0000009536743164
        if pid == 0:
            tl.store(hn_ptr + offs_m, hn, mask=mmask)

        s = tl.load(s_ptr + offs_n, mask=nmask, other=0.0)
        eb = tl.load(eb_ptr + offs_n, mask=nmask, other=0.0)
        ebmax = tl.load(ebmax_ptr)
        lt = acc * s[:, None]
        bnd = eb[:, None] * hn[None, :]
        lo = tl.where(nmask[:, None], lt - bnd, -float("inf"))
        up = tl.max(tl.where(nmask[:, None], lt + bnd, -float("inf")), axis=0)
        tmax = tl.max(lo, axis=0)
        old = tl.atomic_max(t_ptr + offs_m, tmax, mask=mmask)
        tcur = tl.maximum(old, tmax)
        keep = (up >= _tie_threshold_tl(tcur, hn, ebmax)) & mmask
        tl.store(
            u_ptr + offs_m * stride_u + pid,
            tl.where(keep, up, -float("inf")),
            mask=mmask,
        )
        tl.store(
            l_ptr + offs_m[None, :] * stride_l + offs_n[:, None],
            lt,
            mask=nmask[:, None] & keep[None, :],
        )

    @triton.jit
    def _certified_select_kernel(
        l_ptr,
        u_ptr,
        eb_ptr,
        ebmax_ptr,
        hn_ptr,
        t_ptr,
        cnt_ptr,
        cand_ptr,
        V,
        NT,
        stride_l,
        stride_u,
        KMAX,
        TB: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        r = tl.program_id(1).to(tl.int64)
        offs_t = tl.program_id(0).to(tl.int64) * TB + tl.arange(0, TB)
        tm = offs_t < NT
        u = tl.load(u_ptr + r * stride_u + offs_t, mask=tm, other=-float("inf"))
        hn = tl.load(hn_ptr + r)
        thr = _tie_threshold_tl(tl.load(t_ptr + r), hn, tl.load(ebmax_ptr))
        tpass = (u >= thr) & tm
        if tl.max(tpass.to(tl.int32), axis=0) > 0:
            offs = offs_t[:, None] * BLOCK_N + tl.arange(0, BLOCK_N)[None, :]
            vm = tpass[:, None] & (offs < V)
            lt = tl.load(l_ptr + r * stride_l + offs, mask=vm, other=-float("inf"))
            eb = tl.load(eb_ptr + offs, mask=vm, other=0.0)
            sel = (lt + eb * hn >= thr) & vm
            si = tl.reshape(sel.to(tl.int32), (TB * BLOCK_N,))
            n = tl.sum(si, axis=0)
            base = tl.atomic_add(cnt_ptr + r, n)
            pos = base + tl.cumsum(si, axis=0) - 1
            flat = tl.reshape(offs, (TB * BLOCK_N,))
            tl.store(
                cand_ptr + r * KMAX + pos,
                flat.to(tl.int32),
                mask=(si > 0) & (pos < KMAX),
            )

    @triton.jit
    def _certified_rescore_kernel(
        h_ptr,
        w_ptr,
        cnt_ptr,
        cand_ptr,
        best_ptr,
        K,
        stride_h,
        stride_w,
        KMAX,
        BKF: tl.constexpr,
    ):
        r = tl.program_id(0).to(tl.int64)
        j = tl.program_id(1).to(tl.int64)
        if j < tl.minimum(tl.load(cnt_ptr + r), KMAX):
            v = tl.load(cand_ptr + r * KMAX + j)
            offs_k = tl.arange(0, BKF)
            km = offs_k < K
            w = tl.load(
                w_ptr + v.to(tl.int64) * stride_w + offs_k,
                mask=km,
                other=0.0,
            ).to(tl.float32)
            hk = tl.load(h_ptr + r * stride_h + offs_k, mask=km, other=0.0).to(tl.float32)
            acc = tl.sum(w * hk, axis=0)
            tl.atomic_max(best_ptr + r, _sortable_bf16_key_tl(acc.to(tl.bfloat16), v))

    @triton.jit
    def _certified_fallback_kernel(
        h_ptr,
        w_ptr,
        cnt_ptr,
        best_ptr,
        M,
        V,
        K,
        stride_h,
        stride_w,
        KMAX,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BM: tl.constexpr,
    ):
        m0 = tl.program_id(1).to(tl.int64) * BM
        offs_m = m0 + tl.arange(0, BM)
        mmask = offs_m < M
        cnt = tl.load(cnt_ptr + offs_m, mask=mmask, other=0)
        ovf = (cnt > KMAX) & mmask
        if tl.max(ovf.to(tl.int32), axis=0) > 0:
            offs_k = tl.arange(0, BLOCK_K)
            num_progs = tl.num_programs(0).to(tl.int64)
            n_start = tl.program_id(0).to(tl.int64) * BLOCK_N
            n_step = num_progs * BLOCK_N
            n0 = n_start
            while n0 < V:
                offs_n = n0 + tl.arange(0, BLOCK_N)
                nmask = offs_n < V
                acc = tl.zeros((BLOCK_N, BM), dtype=tl.float32)
                for k0 in range(0, K, BLOCK_K):
                    k_idx = k0 + offs_k
                    kmask = k_idx < K
                    ht = tl.load(
                        h_ptr + offs_m[None, :] * stride_h + k_idx[:, None],
                        mask=ovf[None, :] & kmask[:, None],
                        other=0.0,
                    )
                    wt = tl.load(
                        w_ptr + offs_n[:, None] * stride_w + k_idx[None, :],
                        mask=nmask[:, None] & kmask[None, :],
                        other=0.0,
                    )
                    acc = tl.dot(wt, ht, acc)
                key = _sortable_bf16_key_tl(acc.to(tl.bfloat16), offs_n.to(tl.int32)[:, None])
                key = tl.where(nmask[:, None], key, 0)
                tl.atomic_max(best_ptr + offs_m, tl.max(key, axis=0), mask=ovf)
                n0 += n_step

    @triton.jit
    def _certified_finalize_kernel(
        best_ptr,
        ids_ptr,
        vals_ptr,
        t_ptr,
        cnt_ptr,
        cnt_last_ptr,
        vocab_offset,
        M,
        BLOCK: tl.constexpr,
    ):
        offs = tl.arange(0, BLOCK)
        m = offs < M
        key = tl.load(best_ptr + offs, mask=m, other=0)
        local_id = (0x7FFF_FFFF - (key & 0xFFFF_FFFF)).to(tl.int32)
        s_bits = ((key >> 32) & 0xFFFF).to(tl.int32)
        raw_bf16_u16 = tl.where((s_bits & 0x8000) != 0, s_bits & 0x7FFF, 0xFFFF - s_bits)
        val_bf16 = raw_bf16_u16.to(tl.int16).to(tl.bfloat16, bitcast=True)
        tl.store(ids_ptr + offs, local_id + vocab_offset, mask=m)
        tl.store(vals_ptr + offs, val_bf16, mask=m)
        tl.store(cnt_last_ptr + offs, tl.load(cnt_ptr + offs, mask=m, other=0), mask=m)
        tl.store(best_ptr + offs, tl.zeros((BLOCK,), dtype=tl.int64), mask=m)
        tl.store(t_ptr + offs, tl.full((BLOCK,), -float("inf"), dtype=tl.float32), mask=m)
        tl.store(cnt_ptr + offs, tl.zeros((BLOCK,), dtype=tl.int32), mask=m)

    _TRITON_KERNELS = {
        "screen": _certified_screen_kernel,
        "select": _certified_select_kernel,
        "rescore": _certified_rescore_kernel,
        "fallback": _certified_fallback_kernel,
        "finalize": _certified_finalize_kernel,
    }
    return _TRITON_KERNELS


def build_int8_screen_torch(weight: Any, *, chunk: int = 16384) -> dict[str, Any]:
    """Build GPU INT8 screening copy + Cauchy-Schwarz error bounds from BF16 `[V, K]` weight."""
    import torch

    v_dim, k_dim = int(weight.shape[0]), int(weight.shape[1])
    c_acc = c_acc_for_hidden_dim(k_dim)
    q = torch.empty((v_dim, k_dim), dtype=torch.int8, device=weight.device)
    s = torch.empty((v_dim,), dtype=torch.float32, device=weight.device)
    eb = torch.empty((v_dim,), dtype=torch.float32, device=weight.device)
    for start in range(0, v_dim, chunk):
        end = min(v_dim, start + chunk)
        w = weight[start:end].float()
        am = w.abs().amax(dim=1).clamp_min(1e-30)
        sc = am / 127.0
        qi = torch.round(w / sc[:, None]).clamp_(-127, 127)
        err = (w - qi * sc[:, None]).norm(dim=1)
        q[start:end] = qi.to(torch.int8)
        s[start:end] = sc
        eb[start:end] = (err + c_acc * w.norm(dim=1)) * _NORM_SLACK
    return {"q": q, "s": s, "eb": eb, "ebmax": eb.max().reshape(1).clone()}


class CertifiedArgmaxHead:
    """Static-buffer CUDA-Graph-safe SM120/SM90 Certified Exact-Argmax LM Head."""

    def __init__(
        self,
        weight: Any,
        *,
        kmax: int = 128,
        max_rows: int = 64,
        vocab_offset: int = 0,
        screen: dict[str, Any] | None = None,
        screen_cfg: tuple[int, int, int, int] = (128, 128, 3, 4),
    ) -> None:
        import torch
        import triton

        if weight.dtype != torch.bfloat16 or weight.dim() != 2 or not weight.is_contiguous():
            raise ValueError("CertifiedArgmaxHead requires contiguous 2D torch.bfloat16 weight")
        self.weight = weight
        self.vocab_size = int(weight.shape[0])
        self.hidden_dim = int(weight.shape[1])
        self.kmax = int(kmax)
        self.max_rows = int(max_rows)
        self.vocab_offset = int(vocab_offset)
        self.screen_cfg = screen_cfg
        self.screen = screen if screen is not None else build_int8_screen_torch(weight)
        self._kernels = _load_triton_kernels()

        dev = weight.device
        self.ntiles = triton.cdiv(self.vocab_size, screen_cfg[0])
        self.hn = torch.zeros(self.max_rows, dtype=torch.float32, device=dev)
        self.t = torch.full((self.max_rows,), -float("inf"), dtype=torch.float32, device=dev)
        self.cnt = torch.zeros(self.max_rows, dtype=torch.int32, device=dev)
        self.cnt_last = torch.zeros(self.max_rows, dtype=torch.int32, device=dev)
        self.best = torch.zeros(self.max_rows, dtype=torch.int64, device=dev)
        self.ids = torch.zeros(self.max_rows, dtype=torch.int32, device=dev)
        self.best_vals = torch.zeros(self.max_rows, dtype=torch.bfloat16, device=dev)
        self.cand = torch.zeros(self.max_rows * self.kmax, dtype=torch.int32, device=dev)
        self.lbuf = torch.empty((self.max_rows, self.vocab_size), dtype=torch.float32, device=dev)
        self.ubuf = torch.empty((self.max_rows, self.ntiles), dtype=torch.float32, device=dev)

    def forward_local_argmax(self, hidden: Any) -> tuple[Any, Any]:
        """Return `(ids[M] int32, best_vals[M] bf16)` on static buffers with zero host sync."""
        import torch
        import triton

        num_rows, hidden_dim = int(hidden.shape[0]), int(hidden.shape[1])
        if hidden_dim != self.hidden_dim or num_rows > self.max_rows:
            raise ValueError(
                f"Expected hidden shape [<= {self.max_rows}, {self.hidden_dim}], "
                f"got {tuple(hidden.shape)}"
            )
        if hidden.dtype != torch.bfloat16 or hidden.stride(1) != 1:
            raise ValueError("hidden must be row-contiguous torch.bfloat16")

        bn, bk, ns, nw = self.screen_cfg
        bm = 16 if num_rows <= 16 else (32 if num_rows <= 32 else 64)
        mt = triton.cdiv(num_rows, bm)
        select_tb = 16
        fallback_ctas = min(256, triton.cdiv(self.vocab_size, 128))

        self._kernels["screen"][(self.ntiles, mt)](
            hidden,
            self.screen["q"],
            self.screen["s"],
            self.screen["eb"],
            self.screen["ebmax"],
            self.hn,
            self.lbuf,
            self.ubuf,
            self.t,
            num_rows,
            self.vocab_size,
            hidden_dim,
            hidden.stride(0),
            self.screen["q"].stride(0),
            self.lbuf.stride(0),
            self.ubuf.stride(0),
            BLOCK_N=bn,
            BLOCK_K=bk,
            BM=bm,
            num_warps=nw,
            num_stages=ns,
        )
        self._kernels["select"][(triton.cdiv(self.ntiles, select_tb), num_rows)](
            self.lbuf,
            self.ubuf,
            self.screen["eb"],
            self.screen["ebmax"],
            self.hn,
            self.t,
            self.cnt,
            self.cand,
            self.vocab_size,
            self.ntiles,
            self.lbuf.stride(0),
            self.ubuf.stride(0),
            self.kmax,
            TB=select_tb,
            BLOCK_N=bn,
            num_warps=4,
        )
        self._kernels["rescore"][(num_rows, self.kmax)](
            hidden,
            self.weight,
            self.cnt,
            self.cand,
            self.best,
            hidden_dim,
            hidden.stride(0),
            self.weight.stride(0),
            self.kmax,
            BKF=triton.next_power_of_2(hidden_dim),
            num_warps=4,
        )
        self._kernels["fallback"][(fallback_ctas, mt)](
            hidden,
            self.weight,
            self.cnt,
            self.best,
            num_rows,
            self.vocab_size,
            hidden_dim,
            hidden.stride(0),
            self.weight.stride(0),
            self.kmax,
            BLOCK_N=128,
            BLOCK_K=64,
            BM=bm,
            num_warps=4,
            num_stages=3,
        )
        self._kernels["finalize"][(1,)](
            self.best,
            self.ids,
            self.best_vals,
            self.t,
            self.cnt,
            self.cnt_last,
            self.vocab_offset,
            num_rows,
            BLOCK=triton.next_power_of_2(max(num_rows, 16)),
            num_warps=1,
        )
        return self.ids[:num_rows], self.best_vals[:num_rows]
