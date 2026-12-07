# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""Tree-WY Gated DeltaNet (GDN) Verify + Snapshot-Free Lazy Commit for SM120.

Adapted from SpecPilot's `SPECPILOT_K_GDN_WY` / `D3W` kernels for zstep's Qwen3.5 /
Qwen4 SM120 GDN speculative tree verification:
1. Algebraic Tree-WY formulation: evaluates the Gated Delta Rule for all `N` nodes of a
   speculative candidate tree in parallel without sequential loops or per-node FP32 state
   snapshots. Given strict ancestor mask `Anc[t, s]` and root-path cumulative log-decay
   `gamma_t = sum_{u in path(t)} g_u`, the nilpotent lower-triangular operator
   `X[t, s] = beta_t * Anc[t, s] * exp(gamma_t - gamma_s) * (kn_s . kn_t)` satisfies
   `(I + X)^-1 = (I - X)(I + X^2)(I + X^4)(I + X^8)[(I + X^16)]`, recovering exact
   recurrent node outputs in O(log D) Tensor-Core matmuls.
2. Ozaki 3-way BF16 split (`h_hi + h_mid + h_lo`): retains full 24-bit FP32 mantissa
   precision of the recurrent state while executing projections on BF16 Tensor Cores.
3. Snapshot-free lazy commit + `L2::evict_first`: verify writes only compact `(kn, v, g, beta)`
   per node with `eviction_policy="evict_first"` (~33 KiB vs ~3 MiB FP32 state snapshot)
   and replays only the accepted root-to-leaf path into the persistent recurrent state.
4. SM120 shared-memory budget invariant: `BV=64, num_warps=8` fits safely inside SM120's
   99 KiB opt-in per-block shared memory limit.

Pure-NumPy exact reference functions live alongside the lazy-imported Triton kernels so
CPU-only CI validates algebraic equivalence against sequential per-path recurrence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

# SM120 opt-in shared memory per block is 99 KiB; BV=64 stays comfortably within budget.
SM120_WY_BV: int = 64
SM120_WY_WARPS: int = 8
SM120_COMMIT_BV: int = 32


@dataclass(frozen=True)
class TreeGdnVerifyOutput:
    """Outputs and compact lazy-commit inputs from Tree-WY GDN verification."""

    outputs: np.ndarray  # [N, HV, V] float32
    kn_scratch: np.ndarray  # [N, H, K] float32 (L2-normalized keys)
    v_scratch: np.ndarray  # [N, HV, V] float32
    g_scratch: np.ndarray  # [N, HV] float32
    beta_scratch: np.ndarray  # [N, HV] float32


def build_ancestor_matrices_numpy(parents: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build strict `anc[t, s]` and inclusive `anc_eq[t, s]` boolean matrices for topological tree.

    Requires node `0` as root (`parents[0] < 0`) and topological parent ordering (`parents[i] < i`).
    """
    p = np.asarray(parents, dtype=np.int64)
    n_nodes = int(p.shape[0])
    if n_nodes <= 0:
        raise ValueError("Tree must contain at least 1 root node")
    anc = np.zeros((n_nodes, n_nodes), dtype=np.bool_)
    for node in range(1, n_nodes):
        cur = int(p[node])
        if cur < 0 or cur >= node:
            raise ValueError(
                f"Non-topological parent pointer at node {node}: parent={cur} (expected 0 <= p < {node})"
            )
        while cur >= 0:
            anc[node, cur] = True
            cur = int(p[cur]) if cur > 0 else -1
    anc_eq = anc | np.eye(n_nodes, dtype=np.bool_)
    return anc, anc_eq


def _softplus_numpy(x: np.ndarray, beta: float = 1.0, threshold: float = 20.0) -> np.ndarray:
    bx = beta * x
    return np.where(bx <= threshold, np.log1p(np.exp(np.minimum(bx, threshold))) / beta, x)


def gdn_sequential_branch_reference_numpy(
    *,
    a_log: np.ndarray,
    a: np.ndarray,
    dt_bias: np.ndarray,
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    b: np.ndarray,
    h0: np.ndarray,
    parents: np.ndarray,
    scale: float | None = None,
    softplus_beta: float = 1.0,
    softplus_threshold: float = 20.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Gold-standard sequential GDN recurrence evaluated independently along each node's root path.

    Shapes:
      a_log, dt_bias: [HV]
      a, b: [N, HV]
      q, k: [N, H, K]
      v: [N, HV, V]
      h0: [HV, K, V]
      parents: [N]
    Returns `(outputs [N, HV, V], per_node_states [N, HV, K, V])`.
    """
    n_nodes, n_h, k_dim = q.shape
    n_hv = v.shape[1]
    v_dim = v.shape[2]
    head_ratio = n_hv // n_h
    q_scale = (float(k_dim) ** -0.5) if scale is None else float(scale)

    outputs = np.zeros((n_nodes, n_hv, v_dim), dtype=np.float32)
    states = np.zeros((n_nodes, n_hv, k_dim, v_dim), dtype=np.float32)
    p = np.asarray(parents, dtype=np.int64)

    for node in range(n_nodes):
        parent = int(p[node]) if node > 0 else -1
        prev_h = h0.astype(np.float32).copy() if parent < 0 else states[parent].copy()
        for hv in range(n_hv):
            h_idx = hv // head_ratio
            q_vec = q[node, h_idx].astype(np.float32)
            k_vec = k[node, h_idx].astype(np.float32)
            v_vec = v[node, hv].astype(np.float32)
            g_val = float(
                -np.exp(float(a_log[hv]))
                * _softplus_numpy(
                    np.asarray(float(a[node, hv]) + float(dt_bias[hv]), dtype=np.float32),
                    beta=softplus_beta,
                    threshold=softplus_threshold,
                )
            )
            beta_val = float(1.0 / (1.0 + np.exp(-float(b[node, hv]))))
            qn = (q_vec / np.sqrt(np.sum(q_vec * q_vec) + 1e-6)) * q_scale
            kn = k_vec / np.sqrt(np.sum(k_vec * k_vec) + 1e-6)

            h_mat = prev_h[hv] * np.exp(g_val)
            delta = (v_vec - kn @ h_mat) * beta_val
            h_mat = h_mat + np.outer(kn, delta)
            outputs[node, hv] = qn @ h_mat
            states[node, hv] = h_mat

    return outputs, states


def gdn_tree_wy_verify_numpy(
    *,
    a_log: np.ndarray,
    a: np.ndarray,
    dt_bias: np.ndarray,
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    b: np.ndarray,
    h0: np.ndarray,
    parents: np.ndarray,
    scale: float | None = None,
    softplus_beta: float = 1.0,
    softplus_threshold: float = 20.0,
) -> TreeGdnVerifyOutput:
    """Exact algebraic Tree-WY GDN verify using nilpotent `(I+X)^-1` Neumann product."""
    n_nodes, n_h, k_dim = q.shape
    n_hv = v.shape[1]
    v_dim = v.shape[2]
    head_ratio = n_hv // n_h
    q_scale = (float(k_dim) ** -0.5) if scale is None else float(scale)

    anc, anc_eq = build_ancestor_matrices_numpy(parents)
    qf = q.astype(np.float32)
    kf = k.astype(np.float32)
    vf = v.astype(np.float32)
    h0f = h0.astype(np.float32)

    rq = 1.0 / np.sqrt(np.sum(qf * qf, axis=-1, keepdims=True) + 1e-6)
    rk = 1.0 / np.sqrt(np.sum(kf * kf, axis=-1, keepdims=True) + 1e-6)
    qn_all = qf * (rq * q_scale)
    kn_all = kf * rk

    x_in = a.astype(np.float32) + dt_bias.astype(np.float32)[None, :]
    g_all = (-np.exp(a_log.astype(np.float32))[None, :] * _softplus_numpy(
        x_in, beta=softplus_beta, threshold=softplus_threshold
    )).astype(np.float32)
    beta_all = (1.0 / (1.0 + np.exp(-b.astype(np.float32)))).astype(np.float32)

    outputs = np.zeros((n_nodes, n_hv, v_dim), dtype=np.float32)
    anc_eq_f = anc_eq.astype(np.float32)

    for hv in range(n_hv):
        h_idx = hv // head_ratio
        qn = qn_all[:, h_idx, :]  # [N, K]
        kn = kn_all[:, h_idx, :]  # [N, K]
        g_vec = g_all[:, hv]  # [N]
        beta_vec = beta_all[:, hv]  # [N]

        gam = anc_eq_f @ g_vec  # [N]
        dgam = gam[:, None] - gam[None, :]
        exp_dgam_strict = np.where(anc, np.exp(np.where(anc, dgam, 0.0)), 0.0)
        exp_dgam_inc = np.where(anc_eq, np.exp(np.where(anc_eq, dgam, 0.0)), 0.0)

        kk = kn @ kn.T
        qk = qn @ kn.T
        x_mat = (beta_vec[:, None] * exp_dgam_strict * kk).astype(np.float32)
        p_mat = (exp_dgam_inc * qk).astype(np.float32)

        egam = np.exp(gam).astype(np.float32)
        a_proj = kn @ h0f[hv]  # [N, V]
        qh_proj = qn @ h0f[hv]  # [N, V]
        rhs = (beta_vec[:, None] * (vf[:, hv, :] - egam[:, None] * a_proj)).astype(np.float32)

        # Nilpotent product: (I + X)^-1 rhs = (I - X)(I + X^2)(I + X^4)(I + X^8)... rhs
        r = rhs
        pow_x = x_mat
        factors: list[np.ndarray] = []
        depth_power = 2
        while depth_power < n_nodes:
            pow_x = pow_x @ pow_x
            factors.append(pow_x)
            depth_power *= 2
        for mat in reversed(factors):
            r = r + mat @ r
        vp = r - x_mat @ r
        outputs[:, hv, :] = egam[:, None] * qh_proj + p_mat @ vp

    return TreeGdnVerifyOutput(
        outputs=outputs,
        kn_scratch=kn_all.astype(np.float32),
        v_scratch=vf,
        g_scratch=g_all,
        beta_scratch=beta_all,
    )


def gdn_tree_lazy_commit_numpy(
    h0: np.ndarray,
    verify_out: TreeGdnVerifyOutput,
    accepted_path: list[int] | np.ndarray,
) -> np.ndarray:
    """Replay ONLY the accepted root-to-leaf path from compact scratch into `h0`."""
    state = h0.astype(np.float32).copy()
    n_hv = state.shape[0]
    n_h = verify_out.kn_scratch.shape[1]
    head_ratio = n_hv // n_h
    for raw_node in accepted_path:
        node = int(raw_node)
        if node < 0:
            break
        for hv in range(n_hv):
            h_idx = hv // head_ratio
            kn = verify_out.kn_scratch[node, h_idx]
            v_vec = verify_out.v_scratch[node, hv]
            g_val = float(verify_out.g_scratch[node, hv])
            beta_val = float(verify_out.beta_scratch[node, hv])
            h_mat = state[hv] * np.exp(g_val)
            delta = (v_vec - kn @ h_mat) * beta_val
            state[hv] = h_mat + np.outer(kn, delta)
    return state


# ---------------------------------------------------------------------------
# Lazy-imported CUDA-Graph-safe SM120 Triton kernels (`L2::evict_first` + WY)
# ---------------------------------------------------------------------------

_TREE_GDN_KERNELS: dict[str, Any] | None = None


def _load_tree_gdn_kernels() -> dict[str, Any]:
    global _TREE_GDN_KERNELS
    if _TREE_GDN_KERNELS is not None:
        return _TREE_GDN_KERNELS
    import triton
    import triton.language as tl

    @triton.jit
    def _gdn_tree_wy_sm120_kernel(
        A_log,
        a,
        dt_bias,
        q,
        k,
        v,
        b,
        o,
        h0_source,
        h0_indices,
        stride_h0,
        parent_ptr,
        row_ptr,
        kn_out,
        v_out,
        g_out,
        beta_out,
        scale,
        softplus_beta,
        softplus_threshold,
        stride_q,
        stride_k,
        stride_v,
        stride_a,
        stride_b,
        N: tl.constexpr,
        NP: tl.constexpr,
        H: tl.constexpr,
        HV: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
        MAXD: tl.constexpr,
    ):
        i_v = tl.program_id(0).to(tl.int64)
        i_n = tl.program_id(1).to(tl.int64)
        i_hv = tl.program_id(2).to(tl.int64)
        i_h = i_hv // (HV // H)
        tt = tl.arange(0, NP)
        valid = tt < N
        par = tl.load(parent_ptr + i_n * N + tt, mask=valid, other=-1).to(tl.int32)
        par = tl.where(tt == 0, -1, par)

        cur = tl.where(valid, par, -1)
        anc = tt[:, None] < 0
        for _ in tl.static_range(MAXD):
            anc = anc | ((tt[None, :] == cur[:, None]) & (cur[:, None] >= 0))
            nxt = tl.sum(tl.where(tt[None, :] == cur[:, None], par[None, :], 0), 1)
            cur = tl.where(cur > 0, nxt, -1)
        eye = tt[:, None] == tt[None, :]
        anc_eq = anc | (eye & valid[:, None])

        toks = (i_n * N + tt).to(tl.int64)
        o_k = tl.arange(0, BK)
        o_v = i_v * BV + tl.arange(0, BV)
        mask_k = o_k < K
        mask_v = o_v < V
        mk = valid[:, None] & mask_k[None, :]
        mv = valid[:, None] & mask_v[None, :]

        qb = tl.load(q + toks[:, None] * stride_q + i_h * K + o_k[None, :], mask=mk, other=0)
        kb = tl.load(k + toks[:, None] * stride_k + i_h * K + o_k[None, :], mask=mk, other=0)
        b_vr = tl.load(v + toks[:, None] * stride_v + i_hv * V + o_v[None, :], mask=mv, other=0)
        b_b = tl.load(b + toks * stride_b + i_hv, mask=valid, other=0).to(tl.float32)
        b_a = tl.load(a + toks * stride_a + i_hv, mask=valid, other=0).to(tl.float32)

        b_h = tl.zeros([BK, BV], dtype=tl.float32)
        idx = tl.load(h0_indices + i_n).to(tl.int64)
        if idx >= 0:
            p_h0 = h0_source + idx * stride_h0 + i_hv * K * V + o_v[None, :] * K + o_k[:, None]
            b_h += tl.load(p_h0, mask=mask_k[:, None] & mask_v[None, :], other=0).to(tl.float32)
        row = tl.load(row_ptr + i_n).to(tl.int64)
        b_a_log = tl.load(A_log + i_hv).to(tl.float32)
        b_dt_bias = tl.load(dt_bias + i_hv).to(tl.float32)

        x_in = b_a + b_dt_bias
        beta_x = softplus_beta * x_in
        softplus_x = tl.where(
            beta_x <= softplus_threshold,
            (1.0 / softplus_beta) * tl.log(1.0 + tl.exp(beta_x)),
            x_in,
        )
        b_g = tl.where(valid, -tl.exp(b_a_log) * softplus_x, 0.0)
        b_beta = tl.where(valid, 1.0 / (1.0 + tl.exp(-b_b)), 0.0)
        qf = qb.to(tl.float32)
        kf = kb.to(tl.float32)
        rq = 1.0 / tl.sqrt(tl.sum(qf * qf, 1) + 1e-6)
        rk = 1.0 / tl.sqrt(tl.sum(kf * kf, 1) + 1e-6)
        gam = tl.sum(tl.where(anc_eq, b_g[None, :], 0.0), 1)

        # Ozaki 3-way BF16 split preserves full 24-bit FP32 state mantissa on Tensor Cores.
        h_hi = b_h.to(tl.bfloat16)
        r1 = b_h - h_hi.to(tl.float32)
        h_mid = r1.to(tl.bfloat16)
        h_lo = (r1 - h_mid.to(tl.float32)).to(tl.bfloat16)
        b_a_proj = (tl.dot(kb, h_hi) + tl.dot(kb, h_mid) + tl.dot(kb, h_lo)) * rk[:, None]
        b_qh_proj = (tl.dot(qb, h_hi) + tl.dot(qb, h_mid) + tl.dot(qb, h_lo)) * (rq * scale)[:, None]

        kbt = tl.trans(kb)
        b_kk = tl.dot(kb, kbt) * (rk[:, None] * rk[None, :])
        b_qk = tl.dot(qb, kbt) * ((rq * scale)[:, None] * rk[None, :])
        dgam = gam[:, None] - gam[None, :]
        x_mat = tl.where(anc, b_beta[:, None] * tl.exp(tl.where(anc, dgam, 0.0)) * b_kk, 0.0)
        p_mat = tl.where(anc_eq, tl.exp(tl.where(anc_eq, dgam, 0.0)) * b_qk, 0.0)
        egam = tl.exp(gam)
        rhs = b_beta[:, None] * (b_vr.to(tl.float32) - egam[:, None] * b_a_proj)

        x2 = tl.dot(x_mat, x_mat, input_precision="tf32x3")
        x4 = tl.dot(x2, x2, input_precision="tf32x3")
        x8 = tl.dot(x4, x4, input_precision="tf32x3")
        r = rhs
        if NP > 16 and MAXD >= 16:
            x16 = tl.dot(x8, x8, input_precision="tf32x3")
            r = r + tl.dot(x16, r, input_precision="tf32x3")
        r = r + tl.dot(x8, r, input_precision="tf32x3")
        r = r + tl.dot(x4, r, input_precision="tf32x3")
        r = r + tl.dot(x2, r, input_precision="tf32x3")
        vp = r - tl.dot(x_mat, r, input_precision="tf32x3")
        b_o = egam[:, None] * b_qh_proj + tl.dot(p_mat, vp, input_precision="tf32x3")

        tl.store(
            o + (toks[:, None] * HV + i_hv) * V + o_v[None, :],
            b_o.to(o.dtype.element_ty),
            mask=mv,
        )
        sbase = row * N + tt
        # L2::evict_first on write-only commit scratch keeps hot MoE/attn weights in L2.
        tl.store(
            v_out + (sbase[:, None] * HV + i_hv) * V + o_v[None, :],
            b_vr,
            mask=mv,
            eviction_policy="evict_first",
        )
        if i_v == 0:
            tl.store(
                kn_out + (sbase[:, None] * H + i_h) * K + o_k[None, :],
                kf * rk[:, None],
                mask=mk,
                eviction_policy="evict_first",
            )
            tl.store(
                g_out + sbase * HV + i_hv,
                b_g,
                mask=valid,
                eviction_policy="evict_first",
            )
            tl.store(
                beta_out + sbase * HV + i_hv,
                b_beta,
                mask=valid,
                eviction_policy="evict_first",
            )

    @triton.jit
    def _gdn_tree_lazy_commit_kernel(
        h0_source,
        h0_indices,
        stride_h0,
        row_ptr,
        path_ptr,
        commit_len_ptr,
        kn_in,
        v_in,
        g_in,
        beta_in,
        N: tl.constexpr,
        H: tl.constexpr,
        HV: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
    ):
        i_v = tl.program_id(0).to(tl.int64)
        i_n = tl.program_id(1).to(tl.int64)
        i_hv = tl.program_id(2).to(tl.int64)
        i_h = i_hv // (HV // H)

        idx = tl.load(h0_indices + i_n).to(tl.int64)
        if idx < 0:
            return
        clen = tl.load(commit_len_ptr + i_n).to(tl.int32)
        if clen <= 0:
            return
        row = tl.load(row_ptr + i_n).to(tl.int64)
        o_k = tl.arange(0, BK)
        o_v = i_v * BV + tl.arange(0, BV)
        mask_k = o_k < K
        mask_v = o_v < V
        mask_h = mask_k[:, None] & mask_v[None, :]
        p_h0 = h0_source + idx * stride_h0 + i_hv * K * V + o_v[None, :] * K + o_k[:, None]
        b_h = tl.load(p_h0, mask=mask_h, other=0.0).to(tl.float32)

        for step in range(0, clen):
            node = tl.load(path_ptr + i_n * N + step).to(tl.int64)
            sbase = row * N + node
            b_k = tl.load(kn_in + (sbase * H + i_h) * K + o_k, mask=mask_k, other=0.0).to(
                tl.float32
            )
            b_v = tl.load(v_in + (sbase * HV + i_hv) * V + o_v, mask=mask_v, other=0.0).to(
                tl.float32
            )
            b_g = tl.load(g_in + sbase * HV + i_hv).to(tl.float32)
            b_beta = tl.load(beta_in + sbase * HV + i_hv).to(tl.float32)
            b_h *= tl.exp(b_g)
            delta = (b_v - tl.sum(b_h * b_k[:, None], axis=0)) * b_beta
            b_h += b_k[:, None] * delta[None, :]

        tl.store(p_h0, b_h.to(h0_source.dtype.element_ty), mask=mask_h)

    _TREE_GDN_KERNELS = {
        "wy_verify": _gdn_tree_wy_sm120_kernel,
        "lazy_commit": _gdn_tree_lazy_commit_kernel,
    }
    return _TREE_GDN_KERNELS


def gdn_tree_wy_verify(
    *,
    a_log: Any,
    a: Any,
    dt_bias: Any,
    q: Any,
    k: Any,
    v: Any,
    b: Any,
    ssm_states: Any,
    cache_indices: Any,
    parents: Any,
    scratch_rows: Any,
    kn_buf: Any,
    v_buf: Any,
    g_buf: Any,
    beta_buf: Any,
    n_nodes: int,
    out: Any | None = None,
    scale: float | None = None,
    softplus_beta: float = 1.0,
    softplus_threshold: float = 20.0,
) -> Any:
    """Launch SM120-safe Tree-WY GDN verify kernel with `L2::evict_first` commit scratch."""
    import torch
    import triton

    kernels = _load_tree_gdn_kernels()
    total_toks, n_h, k_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    n_hv, v_dim = int(v.shape[1]), int(v.shape[2])
    bs = total_toks // int(n_nodes)
    q_scale = (float(k_dim) ** -0.5) if scale is None else float(scale)
    output = out if out is not None else torch.empty_like(v)
    np2 = max(16, triton.next_power_of_2(int(n_nodes)))
    bk = triton.next_power_of_2(k_dim)
    bv = min(SM120_WY_BV, triton.next_power_of_2(v_dim))

    kernels["wy_verify"][(triton.cdiv(v_dim, bv), bs, n_hv)](
        a_log,
        a,
        dt_bias,
        q,
        k,
        v,
        b,
        output,
        ssm_states,
        cache_indices,
        ssm_states.stride(0),
        parents,
        scratch_rows,
        kn_buf,
        v_buf,
        g_buf,
        beta_buf,
        q_scale,
        softplus_beta,
        softplus_threshold,
        q.stride(0),
        k.stride(0),
        v.stride(0),
        a.stride(0),
        b.stride(0),
        N=int(n_nodes),
        NP=np2,
        H=n_h,
        HV=n_hv,
        K=k_dim,
        V=v_dim,
        BK=bk,
        BV=bv,
        MAXD=max(1, int(n_nodes) - 1),
        num_warps=SM120_WY_WARPS,
    )
    return output


def gdn_tree_lazy_commit(
    *,
    ssm_states: Any,
    cache_indices: Any,
    scratch_rows: Any,
    accepted_paths: Any,
    commit_lengths: Any,
    kn_buf: Any,
    v_buf: Any,
    g_buf: Any,
    beta_buf: Any,
    n_nodes: int,
) -> None:
    """Replay only the accepted tree path from compact scratch into persistent `ssm_states`."""
    import triton

    kernels = _load_tree_gdn_kernels()
    bs = int(cache_indices.shape[0])
    n_h = int(kn_buf.shape[2])
    k_dim = int(kn_buf.shape[3])
    n_hv = int(v_buf.shape[2])
    v_dim = int(v_buf.shape[3])
    bk = triton.next_power_of_2(k_dim)
    bv = min(SM120_COMMIT_BV, triton.next_power_of_2(v_dim))

    kernels["lazy_commit"][(triton.cdiv(v_dim, bv), bs, n_hv)](
        ssm_states,
        cache_indices,
        ssm_states.stride(0),
        scratch_rows,
        accepted_paths,
        commit_lengths,
        kn_buf,
        v_buf,
        g_buf,
        beta_buf,
        N=int(n_nodes),
        H=n_h,
        HV=n_hv,
        K=k_dim,
        V=v_dim,
        BK=bk,
        BV=bv,
        num_warps=4,
    )
