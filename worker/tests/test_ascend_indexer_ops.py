# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""NPU parity and NPUGraph tests for Ascend 910C pure-AIV sparse indexer kernels."""

from __future__ import annotations

import importlib

import pytest


def _has_npu() -> bool:
    try:
        import torch

        importlib.import_module("torch_npu")
        return bool(torch.npu.is_available())
    except Exception:
        return False


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU not available")
def test_ascend_indexer_relu_wsum_parity_on_npu() -> None:
    """Verify fused pure-AIV dsv41_indexer_relu_wsum_bf16 matches FP32 reference + NPUGraph."""
    import torch

    from zstep_worker.kernels_ascend import dsv41_ascend_ops as ops

    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    ext = ops.get_ascend_ops_extension()
    assert ext is not None and ext.has_indexer_relu_wsum()

    torch.manual_seed(20261208)
    scale = 128.0**-0.5
    for rows, h_loc, n_c in ((1, 4, 1873), (16, 8, 3746), (64, 4, 4096), (256, 8, 1873)):
        raw = (torch.randn((rows, h_loc, n_c), dtype=torch.float32, device=dev) * 2.0).to(
            torch.bfloat16
        )
        w = (torch.randn((rows, h_loc), dtype=torch.float32, device=dev) * 0.5).to(torch.bfloat16)
        out = torch.empty((rows, n_c), dtype=torch.float32, device=dev)
        ext.indexer_relu_wsum_bf16(raw, w, out, weight_scale=scale)
        ref = (raw.float().relu_() * (w.float() * scale).unsqueeze(-1)).sum(dim=1)
        torch.npu.synchronize(dev)
        err = (out - ref).abs().max().item()
        assert err < 1e-4, f"indexer_relu_wsum {(rows, h_loc, n_c)} err={err}"

    # NPUGraph capture/replay parity
    raw_g = (torch.randn((16, 4, 1873), dtype=torch.float32, device=dev) * 2.0).to(torch.bfloat16)
    w_g = (torch.randn((16, 4), dtype=torch.float32, device=dev) * 0.5).to(torch.bfloat16)
    out_eager = torch.empty((16, 1873), dtype=torch.float32, device=dev)
    out_graph = torch.empty_like(out_eager)
    ext.indexer_relu_wsum_bf16(raw_g, w_g, out_eager, weight_scale=scale)
    torch.npu.synchronize(dev)
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        ext.indexer_relu_wsum_bf16(raw_g, w_g, out_graph, weight_scale=scale)
    out_graph.zero_()
    g.replay()
    torch.npu.synchronize(dev)
    assert torch.equal(out_graph, out_eager)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU not available")
def test_ascend_indexer_topk_slots_parity_on_npu() -> None:
    """Verify fused pure-AIV dsv41_indexer_topk_slots_f32 across short, dense, streaming, ties."""
    import torch

    from zstep_worker.kernels_ascend import dsv41_ascend_ops as ops

    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    ext = ops.get_ascend_ops_extension()
    assert ext is not None and ext.has_indexer_topk_slots()

    torch.manual_seed(20261209)
    lat_pp = 64
    arena_base = 1000
    k_top = 512
    num_seqs = 8
    bt_width = 512
    mla_bt = torch.arange(1, 1 + num_seqs * bt_width, dtype=torch.int32, device=dev).view(
        num_seqs, bt_width
    )
    mla_bt_with_holes = mla_bt.clone()
    # Mark a few pages invalid (0) to verify phys_p <= 0 -> -1 handling on deterministic cases
    mla_bt_with_holes[:, 3] = 0

    def _ref_slots(
        scores: torch.Tensor | None,
        cand_mask: torch.Tensor | None,
        comp_lens: torch.Tensor,
        seq_ids: torch.Tensor,
        n_c: int,
        bt_tensor: torch.Tensor,
    ) -> torch.Tensor:
        rows = int(comp_lens.shape[0])
        out = torch.full((rows, k_top), -1, dtype=torch.int32)
        sc_cpu = None if scores is None else scores.cpu()
        mk_cpu = None if cand_mask is None else cand_mask.cpu()
        cl_cpu = comp_lens.cpu().tolist()
        sid_cpu = seq_ids.cpu().tolist()
        bt_cpu = bt_tensor.cpu()
        for r in range(rows):
            vl = max(0, min(int(cl_cpu[r]), n_c))
            if vl == 0:
                continue
            sid = int(sid_cpu[r])
            if sc_cpu is None:
                idxs = list(range(min(vl, k_top)))
                for pos_i, c in enumerate(idxs):
                    p = int(bt_cpu[sid, c // lat_pp]) if (c // lat_pp) < bt_width else 0
                    out[r, pos_i] = (arena_base + p * lat_pp + (c % lat_pp)) if p > 0 else -1
                continue
            row_sc = sc_cpu[r, :vl].clone()
            if mk_cpu is not None:
                row_sc = torch.where(mk_cpu[r, :vl].bool(), row_sc, torch.tensor(-1.0e20))
            k_eff = min(k_top, vl)
            vals, inds = torch.topk(row_sc, k_eff, largest=True, sorted=True)
            # Match PyTorch ascending index order and > -1e19 filter
            order = torch.argsort(inds)
            inds_s = inds[order].tolist()
            vals_s = vals[order].tolist()
            for pos_i, (c, v) in enumerate(zip(inds_s, vals_s, strict=True)):
                if v <= -1.0e19:
                    out[r, pos_i] = -1
                else:
                    p = int(bt_cpu[sid, c // lat_pp]) if (c // lat_pp) < bt_width else 0
                    out[r, pos_i] = (arena_base + p * lat_pp + (c % lat_pp)) if p > 0 else -1
        return out

    # 1. Short-context fast path (scores=None)
    comp_short = torch.tensor([0, 1, 17, 64, 255, 300], dtype=torch.int32, device=dev)
    seq_short = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.int32, device=dev)
    out_buf = torch.full((6, 640), 777, dtype=torch.int32, device=dev)
    ext.indexer_topk_slots_f32(
        None,
        None,
        comp_short,
        seq_short,
        mla_bt_with_holes,
        out_buf,
        n_c=300,
        lat_pp=lat_pp,
        mla_arena_base=arena_base,
        out_col_off=128,
        topk=k_top,
    )
    torch.npu.synchronize(dev)
    assert (out_buf[:, :128] == 777).all()
    assert torch.equal(
        out_buf[:, 128:].cpu(),
        _ref_slots(None, None, comp_short, seq_short, 300, mla_bt_with_holes),
    )

    # 2. Dense (1873, 3746, 12288) & Streaming (16384, 20000, 32768) + ties + cand_mask
    for n_c, mode in (
        (1873, "causal_mixed"),
        (3746, "dense_normal"),
        (12288, "dense_max_ties"),
        (16384, "stream_normal"),
        (20000, "stream_ties"),
        (20000, "stream_cand_mask"),
        (32768, "stream_32k"),
    ):
        rows = 10
        seq_ids = (torch.arange(rows, dtype=torch.int32, device=dev) % num_seqs).contiguous()
        bt_use = mla_bt if ("ties" in mode or mode == "stream_cand_mask") else mla_bt_with_holes
        if mode == "causal_mixed":
            comp_lens = torch.tensor(
                [0, 1, 17, 511, 512, 513, 800, 1200, 1872, 1873], dtype=torch.int32, device=dev
            )
            scores = torch.randn((rows, n_c), dtype=torch.float32, device=dev)
            cand_mask = None
        elif "ties" in mode:
            comp_lens = torch.full((rows,), n_c, dtype=torch.int32, device=dev)
            # Only 6 discrete float values -> massive ties at exact threshold tau!
            scores = torch.randint(-2, 4, (rows, n_c), device=dev).to(torch.float32)
            scores[0].zero_()
            cand_mask = None
        elif mode == "stream_cand_mask":
            comp_lens = torch.full((rows,), n_c, dtype=torch.int32, device=dev)
            scores = torch.randn((rows, n_c), dtype=torch.float32, device=dev)
            cand_mask = torch.rand((rows, n_c), device=dev) < 0.08
            cand_mask[0].zero_()
            cand_mask[1, :200] = True
            cand_mask[1, 200:] = False
        else:
            comp_lens = torch.full((rows,), n_c, dtype=torch.int32, device=dev)
            scores = torch.randn((rows, n_c), dtype=torch.float32, device=dev)
            cand_mask = None

        out_got = torch.full((rows, 640), 999, dtype=torch.int32, device=dev)
        ext.indexer_topk_slots_f32(
            scores,
            cand_mask,
            comp_lens,
            seq_ids,
            bt_use,
            out_got,
            n_c=n_c,
            lat_pp=lat_pp,
            mla_arena_base=arena_base,
            out_col_off=128,
            topk=k_top,
        )
        torch.npu.synchronize(dev)
        assert (out_got[:, :128] == 999).all()
        got_slots = out_got[:, 128:].cpu()
        ref_slots = _ref_slots(scores, cand_mask, comp_lens, seq_ids, n_c, bt_use)

        # Verify exact match on non-tied cases, and exact score-multiset + ascending order on ties
        sc_cpu = scores.cpu()
        mk_cpu = None if cand_mask is None else cand_mask.cpu()
        for r in range(rows):
            g_row = got_slots[r]
            r_row = ref_slots[r]
            if "ties" not in mode and mode != "stream_cand_mask":
                assert torch.equal(g_row, r_row), f"mismatch n_c={n_c} mode={mode} row={r}"
            else:
                # Valid entries must appear in strictly ascending slot-index order (ignoring -1s)
                # and achieve identical sorted top-k score sum & valid count as reference!
                g_valid = g_row[g_row >= 0].tolist()
                r_valid = r_row[r_row >= 0].tolist()
                assert len(g_valid) == len(r_valid), (
                    f"valid count mismatch n_c={n_c} mode={mode} row={r}: "
                    f"{len(g_valid)} vs {len(r_valid)}"
                )
                # Map valid slots back to compressed indices to check exact score multiset
                if len(g_valid) > 0:
                    sid = int(seq_ids[r].item())
                    p_to_col = {
                        int(mla_bt[sid, col].item()): col
                        for col in range(bt_width)
                        if int(mla_bt[sid, col].item()) > 0
                    }
                    g_cols = [
                        p_to_col[(s - arena_base) // lat_pp] * lat_pp + ((s - arena_base) % lat_pp)
                        for s in g_valid
                    ]
                    r_cols = [
                        p_to_col[(s - arena_base) // lat_pp] * lat_pp + ((s - arena_base) % lat_pp)
                        for s in r_valid
                    ]
                    assert g_cols == sorted(g_cols), f"non-ascending cols row={r}"
                    row_sc = sc_cpu[r]
                    if mk_cpu is not None:
                        row_sc = torch.where(mk_cpu[r].bool(), row_sc, torch.tensor(-1.0e20))
                    g_sc = sorted(float(row_sc[c].item()) for c in g_cols)
                    r_sc = sorted(float(row_sc[c].item()) for c in r_cols)
                    assert g_sc == r_sc, f"score multiset mismatch n_c={n_c} mode={mode} row={r}"

    # 3. Verify cr=1 (lat_pp=128) word-level page-lookup path across dense & streaming
    lat_pp_128 = 128
    for n_c_128 in (3746, 16384):
        rows_128 = 8
        sc_128 = torch.randn((rows_128, n_c_128), dtype=torch.float32, device=dev)
        cl_128 = torch.linspace(1, n_c_128, rows_128, device=dev).to(torch.int32)
        sid_128 = (torch.arange(rows_128, dtype=torch.int32, device=dev) % num_seqs).contiguous()
        out_128 = torch.full((rows_128, 640), 888, dtype=torch.int32, device=dev)
        ext.indexer_topk_slots_f32(
            sc_128,
            None,
            cl_128,
            sid_128,
            mla_bt_with_holes,
            out_128,
            n_c=n_c_128,
            lat_pp=lat_pp_128,
            mla_arena_base=arena_base,
            out_col_off=128,
            topk=k_top,
        )
        torch.npu.synchronize(dev)
        assert (out_128[:, :128] == 888).all()
        bt_cpu = mla_bt_with_holes.cpu()
        sc_cpu = sc_128.cpu()
        cl_cpu = cl_128.cpu().tolist()
        sid_cpu = sid_128.cpu().tolist()
        ref_128 = torch.full((rows_128, k_top), -1, dtype=torch.int32)
        for r in range(rows_128):
            vl = max(0, min(int(cl_cpu[r]), n_c_128))
            if vl == 0:
                continue
            sid = int(sid_cpu[r])
            vals, inds = torch.topk(sc_cpu[r, :vl], min(k_top, vl), largest=True, sorted=True)
            order = torch.argsort(inds)
            for pos_i, c in enumerate(inds[order].tolist()):
                p = int(bt_cpu[sid, c // lat_pp_128])
                ref_128[r, pos_i] = (
                    (arena_base + p * lat_pp_128 + (c % lat_pp_128)) if p > 0 else -1
                )
        assert torch.equal(out_128[:, 128:].cpu(), ref_128), f"lat_pp=128 mismatch n_c={n_c_128}"

    # 4. NPUGraph capture/replay bit-exactness
    sc_g = torch.randn((16, 3746), dtype=torch.float32, device=dev)
    cl_g = torch.full((16,), 3746, dtype=torch.int32, device=dev)
    sid_g = (torch.arange(16, dtype=torch.int32, device=dev) % num_seqs).contiguous()
    out_eager = torch.zeros((16, 640), dtype=torch.int32, device=dev)
    out_graph = torch.zeros((16, 640), dtype=torch.int32, device=dev)
    ext.indexer_topk_slots_f32(
        sc_g,
        None,
        cl_g,
        sid_g,
        mla_bt,
        out_eager,
        n_c=3746,
        lat_pp=lat_pp,
        mla_arena_base=arena_base,
        out_col_off=128,
        topk=k_top,
    )
    torch.npu.synchronize(dev)
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        ext.indexer_topk_slots_f32(
            sc_g,
            None,
            cl_g,
            sid_g,
            mla_bt,
            out_graph,
            n_c=3746,
            lat_pp=lat_pp,
            mla_arena_base=arena_base,
            out_col_off=128,
            topk=k_top,
        )
    out_graph.zero_()
    g.replay()
    torch.npu.synchronize(dev)
    assert torch.equal(out_graph, out_eager)
