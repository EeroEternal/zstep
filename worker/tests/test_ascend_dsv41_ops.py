# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""Unit tests and NPU parity tests for the Huawei Ascend 910C DeepSeek-V4.1 backend."""

from __future__ import annotations

import pytest

from zstep_worker.ascend_config import AscendRuntimeConfig
from zstep_worker.capabilities import lookup_capability, run_startup_diagnostics
from zstep_worker.env_config import WorkerRuntimeConfig
from zstep_worker.models import resolve_step_runner_spec


def test_ascend_runtime_config_defaults_and_overrides() -> None:
    cfg = AscendRuntimeConfig.from_env({})
    assert cfg.enable_npugraph is True
    assert cfg.hccl_op_expansion_mode == "AIV"
    assert cfg.sparse_attn_backend == "auto"
    assert cfg.moe_backend == "auto"
    assert cfg.use_nz_weights is True
    assert cfg.enable_ascendc_ops is True
    assert cfg.enable_dp_attn is True
    assert cfg.ep_size == 1
    assert cfg.allow_synthetic_weights is False

    custom = AscendRuntimeConfig.from_env(
        {
            "ZSTEP_ASCEND_ENABLE_NPUGRAPH": "0",
            "ZSTEP_ASCEND_HCCL_OP_EXPANSION_MODE": "ai_cpu",
            "ZSTEP_ASCEND_SPARSE_ATTN_BACKEND": "ascendc",
            "ZSTEP_ASCEND_MOE_BACKEND": "grouped_matmul",
            "ZSTEP_ASCEND_USE_NZ_WEIGHTS": "false",
            "ZSTEP_ASCEND_ENABLE_ASCENDC_OPS": "0",
            "ZSTEP_ASCEND_DP_ATTN": "0",
            "ZSTEP_ASCEND_EP_SIZE": "8",
            "ZSTEP_ASCEND_ALLOW_SYNTHETIC_WEIGHTS": "1",
        }
    )
    assert custom.enable_npugraph is False
    assert custom.hccl_op_expansion_mode == "AI_CPU"
    assert custom.sparse_attn_backend == "ascendc"
    assert custom.moe_backend == "grouped_matmul"
    assert custom.use_nz_weights is False
    assert custom.enable_ascendc_ops is False
    assert custom.enable_dp_attn is False
    assert custom.ep_size == 8
    assert custom.allow_synthetic_weights is True


def test_ascend_dspark_draft_bucket_eager_fallback_above_max_graph() -> None:
    """Regression: num_seqs > max(draft_buckets) must return 0 (eager fallback), never raise."""
    from zstep_worker.ascend_config import select_dspark_draft_bucket

    buckets = [1, 2, 4, 8, 16, 32, 64]
    assert select_dspark_draft_bucket(1, buckets) == 1
    assert select_dspark_draft_bucket(64, buckets) == 64
    assert select_dspark_draft_bucket(65, buckets) == 0
    assert select_dspark_draft_bucket(128, buckets) == 0
    assert select_dspark_draft_bucket(0, buckets) == 0
    assert select_dspark_draft_bucket(4, []) == 0


def test_ascend_backend_resolution_and_capability_matrix() -> None:
    cfg_ascend = WorkerRuntimeConfig.from_env({"ZSTEP_BACKEND": "ascend"})
    assert cfg_ascend.is_ascend_backend() is True
    assert cfg_ascend.is_sail_backend() is False
    assert cfg_ascend.resolve_backend() == "ascend"

    cfg_npu = WorkerRuntimeConfig.from_env({"ZSTEP_BACKEND": "npu"})
    assert cfg_npu.resolve_backend() == "ascend"

    cfg_auto = WorkerRuntimeConfig.from_env({"ZSTEP_BACKEND": "auto"})
    assert cfg_auto.resolve_backend(npu_available=True) == "ascend"
    assert cfg_auto.resolve_backend((12, 0), npu_available=False) == "sm120"

    cap = lookup_capability("ascend", "deepseek_v41")
    assert cap.runner_class == "DeepSeekV41AscendStepRunner"
    assert cap.requires_vllm is False
    assert 8 in cap.supported_world_sizes
    assert 16 in cap.supported_world_sizes

    assert resolve_step_runner_spec("deepseek_v41", cfg_ascend) == (
        "ascend",
        "DeepSeekV41AscendStepRunner",
    )

    diag = run_startup_diagnostics(
        model_type="deepseek_v41",
        backend="ascend",
        world_size=8,
        pp_size=1,
        page_block_tokens=128,
    )
    assert diag.ok, diag.format_report()
    assert diag.runner_class == "DeepSeekV41AscendStepRunner"


def _has_npu() -> bool:
    try:
        import torch
        import torch_npu  # noqa: F401

        return bool(torch.npu.is_available())
    except Exception:
        return False


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU not available")
def test_ascend_sparse_mla_and_mhc_parity_on_npu() -> None:
    import torch
    import torch_npu  # noqa: F401

    from zstep_worker.kernels_ascend import dsv41_ascend_ops as ops

    device = torch.device("npu:0")
    torch.npu.set_device(device)
    torch.manual_seed(42)

    # 1. Sparse MLA parity (K=640 with -1 masks + attn_sink)
    rows, hq, dim, max_topk = 4, 8, 512, 640
    total_slots = 2048
    q = torch.randn((rows, hq, dim), dtype=torch.bfloat16, device=device) * 0.2
    kv_arena = torch.randn((total_slots, 1, dim), dtype=torch.bfloat16, device=device) * 0.2
    attn_sink = torch.randn((hq,), dtype=torch.float32, device=device) * 0.5
    topk_idxs = torch.randint(0, total_slots, (rows, max_topk), dtype=torch.int32, device=device)
    topk_idxs[:, 500:] = -1
    sm_scale = float(dim**-0.5)

    out_ref = torch.empty_like(q)
    ops._sparse_mla_eager_npu(q, kv_arena, attn_sink, topk_idxs, out=out_ref, sm_scale=sm_scale)

    ext = ops.get_ascend_ops_extension()
    if ext is not None:
        out_fwd = torch.empty_like(q)
        ext.sparse_mla_fwd(q, kv_arena.view(-1, dim), attn_sink, topk_idxs, out_fwd, sm_scale)

        part_o = torch.zeros((48, 8, dim), dtype=torch.float32, device=device)
        part_m = torch.zeros((48, 8), dtype=torch.float32, device=device)
        part_l = torch.zeros((48, 8), dtype=torch.float32, device=device)
        out_splitk = torch.empty_like(q)
        ext.sparse_mla_splitk(
            q, kv_arena.view(-1, dim), attn_sink, topk_idxs, part_o, part_m, part_l, out_splitk, 10, sm_scale
        )
        torch.npu.synchronize()

        cos_fwd = torch.nn.functional.cosine_similarity(
            out_fwd.float().reshape(-1), out_ref.float().reshape(-1), dim=0
        ).item()
        cos_sk = torch.nn.functional.cosine_similarity(
            out_splitk.float().reshape(-1), out_ref.float().reshape(-1), dim=0
        ).item()
        assert cos_fwd > 0.9999, f"sparse_mla_fwd cos_sim={cos_fwd}"
        assert cos_sk > 0.9999, f"sparse_mla_splitk cos_sim={cos_sk}"
        assert (out_fwd.float() - out_ref.float()).abs().max().item() < 2e-2
        assert (out_splitk.float() - out_ref.float()).abs().max().item() < 2e-2

        # 2. Fused mHC post-add parity
        sub_out = torch.randn((rows, 5120), dtype=torch.bfloat16, device=device)
        h_in = torch.randn((rows, 4, 5120), dtype=torch.bfloat16, device=device)
        post_mix = torch.rand((rows, 4), dtype=torch.float32, device=device)
        comb_mix = torch.softmax(torch.randn((rows, 4, 4), dtype=torch.float32, device=device), dim=-1)
        h_ref = torch.empty_like(h_in)
        h_ac = torch.empty_like(h_in)
        ops.mhc_post(sub_out, h_in, post_mix, comb_mix, out=h_ref, use_ascendc=False)
        ops.mhc_post(sub_out, h_in, post_mix, comb_mix, out=h_ac, use_ascendc=True)
        torch.npu.synchronize()
        assert (h_ac.float() - h_ref.float()).abs().max().item() < 2e-2

        # 3. Engram V2 lookup + dequant + gated residual smoke & parity
        token_ids = torch.tensor([5, 12, 3, 9], dtype=torch.int32, device=device)
        prev_window = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int32, device=device)
        row_seq_ids = torch.tensor([0, 0, 1, 1], dtype=torch.int64, device=device)
        row_rel_pos = torch.tensor([0, 1, 0, 1], dtype=torch.int64, device=device)
        token_map = torch.arange(32, dtype=torch.int64, device=device)
        multipliers = torch.tensor([13, 29, 47, 71], dtype=torch.int64, device=device)
        primes = torch.full((24,), 17, dtype=torch.int64, device=device)
        offsets = torch.arange(24, dtype=torch.int64, device=device) * 17
        weight_fp8 = torch.full((512, 256), 0x38, dtype=torch.uint8, device=device)  # E4M3 1.0
        scale_u8 = torch.full((512, 8), 127, dtype=torch.uint8, device=device)  # UE8M0 1.0
        eng_out = torch.empty((4, 6144), dtype=torch.bfloat16, device=device)
        ops.engram_lookup_dequant_npu(
            token_ids,
            prev_window,
            row_seq_ids,
            row_rel_pos,
            token_map,
            multipliers,
            primes,
            offsets,
            weight_fp8,
            scale_u8,
            vocab_start_idx=0,
            vocab_end_idx=512,
            pad_compressed_id=0,
            out=eng_out,
        )
        torch.npu.synchronize()
        assert torch.allclose(eng_out.float(), torch.ones_like(eng_out, dtype=torch.float32))

        h_eng = torch.randn((4, 4, 64), dtype=torch.bfloat16, device=device)
        kv_proj = torch.randn((4, 5 * 64), dtype=torch.bfloat16, device=device)
        qk_prod = torch.ones((4, 64), dtype=torch.float32, device=device)
        ops.engram_gated_residual_npu(h_eng, kv_proj, qk_prod)
        torch.npu.synchronize()
        assert torch.isfinite(h_eng).all().item()

        # 4. MoE grouped_matmul + npu_moe_init_routing_v2 + npu_moe_token_unpermute parity
        x_m = torch.randn((8, 256), dtype=torch.bfloat16, device=device) * 0.2
        gw = torch.randn((16, 256), dtype=torch.float32, device=device) * 0.1
        gb = torch.zeros((16,), dtype=torch.float32, device=device)
        sw13 = torch.randn((128, 256), dtype=torch.bfloat16, device=device) * 0.1
        sw2 = torch.randn((256, 64), dtype=torch.bfloat16, device=device) * 0.1
        ew13 = torch.randn((16, 128, 256), dtype=torch.bfloat16, device=device) * 0.1
        ew2 = torch.randn((16, 256, 64), dtype=torch.bfloat16, device=device) * 0.1
        out_gm = torch.empty_like(x_m)
        out_bmm = torch.empty_like(x_m)
        ops.dsv41_moe_forward(
            x_m,
            gate_weight_f32=gw,
            gate_bias_f32=gb,
            shared_w13_bf16=sw13,
            shared_w2_bf16=sw2,
            experts_w13_bf16=ew13,
            experts_w2_bf16=ew2,
            top_k=4,
            route_scale=1.5,
            out=out_gm,
            moe_backend="grouped_matmul",
        )
        ops.dsv41_moe_forward(
            x_m,
            gate_weight_f32=gw,
            gate_bias_f32=gb,
            shared_w13_bf16=sw13,
            shared_w2_bf16=sw2,
            experts_w13_bf16=ew13,
            experts_w2_bf16=ew2,
            top_k=4,
            route_scale=1.5,
            out=out_bmm,
            moe_backend="eager",
        )
        torch.npu.synchronize()
        assert (out_gm.float() - out_bmm.float()).abs().max().item() < 5e-2

        # 5. W8A16 npu_grouped_matmul EP=2 parity (ep_rank=0 and ep_rank=1, rows > 1)
        e_loc = 8
        e_tot = 16
        w13_p = torch.randint(0, 256, (e_loc, 128, 128), dtype=torch.uint8, device=device)
        w13_s = torch.randint(120, 128, (e_loc, 128, 8), dtype=torch.uint8, device=device)
        w2_p = torch.randint(0, 256, (e_loc, 256, 32), dtype=torch.uint8, device=device)
        w2_s = torch.randint(120, 128, (e_loc, 256, 2), dtype=torch.uint8, device=device)

        def _to_w8(p_u8: torch.Tensor, s_u8: torch.Tensor):
            d_f = ops.dequant_mxfp4_to_bf16(p_u8, s_u8).float()
            sc = d_f.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
            q = torch.round(d_f / sc).clamp(-127.0, 127.0).to(torch.int8)
            return (
                q.transpose(1, 2).contiguous(),
                sc.squeeze(-1).to(torch.bfloat16),
                torch.zeros((p_u8.shape[0], p_u8.shape[1]), dtype=torch.bfloat16, device=device),
            )

        w13_i8, w13_sc, w13_off = _to_w8(w13_p, w13_s)
        w2_i8, w2_sc, w2_off = _to_w8(w2_p, w2_s)
        for ep_r in (0, 1):
            lo, hi = ep_r * e_loc, (ep_r + 1) * e_loc
            y_ref = torch.empty_like(x_m)
            y_w8 = torch.empty_like(x_m)
            ops.dsv41_moe_forward(
                x_m,
                gate_weight_f32=gw[:e_tot],
                gate_bias_f32=gb[:e_tot],
                shared_w13_bf16=sw13,
                shared_w2_bf16=sw2,
                experts_w13_bf16=None,
                experts_w2_bf16=None,
                experts_w13_packed=w13_p,
                experts_w13_scale=w13_s,
                experts_w2_packed=w2_p,
                experts_w2_scale=w2_s,
                top_k=4,
                route_scale=1.5,
                out=y_ref,
                expert_start_id=lo,
                expert_end_id=hi,
                run_shared=False,
            )
            ops.dsv41_moe_forward(
                x_m,
                gate_weight_f32=gw[:e_tot],
                gate_bias_f32=gb[:e_tot],
                shared_w13_bf16=sw13,
                shared_w2_bf16=sw2,
                experts_w13_bf16=None,
                experts_w2_bf16=None,
                experts_w13_i8=w13_i8,
                experts_w13_i8_scale=w13_sc,
                experts_w13_i8_offset=w13_off,
                experts_w2_i8=w2_i8,
                experts_w2_i8_scale=w2_sc,
                experts_w2_i8_offset=w2_off,
                top_k=4,
                route_scale=1.5,
                out=y_w8,
                expert_start_id=lo,
                expert_end_id=hi,
                run_shared=False,
            )
            torch.npu.synchronize()
            assert torch.isfinite(y_w8).all().item()
            cos = torch.nn.functional.cosine_similarity(
                y_ref.float().flatten(), y_w8.float().flatten(), dim=0
            ).item()
            assert cos > 0.995, f"W8A16 EP={ep_r} parity cos={cos:.6f}"

        # 6. Multi-row Ascend C RoPE determinism regression (rows * H > 48 AIV cores)
        q_orig = torch.randn((15, 8, 512), dtype=torch.bfloat16, device=device)
        cs_r = torch.randn((64, 64), dtype=torch.float32, device=device)
        pos_r = torch.arange(15, dtype=torch.int32, device=device)
        q0 = q_orig.clone()
        ops.apply_rope_inplace(q0, cs_r, pos_r, rope_dim=64, inverse=False)
        for _ in range(5):
            q1 = q_orig.clone()
            ops.apply_rope_inplace(q1, cs_r, pos_r, rope_dim=64, inverse=False)
            torch.npu.synchronize()
            assert torch.equal(q0, q1)
