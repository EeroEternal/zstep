# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""CPU unit tests for the Hygon DCU BW1000 (`gfx936` / DTK / HSW) backend."""

from __future__ import annotations

import json
from pathlib import Path
import re

import pytest

from zstep_worker.capabilities import (
    UnsupportedCombinationError,
    lookup_capability,
    run_startup_diagnostics,
)
from zstep_worker.dcu_config import (
    DcuRuntimeConfig,
    host_has_hygon_dcu,
    select_dcu_allreduce_route,
    should_use_dcu_skinny_gemv,
    validate_dcu_allreduce_grid,
)
from zstep_worker.env_config import WorkerRuntimeConfig
from zstep_worker.kernels_dcu.hip_runtime import (
    CSRC_DIR,
    HIP_SOURCES,
    compute_dcu_csrc_fingerprint,
)
from zstep_worker.models import resolve_step_runner_spec


def test_dcu_config_defaults_and_validation() -> None:
    cfg = DcuRuntimeConfig.from_env({})
    assert cfg.gfx_arch == "gfx936"
    assert cfg.ar_algo == "hsw_piecewise"
    assert cfg.ar_blocks == 16
    assert cfg.ar_threads == 256
    assert cfg.ar_oneshot_max_bytes == 65536
    assert cfg.ar_twoshot_max_bytes == 8388608
    assert cfg.skinny_gemv_max_m == 8
    assert cfg.fp8_dequant_mode == "lds_lut_dequant"
    assert cfg.enable_hip_graph is True

    with pytest.raises(ValueError, match="ZSTEP_DCU_GFX_ARCH"):
        DcuRuntimeConfig.from_env({"ZSTEP_DCU_GFX_ARCH": "sm_120"})

    with pytest.raises(ValueError, match="ZSTEP_DCU_AR_ALGO"):
        DcuRuntimeConfig.from_env({"ZSTEP_DCU_AR_ALGO": "invalid"})

    with pytest.raises(ValueError, match="dcu_ar_blocks"):
        validate_dcu_allreduce_grid(0, 256)

    with pytest.raises(ValueError, match="dcu_ar_threads"):
        validate_dcu_allreduce_grid(16, 192)

    with pytest.raises(ValueError, match="ZSTEP_DCU_AR_TWOSHOT_MAX_BYTES"):
        DcuRuntimeConfig.from_env(
            {
                "ZSTEP_DCU_AR_ONESHOT_MAX_BYTES": "131072",
                "ZSTEP_DCU_AR_TWOSHOT_MAX_BYTES": "65536",
            }
        )


def test_dcu_piecewise_allreduce_and_skinny_gemv_routes() -> None:
    cfg = DcuRuntimeConfig()
    # Silicon-verified 8x BW1000_H crossover: <= 64 KiB 1-shot, <= 8 MiB 2-shot, > 8 MiB RCCL.
    assert select_dcu_allreduce_route(10240, cfg, p2p_available=True) == "hsw_1shot"
    assert select_dcu_allreduce_route(65536, cfg, p2p_available=True) == "hsw_1shot"
    assert select_dcu_allreduce_route(163840, cfg, p2p_available=True) == "hsw_2shot"
    assert select_dcu_allreduce_route(5242880, cfg, p2p_available=True) == "hsw_2shot"
    assert select_dcu_allreduce_route(16777216, cfg, p2p_available=True) == "rccl"
    assert select_dcu_allreduce_route(10240, cfg, p2p_available=False) == "rccl"

    assert should_use_dcu_skinny_gemv(1, 5120, 5120, cfg) is True
    assert should_use_dcu_skinny_gemv(8, 5120, 5120, cfg) is True
    assert should_use_dcu_skinny_gemv(16, 5120, 5120, cfg) is False
    assert should_use_dcu_skinny_gemv(1, 5120, 5121, cfg) is False
    # Small BF16 shapes (< 32 MiB) stay on hipblasLt; tall-skinny lm_head uses skinny at M <= 2.
    assert should_use_dcu_skinny_gemv(1, 8224, 1024, cfg) is False
    assert should_use_dcu_skinny_gemv(8, 8224, 1024, cfg) is False
    assert should_use_dcu_skinny_gemv(1, 248320, 1024, cfg) is True
    assert should_use_dcu_skinny_gemv(2, 248320, 1024, cfg) is True
    assert should_use_dcu_skinny_gemv(8, 248320, 1024, cfg) is False
    assert should_use_dcu_skinny_gemv(1, 5120, 5120, cfg, is_quantized_weight=True) is True
    assert should_use_dcu_skinny_gemv(1, 5120, 5128, cfg, is_quantized_weight=True) is False


def test_host_has_hygon_dcu_sysfs_detection(tmp_path: Path) -> None:
    dev_dir = tmp_path / "bus" / "pci" / "devices" / "0000:05:00.0"
    dev_dir.mkdir(parents=True)
    (dev_dir / "vendor").write_text("0x1d94\n", encoding="utf-8")
    (dev_dir / "device").write_text("0x6320\n", encoding="utf-8")
    assert host_has_hygon_dcu(tmp_path) is True

    (dev_dir / "device").write_text("0x9999\n", encoding="utf-8")
    assert host_has_hygon_dcu(tmp_path) is False


def test_dcu_backend_resolution_and_capability_matrix(tmp_path: Path) -> None:
    for token in ("dcu", "bw1000", "hip"):
        rc = WorkerRuntimeConfig.from_env({"ZSTEP_BACKEND": token})
        assert rc.resolve_backend() == "dcu"
        assert rc.is_dcu_backend() is True
        assert rc.is_ascend_backend() is False
        assert rc.is_sail_backend() is False

    rc_auto = WorkerRuntimeConfig.from_env({"ZSTEP_BACKEND": "auto"})
    assert rc_auto.resolve_backend(hip_available=True) == "dcu"
    assert resolve_step_runner_spec("qwen3_5", rc_auto, hip_available=True) == (
        "dcu",
        "Qwen35DenseDcuStepRunner",
    )
    assert resolve_step_runner_spec("qwen4_moe", rc_auto, hip_available=True) == (
        "dcu",
        "Qwen4DcuStepRunner",
    )
    with pytest.raises(UnsupportedCombinationError):
        resolve_step_runner_spec("deepseek_v41", rc_auto, hip_available=True)

    cap_q35 = lookup_capability("dcu", "qwen3_5")
    assert cap_q35.runner_class == "Qwen35DenseDcuStepRunner"
    assert cap_q35.supported_precisions == ("bf16",)
    assert cap_q35.supports_apc is False
    assert cap_q35.supports_spec_methods == ("none",)

    cap_q4 = lookup_capability("dcu", "qwen4_moe")
    assert cap_q4.runner_class == "Qwen4DcuStepRunner"
    assert cap_q4.required_page_block_tokens == 16
    assert cap_q4.supported_precisions == ("bf16",)
    assert cap_q4.supports_apc is False
    assert cap_q4.supports_spec_methods == ("none",)

    model_dir = tmp_path / "qwen4"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen4_moe", "torch_dtype": "bfloat16"}),
        encoding="utf-8",
    )
    (model_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    diag = run_startup_diagnostics(
        model_dir=model_dir,
        backend="bw1000",
        world_size=8,
        pp_size=1,
        spec_method="none",
        page_block_tokens=16,
    )
    assert diag.ok, diag.format_report()
    assert diag.backend == "dcu"
    assert diag.runner_class == "Qwen4DcuStepRunner"

    diag_mtp = run_startup_diagnostics(
        model_dir=model_dir,
        backend="bw1000",
        world_size=8,
        pp_size=1,
        spec_method="mtp",
        page_block_tokens=16,
    )
    assert not diag_mtp.ok
    assert any("spec_method" in e for e in diag_mtp.errors)


def test_dcu_hip_csrc_exports_and_fingerprint() -> None:
    fp1 = compute_dcu_csrc_fingerprint("gfx936")
    fp2 = compute_dcu_csrc_fingerprint("gfx936")
    fp_other = compute_dcu_csrc_fingerprint("gfx938")
    assert len(fp1) == 12 and fp1 == fp2 and fp1 != fp_other

    combined = "\n".join((CSRC_DIR / name).read_text(encoding="utf-8") for name in HIP_SOURCES)
    expected_symbols = (
        "zstep_dcu_init_fp8_lut",
        "zstep_dcu_skinny_gemv_bf16",
        "zstep_dcu_skinny_gemv_fp8_b128",
        "zstep_dcu_skinny_gemv_mxfp4_b32",
        "zstep_dcu_dequant_fp8_b128_to_bf16",
        "zstep_dcu_rmsnorm_bf16",
        "zstep_dcu_swiglu_bf16",
        "zstep_dcu_rope_neox_bf16",
        "zstep_dcu_hsw_alloc_ipc_arena",
        "zstep_dcu_hsw_open_ipc_handle",
        "zstep_dcu_hsw_close_ipc_handle",
        "zstep_dcu_hsw_free_arena",
        "zstep_dcu_hsw_allreduce_1shot_bf16",
        "zstep_dcu_hsw_allreduce_2shot_bf16",
        "zstep_dcu_hsw_allreduce_rmsnorm_bf16",
        "zstep_dcu_hsw_top2_argmax_merge",
        "zstep_dcu_qwen35_conv1d_decode_bf16",
        "zstep_dcu_qwen35_conv1d_prefill_bf16",
        "zstep_dcu_qwen35_gdn_decode_fused_bf16",
        "zstep_dcu_qwen35_gdn_decode_splitv_bf16",
        "zstep_dcu_qwen35_gdn_prefill_reg_bf16",
        "zstep_dcu_qwen35_gdn_wy_prep_64_bf16",
        "zstep_dcu_qwen35_wy_inv64_and_mask_bf16",
        "zstep_dcu_qwen35_gated_rmsnorm_wy_bf16",
        "zstep_dcu_qwen35_apply_gate_transpose_bf16",
        "zstep_dcu_qwen35_attn_prologue_bf16",
        "zstep_dcu_qwen35_paged_gqa_decode_splitk_bf16",
        "zstep_dcu_qwen35_paged_gqa_gated_bf16",
        "zstep_dcu_top2_argmax_split_bf16",
        "zstep_dcu_top2_argmax_local_stats_bf16",
        "zstep_dcu_top2_argmax_bf16",
        "zstep_dcu_qwen4_widen_streams_4x_bf16",
        "zstep_dcu_qwen4_grouped_gemma_rmsnorm_bf16",
        "zstep_dcu_qwen4_hc_down_silu_split_bf16",
        "zstep_dcu_qwen4_hc_up_gate_mean_bf16",
        "zstep_dcu_qwen4_hc_combine_bf16",
        "zstep_dcu_qwen4_hc_combine_and_grouped_rmsnorm_bf16",
        "zstep_dcu_qwen4_ple_ngram_lookup_decode_bf16",
        "zstep_dcu_qwen4_ple_ngram_lookup_varlen_bf16",
        "zstep_dcu_qwen4_ple_signed_sqrt_gate_bf16",
        "zstep_dcu_qwen4_ple_dilated_conv1d_decode_bf16",
        "zstep_dcu_qwen4_ple_dilated_conv1d_varlen_bf16",
        "zstep_dcu_qwen4_qsa_prologue_bf16",
        "zstep_dcu_qwen4_qsa_idxk_decode_bf16",
        "zstep_dcu_qwen4_qsa_idxk_varlen_bf16",
        "zstep_dcu_qwen4_qsa_decode_sparse_bf16",
        "zstep_dcu_qwen4_router_topk8_shared_act_bf16",
        "zstep_dcu_qwen4_moe_decode_bf16",
        "zstep_dcu_qwen4_moe_tiled_bf16",
        "zstep_dcu_qwen4_moe_bmm_prep_bf16",
        "zstep_dcu_qwen4_moe_bmm_swiglu_bf16",
        "zstep_dcu_qwen4_moe_bmm_finish_bf16",
        "zstep_dcu_qwen4_moe_grouped_scatter_bf16",
        "zstep_dcu_qwen4_moe_grouped_combine_bf16",
        "zstep_dcu_qwen4_hc_mix_gemv_m1_bf16",
    )
    for sym in expected_symbols:
        assert re.search(rf"\b{re.escape(sym)}\s*\(", combined), f"Missing HIP symbol {sym}"
