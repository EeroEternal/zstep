# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""Unit tests for Issue #106 P0-A: support matrix, startup diagnostics, and vLLM compat."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from zstep_worker.capabilities import (
    CAPABILITY_MATRIX,
    UnsupportedCombinationError,
    _main as capabilities_main,
    inspect_model_config,
    lookup_capability,
    run_startup_diagnostics,
)
from zstep_worker.env_config import WorkerRuntimeConfig
from zstep_worker.models import SUPPORTED_MODEL_BACKENDS, resolve_step_runner_spec
from zstep_worker.vllm_compat import (
    TESTED_VLLM_VERSION,
    VLLM_DEPENDENCY_INVENTORY,
    VllmCompatError,
    probe_vllm_runtime,
    require_vllm_symbol,
)


def test_supported_model_backends_matches_capability_matrix() -> None:
    expected = {
        (cap.backend, mt): cap.runner_class
        for cap in CAPABILITY_MATRIX
        for mt in cap.model_types
    }
    assert SUPPORTED_MODEL_BACKENDS == expected
    assert lookup_capability("sm120", "deepseek_v41").requires_vllm is True
    assert lookup_capability("sm120", "qwen35_moe").requires_vllm is False
    assert lookup_capability("sail", "deepseek_v41").requires_vllm is False
    assert lookup_capability("sail", "qwen4_exp").requires_vllm is False


def test_resolve_step_runner_explicitly_rejects_unverified_model_types() -> None:
    sm120_cfg = WorkerRuntimeConfig.from_env({"ZSTEP_BACKEND": "sm120"})
    sail_cfg = WorkerRuntimeConfig.from_env({"ZSTEP_BACKEND": "sail"})

    # Previously sm120 silently fell back to Qwen35MoeStepRunner for unknown models.
    with pytest.raises(UnsupportedCombinationError, match="unsupported"):
        resolve_step_runner_spec("llama", sm120_cfg)
    with pytest.raises(UnsupportedCombinationError, match="unsupported"):
        resolve_step_runner_spec("qwen4_exp", sm120_cfg)
    with pytest.raises(UnsupportedCombinationError, match="unsupported"):
        resolve_step_runner_spec("qwen35_moe", sail_cfg)


def test_startup_diagnostics_validates_config_topology_and_vllm_requirement(
    tmp_path: Path,
) -> None:
    # 1. Standalone vLLM-free runner passes preflight cleanly even without vllm installed.
    qwen_dir = tmp_path / "qwen35"
    qwen_dir.mkdir()
    (qwen_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_5_moe_text",
                "torch_dtype": "bfloat16",
                "num_hidden_layers": 40,
                "vocab_size": 152064,
            }
        ),
        encoding="utf-8",
    )
    (qwen_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

    meta = inspect_model_config(qwen_dir)
    assert meta["model_type"] == "qwen3_5_moe_text"
    assert meta["precision"] == "bf16"
    assert meta["has_tokenizer_json"] is True

    diag_ok = run_startup_diagnostics(
        model_dir=qwen_dir,
        backend="sm120",
        world_size=8,
        pp_size=1,
        spec_method="mtp",
        device_capability=(12, 0),
        num_kv_pages=2048,
        max_pages_per_seq=256,
        page_block_tokens=64,
    )
    assert diag_ok.ok, diag_ok.format_report()
    assert diag_ok.runner_class == "Qwen35MoeStepRunner"
    assert "status=PASS" in diag_ok.format_report()
    assert "max_ctx=16384" in diag_ok.format_report()

    # 2. Unsupported PP=2 on Qwen3.5 SM120 is explicitly rejected.
    diag_bad_pp = run_startup_diagnostics(
        model_dir=qwen_dir,
        backend="sm120",
        world_size=8,
        pp_size=2,
        spec_method="none",
    )
    assert not diag_bad_pp.ok
    assert any("pp_size=2" in err for err in diag_bad_pp.errors)

    # 3. Unsupported spec_method on Qwen3.5 SM120 is explicitly rejected.
    diag_bad_spec = run_startup_diagnostics(
        model_dir=qwen_dir,
        backend="sm120",
        world_size=8,
        pp_size=1,
        spec_method="dspark",
    )
    assert not diag_bad_spec.ok
    assert any("spec_method='dspark'" in err for err in diag_bad_spec.errors)

    # 4. DeepSeek-V4.1 SM120 requires vllm==0.31.0; when absent in CPU CI, preflight fails clearly.
    dsv_diag = run_startup_diagnostics(
        model_type="deepseek_v41",
        backend="sm120",
        world_size=8,
        pp_size=2,
        spec_method="dspark",
    )
    probe = probe_vllm_runtime()
    if not probe.installed:
        assert not dsv_diag.ok
        assert any(f"vllm=={TESTED_VLLM_VERSION}" in err for err in dsv_diag.errors)

    # 5. CLI entrypoint returns 0 on valid standalone config and 1 on invalid combination.
    assert (
        capabilities_main(
            [
                "--model-dir",
                str(qwen_dir),
                "--backend",
                "sm120",
                "--world-size",
                "8",
                "--json",
            ]
        )
        == 0
    )
    assert (
        capabilities_main(
            [
                "--model-type",
                "unsupported_arch",
                "--backend",
                "sm120",
            ]
        )
        == 1
    )


def test_vllm_compat_inventory_and_missing_symbol_error() -> None:
    assert len(VLLM_DEPENDENCY_INVENTORY) >= 5
    with pytest.raises(VllmCompatError, match="vllm"):
        require_vllm_symbol("vllm._nonexistent_module_for_test", "MissingSymbol")
