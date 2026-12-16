# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT
from zstep_worker.models._qwen4_common import has_nvfp4_experts


def test_mixed_precision_expert_probe_is_layer_specific():
    prefix = "model.language_model.layers.1.mlp."
    index = {
        "mtp.layers.0.mlp.experts.0.gate_proj.weight_scale_2": "mtp",
        "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv": "fp8",
        prefix + "experts.0.gate_proj.weight_scale_2": "nvfp4",
    }
    assert has_nvfp4_experts(index, prefix)
    assert not has_nvfp4_experts(index, "model.language_model.layers.0.mlp.")
    assert not has_nvfp4_experts({}, prefix)
