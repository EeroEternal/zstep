# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""CPU-only unit tests for multimodal manifest decoding, mRoPE planning, and config parsing."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import struct

import numpy as np
import pytest

from zstep_worker.multimodal import (
    IMAGE_END,
    IMAGE_NEW_LINE,
    IMAGE_START,
    IMAGE_TOKEN_ROLE,
    MM_BINARY_MAGIC,
    DeepSeekV41VisionConfig,
    MultimodalManifestItem,
    Qwen4VisionConfig,
    build_deepseek_v41_token_types,
    compute_qwen4_mrope_positions,
    load_staged_manifest,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None


def _write_test_manifest(path: Path, header: dict, raw_frames: list[bytes]) -> None:
    json_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(MM_BINARY_MAGIC)
        fh.write(struct.pack("<I", len(json_bytes)))
        fh.write(json_bytes)
        for frame in raw_frames:
            fh.write(frame)


def test_zsmm0001_manifest_roundtrip_and_invalid_magic(tmp_path: Path) -> None:
    manifest_path = tmp_path / "mm_test.bin"
    frame_a = b"\x89PNG\r\n\x1a\nframeA"
    frame_b = b"\xff\xd8\xffframeB"
    _write_test_manifest(
        manifest_path,
        {
            "architecture": "qwen4_vl",
            "prompt_len": 120,
            "mrope_position_delta": -10,
            "items": [
                {
                    "modality": "image",
                    "token_offset": 12,
                    "num_vision_tokens": 16,
                    "span_start": 11,
                    "span_end": 29,
                    "grid_thw": [1, 8, 8],
                    "llm_grid_hw": [4, 4],
                    "timestamps": [],
                    "frame_token_offsets": [],
                    "frame_byte_lengths": [len(frame_a)],
                },
                {
                    "modality": "video",
                    "token_offset": 40,
                    "num_vision_tokens": 8,
                    "span_start": 35,
                    "span_end": 62,
                    "grid_thw": [2, 4, 4],
                    "llm_grid_hw": [2, 2],
                    "timestamps": [0.5, 1.5],
                    "frame_token_offsets": [40, 54],
                    "frame_byte_lengths": [len(frame_a), len(frame_b)],
                },
            ],
        },
        [frame_a, frame_a, frame_b],
    )

    loaded = load_staged_manifest(str(manifest_path))
    assert loaded.architecture == "qwen4_vl"
    assert loaded.prompt_len == 120
    assert loaded.mrope_position_delta == -10
    assert len(loaded.items) == 2
    assert loaded.items[0].frames == (frame_a,)
    assert loaded.items[1].frame_token_offsets == (40, 54)
    assert loaded.items[1].frames == (frame_a, frame_b)

    bad_path = tmp_path / "bad.bin"
    bad_path.write_bytes(b"BADMAGIC1234")
    with pytest.raises(ValueError, match="magic"):
        load_staged_manifest(str(bad_path))


def test_qwen4_mrope_positions_image_and_video_exact_offsets() -> None:
    # Prompt: 5 text + <|vision_start|> + 6 image pads (2x3) + <|vision_end|> + 4 text = 17 tokens
    img = MultimodalManifestItem(
        modality="image",
        token_offset=6,
        num_vision_tokens=6,
        span_start=5,
        span_end=13,
        grid_thw=(1, 4, 6),
        llm_grid_hw=(2, 3),
        timestamps=(),
        frames=(b"x",),
        frame_token_offsets=(),
    )
    pos, delta, flat_idx = compute_qwen4_mrope_positions(17, [img])
    assert pos.shape == (3, 17)
    # Leading text [0..5] + <|vision_start|> at index 5 -> 6 text positions: 0..5
    assert np.array_equal(pos[:, :6], np.broadcast_to(np.arange(6, dtype=np.int32), (3, 6)))
    # Image grid (1, 2, 3) shifted by st_idx = 6:
    assert np.array_equal(pos[0, 6:12], np.full(6, 6, dtype=np.int32))
    assert np.array_equal(pos[1, 6:12], np.array([6, 6, 6, 7, 7, 7], dtype=np.int32))
    assert np.array_equal(pos[2, 6:12], np.array([6, 7, 8, 6, 7, 8], dtype=np.int32))
    # Trailing <|vision_end|> + 4 text = 5 tokens starting at st_idx = 6 + max(2, 3) = 9 -> 9..13
    assert np.array_equal(
        pos[:, 12:17], np.broadcast_to(np.arange(9, 14, dtype=np.int32), (3, 5))
    )
    # max_pos = 13 -> delta = 13 + 1 - 17 = -3 = max(2, 3) - 6
    assert delta == -3
    assert np.array_equal(flat_idx, np.arange(6, 12, dtype=np.int64))

    # Multi-frame video with unequal timestamp lengths using exact `frame_token_offsets`:
    # 2 frames of 2x2=4 pads at offsets 8 and 20 inside prompt_len = 28.
    vid = MultimodalManifestItem(
        modality="video",
        token_offset=8,
        num_vision_tokens=8,
        span_start=3,
        span_end=25,
        grid_thw=(2, 4, 4),
        llm_grid_hw=(2, 2),
        timestamps=(0.5, 12.5),
        frames=(b"a", b"b"),
        frame_token_offsets=(8, 20),
    )
    vpos, vdelta, vflat = compute_qwen4_mrope_positions(28, [vid])
    assert vpos.shape == (3, 28)
    assert np.array_equal(vflat, np.array([8, 9, 10, 11, 20, 21, 22, 23], dtype=np.int64))
    # Each 2x2 frame compresses 4 tokens into extent 2 -> delta = 2 * (2 - 4) = -4
    assert vdelta == -4


def test_deepseek_v41_token_types_and_vision_configs(tmp_path: Path) -> None:
    roles = build_deepseek_v41_token_types(2, 3)
    expected = np.array(
        [
            IMAGE_START,
            IMAGE_TOKEN_ROLE,
            IMAGE_TOKEN_ROLE,
            IMAGE_TOKEN_ROLE,
            IMAGE_NEW_LINE,
            IMAGE_TOKEN_ROLE,
            IMAGE_TOKEN_ROLE,
            IMAGE_TOKEN_ROLE,
            IMAGE_NEW_LINE,
            IMAGE_END,
        ],
        dtype=np.int64,
    )
    assert np.array_equal(roles, expected)

    # Qwen4 vision config probe
    q4_dir = tmp_path / "qwen4"
    q4_dir.mkdir()
    (q4_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen4_moe",
                "language_model_only": False,
                "image_token_id": 248056,
                "video_token_id": 248057,
                "vision_start_token_id": 248053,
                "vision_end_token_id": 248054,
                "text_config": {
                    "hidden_size": 2560,
                    "head_dim": 256,
                    "rope_parameters": {
                        "partial_rotary_factor": 0.25,
                        "mrope_section": [11, 11, 10],
                        "mrope_interleaved": True,
                    },
                },
                "vision_config": {
                    "model_type": "qwen4_moe_vision",
                    "depth": 27,
                    "hidden_size": 1152,
                    "out_hidden_size": 2560,
                    "num_heads": 16,
                    "intermediate_size": 4304,
                    "patch_size": 16,
                    "spatial_merge_size": 2,
                    "temporal_patch_size": 2,
                    "num_position_embeddings": 2304,
                    "deepstack_visual_indexes": [8, 16, 24],
                },
            }
        ),
        encoding="utf-8",
    )
    qcfg = Qwen4VisionConfig.from_model_dir(q4_dir)
    assert qcfg is not None
    assert qcfg.depth == 27
    assert qcfg.mrope_section == (11, 11, 10)
    assert qcfg.deepstack_visual_indexes == (8, 16, 24)

    # language_model_only=True must disable vision tower cleanly
    q4_text_dir = tmp_path / "qwen4_text"
    q4_text_dir.mkdir()
    (q4_text_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen4_moe", "language_model_only": True, "vision_config": {}}),
        encoding="utf-8",
    )
    assert Qwen4VisionConfig.from_model_dir(q4_text_dir) is None

    # DeepSeek-V4.1 vision config probe
    ds_dir = tmp_path / "deepseek_v41"
    ds_dir.mkdir()
    (ds_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "deepseek_v41",
                "image_token_id": 129264,
                "text_config": {"hidden_size": 5120},
                "vision_config": {
                    "model_type": "deepseek_v41_vision",
                    "num_hidden_layers": 32,
                    "hidden_size": 1024,
                    "num_attention_heads": 16,
                    "intermediate_size": 2816,
                    "patch_size": 14,
                    "rope_theta": 10000.0,
                    "downsample_ratio": 3,
                },
            }
        ),
        encoding="utf-8",
    )
    dcfg = DeepSeekV41VisionConfig.from_model_dir(ds_dir)
    assert dcfg is not None
    assert dcfg.vision_n_layers == 32
    assert dcfg.vision_downsample_ratio == 3
    assert dcfg.image_token_id == 129264


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed in CPU CI venv")
def test_qwen4_mrope_cos_sin_interleaved_equivalence() -> None:
    import torch

    from zstep_worker.multimodal import build_qwen4_mrope_cos_sin_for_rows

    cos_table = torch.arange(64, dtype=torch.float32).repeat(32, 1) + torch.arange(
        32, dtype=torch.float32
    ).unsqueeze(1) * 100.0
    sin_table = -cos_table
    # For a text token with identical (t, h, w) = (7, 7, 7), mRoPE must equal 1D RoPE at pos 7.
    mrope_pos = torch.tensor([[7, 2], [7, 5], [7, 9]], dtype=torch.int32)
    cos_row, sin_row = build_qwen4_mrope_cos_sin_for_rows(
        cos_table, sin_table, mrope_pos, (11, 11, 10), True
    )
    assert cos_row.shape == (2, 64)
    assert torch.equal(cos_row[0], cos_table[7])
    assert torch.equal(sin_row[0], sin_table[7])
    # Interleaved dim 0 -> t (pos 2), dim 1 -> h (pos 5), dim 2 -> w (pos 9), dim 31 -> h (pos 5).
    assert cos_row[1, 0].item() == cos_table[2, 0].item()
    assert cos_row[1, 1].item() == cos_table[5, 1].item()
    assert cos_row[1, 2].item() == cos_table[9, 2].item()
    assert cos_row[1, 31].item() == cos_table[5, 31].item()
    assert torch.equal(cos_row[:, :32], cos_row[:, 32:])
