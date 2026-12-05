# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""evolith#51: opt-in step trace used to align client stalls with scheduler steps."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from zstep_worker.step_trace import STEP_TRACE_SCHEMA_VERSION, StepTracer


def _hdr(step: int, seqs: int, toks: int) -> SimpleNamespace:
    return SimpleNamespace(step_id=step, num_seqs=seqs, num_encoder_tokens=toks, num_sample_rows=seqs, flags=0)


def test_step_tracer_records_steps_and_acceptance(tmp_path: Path) -> None:
    path = tmp_path / "trace.jsonl"
    tr = StepTracer(str(path), rank=0, enabled_rank=True, flush_every=2)
    tr.on_plan(_hdr(1, 2, 8192))
    tr.on_complete(1, [SimpleNamespace(req_slot=3, accepted_tokens=[1, 2, 3]),
                       SimpleNamespace(req_slot=5, accepted_tokens=None)], 1234)
    tr.on_plan(_hdr(2, 1, 6))
    tr.on_complete(2, [SimpleNamespace(req_slot=3, accepted_tokens=[7])], 50)
    tr.on_plan(_hdr(3, 1, 6))
    tr.on_complete(3, [], 10)
    tr.flush()
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    assert lines[0] == {"schema_version": STEP_TRACE_SCHEMA_VERSION, "rank": 0}
    assert [r["step"] for r in lines[1:]] == [1, 2, 3]
    assert lines[1]["out"] == [[3, 3], [5, 1]]
    assert lines[1]["tokens"] == 8192 and lines[1]["gpu_us"] == 1234
    assert lines[1]["t_done"] >= lines[1]["t_plan"]


def test_step_tracer_disabled_on_non_result_rank(tmp_path: Path) -> None:
    path = tmp_path / "trace.jsonl"
    tr = StepTracer(str(path), rank=1, enabled_rank=False)
    tr.on_plan(_hdr(1, 1, 1))
    tr.on_complete(1, [], 1)
    tr.flush()
    assert not path.exists()
    assert StepTracer("", rank=0, enabled_rank=True).enabled is False
