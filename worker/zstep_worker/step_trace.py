# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""Opt-in per-step scheduler trace for aligning client-visible stalls (evolith#51 P0).

Enabled with ``ZSTEP_STEP_TRACE_PATH``. Only the result rank records. For every
completed step it stores wall-clock launch/complete times, the plan shape and,
per output sequence, ``(req_slot, accepted_tokens)`` so client stream gaps can be
joined with scheduler steps and speculative acceptance length.

Hot-path cost is a tuple append of values already on the host; no device sync,
no tensor reads. Rows are flushed as JSONL every ``flush_every`` steps and at
shutdown (including abort) so a faulted run still leaves evidence.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

STEP_TRACE_SCHEMA_VERSION = "zstep.step_trace.v1"


class StepTracer:
    def __init__(self, path: str, *, rank: int, enabled_rank: bool, flush_every: int = 2048) -> None:
        self.path = Path(path) if path else None
        self.enabled = bool(path) and enabled_rank
        self.rank = rank
        self.flush_every = max(1, int(flush_every))
        self._launch: dict[int, tuple[float, int, int, int, int]] = {}
        self._rows: list[dict[str, Any]] = []
        self._wrote_header = False

    def on_plan(self, header: Any) -> None:
        if not self.enabled:
            return
        self._launch[int(header.step_id)] = (
            time.time(),
            int(getattr(header, "num_seqs", 0)),
            int(getattr(header, "num_encoder_tokens", 0)),
            int(getattr(header, "num_sample_rows", 0)),
            int(getattr(header, "flags", 0)),
        )

    def on_complete(self, step_id: int, outputs: list, gpu_exec_us: int) -> None:
        if not self.enabled:
            return
        t_done = time.time()
        t_plan, num_seqs, tokens, sample_rows, flags = self._launch.pop(
            int(step_id), (t_done, 0, 0, 0, 0)
        )
        seqs = []
        for out in outputs or ():
            acc = getattr(out, "accepted_tokens", None)
            seqs.append((int(getattr(out, "req_slot", -1)), len(acc) if acc else 1))
        self._rows.append(
            {
                "step": int(step_id),
                "t_plan": round(t_plan, 6),
                "t_done": round(t_done, 6),
                "gpu_us": int(gpu_exec_us),
                "num_seqs": num_seqs,
                "tokens": tokens,
                "sample_rows": sample_rows,
                "flags": flags,
                "out": seqs,
            }
        )
        if len(self._rows) >= self.flush_every:
            self.flush()

    def flush(self) -> None:
        if not self.enabled or self.path is None or not self._rows:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                if not self._wrote_header:
                    f.write(
                        json.dumps({"schema_version": STEP_TRACE_SCHEMA_VERSION, "rank": self.rank})
                        + "\n"
                    )
                    self._wrote_header = True
                for row in self._rows:
                    f.write(json.dumps(row, separators=(",", ":")) + "\n")
        except OSError:
            return
        self._rows.clear()
