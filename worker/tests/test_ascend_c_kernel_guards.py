# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""Deterministic static pipeline-hazard and event-drain guards for Ascend C kernels.

Enforces hardware invariants distilled from Ascend 910C (dav-2201) failures and
DeepGEMM-Ascend #39-#43 pipeline event-drain fixes:
1. [ZStep-AscendC-01] Every `__global__ __aicore__` kernel declares an explicit
   `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_...)`.
2. [ZStep-AscendC-02] Every loop loading UB via `MTE2_V` or `MTE2_MTE3` drains back
   to `PIPE_MTE2` (`V_MTE2`, `MTE3_MTE2`, `PIPE_ALL`, or `SyncAll`) before reusing
   the UB buffer across iterations (including before any early `continue;`).
3. [ZStep-AscendC-03] Every loop storing UB via `V_MTE3` or `S_MTE3` drains `MTE3`
   (`MTE3_V`, `MTE3_S`, `MTE3_MTE2`, `PIPE_ALL`, or `SyncAll`) before reusing the
   UB source buffer across iterations.
4. [ZStep-AscendC-04] Every `SetFlag<HardEvent::X>` in a kernel has a matching
   `WaitFlag<HardEvent::X>` event drain (preventing stale hardware event counter
   leaks across consecutive `NPUGraph` replays).
5. [ZStep-AscendC-05] Every Ascend C `.cpp` translation unit declares at most one
   `KERNEL_TASK_TYPE_DEFAULT(...)` mode (`ascendc_preprocess` binds one device
   handle per TU; mixing `AIC_ONLY` and `MIX_AIC_1_2` launches MIX kernels with
   zero AIV cores and deadlocks on cross-core sync).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

ASCEND_CSRC_DIR = (
    Path(__file__).resolve().parents[1] / "zstep_worker" / "kernels_ascend" / "csrc"
)

_GLOBAL_KERNEL_RE = re.compile(
    r'extern\s+"C"\s+__global__\s+__aicore__\s+void\s+(\w+)\s*\('
)
_TASK_TYPE_RE = re.compile(
    r"\bKERNEL_TASK_TYPE_DEFAULT\s*\(\s*(KERNEL_TYPE_(?:AIV_ONLY|AIC_ONLY|MIX_AIC_1_2))\s*\)"
)
_LOOP_RE = re.compile(r"\b(?:for|while)\s*\(")
_SET_FLAG_RE = re.compile(
    r"SetFlag\s*<\s*(?:AscendC::)?HardEvent::(\w+)\s*>\s*\(\s*([^)]+)\s*\)"
)
_WAIT_FLAG_RE = re.compile(
    r"WaitFlag\s*<\s*(?:AscendC::)?HardEvent::(\w+)\s*>\s*\(\s*([^)]+)\s*\)"
)
_WAIT_MTE2_V_RE = re.compile(
    r"WaitFlag\s*<\s*(?:AscendC::)?HardEvent::MTE2_V\s*>"
)
_WAIT_MTE2_MTE3_RE = re.compile(
    r"WaitFlag\s*<\s*(?:AscendC::)?HardEvent::MTE2_MTE3\s*>"
)
_WAIT_V_MTE3_RE = re.compile(
    r"WaitFlag\s*<\s*(?:AscendC::)?HardEvent::V_MTE3\s*>"
)
_WAIT_S_MTE3_RE = re.compile(
    r"WaitFlag\s*<\s*(?:AscendC::)?HardEvent::S_MTE3\s*>"
)
_MTE2_BACK_DRAIN_RE = re.compile(
    r"HardEvent::(?:V_MTE2|MTE3_MTE2)"
    r"|PipeBarrier\s*<\s*(?:AscendC::)?PIPE_ALL\s*>"
    r"|\bSyncAll\b"
)
_MTE3_TO_MTE2_DRAIN_RE = re.compile(
    r"HardEvent::(?:MTE3_MTE2|MTE3_S)"
    r"|PipeBarrier\s*<\s*(?:AscendC::)?PIPE_ALL\s*>"
    r"|\bSyncAll\b"
)
_MTE3_DRAIN_RE = re.compile(
    r"HardEvent::(?:MTE3_V|MTE3_S|MTE3_MTE2)"
    r"|PipeBarrier\s*<\s*(?:AscendC::)?PIPE_ALL\s*>"
    r"|\bSyncAll\b"
)


@dataclass(frozen=True)
class _KernelSpan:
    name: str
    line: int
    body: str


def _strip_cpp_comments(source: str) -> str:
    """Strip C/C++ comments while preserving exact line numbers."""
    source = re.sub(r"//[^\n]*", "", source)
    return re.sub(
        r"/\*.*?\*/",
        lambda m: "\n" * m.group(0).count("\n"),
        source,
        flags=re.DOTALL,
    )


def _find_balanced(text: str, start: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    for idx in range(start, len(text)):
        ch = text[idx]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return idx
    return -1


def _extract_global_kernels(source: str) -> list[_KernelSpan]:
    clean = _strip_cpp_comments(source)
    spans: list[_KernelSpan] = []
    for match in _GLOBAL_KERNEL_RE.finditer(clean):
        name = match.group(1)
        paren_end = _find_balanced(clean, match.end() - 1, "(", ")")
        if paren_end < 0:
            continue
        brace_start = clean.find("{", paren_end)
        if brace_start < 0:
            continue
        brace_end = _find_balanced(clean, brace_start, "{", "}")
        if brace_end < 0:
            continue
        line = clean[: match.start()].count("\n") + 1
        spans.append(_KernelSpan(name=name, line=line, body=clean[brace_start : brace_end + 1]))
    return spans


def _iter_loops(body: str, base_line: int) -> list[tuple[int, str, str]]:
    loops: list[tuple[int, str, str]] = []
    for match in _LOOP_RE.finditer(body):
        paren_end = _find_balanced(body, match.end() - 1, "(", ")")
        if paren_end < 0:
            continue
        pos = paren_end + 1
        while pos < len(body) and body[pos].isspace():
            pos += 1
        if pos >= len(body) or body[pos] != "{":
            continue
        brace_end = _find_balanced(body, pos, "{", "}")
        if brace_end < 0:
            continue
        line = base_line + body[: match.start()].count("\n")
        header = re.sub(r"\s+", " ", body[match.start() : paren_end + 1])
        loops.append((line, header, body[pos : brace_end + 1]))
    return loops


def scan_ascend_c_kernel_source(source: str, rel_path: str) -> list[str]:
    """Audit one Ascend C kernel file for task-type and pipeline event-drain hazards."""
    violations: list[str] = []
    clean_source = _strip_cpp_comments(source)
    tu_task_types = sorted(set(_TASK_TYPE_RE.findall(clean_source)))
    if len(tu_task_types) > 1:
        violations.append(
            f"[ZStep-AscendC-05] {rel_path}: mixes multiple `KERNEL_TASK_TYPE_DEFAULT` modes "
            f"{tu_task_types} | `ascendc_preprocess` binds one kernel handle per `.cpp` TU, "
            "silently launching MIX kernels with zero AIV cores (deadlock) or vice versa "
            "| Fix: split `AIC_ONLY`, `AIV_ONLY`, and `MIX_AIC_1_2` kernels into separate `.cpp` files."
        )
    for kernel in _extract_global_kernels(source):
        if not _TASK_TYPE_RE.search(kernel.body):
            violations.append(
                f"[ZStep-AscendC-01] {rel_path}:{kernel.line} ({kernel.name}): "
                "missing explicit `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_...)` declaration "
                "| mixed `ascendc_library` builds can misclassify or miscompile kernels "
                "without an explicit task type "
                "| Fix: add `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);` (or "
                "`KERNEL_TYPE_AIC_ONLY` / `KERNEL_TYPE_MIX_AIC_1_2`) at kernel entry."
            )

        for loop_line, header, loop_body in _iter_loops(kernel.body, kernel.line):
            mte2_v_waits = list(_WAIT_MTE2_V_RE.finditer(loop_body))
            if mte2_v_waits:
                tail = loop_body[mte2_v_waits[-1].end() :]
                if not _MTE2_BACK_DRAIN_RE.search(tail):
                    violations.append(
                        f"[ZStep-AscendC-02] {rel_path}:{loop_line} ({kernel.name}): "
                        f"loop `{header}` consumes `MTE2_V` without draining back to `PIPE_MTE2` "
                        "| `MTE3_V` and `PipeBarrier<PIPE_V>` do NOT stall `PIPE_MTE2`, so "
                        "iteration i+1 `DataCopy` overwrites UB while `PIPE_V` reads iteration i "
                        "| Fix: emit `SetFlag/WaitFlag<HardEvent::V_MTE2>` (or `MTE3_MTE2`) "
                        "after the final `PIPE_V` read of the `MTE2`-loaded UB buffer."
                    )
                for cont in re.finditer(r"\bcontinue\s*;", loop_body):
                    pre = loop_body[: cont.start()]
                    pre_waits = list(_WAIT_MTE2_V_RE.finditer(pre))
                    if pre_waits and not _MTE2_BACK_DRAIN_RE.search(pre[pre_waits[-1].end() :]):
                        cont_line = loop_line + pre.count("\n")
                        violations.append(
                            f"[ZStep-AscendC-02] {rel_path}:{cont_line} ({kernel.name}): "
                            "`continue;` bypasses `V_MTE2`/`MTE3_MTE2` drain after `MTE2_V` "
                            "| next iteration `PIPE_MTE2` can overwrite UB while `PIPE_V` is still "
                            "consuming the prior load "
                            "| Fix: emit `SetFlag/WaitFlag<HardEvent::V_MTE2>` immediately after "
                            "consuming the loaded UB buffer before any `continue;`."
                        )

            mte2_mte3_waits = list(_WAIT_MTE2_MTE3_RE.finditer(loop_body))
            if mte2_mte3_waits:
                tail = loop_body[mte2_mte3_waits[-1].end() :]
                if not _MTE3_TO_MTE2_DRAIN_RE.search(tail):
                    violations.append(
                        f"[ZStep-AscendC-02] {rel_path}:{loop_line} ({kernel.name}): "
                        f"loop `{header}` uses `MTE2_MTE3` without draining `MTE3_MTE2` "
                        "| next iteration `PIPE_MTE2` can overwrite UB before `PIPE_MTE3` finishes "
                        "| Fix: emit `SetFlag/WaitFlag<HardEvent::MTE3_MTE2>` before looping."
                    )

            for label, wait_re in (("V_MTE3", _WAIT_V_MTE3_RE), ("S_MTE3", _WAIT_S_MTE3_RE)):
                mte3_waits = list(wait_re.finditer(loop_body))
                if mte3_waits:
                    tail = loop_body[mte3_waits[-1].end() :]
                    if not _MTE3_DRAIN_RE.search(tail):
                        violations.append(
                            f"[ZStep-AscendC-03] {rel_path}:{loop_line} ({kernel.name}): "
                            f"loop `{header}` issues `{label}` store without draining `MTE3` "
                            "| next iteration can overwrite the UB output buffer before `MTE3` "
                            "DMA completes "
                            "| Fix: emit `SetFlag/WaitFlag<HardEvent::MTE3_V>` (or `MTE3_S` / "
                            "`MTE3_MTE2`) after the `DataCopy` store."
                        )

        set_events = {ev for ev, _ in _SET_FLAG_RE.findall(kernel.body)}
        wait_events = {ev for ev, _ in _WAIT_FLAG_RE.findall(kernel.body)}
        for ev in sorted(set_events - wait_events):
            violations.append(
                f"[ZStep-AscendC-04] {rel_path}:{kernel.line} ({kernel.name}): "
                f"`SetFlag<HardEvent::{ev}>` has no matching `WaitFlag<HardEvent::{ev}>` "
                "| undrained hardware event counters leak across consecutive `NPUGraph` launches "
                f"| Fix: pair every `SetFlag<HardEvent::{ev}>` with a matching `WaitFlag` drain "
                "before kernel exit."
            )
    return violations


_HOST_ONLY_CPP_FILES: frozenset[str] = frozenset(
    {
        "aclrt_thin_runtime.cpp",
        "torch_bridge.cpp",
    }
)


def discover_ascend_kernel_files(csrc_dir: Path = ASCEND_CSRC_DIR) -> tuple[Path, ...]:
    """Return all Ascend C device kernel `.cpp` sources (excluding host runtime/bridge shims)."""
    return tuple(
        sorted(p for p in csrc_dir.glob("*.cpp") if p.name not in _HOST_ONLY_CPP_FILES)
    )


def test_all_ascend_c_kernels_pass_pipeline_and_task_type_guards() -> None:
    files = discover_ascend_kernel_files()
    assert files, f"No Ascend C kernel files discovered under {ASCEND_CSRC_DIR}"
    violations: list[str] = []
    for path in files:
        rel = path.relative_to(ASCEND_CSRC_DIR.parents[1]).as_posix()
        violations.extend(scan_ascend_c_kernel_source(path.read_text(encoding="utf-8"), rel))
    assert not violations, "Ascend C kernel guard violations:\n" + "\n".join(violations)


def test_ascend_c_kernel_guards_catch_synthetic_hazards() -> None:
    missing_task = """
    extern "C" __global__ __aicore__ void bad_no_task(GM_ADDR x) {
        int32_t bid = AscendC::GetBlockIdx();
        (void)bid;
    }
    """
    hits = scan_ascend_c_kernel_source(missing_task, "kernels_ascend/csrc/bad.cpp")
    assert len(hits) == 1 and "[ZStep-AscendC-01]" in hits[0]

    missing_v_mte2 = """
    extern "C" __global__ __aicore__ void bad_loop(GM_ADDR x, GM_ADDR y, int32_t n) {
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
        for (int32_t i = 0; i < n; ++i) {
            AscendC::DataCopy(inBuf, xG[i], 64);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Cast(fBuf, inBuf, AscendC::RoundMode::CAST_NONE, 64);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopy(yG[i], outBuf, 64);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        }
    }
    """
    hits2 = scan_ascend_c_kernel_source(missing_v_mte2, "kernels_ascend/csrc/bad.cpp")
    assert any("[ZStep-AscendC-02]" in h for h in hits2)

    continue_skips_drain = """
    extern "C" __global__ __aicore__ void bad_continue(GM_ADDR x, int32_t n) {
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
        for (int32_t i = 0; i < n; ++i) {
            AscendC::DataCopy(wBf16, wG[i], 64);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Cast(wFp32, wBf16, AscendC::RoundMode::CAST_NONE, 64);
            if (i == 0) continue;
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        }
    }
    """
    hits3 = scan_ascend_c_kernel_source(continue_skips_drain, "kernels_ascend/csrc/bad.cpp")
    assert any("[ZStep-AscendC-02]" in h and "continue" in h for h in hits3)

    missing_mte3_drain = """
    extern "C" __global__ __aicore__ void bad_mte3(GM_ADDR y, int32_t n) {
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
        for (int32_t i = 0; i < n; ++i) {
            AscendC::Duplicate(outBuf, 0.0f, 64);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopy(yG[i], outBuf, 64);
        }
    }
    """
    hits4 = scan_ascend_c_kernel_source(missing_mte3_drain, "kernels_ascend/csrc/bad.cpp")
    assert any("[ZStep-AscendC-03]" in h for h in hits4)

    undrained_flag = """
    extern "C" __global__ __aicore__ void bad_leak(GM_ADDR x) {
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }
    """
    hits5 = scan_ascend_c_kernel_source(undrained_flag, "kernels_ascend/csrc/bad.cpp")
    assert any("[ZStep-AscendC-04]" in h for h in hits5)

    good_kernel = """
    extern "C" __global__ __aicore__ void good_loop(GM_ADDR x, GM_ADDR y, int32_t n) {
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
        for (int32_t i = 0; i < n; ++i) {
            AscendC::DataCopy(inBuf, xG[i], 64);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Cast(fBuf, inBuf, AscendC::RoundMode::CAST_NONE, 64);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopy(yG[i], outBuf, 64);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        }
    }
    """
    assert scan_ascend_c_kernel_source(good_kernel, "kernels_ascend/csrc/good.cpp") == []

    mixed_tu = """
    extern "C" __global__ __aicore__ void k1(GM_ADDR x) {
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    }
    extern "C" __global__ __aicore__ void k2(GM_ADDR x) {
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    }
    """
    hits6 = scan_ascend_c_kernel_source(mixed_tu, "kernels_ascend/csrc/mixed.cpp")
    assert any("[ZStep-AscendC-05]" in h for h in hits6)
