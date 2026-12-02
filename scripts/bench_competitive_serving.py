#!/usr/bin/env python3
# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""Fair competitive serving benchmark harness (zstep vs vLLM vs SGLang).

Covers three realistic production workloads over OpenAI-compatible streaming
``/v1/chat/completions``:
  1. ``agent_multiturn``: Multi-turn Agent tool-use sessions that verify real
     streamed ``tool_calls``, validate tool arguments, send proper ``role="tool"``
     responses with matching ``tool_call_id``, check task-level final answer
     correctness, and report task success rate, session P95 E2E, SLO-passing
     tasks, and GPU-seconds per successful task.
  2. ``apc_cold_warm``: Cold-prefix vs Warm-APC prefix reuse on a shared long
     system/repository context, measuring TTFT speedup and cache benefit.
  3. ``bursty_arrivals``: Bimodal burst arrival waves measuring tail TTFT,
     P99 ITL, true token throughput, and SLO Goodput under load spikes.

Token accounting strictly separates SSE stream chunks (``sse_chunks``) from
server-reported completion tokens (``usage.completion_tokens`` via
``stream_options.include_usage=true``). Engines that omit ``usage`` are flagged
explicitly rather than miscounting SSE chunks as tokens.

Supports paired fair comparison modes (``same_settings`` vs ``best_supported``)
and explicit ``capability_gap`` recording when a competing engine cannot run a
model/precision on the target hardware (never fabricating a speedup ratio).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import UTC, datetime
import http.client
import json
import math
from pathlib import Path
import statistics
import time
from typing import Any
from urllib.parse import urlparse


@dataclass
class StreamCompletionResult:
    ok: bool
    error: str = ""
    content: str = ""
    reasoning_content: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str = ""
    ttft_ms: float = 0.0
    e2e_ms: float = 0.0
    sse_chunks: int = 0
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    token_count_source: str = "missing_usage"
    itl_ms: list[float] = field(default_factory=list)


@dataclass
class RequestTrace:
    workload: str
    phase: str
    request_id: str
    ok: bool
    error: str = ""
    ttft_ms: float = 0.0
    e2e_ms: float = 0.0
    sse_chunks: int = 0
    output_tokens: int | None = None
    token_count_source: str = "missing_usage"
    tpot_ms: float = 0.0
    itl_ms: list[float] = field(default_factory=list)
    p99_itl_ms: float = 0.0
    meets_slo: bool = False


@dataclass
class AgentSessionOutcome:
    session_id: int
    succeeded: bool
    failure_reason: str
    e2e_ms: float
    meets_slo: bool
    traces: list[RequestTrace]


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = min(len(ordered) - 1, lo + 1)
    frac = rank - lo
    return ordered[lo] + frac * (ordered[hi] - ordered[lo])


def _merge_streamed_tool_calls(
    accum: dict[int, dict[str, Any]], deltas: list[dict[str, Any]]
) -> None:
    """Reassemble OpenAI incremental `delta.tool_calls` chunks by index."""
    for item in deltas:
        idx = int(item.get("index", 0))
        entry = accum.setdefault(
            idx,
            {
                "id": "",
                "type": "function",
                "function": {"name": "", "arguments": ""},
            },
        )
        if item.get("id"):
            entry["id"] = str(item["id"])
        if item.get("type"):
            entry["type"] = str(item["type"])
        fn = item.get("function") or {}
        if isinstance(fn, dict):
            if fn.get("name"):
                entry["function"]["name"] += str(fn["name"])
            if fn.get("arguments") is not None:
                entry["function"]["arguments"] += str(fn["arguments"])


def _stream_chat_completion(
    *,
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    temperature: float = 0.0,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str | dict[str, Any] | None = None,
    timeout_s: float = 180.0,
) -> StreamCompletionResult:
    """Send one streaming `/v1/chat/completions` request with `include_usage=True`."""
    parsed = urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = (parsed.path.rstrip("/") or "") + "/chat/completions"

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if tools:
        payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice

    body = json.dumps(payload).encode("utf-8")
    conn_cls = (
        http.client.HTTPSConnection
        if parsed.scheme == "https"
        else http.client.HTTPConnection
    )
    conn = conn_cls(host, port, timeout=timeout_s)
    t_start = time.perf_counter()
    first_chunk_t: float | None = None
    prev_chunk_t: float | None = None
    itl_ms: list[float] = []
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_call_accum: dict[int, dict[str, Any]] = {}
    finish_reason = ""
    sse_chunks = 0
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    token_count_source = "missing_usage"
    try:
        conn.request(
            "POST",
            path,
            body=body,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
        resp = conn.getresponse()
        if resp.status != 200:
            err_body = resp.read().decode("utf-8", errors="replace")[:300]
            return StreamCompletionResult(
                ok=False,
                error=f"HTTP {resp.status}: {err_body}",
                e2e_ms=(time.perf_counter() - t_start) * 1000.0,
            )

        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                evt = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            usage = evt.get("usage")
            if isinstance(usage, dict):
                if usage.get("prompt_tokens") is not None:
                    prompt_tokens = int(usage["prompt_tokens"])
                if usage.get("completion_tokens") is not None:
                    output_tokens = int(usage["completion_tokens"])
                    token_count_source = "server_usage"

            choices = evt.get("choices") or []
            if not choices:
                continue
            choice0 = choices[0]
            if choice0.get("finish_reason"):
                finish_reason = str(choice0["finish_reason"])
            delta = choice0.get("delta") or {}

            has_payload = False
            if delta.get("content"):
                content_parts.append(str(delta["content"]))
                has_payload = True
            if delta.get("reasoning_content"):
                reasoning_parts.append(str(delta["reasoning_content"]))
                has_payload = True
            if delta.get("tool_calls"):
                _merge_streamed_tool_calls(tool_call_accum, delta["tool_calls"])
                has_payload = True

            if has_payload:
                now = time.perf_counter()
                if first_chunk_t is None:
                    first_chunk_t = now
                elif prev_chunk_t is not None:
                    itl_ms.append((now - prev_chunk_t) * 1000.0)
                prev_chunk_t = now
                sse_chunks += 1

        t_end = time.perf_counter()
        ttft_ms = ((first_chunk_t or t_end) - t_start) * 1000.0
        e2e_ms = (t_end - t_start) * 1000.0
        assembled_calls = [tool_call_accum[k] for k in sorted(tool_call_accum)]
        return StreamCompletionResult(
            ok=True,
            content="".join(content_parts),
            reasoning_content="".join(reasoning_parts),
            tool_calls=assembled_calls,
            finish_reason=finish_reason,
            ttft_ms=ttft_ms,
            e2e_ms=e2e_ms,
            sse_chunks=sse_chunks,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            token_count_source=token_count_source,
            itl_ms=itl_ms,
        )
    except Exception as exc:
        return StreamCompletionResult(
            ok=False,
            error=str(exc),
            e2e_ms=(time.perf_counter() - t_start) * 1000.0,
        )
    finally:
        conn.close()


def _trace_from_stream(
    *,
    workload: str,
    phase: str,
    request_id: str,
    res: StreamCompletionResult,
) -> RequestTrace:
    tpot = (
        (res.e2e_ms - res.ttft_ms) / max(res.output_tokens - 1, 1)
        if (res.ok and res.output_tokens is not None and res.output_tokens > 1)
        else 0.0
    )
    return RequestTrace(
        workload=workload,
        phase=phase,
        request_id=request_id,
        ok=res.ok,
        error=res.error,
        ttft_ms=round(res.ttft_ms, 3),
        e2e_ms=round(res.e2e_ms, 3),
        sse_chunks=res.sse_chunks,
        output_tokens=res.output_tokens,
        token_count_source=res.token_count_source,
        tpot_ms=round(tpot, 3),
        itl_ms=res.itl_ms,
    )


def _summarize_traces(
    traces: list[RequestTrace],
    *,
    wall_s: float,
    slo_ttft_ms: float,
    slo_itl_ms: float,
) -> dict[str, Any]:
    ok_traces = [t for t in traces if t.ok]
    all_ttft = [t.ttft_ms for t in ok_traces]
    all_tpot = [t.tpot_ms for t in ok_traces if t.tpot_ms > 0.0]
    all_itl = [x for t in ok_traces for x in t.itl_ms]
    all_e2e = [t.e2e_ms for t in ok_traces]
    total_sse_chunks = sum(t.sse_chunks for t in ok_traces)

    usage_traces = [t for t in ok_traces if t.output_tokens is not None]
    missing_usage = len(ok_traces) - len(usage_traces)
    total_out_toks: int | None = (
        sum(int(t.output_tokens) for t in usage_traces if t.output_tokens is not None)
        if (ok_traces and missing_usage == 0)
        else None
    )

    slo_met = 0
    for t in ok_traces:
        p99_req_itl = _percentile(t.itl_ms, 99.0) if t.itl_ms else t.tpot_ms
        t.p99_itl_ms = round(p99_req_itl, 3)
        t.meets_slo = (t.ttft_ms <= slo_ttft_ms) and (p99_req_itl <= slo_itl_ms)
        if t.meets_slo:
            slo_met += 1

    return {
        "total_requests": len(traces),
        "succeeded": len(ok_traces),
        "failed": len(traces) - len(ok_traces),
        "wall_time_s": round(wall_s, 3),
        "sse_chunks": total_sse_chunks,
        "sse_chunks_per_s": round(total_sse_chunks / max(wall_s, 1e-6), 2),
        "output_tokens": total_out_toks,
        "output_tok_per_s": round(total_out_toks / max(wall_s, 1e-6), 2)
        if total_out_toks is not None
        else None,
        "token_count_source": "server_usage"
        if (ok_traces and missing_usage == 0)
        else "missing_usage",
        "usage_missing_requests": missing_usage,
        "ttft_ms": {
            "mean": round(statistics.mean(all_ttft), 2) if all_ttft else 0.0,
            "p50": round(_percentile(all_ttft, 50.0), 2),
            "p95": round(_percentile(all_ttft, 95.0), 2),
            "p99": round(_percentile(all_ttft, 99.0), 2),
        },
        "tpot_ms": {
            "mean": round(statistics.mean(all_tpot), 2) if all_tpot else 0.0,
            "p50": round(_percentile(all_tpot, 50.0), 2),
            "p99": round(_percentile(all_tpot, 99.0), 2),
        },
        "itl_ms": {
            "mean": round(statistics.mean(all_itl), 2) if all_itl else 0.0,
            "p95": round(_percentile(all_itl, 95.0), 2),
            "p99": round(_percentile(all_itl, 99.0), 2),
        },
        "e2e_ms": {
            "mean": round(statistics.mean(all_e2e), 2) if all_e2e else 0.0,
            "p50": round(_percentile(all_e2e, 50.0), 2),
            "p95": round(_percentile(all_e2e, 95.0), 2),
            "p99": round(_percentile(all_e2e, 99.0), 2),
        },
        "slo": {
            "ttft_limit_ms": slo_ttft_ms,
            "itl_limit_ms": slo_itl_ms,
            "goodput_fraction": round(slo_met / max(len(traces), 1), 4),
            "goodput_req_per_s": round(slo_met / max(wall_s, 1e-6), 3),
        },
    }


def _shared_agent_system_prompt(repeat_blocks: int = 18) -> str:
    base = (
        "You are an autonomous systems performance engineer diagnosing distributed GPU "
        "inference latency, KV-cache prefix reuse, CUDA Graph capture coverage, and "
        "collective communication crossover thresholds across TP8 clusters. "
        "When tools are provided, invoke the requested tool with valid JSON arguments "
        "before giving your final answer.\n"
    )
    sections = [
        f"[Context Section {i:02d}] Subsystem trace summary: rank={i % 8}, "
        f"bucket_ladder=[1,2,4,8,16,32,64], kv_block_tokens=128, "
        f"prefill_chunk=2048, target_slo_ttft_ms=1500, target_slo_itl_ms=50.\n"
        for i in range(repeat_blocks)
    ]
    return base + "".join(sections)


def _validate_query_metric_call(
    tool_calls: list[dict[str, Any]],
) -> tuple[bool, str, dict[str, Any] | None]:
    """Validate that turn 1 emitted a real `query_metric` tool call with valid JSON args."""
    if not tool_calls:
        return False, "turn1_missing_tool_calls", None
    tc = tool_calls[0]
    tc_id = str(tc.get("id") or "").strip()
    if not tc_id:
        return False, "turn1_missing_tool_call_id", None
    fn = tc.get("function") or {}
    if str(fn.get("name") or "") != "query_metric":
        return False, f"turn1_wrong_tool_name:{fn.get('name')!r}", None
    try:
        args = json.loads(str(fn.get("arguments") or ""))
    except json.JSONDecodeError:
        return False, "turn1_invalid_tool_args_json", None
    if not isinstance(args, dict) or not isinstance(args.get("metric"), str) or not args["metric"].strip():
        return False, "turn1_tool_args_schema_mismatch", None
    return True, "", tc


def run_agent_multiturn(
    *,
    base_url: str,
    model: str,
    sessions: int,
    max_tokens: int,
    slo_ttft_ms: float,
    slo_itl_ms: float,
    slo_session_e2e_ms: float = 15000.0,
    num_gpus: int = 8,
    tool_choice: str = "required",
) -> dict[str, Any]:
    """Run concurrent multi-turn Agent tool-use tasks with strict tool_call_id & task verification."""
    sys_prompt = _shared_agent_system_prompt(repeat_blocks=14)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "query_metric",
                "description": "Fetch a cluster serving metric by name.",
                "parameters": {
                    "type": "object",
                    "properties": {"metric": {"type": "string"}},
                    "required": ["metric"],
                    "additionalProperties": False,
                },
            },
        }
    ]

    def _run_session(sid: int) -> AgentSessionOutcome:
        session_traces: list[RequestTrace] = []
        t_sess_start = time.perf_counter()
        incident_code = f"INC-{1000 + sid}"
        metric_value = f"{14.2 + (sid % 5) * 0.3:.1f}"
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": (
                    f"[Session {sid}] Call `query_metric` with metric=\"p99_itl_ms\" "
                    "to inspect cluster latency before summarizing."
                ),
            },
        ]

        # Turn 1: Must emit a real tool_call for `query_metric`.
        res1 = _stream_chat_completion(
            base_url=base_url,
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            tools=tools,
            tool_choice=tool_choice,
        )
        tr1 = _trace_from_stream(
            workload="agent_multiturn",
            phase="turn1_tool_call",
            request_id=f"agent-s{sid}-t1",
            res=res1,
        )
        session_traces.append(tr1)
        if not res1.ok:
            return AgentSessionOutcome(
                session_id=sid,
                succeeded=False,
                failure_reason=f"turn1_http_error:{res1.error[:80]}",
                e2e_ms=(time.perf_counter() - t_sess_start) * 1000.0,
                meets_slo=False,
                traces=session_traces,
            )

        valid_tc, tc_err, tc = _validate_query_metric_call(res1.tool_calls)
        if not valid_tc or tc is None:
            return AgentSessionOutcome(
                session_id=sid,
                succeeded=False,
                failure_reason=tc_err,
                e2e_ms=(time.perf_counter() - t_sess_start) * 1000.0,
                meets_slo=False,
                traces=session_traces,
            )

        # Turn 2: Real `role="assistant"` (tool_calls) + `role="tool"` (tool_call_id) backfill.
        parsed_args = json.loads(tc["function"]["arguments"])
        tool_result = {
            "metric": parsed_args["metric"],
            "value_ms": float(metric_value),
            "graph_hit_rate": 0.96,
            "incident_code": incident_code,
        }
        messages.append(
            {
                "role": "assistant",
                "content": res1.content or None,
                "tool_calls": [tc],
            }
        )
        messages.append(
            {
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": json.dumps(tool_result),
            }
        )
        messages.append(
            {
                "role": "user",
                "content": (
                    "Using the tool result above, write one concise sentence containing "
                    "the exact incident_code and value_ms."
                ),
            }
        )
        res2 = _stream_chat_completion(
            base_url=base_url,
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            tools=tools,
            tool_choice="none",
        )
        tr2 = _trace_from_stream(
            workload="agent_multiturn",
            phase="turn2_final_answer",
            request_id=f"agent-s{sid}-t2",
            res=res2,
        )
        session_traces.append(tr2)
        sess_e2e_ms = (time.perf_counter() - t_sess_start) * 1000.0

        if not res2.ok:
            return AgentSessionOutcome(
                session_id=sid,
                succeeded=False,
                failure_reason=f"turn2_http_error:{res2.error[:80]}",
                e2e_ms=sess_e2e_ms,
                meets_slo=False,
                traces=session_traces,
            )

        final_text = res2.content.strip()
        if incident_code not in final_text or metric_value not in final_text:
            return AgentSessionOutcome(
                session_id=sid,
                succeeded=False,
                failure_reason="turn2_missing_tool_facts",
                e2e_ms=sess_e2e_ms,
                meets_slo=False,
                traces=session_traces,
            )

        turns_slo_ok = all(
            (t.ttft_ms <= slo_ttft_ms)
            and ((_percentile(t.itl_ms, 99.0) if t.itl_ms else t.tpot_ms) <= slo_itl_ms)
            for t in session_traces
        )
        return AgentSessionOutcome(
            session_id=sid,
            succeeded=True,
            failure_reason="",
            e2e_ms=sess_e2e_ms,
            meets_slo=turns_slo_ok and (sess_e2e_ms <= slo_session_e2e_ms),
            traces=session_traces,
        )

    t0 = time.perf_counter()
    outcomes: list[AgentSessionOutcome] = []
    with ThreadPoolExecutor(max_workers=max(1, sessions)) as pool:
        futs = [pool.submit(_run_session, i) for i in range(sessions)]
        for fut in as_completed(futs):
            outcomes.append(fut.result())
    wall_s = time.perf_counter() - t0

    traces = [t for o in outcomes for t in o.traces]
    summary = _summarize_traces(
        traces, wall_s=wall_s, slo_ttft_ms=slo_ttft_ms, slo_itl_ms=slo_itl_ms
    )
    succeeded_outcomes = [o for o in outcomes if o.succeeded]
    slo_passing_tasks = sum(1 for o in succeeded_outcomes if o.meets_slo)
    session_e2e_ms = [o.e2e_ms for o in succeeded_outcomes] or [o.e2e_ms for o in outcomes]
    failure_reasons: dict[str, int] = {}
    for o in outcomes:
        if not o.succeeded:
            failure_reasons[o.failure_reason] = failure_reasons.get(o.failure_reason, 0) + 1

    gpu_seconds_total = wall_s * max(1, num_gpus)
    summary["agent_tasks"] = {
        "total": len(outcomes),
        "succeeded": len(succeeded_outcomes),
        "failed": len(outcomes) - len(succeeded_outcomes),
        "success_rate": round(len(succeeded_outcomes) / max(len(outcomes), 1), 4),
        "slo_passing_tasks": slo_passing_tasks,
        "slo_session_e2e_limit_ms": slo_session_e2e_ms,
        "num_gpus": max(1, num_gpus),
        "gpu_seconds_total": round(gpu_seconds_total, 3),
        "gpu_seconds_per_successful_task": round(
            gpu_seconds_total / len(succeeded_outcomes), 3
        )
        if succeeded_outcomes
        else None,
        "failure_reasons": failure_reasons,
    }
    summary["agent_session_e2e_ms"] = {
        "mean": round(statistics.mean(session_e2e_ms), 2) if session_e2e_ms else 0.0,
        "p50": round(_percentile(session_e2e_ms, 50.0), 2),
        "p95": round(_percentile(session_e2e_ms, 95.0), 2),
        "p99": round(_percentile(session_e2e_ms, 99.0), 2),
    }
    return summary


def run_apc_cold_warm(
    *,
    base_url: str,
    model: str,
    warm_requests: int,
    max_tokens: int,
    slo_ttft_ms: float,
    slo_itl_ms: float,
) -> dict[str, Any]:
    """Measure Cold-prefix TTFT vs Warm-APC prefix reuse TTFT on a long shared prompt."""
    nonce = f"apc-run-{int(time.time() * 1000)}"
    shared_prefix = f"[Prefix Nonce {nonce}]\n" + _shared_agent_system_prompt(repeat_blocks=40)

    def _one(req_id: str, question: str) -> RequestTrace:
        res = _stream_chat_completion(
            base_url=base_url,
            model=model,
            messages=[
                {"role": "system", "content": shared_prefix},
                {"role": "user", "content": question},
            ],
            max_tokens=max_tokens,
        )
        return _trace_from_stream(
            workload="apc_cold_warm",
            phase="cold" if "cold" in req_id else "warm",
            request_id=req_id,
            res=res,
        )

    t0 = time.perf_counter()
    cold_trace = _one("apc-cold-0", "List the top 2 latency factors from the context.")
    warm_traces: list[RequestTrace] = []
    for i in range(max(1, warm_requests)):
        warm_traces.append(
            _one(
                f"apc-warm-{i}",
                f"Warm query #{i}: Summarize section {i % 10:02d} in one sentence.",
            )
        )
    wall_s = time.perf_counter() - t0
    warm_ttfts = [t.ttft_ms for t in warm_traces if t.ok]
    warm_mean_ttft = statistics.mean(warm_ttfts) if warm_ttfts else 0.0
    ttft_speedup = (
        round(cold_trace.ttft_ms / warm_mean_ttft, 3)
        if (cold_trace.ok and warm_mean_ttft > 0.0)
        else 0.0
    )
    summary = _summarize_traces(
        [cold_trace, *warm_traces],
        wall_s=wall_s,
        slo_ttft_ms=slo_ttft_ms,
        slo_itl_ms=slo_itl_ms,
    )
    summary["cold_ttft_ms"] = cold_trace.ttft_ms
    summary["warm_mean_ttft_ms"] = round(warm_mean_ttft, 2)
    summary["apc_ttft_speedup"] = ttft_speedup
    return summary


def run_bursty_arrivals(
    *,
    base_url: str,
    model: str,
    burst_size: int,
    waves: int,
    gap_s: float,
    max_tokens: int,
    slo_ttft_ms: float,
    slo_itl_ms: float,
) -> dict[str, Any]:
    """Run bimodal bursty arrival waves and measure tail TTFT, P99 ITL, and SLO Goodput."""
    sys_prompt = _shared_agent_system_prompt(repeat_blocks=8)

    def _one(wave: int, idx: int) -> RequestTrace:
        res = _stream_chat_completion(
            base_url=base_url,
            model=model,
            messages=[
                {"role": "system", "content": sys_prompt},
                {
                    "role": "user",
                    "content": (
                        f"[Wave {wave} Req {idx}] Explain why chunked prefill protects "
                        "decode P99 ITL during bursty arrivals in 3 bullet points."
                    ),
                },
            ],
            max_tokens=max_tokens,
        )
        return _trace_from_stream(
            workload="bursty_arrivals",
            phase=f"wave{wave}",
            request_id=f"burst-w{wave}-r{idx}",
            res=res,
        )

    t0 = time.perf_counter()
    traces: list[RequestTrace] = []
    with ThreadPoolExecutor(max_workers=max(1, burst_size * waves)) as pool:
        futs = []
        for w in range(max(1, waves)):
            for i in range(max(1, burst_size)):
                futs.append(pool.submit(_one, w, i))
            if w + 1 < waves and gap_s > 0.0:
                time.sleep(gap_s)
        for fut in as_completed(futs):
            traces.append(fut.result())
    wall_s = time.perf_counter() - t0
    return _summarize_traces(
        traces, wall_s=wall_s, slo_ttft_ms=slo_ttft_ms, slo_itl_ms=slo_itl_ms
    )


def format_comparison_markdown(reports: list[dict[str, Any]]) -> str:
    lines = [
        "| Engine | Mode | Model | Status | Workload | Out tok/s (src) | TTFT p50/p99 (ms) | P99 ITL (ms) | Goodput | Task Success / P95 E2E / GPU-s |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for rep in reports:
        eng = rep.get("engine", "unknown")
        mode = rep.get("config_mode", "unknown")
        model = rep.get("model", "unknown")
        status = rep.get("capability_status", "supported")
        if status != "supported":
            reason = str(rep.get("capability_gap_reason", "unsupported"))[:80]
            lines.append(
                f"| {eng} | {mode} | {model} | `capability_gap` | — | — | — | — | — | {reason} |"
            )
            continue
        for wl_name, wl in (rep.get("workloads") or {}).items():
            ttft = wl.get("ttft_ms", {})
            itl = wl.get("itl_ms", {})
            slo = wl.get("slo", {})
            tok_s = wl.get("output_tok_per_s")
            tok_src = wl.get("token_count_source", "missing_usage")
            tok_col = f"{tok_s:.1f} ({tok_src})" if tok_s is not None else f"N/A ({tok_src})"
            extra = "—"
            if "agent_tasks" in wl:
                at = wl["agent_tasks"]
                se = wl.get("agent_session_e2e_ms", {})
                gpu_s = at.get("gpu_seconds_per_successful_task")
                gpu_str = f"{gpu_s:.1f}s" if gpu_s is not None else "N/A"
                extra = (
                    f"{at.get('succeeded', 0)}/{at.get('total', 0)} "
                    f"(SLO {at.get('slo_passing_tasks', 0)}), "
                    f"P95 {se.get('p95', 0):.0f}ms, GPU {gpu_str}"
                )
            elif "apc_ttft_speedup" in wl:
                extra = f"{wl['apc_ttft_speedup']:.2f}x ({wl.get('cold_ttft_ms', 0):.0f}->{wl.get('warm_mean_ttft_ms', 0):.0f} ms)"
            lines.append(
                f"| {eng} | {mode} | {model} | `ok` | `{wl_name}` | "
                f"{tok_col} | "
                f"{ttft.get('p50', 0):.1f} / {ttft.get('p99', 0):.1f} | "
                f"{itl.get('p99', 0):.2f} | "
                f"{slo.get('goodput_fraction', 0) * 100:.1f}% | {extra} |"
            )
    return "\n".join(lines) + "\n"


def _resolve_served_model(base_url: str, requested: str) -> str:
    if requested and requested != "auto":
        return requested
    parsed = urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = (parsed.path.rstrip("/") or "") + "/models"
    conn_cls = (
        http.client.HTTPSConnection
        if parsed.scheme == "https"
        else http.client.HTTPConnection
    )
    conn = conn_cls(host, port, timeout=15.0)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        if resp.status == 200:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
            models = data.get("data") or []
            if models and isinstance(models[0], dict) and models[0].get("id"):
                return str(models[0]["id"])
    except (OSError, json.JSONDecodeError, http.client.HTTPException):
        return requested
    finally:
        conn.close()
    return requested


def main() -> int:
    parser = argparse.ArgumentParser(description="Fair competitive serving benchmark harness")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--engine", default="zstep", choices=("zstep", "vllm", "sglang"))
    parser.add_argument(
        "--mode",
        default="best_supported",
        choices=("same_settings", "best_supported"),
    )
    parser.add_argument("--model", required=False, default="auto")
    parser.add_argument("--policy-id", default="")
    parser.add_argument("--capability-gap", default="")
    parser.add_argument("--num-gpus", type=int, default=8)
    parser.add_argument("--agent-sessions", type=int, default=4)
    parser.add_argument("--tool-choice", default="required", choices=("auto", "required"))
    parser.add_argument("--apc-warm-requests", type=int, default=4)
    parser.add_argument("--burst-size", type=int, default=8)
    parser.add_argument("--burst-waves", type=int, default=2)
    parser.add_argument("--burst-gap-s", type=float, default=0.5)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--slo-ttft-ms", type=float, default=1500.0)
    parser.add_argument("--slo-itl-ms", type=float, default=50.0)
    parser.add_argument("--slo-session-e2e-ms", type=float, default=15000.0)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--compare", nargs="*", type=Path, default=None)
    args = parser.parse_args()

    if args.compare:
        loaded = [json.loads(p.read_text(encoding="utf-8")) for p in args.compare]
        print(format_comparison_markdown(loaded))
        return 0

    resolved_model = (
        args.model
        if args.capability_gap
        else _resolve_served_model(args.base_url, args.model)
    )

    report: dict[str, Any] = {
        "schema_version": "zstep.competitive_bench.v2",
        "timestamp": datetime.now(UTC).isoformat(),
        "engine": args.engine,
        "config_mode": args.mode,
        "model": resolved_model,
        "num_gpus": args.num_gpus,
        "policy_id": args.policy_id,
        "capability_status": "capability_gap" if args.capability_gap else "supported",
        "capability_gap_reason": args.capability_gap,
        "workloads": {},
    }

    if not args.capability_gap:
        report["workloads"]["agent_multiturn"] = run_agent_multiturn(
            base_url=args.base_url,
            model=resolved_model,
            sessions=args.agent_sessions,
            max_tokens=args.max_tokens,
            slo_ttft_ms=args.slo_ttft_ms,
            slo_itl_ms=args.slo_itl_ms,
            slo_session_e2e_ms=args.slo_session_e2e_ms,
            num_gpus=args.num_gpus,
            tool_choice=args.tool_choice,
        )
        report["workloads"]["apc_cold_warm"] = run_apc_cold_warm(
            base_url=args.base_url,
            model=resolved_model,
            warm_requests=args.apc_warm_requests,
            max_tokens=args.max_tokens,
            slo_ttft_ms=args.slo_ttft_ms,
            slo_itl_ms=args.slo_itl_ms,
        )
        report["workloads"]["bursty_arrivals"] = run_bursty_arrivals(
            base_url=args.base_url,
            model=resolved_model,
            burst_size=args.burst_size,
            waves=args.burst_waves,
            gap_s=args.burst_gap_s,
            max_tokens=args.max_tokens,
            slo_ttft_ms=args.slo_ttft_ms,
            slo_itl_ms=args.slo_itl_ms,
        )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(format_comparison_markdown([report]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
