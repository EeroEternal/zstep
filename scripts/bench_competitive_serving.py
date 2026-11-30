#!/usr/bin/env python3
# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""Fair competitive serving benchmark harness (zstep vs vLLM vs SGLang).

Covers three realistic production workloads over OpenAI-compatible streaming
``/v1/chat/completions``:
  1. ``agent_multiturn``: Multi-turn Agent tool-use sessions measuring TTFT,
     TPOT, P99 ITL, SLO Goodput, and end-to-end Agent turn completion time.
  2. ``apc_cold_warm``: Cold-prefix vs Warm-APC prefix reuse on a shared long
     system/repository context, measuring TTFT speedup and cache benefit.
  3. ``bursty_arrivals``: Bimodal burst arrival waves measuring tail TTFT,
     P99 ITL, throughput, and SLO Goodput under load spikes.

Supports paired fair comparison modes (``same_settings`` vs ``best_supported``)
and explicit ``capability_gap`` recording when a competing engine cannot run a
model/precision on the target hardware.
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
class RequestTrace:
    workload: str
    phase: str
    request_id: str
    ok: bool
    error: str = ""
    ttft_ms: float = 0.0
    e2e_ms: float = 0.0
    output_tokens: int = 0
    tpot_ms: float = 0.0
    itl_ms: list[float] = field(default_factory=list)
    p99_itl_ms: float = 0.0
    meets_slo: bool = False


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


def _stream_chat_completion(
    *,
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    temperature: float = 0.0,
    tools: list[dict[str, Any]] | None = None,
    timeout_s: float = 180.0,
) -> tuple[bool, str, str, float, float, int, list[float]]:
    """Send one streaming `/v1/chat/completions` request and record token timestamps."""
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
    }
    if tools:
        payload["tools"] = tools

    body = json.dumps(payload).encode("utf-8")
    conn_cls = (
        http.client.HTTPSConnection
        if parsed.scheme == "https"
        else http.client.HTTPConnection
    )
    conn = conn_cls(host, port, timeout=timeout_s)
    t_start = time.perf_counter()
    first_tok_t: float | None = None
    prev_tok_t: float | None = None
    itl_ms: list[float] = []
    chunks_text: list[str] = []
    out_tokens = 0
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
            return False, f"HTTP {resp.status}: {err_body}", "", 0.0, 0.0, 0, []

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
            choices = evt.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            piece = (
                delta.get("content")
                or delta.get("reasoning_content")
                or (json.dumps(delta.get("tool_calls")) if delta.get("tool_calls") else "")
            )
            if piece:
                now = time.perf_counter()
                if first_tok_t is None:
                    first_tok_t = now
                elif prev_tok_t is not None:
                    itl_ms.append((now - prev_tok_t) * 1000.0)
                prev_tok_t = now
                out_tokens += 1
                chunks_text.append(str(piece))

        t_end = time.perf_counter()
        ttft_ms = ((first_tok_t or t_end) - t_start) * 1000.0
        e2e_ms = (t_end - t_start) * 1000.0
        return True, "", "".join(chunks_text), ttft_ms, e2e_ms, out_tokens, itl_ms
    except Exception as exc:
        return False, str(exc), "", 0.0, (time.perf_counter() - t_start) * 1000.0, 0, []
    finally:
        conn.close()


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
    total_out_toks = sum(t.output_tokens for t in ok_traces)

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
        "output_tokens": total_out_toks,
        "output_tok_per_s": round(total_out_toks / max(wall_s, 1e-6), 2),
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
        "Follow exact JSON tool call schemas and produce concise, actionable answers.\n"
    )
    sections = [
        f"[Context Section {i:02d}] Subsystem trace summary: rank={i % 8}, "
        f"bucket_ladder=[1,2,4,8,16,32,64], kv_block_tokens=128, "
        f"prefill_chunk=2048, target_slo_ttft_ms=1500, target_slo_itl_ms=50.\n"
        for i in range(repeat_blocks)
    ]
    return base + "".join(sections)


def run_agent_multiturn(
    *,
    base_url: str,
    model: str,
    sessions: int,
    max_tokens: int,
    slo_ttft_ms: float,
    slo_itl_ms: float,
) -> dict[str, Any]:
    """Run concurrent 3-turn Agent sessions with shared prefix + tool feedback."""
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
                },
            },
        }
    ]

    def _run_session(sid: int) -> tuple[list[RequestTrace], float]:
        session_traces: list[RequestTrace] = []
        t_sess_start = time.perf_counter()
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": (
                    f"[Session {sid}] Turn 1: Inspect p99 ITL and graph hit rate for "
                    "the current TP8 deployment and suggest the first metric to query."
                ),
            },
        ]
        for turn in (1, 2, 3):
            ok, err, text, ttft, e2e, ntok, itl = _stream_chat_completion(
                base_url=base_url,
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                tools=tools if turn == 1 else None,
            )
            tpot = (e2e - ttft) / max(ntok - 1, 1) if (ok and ntok > 1) else 0.0
            session_traces.append(
                RequestTrace(
                    workload="agent_multiturn",
                    phase=f"turn{turn}",
                    request_id=f"agent-s{sid}-t{turn}",
                    ok=ok,
                    error=err,
                    ttft_ms=round(ttft, 3),
                    e2e_ms=round(e2e, 3),
                    output_tokens=ntok,
                    tpot_ms=round(tpot, 3),
                    itl_ms=itl,
                )
            )
            if not ok:
                break
            messages.append({"role": "assistant", "content": text[:400] or "Checked."})
            if turn == 1:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"[Session {sid}] Tool result: graph_hit_rate=0.96, "
                            "p99_itl_ms=14.2, bypassed_ops=0. Summarize the root cause."
                        ),
                    }
                )
            elif turn == 2:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"[Session {sid}] Turn 3: Provide a 2-sentence deployment "
                            "recommendation."
                        ),
                    }
                )
        return session_traces, (time.perf_counter() - t_sess_start) * 1000.0

    t0 = time.perf_counter()
    traces: list[RequestTrace] = []
    session_e2e_ms: list[float] = []
    with ThreadPoolExecutor(max_workers=max(1, sessions)) as pool:
        futs = [pool.submit(_run_session, i) for i in range(sessions)]
        for fut in as_completed(futs):
            s_traces, s_e2e = fut.result()
            traces.extend(s_traces)
            session_e2e_ms.append(s_e2e)
    wall_s = time.perf_counter() - t0
    summary = _summarize_traces(
        traces, wall_s=wall_s, slo_ttft_ms=slo_ttft_ms, slo_itl_ms=slo_itl_ms
    )
    summary["agent_session_e2e_ms"] = {
        "mean": round(statistics.mean(session_e2e_ms), 2) if session_e2e_ms else 0.0,
        "p50": round(_percentile(session_e2e_ms, 50.0), 2),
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
        ok, err, _txt, ttft, e2e, ntok, itl = _stream_chat_completion(
            base_url=base_url,
            model=model,
            messages=[
                {"role": "system", "content": shared_prefix},
                {"role": "user", "content": question},
            ],
            max_tokens=max_tokens,
        )
        tpot = (e2e - ttft) / max(ntok - 1, 1) if (ok and ntok > 1) else 0.0
        return RequestTrace(
            workload="apc_cold_warm",
            phase="cold" if "cold" in req_id else "warm",
            request_id=req_id,
            ok=ok,
            error=err,
            ttft_ms=round(ttft, 3),
            e2e_ms=round(e2e, 3),
            output_tokens=ntok,
            tpot_ms=round(tpot, 3),
            itl_ms=itl,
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
        ok, err, _txt, ttft, e2e, ntok, itl = _stream_chat_completion(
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
        tpot = (e2e - ttft) / max(ntok - 1, 1) if (ok and ntok > 1) else 0.0
        return RequestTrace(
            workload="bursty_arrivals",
            phase=f"wave{wave}",
            request_id=f"burst-w{wave}-r{idx}",
            ok=ok,
            error=err,
            ttft_ms=round(ttft, 3),
            e2e_ms=round(e2e, 3),
            output_tokens=ntok,
            tpot_ms=round(tpot, 3),
            itl_ms=itl,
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
        "| Engine | Mode | Model | Status | Workload | TTFT p50/p99 (ms) | TPOT mean (ms) | P99 ITL (ms) | Goodput | Agent E2E / APC Speedup |",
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
            tpot = wl.get("tpot_ms", {})
            itl = wl.get("itl_ms", {})
            slo = wl.get("slo", {})
            extra = "—"
            if "agent_session_e2e_ms" in wl:
                extra = f"{wl['agent_session_e2e_ms']['mean']:.1f} ms"
            elif "apc_ttft_speedup" in wl:
                extra = f"{wl['apc_ttft_speedup']:.2f}x ({wl.get('cold_ttft_ms', 0):.0f}->{wl.get('warm_mean_ttft_ms', 0):.0f} ms)"
            lines.append(
                f"| {eng} | {mode} | {model} | `ok` | `{wl_name}` | "
                f"{ttft.get('p50', 0):.1f} / {ttft.get('p99', 0):.1f} | "
                f"{tpot.get('mean', 0):.2f} | {itl.get('p99', 0):.2f} | "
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
    parser.add_argument("--agent-sessions", type=int, default=4)
    parser.add_argument("--apc-warm-requests", type=int, default=4)
    parser.add_argument("--burst-size", type=int, default=8)
    parser.add_argument("--burst-waves", type=int, default=2)
    parser.add_argument("--burst-gap-s", type=float, default=0.5)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--slo-ttft-ms", type=float, default=1500.0)
    parser.add_argument("--slo-itl-ms", type=float, default=50.0)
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
        "schema_version": "zstep.competitive_bench.v1",
        "timestamp": datetime.now(UTC).isoformat(),
        "engine": args.engine,
        "config_mode": args.mode,
        "model": resolved_model,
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
