#!/usr/bin/env python3
# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""Long-soak & resilience verification harness for `zstep serve` (#106 P0-C).

Pure-stdlib async harness exercising real serving stability release gates:
  - Mixed short & long-context concurrent streaming requests (anti-starvation / slot reuse)
  - APC prefix-reuse bursts interleaved with unique-prefix evictions
  - Intentional mid-stream SSE client disconnects (TCP close after 1-3 chunks)
  - Slow SSE consumers (backpressure / output queue pressure without wedging peers)
  - Periodic `/metrics` + `/livez` / `/health` / `/ready` scraping
  - Post-soak settle & zero-leak gate assertions:
      * `zstep:num_requests_running == 0`
      * `zstep:num_requests_waiting == 0`
      * `zstep:kv_cache_usage_perc <= max_idle_kv_usage`
      * `zstep:triton_recompilations_total` delta == 0
      * `failed_requests == 0` (excluding intentional disconnects)
      * `/health == 200` and `/ready == 200`

Usage:
  python3 scripts/soak_test_serving.py \\
    --base-url http://127.0.0.1:8000 \\
    --model deepseek-v4.1-flash \\
    --duration-seconds 300 \\
    --concurrency 16 \\
    --out /tmp/zstep_soak_report.json
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import random
import re
import sys
import time
from typing import Any
from urllib.parse import urlparse

SOAK_REPORT_SCHEMA_VERSION = "zstep.soak_report.v1"

_PROM_LINE_RE = re.compile(
    r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)"
    r"(?:\{(?P<labels>[^}]*)\})?\s+"
    r"(?P<value>[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|[+-]?Inf|NaN)\s*$"
)


def parse_prometheus_metrics(text: str) -> dict[str, float]:
    """Parse Prometheus text exposition into `{metric_key: float}`.

    Labeled metrics are keyed as ``name{labels}`` while unlabeled gauges/counters
    are keyed by ``name``.
    """
    parsed: dict[str, float] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m = _PROM_LINE_RE.match(line)
        if m is None:
            continue
        name = m.group("name")
        labels = m.group("labels")
        key = f"{name}{{{labels}}}" if labels else name
        try:
            parsed[key] = float(m.group("value"))
        except ValueError:
            continue
    return parsed


@dataclass(frozen=True)
class SoakConfig:
    base_url: str = "http://127.0.0.1:8000"
    admin_url: str = ""
    model: str = "deepseek-v4.1-flash"
    api_key: str = ""
    duration_seconds: float = 60.0
    max_requests: int = 0
    concurrency: int = 8
    seed: int = 20261201
    disconnect_ratio: float = 0.15
    slow_client_ratio: float = 0.10
    long_prompt_ratio: float = 0.25
    apc_reuse_ratio: float = 0.25
    slow_client_delay_ms: float = 25.0
    short_max_tokens: int = 32
    long_prompt_words: int = 512
    long_max_tokens: int = 64
    request_timeout_seconds: float = 120.0
    metrics_poll_interval_seconds: float = 2.0
    settle_seconds: float = 3.0
    max_idle_kv_usage: float = 0.001
    min_peak_kv_usage: float = 0.0
    allow_triton_recompilations: bool = False
    allow_preemptions: bool = True
    require_preemptions: bool = False
    verify_output_ownership: bool = False
    long_ignore_eos: bool = False

    @property
    def effective_admin_url(self) -> str:
        return self.admin_url.strip() or self.base_url


@dataclass
class RequestOutcome:
    scenario: str
    ok: bool
    intentional_disconnect: bool = False
    http_status: int = 0
    chunks_received: int = 0
    ttft_ms: float = 0.0
    e2el_ms: float = 0.0
    error: str = ""


@dataclass
class MetricsSnapshot:
    timestamp_s: float
    running: float = 0.0
    waiting: float = 0.0
    kv_cache_usage_perc: float = 0.0
    preemptions_total: float = 0.0
    triton_recompilations_total: float = 0.0
    outcomes_finished: float = 0.0
    outcomes_cancelled: float = 0.0
    outcomes_overloaded: float = 0.0
    outcomes_failed: float = 0.0
    kv_ledger_free: float = 0.0
    kv_ledger_private: float = 0.0
    kv_ledger_shared: float = 0.0
    kv_ledger_draining: float = 0.0
    kv_ledger_quarantined: float = 0.0
    livez_status: int = 0
    health_status: int = 0
    ready_status: int = 0


@dataclass
class SoakGateEvaluation:
    passed: bool
    failures: list[str] = field(default_factory=list)


def _snapshot_from_metrics(
    ts: float,
    metrics: dict[str, float],
    *,
    livez_status: int,
    health_status: int,
    ready_status: int,
) -> MetricsSnapshot:
    return MetricsSnapshot(
        timestamp_s=ts,
        running=metrics.get("zstep:num_requests_running", 0.0),
        waiting=metrics.get("zstep:num_requests_waiting", 0.0),
        kv_cache_usage_perc=metrics.get("zstep:kv_cache_usage_perc", 0.0),
        preemptions_total=metrics.get("zstep:num_preemptions_total", 0.0),
        triton_recompilations_total=metrics.get("zstep:triton_recompilations_total", 0.0),
        outcomes_finished=metrics.get('zstep:request_outcomes_total{outcome="finished"}', 0.0),
        outcomes_cancelled=metrics.get('zstep:request_outcomes_total{outcome="cancelled"}', 0.0),
        outcomes_overloaded=metrics.get(
            'zstep:request_outcomes_total{outcome="rejected_overloaded"}', 0.0
        ),
        outcomes_failed=metrics.get('zstep:request_outcomes_total{outcome="failed"}', 0.0),
        kv_ledger_free=metrics.get('zstep:kv_ledger_pages{state="free"}', 0.0),
        kv_ledger_private=metrics.get('zstep:kv_ledger_pages{state="private"}', 0.0),
        kv_ledger_shared=metrics.get('zstep:kv_ledger_pages{state="shared"}', 0.0),
        kv_ledger_draining=metrics.get('zstep:kv_ledger_pages{state="draining"}', 0.0),
        kv_ledger_quarantined=metrics.get('zstep:kv_ledger_pages{state="quarantined"}', 0.0),
        livez_status=livez_status,
        health_status=health_status,
        ready_status=ready_status,
    )


def evaluate_soak_gates(
    *,
    cfg: SoakConfig,
    outcomes: list[RequestOutcome],
    baseline_snapshot: MetricsSnapshot,
    final_snapshot: MetricsSnapshot,
    peak_running: float,
    peak_kv_usage: float,
) -> SoakGateEvaluation:
    """Evaluate P0-C zero-leak and resilience release gates."""
    failures: list[str] = []
    unexpected_failures = [
        o for o in outcomes if not o.ok and not o.intentional_disconnect
    ]
    if unexpected_failures:
        sample = "; ".join(
            f"{o.scenario}(status={o.http_status},err={o.error})"
            for o in unexpected_failures[:5]
        )
        failures.append(
            f"unexpected_request_failures={len(unexpected_failures)} (sample: {sample})"
        )
    if not outcomes:
        failures.append("zero_requests_executed")
    if final_snapshot.livez_status != 200:
        failures.append(f"final_livez_status={final_snapshot.livez_status} != 200")
    if final_snapshot.health_status != 200:
        failures.append(f"final_health_status={final_snapshot.health_status} != 200")
    if final_snapshot.ready_status != 200:
        failures.append(f"final_ready_status={final_snapshot.ready_status} != 200")
    if final_snapshot.running > 0.0:
        failures.append(f"leaked_running_requests={final_snapshot.running}")
    if final_snapshot.waiting > 0.0:
        failures.append(f"leaked_waiting_requests={final_snapshot.waiting}")
    if final_snapshot.kv_cache_usage_perc > cfg.max_idle_kv_usage:
        failures.append(
            f"leaked_idle_kv_cache_usage={final_snapshot.kv_cache_usage_perc:.6f} "
            f"> {cfg.max_idle_kv_usage:.6f}"
        )
    if final_snapshot.kv_ledger_private > 0.0:
        failures.append(f"leaked_kv_ledger_private_pages={final_snapshot.kv_ledger_private}")
    if final_snapshot.kv_ledger_draining > 0.0:
        failures.append(f"leaked_kv_ledger_draining_pages={final_snapshot.kv_ledger_draining}")
    if final_snapshot.kv_ledger_quarantined > 0.0:
        failures.append(
            f"kv_ledger_quarantined_pages={final_snapshot.kv_ledger_quarantined}"
        )
    recomp_delta = (
        final_snapshot.triton_recompilations_total
        - baseline_snapshot.triton_recompilations_total
    )
    if not cfg.allow_triton_recompilations and recomp_delta > 0.0:
        failures.append(f"triton_recompilations_delta={recomp_delta}")
    preempt_delta = final_snapshot.preemptions_total - baseline_snapshot.preemptions_total
    if not cfg.allow_preemptions and preempt_delta > 0.0:
        failures.append(f"preemptions_delta={preempt_delta}")
    if cfg.require_preemptions and preempt_delta <= 0.0:
        failures.append(f"expected_preemptions_gt_0_got={preempt_delta}")
    if cfg.min_peak_kv_usage > 0.0 and peak_kv_usage < cfg.min_peak_kv_usage:
        failures.append(
            f"peak_kv_usage={peak_kv_usage:.6f} < min_peak_kv_usage={cfg.min_peak_kv_usage:.6f}"
        )
    failed_metric_delta = (
        final_snapshot.outcomes_failed - baseline_snapshot.outcomes_failed
    )
    if failed_metric_delta > 0.0:
        failures.append(f"server_failed_outcomes_delta={failed_metric_delta}")
    _ = peak_running
    return SoakGateEvaluation(passed=not failures, failures=failures)


async def _http_get(
    url: str,
    *,
    timeout_s: float = 10.0,
    headers: dict[str, str] | None = None,
) -> tuple[int, str]:
    parsed = urlparse(url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"
    ssl_flag = parsed.scheme == "https"
    reader, writer = await asyncio.wait_for(
        asyncio.open_connection(host, port, ssl=ssl_flag),
        timeout=timeout_s,
    )
    try:
        hdrs = {"Host": f"{host}:{port}", "Connection": "close"}
        if headers:
            hdrs.update(headers)
        req_lines = [f"GET {path} HTTP/1.1"] + [f"{k}: {v}" for k, v in hdrs.items()]
        writer.write(("\r\n".join(req_lines) + "\r\n\r\n").encode("utf-8"))
        await writer.drain()
        raw = await asyncio.wait_for(reader.read(), timeout=timeout_s)
    finally:
        writer.close()
        await writer.wait_closed()
    head, _, body = raw.partition(b"\r\n\r\n")
    status_line = head.split(b"\r\n", 1)[0].decode("latin-1", errors="replace")
    parts = status_line.split()
    status = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0
    return status, body.decode("utf-8", errors="replace")


async def scrape_snapshot(cfg: SoakConfig) -> MetricsSnapshot:
    admin = cfg.effective_admin_url.rstrip("/")
    auth_hdr = {"Authorization": f"Bearer {cfg.api_key}"} if cfg.api_key else None
    livez_status, _ = await _http_get(f"{admin}/livez")
    health_status, _ = await _http_get(f"{admin}/health")
    ready_status, _ = await _http_get(f"{admin}/ready")
    metrics_status, metrics_text = await _http_get(f"{admin}/metrics", headers=auth_hdr)
    parsed = parse_prometheus_metrics(metrics_text) if metrics_status == 200 else {}
    return _snapshot_from_metrics(
        time.time(),
        parsed,
        livez_status=livez_status,
        health_status=health_status,
        ready_status=ready_status,
    )


def _build_prompt(
    scenario: str, cfg: SoakConfig, rng: random.Random, seq_idx: int
) -> tuple[str, int, str]:
    if scenario == "long_context":
        # Unique long prompt to pressure KV allocation & avoid accidental APC hits
        filler = " ".join(f"ctx{seq_idx}_{i % 97}" for i in range(cfg.long_prompt_words))
        return (
            f"Summarize this unique log stream ({seq_idx}) in two sentences:\n{filler}",
            cfg.long_max_tokens,
            "",
        )
    if scenario == "apc_prefix_reuse":
        # Shared system/document prefix across 4 buckets to exercise APC hits + evictions
        bucket = seq_idx % 4
        shared = " ".join(f"shared_doc_{bucket}_tok_{i % 64}" for i in range(256))
        return (
            f"{shared}\nQuestion {seq_idx}: What is the key takeaway?",
            cfg.short_max_tokens,
            "",
        )
    if cfg.verify_output_ownership:
        tag = f"OWN_TAG_{seq_idx:06d}"
        return (
            f"Echo ONLY this exact token and nothing else: {tag}",
            cfg.short_max_tokens,
            tag,
        )
    return (
        f"Request {seq_idx}: compute {10 + (seq_idx % 89)} + {rng.randint(1, 50)} briefly.",
        cfg.short_max_tokens,
        "",
    )


def _choose_scenario(cfg: SoakConfig, rng: random.Random) -> str:
    r = rng.random()
    c1 = cfg.disconnect_ratio
    c2 = c1 + cfg.slow_client_ratio
    c3 = c2 + cfg.long_prompt_ratio
    c4 = c3 + cfg.apc_reuse_ratio
    if r < c1:
        return "mid_stream_disconnect"
    if r < c2:
        return "slow_client"
    if r < c3:
        return "long_context"
    if r < c4:
        return "apc_prefix_reuse"
    return "short_chat"


async def _run_streaming_chat(
    cfg: SoakConfig,
    scenario: str,
    rng: random.Random,
    seq_idx: int,
) -> RequestOutcome:
    t0 = time.perf_counter()
    prompt, max_tokens, expected_substr = _build_prompt(scenario, cfg, rng, seq_idx)
    payload: dict[str, Any] = {
        "model": cfg.model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
    }
    if cfg.long_ignore_eos and scenario == "long_context":
        payload["ignore_eos"] = True
    body_bytes = json.dumps(payload).encode("utf-8")
    parsed = urlparse(cfg.base_url.rstrip("/") + "/v1/chat/completions")
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = parsed.path or "/v1/chat/completions"
    ssl_flag = parsed.scheme == "https"

    disconnect_after = rng.randint(1, 3) if scenario == "mid_stream_disconnect" else 0
    slow_delay_s = cfg.slow_client_delay_ms / 1000.0 if scenario == "slow_client" else 0.0

    try:
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(host, port, ssl=ssl_flag),
            timeout=cfg.request_timeout_seconds,
        )
    except Exception as exc:
        return RequestOutcome(
            scenario=scenario,
            ok=False,
            e2el_ms=(time.perf_counter() - t0) * 1000.0,
            error=f"connect_error:{type(exc).__name__}:{exc}",
        )

    http_status = 0
    chunks = 0
    ttft_ms = 0.0
    saw_done = False
    collected_text: list[str] = []
    try:
        hdrs = [
            f"POST {path} HTTP/1.1",
            f"Host: {host}:{port}",
            "Content-Type: application/json",
            f"Content-Length: {len(body_bytes)}",
            "Accept: text/event-stream",
            "Connection: close",
        ]
        if cfg.api_key:
            hdrs.append(f"Authorization: Bearer {cfg.api_key}")
        writer.write(("\r\n".join(hdrs) + "\r\n\r\n").encode("utf-8") + body_bytes)
        await writer.drain()

        status_line = await asyncio.wait_for(
            reader.readline(), timeout=cfg.request_timeout_seconds
        )
        parts = status_line.decode("latin-1", errors="replace").split()
        http_status = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0
        # Drain HTTP headers
        while True:
            hline = await asyncio.wait_for(
                reader.readline(), timeout=cfg.request_timeout_seconds
            )
            if hline in (b"\r\n", b"\n", b""):
                break
        if http_status != 200:
            err_body = await asyncio.wait_for(reader.read(512), timeout=5.0)
            return RequestOutcome(
                scenario=scenario,
                ok=False,
                http_status=http_status,
                e2el_ms=(time.perf_counter() - t0) * 1000.0,
                error=f"http_{http_status}:{err_body.decode('utf-8', errors='replace').strip()}",
            )

        while True:
            raw_line = await asyncio.wait_for(
                reader.readline(), timeout=cfg.request_timeout_seconds
            )
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                saw_done = True
                break
            chunks += 1
            if expected_substr:
                with contextlib.suppress(Exception):
                    evt = json.loads(data)
                    delta = ((evt.get("choices") or [{}])[0]).get("delta") or {}
                    if delta.get("content"):
                        collected_text.append(str(delta["content"]))
            if chunks == 1:
                ttft_ms = (time.perf_counter() - t0) * 1000.0
            if disconnect_after > 0 and chunks >= disconnect_after:
                return RequestOutcome(
                    scenario=scenario,
                    ok=True,
                    intentional_disconnect=True,
                    http_status=http_status,
                    chunks_received=chunks,
                    ttft_ms=ttft_ms,
                    e2el_ms=(time.perf_counter() - t0) * 1000.0,
                )
            if slow_delay_s > 0.0:
                await asyncio.sleep(slow_delay_s)

        if disconnect_after > 0:
            # Stream completed faster than disconnect_after chunks — still valid
            return RequestOutcome(
                scenario=scenario,
                ok=True,
                intentional_disconnect=True,
                http_status=http_status,
                chunks_received=chunks,
                ttft_ms=ttft_ms,
                e2el_ms=(time.perf_counter() - t0) * 1000.0,
            )
        ok = saw_done and chunks > 0
        err_msg = "" if ok else f"incomplete_stream(chunks={chunks},saw_done={saw_done})"
        if ok and expected_substr:
            full_reply = "".join(collected_text)
            if expected_substr not in full_reply:
                ok = False
                err_msg = (
                    f"output_ownership_mismatch(expected={expected_substr!r},reply={full_reply[:80]!r})"
                )
        return RequestOutcome(
            scenario=scenario,
            ok=ok,
            http_status=http_status,
            chunks_received=chunks,
            ttft_ms=ttft_ms,
            e2el_ms=(time.perf_counter() - t0) * 1000.0,
            error=err_msg,
        )
    except Exception as exc:
        return RequestOutcome(
            scenario=scenario,
            ok=False,
            http_status=http_status,
            chunks_received=chunks,
            ttft_ms=ttft_ms,
            e2el_ms=(time.perf_counter() - t0) * 1000.0,
            error=f"stream_error:{type(exc).__name__}:{exc}",
        )
    finally:
        writer.close()
        with contextlib.suppress(Exception):
            await writer.wait_closed()


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


async def run_soak(cfg: SoakConfig) -> dict[str, Any]:
    """Execute the full soak test and return a structured `zstep.soak_report.v1` dict."""
    baseline = await scrape_snapshot(cfg)
    outcomes: list[RequestOutcome] = []
    snapshots: list[MetricsSnapshot] = [baseline]
    stop_event = asyncio.Event()
    seq_counter = 0
    start_ts = time.perf_counter()
    deadline = start_ts + max(0.1, cfg.duration_seconds)

    async def _metrics_poller() -> None:
        while not stop_event.is_set():
            try:
                await asyncio.wait_for(
                    stop_event.wait(), timeout=cfg.metrics_poll_interval_seconds
                )
            except TimeoutError:
                with contextlib.suppress(Exception):
                    snapshots.append(await scrape_snapshot(cfg))

    async def _worker(worker_id: int) -> None:
        nonlocal seq_counter
        rng = random.Random(cfg.seed + worker_id * 1009)
        while True:
            if cfg.max_requests > 0 and seq_counter >= cfg.max_requests:
                break
            if cfg.max_requests == 0 and time.perf_counter() >= deadline:
                break
            seq_idx = seq_counter
            seq_counter += 1
            scenario = _choose_scenario(cfg, rng)
            outcome = await _run_streaming_chat(cfg, scenario, rng, seq_idx)
            outcomes.append(outcome)

    poller_task = asyncio.create_task(_metrics_poller())
    try:
        workers = [asyncio.create_task(_worker(i)) for i in range(max(1, cfg.concurrency))]
        await asyncio.gather(*workers)
    finally:
        stop_event.set()
        await poller_task

    if cfg.settle_seconds > 0.0:
        await asyncio.sleep(cfg.settle_seconds)
    final_snapshot = await scrape_snapshot(cfg)
    snapshots.append(final_snapshot)

    elapsed_s = time.perf_counter() - start_ts
    peak_running = max((s.running for s in snapshots), default=0.0)
    peak_kv_usage = max((s.kv_cache_usage_perc for s in snapshots), default=0.0)
    gate_eval = evaluate_soak_gates(
        cfg=cfg,
        outcomes=outcomes,
        baseline_snapshot=baseline,
        final_snapshot=final_snapshot,
        peak_running=peak_running,
        peak_kv_usage=peak_kv_usage,
    )

    by_scenario: dict[str, dict[str, int]] = {}
    for o in outcomes:
        entry = by_scenario.setdefault(
            o.scenario, {"total": 0, "ok": 0, "failed": 0, "intentional_disconnect": 0}
        )
        entry["total"] += 1
        if o.intentional_disconnect:
            entry["intentional_disconnect"] += 1
        elif o.ok:
            entry["ok"] += 1
        else:
            entry["failed"] += 1

    completed_ttft = [o.ttft_ms for o in outcomes if o.ok and not o.intentional_disconnect and o.ttft_ms > 0]
    completed_e2el = [o.e2el_ms for o in outcomes if o.ok and not o.intentional_disconnect]

    return {
        "schema_version": SOAK_REPORT_SCHEMA_VERSION,
        "passed": gate_eval.passed,
        "gate_failures": gate_eval.failures,
        "elapsed_seconds": round(elapsed_s, 3),
        "config": asdict(cfg),
        "summary": {
            "total_requests": len(outcomes),
            "completed_ok": sum(1 for o in outcomes if o.ok and not o.intentional_disconnect),
            "intentional_disconnects": sum(1 for o in outcomes if o.intentional_disconnect),
            "unexpected_failures": sum(1 for o in outcomes if not o.ok and not o.intentional_disconnect),
            "peak_running": peak_running,
            "peak_kv_cache_usage_perc": round(peak_kv_usage, 6),
            "preemptions_delta": round(
                final_snapshot.preemptions_total - baseline.preemptions_total, 2
            ),
            "ttft_p50_ms": round(_percentile(completed_ttft, 50.0), 2),
            "ttft_p99_ms": round(_percentile(completed_ttft, 99.0), 2),
            "e2el_p50_ms": round(_percentile(completed_e2el, 50.0), 2),
            "e2el_p99_ms": round(_percentile(completed_e2el, 99.0), 2),
            "by_scenario": by_scenario,
        },
        "baseline_metrics": asdict(baseline),
        "final_metrics": asdict(final_snapshot),
    }


def _parse_args(argv: list[str] | None = None) -> tuple[SoakConfig, str]:
    parser = argparse.ArgumentParser(description="Long-soak resilience harness for zstep serve")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--admin-url", default="")
    parser.add_argument("--model", default="deepseek-v4.1-flash")
    parser.add_argument("--api-key", default="")
    parser.add_argument("--duration-seconds", type=float, default=60.0)
    parser.add_argument("--max-requests", type=int, default=0)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--disconnect-ratio", type=float, default=0.15)
    parser.add_argument("--slow-client-ratio", type=float, default=0.10)
    parser.add_argument("--long-prompt-ratio", type=float, default=0.25)
    parser.add_argument("--apc-reuse-ratio", type=float, default=0.25)
    parser.add_argument("--slow-client-delay-ms", type=float, default=25.0)
    parser.add_argument("--short-max-tokens", type=int, default=32)
    parser.add_argument("--long-prompt-words", type=int, default=512)
    parser.add_argument("--long-max-tokens", type=int, default=64)
    parser.add_argument("--request-timeout-seconds", type=float, default=120.0)
    parser.add_argument("--metrics-poll-interval-seconds", type=float, default=2.0)
    parser.add_argument("--settle-seconds", type=float, default=3.0)
    parser.add_argument("--max-idle-kv-usage", type=float, default=0.001)
    parser.add_argument("--min-peak-kv-usage", type=float, default=0.0)
    parser.add_argument("--allow-triton-recompilations", action="store_true")
    parser.add_argument("--disallow-preemptions", action="store_true")
    parser.add_argument("--require-preemptions", action="store_true")
    parser.add_argument("--verify-output-ownership", action="store_true")
    parser.add_argument(
        "--long-ignore-eos",
        action="store_true",
        help="Set ignore_eos=true on long_context requests to sustain multi-page decode growth",
    )
    parser.add_argument("--out", default="", help="Optional JSON report output path")
    args = parser.parse_args(argv)
    cfg = SoakConfig(
        base_url=args.base_url,
        admin_url=args.admin_url,
        model=args.model,
        api_key=args.api_key,
        duration_seconds=args.duration_seconds,
        max_requests=args.max_requests,
        concurrency=args.concurrency,
        seed=args.seed,
        disconnect_ratio=args.disconnect_ratio,
        slow_client_ratio=args.slow_client_ratio,
        long_prompt_ratio=args.long_prompt_ratio,
        apc_reuse_ratio=args.apc_reuse_ratio,
        slow_client_delay_ms=args.slow_client_delay_ms,
        short_max_tokens=args.short_max_tokens,
        long_prompt_words=args.long_prompt_words,
        long_max_tokens=args.long_max_tokens,
        request_timeout_seconds=args.request_timeout_seconds,
        metrics_poll_interval_seconds=args.metrics_poll_interval_seconds,
        settle_seconds=args.settle_seconds,
        max_idle_kv_usage=args.max_idle_kv_usage,
        min_peak_kv_usage=args.min_peak_kv_usage,
        allow_triton_recompilations=bool(args.allow_triton_recompilations),
        allow_preemptions=not bool(args.disallow_preemptions),
        require_preemptions=bool(args.require_preemptions),
        verify_output_ownership=bool(args.verify_output_ownership),
        long_ignore_eos=bool(args.long_ignore_eos),
    )
    return cfg, args.out


def main(argv: list[str] | None = None) -> int:
    cfg, out_path = _parse_args(argv)
    report = asyncio.run(run_soak(cfg))
    if out_path:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    s = report["summary"]
    status = "PASS" if report["passed"] else "FAIL"
    print(
        f"[zstep-soak] {status} total={s['total_requests']} ok={s['completed_ok']} "
        f"disconnects={s['intentional_disconnects']} failures={s['unexpected_failures']} "
        f"peak_running={s['peak_running']:.0f} peak_kv={s['peak_kv_cache_usage_perc']:.4f} "
        f"final_kv={report['final_metrics']['kv_cache_usage_perc']:.4f} "
        f"preemptions={s['preemptions_delta']:.0f} "
        f"ledger_idle=(free={report['final_metrics']['kv_ledger_free']:.0f},"
        f"priv={report['final_metrics']['kv_ledger_private']:.0f},"
        f"shared={report['final_metrics']['kv_ledger_shared']:.0f},"
        f"drain={report['final_metrics']['kv_ledger_draining']:.0f},"
        f"quar={report['final_metrics']['kv_ledger_quarantined']:.0f}) "
        f"ttft_p99={s['ttft_p99_ms']}ms e2el_p99={s['e2el_p99_ms']}ms"
    )
    if not report["passed"]:
        for reason in report["gate_failures"]:
            print(f"  GATE_FAIL: {reason}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
