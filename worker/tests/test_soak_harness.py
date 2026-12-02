# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""Offline unit tests for `scripts/soak_test_serving.py` (#106 P0-C)."""

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import json
from pathlib import Path

_SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "soak_test_serving.py"


def _load_soak_module():
    spec = importlib.util.spec_from_file_location("soak_test_serving", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_parse_prometheus_metrics():
    mod = _load_soak_module()
    sample = """
# HELP zstep:num_requests_running Active sequences
# TYPE zstep:num_requests_running gauge
zstep:num_requests_running 3
zstep:num_requests_waiting 1
zstep:kv_cache_usage_perc 0.125
zstep:triton_recompilations_total 0
zstep:request_outcomes_total{outcome="finished"} 42
zstep:request_outcomes_total{outcome="cancelled"} 5
zstep:request_outcomes_total{outcome="failed"} 0
"""
    parsed = mod.parse_prometheus_metrics(sample)
    assert parsed["zstep:num_requests_running"] == 3.0
    assert parsed["zstep:num_requests_waiting"] == 1.0
    assert parsed["zstep:kv_cache_usage_perc"] == 0.125
    assert parsed['zstep:request_outcomes_total{outcome="finished"}'] == 42.0
    assert parsed['zstep:request_outcomes_total{outcome="cancelled"}'] == 5.0
    assert parsed['zstep:request_outcomes_total{outcome="failed"}'] == 0.0


def test_evaluate_soak_gates_fails_closed_on_leaks_and_recompilations():
    mod = _load_soak_module()
    cfg = mod.SoakConfig(max_idle_kv_usage=0.001, allow_triton_recompilations=False)
    baseline = mod.MetricsSnapshot(
        timestamp_s=1.0,
        triton_recompilations_total=0.0,
        livez_status=200,
        health_status=200,
        ready_status=200,
    )
    leaked = mod.MetricsSnapshot(
        timestamp_s=10.0,
        running=1.0,
        waiting=2.0,
        kv_cache_usage_perc=0.05,
        triton_recompilations_total=1.0,
        outcomes_failed=1.0,
        kv_ledger_private=2.0,
        kv_ledger_draining=1.0,
        kv_ledger_quarantined=1.0,
        livez_status=200,
        health_status=503,
        ready_status=503,
    )
    outcomes = [
        mod.RequestOutcome(scenario="short_chat", ok=True, http_status=200, chunks_received=4),
        mod.RequestOutcome(
            scenario="mid_stream_disconnect",
            ok=True,
            intentional_disconnect=True,
            http_status=200,
            chunks_received=2,
        ),
    ]
    res = mod.evaluate_soak_gates(
        cfg=cfg,
        outcomes=outcomes,
        baseline_snapshot=baseline,
        final_snapshot=leaked,
        peak_running=4.0,
        peak_kv_usage=0.5,
    )
    assert res.passed is False
    joined = "\n".join(res.failures)
    assert "leaked_running_requests" in joined
    assert "leaked_waiting_requests" in joined
    assert "leaked_idle_kv_cache_usage" in joined
    assert "leaked_kv_ledger_private_pages" in joined
    assert "leaked_kv_ledger_draining_pages" in joined
    assert "kv_ledger_quarantined_pages" in joined
    assert "triton_recompilations_delta" in joined
    assert "final_health_status=503" in joined
    assert "final_ready_status=503" in joined
    assert "server_failed_outcomes_delta" in joined


def test_run_soak_end_to_end_against_mock_sse_server():
    mod = _load_soak_module()

    async def _run():
        state = {"active": 0, "finished": 0, "cancelled": 0}

        async def _handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
            try:
                req_line = await reader.readline()
                if not req_line:
                    return
                parts = req_line.decode("latin-1").split()
                method, path = parts[0], parts[1]
                content_len = 0
                while True:
                    hdr = await reader.readline()
                    if hdr in (b"\r\n", b"\n", b""):
                        break
                    if hdr.lower().startswith(b"content-length:"):
                        content_len = int(hdr.split(b":", 1)[1].strip())
                if content_len > 0:
                    await reader.readexactly(content_len)

                if method == "GET" and path in ("/livez", "/health", "/ready"):
                    body = b'{"status":"ok"}'
                    writer.write(
                        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                        + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()
                        + body
                    )
                    await writer.drain()
                    return

                if method == "GET" and path == "/metrics":
                    kv = 0.25 if state["active"] > 0 else 0.0
                    body = (
                        f"zstep:num_requests_running {state['active']}\n"
                        f"zstep:num_requests_waiting 0\n"
                        f"zstep:kv_cache_usage_perc {kv}\n"
                        f"zstep:num_preemptions_total 0\n"
                        f"zstep:triton_recompilations_total 0\n"
                        f'zstep:request_outcomes_total{{outcome="finished"}} {state["finished"]}\n'
                        f'zstep:request_outcomes_total{{outcome="cancelled"}} {state["cancelled"]}\n'
                        f'zstep:request_outcomes_total{{outcome="failed"}} 0\n'
                    ).encode()
                    writer.write(
                        b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\n"
                        + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()
                        + body
                    )
                    await writer.drain()
                    return

                if method == "POST" and path == "/v1/chat/completions":
                    state["active"] += 1
                    try:
                        writer.write(
                            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                            b"Connection: close\r\n\r\n"
                        )
                        await writer.drain()
                        for tok_idx in range(4):
                            chunk = json.dumps(
                                {"choices": [{"delta": {"content": f"t{tok_idx}"}}]}
                            )
                            writer.write(f"data: {chunk}\n\n".encode())
                            await writer.drain()
                            await asyncio.sleep(0.002)
                        writer.write(b"data: [DONE]\n\n")
                        await writer.drain()
                        state["finished"] += 1
                    except (ConnectionResetError, BrokenPipeError):
                        state["cancelled"] += 1
                    finally:
                        state["active"] -= 1
                    return
            finally:
                writer.close()
                with contextlib.suppress(Exception):
                    await writer.wait_closed()

        server = await asyncio.start_server(_handle, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        try:
            cfg = mod.SoakConfig(
                base_url=f"http://127.0.0.1:{port}",
                model="test-model",
                max_requests=20,
                concurrency=4,
                disconnect_ratio=0.25,
                slow_client_ratio=0.15,
                long_prompt_ratio=0.20,
                apc_reuse_ratio=0.20,
                slow_client_delay_ms=2.0,
                long_prompt_words=32,
                metrics_poll_interval_seconds=0.05,
                settle_seconds=0.05,
            )
            return await mod.run_soak(cfg)
        finally:
            server.close()
            await server.wait_closed()

    report = asyncio.run(_run())
    assert report["schema_version"] == mod.SOAK_REPORT_SCHEMA_VERSION
    assert report["passed"] is True, report["gate_failures"]
    assert report["summary"]["total_requests"] == 20
    assert report["summary"]["unexpected_failures"] == 0
    assert report["summary"]["intentional_disconnects"] >= 1
    assert report["final_metrics"]["running"] == 0.0
    assert report["final_metrics"]["kv_cache_usage_perc"] == 0.0
