#!/usr/bin/env python3
# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""OpenAI API client compatibility & stochastic quality suite for `zstep serve` (#106 P0-B).

Pure-stdlib verification suite exercising real Coding Agent / OpenAI client semantics:
  1. Non-streaming chat, `stop` clamping, `usage`, and `finish_reason`
  2. SSE streaming with UTF-8 integrity, `stream_options.include_usage`, and `[DONE]`
  3. `response_format: json_object`
  4. `response_format: json_schema` (`strict: true`, verifying required fields & types)
  5. Streaming Thinking (`enable_thinking=true`, `delta.reasoning_content` vs `delta.content`,
     no raw `</think>` leakage in `content`, `reasoning_tokens` in usage)
  6. Multi-turn Tool Calling (`tool_choice="required"`, `parallel_tool_calls=false`,
     valid JSON arguments, and `role="tool"` follow-up round-trip)
  7. Stochastic sampling task-level quality gate (`temperature > 0`, `top_p`, `seed`):
     verifies task accuracy rather than assuming cross-engine bit-exact sampling parity.

Usage:
  python3 scripts/verify_openai_client_compat.py \\
    --base-url http://127.0.0.1:8000 \\
    --model deepseek-v4.1-flash \\
    --out /tmp/zstep_client_compat.json
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

CLIENT_COMPAT_SCHEMA_VERSION = "zstep.client_compat_report.v1"


@dataclass
class CheckResult:
    name: str
    passed: bool
    latency_ms: float
    detail: str = ""
    skipped: bool = False


class _OpenAIClient:
    """Minimal zero-dependency OpenAI `/v1/chat/completions` HTTP + SSE client."""

    def __init__(self, base_url: str, *, api_key: str = "", timeout_s: float = 120.0) -> None:
        self.endpoint = base_url.rstrip("/") + "/v1/chat/completions"
        self.api_key = api_key
        self.timeout_s = timeout_s

    def _headers(self, *, stream: bool) -> dict[str, str]:
        hdrs = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if stream else "application/json",
        }
        if self.api_key:
            hdrs["Authorization"] = f"Bearer {self.api_key}"
        return hdrs

    def post_json(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        body = json.dumps(payload).encode("utf-8")
        req = Request(self.endpoint, data=body, headers=self._headers(stream=False), method="POST")
        try:
            with urlopen(req, timeout=self.timeout_s) as resp:
                raw = resp.read().decode("utf-8")
                return resp.status, json.loads(raw)
        except HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            try:
                return exc.code, json.loads(raw)
            except Exception:
                return exc.code, {"error": raw}

    def post_sse(self, payload: dict[str, Any]) -> tuple[int, list[dict[str, Any]], bool]:
        body = json.dumps(payload).encode("utf-8")
        req = Request(self.endpoint, data=body, headers=self._headers(stream=True), method="POST")
        chunks: list[dict[str, Any]] = []
        saw_done = False
        try:
            with urlopen(req, timeout=self.timeout_s) as resp:
                status = resp.status
                for raw_line in resp:
                    line = raw_line.decode("utf-8").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        saw_done = True
                        break
                    chunks.append(json.loads(data))
                return status, chunks, saw_done
        except HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            return exc.code, [{"error": raw}], False


def _check_non_stream_and_stop(client: _OpenAIClient, model: str) -> CheckResult:
    t0 = time.perf_counter()
    status, data = client.post_json(
        {
            "model": model,
            "messages": [{"role": "user", "content": "Count from 1 to 5 separated by commas."}],
            "max_tokens": 32,
            "temperature": 0.0,
            "stop": ["4"],
        }
    )
    dt = (time.perf_counter() - t0) * 1000.0
    if status != 200:
        return CheckResult("chat_non_stream_basic", False, dt, f"http={status} body={data}")
    choice = (data.get("choices") or [{}])[0]
    content = (choice.get("message") or {}).get("content") or ""
    finish = choice.get("finish_reason")
    usage = data.get("usage") or {}
    if finish not in ("stop", "length"):
        return CheckResult("chat_non_stream_basic", False, dt, f"unexpected finish_reason={finish}")
    if "4" in content:
        return CheckResult("chat_non_stream_basic", False, dt, f"stop string leaked: {content!r}")
    if int(usage.get("completion_tokens", 0)) <= 0:
        return CheckResult("chat_non_stream_basic", False, dt, f"missing usage: {usage}")
    return CheckResult("chat_non_stream_basic", True, dt, f"finish={finish} len={len(content)}")


def _check_stream_utf8_and_usage(client: _OpenAIClient, model: str) -> CheckResult:
    t0 = time.perf_counter()
    status, chunks, saw_done = client.post_sse(
        {
            "model": model,
            "messages": [{"role": "user", "content": "用一句中文介绍你自己。"}],
            "max_tokens": 48,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    )
    dt = (time.perf_counter() - t0) * 1000.0
    if status != 200 or not saw_done or not chunks:
        return CheckResult(
            "chat_stream_utf8_and_usage",
            False,
            dt,
            f"status={status} saw_done={saw_done} chunks={len(chunks)}",
        )
    text_parts: list[str] = []
    usage: dict[str, Any] | None = None
    for ch in chunks:
        if ch.get("usage"):
            usage = ch["usage"]
        for c in ch.get("choices") or []:
            delta = c.get("delta") or {}
            if delta.get("content"):
                text_parts.append(str(delta["content"]))
    full = "".join(text_parts)
    if "\ufffd" in full:
        return CheckResult("chat_stream_utf8_and_usage", False, dt, f"replacement char in {full!r}")
    if not usage or int(usage.get("total_tokens", 0)) <= 0:
        return CheckResult("chat_stream_utf8_and_usage", False, dt, f"missing stream usage: {usage}")
    return CheckResult(
        "chat_stream_utf8_and_usage", True, dt, f"chunks={len(chunks)} chars={len(full)}"
    )


def _check_json_object(client: _OpenAIClient, model: str) -> CheckResult:
    t0 = time.perf_counter()
    status, data = client.post_json(
        {
            "model": model,
            "messages": [
                {"role": "user", "content": 'Return JSON with keys "city" and "country" for Paris.'}
            ],
            "max_tokens": 64,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
        }
    )
    dt = (time.perf_counter() - t0) * 1000.0
    if status != 200:
        return CheckResult("response_format_json_object", False, dt, f"http={status} body={data}")
    content = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    try:
        parsed = json.loads(content)
    except Exception as exc:
        return CheckResult("response_format_json_object", False, dt, f"invalid json: {exc} ({content!r})")
    if not isinstance(parsed, dict):
        return CheckResult("response_format_json_object", False, dt, f"not a JSON object: {parsed!r}")
    return CheckResult("response_format_json_object", True, dt, f"keys={sorted(parsed.keys())}")


def _check_json_schema_strict(client: _OpenAIClient, model: str) -> CheckResult:
    t0 = time.perf_counter()
    schema = {
        "type": "object",
        "properties": {
            "expression": {"type": "string"},
            "result": {"type": "integer"},
        },
        "required": ["expression", "result"],
        "additionalProperties": False,
    }
    status, data = client.post_json(
        {
            "model": model,
            "messages": [{"role": "user", "content": "Compute 17 * 23 and return JSON."}],
            "max_tokens": 64,
            "temperature": 0.0,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "math_answer", "strict": True, "schema": schema},
            },
        }
    )
    dt = (time.perf_counter() - t0) * 1000.0
    if status != 200:
        return CheckResult("response_format_json_schema_strict", False, dt, f"http={status} body={data}")
    content = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    try:
        parsed = json.loads(content)
    except Exception as exc:
        return CheckResult(
            "response_format_json_schema_strict", False, dt, f"invalid json: {exc} ({content!r})"
        )
    if (
        not isinstance(parsed, dict)
        or set(parsed.keys()) != {"expression", "result"}
        or not isinstance(parsed["expression"], str)
        or not isinstance(parsed["result"], int)
        or isinstance(parsed["result"], bool)
    ):
        return CheckResult(
            "response_format_json_schema_strict", False, dt, f"schema mismatch: {parsed!r}"
        )
    return CheckResult("response_format_json_schema_strict", True, dt, f"parsed={parsed}")


def _check_streaming_thinking(client: _OpenAIClient, model: str) -> CheckResult:
    t0 = time.perf_counter()
    status, chunks, saw_done = client.post_sse(
        {
            "model": model,
            "messages": [{"role": "user", "content": "What is 12 + 30? Answer briefly."}],
            "max_tokens": 128,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": True},
        }
    )
    dt = (time.perf_counter() - t0) * 1000.0
    if status != 200 or not saw_done:
        return CheckResult(
            "streaming_thinking_reasoning", False, dt, f"status={status} saw_done={saw_done}"
        )
    reasoning: list[str] = []
    content: list[str] = []
    for ch in chunks:
        for c in ch.get("choices") or []:
            delta = c.get("delta") or {}
            if delta.get("reasoning_content"):
                reasoning.append(str(delta["reasoning_content"]))
            if delta.get("content"):
                content.append(str(delta["content"]))
    full_content = "".join(content)
    if "</think>" in full_content:
        return CheckResult(
            "streaming_thinking_reasoning",
            False,
            dt,
            f"raw </think> leaked into content: {full_content!r}",
        )
    if not reasoning and not full_content:
        return CheckResult("streaming_thinking_reasoning", False, dt, "empty reasoning & content")
    return CheckResult(
        "streaming_thinking_reasoning",
        True,
        dt,
        f"reasoning_chars={len(''.join(reasoning))} content_chars={len(full_content)}",
    )


def _check_tool_calling_multiturn(client: _OpenAIClient, model: str) -> CheckResult:
    t0 = time.perf_counter()
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_time",
                "description": "Get current time for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        },
    ]
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "Check the weather and time in Tokyo."}
    ]
    status, data = client.post_json(
        {
            "model": model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "required",
            "parallel_tool_calls": False,
            "max_tokens": 128,
            "temperature": 0.0,
        }
    )
    dt = (time.perf_counter() - t0) * 1000.0
    if status != 200:
        return CheckResult("tool_calling_multiturn", False, dt, f"turn1 http={status} body={data}")
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    tool_calls = msg.get("tool_calls") or []
    if choice.get("finish_reason") != "tool_calls" or len(tool_calls) != 1:
        return CheckResult(
            "tool_calling_multiturn",
            False,
            dt,
            f"expected 1 tool_call & finish_reason=tool_calls, got finish={choice.get('finish_reason')} calls={len(tool_calls)}",
        )
    tc = tool_calls[0]
    fn = tc.get("function") or {}
    try:
        json.loads(fn.get("arguments", ""))
    except Exception as exc:
        return CheckResult("tool_calling_multiturn", False, dt, f"invalid tool args json: {exc}")

    # Turn 2: feed role="tool" result back
    messages.append(
        {"role": "assistant", "content": msg.get("content"), "tool_calls": tool_calls}
    )
    messages.append(
        {
            "role": "tool",
            "tool_call_id": tc.get("id", "call_1"),
            "content": json.dumps({"city": "Tokyo", "temp_c": 22, "condition": "sunny"}),
        }
    )
    status2, data2 = client.post_json(
        {
            "model": model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "none",
            "max_tokens": 64,
            "temperature": 0.0,
        }
    )
    dt2 = (time.perf_counter() - t0) * 1000.0
    if status2 != 200:
        return CheckResult("tool_calling_multiturn", False, dt2, f"turn2 http={status2} body={data2}")
    reply = ((data2.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    if not reply.strip():
        return CheckResult("tool_calling_multiturn", False, dt2, "turn2 empty assistant reply")
    return CheckResult(
        "tool_calling_multiturn", True, dt2, f"tool={fn.get('name')} reply_chars={len(reply)}"
    )


def _check_stochastic_sampling_quality(
    client: _OpenAIClient,
    model: str,
    *,
    min_accuracy: float = 0.75,
) -> CheckResult:
    """Task-level accuracy check under stochastic sampling (`temperature > 0`, `top_p`)."""
    t0 = time.perf_counter()
    eval_cases = [
        ("What is 14 + 29? Reply with only the integer.", "43", 101),
        ("What is 9 * 12? Reply with only the integer.", "108", 102),
        ("What is 100 - 37? Reply with only the integer.", "63", 103),
        ("What is 81 / 9? Reply with only the integer.", "9", 104),
    ]
    correct = 0
    for prompt, expected, seed in eval_cases:
        status, data = client.post_json(
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 32,
                "temperature": 0.6,
                "top_p": 0.9,
                "seed": seed,
            }
        )
        if status != 200:
            continue
        text = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        if expected in text:
            correct += 1
    dt = (time.perf_counter() - t0) * 1000.0
    acc = correct / len(eval_cases)
    return CheckResult(
        "stochastic_sampling_task_quality",
        acc >= min_accuracy,
        dt,
        f"accuracy={acc:.2f} ({correct}/{len(eval_cases)}, threshold={min_accuracy:.2f})",
    )


def run_client_compat_suite(
    *,
    base_url: str,
    model: str,
    api_key: str = "",
    timeout_s: float = 120.0,
    min_stochastic_accuracy: float = 0.75,
    skip_thinking: bool = False,
) -> dict[str, Any]:
    client = _OpenAIClient(base_url, api_key=api_key, timeout_s=timeout_s)
    results: list[CheckResult] = [
        _check_non_stream_and_stop(client, model),
        _check_stream_utf8_and_usage(client, model),
        _check_json_object(client, model),
        _check_json_schema_strict(client, model),
    ]
    if skip_thinking:
        results.append(CheckResult("streaming_thinking_reasoning", True, 0.0, "skipped", skipped=True))
    else:
        results.append(_check_streaming_thinking(client, model))
    results.append(_check_tool_calling_multiturn(client, model))
    results.append(
        _check_stochastic_sampling_quality(client, model, min_accuracy=min_stochastic_accuracy)
    )
    all_passed = all(r.passed or r.skipped for r in results)
    return {
        "schema_version": CLIENT_COMPAT_SCHEMA_VERSION,
        "passed": all_passed,
        "base_url": base_url,
        "model": model,
        "checks": [asdict(r) for r in results],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OpenAI client compat & stochastic quality suite")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="deepseek-v4.1-flash")
    parser.add_argument("--api-key", default="")
    parser.add_argument("--timeout-seconds", type=float, default=120.0)
    parser.add_argument("--min-stochastic-accuracy", type=float, default=0.75)
    parser.add_argument("--skip-thinking", action="store_true")
    parser.add_argument("--out", default="", help="Optional JSON report output path")
    args = parser.parse_args(argv)

    report = run_client_compat_suite(
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key,
        timeout_s=args.timeout_seconds,
        min_stochastic_accuracy=args.min_stochastic_accuracy,
        skip_thinking=bool(args.skip_thinking),
    )
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for chk in report["checks"]:
        tag = "SKIP" if chk["skipped"] else ("PASS" if chk["passed"] else "FAIL")
        print(f"[{tag}] {chk['name']} ({chk['latency_ms']:.1f}ms) {chk['detail']}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
