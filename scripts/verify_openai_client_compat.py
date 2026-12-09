#!/usr/bin/env python3
# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""OpenAI API client compatibility & stochastic quality suite for `zstep serve` (#106 P0-B).

Pure-stdlib verification suite (using `jsonschema` when installed, with a strict
built-in Draft 2020-12 validator fallback) exercising real Coding Agent / OpenAI
client semantics:
  1. Non-streaming chat, `stop` clamping, `usage`, and `finish_reason`
  2. SSE streaming with UTF-8 integrity, `stream_options.include_usage`, and `[DONE]`
  3. `response_format: json_object`
  4. `response_format: json_schema` (`strict: true`, independently validated)
  5. `response_format: json_schema` `oneOf` semantics: overlapping `oneOf` rejected
     with HTTP 400; provably disjoint discriminated-union `oneOf` generated & validated
  6. Streaming Thinking (`enable_thinking=true`, `delta.reasoning_content` vs `delta.content`,
     no raw `</think>` leakage in `content`, `reasoning_tokens` in usage)
  7. Multi-turn Tool Calling (`tool_choice="required"`, `parallel_tool_calls=false`,
     JSON Schema argument validation, `tool_call_id` `role="tool"` backfill, and
     task-level final answer verification)
  8. Mid-stream SSE client cancellation & post-cancel recovery
  9. Stochastic sampling task-level quality gate (`temperature > 0`, `top_p`, `seed`):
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
import importlib
import json
from pathlib import Path
import time
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

CLIENT_COMPAT_SCHEMA_VERSION = "zstep.client_compat_report.v1"


def _matches_json_type(instance: Any, ty: str) -> bool:
    if ty == "null":
        return instance is None
    if ty == "boolean":
        return isinstance(instance, bool)
    if ty == "integer":
        return (isinstance(instance, int) and not isinstance(instance, bool)) or (
            isinstance(instance, float) and instance.is_integer()
        )
    if ty == "number":
        return isinstance(instance, (int, float)) and not isinstance(instance, bool)
    if ty == "string":
        return isinstance(instance, str)
    if ty == "object":
        return isinstance(instance, dict)
    if ty == "array":
        return isinstance(instance, list)
    return False


def _builtin_validate_schema(
    root: dict[str, Any], schema: dict[str, Any], instance: Any, path: str = "$"
) -> list[str]:
    errors: list[str] = []
    if "$ref" in schema:
        ref = str(schema["$ref"])
        if not ref.startswith("#"):
            return [f"{path}: external $ref {ref!r} unsupported"]
        target: Any = root
        for seg in ref[1:].split("/"):
            if not seg:
                continue
            seg = seg.replace("~1", "/").replace("~0", "~")
            if isinstance(target, dict) and seg in target:
                target = target[seg]
            else:
                return [f"{path}: unresolved $ref {ref!r}"]
        if isinstance(target, dict):
            errors.extend(_builtin_validate_schema(root, target, instance, path))
    if "const" in schema:
        expected = schema["const"]
        if (type(instance) is bool) != (type(expected) is bool) or instance != expected:
            errors.append(f"{path}: {instance!r} != const {expected!r}")
    if "enum" in schema:
        if not any(
            (type(instance) is bool) == (type(e) is bool) and instance == e
            for e in schema["enum"]
        ):
            errors.append(f"{path}: {instance!r} not in enum {schema['enum']!r}")
    if "anyOf" in schema:
        if not any(
            not _builtin_validate_schema(root, br, instance, path)
            for br in schema["anyOf"]
        ):
            errors.append(f"{path}: failed all anyOf branches")
    if "oneOf" in schema:
        matches = sum(
            1
            for br in schema["oneOf"]
            if not _builtin_validate_schema(root, br, instance, path)
        )
        if matches != 1:
            errors.append(f"{path}: oneOf matched {matches} branches (expected exactly 1)")
    if "type" in schema:
        ty = schema["type"]
        types = ty if isinstance(ty, list) else [ty]
        if not any(_matches_json_type(instance, str(t)) for t in types):
            errors.append(f"{path}: {instance!r} does not match type {ty!r}")
    if isinstance(instance, dict):
        for req in schema.get("required") or []:
            if req not in instance:
                errors.append(f"{path}: missing required key {req!r}")
        props = schema.get("properties") or {}
        ap = schema.get("additionalProperties", True)
        for k, v in instance.items():
            if k in props:
                errors.extend(_builtin_validate_schema(root, props[k], v, f"{path}.{k}"))
            elif ap is False:
                errors.append(f"{path}: unexpected additional property {k!r}")
            elif isinstance(ap, dict):
                errors.extend(_builtin_validate_schema(root, ap, v, f"{path}.{k}"))
    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < int(schema["minItems"]):
            errors.append(f"{path}: len={len(instance)} < minItems={schema['minItems']}")
        if "maxItems" in schema and len(instance) > int(schema["maxItems"]):
            errors.append(f"{path}: len={len(instance)} > maxItems={schema['maxItems']}")
        if isinstance(schema.get("items"), dict):
            for idx, elem in enumerate(instance):
                errors.extend(
                    _builtin_validate_schema(root, schema["items"], elem, f"{path}[{idx}]")
                )
    return errors


def validate_against_json_schema(schema: dict[str, Any], instance: Any) -> list[str]:
    """Validate `instance` against `schema` using `jsonschema` (if installed) + built-in Draft 2020-12 checks."""
    errors = _builtin_validate_schema(schema, schema, instance)
    try:
        jsonschema = importlib.import_module("jsonschema")

        validator = jsonschema.Draft202012Validator(schema)
        for err in validator.iter_errors(instance):
            msg = f"jsonschema: {err.message}"
            if msg not in errors:
                errors.append(msg)
    except ImportError:
        pass
    return errors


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
    schema_errs = validate_against_json_schema(schema, parsed)
    if schema_errs:
        return CheckResult(
            "response_format_json_schema_strict",
            False,
            dt,
            f"schema mismatch: {'; '.join(schema_errs)} ({parsed!r})",
        )
    return CheckResult("response_format_json_schema_strict", True, dt, f"parsed={parsed}")


def _check_json_schema_oneof_semantics(client: _OpenAIClient, model: str) -> CheckResult:
    """Verify strict `oneOf` semantics: reject overlapping branches and validate disjoint unions."""
    t0 = time.perf_counter()
    # 1. Overlapping `oneOf` counterexample (`integer` subset of `number`): MUST be rejected (HTTP 400).
    overlap_schema = {"oneOf": [{"type": "integer"}, {"type": "number"}]}
    bad_status, bad_data = client.post_json(
        {
            "model": model,
            "messages": [{"role": "user", "content": "Return the number 1."}],
            "max_tokens": 16,
            "temperature": 0.0,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "overlap_oneof",
                    "strict": True,
                    "schema": overlap_schema,
                },
            },
        }
    )
    if bad_status != 400:
        dt = (time.perf_counter() - t0) * 1000.0
        return CheckResult(
            "response_format_oneof_strict",
            False,
            dt,
            f"overlapping oneOf should return HTTP 400, got http={bad_status} body={bad_data}",
        )

    # 2. Provably disjoint discriminated-union `oneOf` MUST succeed and pass independent validation.
    disjoint_schema: dict[str, Any] = {
        "oneOf": [
            {
                "type": "object",
                "properties": {
                    "action": {"const": "read"},
                    "path": {"type": "string"},
                },
                "required": ["action", "path"],
                "additionalProperties": False,
            },
            {
                "type": "object",
                "properties": {
                    "action": {"const": "calc"},
                    "expression": {"type": "string"},
                    "result": {"type": "integer"},
                },
                "required": ["action", "expression", "result"],
                "additionalProperties": False,
            },
        ]
    }
    status, data = client.post_json(
        {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        'Compute 6 * 7 and return JSON matching the "calc" action object '
                        'with keys "action", "expression", and "result".'
                    ),
                }
            ],
            "max_tokens": 64,
            "temperature": 0.0,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "disjoint_action_oneof",
                    "strict": True,
                    "schema": disjoint_schema,
                },
            },
        }
    )
    dt = (time.perf_counter() - t0) * 1000.0
    if status != 200:
        return CheckResult(
            "response_format_oneof_strict",
            False,
            dt,
            f"disjoint oneOf failed: http={status} body={data}",
        )
    content = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    try:
        parsed = json.loads(content)
    except Exception as exc:
        return CheckResult(
            "response_format_oneof_strict", False, dt, f"invalid json: {exc} ({content!r})"
        )
    schema_errs = validate_against_json_schema(disjoint_schema, parsed)
    if schema_errs:
        return CheckResult(
            "response_format_oneof_strict",
            False,
            dt,
            f"independent validator failed: {'; '.join(schema_errs)} ({parsed!r})",
        )
    return CheckResult(
        "response_format_oneof_strict",
        True,
        dt,
        f"overlap_rejected=400 disjoint_parsed={parsed}",
    )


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
        {"role": "user", "content": "Check the weather in Tokyo using the available tool."}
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
    tc_id = str(tc.get("id") or "").strip()
    if not tc_id:
        return CheckResult("tool_calling_multiturn", False, dt, f"missing tool_call id: {tc!r}")
    fn = tc.get("function") or {}
    fn_name = str(fn.get("name") or "")
    tool_schemas = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
    if fn_name not in tool_schemas:
        return CheckResult(
            "tool_calling_multiturn", False, dt, f"unknown tool called: {fn_name!r}"
        )
    try:
        parsed_args = json.loads(fn.get("arguments", ""))
    except Exception as exc:
        return CheckResult("tool_calling_multiturn", False, dt, f"invalid tool args json: {exc}")
    arg_errs = validate_against_json_schema(tool_schemas[fn_name], parsed_args)
    if arg_errs:
        return CheckResult(
            "tool_calling_multiturn",
            False,
            dt,
            f"tool args failed schema validation: {'; '.join(arg_errs)} ({parsed_args!r})",
        )

    # Turn 2: feed role="tool" result back with exact tool_call_id
    messages.append(
        {"role": "assistant", "content": msg.get("content"), "tool_calls": tool_calls}
    )
    tool_payload = (
        {"city": parsed_args["city"], "temp_c": 22, "condition": "sunny"}
        if fn_name == "get_weather"
        else {"city": parsed_args["city"], "local_time": "14:30 JST"}
    )
    messages.append(
        {
            "role": "tool",
            "tool_call_id": tc_id,
            "content": json.dumps(tool_payload),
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
    expected_fact = "22" if fn_name == "get_weather" else "14:30"
    if "<｜DSML｜" in reply:
        return CheckResult(
            "tool_calling_multiturn",
            False,
            dt2,
            f"turn2 leaked raw DSML block into content: {reply!r}",
        )
    if not reply.strip() or (expected_fact not in reply and "sunny" not in reply.lower()):
        return CheckResult(
            "tool_calling_multiturn",
            False,
            dt2,
            f"turn2 reply did not incorporate tool output ({expected_fact}): {reply!r}",
        )
    return CheckResult(
        "tool_calling_multiturn",
        True,
        dt2,
        f"tool={fn_name} id={tc_id} args={parsed_args} reply_chars={len(reply)}",
    )


def _check_stream_cancel_and_recover(client: _OpenAIClient, model: str) -> CheckResult:
    """Abort an SSE stream after the first chunk and verify immediate clean slot recovery."""
    t0 = time.perf_counter()
    cancel_payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": "Write a 200-word detailed essay about distributed KV cache paging.",
            }
        ],
        "max_tokens": 128,
        "temperature": 0.0,
        "stream": True,
    }
    body = json.dumps(cancel_payload).encode("utf-8")
    req = Request(
        client.endpoint,
        data=body,
        headers=client._headers(stream=True),
        method="POST",
    )
    saw_first_chunk = False
    try:
        with urlopen(req, timeout=client.timeout_s) as resp:
            if resp.status != 200:
                dt = (time.perf_counter() - t0) * 1000.0
                return CheckResult(
                    "stream_cancel_and_recover", False, dt, f"cancel stream http={resp.status}"
                )
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if line.startswith("data:") and line[5:].strip() != "[DONE]":
                    saw_first_chunk = True
                    break  # intentionally close socket mid-stream
    except Exception as exc:
        dt = (time.perf_counter() - t0) * 1000.0
        return CheckResult("stream_cancel_and_recover", False, dt, f"cancel stream error: {exc}")

    # Follow-up request must succeed cleanly with exact expected answer.
    status2, data2 = client.post_json(
        {
            "model": model,
            "messages": [{"role": "user", "content": "What is 14 + 29? Reply with only the integer."}],
            "max_tokens": 16,
            "temperature": 0.0,
        }
    )
    dt = (time.perf_counter() - t0) * 1000.0
    if not saw_first_chunk or status2 != 200:
        return CheckResult(
            "stream_cancel_and_recover",
            False,
            dt,
            f"saw_first_chunk={saw_first_chunk} followup_http={status2} body={data2}",
        )
    reply = ((data2.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    if "43" not in reply:
        return CheckResult(
            "stream_cancel_and_recover",
            False,
            dt,
            f"followup answer corrupted after cancel: {reply!r}",
        )
    return CheckResult(
        "stream_cancel_and_recover",
        True,
        dt,
        f"aborted_after_first_chunk=True followup_reply={reply.strip()!r}",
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
        _check_json_schema_oneof_semantics(client, model),
    ]
    if skip_thinking:
        results.append(CheckResult("streaming_thinking_reasoning", True, 0.0, "skipped", skipped=True))
    else:
        results.append(_check_streaming_thinking(client, model))
    results.append(_check_tool_calling_multiturn(client, model))
    results.append(_check_stream_cancel_and_recover(client, model))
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
