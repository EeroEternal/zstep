# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""Offline unit tests for P0-A release manifest and P0-B client compat suite (#106)."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import sys
import threading

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_script(name: str):
    path = _REPO_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_generate_and_verify_release_manifest(tmp_path: Path):
    mod = _load_script("generate_release_manifest")
    manifest = mod.generate_release_manifest(_REPO_ROOT)
    assert manifest["schema_version"] == mod.RELEASE_MANIFEST_SCHEMA_VERSION
    assert manifest["python_worker"]["version_matches_rust_workspace"] is True
    assert manifest["rust_workspace"]["cargo_lock_packages"] > 0
    assert manifest["vllm_compat"]["tested_vllm_version"] == "0.31.0"
    assert "deploy/docker/Dockerfile.sm120" in manifest["dockerfiles_sha256"]
    assert "deploy/docker/Dockerfile.sail" in manifest["dockerfiles_sha256"]
    assert len(manifest["capability_matrix"]) >= 4
    assert len(manifest["third_party_license_boundaries"]) >= 5

    out = tmp_path / "manifest.json"
    out.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    assert mod.verify_manifest_matches(_REPO_ROOT, out) == []

    tampered = dict(manifest)
    tampered["vllm_compat"] = {"tested_vllm_version": "0.0.0", "inventory_symbol_count": 0}
    out.write_text(json.dumps(tampered, indent=2, sort_keys=True), encoding="utf-8")
    diffs = mod.verify_manifest_matches(_REPO_ROOT, out)
    assert any("vllm_compat" in d for d in diffs)


def test_verify_openai_client_compat_against_mock_server():
    mod = _load_script("verify_openai_client_compat")

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            _ = (format, args)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            is_stream = bool(req.get("stream", False))

            if is_stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                kwargs = req.get("chat_template_kwargs") or {}
                if kwargs.get("enable_thinking"):
                    events = [
                        {"choices": [{"delta": {"reasoning_content": "12+30=42."}}]},
                        {"choices": [{"delta": {"content": "42"}, "finish_reason": "stop"}]},
                        {
                            "choices": [],
                            "usage": {
                                "prompt_tokens": 10,
                                "completion_tokens": 5,
                                "total_tokens": 15,
                                "completion_tokens_details": {"reasoning_tokens": 3},
                            },
                        },
                    ]
                else:
                    events = [
                        {"choices": [{"delta": {"content": "你好，"}}]},
                        {"choices": [{"delta": {"content": "我是 zstep。"}, "finish_reason": "stop"}]},
                        {
                            "choices": [],
                            "usage": {"prompt_tokens": 8, "completion_tokens": 6, "total_tokens": 14},
                        },
                    ]
                for ev in events:
                    self.wfile.write(f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            rf = req.get("response_format") or {}
            tools = req.get("tools") or []
            messages = req.get("messages") or []
            last_msg = messages[-1] if messages else {}
            content_text = str(last_msg.get("content", ""))

            if rf.get("type") == "json_object":
                resp = {
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": '{"city":"Paris","country":"France"}'},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18},
                }
            elif rf.get("type") == "json_schema":
                resp = {
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": '{"expression":"17 * 23","result":391}'},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
                }
            elif tools and req.get("tool_choice") == "required":
                resp = {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "get_weather",
                                            "arguments": '{"city":"Tokyo"}',
                                        },
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 10, "total_tokens": 22},
                }
            elif last_msg.get("role") == "tool":
                resp = {
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "Tokyo is sunny and 22C."},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28},
                }
            elif "14 + 29" in content_text:
                resp = {
                    "choices": [{"message": {"role": "assistant", "content": "43"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10},
                }
            elif "9 * 12" in content_text:
                resp = {
                    "choices": [{"message": {"role": "assistant", "content": "108"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10},
                }
            elif "100 - 37" in content_text:
                resp = {
                    "choices": [{"message": {"role": "assistant", "content": "63"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10},
                }
            elif "81 / 9" in content_text:
                resp = {
                    "choices": [{"message": {"role": "assistant", "content": "9"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10},
                }
            else:
                resp = {
                    "choices": [{"message": {"role": "assistant", "content": "1, 2, 3"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 8, "completion_tokens": 5, "total_tokens": 13},
                }

            payload = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        report = mod.run_client_compat_suite(
            base_url=f"http://127.0.0.1:{port}",
            model="test-model",
        )
    finally:
        server.shutdown()
        server.server_close()

    assert report["schema_version"] == mod.CLIENT_COMPAT_SCHEMA_VERSION
    assert report["passed"] is True, report["checks"]
    assert len(report["checks"]) == 7
    assert all(c["passed"] for c in report["checks"])
