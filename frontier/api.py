"""Loopback-only, OpenAI-compatible HTTP facade."""

from __future__ import annotations

import ipaddress
import json
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .providers.ollama import OllamaProvider, ProviderError

MAX_REQUEST_BYTES = 1_048_576


class FrontierHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address, provider):
        self.provider = provider
        super().__init__(server_address, FrontierAPIHandler)


class FrontierAPIHandler(BaseHTTPRequestHandler):
    server_version = "Frontier-AI/0.1"
    protocol_version = "HTTP/1.0"

    def log_message(self, fmt, *args):
        # Prompts and local file paths must not land in routine HTTP logs.
        return

    def do_GET(self):
        if self.path == "/health":
            return self._json(200, {"status": "ok", "provider": getattr(self.server.provider, "provider_name", "ollama-loopback")})
        if self.path == "/v1/models":
            try:
                models = [m for m in self.server.provider.list_models() if m.is_local]
                return self._json(200, {
                    "object": "list",
                    "data": [{"id": m.name, "object": "model", "owned_by": "local",
                              "digest": m.digest, "size_bytes": m.size_bytes,
                              "family": m.family, "parameter_size": m.parameter_size,
                              "quantization": m.quantization} for m in models],
                })
            except Exception as exc:
                return self._error(502, "provider_unavailable", str(exc))
        return self._error(404, "not_found", "unknown endpoint")

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self._error(404, "not_found", "unknown endpoint")
        try:
            length = int(self.headers.get("Content-Length", "-1"))
        except ValueError:
            return self._error(400, "invalid_request", "invalid Content-Length")
        if length < 0 or length > MAX_REQUEST_BYTES:
            return self._error(413, "request_too_large", "request must be at most 1 MiB")
        try:
            body = json.loads(self.rfile.read(length))
        except (json.JSONDecodeError, UnicodeDecodeError):
            return self._error(400, "invalid_request", "request body must be JSON")
        if not isinstance(body, dict):
            return self._error(400, "invalid_request", "request body must be an object")
        model = body.get("model")
        messages = body.get("messages")
        if not isinstance(model, str) or not isinstance(messages, list) or not messages:
            return self._error(400, "invalid_request", "model and non-empty messages are required")
        normalized = []
        for msg in messages:
            if not isinstance(msg, dict) or msg.get("role") not in {"system", "user", "assistant", "tool"}:
                return self._error(400, "invalid_request", "messages require a supported role")
            if not isinstance(msg.get("content"), str):
                return self._error(400, "unsupported_content", "only text message content is supported")
            normalized.append({"role": msg["role"], "content": msg["content"]})
        options: dict[str, Any] = {}
        for source, destination in (("temperature", "temperature"), ("top_p", "top_p"),
                                    ("max_tokens", "num_predict")):
            value = body.get(source)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                options[destination] = int(value) if destination == "num_predict" else float(value)
        stream = bool(body.get("stream", False))
        think = body.get("think")
        if think is not None and not isinstance(think, (bool, str)):
            return self._error(400, "invalid_request", "think must be a boolean or model-supported level")
        if stream:
            return self._stream(model, normalized, options, think)
        try:
            chunks = list(self.server.provider.stream_chat(model, normalized, options, think=think))
        except (ProviderError, ValueError) as exc:
            return self._error(400, "inference_error", str(exc))
        except Exception as exc:
            return self._error(502, "provider_error", str(exc))
        text = "".join(c.text for c in chunks)
        thinking = "".join(c.thinking for c in chunks)
        final = next((c for c in reversed(chunks) if c.done), None)
        completion_id = "chatcmpl-" + uuid.uuid4().hex
        usage = {
            "prompt_tokens": final.prompt_tokens if final and final.prompt_tokens is not None else 0,
            "completion_tokens": final.completion_tokens if final and final.completion_tokens is not None else 0,
            "total_tokens": (final.prompt_tokens or 0) + (final.completion_tokens or 0) if final else 0,
        }
        response = {
            "id": completion_id, "object": "chat.completion", "created": int(time.time()),
            "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                         "finish_reason": "stop"}],
            "usage": usage,
        }
        if thinking:
            response["reasoning_content"] = thinking
        return self._json(200, response)

    def _stream(self, model, messages, options, think=None):
        completion_id = "chatcmpl-" + uuid.uuid4().hex
        created = int(time.time())
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            for chunk in self.server.provider.stream_chat(model, messages, options, think=think):
                delta = {"content": chunk.text} if chunk.text else {}
                if chunk.thinking:
                    delta["reasoning_content"] = chunk.thinking
                payload = {
                    "id": completion_id, "object": "chat.completion.chunk", "created": created,
                    "model": model,
                    "choices": [{"index": 0, "delta": delta,
                                 "finish_reason": "stop" if chunk.done else None}],
                }
                self.wfile.write(("data: " + json.dumps(payload, separators=(",", ":")) + "\n\n").encode())
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:
            try:
                self.wfile.write(("data: " + json.dumps({"error": {"message": str(exc)}}) + "\n\n").encode())
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return

    def _json(self, status: int, payload: dict[str, Any]):
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _error(self, status: int, code: str, message: str):
        return self._json(status, {"error": {"message": message, "type": code, "code": code}})


def create_api_server(provider=None, host: str = "127.0.0.1", port: int = 8765) -> FrontierHTTPServer:
    try:
        if not ipaddress.ip_address(host).is_loopback:
            raise ValueError
    except ValueError as exc:
        raise ValueError("Frontier API may bind only to an explicit loopback IP address") from exc
    return FrontierHTTPServer((host, port), provider or OllamaProvider())
