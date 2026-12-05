"""OpenAI-compatible local inference provider with a strict loopback boundary."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Iterator, Mapping, Sequence
from urllib.parse import urlsplit

from .ollama import CancellationHandle, ModelDescriptor, ProviderError, StreamChunk


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class OpenAICompatibleProvider:
    """Talk to a local OpenAI-compatible server such as llama.cpp.

    This adapter deliberately accepts only HTTP loopback origins, does not
    forward credentials, and refuses redirects that could move prompts off host.
    """

    provider_name = "openai-compatible-loopback"

    def __init__(self, base_url: str = "http://127.0.0.1:8080", timeout: float = 30.0):
        parsed = urlsplit(base_url)
        host = (parsed.hostname or "").lower()
        if parsed.scheme != "http" or host not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("provider must use an HTTP loopback endpoint")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("provider endpoint must not contain credentials or URL parameters")
        if parsed.path not in {"", "/"}:
            raise ValueError("provider endpoint must be the loopback server root")
        try:
            port = parsed.port or 8080
        except ValueError as exc:
            raise ValueError("provider endpoint has an invalid port") from exc
        authority = f"[{host}]:{port}" if host == "::1" else f"{host}:{port}"
        self.base_url = f"http://{authority}"
        self.timeout = timeout
        self._opener = urllib.request.build_opener(_NoRedirect)

    def _request(self, path: str, payload: Mapping[str, Any] | None = None):
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self.base_url + path,
            data=data,
            headers={"Accept": "application/json" if data is None else "text/event-stream",
                     **({} if data is None else {"Content-Type": "application/json"})},
            method="GET" if data is None else "POST",
        )
        return self._opener.open(request, timeout=self.timeout)

    def health(self) -> bool:
        try:
            with self._request("/health") as response:
                payload = json.load(response)
        except (urllib.error.URLError, OSError, TimeoutError, json.JSONDecodeError) as exc:
            raise ProviderError(f"local inference server is unavailable: {exc}") from exc
        return isinstance(payload, dict) and payload.get("status") in {"ok", "ready"}

    def list_models(self) -> list[ModelDescriptor]:
        try:
            with self._request("/v1/models") as response:
                payload = json.load(response)
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            raise ProviderError(f"local model inventory unavailable: {exc}") from exc
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ProviderError("local server returned invalid model inventory JSON") from exc
        rows = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(rows, list):
            raise ProviderError("local server model inventory has no data list")
        result = []
        for row in rows:
            if isinstance(row, dict) and isinstance(row.get("id"), str) and row["id"]:
                result.append(ModelDescriptor(name=row["id"], digest=None, size_bytes=None,
                                              family=None, parameter_size=None, quantization=None,
                                              source="openai-compatible", is_local=True))
        return result

    def stream_chat(
        self,
        model: str,
        messages: Sequence[Mapping[str, str]],
        options: Mapping[str, Any] | None = None,
        keep_alive: str | int | None = None,
        think: bool | str | None = None,
        cancellation: CancellationHandle | None = None,
        tools: Sequence[Mapping[str, Any]] | None = None,
    ) -> Iterator[StreamChunk]:
        del keep_alive, think  # Not part of the OpenAI chat-completions contract.
        if not model or not messages:
            raise ValueError("model and at least one message are required")
        normalized = []
        for message in messages:
            role, content = message.get("role"), message.get("content")
            if role not in {"system", "user", "assistant", "tool"}:
                raise ValueError("messages must contain a supported role")
            if content is not None and not isinstance(content, str):
                raise ValueError("message content must be text or null")
            item = {"role": role, "content": content or ""}
            if role == "tool" and isinstance(message.get("name"), str):
                item["name"] = message["name"]
            if role == "tool" and isinstance(message.get("tool_call_id"), str):
                item["tool_call_id"] = message["tool_call_id"]
            if role == "assistant" and isinstance(message.get("tool_calls"), list):
                item["tool_calls"] = message["tool_calls"]
            normalized.append(item)
        payload: dict[str, Any] = {"model": model, "messages": normalized, "stream": True}
        for key in ("temperature", "top_p", "seed"):
            if options and key in options:
                payload[key] = options[key]
        if options:
            max_tokens = options.get("num_predict", options.get("max_tokens"))
            if isinstance(max_tokens, int) and not isinstance(max_tokens, bool):
                payload["max_tokens"] = max_tokens
        if tools is not None:
            payload["tools"] = list(tools)
        aggregated_tools: dict[int, dict[str, Any]] = {}
        try:
            response = self._request("/v1/chat/completions", payload)
            if cancellation is not None:
                cancellation.attach(response)
            with response:
                prompt_tokens = completion_tokens = None
                for raw in response:
                    if cancellation is not None and cancellation.cancelled:
                        break
                    line = raw.decode("utf-8", errors="strict").strip()
                    if not line or line.startswith(":") or not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        yield StreamChunk(done=True, prompt_tokens=prompt_tokens,
                                          completion_tokens=completion_tokens)
                        return
                    try:
                        event = json.loads(data)
                    except json.JSONDecodeError as exc:
                        raise ProviderError("local server returned an invalid SSE event") from exc
                    if not isinstance(event, dict):
                        raise ProviderError("local server returned a non-object SSE event")
                    if event.get("error"):
                        error = event["error"]
                        raise ProviderError(str(error.get("message", error) if isinstance(error, dict) else error))
                    usage = event.get("usage")
                    if isinstance(usage, dict):
                        prompt_tokens = _optional_int(usage.get("prompt_tokens"))
                        completion_tokens = _optional_int(usage.get("completion_tokens"))
                    choices = event.get("choices")
                    text = ""
                    finished = False
                    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                        choice = choices[0]
                        delta = choice.get("delta") or choice.get("message") or {}
                        if isinstance(delta, dict) and isinstance(delta.get("content"), str):
                            text = delta["content"]
                        if isinstance(delta, dict) and isinstance(delta.get("tool_calls"), list):
                            for partial in delta["tool_calls"]:
                                if not isinstance(partial, dict):
                                    continue
                                index = partial.get("index", 0)
                                if not isinstance(index, int):
                                    continue
                                assembled = aggregated_tools.setdefault(index, {
                                    "id": "", "type": "function", "function": {"name": "", "arguments": ""}
                                })
                                if isinstance(partial.get("id"), str):
                                    assembled["id"] = partial["id"]
                                function = partial.get("function")
                                if isinstance(function, dict):
                                    if isinstance(function.get("name"), str):
                                        assembled["function"]["name"] += function["name"]
                                    if isinstance(function.get("arguments"), str):
                                        assembled["function"]["arguments"] += function["arguments"]
                        finished = bool(choice.get("finish_reason"))
                    if text or finished or usage:
                        yield StreamChunk(text=text, done=finished,
                                          prompt_tokens=prompt_tokens,
                                          completion_tokens=completion_tokens)
                    if finished and aggregated_tools:
                        yield StreamChunk(tool_calls=tuple(
                            aggregated_tools[index] for index in sorted(aggregated_tools)
                        ))
                        aggregated_tools.clear()
        except (urllib.error.URLError, OSError, TimeoutError, UnicodeDecodeError) as exc:
            if cancellation is not None and cancellation.cancelled:
                return
            raise ProviderError(f"local inference request failed: {exc}") from exc
        finally:
            if cancellation is not None and "response" in locals():
                cancellation.detach(response)


def _optional_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None
