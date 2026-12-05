"""Privacy-bounded Ollama adapter using the local HTTP API."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Iterator, Mapping, Sequence
from urllib.parse import urlsplit


class ProviderError(RuntimeError):
    """A local provider request failed or returned invalid data."""


class CancellationHandle:
    """Best-effort cancellation for an active loopback HTTP stream."""

    def __init__(self):
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._response = None

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def attach(self, response) -> None:
        with self._lock:
            if self.cancelled:
                response.close()
                return
            self._response = response

    def detach(self, response) -> None:
        with self._lock:
            if self._response is response:
                self._response = None

    def cancel(self) -> None:
        self._event.set()
        with self._lock:
            response = self._response
        if response is not None:
            response.close()


@dataclass(frozen=True)
class ModelDescriptor:
    name: str
    digest: str | None
    size_bytes: int | None
    family: str | None
    parameter_size: str | None
    quantization: str | None
    source: str = "ollama"
    is_local: bool = True
    context_length: int | None = None
    capabilities: tuple[str, ...] = ()
    runner: str | None = None


@dataclass(frozen=True)
class StreamChunk:
    text: str = ""
    done: bool = False
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_duration_ns: int | None = None
    load_duration_ns: int | None = None
    prompt_duration_ns: int | None = None
    completion_duration_ns: int | None = None
    thinking: str = ""
    tool_calls: tuple[Mapping[str, Any], ...] = ()
    done_reason: str | None = None


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Never forward local prompts to a redirect target."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _urlopen(request: urllib.request.Request, timeout: float):
    opener = urllib.request.build_opener(_NoRedirect)
    return opener.open(request, timeout=timeout)


class OllamaProvider:
    """Read model metadata and stream chat from a loopback Ollama server."""

    provider_name = "ollama-loopback"
    # The Windows service is ollama.exe; its runner is llama-server.exe.
    # Attribute the generic child name only when its parent is Ollama.
    resource_process_name_prefixes = ("ollama",)
    resource_process_parent_name_prefixes = {"llama-server": ("ollama",)}

    def __init__(self, base_url: str = "http://127.0.0.1:11434", timeout: float = 15.0,
                 stream_timeout: float = 180.0):
        parsed = urlsplit(base_url)
        host = (parsed.hostname or "").lower()
        if parsed.scheme != "http" or host not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("Ollama provider must use an HTTP loopback endpoint")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("Ollama endpoint must not contain credentials or URL parameters")
        if parsed.path not in {"", "/"}:
            raise ValueError("Ollama endpoint must be the loopback server root")
        try:
            port = parsed.port or 11434
        except ValueError as exc:
            raise ValueError("Ollama endpoint has an invalid port") from exc
        authority = f"[{host}]:{port}" if host == "::1" else f"{host}:{port}"
        self.base_url = f"http://{authority}"
        self.timeout = max(1.0, min(float(timeout), 120.0))
        self.stream_timeout = max(15.0, min(float(stream_timeout), 600.0))

    def _open(self, path: str, payload: Mapping[str, Any] | None = None,
              *, timeout: float | None = None):
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self.base_url + path,
            data=data,
            headers={"Accept": "application/json" if data is None else "application/x-ndjson",
                     **({} if data is None else {"Content-Type": "application/json"})},
            method="GET" if data is None else "POST",
        )
        return _urlopen(request, timeout=self.timeout if timeout is None else timeout)

    def list_models(self) -> list[ModelDescriptor]:
        try:
            with self._open("/api/tags") as response:
                payload = json.load(response)
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            raise ProviderError(f"Ollama model inventory unavailable: {exc}") from exc
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ProviderError("Ollama returned invalid model inventory JSON") from exc
        rows = payload.get("models") if isinstance(payload, dict) else None
        if not isinstance(rows, list):
            raise ProviderError("Ollama model inventory has no models list")
        result: list[ModelDescriptor] = []
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("name"), str):
                continue
            details = row.get("details") if isinstance(row.get("details"), dict) else {}
            name = row["name"]
            result.append(ModelDescriptor(
                name=name,
                digest=row.get("digest") if isinstance(row.get("digest"), str) else None,
                size_bytes=row.get("size") if isinstance(row.get("size"), int) else None,
                family=details.get("family") if isinstance(details.get("family"), str) else None,
                parameter_size=details.get("parameter_size") if isinstance(details.get("parameter_size"), str) else None,
                quantization=details.get("quantization_level") if isinstance(details.get("quantization_level"), str) else None,
                is_local=not name.lower().endswith(":cloud"),
                context_length=(details.get("context_length") if isinstance(details.get("context_length"), int)
                                and not isinstance(details.get("context_length"), bool) else None),
                capabilities=tuple(value for value in row.get("capabilities", [])
                                   if isinstance(value, str)) if isinstance(row.get("capabilities", []), list) else (),
                runner=details.get("runner") if isinstance(details.get("runner"), str) else None,
            ))
        return result

    def health(self) -> bool:
        """Read the server version endpoint; never loads or changes a model."""
        return self.version() is not None

    def version(self) -> str | None:
        """Return the loopback server version, or None when it is unavailable."""
        try:
            with self._open("/api/version") as response:
                payload = json.load(response)
            version = payload.get("version") if isinstance(payload, dict) else None
            return version if isinstance(version, str) and version.strip() else None
        except (urllib.error.URLError, OSError, TimeoutError, json.JSONDecodeError):
            return None

    def running_models(self) -> list[dict[str, Any]]:
        """Return models already resident in the shared Ollama service."""
        try:
            with self._open("/api/ps") as response:
                payload = json.load(response)
        except (urllib.error.URLError, OSError, TimeoutError, json.JSONDecodeError) as exc:
            raise ProviderError(f"Ollama running-model inventory unavailable: {exc}") from exc
        rows = payload.get("models") if isinstance(payload, dict) else None
        if not isinstance(rows, list):
            raise ProviderError("Ollama running-model inventory has no models list")
        return [row for row in rows if isinstance(row, dict) and isinstance(row.get("name"), str)]

    def pull_model(self, name: str) -> Iterator[dict[str, Any]]:
        """Pull an exact model tag with progress events; caller must explicitly request."""
        if not name or name.lower().endswith(":cloud") or any(c.isspace() for c in name):
            raise ValueError("Enter an exact local model tag; cloud models are disabled")
        try:
            response = self._open("/api/pull", {"model": name, "stream": True})
            with response:
                for raw in response:
                    if not raw.strip():
                        continue
                    event = json.loads(raw)
                    if not isinstance(event, dict):
                        raise ProviderError("Ollama returned invalid pull progress")
                    if event.get("error"):
                        raise ProviderError(str(event["error"]))
                    yield event
        except (urllib.error.URLError, OSError, TimeoutError, json.JSONDecodeError) as exc:
            raise ProviderError(f"Ollama model pull failed: {exc}") from exc

    def estimate_model_pull(self, name: str):
        """Inspect the fixed public registry and local blob store without downloading."""
        from ..model_storage import estimate_ollama_pull
        return estimate_ollama_pull(name)

    def unload_model(self, name: str) -> None:
        """Ask the shared daemon to unload a model (0-duration API request)."""
        if not name or name.lower().endswith(":cloud"):
            raise ValueError("Enter an exact local model tag")
        try:
            with self._open("/api/generate", {"model": name, "keep_alive": 0}) as response:
                payload = json.load(response)
            if not isinstance(payload, dict) or payload.get("error"):
                raise ProviderError(str(payload.get("error", "unload request failed")))
        except (urllib.error.URLError, OSError, TimeoutError, json.JSONDecodeError) as exc:
            raise ProviderError(f"Ollama unload request failed: {exc}") from exc

    def load_model(self, name: str, *, keep_alive: str | int = "5m", num_ctx: int | None = None) -> None:
        """Preload without generating text; consumes resources in shared Ollama."""
        if not name or name.lower().endswith(":cloud"):
            raise ValueError("Enter an exact local model tag")
        payload: dict[str, Any] = {"model": name, "messages": [], "keep_alive": keep_alive}
        if num_ctx is not None:
            if not isinstance(num_ctx, int) or not 512 <= num_ctx <= 65536:
                raise ValueError("num_ctx must be between 512 and 65536")
            payload["options"] = {"num_ctx": num_ctx}
        try:
            with self._open("/api/chat", payload) as response:
                result = json.load(response)
            if isinstance(result, dict) and result.get("error"):
                raise ProviderError(str(result["error"]))
        except (urllib.error.URLError, OSError, TimeoutError, json.JSONDecodeError) as exc:
            raise ProviderError(f"Ollama model load request failed: {exc}") from exc

    def stream_chat(
        self,
        model: str,
        messages: Sequence[Mapping[str, Any]],
        options: Mapping[str, Any] | None = None,
        keep_alive: str | int | None = None,
        think: bool | str | None = None,
        cancellation: CancellationHandle | None = None,
        tools: Sequence[Mapping[str, Any]] | None = None,
    ) -> Iterator[StreamChunk]:
        if not model or not messages:
            raise ValueError("model and at least one message are required")
        if model.lower().endswith(":cloud"):
            raise ProviderError("cloud model use is disabled; select a locally stored model")
        normalized: list[dict[str, Any]] = []
        for message in messages:
            role, content = message.get("role"), message.get("content")
            if role not in {"system", "user", "assistant", "tool"}:
                raise ValueError("messages must contain a supported role")
            if content is not None and not isinstance(content, str):
                raise ValueError("message content must be text or null")
            item: dict[str, Any] = {"role": role, "content": content or ""}
            images = message.get("images")
            if images is not None:
                if (role != "user" or not isinstance(images, list) or not images
                        or any(not isinstance(image, str) or not image or len(image) > 14_000_000 for image in images)):
                    raise ValueError("images must be a bounded list of base64 strings on a user message")
                item["images"] = list(images)
            if role == "tool" and isinstance(message.get("name"), str):
                item["name"] = message["name"]
            if role == "tool" and isinstance(message.get("tool_call_id"), str):
                item["tool_call_id"] = message["tool_call_id"]
            if role == "assistant" and isinstance(message.get("tool_calls"), list):
                item["tool_calls"] = message["tool_calls"]
            normalized.append(item)
        payload: dict[str, Any] = {"model": model, "messages": normalized, "stream": True}
        if options:
            payload["options"] = dict(options)
        if keep_alive is not None:
            payload["keep_alive"] = keep_alive
        if think is not None:
            if not isinstance(think, (bool, str)):
                raise ValueError("think must be a boolean, supported level string, or None")
            payload["think"] = think
        if tools is not None:
            if not isinstance(tools, Sequence) or isinstance(tools, (str, bytes)):
                raise ValueError("tools must be a sequence of tool definitions")
            payload["tools"] = list(tools)
        try:
            response = self._open("/api/chat", payload, timeout=self.stream_timeout)
            if cancellation is not None:
                cancellation.attach(response)
            with response:
                for raw in response:
                    if cancellation is not None and cancellation.cancelled:
                        break
                    if not raw.strip():
                        continue
                    try:
                        event = json.loads(raw)
                    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                        raise ProviderError("Ollama returned an invalid streaming response") from exc
                    if not isinstance(event, dict):
                        raise ProviderError("Ollama returned an invalid streaming response")
                    if event.get("error"):
                        raise ProviderError(str(event["error"]))
                    message = event.get("message")
                    text = message.get("content", "") if isinstance(message, dict) else ""
                    thinking = message.get("thinking", "") if isinstance(message, dict) else ""
                    tool_calls = message.get("tool_calls", []) if isinstance(message, dict) else []
                    if not isinstance(text, str):
                        raise ProviderError("Ollama stream contained non-text content")
                    if not isinstance(thinking, str):
                        raise ProviderError("Ollama stream contained non-text thinking content")
                    if not isinstance(tool_calls, list) or any(not isinstance(call, dict) for call in tool_calls):
                        raise ProviderError("Ollama stream contained invalid tool calls")
                    is_done = bool(event.get("done", False))
                    if text or thinking or is_done or tool_calls:
                        yield StreamChunk(
                            text=text,
                            done=is_done,
                            prompt_tokens=_as_int(event.get("prompt_eval_count")),
                            completion_tokens=_as_int(event.get("eval_count")),
                            total_duration_ns=_as_int(event.get("total_duration")),
                            load_duration_ns=_as_int(event.get("load_duration")),
                            prompt_duration_ns=_as_int(event.get("prompt_eval_duration")),
                            completion_duration_ns=_as_int(event.get("eval_duration")),
                            thinking=thinking,
                            tool_calls=tuple(tool_calls),
                            done_reason=(event.get("done_reason") if isinstance(event.get("done_reason"), str) else None),
                        )
        except ProviderError:
            raise
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            if cancellation is not None and cancellation.cancelled:
                return
            raise ProviderError(f"Ollama chat request failed: {exc}") from exc
        finally:
            if cancellation is not None and "response" in locals():
                cancellation.detach(response)


def _as_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None
