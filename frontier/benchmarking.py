"""Privacy-conscious single-request inference measurements."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

from .resources import collect_resource_snapshot


def _matches_worker_process(name: str, parent_name: str | None,
                            prefixes: Sequence[str],
                            parent_prefixes: Mapping[str, Sequence[str]]) -> bool:
    name = name.casefold()
    parent_name = (parent_name or "").casefold()
    if any(name.startswith(prefix.casefold()) for prefix in prefixes):
        return True
    return any(
        name.startswith(child_prefix.casefold())
        and any(parent_name.startswith(parent_prefix.casefold()) for parent_prefix in allowed_parents)
        for child_prefix, allowed_parents in parent_prefixes.items()
    )


class _ResourceSampler:
    """Sample client and backend-named worker processes plus host RAM/CPU."""

    def __init__(self, interval: float, worker_name_prefixes=(), worker_parent_name_prefixes=None):
        self.interval = interval
        self.worker_name_prefixes = tuple(name.casefold() for name in worker_name_prefixes)
        self.worker_parent_name_prefixes = {
            name.casefold(): tuple(parent.casefold() for parent in parents)
            for name, parents in (worker_parent_name_prefixes or {}).items()
        }
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.samples = 0
        self.peak_client_rss_bytes: int | None = None
        self.peak_worker_rss_bytes: int | None = None
        self.peak_worker_cpu_percent: float | None = None
        self.worker_samples = 0
        self.worker_process_names: set[str] = set()
        self.minimum_system_available_bytes: int | None = None
        self.peak_process_cpu_percent: float | None = None
        self.peak_host_cpu_percent: float | None = None

    def _sample(self):
        try:
            import psutil
            process = psutil.Process()
        except Exception:
            return
        while not self.stop_event.is_set():
            try:
                rss = process.memory_info().rss
                available = psutil.virtual_memory().available
                process_cpu = process.cpu_percent(interval=None)
                host_cpu = psutil.cpu_percent(interval=None)
                self.samples += 1
                self.peak_client_rss_bytes = max(self.peak_client_rss_bytes or 0, rss)
                self.minimum_system_available_bytes = min(
                    self.minimum_system_available_bytes or available, available
                )
                self.peak_process_cpu_percent = max(self.peak_process_cpu_percent or 0.0, process_cpu)
                self.peak_host_cpu_percent = max(self.peak_host_cpu_percent or 0.0, host_cpu)
                worker_rss = worker_cpu = 0.0
                for candidate in psutil.process_iter(("name", "memory_info")):
                    try:
                        worker_name = (candidate.info.get("name") or "").casefold()
                        parent_name = None
                        if any(worker_name.startswith(prefix)
                               for prefix in self.worker_parent_name_prefixes):
                            parent_name = candidate.parent().name()
                        if _matches_worker_process(worker_name, parent_name,
                                                   self.worker_name_prefixes,
                                                   self.worker_parent_name_prefixes):
                            worker_rss += candidate.info["memory_info"].rss
                            worker_cpu += candidate.cpu_percent(interval=None)
                            self.worker_process_names.add(worker_name)
                    except (psutil.NoSuchProcess, psutil.AccessDenied, KeyError):
                        continue
                if worker_rss:
                    self.worker_samples += 1
                    self.peak_worker_rss_bytes = max(self.peak_worker_rss_bytes or 0, int(worker_rss))
                    self.peak_worker_cpu_percent = max(self.peak_worker_cpu_percent or 0.0, worker_cpu)
            except Exception:
                pass
            self.stop_event.wait(self.interval)

    def start(self):
        self.thread = threading.Thread(target=self._sample, name="frontier-benchmark-resources", daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=max(1.0, self.interval * 2))


def run_benchmark(
    provider,
    model: str,
    messages: Sequence[Mapping[str, str]],
    options: Mapping[str, Any] | None = None,
    *,
    label: str | None = None,
    sample_interval: float = 0.5,
    keep_alive: str | int | None = None,
    think: bool | str | None = None,
    include_output: bool = False,
) -> dict[str, Any]:
    """Run one inference and return reproducible metadata without prompt text.

    Prompt contents are represented only by a SHA-256 hash and byte length.
    Resource maxima are sampled estimates, not hardware-counter guarantees.
    """
    if not model or not messages:
        raise ValueError("model and at least one message are required")
    if not isinstance(sample_interval, (int, float)) or sample_interval <= 0:
        raise ValueError("sample_interval must be positive")
    canonical_messages = json.dumps(list(messages), ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":")).encode("utf-8")
    started_utc = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    before = collect_resource_snapshot()
    sampler = _ResourceSampler(float(sample_interval),
                               getattr(provider, "resource_process_name_prefixes", ()),
                               getattr(provider, "resource_process_parent_name_prefixes", {}))
    sampler.start()
    started = time.perf_counter()
    first_token_seconds: float | None = None
    output_parts: list[str] = []
    prompt_tokens = completion_tokens = None
    load_duration_ns = total_duration_ns = None
    prompt_duration_ns = completion_duration_ns = None
    try:
        for chunk in provider.stream_chat(model, messages, options or {},
                                          keep_alive=keep_alive, think=think):
            elapsed = time.perf_counter() - started
            if chunk.text:
                if first_token_seconds is None:
                    first_token_seconds = elapsed
                output_parts.append(chunk.text)
            if chunk.prompt_tokens is not None:
                prompt_tokens = chunk.prompt_tokens
            if chunk.completion_tokens is not None:
                completion_tokens = chunk.completion_tokens
            if getattr(chunk, "load_duration_ns", None) is not None:
                load_duration_ns = chunk.load_duration_ns
            if getattr(chunk, "total_duration_ns", None) is not None:
                total_duration_ns = chunk.total_duration_ns
            if getattr(chunk, "prompt_duration_ns", None) is not None:
                prompt_duration_ns = chunk.prompt_duration_ns
            if getattr(chunk, "completion_duration_ns", None) is not None:
                completion_duration_ns = chunk.completion_duration_ns
    finally:
        sampler.stop()
    elapsed = time.perf_counter() - started
    after = collect_resource_snapshot()
    context_record = {"requested_context": (options or {}).get("num_ctx"),
                      "actual_context": None, "source": "Ollama /api/ps after request"}
    if hasattr(provider, "running_models"):
        try:
            rows = provider.running_models()
            resident = next((row for row in rows if row.get("name") == model), None)
            if resident:
                observed = resident.get("context_length")
                if isinstance(observed, int) and not isinstance(observed, bool):
                    context_record["actual_context"] = observed
            else:
                context_record["source"] = "model not resident in /api/ps after request"
        except Exception as exc:
            context_record["source"] = "actual context unavailable: " + type(exc).__name__
    output = "".join(output_parts).encode("utf-8")
    generation_tps = (completion_tokens / (completion_duration_ns / 1_000_000_000)
                      if completion_tokens is not None and completion_duration_ns and completion_duration_ns > 0
                      else None)
    prompt_tps = (prompt_tokens / (prompt_duration_ns / 1_000_000_000)
                  if prompt_tokens is not None and prompt_duration_ns and prompt_duration_ns > 0
                  else None)
    record = {
        "schema": "mylocalai.frontier.benchmark.v1",
        "kind": "single_request",
        "started_utc": started_utc,
        "label": label,
        "provider": getattr(provider, "provider_name", type(provider).__name__),
        "model": model,
        "messages_sha256": hashlib.sha256(canonical_messages).hexdigest(),
        "prompt_utf8_bytes": len(canonical_messages),
        "options": dict(options or {}),
        "context": context_record,
        "keep_alive": keep_alive,
        "think": think,
        "elapsed_seconds": elapsed,
        "first_token_seconds": first_token_seconds,
        "provider_load_duration_ns": load_duration_ns,
        "provider_total_duration_ns": total_duration_ns,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "prompt_duration_ns": prompt_duration_ns,
        "completion_duration_ns": completion_duration_ns,
        "prompt_tokens_per_second": prompt_tps,
        "generation_tokens_per_second": generation_tps,
        "output_sha256": hashlib.sha256(output).hexdigest(),
        "output_utf8_bytes": len(output),
        "resource_sampling": {
            "interval_seconds": float(sample_interval),
            "samples": sampler.samples,
            "client_process_peak_rss_bytes_sampled": sampler.peak_client_rss_bytes,
            "backend_process_peak_rss_bytes_sampled": sampler.peak_worker_rss_bytes,
            "backend_process_peak_cpu_percent_sampled": sampler.peak_worker_cpu_percent,
            "backend_process_samples": sampler.worker_samples,
            "backend_process_names": sorted(sampler.worker_process_names),
            "system_min_available_ram_bytes_sampled": sampler.minimum_system_available_bytes,
            "process_peak_cpu_percent_sampled": sampler.peak_process_cpu_percent,
            "host_peak_cpu_percent_sampled": sampler.peak_host_cpu_percent,
        },
        "gpu_before": _resource_record(before),
        "gpu_after": _resource_record(after),
        "limitations": [
            "This record measures one request; compare multiple warmed and cold repetitions before ranking engines.",
            "CPU/RAM peaks are sampled and can miss short spikes.",
            "GPU readings are system-wide snapshots and cannot attribute utilization to this request.",
            "Prompt and output text are not persisted; hashes alone do not reproduce the request.",
            "Per-phase tokens/second are reported only when the provider returns phase duration metadata.",
        ],
    }
    if include_output:
        record["output_text"] = output.decode("utf-8")
    return record


def _resource_record(snapshot) -> dict[str, Any]:
    return {
        "available_vram_gib": snapshot.available_vram_gib,
        "total_vram_gib": snapshot.total_vram_gib,
        "gpu_utilization_percent": snapshot.gpu_utilization_percent,
        "available_ram_gib": snapshot.available_ram_gib,
        "total_ram_gib": snapshot.total_ram_gib,
        "cpu_percent": snapshot.cpu_percent,
        "gpu_name": snapshot.gpu_name,
        "diagnostic": snapshot.diagnostic,
    }
