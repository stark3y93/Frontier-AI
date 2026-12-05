"""Deterministic routing based only on recorded capabilities and live budgets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class ResourceSnapshot:
    available_vram_gib: float | None
    available_ram_gib: float | None
    total_vram_gib: float | None = None
    total_ram_gib: float | None = None
    cpu_percent: float | None = None
    gpu_utilization_percent: float | None = None
    gpu_name: str | None = None
    diagnostic: str | None = None
    project_disk_free_gib: float | None = None
    model_store_disk_free_gib: float | None = None
    model_store_path: str | None = None


@dataclass(frozen=True)
class ModelCapability:
    model: str
    capabilities: frozenset[str]
    max_context: int | None = None
    min_vram_gib: float | None = None
    min_ram_gib: float | None = None
    benchmark_generation_tps: float | None = None
    benchmark_quality: float | None = None
    backend: str | None = None
    execution_device: str | None = None
    num_threads: int | None = None
    evidence_path: str | None = None


@dataclass(frozen=True)
class RouteDecision:
    model: str | None
    reason: str
    required_capability: str


_MODE_CAPABILITY = {
    "instant": "chat",
    "balanced": "chat",
    "maximum_intelligence": "reasoning",
    "deep_reasoning": "reasoning",
    "coding": "coding",
    "deep_research": "research",
    "research": "research",
    "vision": "vision",
    "voice": "speech",
    "gaming": "chat",
    "afk": "background",
    "experimental": "experimental",
    "automatic": "chat",
}


def choose_model(
    mode: str,
    models: Iterable[ModelCapability],
    resources: ResourceSnapshot,
    required_context: int | None = None,
) -> RouteDecision:
    """Select a tested local capability that fits current resource evidence.

    Unknown capabilities and unknown resource budgets are never guessed. The
    caller must provide registry entries from tested provider/model probes.
    """
    normalized_mode = mode.strip().lower().replace(" ", "_")
    required = _MODE_CAPABILITY.get(normalized_mode)
    if required is None:
        return RouteDecision(None, f"Unknown routing mode: {mode}", "")
    candidates = [m for m in models if required in m.capabilities]
    if not candidates:
        return RouteDecision(None, f"No measured local model capability is available for {required}.", required)
    eligible: list[ModelCapability] = []
    rejected_resource = False
    rejected_context = False
    for candidate in candidates:
        if required_context and candidate.max_context is not None and candidate.max_context < required_context:
            rejected_context = True
            continue
        if required_context and candidate.max_context is None:
            rejected_context = True
            continue
        if candidate.min_vram_gib is not None:
            if resources.available_vram_gib is None or resources.available_vram_gib < candidate.min_vram_gib:
                rejected_resource = True
                continue
        if candidate.min_ram_gib is not None:
            if resources.available_ram_gib is None or resources.available_ram_gib < candidate.min_ram_gib:
                rejected_resource = True
                continue
        eligible.append(candidate)
    if not eligible:
        if rejected_resource:
            return RouteDecision(None, "No measured candidate fits the available VRAM/RAM budget.", required)
        if rejected_context:
            return RouteDecision(None, "No measured candidate supports the requested context length.", required)
        return RouteDecision(None, f"No eligible model for {required}.", required)
    if normalized_mode in {"maximum_intelligence", "deep_reasoning"}:
        eligible.sort(key=lambda m: (m.benchmark_quality if m.benchmark_quality is not None else -1.0,
                                     m.benchmark_generation_tps if m.benchmark_generation_tps is not None else -1.0),
                      reverse=True)
    else:
        eligible.sort(key=lambda m: (m.benchmark_generation_tps if m.benchmark_generation_tps is not None else -1.0,
                                     m.benchmark_quality if m.benchmark_quality is not None else -1.0),
                      reverse=True)
    selected = eligible[0]
    return RouteDecision(selected.model,
                         f"Selected {selected.model}: measured {required} capability fits current resource budget.",
                         required)
