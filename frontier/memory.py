"""Context budgeting from validated, backend-specific memory profiles only."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelMemoryProfile:
    model_digest: str
    backend: str
    weight_vram_bytes: int
    kv_bytes_per_token: int
    fixed_overhead_bytes: int
    safety_margin_bytes: int
    source: str
    validated: bool


@dataclass(frozen=True)
class ContextAllocation:
    status: str
    context_tokens: int | None
    predicted_vram_bytes: int | None
    budget_vram_bytes: int | None
    reason: str


def load_memory_profile(path: str | Path, model_digest: str, backend: str) -> ModelMemoryProfile | None:
    """Read only an exact, validated profile for the requested digest/backend."""
    registry = Path(path)
    if not registry.exists():
        return None
    try:
        payload = json.loads(registry.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read memory profile registry: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("unsupported memory profile registry schema")
    entries = payload.get("profiles")
    if not isinstance(entries, list):
        raise ValueError("memory profile registry must contain a profiles list")
    for entry in entries:
        if (not isinstance(entry, dict) or entry.get("validated") is not True
                or entry.get("local") is not True
                or entry.get("model_digest") != model_digest
                or entry.get("backend") != backend):
            continue
        try:
            return ModelMemoryProfile(
                model_digest=model_digest,
                backend=backend,
                weight_vram_bytes=entry["weight_vram_bytes"],
                kv_bytes_per_token=entry["kv_bytes_per_token"],
                fixed_overhead_bytes=entry["fixed_overhead_bytes"],
                safety_margin_bytes=entry["safety_margin_bytes"],
                source=entry["source"],
                validated=True,
            )
        except (KeyError, TypeError) as exc:
            raise ValueError("validated memory profile is missing measured fields") from exc
    return None


def allocate_context(
    requested_context: int,
    available_vram_bytes: int | None,
    profile: ModelMemoryProfile | None,
    *,
    model_digest: str | None = None,
    backend: str | None = None,
    min_context: int = 512,
    alignment: int = 128,
) -> ContextAllocation:
    """Choose a context only from an exact backend/model memory profile.

    Prediction is `weights + fixed overhead + KV bytes/token * context`.
    The profile must be validated for the model digest and the active backend.
    Unknown memory values never produce a guessed context; callers can retain
    their current engine default and surface the reason to the user.
    """
    if requested_context <= 0 or min_context <= 0 or alignment <= 0:
        raise ValueError("requested context, minimum context, and alignment must be positive")
    if min_context > requested_context:
        raise ValueError("minimum context cannot exceed requested context")
    if profile is None or not profile.validated:
        return ContextAllocation("unprofiled", None, None, None,
                                 "No validated memory profile; keep the engine's current context setting.")
    if model_digest != profile.model_digest or backend != profile.backend:
        return ContextAllocation("unprofiled", None, None, None,
                                 "Memory profile does not match this exact model digest and backend.")
    values = (profile.weight_vram_bytes, profile.kv_bytes_per_token,
              profile.fixed_overhead_bytes, profile.safety_margin_bytes)
    if (not profile.model_digest or not profile.backend or not profile.source
            or any(not isinstance(value, int) or isinstance(value, bool) or value < 0 for value in values)
            or profile.weight_vram_bytes <= 0 or profile.kv_bytes_per_token <= 0):
        raise ValueError("validated profile is missing model/backend/source or contains invalid memory values")
    if available_vram_bytes is None or available_vram_bytes <= 0:
        return ContextAllocation("unprofiled", None, None, None,
                                 "Available VRAM is unknown; keep the engine's current context setting.")
    budget = available_vram_bytes - profile.safety_margin_bytes
    if budget <= 0:
        return ContextAllocation("no_fit", None, None, budget,
                                 "Available VRAM is below the validated safety margin.")

    def estimate(context: int) -> int:
        return profile.weight_vram_bytes + profile.fixed_overhead_bytes + profile.kv_bytes_per_token * context

    requested_bytes = estimate(requested_context)
    if requested_bytes <= budget:
        return ContextAllocation("fit", requested_context, requested_bytes, budget,
                                 "Requested context fits the validated profile and safety margin.")
    maximum = ((budget - profile.weight_vram_bytes - profile.fixed_overhead_bytes)
               // profile.kv_bytes_per_token)
    selected = min(requested_context, maximum)
    selected = (selected // alignment) * alignment
    if selected < min_context:
        return ContextAllocation("no_fit", None, None, budget,
                                 "No aligned context at or above the minimum fits the validated profile.")
    return ContextAllocation("reduced", selected, estimate(selected), budget,
                             f"Context reduced from {requested_context} to {selected} to stay inside the measured VRAM budget.")
