"""Capability registry loader. Only locally tested records are routable."""

from __future__ import annotations

import json
from pathlib import Path

from .routing import ModelCapability


def load_model_capabilities(path: str | Path) -> list[ModelCapability]:
    registry = Path(path)
    if not registry.exists():
        return []
    try:
        payload = json.loads(registry.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read capability registry: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("unsupported capability registry schema")
    items = payload.get("models")
    if not isinstance(items, list):
        raise ValueError("capability registry must contain a models list")
    result = []
    for item in items:
        if not isinstance(item, dict) or item.get("tested") is not True or item.get("local") is not True:
            continue
        name, capabilities = item.get("name"), item.get("capabilities")
        if not isinstance(name, str) or name.lower().endswith(":cloud"):
            continue
        if not isinstance(capabilities, list) or not capabilities or not all(isinstance(c, str) for c in capabilities):
            continue
        result.append(ModelCapability(
            model=name,
            capabilities=frozenset(c.lower() for c in capabilities),
            max_context=_int_or_none(item.get("max_context")),
            min_vram_gib=_float_or_none(item.get("min_vram_gib")),
            min_ram_gib=_float_or_none(item.get("min_ram_gib")),
            benchmark_generation_tps=_float_or_none(item.get("benchmark_generation_tps")),
            benchmark_quality=_float_or_none(item.get("benchmark_quality")),
            backend=item.get("backend") if isinstance(item.get("backend"), str) else None,
            execution_device=item.get("execution_device") if isinstance(item.get("execution_device"), str) else None,
            num_threads=_int_or_none(item.get("num_threads")),
            evidence_path=item.get("evidence_path") if isinstance(item.get("evidence_path"), str) else None,
        ))
    return result


def _int_or_none(value):
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def _float_or_none(value):
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None
