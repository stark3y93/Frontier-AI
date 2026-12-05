"""Read-only system and GPU resource telemetry."""

from __future__ import annotations

import shutil
import subprocess
import os
from pathlib import Path

from .routing import ResourceSnapshot

GIB = 1024 ** 3


def _disk_free_gib(path: str | Path) -> float | None:
    """Return free GiB on the nearest existing path, without blocking telemetry."""
    try:
        candidate = Path(path).expanduser().resolve()
        probe = candidate
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        return round(shutil.disk_usage(probe).free / GIB, 3)
    except (OSError, RuntimeError, TypeError, ValueError):
        return None


def parse_nvidia_smi_row(row: str) -> tuple[str, float, float, float] | None:
    fields = [part.strip() for part in row.strip().split(",")]
    if len(fields) != 4:
        return None
    try:
        total_mb, free_mb, utilization = map(float, fields[1:])
    except ValueError:
        return None
    if total_mb <= 0 or free_mb < 0 or free_mb > total_mb or not 0 <= utilization <= 100:
        return None
    return fields[0], total_mb / 1024, free_mb / 1024, utilization


def collect_resource_snapshot(*, project_path: str | Path | None = None,
                              model_store_path: str | Path | None = None) -> ResourceSnapshot:
    project = Path(project_path) if project_path is not None else Path(__file__).resolve().parents[1]
    configured_store = (model_store_path if model_store_path is not None
                        else os.environ.get("OLLAMA_MODELS") or Path.home() / ".ollama" / "models")
    store = Path(configured_store).expanduser()
    project_free = _disk_free_gib(project)
    model_store_free = _disk_free_gib(store)
    store_path = str(store.resolve())
    try:
        import psutil
        memory = psutil.virtual_memory()
        ram_available = memory.available / GIB
        ram_total = memory.total / GIB
        cpu = float(psutil.cpu_percent(interval=None))
    except Exception as exc:  # telemetry is optional and must never block routing
        ram_available = ram_total = cpu = None
        diagnostic = f"RAM/CPU telemetry unavailable: {type(exc).__name__}"
    else:
        diagnostic = None

    nvidia_smi = shutil.which("nvidia-smi")
    gpu = None
    if nvidia_smi:
        try:
            result = subprocess.run(
                [nvidia_smi, "--query-gpu=name,memory.total,memory.free,utilization.gpu",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=2, check=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            rows = [parse_nvidia_smi_row(line) for line in result.stdout.splitlines() if line.strip()]
            gpu = next((row for row in rows if row is not None), None)
            if gpu is None:
                diagnostic = (diagnostic + "; " if diagnostic else "") + "nvidia-smi returned no parseable GPU row"
        except Exception as exc:
            diagnostic = (diagnostic + "; " if diagnostic else "") + f"GPU telemetry unavailable: {type(exc).__name__}"
    else:
        diagnostic = (diagnostic + "; " if diagnostic else "") + "nvidia-smi not found"
    if gpu is None:
        return ResourceSnapshot(None, ram_available, None, ram_total, cpu,
                                diagnostic=diagnostic, project_disk_free_gib=project_free,
                                model_store_disk_free_gib=model_store_free,
                                model_store_path=store_path)
    name, total_vram, free_vram, gpu_util = gpu
    return ResourceSnapshot(free_vram, ram_available, total_vram, ram_total,
                            cpu, gpu_util, name, diagnostic, project_free,
                            model_store_free, store_path)
