"""Run a bounded, objectively graded suite against Frontier's selected local model."""

from __future__ import annotations

import json
import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from frontier.benchmarking import run_benchmark
from frontier.intelligence_benchmark import (BENCHMARK_CASES, grade_answer,
                                             summarize_results, verify_frontier_answer,
                                             wait_for_benchmark_idle)
from frontier.providers.ollama import OllamaProvider
from frontier.resources import collect_resource_snapshot
from frontier.terminal import protected_workload_active, select_inference_options


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:11434",
                        help="Ollama loopback endpoint (default: installed local service)")
    args = parser.parse_args(argv)
    settings_path = ROOT / "config" / "settings.json"
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    model = settings.get("model")
    if settings.get("engine") != "ollama" or not isinstance(model, str) or model.lower().endswith(":cloud"):
        print("Refusing benchmark: settings must select an exact local Ollama model.", file=sys.stderr)
        return 2
    if protected_workload_active():
        print("Benchmark deferred: Roblox is active; no inference was started.", file=sys.stderr)
        return 3

    try:
        provider = OllamaProvider(base_url=args.base_url, timeout=10, stream_timeout=180)
    except (TypeError, ValueError) as exc:
        print(f"Refusing benchmark: invalid loopback provider ({type(exc).__name__}).", file=sys.stderr)
        return 2
    server_version = provider.version()
    if not server_version:
        print("Benchmark deferred: local Ollama is unavailable.", file=sys.stderr)
        return 3
    try:
        inventory = provider.list_models()
        resident = provider.running_models()
    except Exception as exc:
        print(f"Benchmark deferred: local model/resource inventory failed ({type(exc).__name__}).",
              file=sys.stderr)
        return 3
    descriptor = next((item for item in inventory if item.name == model and item.is_local), None)
    if descriptor is None:
        print(f"Benchmark deferred: selected model {model!r} is not installed locally; no download attempted.",
              file=sys.stderr)
        return 3
    other_models = [item for item in resident if item.get("name") != model]
    if other_models:
        print("Benchmark deferred: another model is resident in shared Ollama.", file=sys.stderr)
        return 3

    context = min(max(512, int(settings.get("context", 2048))), 2048)
    resources = collect_resource_snapshot()
    if (resources.gpu_utilization_percent is None or resources.gpu_utilization_percent > 25
            or (resources.cpu_percent is not None and resources.cpu_percent > 70)):
        print("Benchmark deferred: GPU/CPU telemetry is unavailable or a competing workload is active.",
              file=sys.stderr)
        return 3
    options = select_inference_options(
        context, 320, resources, model=model, resident_models=resident,
        model_size_bytes=descriptor.size_bytes,
    )
    options.update({"temperature": 0, "seed": 20261205})
    preexisting = any(item.get("name") == model for item in resident)
    keep_alive = None if preexisting else "5m"
    started = datetime.now(timezone.utc)
    path = None
    results = []
    try:
        for index, case in enumerate(BENCHMARK_CASES):
            ready, idle_reason = wait_for_benchmark_idle(
                resources_fn=collect_resource_snapshot, protected_fn=protected_workload_active,
                timeout_seconds=10, poll_interval=0.5)
            if not ready:
                for skipped in BENCHMARK_CASES[index:]:
                    results.append({"case_id": skipped.case_id, "category": skipped.category,
                                    "prompt": skipped.prompt, "passed": None,
                                    "check": f"skipped: {idle_reason}"})
                break
            try:
                measurement = run_benchmark(
                    provider, model,
                    [{"role": "system", "content":
                      "Follow the requested output format exactly. Do not add explanations, preambles, or Markdown unless the task explicitly requests them."},
                     {"role": "user", "content": case.prompt}], options,
                    label="frontier-objective-intelligence-v1", sample_interval=0.25,
                    keep_alive=keep_alive, think=False, include_output=True,
                )
                answer = measurement.pop("output_text", "")
                grade = grade_answer(case.case_id, answer)
                verification = verify_frontier_answer(case.case_id, case.prompt, answer)
                results.append({"case_id": case.case_id, "category": case.category,
                                "prompt": case.prompt, "response": answer, **grade,
                                "frontier_deterministic_verification": verification,
                                "measurement": measurement})
            except Exception as exc:
                results.append({"case_id": case.case_id, "category": case.category,
                                "prompt": case.prompt, "response": None, "passed": None,
                                "check": f"provider call failed: {type(exc).__name__}"})
                for skipped in BENCHMARK_CASES[index + 1:]:
                    results.append({"case_id": skipped.case_id, "category": skipped.category,
                                    "prompt": skipped.prompt, "passed": None,
                                    "check": "not run after provider failure"})
                break
    finally:
        if not preexisting:
            try:
                if any(item.get("name") == model for item in provider.running_models()):
                    provider.unload_model(model)
            except Exception as exc:
                print(f"Warning: selected model cleanup failed ({type(exc).__name__}).", file=sys.stderr)

    resource_after = collect_resource_snapshot()
    finished = datetime.now(timezone.utc)
    result = {
        "schema": "frontier.intelligence-benchmark.v1",
        "started_utc": started.isoformat(timespec="seconds").replace("+00:00", "Z"),
        "finished_utc": finished.isoformat(timespec="seconds").replace("+00:00", "Z"),
        "elapsed_seconds": round((finished - started).total_seconds(), 3),
        "model": model,
        "provider_base_url": provider.base_url,
        "server_version": server_version,
        "model_digest": descriptor.digest,
        "model_size_bytes": descriptor.size_bytes,
        "requested_context": context,
        "execution_device": "cpu" if options.get("num_gpu") == 0 else "ollama_default_placement",
        "options": options,
        "roblox_active_at_start": False,
        "preexisting_model_resident": preexisting,
        "resource_after": {
            "available_ram_gib": resource_after.available_ram_gib,
            "available_vram_gib": resource_after.available_vram_gib,
            "gpu_utilization_percent": resource_after.gpu_utilization_percent,
            "cpu_percent": resource_after.cpu_percent,
        },
        "tasks": results,
        "score": summarize_results(results),
        "limitations": [
            "Five custom deterministic acceptance cases, not a standardized benchmark suite.",
            "One temperature-zero generation per case; no repeated-run confidence intervals.",
            "The small code grader uses a restricted AST and fixed inputs; it does not establish general code safety.",
            "The evidence task checks abstention on one synthetic prompt, not broad factuality.",
            "Resource peaks are sampled by the shared single-request benchmark recorder.",
        ],
    }
    stamp = started.strftime("%Y%m%d-%H%M%S")
    output_dir = ROOT / "reports" / "e2e"
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"intelligence-benchmark-{stamp}.json"
    suffix = 1
    while path.exists():
        path = output_dir / f"intelligence-benchmark-{stamp}-{suffix}.json"
        suffix += 1
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"score": result["score"], "model": model,
                      "server_version": server_version, "device": result["execution_device"],
                      "elapsed_seconds": result["elapsed_seconds"], "evidence": str(path)}, indent=2))
    return 0 if result["score"]["failed"] == 0 and result["score"]["unscored"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
