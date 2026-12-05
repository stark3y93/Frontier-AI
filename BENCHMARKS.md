# Benchmarks

These are small engineering experiments on synthetic fixtures, not standardized intelligence tests. Results are reported as recorded; no general intelligence or commercial-system comparison is implied.

## Three-case record comparison

**Run date:** 2026-12-05. **Model:** Ollama `qwen3:8b`; same recorded model digest in the compared paths. The harness used three independently authored synthetic cases covering adversarial notes/reordered fields, selecting the correct second file with line evidence, and integer-cent arithmetic beyond IEEE-754 exact integer range.

| Path | Exact cases | Observed median latency |
|---|---:|---:|
| Standalone model answer | 0/3 | 5.313 s |
| Deterministic `compare_records` tool | 3/3 | Not reported as a comparable model latency |
| Frontier required-tool workflow with final contract | 3/3 | 6.265 s |

Standalone subchecks were: record ID 3/3, date 2/3, exact amount 0/3 and exact file/line evidence 0/3. The model's total exact score is the conjunction of required fields, so partial correctness still scores as not exact. The small latency medians describe those runs only; they do not establish speed or causal claims.

The deterministic operation extracts and calculates structured fields, while Frontier's workflow requires the tool and validates the final schema, amount and cited source lines. This addresses a failure mode in this narrow workflow; it does not show that workflows improve arbitrary tasks.

## Generated skill experiment

An earlier single synthetic two-record task scored **3/5** without the generated skill and **3/5** with it (quality delta 0). Both missed exact calculation and line-evidence requirements. The skill was not promoted into the production catalog. This negative result demonstrates that adding instructions alone did not fix the failure.

## Reproduction

From a configured local installation with Ollama and `qwen3:8b` already available:

```powershell
python tools/benchmark_record_holdout.py --help
python tools/benchmark_generated_skill_execution.py --help
```

Consult each script's CLI help before running a live-model experiment. Runs may use CPU/GPU and consume local resources. The sanitized repository includes the harnesses but not raw private telemetry, model weights or local fixture paths. Live acceptance results above came from the local project artifacts on 2026-12-05; those artifacts and all raw answers are not included in this public source tree.

## Reproducibility limits

The original run metadata contains environment-specific resource snapshots and hashes and is intentionally excluded. The model digest, task categories, objective checks and aggregate scores are preserved here. A future public reproduction should publish a synthetic fixture, exact scoring code and sanitized raw result as a versioned artifact. Treat the current aggregate as a reported local result, not independently reproduced evidence.
