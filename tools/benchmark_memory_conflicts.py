"""Measure bounded negation-candidate scan on a synthetic SQLite memory set."""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from frontier.knowledge import LocalKnowledgeBase


def run(output: Path) -> dict:
    with tempfile.TemporaryDirectory(prefix="frontier-memory-conflicts-") as folder:
        store = LocalKnowledgeBase(Path(folder) / "knowledge.sqlite3")
        try:
            timestamp = datetime.now(timezone.utc).isoformat()
            store._db.executemany(
                "INSERT INTO memories(text,source,created_at) VALUES(?,?,?)",
                [(f"Synthetic record number {index} stores marker {index}", "synthetic", timestamp)
                 for index in range(498)]
                + [("The office is in London", "synthetic", timestamp),
                   ("The office is not in London", "synthetic", timestamp)],
            )
            store._db.commit()
            durations = []
            result = []
            for _ in range(10):
                started = time.perf_counter()
                result = store.negation_conflicts(scan_limit=500)
                durations.append(time.perf_counter() - started)
            if len(result) != 1 or store.active_memory_count() != 500:
                raise RuntimeError(f"unexpected synthetic result: {len(result)} candidates")
            ordered = sorted(durations)
            data = {
                "schema": "frontier.memory-negation-candidates-benchmark.v1",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "fixture": "500 synthetic active SQLite memories; one exact-word opposite-negation pair",
                "iterations": len(durations),
                "scan_limit": 500,
                "expected_candidates": 1,
                "actual_candidates": len(result),
                "candidate_memory_ids": [result[0]["first"]["id"], result[0]["second"]["id"]],
                "latency_ms": {
                    "median": round(statistics.median(durations) * 1000, 3),
                    "p95": round(ordered[math.ceil(0.95 * len(ordered)) - 1] * 1000, 3),
                    "max": round(max(durations) * 1000, 3),
                },
                "passed": True,
                "limitations": [
                    "Synthetic exact wording only; no paraphrase or changed-value contradiction evaluation.",
                    "SQLite test database only; no production user memories were accessed.",
                    "Latency measures deterministic local candidate comparison, not model reasoning.",
                ],
            }
        finally:
            store.close()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return data


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/e2e/memory-conflicts-20261205.json")
    args = parser.parse_args()
    result = run(args.output)
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
