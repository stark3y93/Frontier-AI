"""Exercise confirmed memory correction with Frontier's cached local embedder."""

from __future__ import annotations

import argparse
import io
import json
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rich.console import Console

from frontier.terminal import FrontierTerminal


def run() -> dict:
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="frontier-memory-correction-") as folder:
        terminal = FrontierTerminal(data_dir=folder, console=Console(file=io.StringIO()))
        try:
            terminal.vector_memory.check_local()  # local_files_only; no download fallback
            terminal.semantic_memory_enabled = True
            old_text = "The synthetic test user's favorite color is green."
            new_text = "The synthetic test user's favorite color is blue."
            old_id = terminal.knowledge.remember(old_text, source="benchmark")
            terminal.vector_memory.index(f"memory/{old_id}", old_text, kind="memory")
            with patch("frontier.terminal.Confirm.ask", return_value=True):
                terminal._memory_command(f"correct {old_id} {new_text}")

            old = terminal.knowledge.get_memory(old_id)
            if old is None or old["superseded_by"] is None:
                raise AssertionError("prior fact was not retained as superseded history")
            new_id = int(old["superseded_by"])
            new = terminal.knowledge.get_memory(new_id)
            if new is None or new["text"] != new_text or new["superseded_by"] is not None:
                raise AssertionError("replacement fact is not the active memory")

            raw = terminal.vector_memory.search("favorite color green", limit=8, kind="memory")
            if any(item["source"] == f"memory/{old_id}" for item in raw):
                raise AssertionError("old memory vectors remain in the local vector index")
            retrieved, counts = terminal._hybrid_local_retrieval("favorite color green", limit=8)
            if any(old_text in item["text"] for item in retrieved):
                raise AssertionError("superseded text leaked into active hybrid retrieval")
            if not any(item.get("source") == f"memory/{new_id}" for item in retrieved):
                raise AssertionError("active replacement was not found by hybrid retrieval")

            return {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "status": "passed",
                "fixture": "synthetic memory only",
                "embedding_model": terminal.vector_memory.model_name,
                "cache_dir": str(terminal.vector_memory.cache_dir),
                "local_files_only": True,
                "downloaded_weights": False,
                "old_memory_id": old_id,
                "replacement_memory_id": new_id,
                "active_memory_count": terminal.knowledge.active_memory_count(),
                "total_memory_count": terminal.knowledge.memory_count(),
                "old_vector_source_present": any(item["source"] == f"memory/{old_id}" for item in raw),
                "hybrid_result_sources": [item.get("source") for item in retrieved],
                "hybrid_result_count": len(retrieved),
                "verified_semantic_results": counts["semantic"],
                "old_text_leaked": False,
                "elapsed_seconds": round(time.perf_counter() - started, 3),
            }
        finally:
            terminal.knowledge.close()
            terminal.vector_memory.close()
            terminal.store.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None, help="write JSON result to this path")
    args = parser.parse_args()
    result = run()
    rendered = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
