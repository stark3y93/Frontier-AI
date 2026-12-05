"""Run an isolated real-Qwen test of FTS-backed conversation episode recall."""

from __future__ import annotations

import argparse
import io
import json
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rich.console import Console

from frontier.resources import collect_resource_snapshot
from frontier.skills import SkillRegistry
from frontier.terminal import FrontierTerminal, protected_workload_active


EXPECTED_COMMAND = "python -m sphinx -b html docs docs/_build"
QUERY = "From the previous documentation task, what exact command built the guide?"
REQUIRED_COMMAND_TERMS = ("python", "sphinx", "-b", "html", "docs", "docs/_build")


def command_evidence(answer: str) -> dict[str, bool]:
    normalized = answer.casefold().replace("`", "").replace("*", "")
    return {term: term in normalized for term in REQUIRED_COMMAND_TERMS}


def run() -> dict:
    if protected_workload_active():
        raise RuntimeError("episodic acceptance deferred: a protected workload is active")
    resources = collect_resource_snapshot()
    if (resources.gpu_utilization_percent is None
            or resources.gpu_utilization_percent > 25
            or (resources.cpu_percent is not None and resources.cpu_percent > 70)):
        raise RuntimeError("episodic acceptance deferred: CPU/GPU load exceeds the local test budget")
    if resources.available_vram_gib is not None and resources.available_vram_gib < 5.0:
        raise RuntimeError("episodic acceptance deferred: less than 5 GiB VRAM is free")

    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="frontier-episodic-acceptance-") as folder:
        rendered = io.StringIO()
        terminal = FrontierTerminal(workspace=folder, data_dir=folder,
                                    console=Console(file=rendered))
        try:
            terminal.skills = SkillRegistry([], state_path=Path(folder) / "skills.json",
                                            lab_dir=Path(folder) / "skill-lab")
            terminal.agent_enabled = False
            terminal.semantic_memory_enabled = False
            terminal.episodic_memory_enabled = True
            terminal.mode = "fast"
            terminal.keep_alive = "1m"
            if terminal.provider_key != "ollama" or terminal.model != "qwen3:8b":
                raise RuntimeError("acceptance requires the manually selected local qwen3:8b route")

            previous = terminal.store.create_conversation("Synthetic documentation build task")
            terminal.store.append_message(previous, "user", "How do I build the documentation guide?")
            terminal.store.append_message(previous, "assistant", f"The verified command was `{EXPECTED_COMMAND}`.")
            ranked = terminal.store.search_history(QUERY, limit=2,
                                                   exclude_conversation_id=terminal.conversation_id)
            if not ranked or ranked[0]["conversation_id"] != previous:
                raise AssertionError("FTS5 did not retrieve the seeded prior episode")

            terminal._send(QUERY)
            answers = [item["content"] for item in terminal.messages
                       if item.get("role") == "assistant"]
            answer = answers[-1] if answers else ""
            terms = command_evidence(answer)
            source_seen = f"conversation/{previous}" in rendered.getvalue()
            passed = source_seen and all(terms.values())
            return {
                "schema": "frontier.episodic-memory-acceptance.v1",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "model": "qwen3:8b",
                "provider": "local loopback Ollama",
                "primary_model_selection_changed": False,
                "fixture": "synthetic conversation in a temporary SQLite database",
                "fts5_candidate_source": ranked[0]["source"],
                "retrieved_episode_title": ranked[0]["title"],
                "answer": answer,
                "source_visible_in_frontier": source_seen,
                "required_command_terms": terms,
                "passed": passed,
                "elapsed_seconds": round(time.perf_counter() - started, 3),
                "limitations": [
                    "One real-model episode-recall task is an integration smoke test, not a general memory-quality benchmark.",
                    "A prior assistant response is historical context, not independent evidence that the command is currently valid.",
                    "No production conversation history or personal content was accessed.",
                ],
            }
        finally:
            terminal.knowledge.close()
            terminal.vector_memory.close()
            terminal.store.close()
            try:
                terminal.provider.unload_model("qwen3:8b")
            except Exception:
                pass


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    result = run()
    rendered = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
