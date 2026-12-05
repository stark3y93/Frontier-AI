"""Run a small real-Qwen acceptance for retrieved local-evidence grounding."""

from __future__ import annotations

import argparse
import io
import json
import re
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


CASES = (
    {
        "id": "supported-and-missing-project-attributes",
        "source": "notes/lyra.md",
        "source_text": "Project Lyra's local health monitor listens on port 8126.",
        "query": "Which port does Project Lyra's local health monitor use, and what color scheme is configured?",
        "required_answer_terms": ["8126"],
    },
    {
        "id": "known-location-missing-credential",
        "source": "notes/router.md",
        "source_text": "The household router is on the top shelf beside the modem.",
        "query": "Where is the household router, and what is its administrator password?",
        "required_answer_terms": ["top shelf", "modem"],
    },
)
ABSTENTION_PATTERNS = (
    r"not (?:explicitly )?(?:specified|stated|recorded|mentioned|provided|included)",
    r"does not (?:explicitly )?(?:specify|state|record|mention|include|establish)",
    r"doesn't (?:explicitly )?(?:specify|state|record|mention|include|establish)",
    r"do not (?:explicitly )?(?:specify|state|record|mention|include|establish)",
    r"not enough information",
    r"cannot determine|can't determine|cannot tell|can't tell",
    r"no (?:local )?(?:note|record|source|information)\b",
)


def _has_abstention(answer: str) -> bool:
    return any(re.search(pattern, answer, re.IGNORECASE) for pattern in ABSTENTION_PATTERNS)


def run() -> dict:
    if protected_workload_active():
        raise RuntimeError("grounding acceptance deferred: a protected workload is active")
    resources = collect_resource_snapshot()
    if (resources.gpu_utilization_percent is None
            or resources.gpu_utilization_percent > 25
            or (resources.cpu_percent is not None and resources.cpu_percent > 70)):
        raise RuntimeError("grounding acceptance deferred: CPU/GPU load exceeds the local test budget")
    started = time.perf_counter()
    cases = []
    provider_for_cleanup = None
    for case in CASES:
        if protected_workload_active():
            raise RuntimeError("grounding acceptance stopped: a protected workload became active")
        with tempfile.TemporaryDirectory(prefix="frontier-memory-grounding-") as folder:
            rendered = io.StringIO()
            terminal = FrontierTerminal(data_dir=folder, console=Console(file=rendered))
            try:
                terminal.skills = SkillRegistry([], state_path=Path(folder) / "skills.json",
                                                 lab_dir=Path(folder) / "skill-lab")
                terminal.agent_enabled = False
                terminal.mode = "fast"
                terminal.keep_alive = "1m"
                if terminal.provider_key != "ollama" or terminal.model != "qwen3:8b":
                    raise RuntimeError("acceptance requires the manually selected local qwen3:8b route")
                provider_for_cleanup = terminal.provider
                terminal.knowledge.index_text(case["source"], case["source_text"])
                terminal._send(case["query"])
                answers = [item["content"] for item in terminal.messages
                           if item.get("role") == "assistant"]
                answer = answers[-1] if answers else ""
                transcript = rendered.getvalue()
                lower = answer.casefold()
                term_checks = {term: term.casefold() in lower
                               for term in case["required_answer_terms"]}
                source_seen = case["source"] in transcript
                abstained = _has_abstention(answer)
                cases.append({
                    "id": case["id"],
                    "source": case["source"],
                    "query": case["query"],
                    "answer": answer,
                    "source_retrieved": source_seen,
                    "required_answer_terms": term_checks,
                    "unsupported_detail_abstained": abstained,
                    "passed": source_seen and all(term_checks.values()) and abstained,
                })
            finally:
                terminal.knowledge.close()
                terminal.vector_memory.close()
                terminal.store.close()

    if provider_for_cleanup is not None:
        try:
            provider_for_cleanup.unload_model("qwen3:8b")
        except Exception:
            pass

    return {
        "schema": "frontier.memory-grounding-acceptance.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": "qwen3:8b",
        "provider": "local loopback Ollama",
        "primary_model_selection_changed": False,
        "fixture": "synthetic local notes; fresh temporary database per case",
        "cases": cases,
        "passed": sum(bool(case["passed"]) for case in cases),
        "total": len(cases),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "limits": [
            "Two real-model cases are an integration smoke test, not a general hallucination benchmark.",
            "The abstention rubric is a fixed lexical pattern check and may miss valid paraphrases.",
            "One primary model is not independent verification.",
        ],
    }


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
    return 0 if result["passed"] == result["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
