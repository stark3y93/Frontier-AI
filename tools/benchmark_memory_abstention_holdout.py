"""Evaluate memory-retrieval abstention rules on fact-disjoint synthetic splits."""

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
DEPENDENCIES = ROOT / "frontier" / "_deps"
if str(DEPENDENCIES) not in sys.path:
    sys.path.insert(0, str(DEPENDENCIES))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rich.console import Console

from frontier.retrieval import evaluate_abstention_policy, merge_retrieval_results
from frontier.terminal import FrontierTerminal, protected_workload_active
from tools.benchmark_hybrid_retrieval import DOCUMENT_FACTS, MEMORY_FACTS


TRAIN_FACTS = {
    "coffee", "router", "keyboard", "dashboard", "backup", "multimeter",
    "tomatoes", "travel_seat", "ethernet.md", "sqlite.md", "prototype.md",
    "quarterly.md", "migration.md", "power.md", "fixture.md", "docs-build.md",
}
POSITIVE_QUERIES = {
    "coffee": "Which dairy-free drink does the user add to breakfast coffee?",
    "router": "Where is the wireless router kept?",
    "keyboard": "What kind of keyboard does the user prefer?",
    "dashboard": "Which port serves Project Aurora's local dashboard?",
    "backup": "When does the weekly backup take place?",
    "multimeter": "Where is the workshop meter stored?",
    "tomatoes": "How frequently should the tomatoes be watered?",
    "travel_seat": "Which seat does the user prefer on flights?",
    "borealis_dashboard": "Which port serves Project Borealis's dashboard?",
    "restore_test": "When is the monthly restore rehearsal scheduled?",
    "mesh_node": "Where is the Wi-Fi mesh node located?",
    "tea": "What does the user drink with afternoon tea?",
    "train_seat": "What seating arrangement does the user prefer on trains?",
    "spare_keys": "Where are the workshop spare keys kept?",
    "peppers": "How often do the garden peppers need watering?",
    "gaming_keyboard": "What switches does the gaming keyboard have?",
    "ethernet.md": "What kind of cabling carries data in wired Ethernet?",
    "sqlite.md": "What transaction guarantees does SQLite provide?",
    "prototype.md": "What resistor value protects the prototype board's indicator LED?",
    "quarterly.md": "When is each quarterly report due?",
    "migration.md": "What must the runbook require before a production migration?",
    "power.md": "What component reduces switching noise on the 5 V supply?",
    "fixture.md": "What size hex key is used on the bench fixture?",
    "docs-build.md": "What command builds the Sphinx documentation site?",
    "lyra-dashboard.md": "Which port does Project Lyra's health monitor use?",
    "deployment.md": "When is the staged software deployment scheduled?",
    "tax-deadline.md": "On which day are quarterly estimated tax payments due?",
    "rollback.md": "What validation is required after a migration?",
    "electrical.md": "What resistor value limits current through the status LED?",
    "api-docs.md": "How is the API reference site generated?",
    "switching.md": "What type of capacitor reduces supply switching noise?",
    "network.md": "What does the mesh access point do for Wi-Fi?",
}
NO_ANSWER_QUERIES = {
    "coffee": "Which brand of oat drink does the user buy for morning coffee?",
    "router": "What is the wireless router's administrator password?",
    "keyboard": "Which manufacturer made the user's quiet tactile keyboard?",
    "dashboard": "What color theme does Project Aurora's dashboard use?",
    "backup": "How many gigabytes are included in the Tuesday backup?",
    "multimeter": "What brand is the workshop multimeter in the drawer?",
    "tomatoes": "Which fertilizer brand is used for the garden tomatoes?",
    "travel_seat": "Which airline does the user usually fly in an aisle seat?",
    "borealis_dashboard": "What color theme does Project Borealis's dashboard use?",
    "restore_test": "How many gigabytes are checked in the monthly restore rehearsal?",
    "mesh_node": "What is the mesh node's Wi-Fi password in the cabinet?",
    "tea": "Which brand of peppermint tea does the user buy?",
    "train_seat": "Which train company has the user's preferred quiet carriage?",
    "spare_keys": "How many spare keys are in the green workshop drawer?",
    "peppers": "Which fertilizer is used on the garden peppers?",
    "gaming_keyboard": "What is the brand of the clicky gaming keyboard?",
    "ethernet.md": "What is the maximum speed of the Ethernet cable in this network?",
    "sqlite.md": "What is the largest database file SQLite supports in this project?",
    "prototype.md": "What supply voltage does the prototype status LED use?",
    "quarterly.md": "Who receives the quarterly report on the last business day?",
    "migration.md": "Who must approve the production migration after its dry run?",
    "power.md": "What is the capacitance of the ceramic capacitor on the 5 V rail?",
    "fixture.md": "What alloy is used to make the 4 mm fixture hex key?",
    "docs-build.md": "Which theme is configured for the generated Sphinx documentation site?",
    "lyra-dashboard.md": "What color theme does Project Lyra's health monitor use?",
    "deployment.md": "How many servers are updated during Thursday's deployment?",
    "tax-deadline.md": "What tax amount is due on the fifteenth day of each quarter?",
    "rollback.md": "Who signs off on the staging rollback validation?",
    "electrical.md": "What voltage is applied to the indicator LED circuit?",
    "api-docs.md": "Which theme is used by the generated API reference?",
    "switching.md": "What is the capacitance of the ceramic capacitor across the 5 V rail?",
    "network.md": "What brand is the Wi-Fi mesh access point?",
}

SCORE_THRESHOLDS = (0.55, 0.60, 0.65, 0.70, 0.75, 0.80)
MARGIN_THRESHOLDS = (0.02, 0.05, 0.10, 0.15)
LEXICAL_TOP_K = (0, 1, 3, 5)


def _policy_grid():
    for score in SCORE_THRESHOLDS:
        for margin in MARGIN_THRESHOLDS:
            for lexical_k in LEXICAL_TOP_K:
                yield {"minimum_score": score, "minimum_margin": margin,
                       "lexical_top_k": lexical_k}


def _accepts(case: dict, policy: dict) -> bool:
    score = case.get("top_score")
    margin = case.get("margin")
    lexical_rank = case.get("top_lexical_rank")
    confident_margin = isinstance(margin, (int, float)) and margin >= policy["minimum_margin"]
    lexical_support = (policy["lexical_top_k"] > 0 and isinstance(lexical_rank, int)
                       and lexical_rank <= policy["lexical_top_k"])
    return (isinstance(score, (int, float)) and score >= policy["minimum_score"]
            and (confident_margin or lexical_support))


def _evaluate(rows: list[dict], policy: dict | None) -> dict:
    targets = [row["expected_source"] for row in rows]
    rankings = [[{"source": row["top_source"]}] if row["top_source"] else [] for row in rows]
    accepted = [True if policy is None else _accepts(row, policy) for row in rows]
    return evaluate_abstention_policy(targets, rankings, accepted)


def _build_cases(memory_ids: dict[str, int], document_sources: dict[str, str]) -> list[dict]:
    cases = []
    for key, query in POSITIVE_QUERIES.items():
        is_memory = key in memory_ids
        expected_source = f"memory/{memory_ids[key]}" if is_memory else document_sources[key]
        cases.append({"case_id": f"positive-{key}", "query": query, "fact_key": key,
                      "split": "train" if key in TRAIN_FACTS else "holdout",
                      "expected_source": expected_source})
    for key, query in NO_ANSWER_QUERIES.items():
        cases.append({"case_id": f"negative-{key}", "query": query, "fact_key": key,
                      "split": "train" if key in TRAIN_FACTS else "holdout",
                      "expected_source": None})
    return cases


def run(cache_dir: Path) -> dict:
    if protected_workload_active():
        raise RuntimeError("memory abstention benchmark deferred: protected workload is active")
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="frontier-memory-abstention-") as folder:
        terminal = FrontierTerminal(data_dir=folder, console=Console(file=io.StringIO()))
        try:
            terminal.vector_memory.cache_dir = cache_dir
            terminal.vector_memory.check_local()  # local-only: no weight downloads
            memory_ids = {}
            for key, text in MEMORY_FACTS.items():
                memory_id = terminal.knowledge.remember(text)
                memory_ids[key] = memory_id
                terminal.vector_memory.index(f"memory/{memory_id}", text, kind="memory")
            document_sources = {}
            for filename, text in DOCUMENT_FACTS.items():
                source = f"notes/{filename}"
                document_sources[filename] = source
                terminal.knowledge.index_text(source, text)
                terminal.vector_memory.index(source, text, kind="document")

            cases = _build_cases(memory_ids, document_sources)

            for row in cases:
                if protected_workload_active():
                    raise RuntimeError("memory abstention benchmark stopped: protected workload became active")
                query = row["query"]
                semantic = terminal.vector_memory.search(query, limit=20)
                memories = terminal.knowledge.recall(query, limit=20)
                documents = terminal.knowledge.search_documents(query, limit=20)
                lexical = merge_retrieval_results(memories=memories, documents=documents, limit=20)
                top = semantic[0] if semantic else {}
                second = semantic[1] if len(semantic) > 1 else {}
                score = top.get("score")
                second_score = second.get("score")
                row["top_source"] = top.get("source")
                row["top_score"] = score if isinstance(score, (int, float)) else None
                row["margin"] = (float(score) - float(second_score)
                                 if isinstance(score, (int, float))
                                 and isinstance(second_score, (int, float)) else None)
                row["top_lexical_rank"] = next(
                    (rank for rank, item in enumerate(lexical, 1)
                     if item["source"] == top.get("source")), None)

            train = [row for row in cases if row["split"] == "train"]
            holdout = [row for row in cases if row["split"] == "holdout"]
            candidate_rows = []
            for policy in _policy_grid():
                train_result = _evaluate(train, policy)
                holdout_result = _evaluate(holdout, policy)
                candidate_rows.append({"policy": policy, "train": train_result,
                                       "holdout": holdout_result})
            safe_training = [item for item in candidate_rows
                             if item["train"]["false_positive_no_answer"] == 0
                             and item["train"]["wrong_positive_sources"] == 0]
            selected = (max(safe_training,
                            key=lambda item: (item["train"]["correct_positive_sources"],
                                              -item["policy"]["minimum_score"],
                                              -item["policy"]["minimum_margin"],
                                              item["policy"]["lexical_top_k"]))
                        if safe_training else None)
            train_baseline = _evaluate(train, None)
            holdout_baseline = _evaluate(holdout, None)
            return {
                "schema": "frontier.memory-abstention-holdout.v1",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "embedding_model": terminal.vector_memory.model_name,
                "device": "CPU",
                "local_files_only": True,
                "downloaded_weights": False,
                "fixture": "synthetic; positive and no-answer queries grouped by fact key",
                "fact_disjoint_split": True,
                "train_fact_groups": sorted(TRAIN_FACTS),
                "holdout_fact_groups": sorted(set(NO_ANSWER_QUERIES) - TRAIN_FACTS),
                "train_counts": {"queries": len(train),
                                 "positives": sum(row["expected_source"] is not None for row in train),
                                 "no_answer": sum(row["expected_source"] is None for row in train)},
                "holdout_counts": {"queries": len(holdout),
                                   "positives": sum(row["expected_source"] is not None for row in holdout),
                                   "no_answer": sum(row["expected_source"] is None for row in holdout)},
                "baseline_top_semantic": {"train": train_baseline,
                                           "holdout": holdout_baseline},
                "selected_on_train": selected,
                "selected_holdout_result": (selected["holdout"] if selected else None),
                "safe_policy_count_train": len(safe_training),
                "candidate_policy_count": len(candidate_rows),
                "cases": cases,
                "elapsed_seconds": round(time.perf_counter() - started, 3),
                "limitations": [
                    "Hand-authored synthetic queries are a narrow fixture, not a user-memory corpus.",
                    "The fixed fact-group split prevents query paraphrases for one fact from crossing train and holdout.",
                    "Threshold selection is exploratory and does not enable or calibrate a production policy.",
                ],
            }
        finally:
            terminal.knowledge.close()
            terminal.vector_memory.close()
            terminal.store.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "models" / "embeddings")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    result = run(args.cache_dir)
    rendered = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
