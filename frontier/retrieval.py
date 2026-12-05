"""Rank local lexical and embedding matches with reciprocal-rank fusion."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any


def merge_retrieval_results(*, memories: Iterable[dict[str, Any]] = (),
                             documents: Iterable[dict[str, Any]] = (),
                             semantic: Iterable[dict[str, Any]] = (),
                             limit: int = 6, rrf_k: int = 60,
                             lexical_weight: float = 1.0,
                             semantic_weight: float = 1.0) -> list[dict[str, Any]]:
    """Fuse ranked local sources, deduplicating embedding chunks by source.

    Lexical and semantic scores are not numerically comparable, so each list
    contributes reciprocal rank rather than its raw score. A source found by
    both methods gets evidence from both lists.
    """
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError("retrieval limit must be a positive integer")
    if isinstance(rrf_k, bool) or not isinstance(rrf_k, int) or rrf_k <= 0:
        raise ValueError("RRF k must be a positive integer")
    for label, weight in (("lexical", lexical_weight), ("semantic", semantic_weight)):
        if (isinstance(weight, bool) or not isinstance(weight, (int, float))
                or not math.isfinite(weight) or weight <= 0):
            raise ValueError(f"{label} RRF weight must be a finite positive number")

    fused: dict[tuple[str, str], dict[str, Any]] = {}

    def add(items: Iterable[dict[str, Any]], list_name: str, expected_kind: str | None = None):
        seen: set[tuple[str, str]] = set()
        for rank, item in enumerate(items, 1):
            if not isinstance(item, dict):
                continue
            kind = item.get("kind") or expected_kind
            if kind not in {"memory", "document"}:
                continue
            raw_source = item.get("source")
            if kind == "memory" and isinstance(item.get("id"), int):
                source = f"memory/{item['id']}"
            elif isinstance(raw_source, str) and raw_source.strip():
                source = raw_source.strip()
                if kind == "memory" and not source.startswith("memory/"):
                    source = f"memory/{source}"
            else:
                continue
            key = (kind, source)
            if key in seen:
                continue
            seen.add(key)
            text = item.get("text")
            if not isinstance(text, str) or not text.strip():
                text = item.get("snippet")
            if not isinstance(text, str) or not text.strip():
                continue
            result = fused.setdefault(key, {
                "kind": kind, "source": source, "text": text.strip(),
                "lexical_rank": None, "semantic_rank": None,
                "semantic_score": None, "sha256": item.get("sha256"),
                "chunk": item.get("chunk"), "origin": item.get("source") if kind == "memory" else None,
            })
            result[f"{list_name}_rank"] = rank
            weight = semantic_weight if list_name == "semantic" else lexical_weight
            result["hybrid_score"] = result.get("hybrid_score", 0.0) + weight / (rrf_k + rank)
            if list_name == "semantic":
                result["text"] = text.strip()
                result["semantic_score"] = item.get("score")
                result["sha256"] = item.get("sha256", result["sha256"])
                result["chunk"] = item.get("chunk")

    add(memories, "lexical", "memory")
    add(documents, "lexical", "document")
    add(semantic, "semantic")
    results = sorted(
        fused.values(),
        key=lambda row: (-row["hybrid_score"],
                         -(row["semantic_score"] if isinstance(row.get("semantic_score"), (int, float)) else -1.0),
                         row["kind"], row["source"]),
    )
    return results[:min(limit, 20)]


def evaluate_retrieval_rankings(expected_sources: Iterable[str | None],
                                ranked_results: Iterable[Iterable[dict[str, Any]]],
                                *, ks: Iterable[int] = (1, 3, 5)) -> dict[str, Any]:
    """Return target ranks, MRR/hit rates, and false positives on no-answer cases."""
    targets = list(expected_sources)
    rankings = [list(items) for items in ranked_results]
    cutoffs = tuple(dict.fromkeys(ks))
    if len(targets) != len(rankings):
        raise ValueError("each expected source must have one ranking")
    if any(target is not None and (not isinstance(target, str) or not target)
           for target in targets):
        raise ValueError("expected sources must be non-empty strings or None")
    if any(isinstance(k, bool) or not isinstance(k, int) or k <= 0 for k in cutoffs):
        raise ValueError("retrieval hit-rate cutoffs must be positive integers")

    cases = []
    for target, results in zip(targets, rankings):
        rank = (next((index for index, item in enumerate(results, 1)
                      if isinstance(item, dict) and item.get("source") == target), None)
                if target is not None else None)
        no_answer = target is None
        cases.append({"target": target, "expected_no_answer": no_answer,
                      "rank": rank, "reciprocal_rank": 1.0 / rank if rank else 0.0,
                      "false_positive_no_answer": no_answer and bool(results),
                      "correct_abstention": no_answer and not results})
    positives = [case for case in cases if not case["expected_no_answer"]]
    no_answers = [case for case in cases if case["expected_no_answer"]]
    denominator = max(1, len(positives))
    summary = {
        "queries": len(cases),
        "positive_queries": len(positives),
        "retrieved": sum(case["rank"] is not None for case in positives),
        "no_answer_queries": len(no_answers),
        "correct_abstentions": sum(case["correct_abstention"] for case in no_answers),
        "false_positive_no_answer": sum(case["false_positive_no_answer"] for case in no_answers),
        "mrr": round(sum(case["reciprocal_rank"] for case in positives) / denominator, 4),
    }
    for k in cutoffs:
        summary[f"hit_at_{k}"] = round(
            sum(case["rank"] is not None and case["rank"] <= k for case in positives) / denominator, 4)
    return {"summary": summary, "cases": cases}


def evaluate_abstention_policy(expected_sources: Iterable[str | None],
                               ranked_results: Iterable[Iterable[dict[str, Any]]],
                               accepted: Iterable[bool]) -> dict[str, int]:
    """Count correct/incorrect accepted sources and safe abstentions."""
    targets = list(expected_sources)
    rankings = [list(items) for items in ranked_results]
    decisions = list(accepted)
    if len(targets) != len(rankings) or len(targets) != len(decisions):
        raise ValueError("each expected source must have one ranking and acceptance decision")
    if any(target is not None and (not isinstance(target, str) or not target)
           for target in targets):
        raise ValueError("expected sources must be non-empty strings or None")
    if any(not isinstance(decision, bool) for decision in decisions):
        raise ValueError("acceptance decisions must be booleans")

    result = {
        "queries": len(targets),
        "positive_queries": sum(target is not None for target in targets),
        "no_answer_queries": sum(target is None for target in targets),
        "accepted": sum(decisions),
        "correct_positive_sources": 0,
        "wrong_positive_sources": 0,
        "positive_abstentions": 0,
        "false_positive_no_answer": 0,
        "correct_no_answer_abstentions": 0,
    }
    for target, ranking, decision in zip(targets, rankings, decisions):
        top = ranking[0] if ranking and isinstance(ranking[0], dict) else {}
        if target is None:
            result["false_positive_no_answer"] += int(decision)
            result["correct_no_answer_abstentions"] += int(not decision)
        elif decision:
            result["correct_positive_sources"] += int(top.get("source") == target)
            result["wrong_positive_sources"] += int(top.get("source") != target)
        else:
            result["positive_abstentions"] += 1
    return result
