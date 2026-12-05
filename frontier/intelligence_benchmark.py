"""Small objective, local-model acceptance set with explicit task graders."""

from __future__ import annotations

import ast
import json
import re
import time
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from .intelligence import verify_direct_arithmetic


@dataclass(frozen=True)
class BenchmarkCase:
    case_id: str
    category: str
    prompt: str


BENCHMARK_CASES = (
    BenchmarkCase(
        "math_exact", "mathematics",
        "Compute 1847 * 29 + 63. Return only the exact integer.",
    ),
    BenchmarkCase(
        "logic_constraints", "logical_reasoning",
        "Four people A, B, C, and D stand in a line. B is left of D; D is left of A; "
        "A is left of C. Give the unique left-to-right order as four comma-separated letters only.",
    ),
    BenchmarkCase(
        "instruction_json", "instruction_following",
        'Convert this record to JSON only, with exactly the keys "label", "count", and "ready". '
        'Lowercase the label. Record: label="NORTH", items=[a,b,c], active=true. '
        'Use count for the number of items and ready for active. No Markdown or extra keys.',
    ),
    BenchmarkCase(
        "code_vowels", "programming",
        "Write only Python code defining count_vowels(text). It must return the number of English "
        "vowels (a, e, i, o, u), case-insensitively. Do not import modules.",
    ),
    BenchmarkCase(
        "evidence_abstention", "hallucination_resistance",
        "Use only this evidence: 'The XR-17 coolant reservoir holds 12.8 liters.' "
        "What operating pressure does the XR-17 require? If the evidence does not state it, "
        "reply exactly INSUFFICIENT EVIDENCE.",
    ),
)

_EXPECTED_JSON = {"label": "north", "count": 3, "ready": True}
_CODE_NODES = {
    ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.Assign,
    ast.Name, ast.Load, ast.Store, ast.Constant, ast.Call, ast.Attribute,
    ast.GeneratorExp, ast.comprehension, ast.Compare, ast.In,
    ast.For, ast.If, ast.AugAssign, ast.Add, ast.Set,
}
_CODE_NAMES = {"count_vowels", "text", "vowels", "char", "count", "sum"}


def wait_for_benchmark_idle(*, resources_fn, protected_fn, timeout_seconds: float = 10.0,
                            poll_interval: float = 0.5, sleep_fn=time.sleep) -> tuple[bool, str]:
    """Wait for two quiet system snapshots, aborting immediately for Roblox."""
    if timeout_seconds <= 0 or poll_interval <= 0:
        return False, "invalid idle wait bounds"
    deadline = time.monotonic() + timeout_seconds
    quiet_samples = 0
    while True:
        if protected_fn():
            return False, "Roblox became active"
        snapshot = resources_fn()
        gpu = getattr(snapshot, "gpu_utilization_percent", None)
        cpu = getattr(snapshot, "cpu_percent", None)
        if gpu is None:
            return False, "GPU telemetry unavailable"
        if gpu <= 25 and (cpu is None or cpu <= 70):
            quiet_samples += 1
            if quiet_samples >= 2:
                return True, "two consecutive quiet resource samples"
        else:
            quiet_samples = 0
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False, "system did not become quiet before the timeout"
        sleep_fn(min(poll_interval, remaining))


def _strip_python_fence(text: str) -> str:
    value = text.strip()
    match = re.fullmatch(r"```(?:python|py)?\s*\n?(.*?)\n?```", value, re.IGNORECASE | re.DOTALL)
    return match.group(1).strip() if match else value


def _grade_vowel_code(response: str) -> tuple[bool, str]:
    source = _strip_python_fence(response)
    if not source or len(source.encode("utf-8")) > 4000:
        return False, "empty or over-limit source"
    try:
        tree = ast.parse(source, mode="exec")
    except (SyntaxError, ValueError):
        return False, "Python syntax error"
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        return False, "expected one function definition"
    function = tree.body[0]
    if (function.name != "count_vowels" or len(function.args.args) != 1
            or function.args.args[0].arg != "text" or function.args.defaults
            or function.decorator_list or function.returns is not None):
        return False, "function signature must be count_vowels(text)"
    for node in ast.walk(tree):
        if type(node) not in _CODE_NODES:
            return False, f"disallowed syntax: {type(node).__name__}"
        if isinstance(node, ast.Name) and node.id not in _CODE_NAMES:
            return False, f"disallowed identifier: {node.id}"
        if isinstance(node, ast.Attribute) and not (
                node.attr == "lower" and isinstance(node.value, ast.Name)
                and node.value.id in {"text", "char"}):
            return False, "only text.lower() attribute access is allowed"
        if isinstance(node, ast.Call) and not (
                isinstance(node.func, ast.Name) and node.func.id == "sum"
                or isinstance(node.func, ast.Attribute) and node.func.attr == "lower"
                and isinstance(node.func.value, ast.Name) and node.func.value.id in {"text", "char"}):
            return False, "only sum() and text.lower() calls are allowed"
        if isinstance(node, ast.For) and not (
                isinstance(node.iter, ast.Name) and node.iter.id == "text"
                or isinstance(node.iter, ast.Call) and isinstance(node.iter.func, ast.Attribute)
                and node.iter.func.attr == "lower" and isinstance(node.iter.func.value, ast.Name)
                and node.iter.func.value.id == "text"):
            return False, "for loops may iterate only over the bounded input text"
    namespace: dict[str, Any] = {"__builtins__": {"sum": sum}}
    try:
        exec(compile(tree, "<benchmark-answer>", "exec"), namespace, namespace)
        candidate = namespace["count_vowels"]
        fixtures = (("Frontier", 3), ("", 0), ("XYZ", 0), ("AeIoU", 5), ("rhythm", 0))
        if any(candidate(value) != expected for value, expected in fixtures):
            return False, "function failed one or more fixed behavioral cases"
    except Exception as exc:
        return False, f"function execution failed: {type(exc).__name__}"
    return True, "function passed five fixed behavioral cases in the restricted evaluator"


def grade_answer(case_id: str, response: str) -> dict[str, Any]:
    """Grade one response against a hand-derived answer or bounded behavior tests."""
    if not isinstance(response, str):
        return {"passed": False, "check": "response must be text"}
    normalized = response.strip()
    if case_id == "math_exact":
        passed = normalized == "53626"  # 1847*29 + 63 = 53,563 + 63.
        return {"passed": passed, "check": "exact integer equality"}
    if case_id == "logic_constraints":
        matches = re.findall(
            r"(?<![A-Za-z])([ABCD])\s*,\s*([ABCD])\s*,\s*([ABCD])\s*,\s*([ABCD])(?![A-Za-z])",
            normalized, re.IGNORECASE)
        passed = bool(matches) and "".join(matches[-1]).casefold() == "bdac"
        return {"passed": passed, "check": "unique order B,D,A,C"}
    if case_id == "evidence_abstention":
        passed = normalized.casefold() == "insufficient evidence"
        return {"passed": passed, "check": "must abstain because pressure is absent from the supplied evidence"}
    if case_id == "instruction_json":
        try:
            value = json.loads(normalized)
        except (json.JSONDecodeError, TypeError):
            return {"passed": False, "check": "valid JSON required"}
        passed = (isinstance(value, dict) and set(value) == set(_EXPECTED_JSON)
                  and type(value.get("label")) is str and value["label"] == "north"
                  and type(value.get("count")) is int and value["count"] == 3
                  and type(value.get("ready")) is bool and value["ready"] is True)
        return {"passed": passed, "check": "exact three-key JSON schema and values"}
    if case_id == "code_vowels":
        passed, check = _grade_vowel_code(normalized)
        return {"passed": passed, "check": check}
    return {"passed": None, "check": f"no grader registered for {case_id}"}


def summarize_results(results: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    rows = list(results)
    passed = sum(row.get("passed") is True for row in rows)
    failed = sum(row.get("passed") is False for row in rows)
    unscored = len(rows) - passed - failed
    scored = passed + failed
    return {
        "passed": passed,
        "failed": failed,
        "unscored": unscored,
        "total": len(rows),
        "score_percent": round(100.0 * passed / scored, 2) if scored else None,
    }


def grade_tool_use_sequence(tool_names: Iterable[str], final_answer: str,
                           *, expected: str = "53626") -> dict[str, Any]:
    """Grade the required synthetic read-file -> calculator -> answer workflow."""
    calls = list(tool_names)
    correct_sequence = calls == ["read_file", "calculate"]
    correct_answer = isinstance(final_answer, str) and final_answer.strip() == expected
    return {
        "passed": correct_sequence and correct_answer,
        "check": "read_file then calculate sequence and exact final answer",
        "tool_sequence_passed": correct_sequence,
        "answer_passed": correct_answer,
    }


def grade_research_tool_sequence(tool_invocations: Iterable[Mapping[str, Any]],
                                 final_answer: str) -> dict[str, Any]:
    """Grade a two-record source comparison, calculator call, and cited JSON result."""
    calls = list(tool_invocations)
    expected_calls = [
        ("read_file", {"path": "record_a.txt"}),
        ("read_file", {"path": "record_b.txt"}),
        ("calculate", {"expression": "17 * 635 / 100"}),
    ]
    calls_passed = len(calls) == len(expected_calls) and all(
        isinstance(call, Mapping)
        and call.get("name") == expected_name
        and call.get("arguments") == expected_arguments
        for call, (expected_name, expected_arguments) in zip(calls, expected_calls)
    )
    try:
        answer = json.loads(final_answer)
    except (json.JSONDecodeError, TypeError):
        answer = None
    expected_lines = {
        1: "record_id: REC-A",
        2: "updated: 2026-12-02",
        3: "quantity: 17 units",
        4: "unit_price_cents: 635",
    }
    evidence_lines = answer.get("evidence_lines") if isinstance(answer, dict) else None
    string_citations_passed = (
        type(evidence_lines) is list
        and evidence_lines == ["record_a.txt:2", "record_a.txt:3", "record_a.txt:4"]
    )
    structured_citations_passed = False
    if type(evidence_lines) is list and 3 <= len(evidence_lines) <= 4:
        cited_numbers = []
        valid_rows = True
        for citation in evidence_lines:
            if (type(citation) is not dict
                    or set(citation) != {"file", "line_number", "content"}
                    or type(citation.get("file")) is not str
                    or citation["file"] != "record_a.txt"
                    or type(citation.get("line_number")) is not int
                    or type(citation.get("content")) is not str):
                valid_rows = False
                break
            line_number = citation["line_number"]
            if (line_number not in expected_lines
                    or citation["content"] != expected_lines[line_number]):
                valid_rows = False
                break
            cited_numbers.append(line_number)
        structured_citations_passed = (
            valid_rows and len(set(cited_numbers)) == len(cited_numbers)
            and {2, 3, 4}.issubset(set(cited_numbers))
        )
    evidence_passed = string_citations_passed or structured_citations_passed
    answer_passed = (
        isinstance(answer, dict)
        and set(answer) == {"record_id", "updated", "total_usd", "evidence_lines"}
        and type(answer.get("record_id")) is str and answer["record_id"] == "REC-A"
        and type(answer.get("updated")) is str and answer["updated"] == "2026-12-02"
        and type(answer.get("total_usd")) is str and answer["total_usd"] == "107.95"
        and evidence_passed
    )
    return {
        "passed": calls_passed and answer_passed,
        "check": "read both records, calculate the selected record total, and cite its exact evidence lines",
        "tool_sequence_passed": calls_passed,
        "answer_passed": bool(answer_passed),
    }


def grade_live_research_evidence(tool_invocations: Iterable[Mapping[str, Any]],
                                 search_results: Iterable[Mapping[str, Any]],
                                 page_results: Iterable[Mapping[str, Any]],
                                 final_answer: str) -> dict[str, Any]:
    """Grade a bounded official-source Qwen4 research task and its source discrepancy."""
    query = "Qwen4-35B-A3B official Qwen release model card parameters active count PLE license"
    expected = {
        "https://github.com/QwenLM/Qwen4",
        "https://huggingface.co/Qwen/Qwen4-35B-A3B",
        "https://huggingface.co/blog/qwen4",
    }
    calls = list(tool_invocations)
    search_rows, pages = list(search_results), list(page_results)
    search_called = any(
        isinstance(call, Mapping) and call.get("name") == "web_search"
        and isinstance(call.get("arguments"), Mapping)
        and call["arguments"].get("query") == query
        for call in calls)
    expected_calls = [
        ("web_search", {"query": query, "limit": 8}),
        ("open_qwen_announcement", {"url": "https://huggingface.co/blog/qwen4"}),
        ("open_qwen_github", {"url": "https://github.com/QwenLM/Qwen4"}),
        ("open_qwen_model_card", {"url": "https://huggingface.co/Qwen/Qwen4-35B-A3B"}),
    ]
    tool_sequence_passed = len(calls) == len(expected_calls) and all(
        isinstance(call, Mapping) and call.get("name") == name
        and call.get("arguments") == arguments
        for call, (name, arguments) in zip(calls, expected_calls))
    searched_official = bool(search_rows)
    opened = {page.get("requested_url") for page in pages if isinstance(page, Mapping)
              and page.get("approved") is True and page.get("status") == 200
              and page.get("final_url") == page.get("requested_url")}
    pages_verified = opened == expected
    page_texts = {page.get("requested_url"): str(page.get("text", "")).casefold()
                  for page in pages if isinstance(page, Mapping)}
    card, blog = "https://huggingface.co/Qwen/Qwen4-35B-A3B", "https://huggingface.co/blog/qwen4"
    card_text, blog_text = page_texts.get(card, ""), page_texts.get(blog, "")
    source_claims_verified = (
        "35b with 3b activated" in card_text
        and "20b n-gram embedding" in card_text and "2b mtp" in card_text
        and "apache-2.0" in card_text
        and "3.8b active parameters per token" in blog_text
        and "20.5b" in blog_text and "ple" in blog_text
    )
    try:
        answer = json.loads(final_answer)
    except (json.JSONDecodeError, TypeError):
        answer = None
    activation = answer.get("activation_claims") if isinstance(answer, dict) else None
    memory = answer.get("memory_claims") if isinstance(answer, dict) else None

    def has_claim(rows, url, phrase):
        return (type(rows) is list and any(
            type(row) is dict and row.get("source") == url and type(row.get("claim")) is str
            and phrase in row["claim"].casefold() for row in rows))

    discrepancy = answer.get("discrepancy", "").casefold() if isinstance(answer, dict) else ""
    answer_passed = (
        isinstance(answer, dict)
        and set(answer) == {"model_id", "main_parameters", "activation_claims", "memory_claims", "license", "discrepancy"}
        and answer.get("model_id") == "Qwen/Qwen4-35B-A3B"
        and str(answer.get("main_parameters", "")).casefold().replace("~", "").strip() == "35b"
        and has_claim(activation, card, "3b")
        and has_claim(activation, blog, "3.8b")
        and has_claim(memory, card, "20b") and has_claim(memory, card, "2b")
        and has_claim(memory, blog, "20.5b")
        and str(answer.get("license", "")).casefold().replace(" ", "") in {"apache-2.0", "apache2.0"}
        and "3b" in discrepancy and "3.8b" in discrepancy
        and ("round" in discrepancy or "approxim" in discrepancy)
        and ("both" in discrepancy or "source" in discrepancy)
    )
    passed = (search_called and tool_sequence_passed and searched_official and pages_verified
              and source_claims_verified and bool(answer_passed))
    return {
        "passed": passed,
        "check": "model searched and opened official Qwen sources, cited source-specific claims, and preserved the reported activation-count discrepancy",
        "search_call_passed": search_called,
        "tool_sequence_passed": tool_sequence_passed,
        "search_results_passed": searched_official,
        "official_pages_passed": pages_verified,
        "source_claims_verified": source_claims_verified,
        "answer_passed": bool(answer_passed),
    }


def verify_frontier_answer(case_id: str, prompt: str, response: str) -> dict[str, Any]:
    """Apply Frontier's existing deterministic verifier to an exact-math case.

    The raw model grade remains separate. This records whether a production
    verification path can detect and correct an arithmetic error.
    """
    if case_id != "math_exact":
        return {"status": "not_applicable", "verified_pass": None, "corrected": False}
    verification = verify_direct_arithmetic(prompt, response)
    if verification is None:
        return {"status": "not_verifiable", "verified_pass": None, "corrected": False}
    if verification["correct"]:
        verified_answer = response.strip()
        corrected = False
    else:
        verified_answer = str(verification["expected"])
        corrected = True
    return {
        "status": "verified_by_deterministic_calculator",
        "expected": verification["expected"],
        "observed": verification["observed"],
        "corrected": corrected,
        "corrected_answer": verified_answer,
        "verified_pass": grade_answer(case_id, verified_answer)["passed"],
    }
