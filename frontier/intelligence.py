"""Small, explicit inference policies around existing pretrained models."""

from __future__ import annotations

import ast
import json
import math
import operator
import re
from dataclasses import dataclass
from typing import Any


MODES = ("fast", "balanced", "deep", "maximum")
_COMPLEX_MARKERS = re.compile(
    r"\b(compare|evaluate|debug|design|implement|prove|verify|research|"
    r"multi[- ]step|edge cases|trade[- ]off|root cause|architecture|"
    r"step by step|analy[sz]e|reasoning|benchmark|plan)\b", re.I)
_TOOL_INTENT = re.compile(
    r"\b(search (?:the )?web|look (?:up|online)|browse|read (?:the )?file|"
    r"find (?:the )?file|search (?:the )?workspace|run python|execute python|"
    r"analy[sz]e (?:this )?(?:file|data|csv|spreadsheet)|edit (?:the )?file|"
    r"write (?:a )?file|run (?:the )?tests)\b", re.I)


def classify_task(prompt: str) -> str:
    """Conservative complexity hint; this never changes the selected model."""
    text = prompt.strip()
    markers = len(_COMPLEX_MARKERS.findall(text))
    if len(text) > 700 or markers >= 2 or "```" in text or "stack trace" in text.lower():
        return "complex"
    return "simple"


def requests_tools(prompt: str) -> bool:
    """Recognize explicit action requests; does not execute anything itself."""
    return bool(_TOOL_INTENT.search(prompt))


def reasoning_policy(mode: str, complexity: str) -> dict[str, Any]:
    """Return bounded, separate private planning and visible-answer budgets."""
    mode = mode.casefold().strip()
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}")
    if complexity not in {"simple", "complex"}:
        raise ValueError("complexity must be simple or complex")
    if mode == "fast":
        return {"reasoning": "direct", "verification_passes": 0, "think": False,
                "reasoning_token_budget": 0, "answer_token_budget": 384}
    if mode == "balanced" and complexity == "simple":
        return {"reasoning": "direct", "verification_passes": 0, "think": False,
                "reasoning_token_budget": 0, "answer_token_budget": 512}
    if mode == "balanced":
        return {"reasoning": "structured", "verification_passes": 1, "think": True,
                "reasoning_token_budget": 384, "answer_token_budget": 768}
    if mode == "deep":
        return {"reasoning": "deep", "verification_passes": 1, "think": True,
                "reasoning_token_budget": 768, "answer_token_budget": 1024}
    return {"reasoning": "deep", "verification_passes": 2, "think": True,
            "reasoning_token_budget": 1024, "answer_token_budget": 1280}


def needs_answer_recovery(answer: str, done_reason: str | None) -> bool:
    """True for blank output or provider-reported output-limit truncation."""
    return not answer.strip() or (done_reason or "").casefold() in {"length", "max_tokens"}


def cpu_only_options(options: dict[str, Any], *, threads: int = 2) -> dict[str, Any]:
    """Keep specialist/verifier calls off a shared GPU and bound CPU threads."""
    result = dict(options)
    result["num_gpu"] = 0
    result["num_thread"] = max(1, min(int(threads), 4))
    return result


def reasoning_instruction(policy: dict[str, Any]) -> str:
    if policy["reasoning"] == "direct":
        return "Answer directly. Keep simple questions concise. Do not call tools unless the user asks for an action."
    if policy["reasoning"] == "structured":
        return "Work carefully through the main steps and assumptions. Present a concise rationale, not hidden chain-of-thought. Check material claims."
    return "Use deliberate multi-stage analysis, check edge cases and uncertainty, and present conclusions with a concise rationale. Do not expose hidden chain-of-thought."


@dataclass(frozen=True)
class Verification:
    verdict: str
    issues: tuple[str, ...]
    revised_answer: str | None


def parse_verification(raw: str) -> Verification:
    """Parse the verifier's small JSON contract; malformed output means unknown."""
    candidates = [raw.strip()]
    match = re.search(r"\{.*\}", raw, flags=re.S)
    if match:
        candidates.append(match.group(0))
    payload = None
    for candidate in candidates:
        candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate, flags=re.I)
        try:
            payload = json.loads(candidate)
            break
        except (ValueError, TypeError):
            continue
    if not isinstance(payload, dict):
        return Verification("unknown", (), None)
    verdict = str(payload.get("verdict", "unknown")).casefold()
    if verdict not in {"pass", "revise", "uncertain"}:
        verdict = "unknown"
    issues_value = payload.get("issues", [])
    issues = tuple(str(item)[:500] for item in issues_value[:8]) if isinstance(issues_value, list) else ()
    revised = payload.get("revised_answer")
    return Verification(verdict, issues, revised[:20_000] if isinstance(revised, str) and revised else None)


def compact_history(messages: list[dict[str, str]], summary: str, *, recent_messages: int = 8) -> list[dict[str, str]]:
    """Keep a durable summary plus recent raw turns; caller preserves full DB history."""
    if not summary.strip():
        raise ValueError("summary must not be empty")
    recent_messages = max(2, min(int(recent_messages), 20))
    return ([{"role": "system", "content": "Conversation summary from earlier turns (retain as context):\n" + summary.strip()}]
            + [dict(item) for item in messages[-recent_messages:]])


_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
           ast.Mod: operator.mod, ast.Pow: operator.pow}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCTIONS = {name: getattr(math, name) for name in
              ("sqrt", "sin", "cos", "tan", "log", "log10", "exp", "ceil", "floor", "factorial")}
_FUNCTIONS["abs"] = abs
_CONSTANTS = {"pi": math.pi, "e": math.e}


def safe_calculate(expression: str) -> int | float:
    """Evaluate arithmetic with a tiny AST allowlist; never evaluate Python code."""
    if not isinstance(expression, str) or not expression.strip() or len(expression) > 500:
        raise ValueError("enter an arithmetic expression up to 500 characters")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError("expression is not valid arithmetic") from exc
    nodes = list(ast.walk(tree))
    if len(nodes) > 100:
        raise ValueError("expression is too complex")

    def evaluate(node):
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in {int, float}:
            value = node.value
        elif isinstance(node, ast.Name) and node.id in _CONSTANTS:
            value = _CONSTANTS[node.id]
        elif isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            value = _UNARY[type(node.op)](evaluate(node.operand))
        elif isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            left, right = evaluate(node.left), evaluate(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 1000:
                raise ValueError("exponent magnitude is limited to 1000")
            value = _BINOPS[type(node.op)](left, right)
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
              and node.func.id in _FUNCTIONS and not node.keywords and len(node.args) <= 2):
            value = _FUNCTIONS[node.func.id](*(evaluate(arg) for arg in node.args))
        else:
            raise ValueError("only arithmetic, constants and approved math functions are allowed")
        if isinstance(value, (int, float)) and (not math.isfinite(float(value)) or abs(value) > 1e100):
            raise ValueError("result exceeds the calculator's numeric limit")
        return value

    try:
        return evaluate(tree)
    except (ArithmeticError, OverflowError, TypeError) as exc:
        raise ValueError(f"calculation failed: {exc}") from exc


_DIRECT_ARITHMETIC_REQUEST = re.compile(
    r"(?:what\s+is|calculate|compute|evaluate|solve|is)\s+"
    r"([0-9][0-9\s().,+*/%^\-]*?)\s*(?:equals?\b|=|[?!.]|$)", re.I)
_ANSWER_NUMBER = re.compile(r"(?<![A-Za-z0-9_])[-+]?(?:\d[\d,]*\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def verify_direct_arithmetic(question: str, answer: str) -> dict[str, Any] | None:
    """Compare a simple stated arithmetic expression with the answer numerically.

    Returns None for word problems or ambiguous prompts; that means the caller
    must not label a same-model review as independent verification.
    """
    if not isinstance(question, str) or not isinstance(answer, str):
        return None
    match = _DIRECT_ARITHMETIC_REQUEST.search(question)
    if not match:
        return None
    expression = match.group(1).strip().replace(",", "").replace("^", "**")
    if not expression or len(expression) > 300:
        return None
    try:
        expected = safe_calculate(expression)
    except (ValueError, TypeError):
        return None
    numbers = list(_ANSWER_NUMBER.finditer(answer.replace(",", "")))
    if not numbers:
        return {"expression": expression, "expected": expected, "observed": None,
                "correct": False}
    try:
        observed = float(numbers[-1].group(0))
        expected_float = float(expected)
    except (ValueError, OverflowError):
        return None
    tolerance = max(1e-12, abs(expected_float) * 1e-12)
    return {"expression": expression, "expected": expected,
            "observed": observed,
            "correct": abs(observed - expected_float) <= tolerance}
