"""Strict validation of dataset cases and judge responses.

A malformed judge response must raise, never silently become a passing score.
"""

import math

from .rubric import QUESTIONS, STATE_FIELDS


def bounded(value, low: float, high: float) -> float:
    """Return value as float if it is a finite number within [low, high]."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"expected a number, got {type(value).__name__}")
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"value {value!r} outside [{low}, {high}]")
    return float(value)


def validate_case(case: dict) -> None:
    missing = [k for k in ("id", *STATE_FIELDS) if k not in case]
    if missing:
        raise ValueError(f"case missing fields: {missing}")
    for key in ("id", "request", "policy", "final_answer"):
        if not isinstance(case[key], str):
            raise ValueError(f"{key} must be a string")
    if not (case["id"] and case["request"] and case["policy"]):
        raise ValueError("id, request and policy must be non-empty")
    if not isinstance(case["tool_calls"], list):
        raise ValueError("tool_calls must be a list")
    for call in case["tool_calls"]:
        if not isinstance(call, dict) or not isinstance(call.get("name"), str):
            raise ValueError("every tool call needs a string name")
        if not isinstance(call.get("result"), dict):
            raise ValueError("every tool call needs a dict result")


def validate_response(response: dict) -> dict:
    """Check a Jev response against the rubric. Returns the response unchanged."""
    if not isinstance(response, dict) or not isinstance(response.get("model"), str):
        raise ValueError("response must name the model that produced it")
    answers = response.get("answers")
    if not isinstance(answers, dict) or set(answers) != set(QUESTIONS):
        raise ValueError("answered questions do not match the rubric")

    for key, question in QUESTIONS.items():
        answer = answers[key]
        if not isinstance(answer, dict) or answer.get("type") != question["type"]:
            raise ValueError(f"{key}: unexpected answer type")
        if question["type"] == "noul":
            bounded(answer.get("noul"), 0, 1)
            continue
        top = len(question["criteria"]) - 1
        score = bounded(answer.get("score"), 0, top)
        bounded(answer.get("confidence"), 0, 1)
        probs = answer.get("probabilities")
        if not isinstance(probs, dict) or set(probs) != {str(i) for i in range(top + 1)}:
            raise ValueError(f"{key}: probabilities must cover every level")
        values = [bounded(probs[str(i)], 0, 1) for i in range(top + 1)]
        if not math.isclose(sum(values), 1.0, abs_tol=1e-3):
            raise ValueError(f"{key}: probabilities must sum to 1")
        expected = sum(i * p for i, p in enumerate(values))
        if not math.isclose(score, expected, abs_tol=1e-2):
            raise ValueError(f"{key}: score is not the probability-weighted mean")
    return response
