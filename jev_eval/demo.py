"""Offline stand-in for Jev built from hand-written fixtures in the dataset.

These numbers exist only to exercise the pipeline end to end without an API key.
They are NOT measurements of Jev and must never be reported as such.
"""

from .rubric import NOUL_KEYS
from .validation import validate_response

DEMO_MODEL = "offline-demo-fixture (not Jev)"


def demo_evaluate(case: dict) -> dict:
    fixture = case["demo"]
    answers = {key: {"type": "noul", "noul": fixture[key]} for key in NOUL_KEYS}
    probs = fixture["helpfulness_probabilities"]
    answers["helpfulness"] = {
        "type": "score",
        "score": sum(i * p for i, p in enumerate(probs)),
        "probabilities": {str(i): p for i, p in enumerate(probs)},
        "confidence": fixture["helpfulness_confidence"],
    }
    return validate_response({"model": DEMO_MODEL, "answers": answers})
