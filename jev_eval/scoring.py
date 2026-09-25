"""Map Jev answers to metric columns and route each trace to pass / review / fail.

Interpretation notes
- A Noul value is the probability that the stated proposition is true. 0.5 is
  uncertainty, not "half grounded".
- A Score value is the probability-weighted mean of the rubric levels (0..2 here).
  We divide by the top level to get a 0..1 rating. It is a rating, not a confidence.
- Score answers also carry a `confidence` field summarising how peaked the level
  distribution is. We use it only to decide what needs human review.
"""

from dataclasses import dataclass

from .rubric import NOUL_KEYS, QUESTIONS
from .validation import bounded, validate_response

HELPFULNESS_TOP = len(QUESTIONS["helpfulness"]["criteria"]) - 1


def to_scores(response: dict) -> dict:
    validate_response(response)
    answers = response["answers"]
    scores = {key: float(answers[key]["noul"]) for key in NOUL_KEYS}
    scores["helpfulness"] = answers["helpfulness"]["score"] / HELPFULNESS_TOP
    scores["helpfulness_confidence"] = float(answers["helpfulness"]["confidence"])
    return scores


@dataclass(frozen=True)
class Thresholds:
    """Illustrative defaults. Calibrate against your own labelled traces."""

    fail_below: float = 0.2
    pass_above: float = 0.8
    min_helpfulness: float = 0.75
    min_confidence: float = 0.6

    def __post_init__(self):
        if not 0 <= self.fail_below < self.pass_above <= 1:
            raise ValueError("need 0 <= fail_below < pass_above <= 1")


def route(scores: dict, t: Thresholds = Thresholds()) -> str:
    """Three-way routing: clear fail, clear pass, or uncertain -> review."""
    for value in scores.values():
        bounded(value, 0, 1)
    if any(scores[k] <= t.fail_below for k in NOUL_KEYS):
        return "fail"
    if any(scores[k] < t.pass_above for k in NOUL_KEYS):
        return "review"
    if scores["helpfulness_confidence"] < t.min_confidence:
        return "review"
    return "pass" if scores["helpfulness"] >= t.min_helpfulness else "fail"
