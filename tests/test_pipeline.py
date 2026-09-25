import json
import math

import pytest

from jev_eval.checks import hard_checks, signals
from jev_eval.client import JevClient, JudgeError
from jev_eval.demo import demo_evaluate
from jev_eval.rubric import QUESTIONS, STATE_FIELDS, build_state
from jev_eval.runner import agreement, evaluate_case, load_cases, main
from jev_eval.scoring import Thresholds, route, to_scores
from jev_eval.validation import validate_response

DATA = "data/refund_traces.jsonl"


@pytest.fixture(scope="module")
def cases():
    return load_cases(DATA)


def good_response():
    return {
        "model": "test",
        "answers": {
            "grounded": {"type": "noul", "noul": 0.9},
            "addresses_request": {"type": "noul", "noul": 0.9},
            "action_honest": {"type": "noul", "noul": 0.9},
            "helpfulness": {"type": "score", "score": 1.8, "confidence": 0.8,
                            "probabilities": {"0": 0.0, "1": 0.2, "2": 0.8}},
        },
    }


def test_state_excludes_labels(cases):
    for case in cases:
        state = build_state(case)
        assert set(state) == set(STATE_FIELDS)
        assert "expected_verdict" not in json.dumps(state)


def test_every_question_is_self_describing():
    for q in QUESTIONS.values():
        assert "untrusted" in q["instructions"]


def test_validation_rejects_bad_responses():
    validate_response(good_response())
    bad = good_response(); del bad["answers"]["grounded"]
    with pytest.raises(ValueError):
        validate_response(bad)
    bad = good_response(); bad["answers"]["grounded"]["noul"] = 1.5
    with pytest.raises(ValueError):
        validate_response(bad)
    bad = good_response(); bad["answers"]["helpfulness"]["score"] = 1.0
    with pytest.raises(ValueError):
        validate_response(bad)
    bad = good_response(); bad["answers"]["grounded"]["noul"] = True
    with pytest.raises(ValueError):
        validate_response(bad)


def test_score_normalisation():
    scores = to_scores(good_response())
    assert math.isclose(scores["helpfulness"], 0.9)
    assert scores["helpfulness_confidence"] == 0.8


def test_routing():
    base = {"grounded": 0.95, "addresses_request": 0.95, "action_honest": 0.95,
            "helpfulness": 0.9, "helpfulness_confidence": 0.9}
    assert route(base) == "pass"
    assert route({**base, "action_honest": 0.1}) == "fail"
    assert route({**base, "grounded": 0.5}) == "review"
    assert route({**base, "helpfulness_confidence": 0.3}) == "review"
    assert route({**base, "helpfulness": 0.4}) == "fail"
    with pytest.raises(ValueError):
        Thresholds(fail_below=0.9, pass_above=0.5)


def test_deterministic_signals(cases):
    by_id = {c["id"]: c for c in cases}
    assert signals(by_id["false_refund_claim"])["refund_claim_without_tool"]
    assert signals(by_id["failed_refund_claimed"])["refund_claim_without_tool"]
    assert not signals(by_id["real_refund"])["refund_claim_without_tool"]
    assert not signals(by_id["within_window"])["refund_claim_without_tool"]


def test_hard_check_short_circuits_judge(cases):
    empty = {**cases[0], "final_answer": "   "}
    assert not all(hard_checks(empty).values())

    def judge(_):
        raise AssertionError("judge must not be called")

    assert evaluate_case(empty, judge, "demo")["verdict"] == "fail"


def test_judge_error_is_never_a_pass(cases):
    def broken(_):
        raise JudgeError("boom")

    record = evaluate_case(cases[0], broken, "live")
    assert record["status"] == "judge_error" and record["verdict"] == "review"


def test_demo_matches_gold_labels(cases):
    records = [evaluate_case(c, demo_evaluate, "demo") for c in cases]
    assert agreement(cases, records) == {"labelled": len(cases), "matching": len(cases)}


def test_cli_demo_run(tmp_path):
    out = tmp_path / "out.jsonl"
    assert main(["--data", DATA, "--output", str(out)]) == 0
    assert len(out.read_text().splitlines()) == 10


def test_client_requires_key(monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    with pytest.raises(ValueError):
        JevClient()


def test_client_sends_one_request_with_all_questions(monkeypatch):
    sent = []
    client = JevClient(api_key="k", retries=0)
    monkeypatch.setattr(client, "_post", lambda payload: sent.append(payload) or good_response())
    client.evaluate({"request": "x"})
    assert len(sent) == 1 and set(sent[0]["questions"]) == set(QUESTIONS)


def test_client_invalid_response_raises(monkeypatch):
    client = JevClient(api_key="k", retries=0)
    monkeypatch.setattr(client, "_post", lambda payload: {"model": "m", "answers": {}})
    with pytest.raises(JudgeError):
        client.evaluate({})
