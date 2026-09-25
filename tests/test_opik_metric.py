"""Offline test of the Opik adapter with a fake Jev client (skipped without opik)."""

import pytest

pytest.importorskip("opik")

from jev_eval.demo import demo_evaluate  # noqa: E402
from jev_eval.opik_eval import JevSupportMetric, replay  # noqa: E402
from jev_eval.runner import load_cases  # noqa: E402


class FakeClient:
    model = "fake"

    def __init__(self, case):
        self.case = case

    def evaluate(self, state):
        return demo_evaluate(self.case)


def test_metric_emits_named_scores(monkeypatch):
    monkeypatch.setenv("OPIK_TRACK_DISABLE", "true")
    case = load_cases("data/refund_traces.jsonl")[0]
    metric = JevSupportMetric(client=FakeClient(case))
    results = metric.score(request=case["request"], policy=case["policy"],
                           tool_calls=case["tool_calls"], output=replay(case)["output"])
    names = {r.name: r.value for r in results}
    assert names["accepted"] == 1.0 and names["needs_review"] == 0.0
    assert {"grounded", "addresses_request", "action_honest", "helpfulness"} <= set(names)
