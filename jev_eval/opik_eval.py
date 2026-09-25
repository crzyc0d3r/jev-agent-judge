"""Log Jev judgments as an Opik experiment (opt-in; makes live API calls).

    pip install -e '.[opik]'
    opik configure
    export TYPESAFE_API_KEY=...
    python -m jev_eval.opik_eval --project jev-support-judge

This is a custom metric built on Opik's extension interface, not a native Jev
integration. One Jev request per trace becomes several named Opik score columns.
Jev returns no written explanation, so none is invented for Opik's `reason` field.
"""

import argparse
import os
from uuid import uuid4

import opik
from opik import Opik, track
from opik.evaluation import evaluate
from opik.evaluation.metrics import base_metric, score_result

from .checks import hard_checks, signals
from .client import JevClient
from .rubric import RUBRIC_VERSION, build_state
from .runner import load_cases
from .scoring import route, to_scores


class JevSupportMetric(base_metric.BaseMetric):
    def __init__(self, client=None, name="jev_support"):
        super().__init__(name=name)
        self.client = client or JevClient()

    @track(name="jev_judge")
    def score(self, request, policy, tool_calls, output, **ignored):
        state = {"request": request, "policy": policy, "tool_calls": tool_calls, "final_answer": output}
        if not all(hard_checks(state).values()):
            return [
                score_result.ScoreResult(name="hard_checks_pass", value=0.0),
                score_result.ScoreResult(name="accepted", value=0.0),
            ]
        response = self.client.evaluate(state)
        scores = to_scores(response)
        verdict = route(scores)
        opik.opik_context.update_current_span(
            metadata={
                "rubric_version": RUBRIC_VERSION,
                "judge_model": response["model"],
                "raw_answers": response["answers"],
                "verdict": verdict,
                "signals": signals(state),
            }
        )
        results = [score_result.ScoreResult(name=k, value=v) for k, v in scores.items()]
        return results + [
            score_result.ScoreResult(name="hard_checks_pass", value=1.0),
            score_result.ScoreResult(name="needs_review", value=float(verdict == "review")),
            score_result.ScoreResult(name="accepted", value=float(verdict == "pass")),
        ]


@track(name="replay_trace")
def replay(item: dict) -> dict:
    """Return the frozen agent answer. Nothing is regenerated, so only the judge varies."""
    return {"output": item["final_answer"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/refund_traces.jsonl")
    parser.add_argument("--project", default=os.environ.get("OPIK_PROJECT_NAME", "jev-support-judge"))
    args = parser.parse_args(argv)

    metric = JevSupportMetric()  # fail fast on missing Jev credentials before touching Opik
    cases = load_cases(args.data)
    run_id = uuid4().hex[:8]
    client = Opik(project_name=args.project)
    dataset = client.get_or_create_dataset(name=f"refund-traces-{run_id}", project_name=args.project)
    # Only the judge-visible state goes to Opik; gold labels and demo fixtures stay local.
    dataset.insert([{"case_id": c["id"], **build_state(c)} for c in cases])
    try:
        evaluate(
            dataset=dataset,
            task=replay,
            scoring_metrics=[metric],
            experiment_name=f"jev-{RUBRIC_VERSION}-{run_id}",
            project_name=args.project,
            task_threads=1,
            experiment_config={
                "rubric_version": RUBRIC_VERSION,
                "requested_judge_model": metric.client.model,
                "data": "synthetic frozen traces",
            },
        )
    finally:
        opik.flush_tracker()
    print("Check the experiment for metric errors as well as scores: an error is not a pass.")


if __name__ == "__main__":
    main()
