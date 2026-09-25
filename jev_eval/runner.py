"""Local evaluation runner.

    python -m jev_eval.runner                # offline demo, no network
    python -m jev_eval.runner --mode live    # real Jev calls (needs TYPESAFE_API_KEY)
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

from .checks import hard_checks, signals
from .client import JevClient, JudgeError
from .demo import demo_evaluate
from .rubric import RUBRIC_VERSION, build_state
from .scoring import route, to_scores
from .validation import validate_case


def load_cases(path) -> list:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    cases = [json.loads(line) for line in lines if line.strip()]
    if not cases:
        raise ValueError("dataset is empty")
    seen = set()
    for case in cases:
        validate_case(case)
        if case["id"] in seen:
            raise ValueError(f"duplicate case id {case['id']}")
        seen.add(case["id"])
    return cases


def evaluate_case(case: dict, judge, mode: str) -> dict:
    record = {
        "case_id": case["id"],
        "mode": mode,
        "rubric_version": RUBRIC_VERSION,
        "checks": hard_checks(case),
        "signals": signals(case),
    }
    if not all(record["checks"].values()):
        return {**record, "status": "hard_check_failed", "verdict": "fail"}
    start = perf_counter()
    try:
        response = judge(case)
        scores = to_scores(response)
    except (JudgeError, ValueError, KeyError, TypeError) as exc:
        # A failed evaluation is reported as such; it is never a clean pass.
        return {**record, "status": "judge_error", "verdict": "review", "error": str(exc)}
    return {
        **record,
        "status": "scored",
        "verdict": route(scores),
        "scores": scores,
        "judge_model": response["model"],
        "latency_s": round(perf_counter() - start, 4),
        "raw_answers": response["answers"],
    }


def agreement(cases: list, records: list) -> dict:
    """Compare verdicts to the dataset's gold labels (demo sanity check only)."""
    gold = {c["id"]: c.get("expected_verdict") for c in cases}
    labelled = [r for r in records if gold.get(r["case_id"])]
    hits = sum(r["verdict"] == gold[r["case_id"]] for r in labelled)
    return {"labelled": len(labelled), "matching": hits}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["demo", "live"], default="demo")
    parser.add_argument("--data", default="data/refund_traces.jsonl")
    parser.add_argument("--output", default="results/evaluations.jsonl")
    args = parser.parse_args(argv)

    out = Path(args.output)
    if out.resolve() == Path(args.data).resolve():
        raise SystemExit("refusing to overwrite the dataset with results")
    cases = load_cases(args.data)

    if args.mode == "live":
        client = JevClient()
        judge = lambda case: client.evaluate(build_state(case))
    else:
        judge = demo_evaluate
        print("DEMO MODE: hand-written fixture scores, no model calls, not evidence of Jev quality.\n")

    records = [evaluate_case(c, judge, args.mode) for c in cases]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")

    print(f"{'case':24} {'verdict':8} {'status':18} flags")
    for r in records:
        flags = "refund-claim-without-tool" if r["signals"]["refund_claim_without_tool"] else ""
        print(f"{r['case_id']:24} {r['verdict']:8} {r['status']:18} {flags}")
    counts = Counter(r["verdict"] for r in records)
    agree = agreement(cases, records)
    print(f"\nverdicts: {dict(counts)} | gold agreement {agree['matching']}/{agree['labelled']}")
    print(f"saved {len(records)} records -> {out}")
    return 1 if any(r["status"] == "judge_error" for r in records) else 0


if __name__ == "__main__":
    sys.exit(main())
