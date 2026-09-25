# jev-agent-judge

Evaluate a refund-support agent's recorded runs with **Jev** — a model that answers a fixed set of typed questions about some state and returns numbers your code can use directly — and record every judgment as an **Opik** experiment.

## Why

LLM-as-a-judge works, but an LLM judge is still a text generator: even when you only need three yes/no answers and a rating, it produces them one token at a time. At production volume, where every agent run gets checked on several criteria, that latency and cost decide how much you can evaluate.

Jev uses a different interface. You send the **state** (the customer request, the policy, the tool results and the agent's final answer) together with a set of **questions**. Each question has a typed answer space (a **primitive**):

| Primitive | Returns | Used here for |
|---|---|---|
| `noul` | Probability (0–1) that a proposition is true | `grounded`, `addresses_request`, `action_honest` |
| `score` | Probability-weighted mean over ordered rubric levels, plus the level distribution and a `confidence` value | `helpfulness` (3 levels) |

All questions share one request and are answered independently in parallel. This project wraps that in a small evaluation system with clear responsibilities:

- **Code** handles exact conditions (empty answer, length limit, whether `issue_refund` actually succeeded).
- **Jev** handles focused semantic questions (is every claim supported, did the answer respond to the question, did it claim an action that never happened).
- **Review** handles uncertainty: scores in the middle go to a human instead of being rounded to pass or fail.
- **Opik** stores traces, scores and experiment metadata so rubric or agent versions can be compared.

This is **post-run** evaluation of frozen traces. It does not authorize refunds or block unsafe actions. Those controls belong in a separate path that runs before execution.

### Reading the numbers correctly

- `grounded = 0.98` means a 0.98 probability that *all claims are supported*. It does **not** mean "98% of the answer is grounded". A value near 0.5 is uncertainty, not a middling answer.
- `helpfulness` comes back on the rubric's 0–2 scale. It is divided by 2 to give a 0–1 **rating**. A rating of 0.8 is not 80% confidence.
- `helpfulness_confidence` summarises how peaked the level distribution is. It is used only to decide what needs review. It is not a verified probability that the judge is right.

## Architecture

```mermaid
flowchart LR
    D[(refund_traces.jsonl<br/>frozen synthetic traces)] --> L[runner.load_cases<br/>validate schema]
    L --> H{checks.hard_checks<br/>exact rules}
    H -- fail --> F[verdict: fail<br/>judge not called]
    H -- pass --> S[rubric.build_state<br/>allowlisted evidence only]
    S --> J{{Jev API<br/>POST /v1/systemone<br/>4 typed questions, 1 request}}
    S -. demo mode .-> X[demo.demo_evaluate<br/>hand-written fixtures]
    J --> V[validation.validate_response]
    X --> V
    V --> M[scoring.to_scores<br/>normalise to 0-1]
    M --> R{scoring.route}
    R --> P[pass]
    R --> RV[review]
    R --> FL[fail]
    M --> O[(Opik experiment<br/>opik_eval.JevSupportMetric)]
    C[checks.signals<br/>regex heuristics] --> O
```

## Code map

```
jev-agent-judge/
├── jev_eval/
│   ├── rubric.py       # The versioned rubric: 4 self-contained questions + injection guard;
│   │                   #   build_state() allowlists the evidence the judge may see
│   ├── validation.py   # Strict schema checks for dataset cases and Jev responses
│   │                   #   (types, ranges, probabilities sum to 1, score == weighted mean)
│   ├── checks.py       # Deterministic layer: hard checks that can fail a trace without a model call,
│   │                   #   plus logged heuristic signals (e.g. refund claimed but no successful tool call)
│   ├── scoring.py      # Maps answers to 0-1 metric columns; three-way pass/review/fail routing
│   ├── client.py       # Standard-library HTTP client: one request per trace, timeout,
│   │                   #   bounded retries on 429/5xx, no retry on auth errors, never echoes server bodies
│   ├── demo.py         # Offline stand-in that turns dataset fixtures into Jev-shaped responses
│   ├── runner.py       # CLI: load -> hard checks -> judge -> validate -> route -> results/evaluations.jsonl
│   └── opik_eval.py    # Opik custom metric (one Jev call -> many named scores) + experiment runner
├── data/
│   └── refund_traces.jsonl   # 10 synthetic traces: correct answers, an invented return window,
│                             #   false refund claims, an ignored question, an evaluator-injection attempt, ...
├── tests/
│   ├── test_pipeline.py      # Validation, routing, label leakage, error handling, client behaviour, CLI
│   └── test_opik_metric.py   # Opik adapter with a fake client (skipped if opik isn't installed)
├── pyproject.toml / requirements.txt
└── .env.example              # TYPESAFE_API_KEY, JEV_MODEL, OPIK_PROJECT_NAME placeholders
```

How the pieces fit: `runner.py` and `opik_eval.py` are the two entry points. Both load the same dataset, apply the same `checks.py` rules, send the same `rubric.build_state()` output to `client.py`, and pass responses through `validation.py` and `scoring.py`. The only difference is where results go: a local JSONL file or an Opik experiment.

### Design rules worth keeping

- **Evidence, not answers, goes to the judge.** Each trace carries `expected_verdict` and `demo` fixtures for local checks. `build_state()` strips them so the judge cannot see the label.
- **A failed evaluation is never a pass.** Network errors, auth errors or malformed responses produce `status: judge_error` / `verdict: review`, and the CLI exits non-zero.
- **Question text carries the meaning.** Jev does not use question IDs during inference, so each instruction is self-contained and includes a guard telling the judge to treat the trace as data.
- **No invented explanations.** Jev returns values, not rationales, so nothing is written into Opik's `reason` field. Raw answers, the judge model and the rubric version go into span metadata instead.
- **Frozen traces.** `replay()` returns the recorded answer, so the judge is the only variable between runs.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'

# 1. Offline demo: no network, hand-written fixture scores
python -m jev_eval.runner
pytest

# 2. Live Jev judgments written to results/evaluations.jsonl
export TYPESAFE_API_KEY="your-key"        # placeholder; never commit keys
python -m jev_eval.runner --mode live

# 3. Live Jev + Opik experiment
pip install -e '.[opik]'
opik configure                            # Opik Cloud or a self-hosted Opik server
python -m jev_eval.opik_eval --project jev-support-judge
```

Demo output is **not** evidence of how well Jev performs. It only exercises the pipeline. Before trusting live results, label a representative sample of your own traces, compare verdicts, measure the failures the judge misses, and tune `scoring.Thresholds`. Keep the rubric and judge version fixed while you compare agent versions, and review a sample of confident verdicts as well as uncertain ones. Redact personal data before you replace the synthetic traces with real ones.

## When not to use this

If an evaluation needs a written explanation, several reasoning steps, or an answer outside a known set, an LLM judge is still the better tool. Jev pays off for repeated, bounded judgments where cost and latency limit how much you can evaluate.

## References

- Reference implementation this project is based on: <https://github.com/patchy631/jev-as-judge>
- Opik (open-source LLM evaluation and observability): <https://github.com/comet-ml/opik>
- Opik custom metrics: <https://www.comet.com/docs/opik/evaluation/metrics/custom_metric>
- Jev primitives: [Noul](https://docs.typesafe.ai/primitives/noul), [Score](https://docs.typesafe.ai/primitives/score), [Confidence](https://docs.typesafe.ai/confidence)
