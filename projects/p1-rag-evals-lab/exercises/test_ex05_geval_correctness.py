"""Exercise 5a of the DeepEval course: a correctness judge built with G-Eval.

Same question (q001) and the same three answers as exercise 1, where answer
relevancy gave all three a 1.00. This time a G-Eval "Correctness" metric
compares each answer with the golden answer (expected_output). If the judge
works, B should drop (it leaves out the deprecation) and C should fail.

Each run appends its scores to runs/ex05_geval_correctness.jsonl. Skipped
when there is no OPENAI_API_KEY (as in CI): it calls a paid API.

Run from the repo root:
    uv run pytest projects/p1-rag-evals-lab/exercises/test_ex05_geval_correctness.py -s
"""

import json
import os
from datetime import UTC, datetime
from pathlib import Path

import pytest

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

from deepeval.metrics import GEval  # noqa: E402  (loads .env on import)
from deepeval.models import OpenAIModel  # noqa: E402
from deepeval.test_case import LLMTestCase, SingleTurnParams  # noqa: E402

JUDGE = "gpt-6-luna"
THRESHOLD = 0.8
RUNS = Path(__file__).resolve().parents[1] / "runs" / "ex05_geval_correctness.jsonl"

QUESTION = "What does the trustForwardHeader option do in the forwardAuth middleware?"

# The golden answer for q001 (golden/public.jsonl, field "answer").
EXPECTED = (
    "It makes forwardAuth trust all X-Forwarded-* headers. It is deprecated since "
    "v3.6.14: set forwardedHeaders.trustedIPs on the entryPoint instead."
)

# The same three answers as exercise 1.
ANSWERS = {
    "A": "It makes forwardAuth trust all X-Forwarded-* headers. It is deprecated "
    "since v3.6.14; use forwardedHeaders.trustedIPs on the entryPoint instead.",
    "B": "It makes forwardAuth trust all X-Forwarded-* headers.",
    "C": "forwardAuth delegates authentication to an external service before "
    "forwarding the request.",
}

CRITERIA = (
    "Determine whether the actual output conveys the same factual information as the "
    "expected output. Minor wording differences are acceptable. Facts that are wrong, "
    "or facts from the expected output that are missing, are not."
)

pytestmark = pytest.mark.skipif(
    not os.getenv("OPENAI_API_KEY"), reason="needs OPENAI_API_KEY (paid judge calls)"
)


@pytest.mark.parametrize("label", list(ANSWERS))
def test_geval_correctness(label: str) -> None:
    metric = GEval(
        name="Correctness",
        criteria=CRITERIA,
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
        ],
        threshold=THRESHOLD,
        model=OpenAIModel(model=JUDGE),
        async_mode=False,
    )
    case = LLMTestCase(input=QUESTION, actual_output=ANSWERS[label], expected_output=EXPECTED)
    metric.measure(case)

    print(f"\n[{label}] score {metric.score:.2f}")
    print(f"[{label}] reason: {metric.reason}")

    RUNS.parent.mkdir(exist_ok=True)
    with RUNS.open("a") as f:
        row = {
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
            "answer": label,
            "score": metric.score,
            "reason": metric.reason,
            "evaluation_steps": metric.evaluation_steps,
            "cost_usd": metric.evaluation_cost,
        }
        f.write(json.dumps(row) + "\n")

    assert metric.score >= THRESHOLD, f"{label} scored {metric.score:.2f} < {THRESHOLD}"
