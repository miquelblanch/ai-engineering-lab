"""Offline tests for ex07_dataset.py: evaluate() runs with a fixed fake metric."""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

import ex07_dataset as ex  # noqa: E402
import golden_set as gs  # noqa: E402
from deepeval import evaluate  # noqa: E402
from deepeval.evaluate.configs import AsyncConfig, DisplayConfig  # noqa: E402
from deepeval.metrics import BaseMetric  # noqa: E402
from deepeval.test_case import LLMTestCase  # noqa: E402

SCORES = {"q001": 0.2, "q002": 1.0, "q018": 0.5}


class Fixed(BaseMetric):
    """Scores each test case from SCORES, by name; no LLM involved."""

    def __init__(self, name):
        self._name, self.threshold = name, 0.5
        self.async_mode, self.strict_mode, self.include_reason = False, False, True
        self.evaluation_model = "fake"

    @property
    def __name__(self):
        return self._name

    def measure(self, test_case, *a, **k):
        self.score = SCORES[test_case.name]
        self.reason = f"fixed {self.score}"
        self.success = self.score >= self.threshold
        return self.score

    async def a_measure(self, test_case, *a, **k):
        return self.measure(test_case)

    def is_successful(self):
        return self.success


def q(qid, qtype):
    return gs.Question(qid, "traefik", qtype, f"{qid}?", (), ("a.md",), "", "gold")


def test_pick_takes_ten_of_each_type():
    qs = [q(f"q{i:03d}", "identifier" if i <= 48 else "semantic") for i in range(1, 101)]
    chosen = ex.pick(qs)
    assert len(chosen) == 20
    assert sum(x.type == "semantic" for x in chosen) == 10


def test_evaluate_rows_summary_and_worst(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cases = [
        LLMTestCase(name=i, input=f"{i}?", actual_output="a", expected_output="g") for i in SCORES
    ]
    result = evaluate(
        test_cases=cases,
        metrics=[Fixed(m) for m in ex.METRICS],
        async_config=AsyncConfig(run_async=False),
        display_config=DisplayConfig(print_results=False, show_indicator=False),
    )
    types = {"q001": "identifier", "q002": "identifier", "q018": "semantic"}
    rows = ex.rows_from(result, types)
    assert [r["id"] for r in rows] == ["q001", "q002", "q018"]
    assert rows[0]["scores"] == {m: 0.2 for m in ex.METRICS}
    summ = ex.summary(rows)
    assert round(summ["identifier"]["Faithfulness"], 2) == 0.6
    assert summ["semantic"]["Contextual Recall"] == 0.5
    assert [r["id"] for r in ex.worst(rows, 2)] == ["q001", "q018"]


def test_compare_and_passed():
    before = {"rows": [{"id": "q001", "scores": {"a": 0.0, "b": 1.0}}]}
    after = [{"id": "q001", "scores": {"a": 1.0, "b": 1.0}}]
    lines = ex.compare(after, before)
    assert lines[-2] == "| q001 | 0.50 | 1.00 | +0.50 up |"
    assert lines[-1].strip() == "0 questions unchanged."
    assert ex.passed(before["rows"]) == "0/1" and ex.passed(after) == "1/1"


def test_select_holdout_is_the_rest():
    qs = [
        SimpleNamespace(id=f"q{i:03d}", type=t)
        for i, t in enumerate(["identifier"] * 12 + ["semantic"] * 12, 1)
    ]
    dev, hold = ex.select(qs, "dev"), ex.select(qs, "holdout")
    assert len(dev) == 20 and len(hold) == 4
    assert not {q.id for q in dev} & {q.id for q in hold}


def test_summary_and_compare_by_corpus():
    rows = [
        {
            "id": "q1",
            "type": "identifier",
            "source": "immich",
            "scores": {"Contextual Recall": 0.0},
        },
        {"id": "q2", "type": "semantic", "source": "traefik", "scores": {"Contextual Recall": 1.0}},
    ]
    summ = ex.summary(rows)
    assert list(summ) == ["identifier", "semantic", "immich", "traefik", "all"]
    assert summ["immich"]["Contextual Recall"] == 0.0 and summ["all"]["Contextual Recall"] == 0.5
    after = [dict(r, scores={"Contextual Recall": 1.0}) for r in rows]
    lines = ex.compare_groups(after, rows)
    assert "| immich | 0.00 | 1.00 | 0/1 | 1/1 |" in lines
    assert "| all | 0.50 | 1.00 | 1/2 | 2/2 |" in lines


def test_batches_and_partial_roundtrip(tmp_path, monkeypatch):
    assert ex.batches(list(range(25)), 10) == [
        list(range(10)),
        list(range(10, 20)),
        list(range(20, 25)),
    ]
    monkeypatch.setattr(ex, "RUNS", tmp_path)
    part = ex.partial_path("holdout", 3, "geval")
    assert part.name == "ex07-partial-holdout-c3-geval.jsonl"
    assert ex.load_partial(part) == []
    part.write_text('{"id": "q005"}\n{"id": "q006"}\n', encoding="utf-8")
    assert [r["id"] for r in ex.load_partial(part)] == ["q005", "q006"]
