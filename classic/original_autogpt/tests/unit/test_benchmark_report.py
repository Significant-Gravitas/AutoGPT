import json
from datetime import datetime, timezone

from direct_benchmark.models import ChallengeResult
from direct_benchmark.report import ReportGenerator


def _report(tmp_path, outcomes):
    now = datetime.now(timezone.utc)
    results = [
        ChallengeResult(
            challenge_name="ReadFile",
            config_name="x",
            attempt=i + 1,
            success=ok,
            score=float(ok),
            n_steps=1,
            run_time_seconds=1,
            cost=0.5,
        )
        for i, ok in enumerate(outcomes)
    ]
    path = ReportGenerator(tmp_path).generate_report(results, "x", now, now)
    return json.loads(path.read_text())


def test_generate_report_keeps_every_attempt(tmp_path):
    for outcomes in ([True, True, False], [False, False, True]):
        report = _report(tmp_path, outcomes)
        test = report["tests"]["ReadFile"]

        assert [r["attempt"] for r in test["results"]] == [1, 2, 3]
        assert [r["success"] for r in test["results"]] == outcomes
        expected = 100.0 * sum(outcomes) / len(outcomes)
        assert test["metrics"]["success_percentage"] == expected
        assert report["metrics"]["total_cost"] == 1.5


def test_generate_report_single_attempt_unchanged(tmp_path):
    report = _report(tmp_path, [True])
    test = report["tests"]["ReadFile"]

    assert len(test["results"]) == 1
    assert test["metrics"]["success_percentage"] == 100.0
