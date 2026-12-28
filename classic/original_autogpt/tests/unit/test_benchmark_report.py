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


def test_comparison_keeps_every_attempt(tmp_path):
    results = {
        config: [
            ChallengeResult(
                challenge_name="ReadFile", config_name=config, attempt=i, success=i == 1
            )
            for i in (1, 2, 3)
        ]
        for config in ("one_shot/claude", "rewoo/claude")
    }

    path = ReportGenerator(tmp_path).generate_comparison_report(
        results, datetime.now(timezone.utc)
    )

    comparison = json.loads(path.read_text())["results"]
    for config in results:
        assert comparison[config]["tests_passed"] == 1
        attempts = comparison[config]["test_results"]["ReadFile"]
        assert [(a["attempt"], a["success"]) for a in attempts] == [
            (1, True),
            (2, False),
            (3, False),
        ]
