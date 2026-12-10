"""The line Otto quotes and the approval card shows for a rule's cost."""

import pytest

from .rule_cost import RuleEstimate

KNOWN = RuleEstimate(
    run_cents=5,
    run_basis="runs",
    runs_averaged=12,
    runs_per_day=10,
    volume_basis="stated",
    month_cents=1500,
    cap_runs_per_day=500,
    cap_month_cents=75_000,
)


@pytest.mark.parametrize(
    "estimate, line",
    [
        (
            KNOWN,
            "About $15.00 a month: 10 runs a day at $0.05 a run (the average of its "
            "last 12 runs). At its cap of 500 runs a day, up to $750.00 a month.",
        ),
        (
            KNOWN.model_copy(
                update={
                    "run_cents": 2,
                    "run_basis": "minimum",
                    "runs_per_day": 2.5,
                    "volume_basis": "changes",
                    "month_cents": 150,
                    "cap_month_cents": 30_000,
                }
            ),
            "At least $1.50 a month: 2.5 runs a day (its changes over the last 30 "
            "days) at $0.02 or more a run (its steps' prices; it has run fewer than "
            "3 times). At its cap of 500 runs a day, $300.00 a month or more.",
        ),
        (
            KNOWN.model_copy(update={"runs_per_day": None, "month_cents": None}),
            "How often it would run isn't known. $0.05 a run (the average of its last "
            "12 runs). At its cap of 500 runs a day, up to $750.00 a month.",
        ),
        (
            KNOWN.model_copy(
                update={
                    "runs_per_day": 800,
                    "volume_basis": "dates",
                    "month_cents": 75_000,
                }
            ),
            "About $750.00 a month: 800 runs a day (its rows dated in the next 30 "
            "days) at $0.05 a run (the average of its last 12 runs). At its cap of "
            "500 runs a day, up to $750.00 a month. At that rate it would reach its "
            "cap and pause.",
        ),
        (
            KNOWN.model_copy(update={"monthly_cap_cents": 5000}),
            "About $15.00 a month: 10 runs a day at $0.05 a run (the average of its "
            "last 12 runs). Never more than $50.00 a month, give or take one run: it "
            "pauses when its runs over the last 30 days reach $50.00.",
        ),
        (
            KNOWN.model_copy(update={"monthly_cap_cents": 1000}),
            "Never more than $10.00 a month, give or take one run: it pauses when its "
            "runs over the last 30 days reach $10.00. Without the limit, 10 runs a "
            "day at $0.05 a run (the average of its last 12 runs) would cost about "
            "$15.00 a month, so it would reach the limit and pause.",
        ),
        (
            KNOWN.model_copy(
                update={
                    "runs_per_day": 800,
                    "month_cents": 75_000,
                    "monthly_cap_cents": 1000,
                }
            ),
            "Never more than $10.00 a month, give or take one run: it pauses when its "
            "runs over the last 30 days reach $10.00. Without the limit, 800 runs a "
            "day at $0.05 a run (the average of its last 12 runs) would cost about "
            "$750.00 a month, so it would reach its cap of 500 runs a day and pause.",
        ),
        (
            KNOWN.model_copy(
                update={
                    "runs_per_day": None,
                    "month_cents": None,
                    "monthly_cap_cents": 1000,
                }
            ),
            "How often it would run isn't known. $0.05 a run (the average of its last "
            "12 runs). Never more than $10.00 a month, give or take one run: it "
            "pauses when its runs over the last 30 days reach $10.00.",
        ),
    ],
)
def test_a_rules_cost_reads_as_dollars_with_where_each_figure_came_from(
    estimate: RuleEstimate, line: str
):
    assert estimate.describe() == line
