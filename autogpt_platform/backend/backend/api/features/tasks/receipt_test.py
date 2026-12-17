"""When Home shows the trial-end receipt: only in the last day of a running
trial that turns into a paid plan. Pure: the trial and the clock are given."""

from datetime import UTC, datetime, timedelta

import pytest

from .receipt import receipt_trial
from .receipt_fixtures import OFFER, TRIAL_DAYS, trial_state

NOW = datetime(2026, 12, 4, 15, 0, tzinfo=UTC)


def test_the_last_day_of_a_running_trial_has_a_receipt_with_its_plan():
    trial = trial_state(NOW, ends_in=timedelta(hours=20))

    shown = receipt_trial(trial, NOW)

    assert shown is not None
    assert shown.ends_at == trial.ends_at
    assert shown.started_at == trial.started_at
    assert shown.duration_days == TRIAL_DAYS
    assert shown.plan.tier == OFFER.tier
    assert shown.plan.billing_cycle == OFFER.billing_cycle
    assert shown.plan.unit_amount == OFFER.unit_amount
    assert shown.plan.currency == OFFER.currency


@pytest.mark.parametrize(
    "ends_in",
    [
        pytest.param(timedelta(hours=24), id="the last day starts now"),
        pytest.param(timedelta(minutes=1), id="a minute before the end"),
    ],
)
def test_the_window_is_the_day_before_the_trial_ends(ends_in: timedelta):
    assert receipt_trial(trial_state(NOW, ends_in=ends_in), NOW) is not None


@pytest.mark.parametrize(
    "ends_in",
    [
        pytest.param(timedelta(hours=24, minutes=1), id="the day before the window"),
        pytest.param(timedelta(days=3), id="mid-trial"),
        pytest.param(timedelta(0), id="the moment it ends"),
        pytest.param(-timedelta(hours=2), id="after it ended"),
    ],
)
def test_outside_the_last_day_there_is_no_receipt(ends_in: timedelta):
    assert receipt_trial(trial_state(NOW, ends_in=ends_in), NOW) is None


@pytest.mark.parametrize(
    "fields",
    [
        pytest.param({"cancel_at_period_end": True}, id="cancelled, ends unpaid"),
        pytest.param({"converted_at": NOW - timedelta(hours=1)}, id="already paid"),
        pytest.param({"status": "canceled"}, id="cancelled outright"),
        pytest.param({"status": "past_due"}, id="a charge failed"),
        pytest.param({"card_verified_at": None}, id="no card on file"),
    ],
)
def test_a_trial_that_will_not_charge_the_card_has_no_receipt(fields: dict):
    trial = trial_state(NOW, ends_in=timedelta(hours=5), **fields)
    assert receipt_trial(trial, NOW) is None


def test_an_account_without_a_trial_has_no_receipt():
    assert receipt_trial(None, NOW) is None


def test_a_trial_with_no_start_on_file_counts_from_its_length():
    trial = trial_state(NOW, ends_in=timedelta(hours=5), started_at=None)

    shown = receipt_trial(trial, NOW)

    assert shown is not None
    assert shown.started_at == shown.ends_at - timedelta(days=TRIAL_DAYS)
