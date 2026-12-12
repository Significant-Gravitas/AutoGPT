"""What a team organization's banner says as its plan ends: a warning from 14
days before, full access through the grace days, then read-only."""

from datetime import datetime, timedelta, timezone

import pytest

from backend.copilot.rate_limit import SubscriptionTier
from backend.data import org_plan, org_plan_status
from backend.data.org_plan import OrgPlan, OrgPlanSnapshot
from backend.data.org_plan_status import plan_end

NOW = datetime(2027, 1, 15, 12, 0, tzinfo=timezone.utc)


def _plan(**changes) -> OrgPlan:
    fields = {
        "tier": SubscriptionTier.BUSINESS,
        "seats": 3,
        "status": "active",
        "ends_at": NOW,
        "note": None,
        "updated_at": NOW,
    }
    return OrgPlan(**(fields | changes))


def _team(plan: OrgPlan | None, **changes) -> OrgPlanSnapshot:
    fields = {"org_id": "team-org", "exists": True, "is_live": True, "plan": plan}
    return OrgPlanSnapshot(**(fields | changes))


@pytest.fixture(autouse=True)
def payments(mocker):
    """Payments on, as on the hosted platform; returns the patch to turn off."""
    return mocker.patch.object(
        org_plan_status, "is_platform_payment_enabled", return_value=True
    )


@pytest.fixture
def grace_days(mocker):
    def set_days(days: int) -> None:
        mocker.patch.object(org_plan.settings.config, "org_plan_grace_days", days)

    set_days(0)
    return set_days


@pytest.mark.parametrize(
    "ends_in, state",
    [
        (timedelta(days=14, seconds=1), "none"),
        (timedelta(days=14), "ending"),
        (timedelta(days=10), "ending"),
        (timedelta(seconds=1), "ending"),
    ],
    ids=["a-second-before-the-window", "14-days-out", "10-days-out", "last-second"],
)
def test_the_warning_starts_14_days_before_the_end_date(grace_days, ends_in, state):
    end = plan_end(_team(_plan(ends_at=NOW + ends_in)), NOW)

    assert end.state == state
    if state == "ending":
        assert end.ends_at == NOW + ends_in


def test_with_no_grace_days_the_end_date_ends_it(grace_days):
    end = plan_end(_team(_plan(ends_at=NOW)), NOW)

    assert (end.state, end.ends_at, end.full_access_until) == ("ended", NOW, NOW)


@pytest.mark.parametrize(
    "since_end, state",
    [
        (timedelta(0), "grace"),
        (timedelta(days=7) - timedelta(seconds=1), "grace"),
        (timedelta(days=7), "ended"),
    ],
    ids=["the-end-date", "the-last-second-of-day-7", "after-day-7"],
)
def test_with_7_grace_days_the_banner_says_until_when(grace_days, since_end, state):
    grace_days(7)

    end = plan_end(_team(_plan(ends_at=NOW)), NOW + since_end)

    assert end.state == state
    assert end.full_access_until == NOW + timedelta(days=7)


@pytest.mark.parametrize(
    "snapshot",
    [
        _team(_plan(ends_at=None)),
        _team(_plan(ends_at=NOW + timedelta(days=60))),
        _team(_plan(status="canceled")),
        _team(None),
        _team(_plan(), is_personal=True),
        _team(_plan(), is_live=False),
        OrgPlanSnapshot(org_id="gone", exists=False),
    ],
    ids=[
        "no-end-date",
        "two-months-out",
        "canceled",
        "no-plan",
        "personal",
        "archived",
        "missing",
    ],
)
def test_nothing_to_say(grace_days, snapshot):
    assert plan_end(snapshot, NOW).state == "none"


@pytest.mark.parametrize(
    "ends_in",
    [timedelta(days=3), timedelta(0), -timedelta(days=30)],
    ids=["ending", "end-date", "long-ended"],
)
def test_with_payments_off_there_is_no_banner(grace_days, payments, ends_in):
    payments.return_value = False

    assert plan_end(_team(_plan(ends_at=NOW + ends_in)), NOW).state == "none"
