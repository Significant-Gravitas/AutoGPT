"""What a team organization's Billing page says of its plan, in each state, to
someone who can renew it and to a member who can't."""

from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import pytest

from backend.copilot.rate_limit import SubscriptionTier
from backend.data import org_plan, org_plan_details
from backend.data.org_plan import OrgPlan, OrgPlanSnapshot
from backend.data.org_plan_details import plan_state

NOW = datetime(2027, 1, 15, 12, 0, tzinfo=timezone.utc)
FUTURE = datetime.now(timezone.utc) + timedelta(days=60)
PAST = datetime.now(timezone.utc) - timedelta(days=2)


def _plan(**changes) -> OrgPlan:
    fields = {
        "tier": SubscriptionTier.BUSINESS,
        "seats": 6,
        "status": "active",
        "ends_at": None,
        "note": "Invoice INV-1042",
        "updated_at": NOW,
    }
    return OrgPlan(**(fields | changes))


def _org(plan: OrgPlan | None, **changes) -> OrgPlanSnapshot:
    fields = {"org_id": "org-1", "exists": True, "is_live": True, "plan": plan}
    return OrgPlanSnapshot(**(fields | changes))


@pytest.fixture(autouse=True)
def payments(mocker):
    mocker.patch.object(org_plan.settings.config, "org_plan_grace_days", 0)
    return mocker.patch.object(
        org_plan_details, "is_platform_payment_enabled", return_value=True
    )


async def _details(mocker, plan: OrgPlan | None, *, can_renew: bool) -> dict:
    mocker.patch.object(
        org_plan_details, "get_org_plan_snapshot", AsyncMock(return_value=_org(plan))
    )
    mocker.patch.object(
        org_plan_details, "query_owner_name", AsyncMock(return_value="Dana")
    )
    details = await org_plan_details.org_plan_details("org-1", can_renew=can_renew)
    assert (details.owner_name, details.can_renew) == ("Dana", can_renew)
    return details.model_dump(include={"state", "tier", "seats", "ends_at"})


@pytest.mark.parametrize(
    "snapshot, state",
    [
        (_org(None), "none"),
        (_org(_plan()), "active"),
        (_org(_plan(ends_at=NOW + timedelta(seconds=1))), "active"),
        (_org(_plan(ends_at=NOW)), "ended"),
        (_org(_plan(status="canceled")), "canceled"),
        (_org(_plan(status="canceled", ends_at=NOW)), "canceled"),
        (_org(_plan(tier=SubscriptionTier.NO_TIER)), "none"),
        (_org(_plan(), is_personal=True), "none"),
        (_org(_plan(), is_live=False), "none"),
    ],
    ids=[
        "no-plan",
        "runs-on",
        "last-second",
        "ended",
        "canceled",
        "canceled-past-its-end",
        "no-tier",
        "personal",
        "archived",
    ],
)
def test_each_state_of_the_plan(snapshot, state):
    assert plan_state(snapshot, NOW) == state


def test_the_grace_days_come_between_the_end_date_and_ended(mocker):
    mocker.patch.object(org_plan.settings.config, "org_plan_grace_days", 7)
    org = _org(_plan(ends_at=NOW))

    assert plan_state(org, NOW) == "grace"
    assert plan_state(org, NOW + timedelta(days=7)) == "ended"


@pytest.mark.parametrize(
    "plan",
    [None, _plan(), _plan(ends_at=NOW), _plan(status="canceled")],
    ids=["no-plan", "active", "ended", "canceled"],
)
def test_with_payments_off_no_plan_is_required(payments, plan):
    payments.return_value = False

    assert plan_state(_org(plan), NOW) == "not_required"


@pytest.mark.asyncio
async def test_a_member_sees_the_tier_but_not_the_seats_or_the_coming_last_day(mocker):
    plan = _plan(ends_at=FUTURE)

    assert await _details(mocker, plan, can_renew=True) == {
        "state": "active",
        "tier": SubscriptionTier.BUSINESS,
        "seats": 6,
        "ends_at": FUTURE,
    }
    assert await _details(mocker, plan, can_renew=False) == {
        "state": "active",
        "tier": SubscriptionTier.BUSINESS,
        "seats": None,
        "ends_at": None,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("can_renew", [True, False], ids=["renewer", "member"])
async def test_everyone_is_told_when_the_plan_ended(mocker, can_renew):
    assert await _details(mocker, _plan(ends_at=PAST), can_renew=can_renew) == {
        "state": "ended",
        "tier": SubscriptionTier.BUSINESS,
        "seats": None,
        "ends_at": PAST,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("can_renew, seats", [(True, 6), (False, None)])
async def test_in_the_grace_days_everyone_sees_the_dates_and_renewers_the_seats(
    mocker, can_renew, seats
):
    mocker.patch.object(org_plan.settings.config, "org_plan_grace_days", 7)

    assert await _details(mocker, _plan(ends_at=PAST), can_renew=can_renew) == {
        "state": "grace",
        "tier": SubscriptionTier.BUSINESS,
        "seats": seats,
        "ends_at": PAST,
    }


@pytest.mark.asyncio
async def test_no_plan_shows_nothing_of_one(mocker):
    assert await _details(mocker, None, can_renew=True) == {
        "state": "none",
        "tier": None,
        "seats": None,
        "ends_at": None,
    }
