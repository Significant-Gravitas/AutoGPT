"""Whether a team plan waits for an account, as ``GET /api/orgs/default`` tells
every account that may create an organization, end to end through the real app,
Postgres and Redis with payments on: also one that no paywall would stop. What
the paywall goes by (``team_plan_waiting``) stays as it was."""

from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock

import pytest

from backend.api.features.orgs import routes as org_routes
from backend.api.request_path.customer_setup_test import (
    Shop,
    _team_owner,
    payments_on,
    shop,
)
from backend.api.request_path.round_trip_budget_test import CountRoundTrips
from backend.data.db import prisma

__all__ = ["payments_on", "shop"]

pytestmark = [
    pytest.mark.asyncio(loop_scope="session"),
    pytest.mark.real_org_access,
]


async def test_someone_with_nothing_that_covers_them_is_told_at_both_doors(
    shop: Shop,
) -> None:
    buyer = await _buyer_whose_plan_waits(shop, about="Makes anvils.")

    told = await _default(shop, buyer)

    assert (told["team_plan_ready"], told["team_plan_waiting"]) == (True, True)
    assert told["team_plan_about"] == "Makes anvils."


async def test_someone_with_a_plan_of_their_own_is_told_and_meets_no_paywall(
    shop: Shop,
) -> None:
    buyer = await _buyer_whose_plan_waits(shop, about="Makes anvils.")
    await prisma.user.update(where={"id": buyer}, data={"subscriptionTier": "PRO"})

    told = await _default(shop, buyer)

    assert (told["team_plan_ready"], told["team_plan_waiting"]) == (True, False)
    assert told["team_plan_about"] == "Makes anvils."


async def test_someone_another_organization_covers_is_told_and_its_people_are_not(
    shop: Shop,
) -> None:
    owner, org_id, general = await _organization_with_a_plan(shop)
    buyer, colleague = [
        await _buyer_whose_plan_waits(shop),
        await _team_owner(shop),
    ]
    for person in (buyer, colleague):
        await _joins(person, org_id, general)

    told = await _default(shop, buyer)

    assert told["covering_org_id"] == org_id
    assert (told["team_plan_ready"], told["team_plan_waiting"]) == (True, False)
    # Both may create one too, and neither has a plan waiting.
    for person in (owner, colleague):
        other = await _default(shop, person)
        assert other["can_create_organization"] is True
        assert other["covering_org_id"] == org_id
        assert (other["team_plan_ready"], other["team_plan_waiting"]) == (False, False)


async def test_its_terms_are_told_to_the_person_it_is_for_and_nothing_of_staffs(
    shop: Shop,
) -> None:
    last_day = (datetime.now(UTC) + timedelta(days=90)).replace(microsecond=0)
    buyer = await _buyer_whose_plan_waits(
        shop, ends_at=last_day.isoformat(), note="Knows our founder."
    )
    runs_on = await _buyer_whose_plan_waits(shop, credits=None, credit_reference=None)
    nobodys = await _team_owner(shop)

    answer = await shop.send(buyer, "GET", "/api/orgs/default")

    terms = answer.json()["team_plan_terms"]
    assert terms.pop("version")
    assert datetime.fromisoformat(terms.pop("ends_at")) == last_day
    assert terms == {"tier": "BUSINESS", "seats": 3, "credits": 5000}
    assert "founder" not in answer.text
    assert f"INV-{buyer}" not in answer.text
    others = (await _default(shop, runs_on))["team_plan_terms"]
    assert others.pop("version")
    assert others == {
        "tier": "BUSINESS",
        "seats": 3,
        "ends_at": None,
        "credits": 0,
    }
    assert (await _default(shop, nobodys))["team_plan_terms"] is None


async def test_it_is_over_once_the_organization_is_created(shop: Shop) -> None:
    buyer = await _buyer_whose_plan_waits(shop)

    assert (await shop.create_org(buyer)).status_code == 200

    told = await _default(shop, buyer)
    assert (told["team_plan_ready"], told["team_plan_waiting"]) == (False, False)
    assert told["team_plan_terms"] is None


async def test_an_account_that_may_not_create_is_told_nothing_and_costs_no_read(
    shop: Shop, monkeypatch: pytest.MonkeyPatch
) -> None:
    buyer = await _buyer_whose_plan_waits(shop)
    await shop.switch_access(buyer, on=False)
    read = AsyncMock(side_effect=AssertionError("read for someone who can't create"))
    monkeypatch.setattr(org_routes, "setup_awaiting_creation", read)

    told = await _default(shop, buyer)

    assert told["can_create_organization"] is False
    assert (told["team_plan_ready"], told["team_plan_waiting"]) == (False, False)
    read.assert_not_awaited()


async def test_what_cannot_be_read_is_not_said_to_be_gone(
    shop: Shop, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The paywall question failing says nothing against the plan. The plan
    itself unread, someone an organization covers still meets no paywall."""
    _, org_id, general = await _organization_with_a_plan(shop)
    buyer, covered = [await _buyer_whose_plan_waits(shop) for _ in range(2)]
    await _joins(covered, org_id, general)
    away = AsyncMock(side_effect=OSError("database away"))

    with monkeypatch.context() as broken:
        broken.setattr(org_routes, "is_user_paywalled", away)
        told = await _default(shop, buyer)
        assert (told["team_plan_ready"], told["team_plan_waiting"]) == (True, None)
    monkeypatch.setattr(org_routes, "setup_awaiting_creation", away)
    told = await _default(shop, covered)
    assert (told["team_plan_ready"], told["team_plan_waiting"]) == (None, False)


@pytest.mark.parametrize("is_covered", [False, True])
async def test_with_no_plan_waiting_a_page_load_costs_one_read_more(
    shop: Shop,
    round_trips: CountRoundTrips,
    monkeypatch: pytest.MonkeyPatch,
    is_covered: bool,
) -> None:
    """Of the one row by an indexed column, whether or not somebody else's plan
    covers them."""
    person = await _team_owner(shop)
    if is_covered:
        _, org_id, general = await _organization_with_a_plan(shop)
        await _joins(person, org_id, general)
    await _default(shop, person)

    with round_trips() as asked:
        told = await _default(shop, person)
    monkeypatch.setattr(
        org_routes, "setup_awaiting_creation", AsyncMock(return_value=None)
    )
    with round_trips() as not_asked:
        await _default(shop, person)

    assert told["team_plan_ready"] is False
    assert asked.total == not_asked.total + 1, str(asked)
    indexed = await prisma.query_raw(
        "SELECT 1 AS found FROM pg_indexes WHERE schemaname = current_schema() "
        "AND tablename = 'OrgCustomerSetup' AND indexdef LIKE '%(\"claimedByUserId\")%'"
    )
    assert len(indexed) == 1


async def _default(shop: Shop, person: str) -> dict[str, Any]:
    answer = await shop.send(person, "GET", "/api/orgs/default")
    assert answer.status_code == 200, answer.text
    return answer.json()


async def _buyer_whose_plan_waits(shop: Shop, **terms: Any) -> str:
    """Staff set a plan up for them and left the organization's name to them."""
    buyer = shop.buyer()
    await shop.saved(buyer, **terms)
    await shop.sign_in(buyer)
    return buyer


async def _organization_with_a_plan(shop: Shop) -> tuple[str, str, str]:
    """Its owner, its id and its default team."""
    owner = await _buyer_whose_plan_waits(shop)
    org_id = (await shop.create_org(owner)).json()["id"]
    team = await prisma.team.find_first_or_raise(
        where={"orgId": org_id, "isDefault": True}
    )
    return owner, org_id, team.id


async def _joins(person: str, org_id: str, team_id: str) -> None:
    await prisma.orgmember.create(data={"orgId": org_id, "userId": person})
    await prisma.teammember.create(data={"teamId": team_id, "userId": person})
