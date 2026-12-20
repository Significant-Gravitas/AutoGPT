"""Date rules in the owner's zone against a real Postgres: a date is the owner's
day, mornings a pass missed are caught up, and a rule that was off replays nothing."""

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, patch

import pytest
from prisma.models import CollectionRule, User

from . import rule_dispatch, rule_store
from .date_rules_db_test import (
    _add,
    _invoices,
    _rule,
    collections_on,
    invoices,
    user_id,
    workflow,
)
from .rule_model import RuleUpdate, RuleWorkflow

# The organization every collection and page here is made in.
ORG = "org-pages-test"

pytestmark = pytest.mark.asyncio(loop_scope="session")

__all__ = ["collections_on", "invoices", "user_id", "workflow"]

# 07:30 on 14 Dec in Los Angeles, then 08:00 on 15 Dec in Tokyo the same evening.
LA_MORNING = datetime(2026, 12, 14, 15, 30, tzinfo=UTC)
TOKYO_MORNING = datetime(2026, 12, 14, 23, 0, tzinfo=UTC)


async def test_a_time_is_on_the_owners_day_for_a_date_rule(
    user_id: str, invoices: str, workflow: RuleWorkflow
):
    await _zone(user_id, "America/New_York")
    # 21:00 on 14 Dec in New York.
    await _add(user_id, "INV-1", "2026-12-15T02:00:00Z")
    await _rule(user_id, workflow, days=0)

    assert await _invoices(datetime(2026, 12, 14, 12, 30, tzinfo=UTC), user_id) == [
        "INV-1"
    ]


async def test_mornings_a_pass_missed_are_caught_up_two_days_back(
    user_id: str, invoices: str, workflow: RuleWorkflow
):
    for day in (24, 25, 26, 27, 28):
        await _add(user_id, f"INV-{day}", f"2026-11-{day}")
    await _rule(user_id, workflow, days=0)
    assert await _invoices(datetime(2026, 11, 24, 8, tzinfo=UTC), user_id) == ["INV-24"]

    # No pass ran on the 25th to the 27th; the 25th is past the catch-up.
    assert await _invoices(datetime(2026, 11, 28, 8, tzinfo=UTC), user_id) == [
        "INV-26",
        "INV-27",
        "INV-28",
    ]
    assert await _invoices(datetime(2026, 11, 28, 9, tzinfo=UTC), user_id) == []


async def test_moving_east_across_a_date_skips_none(
    user_id: str, invoices: str, workflow: RuleWorkflow
):
    await _zone(user_id, "America/Los_Angeles")
    await _add(user_id, "INV-14", "2026-12-14")
    await _add(user_id, "INV-15", "2026-12-15")
    await _rule(user_id, workflow, days=0)
    assert await _invoices(LA_MORNING, user_id) == ["INV-14"]

    await _zone(user_id, "Asia/Tokyo")

    assert await _invoices(TOKYO_MORNING, user_id) == ["INV-15"]


async def test_moving_west_across_a_date_runs_none_twice_nor_pauses(
    user_id: str, invoices: str, workflow: RuleWorkflow
):
    await _zone(user_id, "Asia/Tokyo")
    await _add(user_id, "INV-15", "2026-12-15")
    await _rule(user_id, workflow, days=0)
    await CollectionRule.prisma().update_many(
        where={"userId": user_id}, data={"dailyCap": 1}
    )
    assert await _invoices(TOKYO_MORNING, user_id) == ["INV-15"]

    await _zone(user_id, "America/Los_Angeles")

    # 07:30 on 15 Dec in Los Angeles: the 15th is looked at again.
    assert await _invoices(LA_MORNING + timedelta(days=1), user_id) == []
    (rule,) = await rule_store.list_rules(user_id, "Invoices", organization_id=ORG)
    assert rule.paused_reason is None


@pytest.mark.parametrize("off", ["collections flag", "switch"])
async def test_a_rule_that_was_off_replays_nothing_once_it_is_back(
    user_id: str, invoices: str, workflow: RuleWorkflow, off: str
):
    await _add(user_id, "INV-27", "2026-11-27")
    await _add(user_id, "INV-28", "2026-11-28")
    created = await _rule(user_id, workflow, days=0)
    assert await _invoices(datetime(2026, 11, 26, 8, tzinfo=UTC), user_id) == []
    on_the_27th = datetime(2026, 11, 27, 8, tzinfo=UTC)

    if off == "switch":
        await rule_store.update_rule(
            user_id,
            "Invoices",
            created.id,
            RuleUpdate(enabled=False),
            organization_id=ORG,
        )
        assert await _invoices(on_the_27th, user_id) == []
        await rule_store.update_rule(
            user_id,
            "Invoices",
            created.id,
            RuleUpdate(enabled=True),
            organization_id=ORG,
        )
    else:
        with patch.object(
            rule_dispatch,
            "evaluate_feature_flag",
            AsyncMock(return_value=(False, True)),
        ):
            assert await _invoices(on_the_27th, user_id) == []

    assert await _invoices(datetime(2026, 11, 28, 8, tzinfo=UTC), user_id) == ["INV-28"]


async def test_a_morning_the_flag_gave_no_answer_runs_once_it_answers(
    user_id: str, invoices: str, workflow: RuleWorkflow
):
    await _add(user_id, "INV-28", "2026-11-28")
    await _rule(user_id, workflow, days=0)
    assert await _invoices(datetime(2026, 11, 27, 8, tzinfo=UTC), user_id) == []
    checked = await _checked_at(user_id)
    on_the_28th = datetime(2026, 11, 28, 8, tzinfo=UTC)

    no_answer = AsyncMock(return_value=(False, False))
    with patch.object(rule_dispatch, "evaluate_feature_flag", no_answer):
        assert await _invoices(on_the_28th, user_id) == []
    assert await _checked_at(user_id) == checked

    assert await _invoices(on_the_28th + timedelta(hours=1), user_id) == ["INV-28"]


async def test_a_morning_past_the_catch_up_with_no_flag_answer_is_logged_once(
    user_id: str,
    invoices: str,
    workflow: RuleWorkflow,
    caplog: pytest.LogCaptureFixture,
):
    for day in (27, 28, 30):
        await _add(user_id, f"INV-{day}", f"2026-11-{day}")
    created = await _rule(user_id, workflow, days=0)
    assert await _invoices(datetime(2026, 11, 26, 8, tzinfo=UTC), user_id) == []

    no_answer = AsyncMock(return_value=(False, False))
    passes = [datetime(2026, 11, day, 8, tzinfo=UTC) for day in (27, 28, 29, 30)]
    with patch.object(rule_dispatch, "evaluate_feature_flag", no_answer):
        # A second pass on the 30th finds nothing new to give up.
        for at in [*passes, passes[-1] + timedelta(minutes=30)]:
            assert await _invoices(at, user_id) == []

    # By the 30th the 27th is past the two days caught up: it never runs.
    assert await _invoices(datetime(2026, 11, 30, 9, tzinfo=UTC), user_id) == [
        "INV-28",
        "INV-30",
    ]
    (dropped,) = [
        r
        for r in caplog.records
        if r.levelname == "ERROR" and r.__dict__.get("rule_id") == created.id
    ]
    logged = {k: dropped.__dict__.get(k) for k in ("user_id", "date")}
    assert logged == {"user_id": user_id, "date": "2026-11-27"}
    told = dropped.getMessage() + repr(logged)
    assert not any(name in told for name in ("INV-", "Invoices", "due"))


async def test_two_passes_holding_the_same_stale_rule_log_its_given_up_mornings_once(
    user_id: str,
    invoices: str,
    workflow: RuleWorkflow,
    caplog: pytest.LogCaptureFixture,
):
    created = await _rule(user_id, workflow, days=0)
    assert await _invoices(datetime(2026, 11, 26, 8, tzinfo=UTC), user_id) == []
    stale = await CollectionRule.prisma().find_unique(
        where={"id": created.id}, include={"User": True}
    )
    assert stale is not None
    on_the_30th = datetime(2026, 11, 30, 8, tzinfo=UTC)

    await rule_dispatch._give_up_past_catch_up(stale, on_the_30th)
    await rule_dispatch._give_up_past_catch_up(stale, on_the_30th)

    logged = [
        r
        for r in caplog.records
        if r.levelname == "ERROR" and r.__dict__.get("rule_id") == created.id
    ]
    assert len(logged) == 1


async def _checked_at(user_id: str) -> datetime | None:
    rule = await CollectionRule.prisma().find_first(where={"userId": user_id})
    assert rule is not None
    return rule.datesCheckedAt


async def _zone(user_id: str, zone: str) -> None:
    await User.prisma().update(where={"id": user_id}, data={"timezone": zone})
