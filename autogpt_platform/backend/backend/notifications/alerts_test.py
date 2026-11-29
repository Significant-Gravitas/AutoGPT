"""The rules that keep the Alert channel worth reading.

Debounce and coalesce, never twice in 24 hours, two per day, and cancel
anything that solved itself — with everything that can't be sent folded into
the Briefing rather than dropped.
"""

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from prisma.enums import AlertCause, AlertConditionStatus

from backend.data.alerts import ALERT_DEDUPE_WINDOW, AlertConditionDTO
from backend.notifications.alert_causes import (
    AuthExpiredCause,
    LowBalanceCause,
    ZeroBalanceCause,
)
from backend.notifications.alerts import (
    ALERT_DEBOUNCE,
    MAX_ALERT_EMAILS_PER_DAY,
    build_alert_email,
    raise_alert,
    resolve_alert,
    still_current,
)
from backend.notifications.conftest import make_db_client

USER = "user-1"


def _condition(cause: AlertCause, payload) -> AlertConditionDTO:
    return AlertConditionDTO(
        id=f"c-{cause.value}",
        user_id=USER,
        cause=cause,
        cause_key=f"{cause.value.lower()}:x",
        data=payload.model_dump(mode="json"),
        status=AlertConditionStatus.PENDING,
        created_at=datetime.now(tz=timezone.utc) - ALERT_DEBOUNCE,
        sent_at=None,
        briefed_at=None,
    )


AUTH = AuthExpiredCause(
    cta_path="/integrations/gmail/reconnect",
    agent="Invoice Chaser",
    provider="Gmail",
    expired_at_label="9:14",
    runs_skipped=2,
    next_try_label="16:00",
)
ZERO = ZeroBalanceCause(
    cta_path="/settings/billing", agent="Price Watch", shortfall_display="4.00"
)
LOW = LowBalanceCause(
    cta_path="/settings/billing",
    days_left=3,
    daily_rate_display="2.00 credits",
    balance_display="6.00 credits",
    runs_out_label="9 Aug",
    scheduled_agents=4,
)


def _skipped(generation: str) -> AlertConditionDTO:
    return AlertConditionDTO(
        id=f"c-{generation}",
        user_id=USER,
        cause=AlertCause.SCHEDULE_SKIPPED,
        cause_key=f"schedule_skipped:sched-1:{generation}",
        data={},
        status=AlertConditionStatus.PENDING,
        created_at=datetime.now(tz=timezone.utc) - ALERT_DEBOUNCE,
        sent_at=None,
        briefed_at=None,
    )


@pytest.mark.asyncio
async def test_a_skipped_runs_alert_its_schedule_no_longer_names_is_resolved():
    """Asked of the scheduler right before the send: only the generation the
    schedule's notice names, raising or told, still tells the owner
    something true. No other cause is asked about."""
    scheduler = SimpleNamespace(
        skip_alert_is_current=AsyncMock(
            side_effect=lambda **asked: asked["generation"] == "now"
        )
    )
    client = make_db_client()
    auth, current, stale = (
        _condition(AlertCause.AUTH_EXPIRED, AUTH),
        _skipped("now"),
        _skipped("before"),
    )
    with patch("backend.notifications.alerts._db", return_value=client), patch(
        "backend.notifications.alerts.get_scheduler_client", return_value=scheduler
    ):
        kept = await still_current([auth, current, stale])

    assert kept == [auth, current]
    client.resolve_alert_condition.assert_awaited_once_with(USER, stale.cause_key)
    assert [
        call.kwargs for call in scheduler.skip_alert_is_current.await_args_list
    ] == [
        {"schedule_id": "sched-1", "user_id": USER, "generation": "now"},
        {"schedule_id": "sched-1", "user_id": USER, "generation": "before"},
    ]


@pytest.mark.asyncio
async def test_a_skipped_runs_alert_the_scheduler_cannot_answer_for_waits():
    """Neither sent nor resolved: the next pass asks again."""
    scheduler = SimpleNamespace(
        skip_alert_is_current=AsyncMock(side_effect=ConnectionError("scheduler out"))
    )
    client = make_db_client(
        get_pending_alert_conditions=AsyncMock(return_value=[_skipped("now")])
    )
    with patch("backend.notifications.alerts._db", return_value=client), patch(
        "backend.notifications.alerts.get_scheduler_client", return_value=scheduler
    ):
        built = await build_alert_email(USER, alerts_enabled=True)

    assert built is None
    client.resolve_alert_condition.assert_not_awaited()
    client.mark_alert_conditions_deferred.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_skipped_runs_alert_the_scheduler_is_slow_to_answer_for_waits():
    """A scheduler that doesn't answer in time holds the alert for the next
    pass, not the pass for the RPC client's own five minutes."""

    async def never_answers(**_asked) -> bool:
        await asyncio.Event().wait()
        return True

    scheduler = SimpleNamespace(skip_alert_is_current=never_answers)
    client = make_db_client()
    with patch("backend.notifications.alerts._db", return_value=client), patch(
        "backend.notifications.alerts.get_scheduler_client", return_value=scheduler
    ), patch("backend.notifications.alerts.CURRENT_CHECK_TIMEOUT_SECONDS", 0.05):
        # Far above the engine's limit, so only an unbounded check reaches it.
        async with asyncio.timeout(10):
            kept = await still_current([_skipped("now")])

    assert kept == []
    client.resolve_alert_condition.assert_not_awaited()


@pytest.mark.asyncio
async def test_pending_alerts_coalesce_into_one_email():
    pending = [
        _condition(AlertCause.LOW_BALANCE, LOW),
        _condition(AlertCause.ZERO_BALANCE, ZERO),
    ]
    client = make_db_client(
        get_pending_alert_conditions=AsyncMock(return_value=pending)
    )
    with patch("backend.notifications.alerts._db", return_value=client):
        built = await build_alert_email(USER, alerts_enabled=True)

    assert built is not None
    # Severity decides which condition leads: being out of credits outranks a
    # forecast of running low.
    assert built.data.primary.headline == ZERO.headline
    assert [item.agent for item in built.data.also] == ["Your balance"]
    assert built.data.also_label == "Also waiting"
    assert sorted(built.condition_ids) == sorted(c.id for c in pending)


@pytest.mark.asyncio
async def test_the_cta_verb_is_the_fix_not_view_dashboard():
    client = make_db_client(
        get_pending_alert_conditions=AsyncMock(
            return_value=[_condition(AlertCause.AUTH_EXPIRED, AUTH)]
        )
    )
    with patch("backend.notifications.alerts._db", return_value=client):
        built = await build_alert_email(USER, alerts_enabled=True)

    assert built is not None
    assert built.data.primary.cta_label == "Reconnect Gmail"
    assert built.data.primary.preheader == AUTH.preheader
    assert "2 scheduled runs have been skipped" in built.data.primary.body
    assert (
        built.data.primary.subject == "Invoice Chaser is stuck: Gmail needs a reconnect"
    )


@pytest.mark.asyncio
async def test_overflow_past_the_daily_cap_folds_into_the_briefing():
    pending = [_condition(AlertCause.AUTH_EXPIRED, AUTH)]
    client = make_db_client(
        get_pending_alert_conditions=AsyncMock(return_value=pending),
        count_alerts_sent_since=AsyncMock(return_value=MAX_ALERT_EMAILS_PER_DAY),
    )
    mark_deferred = client.mark_alert_conditions_deferred
    mark_sent = client.mark_alert_conditions_sent
    with patch("backend.notifications.alerts._db", return_value=client):
        built = await build_alert_email(USER, alerts_enabled=True)

    assert built is None
    mark_deferred.assert_awaited_once_with([pending[0].id])
    # Nothing is marked sent, so the 24h dedupe window never opens on an email
    # that was never sent.
    mark_sent.assert_not_awaited()


@pytest.mark.asyncio
async def test_alerts_switched_off_still_reach_the_briefing():
    pending = [_condition(AlertCause.AUTH_EXPIRED, AUTH)]
    client = make_db_client(
        get_pending_alert_conditions=AsyncMock(return_value=pending)
    )
    mark_deferred = client.mark_alert_conditions_deferred
    with patch("backend.notifications.alerts._db", return_value=client):
        built = await build_alert_email(USER, alerts_enabled=False)

    assert built is None
    mark_deferred.assert_awaited_once_with([pending[0].id])


@pytest.mark.asyncio
async def test_nothing_pending_sends_nothing():
    with patch("backend.notifications.alerts._db", return_value=make_db_client()):
        assert await build_alert_email(USER, alerts_enabled=True) is None


@pytest.mark.asyncio
async def test_raising_a_condition_carries_its_cause_and_payload():
    client = make_db_client()
    with patch("backend.notifications.alerts._db", return_value=client):
        await raise_alert(USER, "auth_expired:gmail:g1", AUTH)

    kwargs = client.raise_alert_condition.await_args.kwargs
    assert kwargs["cause"] is AlertCause.AUTH_EXPIRED
    assert kwargs["cause_key"] == "auth_expired:gmail:g1"
    assert kwargs["data"]["provider"] == "Gmail"


@pytest.mark.asyncio
async def test_a_condition_that_clears_cancels_the_send():
    client = make_db_client()
    with patch("backend.notifications.alerts._db", return_value=client):
        await resolve_alert(USER, "auth_expired:gmail:g1")

    client.resolve_alert_condition.assert_awaited_once_with(
        USER, "auth_expired:gmail:g1"
    )


def test_the_debounce_and_dedupe_windows_match_the_design():
    assert ALERT_DEBOUNCE == timedelta(minutes=10)
    assert ALERT_DEDUPE_WINDOW == timedelta(hours=24)
    assert MAX_ALERT_EMAILS_PER_DAY == 2


def test_alert_copy_names_workflows_and_uses_plain_punctuation():
    assert AUTH.subject_line == "Invoice Chaser is stuck: Gmail needs a reconnect"
    assert "4 scheduled workflows would stop" in LOW.body
    for cause in (AUTH, LOW, ZERO):
        assert "—" not in cause.subject_line
        assert "—" not in cause.body
        assert "–" not in cause.body


def test_alert_copy_preserves_customer_workflow_names():
    cause = AUTH.model_copy(update={"agent": "Invoices — EU"})
    assert cause.subject_line == "Invoices — EU is stuck: Gmail needs a reconnect"
    assert "Invoices — EU" in cause.body
