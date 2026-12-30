"""The rules that keep the Alert channel worth reading.

Debounce and coalesce, never twice in 24 hours, two per day, and cancel
anything that solved itself — with everything that can't be sent folded into
the Briefing rather than dropped.
"""

import asyncio
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from prisma.enums import AlertCause, AlertConditionStatus

from backend.data.alerts import ALERT_DEDUPE_WINDOW, AlertConditionDTO
from backend.data.notifications import NotificationScope
from backend.notifications.alert_causes import (
    AuthExpiredCause,
    LowBalanceCause,
    ScheduleSkippedCause,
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


def _skipped(generation: str, schedule_id: str = "sched-1") -> AlertConditionDTO:
    return AlertConditionDTO(
        id=f"c-{schedule_id}-{generation}",
        user_id=USER,
        cause=AlertCause.SCHEDULE_SKIPPED,
        cause_key=f"schedule_skipped:{schedule_id}:{generation}",
        data=ScheduleSkippedCause(
            cta_path=f"/library/agents/lib-1?activeTab=scheduled&activeItem={schedule_id}",
            agent="Daily digest",
            problem="key_removed",
            schedule="Morning run",
        ).model_dump(mode="json"),
        status=AlertConditionStatus.PENDING,
        created_at=datetime.now(tz=timezone.utc) - ALERT_DEBOUNCE,
        sent_at=None,
        briefed_at=None,
    )


def _scheduler_naming(*current: str) -> SimpleNamespace:
    """The scheduler, answering for each alert whether its generation is
    among *current*."""
    return SimpleNamespace(
        skipped_runs_alerts_current=AsyncMock(
            side_effect=lambda user_id, alerts: [
                a.generation in current for a in alerts
            ]
        )
    )


@contextmanager
def _engine(client, scheduler):
    """The engine, on this database client and this scheduler."""
    with patch("backend.notifications.alerts._db", return_value=client), patch(
        "backend.notifications.alerts.get_scheduler_client", return_value=scheduler
    ):
        yield


@pytest.mark.asyncio
async def test_a_send_asks_the_scheduler_once_for_its_skipped_runs_alerts():
    """All of them in one call, each for itself, in order: only the ones the
    scheduler calls current are kept, the rest resolved. No other cause is
    asked about."""
    scheduler = _scheduler_naming("now", "also-now")
    client = make_db_client()
    auth, current, stale, other = (
        _condition(AlertCause.AUTH_EXPIRED, AUTH),
        _skipped("now"),
        _skipped("before"),
        _skipped("also-now", schedule_id="sched-2"),
    )
    with _engine(client, scheduler):
        kept = await still_current([current, auth, stale, other])

    assert kept == [current, auth, other]
    client.resolve_alert_condition.assert_awaited_once_with(USER, stale.cause_key)
    [asked] = scheduler.skipped_runs_alerts_current.await_args_list
    assert asked.kwargs["user_id"] == USER
    assert [
        (a.schedule_id, a.generation, a.raised_at) for a in asked.kwargs["alerts"]
    ] == [
        ("sched-1", "now", current.created_at),
        ("sched-1", "before", stale.created_at),
        ("sched-2", "also-now", other.created_at),
    ]


@pytest.mark.asyncio
async def test_skipped_runs_alerts_the_scheduler_cannot_answer_for_wait():
    """Neither sent nor resolved: the next pass asks again."""
    scheduler = SimpleNamespace(
        skipped_runs_alerts_current=AsyncMock(
            side_effect=ConnectionError("scheduler out")
        )
    )
    client = make_db_client(
        get_pending_alert_conditions=AsyncMock(return_value=[_skipped("now")])
    )
    with _engine(client, scheduler):
        built = await build_alert_email(USER, alerts_enabled=True)

    assert built is None
    client.resolve_alert_condition.assert_not_awaited()
    client.mark_alert_conditions_deferred.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_send_waits_on_the_scheduler_once_for_all_its_skipped_runs_alerts():
    """One limit for the send, not one for each alert: a scheduler that
    doesn't answer holds them all for the next pass, and keeps the rest."""
    calls = 0

    async def never_answers(user_id: str, alerts: list) -> list[bool]:
        nonlocal calls
        calls += 1
        await asyncio.Event().wait()
        return [True] * len(alerts)

    scheduler = SimpleNamespace(skipped_runs_alerts_current=never_answers)
    client = make_db_client()
    auth = _condition(AlertCause.AUTH_EXPIRED, AUTH)
    skipped = [_skipped(f"g{i}", schedule_id=f"s{i}") for i in range(6)]
    with _engine(client, scheduler), patch(
        "backend.notifications.alerts.CURRENT_CHECK_TIMEOUT_SECONDS", 0.05
    ):
        # Far above the engine's limit, so only an unbounded wait reaches it.
        async with asyncio.timeout(10):
            kept = await still_current([*skipped, auth])

    assert kept == [auth]
    assert calls == 1
    client.resolve_alert_condition.assert_not_awaited()


@pytest.mark.asyncio
async def test_an_out_of_date_alert_whose_resolve_fails_is_left_out_all_the_same():
    """The send goes on with the rest; the row stays for a later pass to
    find out of date and resolve."""
    scheduler = _scheduler_naming("now")
    client = make_db_client(
        resolve_alert_condition=AsyncMock(side_effect=ConnectionError("db out"))
    )
    auth, current, stale = (
        _condition(AlertCause.AUTH_EXPIRED, AUTH),
        _skipped("now"),
        _skipped("before"),
    )
    with _engine(client, scheduler):
        kept = await still_current([stale, auth, current])

    assert kept == [auth, current]
    client.resolve_alert_condition.assert_awaited_once_with(USER, stale.cause_key)


@pytest.mark.asyncio
async def test_an_email_checks_its_skipped_runs_alerts_after_its_other_lookups():
    """Right before it is built, so a schedule edited, started or deleted
    while the daily cap was read isn't in it."""
    order: list[str] = []
    scheduler = SimpleNamespace(
        skipped_runs_alerts_current=AsyncMock(
            side_effect=lambda user_id, alerts: order.append("asked") or [True]
        )
    )
    client = make_db_client(
        get_pending_alert_conditions=AsyncMock(return_value=[_skipped("now")]),
        count_alerts_sent_since=AsyncMock(
            side_effect=lambda *_: order.append("counted") or 0
        ),
    )
    with _engine(client, scheduler):
        await build_alert_email(USER, alerts_enabled=True)

    assert order == ["counted", "asked"]


@pytest.mark.parametrize("held", ["switched off", "over the cap"])
@pytest.mark.asyncio
async def test_alerts_an_email_holds_back_are_checked_when_the_briefing_carries_them(
    held,
):
    """Deferred into the Briefing as they are; the Briefing checks them."""
    scheduler = _scheduler_naming()
    client = make_db_client(
        get_pending_alert_conditions=AsyncMock(return_value=[_skipped("now")]),
        count_alerts_sent_since=AsyncMock(return_value=MAX_ALERT_EMAILS_PER_DAY),
    )
    with _engine(client, scheduler):
        built = await build_alert_email(USER, alerts_enabled=held != "switched off")

    assert built is None
    client.mark_alert_conditions_deferred.assert_awaited_once()
    scheduler.skipped_runs_alerts_current.assert_not_awaited()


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
    finalize = client.finalize_alert_delivery
    with patch("backend.notifications.alerts._db", return_value=client):
        built = await build_alert_email(USER, alerts_enabled=True)

    assert built is None
    mark_deferred.assert_awaited_once_with([pending[0].id])
    # Nothing is marked sent, so the 24h dedupe window never opens on an email
    # that was never sent.
    finalize.assert_not_awaited()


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
async def test_an_alert_whose_approvals_a_task_holds_or_may_hold_is_not_emailed():
    """Otto's task email tells the person about those; what is left after
    each chat's review alert is re-derived, read again, is what is told."""
    pending = [_condition(AlertCause.AUTH_EXPIRED, AUTH)]
    client = make_db_client(
        get_pending_alert_conditions=AsyncMock(side_effect=[pending, []])
    )

    async def rederived(user_id, conditions, read_again, *, matured_before):
        return await read_again()

    asked_at = datetime.now(tz=timezone.utc)
    with patch("backend.notifications.alerts._db", return_value=client), patch(
        "backend.notifications.alerts.without_task_held_reviews",
        AsyncMock(side_effect=rederived),
    ) as rederive:
        assert await build_alert_email(USER, alerts_enabled=True) is None

    [(args, kwargs)] = rederive.await_args_list
    assert args[:2] == (USER, pending)
    # What is left after a held chat alert still sits out its own debounce.
    assert asked_at - ALERT_DEBOUNCE <= kwargs["matured_before"]
    assert kwargs["matured_before"] <= datetime.now(tz=timezone.utc) - ALERT_DEBOUNCE
    assert client.get_pending_alert_conditions.await_count == 2
    client.mark_alert_conditions_deferred.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_conditions_read_again_are_those_of_the_email_s_own_scopes():
    """After the chat alerts are re-derived, the email is built from the
    scopes the person may still be told about, never from every scope."""
    scopes = [NotificationScope(organization_id="org-1", team_id="team-1")]
    pending = [_condition(AlertCause.AUTH_EXPIRED, AUTH)]
    client = make_db_client(
        get_pending_alert_conditions=AsyncMock(side_effect=[pending, []])
    )

    async def rederived(user_id, conditions, read_again, *, matured_before):
        return await read_again()

    with patch("backend.notifications.alerts._db", return_value=client), patch(
        "backend.notifications.alerts.without_task_held_reviews",
        AsyncMock(side_effect=rederived),
    ):
        await build_alert_email(USER, alerts_enabled=True, authorization_scopes=scopes)

    assert [
        call.args for call in client.get_pending_alert_conditions.await_args_list
    ] == [
        (USER, scopes),
        (USER, scopes),
    ]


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
