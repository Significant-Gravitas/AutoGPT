"""An alert or a briefing finalizes only the conditions still at the
revision it was built from, against Postgres, through the database manager's
own app and the client the notification service uses
(`backend.data.alerts.finalize_alert_delivery`, `finalize_briefing_delivery`):
a condition raised again while its email is being sent went out with older
content, so it stays to be reported again. One left as it was is finalized,
its revision having come through the call unchanged. An email whose
conditions were all raised again stamps none, so the daily alert cap is
claimed as each email goes, and the stamps still cap the alerts when that
claim can't be made. A claim the cap refuses takes none of it, and defers only
the conditions still pending: one resolved meanwhile stays resolved."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import date, datetime, timezone
from typing import Any
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
import pytest_asyncio
from prisma.enums import AlertCause, AlertConditionStatus, BriefingFrequency

from backend.api.request_path.conftest import Accounts
from backend.data import alerts as alerts_db
from backend.data.checked_writes_test_support import database_manager
from backend.data.db import prisma
from backend.data.db_manager import DatabaseManagerAsyncClient
from backend.data.notifications import NotificationScope
from backend.notifications import alerts, briefing, briefing_runner, dedupe
from backend.notifications.alert_causes import AwaitingReviewCause

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest_asyncio.fixture(loop_scope="session")
async def accounts() -> AsyncIterator[Accounts]:
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
    made = Accounts()
    try:
        yield made
    finally:
        try:
            await made.clean_up()
        finally:
            if connected_here:
                await prisma.disconnect()


async def _a_briefed_account(accounts: Accounts) -> str:
    """An account with alerts on and a daily briefing, in UTC."""
    user_id = (await accounts.personal()).user_id
    await prisma.user.update(
        where={"id": user_id},
        data={
            "briefingFrequency": BriefingFrequency.DAILY,
            "timezone": "UTC",
            "alertsEnabled": True,
        },
    )
    return user_id


async def _awaiting_review(user_id: str, count: int, graph: str = "graph-1") -> str:
    """The account's review-queue condition for *graph*, raised (again) with
    *count* outputs waiting, as `sync_awaiting_review` raises it."""
    cause = AwaitingReviewCause(
        cta_path="/library",
        agent="Workflow",
        count=count,
        since_label="1 Dec 2026, 09:00 UTC",
    )
    raised = await alerts_db.raise_alert_condition(
        user_id,
        AlertCause.AWAITING_REVIEW,
        f"awaiting_review:{graph}",
        cause.model_dump(mode="json"),
    )
    return raised.id


@asynccontextmanager
async def _the_notification_service(
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[DatabaseManagerAsyncClient]:
    """The briefing runner and both builders reading and finalizing through
    the database manager's own app, as the notification service does."""
    async with database_manager(monkeypatch) as (client, _):
        for module in (briefing_runner, briefing, alerts):
            monkeypatch.setattr(module, "_db", lambda: client)
        yield client


async def _sent_while(
    send: Any, raised_again: int | None, user_id: str, meanwhile: Any = None
) -> None:
    """Run *send* (a briefing or an alert flush, given its deliver) with its
    delivery paused; meanwhile, the condition is raised again with
    *raised_again* outputs waiting, unless None, and *meanwhile* runs, if any.
    Then the delivery lands.

    ``updatedAt`` is stored to the millisecond, so a raise again in the same
    millisecond as the row's last write would leave its revision as it was.
    It lands tens of milliseconds later at least: the database manager's app
    is built between them, and the email is built through it."""
    sending, finish = asyncio.Event(), asyncio.Event()

    async def deliver(_event: Any) -> bool:
        sending.set()
        await finish.wait()
        return True

    task = asyncio.create_task(send(deliver))
    try:
        async with asyncio.timeout(10):
            await sending.wait()
        if raised_again is not None:
            await _awaiting_review(user_id, raised_again)
        if meanwhile is not None:
            await meanwhile()
        finish.set()
        async with asyncio.timeout(10):
            await task
    finally:
        finish.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize(
    ("alerted", "raised_again"),
    [(False, 2), (True, 2), (False, None)],
    ids=["raised again", "alerted, then raised again", "as built"],
)
async def test_a_briefing_marks_briefed_only_a_condition_still_as_it_was_built(
    accounts: Accounts,
    monkeypatch: pytest.MonkeyPatch,
    alerted: bool,
    raised_again: int | None,
):
    """Raised again with a new count while its briefing is at the email
    provider: the condition stays unbriefed, and the next briefing reports it
    with the new count. One already alerted today is deferred when raised
    again, so no alert will tell of it: the next briefing is the only email
    that can. Left as it was: it is marked briefed."""
    user_id = await _a_briefed_account(accounts)
    condition = await _awaiting_review(user_id, 1)
    if alerted:
        await alerts_db.finalize_alert_delivery(
            user_id, [condition], [NotificationScope()], datetime.now(timezone.utc)
        )
    now = datetime.now(timezone.utc)

    async with _the_notification_service(monkeypatch) as client:
        await _sent_while(
            lambda deliver: briefing_runner._build_and_send_briefing(
                user_id, now, "briefing-1", deliver
            ),
            raised_again,
            user_id,
        )
        next_time = await client.get_briefing_alert_conditions(
            user_id, [NotificationScope()]
        )
    row = await prisma.alertcondition.find_unique_or_raise(where={"id": condition})

    if raised_again is None:
        assert {"briefed": row.briefedAt is not None, "next time": next_time} == {
            "briefed": True,
            "next time": [],
        }
    else:
        assert {
            "status": row.status,
            "briefed": row.briefedAt,
            "next time": [(c.id, c.data["count"]) for c in next_time],
        } == {
            "status": (
                AlertConditionStatus.DEFERRED
                if alerted
                else AlertConditionStatus.PENDING
            ),
            "briefed": None,
            "next time": [(condition, 2)],
        }


@pytest.mark.parametrize("raised_again", [2, None], ids=["raised again", "as built"])
async def test_an_alert_marks_sent_only_a_condition_still_as_it_was_built(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch, raised_again: int | None
):
    """Raised again while its alert is at the email provider: the condition
    stays pending, to be alerted with the new count. Left as it was: it is
    marked sent."""
    user_id = await _a_briefed_account(accounts)
    condition = await _awaiting_review(user_id, 1)

    async with _the_notification_service(monkeypatch):
        await _sent_while(
            lambda deliver: briefing_runner._flush_user_alerts(
                user_id, "alerts-1", deliver
            ),
            raised_again,
            user_id,
        )
    row = await prisma.alertcondition.find_unique_or_raise(where={"id": condition})

    if raised_again is None:
        assert row.status == AlertConditionStatus.SENT
    else:
        assert {"status": row.status, "count": row.data["count"]} == {
            "status": AlertConditionStatus.PENDING,
            "count": 2,
        }


@pytest.mark.parametrize("email", ["alert", "briefing"])
async def test_new_words_while_its_email_goes_out_send_no_second_one(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch, email: str
):
    """What a condition says is changed in place, such as where it links to, while its
    email is at the provider: it went out all the same, and isn't sent again."""
    user_id = await _a_briefed_account(accounts)
    condition = await _awaiting_review(user_id, 1)
    now = datetime.now(timezone.utc)
    sent: list[str] = []

    def send(deliver: Any) -> Any:
        async def counted(event: Any) -> bool:
            sent.append(email)
            return await deliver(event)

        if email == "alert":
            return briefing_runner._flush_user_alerts(user_id, "alerts-1", counted)
        return briefing_runner._build_and_send_briefing(
            user_id, now, "briefing-1", counted
        )

    async with _the_notification_service(monkeypatch) as client:
        await _sent_while(
            send,
            None,
            user_id,
            meanwhile=lambda: client.update_alert_data(
                user_id, "awaiting_review:graph-1", {"cta_path": "/elsewhere"}
            ),
        )
        waiting = (
            await client.get_pending_alert_conditions(user_id, [NotificationScope()])
            if email == "alert"
            else await client.get_briefing_alert_conditions(
                user_id, [NotificationScope()]
            )
        )
    row = await prisma.alertcondition.find_unique_or_raise(where={"id": condition})

    assert (sent, waiting) == ([email], [])
    assert row.data == {"cta_path": "/elsewhere"}


@pytest.mark.parametrize(
    "status, says",
    [
        (AlertConditionStatus.PENDING, "new"),
        (AlertConditionStatus.SENT, "new"),
        (AlertConditionStatus.DEFERRED, "new"),
        (AlertConditionStatus.RESOLVED, "old"),
    ],
)
async def test_new_words_change_nothing_else_and_only_a_live_condition(
    accounts: Accounts, status: AlertConditionStatus, says: str
):
    user_id = (await accounts.personal()).user_id
    for key in ("another", "this"):
        await alerts_db.raise_alert_condition(
            user_id, AlertCause.SCHEDULE_SKIPPED, key, {"cta_path": "old"}
        )
    of_theirs: Any = {"where": {"userId": user_id}, "order": {"causeKey": "asc"}}
    await prisma.alertcondition.update_many(
        where={"userId": user_id}, data={"status": status}
    )
    before = await prisma.alertcondition.find_many(**of_theirs)

    await alerts_db.update_alert_data(user_id, "this", {"cta_path": "new"})

    another, this = await prisma.alertcondition.find_many(**of_theirs)
    assert another == before[0]
    assert this == before[1].model_copy(update={"data": {"cta_path": says}})


@pytest.mark.parametrize("email", ["alert", "briefing"])
async def test_a_finalize_from_a_service_before_revisions_finalizes_as_before(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch, email: str
):
    """A notification service from before revisions sends none: the database
    manager finalizes its conditions as it did, comparing no revision, a
    live condition marked sent or briefed."""
    user_id = await _a_briefed_account(accounts)
    condition = await _awaiting_review(user_id, 1)
    now = datetime.now(timezone.utc)

    async with database_manager(monkeypatch) as (client, _):
        if email == "alert":
            await client.finalize_alert_delivery(
                user_id, [condition], [NotificationScope()], now
            )
        else:
            await client.finalize_briefing_delivery(
                user_id, [condition], [NotificationScope()], now, now
            )
    row = await prisma.alertcondition.find_unique_or_raise(where={"id": condition})

    if email == "alert":
        assert row.status == AlertConditionStatus.SENT
    else:
        assert row.briefedAt is not None


# Mid-day, well away from midnight, and fixed: the day the alert cap counts
# on can't turn over while a test makes its claims and stamps.
_CAP_DAY_STARTS = datetime(2026, 8, 3, 12, 0, tzinfo=timezone.utc)


@pytest.fixture
def cap_day(monkeypatch: pytest.MonkeyPatch) -> date:
    """The alert cap's day, pinned (`alerts._start_of_day`, which the stamps'
    count and `alert_cap_day` both read), so a test run across midnight UTC
    doesn't start a new day's cap partway through. Its stamps, made now,
    count as made since then; each test's account is new, so no other
    stamp counts."""
    monkeypatch.setattr(alerts, "_start_of_day", lambda: _CAP_DAY_STARTS)
    return _CAP_DAY_STARTS.date()


async def _flushed(user_id: str, flushes: int, during_send: Any = None) -> list[int]:
    """The account's alerts flushed *flushes* times, each a pass of its own;
    *during_send*, given the pass's number, runs while that pass's email is
    being sent. The passes whose email went."""
    sent: list[int] = []
    for n in range(flushes):

        async def deliver(_event: Any, n: int = n) -> bool:
            if during_send is not None:
                await during_send(n)
            sent.append(n)
            return True

        await briefing_runner._flush_user_alerts(user_id, f"alerts-{uuid4()}", deliver)
    return sent


@pytest.mark.usefixtures("cap_day")
async def test_an_alert_whose_conditions_are_raised_again_still_counts_toward_the_cap(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """The condition is raised again while each of its emails is sent, so
    none of them stamps it. The cap is still kept, claimed as each email
    goes: two go, and the third pass sends none and defers the condition into
    the briefing."""
    user_id = await _a_briefed_account(accounts)
    condition = await _awaiting_review(user_id, 1)

    async def raised_again(n: int) -> None:
        await _awaiting_review(user_id, n + 2)

    async with _the_notification_service(monkeypatch):
        sent = await _flushed(user_id, 3, raised_again)
    row = await prisma.alertcondition.find_unique_or_raise(where={"id": condition})

    assert {"sent": sent, "status": row.status, "sentAt": row.sentAt} == {
        "sent": [0, 1],
        "status": AlertConditionStatus.DEFERRED,
        "sentAt": None,
    }


@pytest.mark.usefixtures("cap_day")
async def test_with_the_alert_counter_out_of_reach_the_stamps_still_cap(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """The cap's counter fails open while Redis is out of reach; the
    conditions each email stamped still count it. A new condition each pass:
    two go, and the third is deferred into the briefing."""
    user_id = await _a_briefed_account(accounts)
    monkeypatch.setattr(
        dedupe,
        "get_redis_async",
        AsyncMock(side_effect=ConnectionError("Redis is out of reach")),
    )
    conditions: list[str] = []

    async def a_new_condition(n: int) -> None:
        conditions.append(await _awaiting_review(user_id, 1, graph=f"graph-{n + 1}"))

    async with _the_notification_service(monkeypatch):
        conditions.append(await _awaiting_review(user_id, 1, graph="graph-0"))
        sent = await _flushed(user_id, 3, a_new_condition)
    rows = {
        row.id: row.status
        for row in await prisma.alertcondition.find_many(
            where={"id": {"in": conditions}}
        )
    }

    assert {"sent": sent, "statuses": [rows[c] for c in conditions]} == {
        "sent": [0, 1],
        "statuses": [
            AlertConditionStatus.SENT,
            AlertConditionStatus.SENT,
            AlertConditionStatus.DEFERRED,
        ],
    }


async def test_a_condition_resolved_as_the_cap_refuses_its_alert_stays_resolved(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """One of the email's two conditions is resolved while the day's alert
    cap is being claimed, and the claim is refused. That one stays resolved,
    so the briefing never reports a solved problem; only the one still
    pending is deferred into it. No email goes."""
    user_id = await _a_briefed_account(accounts)
    resolved = await _awaiting_review(user_id, 1, graph="graph-1")
    pending = await _awaiting_review(user_id, 1, graph="graph-2")

    async def resolved_as_the_cap_refuses(*_args: Any) -> bool:
        assert await alerts_db.resolve_alert_condition(
            user_id, "awaiting_review:graph-1"
        )
        return False

    monkeypatch.setattr(
        briefing_runner, "claim_alert_send", resolved_as_the_cap_refuses
    )
    deliver = AsyncMock(return_value=True)
    async with _the_notification_service(monkeypatch):
        await briefing_runner._flush_user_alerts(user_id, f"alerts-{uuid4()}", deliver)
    rows = {
        row.id: row.status
        for row in await prisma.alertcondition.find_many(
            where={"id": {"in": [resolved, pending]}}
        )
    }

    assert {
        "emails": deliver.await_count,
        "resolved": rows[resolved],
        "pending": rows[pending],
    } == {
        "emails": 0,
        "resolved": AlertConditionStatus.RESOLVED,
        "pending": AlertConditionStatus.DEFERRED,
    }


@pytest.mark.parametrize(
    ("claim", "release"),
    [
        (dedupe.claim_alert_send, dedupe.release_alert_send),
        (dedupe.claim_daily_send, dedupe.release_daily_send),
    ],
    ids=["alert cap", "daily limit"],
)
async def test_a_claim_refused_while_another_is_held_takes_none_of_the_cap(
    claim: Any, release: Any, cap_day: date
):
    """Against Redis, two sends a day: one email went, and another's claim
    is held while it is sent, so a third is refused. The held one isn't
    delivered and gives its claim back, and the next email goes: the refusal
    took none of the day's cap."""
    user_id, day = f"cap-{uuid4()}", cap_day
    assert await claim(user_id, 2, day, "sent")
    assert await claim(user_id, 2, day, "held")
    refused = await claim(user_id, 2, day, "refused")
    await release(user_id, day, "held")

    assert {
        "refused": refused,
        "next": await claim(user_id, 2, day, "next"),
    } == {"refused": False, "next": True}


@pytest.mark.parametrize(
    "claim",
    [dedupe.claim_alert_send, dedupe.claim_daily_send],
    ids=["alert cap", "daily limit"],
)
async def test_a_send_retried_under_its_delivery_id_takes_one_of_the_cap(
    claim: Any, cap_day: date
):
    """Against Redis, two sends a day: a send claimed, then claimed again
    under the same delivery id, as a redelivered message does, is allowed
    and takes one of the two, so the next send still goes and the one after
    is refused."""
    user_id, day = f"cap-{uuid4()}", cap_day

    claims = [
        await claim(user_id, 2, day, "retried"),
        await claim(user_id, 2, day, "retried"),
        await claim(user_id, 2, day, "next"),
        await claim(user_id, 2, day, "over"),
    ]

    assert claims == [True, True, True, False]
