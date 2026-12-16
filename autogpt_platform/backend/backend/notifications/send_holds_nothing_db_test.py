"""An email is sent holding nothing, against Postgres (`briefing_runner`,
`tenancy.authorized_notification_scopes`): the user's access is read before
it is built and again just before it is sent, so a member's removal while it
is built drops it (a briefing's pass then runs again, for the scopes left),
and one while it is sent commits at once and the email goes. Its conditions
are finalized after it, under their own locks, and only while still live
(`backend.data.alerts`)."""

import asyncio
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
import pytest_asyncio
from prisma import Json
from prisma.enums import AlertCause, AlertConditionStatus, BriefingFrequency

from backend.api.features.orgs.db import start_org_member_removal
from backend.api.request_path.conftest import Accounts
from backend.data import alerts as alerts_db
from backend.data import db_manager
from backend.data.db import prisma
from backend.data.notifications import NotificationScope, PassWorkEvent, PassWorkKind
from backend.data.tenancy import alert_condition_mutation_barriers
from backend.notifications import briefing_runner
from backend.notifications import tenancy as notification_tenancy

pytestmark = pytest.mark.asyncio(loop_scope="session")

NOW = datetime(2026, 8, 3, 7, 30, tzinfo=timezone.utc)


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


async def _a_member(accounts: Accounts) -> tuple[str, str, str, str]:
    """A member of a team org, its owner, the org and its team."""
    owner, member = await accounts.personal(), await accounts.personal()
    org_id, team_id = await accounts.team_org(owner)
    await accounts.join(member, org_id, team_id)
    return member.user_id, owner.user_id, org_id, team_id


async def test_a_removal_during_an_alert_email_commits_at_once_and_the_email_goes(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """Every lease held, as tests run: a member's alert email is being sent
    when an admin starts removing them. The removal takes the scope's locks
    and commits while the email is still being sent; the email then goes,
    and its conditions are finalized."""
    user_id, owner_id, org_id, team_id = await _a_member(accounts)
    scope = NotificationScope(organization_id=org_id, team_id=team_id)
    sending, finish = asyncio.Event(), asyncio.Event()

    async def deliver(_event: Any) -> bool:
        sending.set()
        await finish.wait()
        return True

    db = SimpleNamespace(
        get_user_notification_preference=AsyncMock(
            return_value=SimpleNamespace(alerts_enabled=True)
        ),
        get_pending_alert_condition_scopes=AsyncMock(return_value=[scope]),
        resolve_alert_conditions_for_scopes=AsyncMock(),
        get_stale_alert_condition_ids=AsyncMock(return_value=[]),
        finalize_alert_delivery=AsyncMock(),
    )
    built = SimpleNamespace(
        data=MagicMock(),
        condition_ids=[str(uuid4())],
        authorization_scopes=[scope],
        revisions=None,
    )
    monkeypatch.setattr(briefing_runner, "_db", lambda: db)
    monkeypatch.setattr(
        briefing_runner.alerts, "build_alert_email", AsyncMock(return_value=built)
    )
    monkeypatch.setattr(
        briefing_runner.alerts, "alert_event", MagicMock(return_value=MagicMock())
    )
    # The notification service has no Prisma: its access reads go to the
    # database manager, here this process.
    monkeypatch.setattr(
        notification_tenancy,
        "get_database_manager_async_client",
        lambda **_: db_manager,
    )

    send = asyncio.create_task(
        briefing_runner._flush_user_alerts(user_id, "alerts-1", deliver)
    )
    removal: asyncio.Task[None] | None = None
    try:
        async with asyncio.timeout(10):
            await sending.wait()
        removal = asyncio.create_task(
            start_org_member_removal(org_id, user_id, owner_id)
        )
        # Bounded, and the email let go before anything waits on it: a
        # removal held up by the send then fails the test, not hangs it.
        done, _ = await asyncio.wait({removal}, timeout=10)
        removed_while_sending = removal in done and not send.done()
        finish.set()
        async with asyncio.timeout(10):
            await send
            await removal
    finally:
        finish.set()
        started = [task for task in (send, removal) if task is not None]
        for task in started:
            task.cancel()
        await asyncio.gather(*started, return_exceptions=True)

    assert {
        "removed while the email was sent": removed_while_sending,
        "finalized": db.finalize_alert_delivery.await_count,
    } == {"removed while the email was sent": True, "finalized": 1}


async def test_a_removal_while_an_alert_email_is_built_drops_it(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """Every lease held, as tests run: an admin removes a member while their
    alert email is being built. Their access, read again just before the
    send, no longer covers the email: nothing is sent or finalized. The next
    pass resolves that scope's conditions and sends for the rest."""
    user_id, owner_id, org_id, team_id = await _a_member(accounts)
    scope, own = NotificationScope(organization_id=org_id, team_id=team_id), (
        NotificationScope()
    )
    building, let_go = asyncio.Event(), asyncio.Event()

    async def build(_user_id: str, _enabled: bool, authorized: list) -> Any:
        if not building.is_set():
            building.set()
            await let_go.wait()
        return SimpleNamespace(
            data=MagicMock(),
            condition_ids=[str(uuid4())],
            authorization_scopes=authorized,
            revisions=None,
        )

    db = SimpleNamespace(
        get_user_notification_preference=AsyncMock(
            return_value=SimpleNamespace(alerts_enabled=True)
        ),
        get_pending_alert_condition_scopes=AsyncMock(return_value=[own, scope]),
        resolve_alert_conditions_for_scopes=AsyncMock(),
        get_stale_alert_condition_ids=AsyncMock(return_value=[]),
        finalize_alert_delivery=AsyncMock(),
    )
    email = MagicMock(return_value=MagicMock())
    deliver = AsyncMock(return_value=True)
    monkeypatch.setattr(briefing_runner, "_db", lambda: db)
    monkeypatch.setattr(briefing_runner.alerts, "build_alert_email", build)
    monkeypatch.setattr(briefing_runner.alerts, "alert_event", email)
    monkeypatch.setattr(
        notification_tenancy,
        "get_database_manager_async_client",
        lambda **_: db_manager,
    )
    # The daily cap's claim, counted: a dropped email must take none, or it
    # spends one of the user's alerts for the day on nothing.
    claims: list[str] = []
    claim = briefing_runner.claim_alert_send

    async def counted_claim(*args: Any, **kwargs: Any) -> bool:
        claims.append("claimed")
        return await claim(*args, **kwargs)

    monkeypatch.setattr(briefing_runner, "claim_alert_send", counted_claim)

    first = asyncio.create_task(
        briefing_runner._flush_user_alerts(user_id, f"alerts-{uuid4()}", deliver)
    )
    try:
        async with asyncio.timeout(10):
            await building.wait()
            await start_org_member_removal(org_id, user_id, owner_id)
        let_go.set()
        async with asyncio.timeout(10):
            await first
    finally:
        let_go.set()
        first.cancel()
        await asyncio.gather(first, return_exceptions=True)
    dropped = {
        "sent": deliver.await_count,
        "finalized": db.finalize_alert_delivery.await_count,
        "cap claims": len(claims),
    }

    await briefing_runner._flush_user_alerts(user_id, f"alerts-{uuid4()}", deliver)

    assert {
        "first pass": dropped,
        "resolved": db.resolve_alert_conditions_for_scopes.await_args.args,
        "next pass spoke for": email.call_args.args[2],
        "next pass's cap claims": len(claims) - dropped["cap claims"],
    } == {
        "first pass": {"sent": 0, "finalized": 0, "cap claims": 0},
        "resolved": (user_id, [scope]),
        "next pass spoke for": [own],
        "next pass's cap claims": 1,
    }


async def test_a_removal_while_a_briefing_is_built_drops_it_and_its_pass_runs_again(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """Every lease held, as tests run: an admin removes a member while their
    briefing is being built. Their access, read again just before the send,
    no longer covers it: nothing is sent or finalized, and the pass gives its
    claim back and raises. No other pass comes in the briefing hour, so it is
    the consumer's retry of that pass, the claim taken again, that resolves
    the scope's conditions and sends the briefing for the rest."""
    user_id, owner_id, org_id, team_id = await _a_member(accounts)
    scope, own = NotificationScope(organization_id=org_id, team_id=team_id), (
        NotificationScope()
    )
    building, let_go = asyncio.Event(), asyncio.Event()

    async def build(*args: Any) -> Any:
        if not building.is_set():
            building.set()
            await let_go.wait()
        return SimpleNamespace(
            data=MagicMock(),
            attention_condition_ids=[],
            authorization_scopes=args[-1],
            revisions=None,
        )

    db = SimpleNamespace(
        get_briefing_candidate=AsyncMock(
            return_value=SimpleNamespace(
                briefing_frequency=BriefingFrequency.DAILY, timezone="UTC"
            )
        ),
        get_briefing_resource_scopes=AsyncMock(return_value=[own, scope]),
        get_briefing_alert_condition_scopes=AsyncMock(return_value=[scope]),
        resolve_alert_conditions_for_scopes=AsyncMock(),
        get_stale_alert_condition_ids=AsyncMock(return_value=[]),
        finalize_briefing_delivery=AsyncMock(),
    )
    email = MagicMock(return_value=MagicMock())
    deliver = AsyncMock(return_value=True)
    monkeypatch.setattr(briefing_runner, "_db", lambda: db)
    monkeypatch.setattr(briefing_runner.briefing, "build_briefing", build)
    monkeypatch.setattr(briefing_runner.briefing, "briefing_event", email)
    monkeypatch.setattr(
        notification_tenancy,
        "get_database_manager_async_client",
        lambda **_: db_manager,
    )
    # The pass's claim is the real one, on this account's own key: the run
    # again has to find it given back.
    event = PassWorkEvent(
        kind=PassWorkKind.BRIEFING, user_id=user_id, scheduled_for=NOW
    )

    first = asyncio.create_task(briefing_runner.run_pass_work(event, deliver))
    try:
        async with asyncio.timeout(10):
            await building.wait()
            await start_org_member_removal(org_id, user_id, owner_id)
        let_go.set()
        async with asyncio.timeout(10):
            (outcome,) = await asyncio.gather(first, return_exceptions=True)
    finally:
        let_go.set()
        first.cancel()
        await asyncio.gather(first, return_exceptions=True)
    dropped = {
        "raised": type(outcome).__name__,
        "sent": deliver.await_count,
        "finalized": db.finalize_briefing_delivery.await_count,
    }

    await briefing_runner.run_pass_work(event, deliver)

    assert {
        "first run": dropped,
        "resolved": db.resolve_alert_conditions_for_scopes.await_args.args,
        "run again, spoke for": email.call_args.args[2],
        "run again, sent": deliver.await_count,
        "finalized": db.finalize_briefing_delivery.await_count,
    } == {
        "first run": {"raised": "BriefingScopeLost", "sent": 0, "finalized": 0},
        "resolved": (user_id, [scope]),
        "run again, spoke for": [own],
        "run again, sent": 1,
        "finalized": 1,
    }


async def _a_condition(user_id: str) -> str:
    """A pending alert condition of *user_id*'s own account (an
    organization's names the run it came from)."""
    row = await prisma.alertcondition.create(
        data={
            "userId": user_id,
            "cause": AlertCause.BLOCK_FAILED,
            "causeKey": f"block_failed:{uuid4()}",
            "data": Json({}),
        }
    )
    return row.id


async def test_a_finalize_after_a_resolve_marks_nothing(accounts: Accounts):
    """A condition resolved while its email, or its briefing, was on its way
    stays resolved: the alert's finalize marks only conditions still pending,
    the briefing's only live ones."""
    user_id = (await accounts.personal()).user_id
    scope = NotificationScope()
    alerted = await _a_condition(user_id)
    briefed = await _a_condition(user_id)
    await alerts_db.resolve_alert_conditions_by_ids(user_id, [alerted, briefed])

    await alerts_db.finalize_alert_delivery(user_id, [alerted], [scope], NOW)
    await alerts_db.finalize_briefing_delivery(user_id, [briefed], [scope], NOW, NOW)
    rows = {
        row.id: row
        for row in await prisma.alertcondition.find_many(
            where={"id": {"in": [alerted, briefed]}}
        )
    }

    assert {
        "alerted": (rows[alerted].status, rows[alerted].sentAt),
        "briefed": (rows[briefed].status, rows[briefed].briefedAt),
    } == {
        "alerted": (AlertConditionStatus.RESOLVED, None),
        "briefed": (AlertConditionStatus.RESOLVED, None),
    }


async def _until_its_lock_is_awaited(scope: str) -> bool:
    """Whether a session comes to wait for *scope*'s advisory lock within
    10 s, read live from `pg_locks`: no other lock waited on counts. A
    bigint lock's key is its `classid` and `objid`, the high and low 32
    bits."""
    try:
        async with asyncio.timeout(10):
            while True:
                (row,) = await prisma.query_raw(
                    "SELECT count(*)::int AS n FROM pg_locks "
                    "WHERE locktype = 'advisory' AND NOT granted AND objsubid = 1 "
                    "AND ((classid::bigint << 32) | objid::bigint) "
                    "= hashtextextended($1, 0)",
                    scope,
                )
                if row["n"]:
                    return True
                await asyncio.sleep(0.05)
    except TimeoutError:
        return False


async def test_a_finalize_waits_for_a_change_to_its_conditions(accounts: Accounts):
    """A change to a condition holds its lock: a finalize of it waits for
    the change to land, in its own call, and then sees what it made."""
    user_id = (await accounts.personal()).user_id
    scope = NotificationScope()
    condition = await _a_condition(user_id)
    holding, release = asyncio.Event(), asyncio.Event()

    async def change() -> None:
        async with alert_condition_mutation_barriers([condition]):
            holding.set()
            await release.wait()

    changer = asyncio.create_task(change())
    finalize: asyncio.Task[None] | None = None
    try:
        async with asyncio.timeout(10):
            await holding.wait()
        finalize = asyncio.create_task(
            alerts_db.finalize_alert_delivery(user_id, [condition], [scope], NOW)
        )
        waited = await _until_its_lock_is_awaited(f"alert-condition:{condition}")
        release.set()
        async with asyncio.timeout(10):
            await changer
            await finalize
    finally:
        release.set()
        started = [task for task in (changer, finalize) if task is not None]
        for task in started:
            task.cancel()
        await asyncio.gather(*started, return_exceptions=True)
    row = await prisma.alertcondition.find_unique_or_raise(where={"id": condition})

    assert {"waited": waited, "status": row.status} == {
        "waited": True,
        "status": AlertConditionStatus.SENT,
    }
