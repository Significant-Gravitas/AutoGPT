"""Tests for the connected-or-RPC database accessor helpers."""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.api.features.orgs import db as orgs_module
from backend.data import bot_installs as bot_installs_module
from backend.data import db_accessors
from backend.data import dream_pass as dream_pass_module
from backend.data import experiments as experiments_module
from backend.data import expert_tasks as expert_tasks_module
from backend.data import shared_credential_access as shared_access_module
from backend.data.db_manager import DatabaseManagerAsyncClient
from backend.notifications import review_alerts as review_alerts_module
from backend.util.testing import DroppedCancel


def test_orgs_db_uses_direct_module_when_connected():
    with patch("backend.data.db_accessors.db.is_connected", return_value=True):
        assert db_accessors.orgs_db() is orgs_module


def test_orgs_db_falls_back_to_database_manager_client():
    # Services without their own Prisma connection (PlatformLinkingManager)
    # must route through the DatabaseManager's centralized pool.
    client = MagicMock()
    with (
        patch("backend.data.db_accessors.db.is_connected", return_value=False),
        patch(
            "backend.util.clients.get_database_manager_async_client",
            return_value=client,
        ),
    ):
        assert db_accessors.orgs_db() is client


def test_bot_installs_db_uses_direct_module_when_connected():
    with patch("backend.data.db_accessors.db.is_connected", return_value=True):
        assert db_accessors.bot_installs_db() is bot_installs_module


def test_bot_installs_db_falls_back_to_database_manager_client():
    # The copilot-bot bridge pod has no Prisma connection — Slack's
    # per-workspace token lookups must route through the DatabaseManager.
    client = MagicMock()
    with (
        patch("backend.data.db_accessors.db.is_connected", return_value=False),
        patch(
            "backend.util.clients.get_database_manager_async_client",
            return_value=client,
        ),
    ):
        assert db_accessors.bot_installs_db() is client


@pytest.mark.parametrize("connected", [True, False], ids=["direct", "rpc"])
def test_shared_credential_access_db_reaches_the_database_either_way(connected: bool):
    # The executor has no Prisma connection: a run's lookup of a team's or the
    # organization's connection goes through the DatabaseManager.
    client = MagicMock()
    with (
        patch("backend.data.db_accessors.db.is_connected", return_value=connected),
        patch(
            "backend.util.clients.get_database_manager_async_client",
            return_value=client,
        ),
    ):
        reached = db_accessors.shared_credential_access_db()

    assert reached is (shared_access_module if connected else client)


@pytest.mark.asyncio
async def test_exact_chat_session_scope_accepts_matching_session() -> None:
    session = MagicMock(user_id="user-1", organization_id="org-1", team_id="team-1")
    client = MagicMock()
    client.get_chat_session_metadata = AsyncMock(return_value=session)
    with patch("backend.data.db_accessors.chat_db", return_value=client):
        await db_accessors.require_exact_chat_session_scope(
            "session-1", "user-1", "org-1", "team-1"
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("user_id", "organization_id", "team_id"),
    [
        ("attacker", "org-1", "team-1"),
        ("user-1", "other-org", "team-1"),
        ("user-1", "org-1", "other-team"),
        ("user-1", None, None),
    ],
)
async def test_exact_chat_session_scope_rejects_mismatch(
    user_id: str,
    organization_id: str | None,
    team_id: str | None,
) -> None:
    session = MagicMock(user_id="user-1", organization_id="org-1", team_id="team-1")
    client = MagicMock()
    client.get_chat_session_metadata = AsyncMock(return_value=session)
    with (
        patch("backend.data.db_accessors.chat_db", return_value=client),
        pytest.raises(db_accessors.LiveResourceAccessRevoked),
    ):
        await db_accessors.require_exact_chat_session_scope(
            "session-1", user_id, organization_id, team_id
        )


def _guard(
    check: Callable[..., Awaitable[bool]],
    *,
    window: float | None = None,
    heartbeat: bool = False,
) -> db_accessors.LiveResourceAccessGuard:
    """An access guard whose every check is *check*, made every 10 ms, its
    heartbeat started with *heartbeat*."""
    client = MagicMock()
    client.has_live_resource_access = AsyncMock(side_effect=check)
    guard = db_accessors.LiveResourceAccessGuard(
        client, "user-1", "org-1", "team-1", "execute"
    )
    guard.check_interval = 0.01
    if window is not None:
        guard.unanswered_grace_seconds = window
    if heartbeat:
        guard.start_heartbeat()
    return guard


@pytest.mark.asyncio
async def test_a_guard_rides_out_failed_checks_only_within_its_window(
    mocker, caplog
) -> None:
    """Checks that fail rather than answer (the database manager briefly out of
    reach) don't stop work under a guard while its last good check is recent:
    work under an access guard goes on unconfirmed for at most 10 s. Once the
    last good check is older than that, the work is stopped, and why is
    logged."""
    caplog.set_level(logging.WARNING, logger=db_accessors.__name__)
    clock = [100.0]
    mocker.patch.object(db_accessors, "monotonic", lambda: clock[0])
    reachable = True
    checks = 0

    async def check(*_args) -> bool:
        nonlocal checks
        checks += 1
        if not reachable:
            raise ConnectionError("database manager out of reach")
        return True

    guard = _guard(check)
    working = asyncio.Event()

    async def work() -> None:
        working.set()
        await asyncio.Event().wait()

    run = asyncio.ensure_future(guard.run(work()))
    await asyncio.wait_for(working.wait(), 5)
    reachable = False
    clock[0] += db_accessors.ACCESS_CONFIRMATION_WINDOW_SECONDS - 1
    failed_from = checks
    for _ in range(500):
        if checks >= failed_from + 3:
            break
        await asyncio.sleep(0.01)

    assert checks >= failed_from + 3
    assert not run.done()

    clock[0] += 1
    with pytest.raises(
        db_accessors.LiveResourceAccessUnconfirmed, match=guard.unanswered_reason
    ):
        await asyncio.wait_for(run, 5)
    await guard.stop_heartbeat()

    assert "Live check of access to org-1/team-1 failed: ConnectionError" in (
        caplog.text
    )


@pytest.mark.asyncio
async def test_a_check_cancelled_as_it_answers_stays_cancelled() -> None:
    """Stopping a heartbeat cancels its check. A check cancelled just as its
    answer arrives must stay cancelled: one that returned instead would keep
    the heartbeat running, and stopping it would wait forever. On Python 3.11
    asyncio.wait_for drops such a cancel, which this catches there."""
    guard = _guard(AsyncMock(return_value=True))
    kept_running = 0

    for attempt in range(60):
        check = asyncio.ensure_future(guard._check(5))
        for _ in range(attempt % 4):
            await asyncio.sleep(0)
        if not check.cancel():
            continue
        try:
            await check
        except asyncio.CancelledError:
            continue
        kept_running += 1

    assert kept_running == 0


@pytest.mark.asyncio
async def test_a_guard_returns_when_its_watchers_check_drops_the_cancel() -> None:
    """The work ends while the loop watching it is mid-check, and that check
    drops the cancel that stops the loop, as a service RPC opening a
    connection does. The guard still returns: one that waited for the loop for
    ever would hold up whoever runs the work."""
    check = DroppedCancel(armed=False)
    guard = _guard(check.call)

    async def work() -> str:
        check.armed = True
        await check.in_flight.wait()
        return "done"

    assert await asyncio.wait_for(guard.run(work()), 10) == "done"
    assert check.dropped


@pytest.mark.asyncio
async def test_a_heartbeat_stops_when_its_check_drops_the_cancel() -> None:
    """Stopping a guard's heartbeat, which may be mid-check, waits for it. A
    check that drops that cancel mustn't keep the heartbeat, and so whoever
    stops it, going."""
    check = DroppedCancel()
    guard = _guard(check.call, heartbeat=True)
    await asyncio.wait_for(check.in_flight.wait(), 10)

    await asyncio.wait_for(guard.stop_heartbeat(), 10)

    assert check.dropped


@pytest.mark.asyncio
async def test_a_guard_stops_work_whose_check_hangs_past_its_window() -> None:
    """A check that neither answers nor fails (a database manager that hangs,
    or a client retrying for minutes) is given up on when the guard's window
    runs out, so the work is stopped rather than left unguarded."""
    hanging = asyncio.Event()

    async def check(*_args) -> bool:
        if hanging.is_set():
            await asyncio.Event().wait()
        return True

    guard = _guard(check, window=0.2)
    working = asyncio.Event()

    async def work() -> None:
        working.set()
        await asyncio.Event().wait()

    run = asyncio.ensure_future(guard.run(work()))
    await asyncio.wait_for(working.wait(), 10)
    hanging.set()

    with pytest.raises(db_accessors.LiveResourceAccessUnconfirmed):
        await asyncio.wait_for(run, 10)
    await guard.stop_heartbeat()


def test_dream_db_uses_direct_module_when_connected():
    with patch("backend.data.db_accessors.db.is_connected", return_value=True):
        assert db_accessors.dream_db() is dream_pass_module


def test_dream_db_falls_back_to_a_non_retrying_database_manager_client():
    # The scheduler (sync passes) and the batch executor (batch callbacks)
    # keep no Prisma connection, so the dream store's writes cross the RPC.
    # The store bounds each write itself; client retries would only keep
    # going on a request the store has already given up on.
    client = MagicMock()
    with (
        patch("backend.data.db_accessors.db.is_connected", return_value=False),
        patch(
            "backend.util.clients.get_database_manager_async_client",
            return_value=client,
        ) as get_client,
    ):
        assert db_accessors.dream_db() is client
    get_client.assert_called_once_with(should_retry=False)


def test_experiments_db_uses_direct_module_when_connected():
    with patch("backend.data.db_accessors.db.is_connected", return_value=True):
        assert db_accessors.experiments_db() is experiments_module


def test_experiments_db_falls_back_to_a_non_retrying_database_manager_client():
    # The copilot executor reads a user's tasks test arm before every task
    # hook; a database manager that is down answers "off" at once rather than
    # holding a turn for its retries.
    client = MagicMock()
    with (
        patch("backend.data.db_accessors.db.is_connected", return_value=False),
        patch(
            "backend.util.clients.get_database_manager_async_client",
            return_value=client,
        ) as get_client,
    ):
        assert db_accessors.experiments_db() is client
    get_client.assert_called_once_with(should_retry=False)


def test_expert_tasks_db_uses_direct_module_when_connected():
    with patch("backend.data.db_accessors.db.is_connected", return_value=True):
        assert db_accessors.expert_tasks_db() is expert_tasks_module


def test_expert_tasks_db_falls_back_to_a_non_retrying_database_manager_client():
    # The task keeper runs in the copilot executor after each turn; it must
    # never hold a turn while a database manager without these routes retries.
    client = MagicMock()
    with (
        patch("backend.data.db_accessors.db.is_connected", return_value=False),
        patch(
            "backend.util.clients.get_database_manager_async_client",
            return_value=client,
        ) as get_client,
    ):
        assert db_accessors.expert_tasks_db() is client
    get_client.assert_called_once_with(should_retry=False)


def test_the_task_module_serves_every_task_function_the_client_does():
    """Connected or not, callers write ``expert_tasks_db().<name>(...)``."""
    for name in (
        "link_task",
        "update_task_link_state",
        "list_task_links",
        "find_task_by_link",
        "update_expert_task",
    ):
        assert hasattr(expert_tasks_module, name)
        assert hasattr(DatabaseManagerAsyncClient, name)


def test_review_alerts_db_uses_direct_module_when_connected():
    with patch("backend.data.db_accessors.db.is_connected", return_value=True):
        assert db_accessors.review_alerts_db() is review_alerts_module


def test_review_alerts_db_falls_back_to_a_non_retrying_database_manager_client():
    # The task keeper settles a chat's review alert from the copilot
    # executor, which has no Prisma; the alert engine settles it on its next
    # pass anyway, so one attempt is enough.
    client = MagicMock()
    with (
        patch("backend.data.db_accessors.db.is_connected", return_value=False),
        patch(
            "backend.util.clients.get_database_manager_async_client",
            return_value=client,
        ) as get_client,
    ):
        assert db_accessors.review_alerts_db() is client
    get_client.assert_called_once_with(should_retry=False)
    assert hasattr(review_alerts_module, "sync_chat_review_alert")
    assert hasattr(DatabaseManagerAsyncClient, "sync_chat_review_alert")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "workspace, chat, expected",
    [
        (True, None, None),
        (False, None, db_accessors.LiveResourceAccessRevoked),
        (
            True,
            db_accessors.LiveResourceAccessRevoked("workspace_access_revoked"),
            db_accessors.LiveResourceAccessRevoked,
        ),
        (
            True,
            db_accessors.NotFoundError("gone"),
            db_accessors.LiveResourceAccessRevoked,
        ),
        (True, ConnectionError("down"), db_accessors.LiveResourceAccessUnconfirmed),
    ],
)
async def test_a_chat_guard_checks_the_workspace_then_the_chat(
    monkeypatch, workspace, chat, expected
) -> None:
    """A chat stays readable while its reader keeps the workspace and the chat
    is still theirs, or one they're in; a check that can't answer is not a
    "no"."""
    scope_check = AsyncMock(side_effect=chat)
    monkeypatch.setattr(db_accessors, "require_exact_chat_session_scope", scope_check)
    store = MagicMock(has_live_resource_access=AsyncMock(return_value=workspace))
    guard = db_accessors.ChatSessionAccessGuard(
        store, "chat-1", "user-1", "org-1", "team-1", "view", participants=True
    )

    if expected is None:
        await guard.validate()
    else:
        with pytest.raises(db_accessors.LiveResourceAccessRevoked) as caught:
            await guard.validate()
        assert type(caught.value) is expected
    store.has_live_resource_access.assert_awaited_once_with(
        "user-1", "org-1", "team-1", "view"
    )
    if workspace:
        scope_check.assert_awaited_once_with(
            "chat-1", "user-1", "org-1", "team-1", participants=True
        )
    else:
        scope_check.assert_not_awaited()
