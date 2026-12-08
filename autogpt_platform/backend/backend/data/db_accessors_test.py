"""Tests for the connected-or-RPC database accessor helpers."""

import asyncio
import logging
from unittest.mock import ANY, AsyncMock, MagicMock, patch

import anyio
import pytest

from backend.api.features.orgs import db as orgs_module
from backend.data import bot_installs as bot_installs_module
from backend.data import db_accessors
from backend.data import dream_pass as dream_pass_module
from backend.data import shared_credential_access as shared_access_module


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


@pytest.mark.asyncio
async def test_live_resource_lease_reuses_exact_active_guard() -> None:
    client = MagicMock()
    client.acquire_live_resource_lease = AsyncMock(return_value="lease-1")
    client.release_live_resource_lease = AsyncMock(return_value=True)
    client.is_live_resource_lease_active = AsyncMock(return_value=True)

    with patch("backend.data.db_accessors.credit_db", return_value=client):
        async with db_accessors.live_resource_lease(
            "user-1", "org-1", "team-1", "execute"
        ) as outer:
            async with db_accessors.live_resource_lease(
                "user-1", "org-1", "team-1", "execute"
            ) as nested:
                assert nested is outer

    client.acquire_live_resource_lease.assert_awaited_once_with(
        "user-1",
        "org-1",
        "team-1",
        "execute",
        lease_id=ANY,
        idle_seconds=db_accessors.LIVE_LEASE_IDLE_SECONDS,
    )
    client.release_live_resource_lease.assert_awaited_once_with("lease-1")


@pytest.mark.asyncio
async def test_an_abandoned_acquire_releases_its_lease_in_the_background() -> None:
    """A caller cancelled while its lease is being acquired (a Stop, a skipped
    lookup) releases the lease's name on its own, so a lease the database
    manager grants anyway doesn't stay held."""
    client = MagicMock()
    acquiring = asyncio.Event()

    async def slow_acquire(*_args, **_kwargs):
        acquiring.set()
        await asyncio.Event().wait()

    client.acquire_live_resource_lease = AsyncMock(side_effect=slow_acquire)
    client.release_live_resource_lease = AsyncMock(return_value=False)

    async def hold() -> None:
        async with db_accessors.live_resource_lease(
            "user-1", "org-1", "team-1", "execute"
        ):
            pass

    with patch("backend.data.db_accessors.credit_db", return_value=client):
        task = asyncio.create_task(hold())
        await asyncio.wait_for(acquiring.wait(), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.wait_for(asyncio.gather(*db_accessors._releases_in_flight), 5)

    named = client.acquire_live_resource_lease.await_args.kwargs["lease_id"]
    client.release_live_resource_lease.assert_awaited_once_with(named)


@pytest.mark.asyncio
async def test_a_lease_left_under_a_cancelled_anyio_scope_is_still_released() -> None:
    """An MCP tool runs inside an anyio cancel scope: once the scope is
    cancelled, every await in it is cut short, the release's included. The
    release runs in a task of its own, so it still reaches the database
    manager."""
    client = MagicMock()
    client.acquire_live_resource_lease = AsyncMock(return_value="lease-1")
    client.is_live_resource_lease_active = AsyncMock(return_value=True)
    released = asyncio.Event()

    async def release(_lease_id: str) -> bool:
        await asyncio.sleep(0)
        released.set()
        return True

    client.release_live_resource_lease = AsyncMock(side_effect=release)

    with patch("backend.data.db_accessors.credit_db", return_value=client):
        with anyio.CancelScope() as scope:
            async with db_accessors.live_resource_lease(
                "user-1", "org-1", "team-1", "execute"
            ):
                scope.cancel()
                await anyio.sleep(5)
        await asyncio.wait_for(released.wait(), 5)

    client.release_live_resource_lease.assert_awaited_once_with("lease-1")


@pytest.mark.asyncio
async def test_a_held_lease_is_renewed_until_it_is_released(mocker) -> None:
    """The lease's context renews it for as long as it is held, whether or not
    anything runs under its guard, and stops once it is released."""
    mocker.patch.object(db_accessors.LiveResourceLeaseGuard, "check_interval", 0.01)
    client = MagicMock()
    client.acquire_live_resource_lease = AsyncMock(return_value="lease-1")
    client.is_live_resource_lease_active = AsyncMock(return_value=True)
    client.release_live_resource_lease = AsyncMock(return_value=True)
    renewals = client.is_live_resource_lease_active

    with patch("backend.data.db_accessors.credit_db", return_value=client):
        async with db_accessors.live_resource_lease(
            "user-1", "org-1", "team-1", "execute"
        ):
            for _ in range(500):
                if renewals.await_count >= 3:
                    break
                await asyncio.sleep(0.01)
            assert renewals.await_count >= 3
        renewed = renewals.await_count
        await asyncio.sleep(0.05)

    assert renewals.await_count == renewed


@pytest.mark.asyncio
async def test_a_guard_rides_out_failed_checks_only_within_the_grace(
    mocker, caplog
) -> None:
    """Checks that fail rather than answer (the database manager briefly out of
    reach) don't stop work under the guard while the last good check is recent,
    since the database manager still holds the lease. Once that check is older
    than the grace, the work is stopped as for a lost lease, and why is logged."""
    caplog.set_level(logging.WARNING, logger=db_accessors.__name__)
    clock = [100.0]
    mocker.patch.object(db_accessors, "monotonic", lambda: clock[0])
    mocker.patch.object(db_accessors.LiveResourceLeaseGuard, "check_interval", 0.01)
    reachable = True

    async def is_active(_lease_id: str) -> bool:
        if not reachable:
            raise ConnectionError("database manager out of reach")
        return True

    client = MagicMock()
    client.is_live_resource_lease_active = AsyncMock(side_effect=is_active)
    checks = client.is_live_resource_lease_active
    guard = db_accessors.LiveResourceLeaseGuard(client, "lease-1")
    guard.start_heartbeat()
    working = asyncio.Event()

    async def work() -> None:
        working.set()
        await asyncio.Event().wait()

    run = asyncio.ensure_future(guard.run(work()))
    await asyncio.wait_for(working.wait(), 5)
    reachable = False
    failed_from = checks.await_count
    for _ in range(500):
        if checks.await_count >= failed_from + 3:
            break
        await asyncio.sleep(0.01)

    assert checks.await_count >= failed_from + 3
    assert not run.done()

    clock[0] += db_accessors.HEARTBEAT_FAILURE_GRACE_SECONDS
    with pytest.raises(db_accessors.LiveResourceAccessRevoked):
        await asyncio.wait_for(run, 5)
    await guard.stop_heartbeat()

    assert "Live lease lease-1 check failed: ConnectionError" in caplog.text
    assert "Live lease lease-1 was lost" in caplog.text


@pytest.mark.asyncio
async def test_a_lease_check_cancelled_as_it_answers_stays_cancelled() -> None:
    """Stopping a heartbeat cancels its check. A check cancelled just as its
    answer arrives must stay cancelled: one that returned instead would keep
    the heartbeat running, and stopping it would wait forever. On Python 3.11
    asyncio.wait_for drops such a cancel, which this catches there."""
    client = MagicMock()
    client.is_live_resource_lease_active = AsyncMock(return_value=True)
    guard = db_accessors.LiveResourceLeaseGuard(client, "lease-1")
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
async def test_a_guard_stops_work_whose_lease_check_hangs_past_the_grace(
    mocker,
) -> None:
    """A check that neither answers nor fails (a database manager that hangs)
    is given up on when the grace runs out, before the database manager could
    let the lease go, so the work is stopped rather than left unguarded."""
    mocker.patch.object(db_accessors, "HEARTBEAT_FAILURE_GRACE_SECONDS", 0.2)
    mocker.patch.object(db_accessors.LiveResourceLeaseGuard, "check_interval", 0.01)
    hanging = asyncio.Event()

    async def is_active(_lease_id: str) -> bool:
        if hanging.is_set():
            await asyncio.Event().wait()
        return True

    client = MagicMock()
    client.is_live_resource_lease_active = AsyncMock(side_effect=is_active)
    guard = db_accessors.LiveResourceLeaseGuard(client, "lease-1")
    guard.start_heartbeat()
    working = asyncio.Event()

    async def work() -> None:
        working.set()
        await asyncio.Event().wait()

    run = asyncio.ensure_future(guard.run(work()))
    await asyncio.wait_for(working.wait(), 10)
    hanging.set()

    with pytest.raises(db_accessors.LiveResourceAccessRevoked):
        await asyncio.wait_for(run, 10)
    await guard.stop_heartbeat()


@pytest.mark.asyncio
async def test_multi_scope_lease_reuses_one_guard_for_nested_scope_access() -> None:
    client = MagicMock()
    scopes = [("org-1", None), ("org-1", "team-1")]
    client.acquire_live_resource_scopes_lease = AsyncMock(
        return_value=("lease-1", scopes)
    )
    client.acquire_live_resource_lease = AsyncMock()
    client.release_live_resource_lease = AsyncMock(return_value=True)
    client.is_live_resource_lease_active = AsyncMock(return_value=True)

    with patch("backend.data.db_accessors.credit_db", return_value=client):
        async with db_accessors.live_resource_scopes_lease(
            "user-1", list(reversed(scopes)), "view"
        ) as authorized:
            assert authorized == scopes
            async with db_accessors.live_resource_lease(
                "user-1", "org-1", "team-1", "view"
            ) as nested:
                assert isinstance(nested, db_accessors.LiveResourceLeaseGuard)
                assert nested.lease_id == "lease-1"

    client.acquire_live_resource_scopes_lease.assert_awaited_once_with(
        "user-1",
        scopes,
        "view",
        lease_id=ANY,
        idle_seconds=db_accessors.LIVE_LEASE_IDLE_SECONDS,
    )
    client.acquire_live_resource_lease.assert_not_awaited()
    client.release_live_resource_lease.assert_awaited_once_with("lease-1")


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["one scope", "several scopes"])
async def test_a_lease_its_release_finds_gone_raises_as_its_context_ends(kind) -> None:
    """A lease that ended while held (its access revoked, or no renewal got
    through) can't be released, and leaving its context says so."""
    client = MagicMock()
    client.acquire_live_resource_lease = AsyncMock(return_value="lease-1")
    client.acquire_live_resource_scopes_lease = AsyncMock(
        return_value=("lease-1", [("org-1", None)])
    )
    client.is_live_resource_lease_active = AsyncMock(return_value=True)
    client.release_live_resource_lease = AsyncMock(return_value=False)
    lease = (
        db_accessors.live_resource_lease("user-1", "org-1", "team-1", "execute")
        if kind == "one scope"
        else db_accessors.live_resource_scopes_lease(
            "user-1", [("org-1", None)], "view"
        )
    )

    with (
        patch("backend.data.db_accessors.credit_db", return_value=client),
        pytest.raises(
            db_accessors.LiveResourceAccessRevoked, match="workspace_lease_lost"
        ),
    ):
        async with lease:
            pass

    client.release_live_resource_lease.assert_awaited_once_with("lease-1")


@pytest.mark.asyncio
async def test_an_abandoned_scopes_acquire_releases_its_lease_in_the_background() -> (
    None
):
    """As for one scope: a caller cancelled while its multi-scope lease is
    being acquired releases the lease's name on its own."""
    client = MagicMock()
    acquiring = asyncio.Event()

    async def slow_acquire(*_args, **_kwargs):
        acquiring.set()
        await asyncio.Event().wait()

    client.acquire_live_resource_scopes_lease = AsyncMock(side_effect=slow_acquire)
    client.release_live_resource_lease = AsyncMock(return_value=False)

    async def hold() -> None:
        async with db_accessors.live_resource_scopes_lease(
            "user-1", [("org-1", None)], "view"
        ):
            pass

    with patch("backend.data.db_accessors.credit_db", return_value=client):
        task = asyncio.create_task(hold())
        await asyncio.wait_for(acquiring.wait(), 10)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.wait_for(asyncio.gather(*db_accessors._releases_in_flight), 10)

    named = client.acquire_live_resource_scopes_lease.await_args.kwargs["lease_id"]
    client.release_live_resource_lease.assert_awaited_once_with(named)


@pytest.mark.parametrize("release_fails", [False, True])
def test_a_synchronous_acquire_that_fails_releases_its_name(release_fails) -> None:
    """Synchronous code names its lease too. If the acquire fails, as when its
    request times out while the database manager still grants it, the name is
    released before the error goes on, even if that release fails too."""
    client = MagicMock()
    client.acquire_live_resource_lease.side_effect = TimeoutError("no answer")
    if release_fails:
        client.release_live_resource_lease.side_effect = ConnectionError("gone")

    with pytest.raises(TimeoutError, match="no answer"):
        db_accessors.acquire_named_live_resource_lease_sync(
            client, "user-1", "org-1", "team-1", "execute"
        )

    asked = client.acquire_live_resource_lease.call_args.kwargs
    assert asked["idle_seconds"] == db_accessors.UNRENEWED_LIVE_LEASE_IDLE_SECONDS
    client.release_live_resource_lease.assert_called_once_with(asked["lease_id"])


@pytest.mark.asyncio
async def test_a_background_release_that_fails_is_logged(caplog) -> None:
    """Nobody waits on a release made in the background, so its failure is
    logged rather than lost."""
    caplog.set_level(logging.WARNING, logger=db_accessors.__name__)

    async def release(_lease_id: str) -> bool:
        raise ConnectionError("database manager out of reach")

    releasing = db_accessors.release_live_lease_in_background(release, "lease-1")
    await asyncio.gather(releasing, return_exceptions=True)
    await asyncio.sleep(0)

    assert "Releasing live lease failed: database manager out of reach" in caplog.text
    assert releasing not in db_accessors._releases_in_flight


@pytest.mark.asyncio
async def test_transferred_guard_is_reused_without_acquiring_another_lease() -> None:
    client = MagicMock()
    client.is_live_resource_lease_active = AsyncMock(return_value=True)
    guard = db_accessors.LiveResourceLeaseGuard(client, "lease-1")

    async def nested_action() -> None:
        async with db_accessors.live_resource_lease(
            "user-1", "org-1", "team-1", "execute"
        ) as nested:
            assert nested is guard

    with patch("backend.data.db_accessors.credit_db") as credit_db:
        await db_accessors.run_with_live_resource_lease_guard(
            guard,
            user_id="user-1",
            organization_id="org-1",
            team_id="team-1",
            access="execute",
            action=nested_action(),
        )

    credit_db.assert_not_called()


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
