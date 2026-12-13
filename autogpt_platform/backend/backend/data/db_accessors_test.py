"""Tests for the connected-or-RPC database accessor helpers."""

import asyncio
import logging
import math
from collections.abc import Awaitable, Callable
from unittest.mock import ANY, AsyncMock, MagicMock, patch

import anyio
import httpx
import pytest

from backend.api.features.orgs import db as orgs_module
from backend.data import bot_installs as bot_installs_module
from backend.data import db_accessors
from backend.data import dream_pass as dream_pass_module
from backend.data import lease_holder
from backend.data import shared_credential_access as shared_access_module
from backend.data.lease_holder import LeaseHolder, WrongLeaseHolder
from backend.platform_linking.chat import PlatformLinkLeaseGuard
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


def _guard(
    kind: str, check: Callable[..., Awaitable[bool]], *, window: float | None = None
) -> db_accessors.LiveResourceLeaseGuard:
    """A guard of *kind* whose every check is *check*, made every 10 ms. A
    lease's guard renews it from the start, as `live_resource_lease` does."""
    client = MagicMock()
    client.is_live_resource_lease_active = AsyncMock(side_effect=check)
    client.has_live_resource_access = AsyncMock(side_effect=check)
    if kind == "access":
        guard = db_accessors.LiveResourceAccessGuard(
            client, "user-1", "org-1", "team-1", "execute"
        )
    else:
        guard = db_accessors.LiveResourceLeaseGuard(client, "lease-1")
    guard.check_interval = 0.01
    if window is not None:
        guard.unanswered_grace_seconds = window
    if kind == "lease":
        guard.start_heartbeat()
    return guard


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "window", "logged"),
    [
        (
            "lease",
            db_accessors.HEARTBEAT_FAILURE_GRACE_SECONDS,
            [
                "Live check of lease lease-1 failed: ConnectionError",
                "Live lease lease-1 was lost",
            ],
        ),
        (
            "access",
            db_accessors.ACCESS_CONFIRMATION_WINDOW_SECONDS,
            ["Live check of access to org-1/team-1 failed: ConnectionError"],
        ),
    ],
)
async def test_a_guard_rides_out_failed_checks_only_within_its_window(
    mocker, caplog, kind: str, window: float, logged: list[str]
) -> None:
    """Checks that fail rather than answer (the database manager briefly out of
    reach) don't stop work under a guard while its last good check is recent:
    a lease's database manager still holds the lease all that time, and work
    under an access guard goes on unconfirmed for at most 10 s. Once the last
    good check is older than that, the work is stopped, and why is logged."""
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

    guard = _guard(kind, check)
    working = asyncio.Event()

    async def work() -> None:
        working.set()
        await asyncio.Event().wait()

    run = asyncio.ensure_future(guard.run(work()))
    await asyncio.wait_for(working.wait(), 5)
    reachable = False
    clock[0] += window - 1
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

    for line in logged:
        assert line in caplog.text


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


def _watched_guard(kind: str, check: Callable[..., Awaitable[bool]]):
    """A guard of *kind* whose work a loop of checks watches, each *check*."""
    if kind == "access":
        return _guard("access", check)
    lease_db = MagicMock(
        is_agent_graph_attachment_lease_active=check,
        is_store_listing_version_delivery_lease_active=check,
        is_platform_link_lease_active=check,
    )
    guard_class = {
        "workflow attachment": db_accessors.AgentGraphAttachmentLeaseGuard,
        "store listing version": db_accessors.StoreListingVersionDeliveryLeaseGuard,
        "platform link": PlatformLinkLeaseGuard,
    }[kind]
    return guard_class(lease_db, "lease-1")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kind",
    ["workflow attachment", "store listing version", "platform link", "access"],
)
async def test_a_guard_returns_when_its_watchers_check_drops_the_cancel(
    kind: str,
) -> None:
    """The work ends while the loop watching it is mid-check, and that check
    drops the cancel that stops the loop, as a service RPC opening a
    connection does. The guard still returns: one that waited for the loop for
    ever kept its leases held, their transactions open."""
    check = DroppedCancel(armed=False)
    guard = _watched_guard(kind, check.call)

    async def work() -> str:
        check.armed = True
        await check.in_flight.wait()
        return "done"

    assert await asyncio.wait_for(guard.run(work()), 10) == "done"
    assert check.dropped


@pytest.mark.asyncio
async def test_a_lease_heartbeat_stops_when_its_check_drops_the_cancel() -> None:
    """Ending a lease stops its heartbeat, which may be mid-check, and waits
    for it (`end_live_lease`). A check that drops that cancel mustn't keep
    the heartbeat, and so whoever ends the lease, going."""
    check = DroppedCancel()
    guard = _guard("lease", check.call)
    await asyncio.wait_for(check.in_flight.wait(), 10)

    await asyncio.wait_for(guard.stop_heartbeat(), 10)

    assert check.dropped


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["lease", "access"])
async def test_a_guard_stops_work_whose_check_hangs_past_its_window(
    kind: str,
) -> None:
    """A check that neither answers nor fails (a database manager that hangs,
    or a client retrying for minutes) is given up on when the guard's window
    runs out, so the work is stopped rather than left unguarded: for a lease,
    before the database manager could let it go."""
    hanging = asyncio.Event()

    async def check(*_args) -> bool:
        if hanging.is_set():
            await asyncio.Event().wait()
        return True

    guard = _guard(kind, check, window=0.2)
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


GONE = LeaseHolder(instance="replica-1", address="10.0.0.5:8005")
FRESH = LeaseHolder(instance="replica-2", address="10.0.0.6:8005")


@pytest.mark.asyncio
async def test_a_lease_is_named_after_the_database_manager_that_will_hold_it(
    monkeypatch,
) -> None:
    """The lease's id names the replica holding it, so every later call about
    it (renewals, the release) is sent there."""
    client = MagicMock()
    client.acquire_live_resource_lease = AsyncMock(
        side_effect=lambda *_args, lease_id, **_kwargs: lease_id
    )
    _pin(monkeypatch, client, GONE)

    lease_id = await db_accessors.acquire_named_live_resource_lease(
        client, "user-1", "org-1", "team-1", "execute"
    )

    assert lease_holder.holder_of(lease_id) == GONE


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "misrouted",
    [WrongLeaseHolder("replica-1"), httpx.ConnectError("replica gone")],
    ids=["wrong-replica", "unreachable"],
)
async def test_a_holder_that_fails_is_dropped_and_the_acquire_tried_again(
    monkeypatch, misrouted: Exception
) -> None:
    """A replica that can't be reached, or turns out to be another, gets no
    more leases: the acquire asks which replica to use again and tries once
    more under a new name, and the first name is released."""
    names: list[str] = []

    async def acquire(*_args, lease_id: str, **_kwargs) -> str:
        names.append(lease_id)
        if len(names) == 1:
            raise misrouted
        return lease_id

    client = MagicMock()
    client.acquire_live_resource_lease = AsyncMock(side_effect=acquire)
    client.release_live_resource_lease = AsyncMock(return_value=False)
    client.live_lease_holder = AsyncMock(return_value=FRESH)
    _pin(monkeypatch, client, GONE)

    lease_id = await db_accessors.acquire_named_live_resource_lease(
        client, "user-1", "org-1", "team-1", "execute"
    )
    await asyncio.wait_for(asyncio.gather(*db_accessors._releases_in_flight), 5)

    assert [lease_holder.holder_of(name) for name in names] == [GONE, FRESH]
    assert lease_id == names[1]
    client.release_live_resource_lease.assert_awaited_once_with(names[0])


@pytest.mark.asyncio
async def test_an_acquire_refused_by_two_holders_fails(monkeypatch) -> None:
    """Only one more try: a second holder that fails too fails the acquire."""
    client = MagicMock()
    client.acquire_live_resource_lease = AsyncMock(
        side_effect=WrongLeaseHolder("replica")
    )
    client.release_live_resource_lease = AsyncMock(return_value=False)
    client.live_lease_holder = AsyncMock(return_value=FRESH)
    _pin(monkeypatch, client, GONE)

    with pytest.raises(WrongLeaseHolder):
        await db_accessors.acquire_named_live_resource_lease(
            client, "user-1", "org-1", "team-1", "execute"
        )
    await asyncio.wait_for(asyncio.gather(*db_accessors._releases_in_flight), 5)

    assert client.acquire_live_resource_lease.await_count == 2


def test_a_synchronous_acquire_tries_a_fresh_holder_once(monkeypatch) -> None:
    names: list[str] = []

    def acquire(*_args, lease_id: str, **_kwargs) -> str:
        names.append(lease_id)
        if len(names) == 1:
            raise httpx.ConnectError("replica gone")
        return lease_id

    client = MagicMock()
    client.acquire_live_resource_lease = MagicMock(side_effect=acquire)
    client.release_live_resource_lease = MagicMock(return_value=False)
    client.live_lease_holder = MagicMock(return_value=FRESH)
    _pin(monkeypatch, client, GONE)

    lease_id = db_accessors.acquire_named_live_resource_lease_sync(
        client, "user-1", "org-1", "team-1", "execute"
    )

    assert [lease_holder.holder_of(name) for name in names] == [GONE, FRESH]
    assert lease_id == names[1]
    client.release_live_resource_lease.assert_called_once_with(names[0])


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


def _pin(monkeypatch, client, holder) -> None:
    """*client*'s leases named after *holder* until a call to it fails."""
    monkeypatch.setattr(lease_holder, "_pins", {id(client): (holder, math.inf)})


@pytest.mark.asyncio
async def test_a_process_holding_leases_itself_keeps_its_pin_apart(
    monkeypatch,
) -> None:
    """A process can hold some leases itself and take others from the
    database manager, from threads without a connection: each lease client
    has its own pin, so neither names its leases after the other's holder."""
    monkeypatch.setattr(lease_holder, "_pins", {})
    here = MagicMock(live_lease_holder=AsyncMock(return_value=None))
    there = MagicMock(live_lease_holder=AsyncMock(return_value=FRESH))

    async def acquire(lease_id: str) -> str:
        return lease_id

    held_here = await db_accessors.acquire_named_lease(here, acquire, AsyncMock())
    held_there = await db_accessors.acquire_named_lease(there, acquire, AsyncMock())
    held_here_again = await db_accessors.acquire_named_lease(here, acquire, AsyncMock())

    assert lease_holder.holder_of(held_here) is None
    assert lease_holder.holder_of(held_there) == FRESH
    assert lease_holder.holder_of(held_here_again) is None
