"""A lease client's side of the live-lease switch: a service set to off names
its leases unheld and asks no replica for a holder, and a lease granted unheld
takes no renewal or release call (`backend.data.lease_mode`)."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.copilot.bot import bot_backend
from backend.copilot.bot.bot_backend import BotBackend
from backend.data import db_accessors, lease_holder
from backend.data.db_accessors import (
    AgentGraphAttachmentLeaseGuard,
    LiveResourceLeaseGuard,
    acquire_named_lease,
    acquire_named_lease_sync,
    agent_graph_attachment_lease,
    end_live_lease,
    release_live_lease,
    release_live_lease_sync,
)
from backend.data.lease_mode import is_unheld, new_unheld_lease_id, unheld_lease_id
from backend.platform_linking.chat import PlatformLinkLeaseGuard
from backend.util.settings import LiveLeaseMode

HELD = "lease-1"


@pytest.fixture
def unpinned(monkeypatch) -> None:
    """No client pinned yet, so a client that names its leases after a holder
    asks a database manager for one."""
    monkeypatch.setattr(lease_holder, "_pins", {})


@pytest.mark.usefixtures("unpinned")
@pytest.mark.parametrize(
    ("mode", "asks"),
    [
        (LiveLeaseMode.OFF, False),
        (LiveLeaseMode.TEAM_ORGS, True),
        (LiveLeaseMode.ALL, True),
    ],
)
async def test_only_a_service_set_to_off_names_its_leases_unheld(
    set_live_leases, mode, asks: bool
) -> None:
    set_live_leases(mode)
    lease_db = MagicMock(live_lease_holder=AsyncMock(return_value=None))
    acquire = AsyncMock(side_effect=lambda name: name)

    name = await acquire_named_lease(lease_db, acquire, AsyncMock())

    assert is_unheld(name) is not asks
    assert lease_db.live_lease_holder.await_count == int(asks)


@pytest.mark.usefixtures("unpinned")
@pytest.mark.parametrize(
    ("mode", "asks"), [(LiveLeaseMode.OFF, False), (LiveLeaseMode.ALL, True)]
)
def test_a_synchronous_service_set_to_off_names_its_leases_unheld(
    set_live_leases, mode, asks: bool
) -> None:
    set_live_leases(mode)
    lease_db = MagicMock(live_lease_holder=MagicMock(return_value=None))
    release = MagicMock()

    def refused(name: str) -> str:
        raise RuntimeError(f"refused {name}")

    with pytest.raises(RuntimeError, match="refused") as raised:
        acquire_named_lease_sync(lease_db, refused, release)

    name = str(raised.value).removeprefix("refused ")
    assert is_unheld(name) is not asks
    assert lease_db.live_lease_holder.call_count == int(asks)
    # A failed acquire releases its name, unless nothing could be held.
    assert release.call_count == int(asks)


@pytest.mark.parametrize(
    ("lease_id", "renewed"), [(new_unheld_lease_id(), False), (HELD, True)]
)
async def test_an_unheld_resource_lease_is_never_renewed_or_released_by_call(
    monkeypatch, lease_id: str, renewed: bool
) -> None:
    monkeypatch.setattr(LiveResourceLeaseGuard, "check_interval", 0.01)
    lease_db = MagicMock(
        is_live_resource_lease_active=AsyncMock(return_value=True),
        release_live_resource_lease=AsyncMock(return_value=True),
    )
    guard = LiveResourceLeaseGuard(lease_db, lease_id)
    guard.start_heartbeat()

    # Ten of its check intervals: a held lease is renewed all that time.
    assert await guard.run(_done_after(0.1)) == "done"
    assert await end_live_lease(guard, lease_db.release_live_resource_lease)

    assert bool(lease_db.is_live_resource_lease_active.await_count) is renewed
    assert lease_db.release_live_resource_lease.await_count == int(renewed)


async def test_work_under_an_unheld_resource_lease_is_neither_checked_nor_watched(
    monkeypatch,
) -> None:
    """Each run and each step goes straight to its action. That still runs in
    a task of its own, as under a held lease, so it never shares a request
    transaction its caller's task holds
    (`backend.data.tenancy.live_request_transaction`)."""
    lease_db = MagicMock(
        is_live_resource_lease_active=AsyncMock(side_effect=AssertionError("checked"))
    )
    guard = LiveResourceLeaseGuard(lease_db, new_unheld_lease_id())
    monkeypatch.setattr(
        guard, "_wait_for_loss", AsyncMock(side_effect=AssertionError("watched"))
    )

    async def task_it_ran_in() -> asyncio.Task | None:
        return asyncio.current_task()

    for ran_in in [
        await guard.run(task_it_ran_in()),
        await guard.run_step(task_it_ran_in()),
    ]:
        assert ran_in is not None and ran_in is not asyncio.current_task()


@pytest.mark.parametrize(
    ("lease_id", "called"), [(new_unheld_lease_id(), False), (HELD, True)]
)
async def test_releasing_an_unheld_lease_takes_no_call(lease_id: str, called: bool):
    """Every release goes through these two, async and sync."""
    release = AsyncMock(return_value=True)
    release_sync = MagicMock(return_value=True)

    assert await release_live_lease(release, lease_id)
    assert release_live_lease_sync(release_sync, lease_id)

    assert release.await_count == int(called)
    assert release_sync.call_count == int(called)


@pytest.mark.parametrize(
    ("lease_id", "polled"), [(new_unheld_lease_id(), False), (HELD, True)]
)
async def test_an_unheld_attachment_lease_is_never_polled(
    lease_id: str, polled: bool
) -> None:
    lease_db = MagicMock(
        is_agent_graph_attachment_lease_active=AsyncMock(return_value=True)
    )

    assert (
        await AgentGraphAttachmentLeaseGuard(lease_db, lease_id).run(_done_after(0.3))
        == "done"
    )

    assert bool(lease_db.is_agent_graph_attachment_lease_active.await_count) is polled


async def test_an_attachment_lease_names_its_orgs_and_takes_no_release_call(
    monkeypatch, set_live_leases
) -> None:
    set_live_leases(LiveLeaseMode.OFF)

    async def acquire(graph_ids, *, lease_id, organization_ids) -> str:
        return unheld_lease_id(lease_id)

    lease_db = MagicMock(
        acquire_agent_graph_attachment_lease=AsyncMock(side_effect=acquire),
        release_agent_graph_attachment_lease=AsyncMock(return_value=True),
    )
    monkeypatch.setattr(db_accessors, "credit_db", lambda: lease_db)

    async with agent_graph_attachment_lease(
        ["graph-1"], organization_ids=["org-1"]
    ) as guard:
        assert await guard.run(_done_after(0)) == "done"

    asked = lease_db.acquire_agent_graph_attachment_lease.await_args
    assert asked.kwargs["organization_ids"] == ["org-1"]
    assert is_unheld(asked.kwargs["lease_id"])
    lease_db.release_agent_graph_attachment_lease.assert_not_called()


async def test_the_bot_takes_no_call_for_an_unheld_platform_link_lease(
    monkeypatch,
) -> None:
    client = MagicMock(
        release_platform_link_lease=AsyncMock(return_value=True),
        is_platform_link_lease_active=AsyncMock(return_value=True),
    )
    monkeypatch.setattr(
        bot_backend, "get_platform_linking_manager_client", lambda: client
    )
    backend = BotBackend()
    lease_id = new_unheld_lease_id()

    assert await backend.is_platform_link_lease_active(lease_id)
    assert await backend.release_platform_link_lease(lease_id)
    client.is_platform_link_lease_active.assert_not_called()
    client.release_platform_link_lease.assert_not_called()

    assert await backend.release_platform_link_lease(HELD)
    client.release_platform_link_lease.assert_awaited_once_with(lease_id=HELD)


@pytest.mark.parametrize(
    ("lease_id", "polled"), [(new_unheld_lease_id(), False), (HELD, True)]
)
async def test_a_bot_chat_isnt_polled_under_an_unheld_platform_link_lease(
    lease_id: str, polled: bool
) -> None:
    link_db = MagicMock(is_platform_link_lease_active=AsyncMock(return_value=True))

    assert (
        await PlatformLinkLeaseGuard(link_db, lease_id).run(_done_after(0.3)) == "done"
    )

    assert bool(link_db.is_platform_link_lease_active.await_count) is polled


async def _done_after(seconds: float) -> str:
    await asyncio.sleep(seconds)
    return "done"
