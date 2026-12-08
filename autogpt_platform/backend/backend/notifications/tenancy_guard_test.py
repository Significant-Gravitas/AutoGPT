import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.data.db_accessors import LiveResourceAccessRevoked, LiveResourceLeaseGuard
from backend.data.notifications import NotificationScope
from backend.notifications import tenancy as notification_tenancy
from backend.notifications.tenancy import authorized_notification_scopes

_TEAM_SCOPE = NotificationScope(organization_id="org-1", team_id="team-1")


@pytest.mark.asyncio
async def test_inactive_guard_never_starts_the_protected_action() -> None:
    client = MagicMock()
    client.is_live_resource_lease_active = AsyncMock(return_value=False)
    guard = LiveResourceLeaseGuard(client, "lease-1")
    started = False

    async def action() -> None:
        nonlocal started
        started = True

    with pytest.raises(LiveResourceAccessRevoked):
        await guard.run(action())

    assert started is False


@pytest.mark.asyncio
async def test_guard_cancels_action_when_lease_is_lost() -> None:
    client = MagicMock()
    client.is_live_resource_lease_active = AsyncMock(side_effect=[True, False])
    guard = LiveResourceLeaseGuard(client, "lease-1")
    cancelled = asyncio.Event()

    async def action() -> None:
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    with pytest.raises(LiveResourceAccessRevoked):
        await guard.run(action())

    assert cancelled.is_set()


@pytest.mark.asyncio
async def test_notification_scopes_renew_their_lease_until_they_end(mocker) -> None:
    """A caller uses the scopes for as long as it holds them, so their lease is
    renewed all that time, and released once when they end."""
    mocker.patch.object(LiveResourceLeaseGuard, "check_interval", 0.01)
    client = _scopes_client(released=True)
    mocker.patch.object(
        notification_tenancy, "get_database_manager_async_client", return_value=client
    )
    renewals = client.is_live_resource_lease_active

    async with authorized_notification_scopes("user-1", [_TEAM_SCOPE]) as (
        scopes,
        guards,
    ):
        assert scopes == [_TEAM_SCOPE]
        assert len(guards) == 1
        for _ in range(500):
            if renewals.await_count >= 3:
                break
            await asyncio.sleep(0.01)
        assert renewals.await_count >= 3
    renewed = renewals.await_count
    await asyncio.sleep(0.05)

    assert renewals.await_count == renewed
    client.release_live_resource_lease.assert_awaited_once_with("lease-1")


@pytest.mark.asyncio
async def test_notification_scopes_whose_lease_was_lost_raise_as_they_end(
    mocker,
) -> None:
    client = _scopes_client(released=False)
    mocker.patch.object(
        notification_tenancy, "get_database_manager_async_client", return_value=client
    )

    with pytest.raises(LiveResourceAccessRevoked, match="notification_lease_lost"):
        async with authorized_notification_scopes("user-1", [_TEAM_SCOPE]):
            pass

    client.release_live_resource_lease.assert_awaited_once_with("lease-1")


def _scopes_client(*, released: bool) -> MagicMock:
    client = MagicMock()
    client.acquire_live_resource_scopes_lease = AsyncMock(
        return_value=("lease-1", [("org-1", "team-1")])
    )
    client.is_live_resource_lease_active = AsyncMock(return_value=True)
    client.release_live_resource_lease = AsyncMock(return_value=released)
    return client
