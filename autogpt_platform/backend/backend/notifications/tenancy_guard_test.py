import asyncio
from unittest.mock import AsyncMock, MagicMock, call

import pytest

from backend.data.db_accessors import (
    LiveResourceAccessGuard,
    LiveResourceAccessRevoked,
)
from backend.data.notifications import NotificationScope
from backend.notifications import tenancy as notification_tenancy
from backend.notifications.tenancy import authorized_notification_scopes

_TEAM_SCOPE = NotificationScope(organization_id="org-1", team_id="team-1")


def _guard(client: MagicMock) -> LiveResourceAccessGuard:
    guard = LiveResourceAccessGuard(client, "user-1", "org-1", "team-1", "execute")
    guard.check_interval = 0.01
    return guard


@pytest.mark.asyncio
async def test_a_refused_guard_never_starts_the_protected_action() -> None:
    client = MagicMock()
    client.has_live_resource_access = AsyncMock(return_value=False)
    guard = _guard(client)
    started = False

    async def action() -> None:
        nonlocal started
        started = True

    with pytest.raises(LiveResourceAccessRevoked):
        await guard.run(action())

    assert started is False


@pytest.mark.asyncio
async def test_guard_cancels_action_when_access_is_lost() -> None:
    client = MagicMock()
    client.has_live_resource_access = AsyncMock(side_effect=[True, False])
    guard = _guard(client)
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
async def test_notification_scopes_are_those_whose_access_stands(mocker) -> None:
    """Each organization's scope is read once, a plain check that holds
    nothing: one whose access is gone is dropped, and a scope with no
    organization is kept unasked."""
    elsewhere = NotificationScope(organization_id="org-2", team_id=None)
    personal = NotificationScope(organization_id=None, team_id=None)
    client = MagicMock(
        has_live_resource_access=AsyncMock(
            side_effect=lambda _user, org, _team, _access: org == "org-1"
        )
    )
    mocker.patch.object(
        notification_tenancy, "get_database_manager_async_client", return_value=client
    )

    scopes = await authorized_notification_scopes(
        "user-1", [_TEAM_SCOPE, elsewhere, personal]
    )

    assert scopes == [personal, _TEAM_SCOPE]
    assert client.has_live_resource_access.await_args_list == [
        call("user-1", "org-1", "team-1", "execute"),
        call("user-1", "org-2", None, "execute"),
    ]


@pytest.mark.asyncio
async def test_scopes_with_no_organization_ask_nothing(mocker) -> None:
    personal = NotificationScope(organization_id=None, team_id=None)
    get_client = mocker.patch.object(
        notification_tenancy, "get_database_manager_async_client"
    )

    assert await authorized_notification_scopes("user-1", [personal]) == [personal]

    get_client.assert_not_called()
