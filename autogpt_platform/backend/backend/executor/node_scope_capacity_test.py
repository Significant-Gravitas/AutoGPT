import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.data.db_accessors import LiveResourceAccessGuard, LiveResourceAccessRevoked


@pytest.mark.asyncio
async def test_scope_guard_cancels_running_work_when_membership_changes():
    started = asyncio.Event()
    cancelled = asyncio.Event()
    client = MagicMock()

    async def current_access(*_args):
        return not started.is_set()

    client.has_live_resource_access = AsyncMock(side_effect=current_access)
    guard = LiveResourceAccessGuard(client, "owner", "org", "team", "execute")
    guard.check_interval = 0.01

    async def action():
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    with pytest.raises(LiveResourceAccessRevoked, match="workspace_access_revoked"):
        await asyncio.wait_for(guard.run(action()), 10)
    assert cancelled.is_set()
    client.acquire_live_resource_lease.assert_not_called()
