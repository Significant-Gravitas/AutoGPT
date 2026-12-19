import asyncio
from unittest.mock import AsyncMock

import pytest

from backend.copilot import desktop_browser as driver
from backend.copilot.desktop_browser_test import _LockRedis
from backend.integrations.credential_lease import CredentialLease
from backend.integrations.creds_manager_test import _provider_runtime_credentials
from backend.util import tasks
from backend.util.tasks import stop_tasks


@pytest.mark.asyncio
async def test_a_call_cancelled_while_its_renewer_stops_still_frees_the_box(
    monkeypatch,
):
    redis = _LockRedis()
    monkeypatch.setattr(driver, "get_redis_async", AsyncMock(return_value=redis))

    async def call() -> None:
        async with driver.call_lock("sb-1", driver.LOCK_HOLD_SECONDS):
            _cancel_soon()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.create_task(call())

    assert redis.data == {}


@pytest.mark.asyncio
async def test_a_release_cancelled_while_its_heartbeat_stops_still_releases():
    lock = AsyncMock()
    lock.locked.return_value = True
    lock.owned.return_value = True
    lock.timeout = 60
    lease = CredentialLease(_provider_runtime_credentials(), lock, AsyncMock())
    lease.start_heartbeat()
    await asyncio.sleep(0)

    async def release() -> None:
        _cancel_soon()
        await lease.release()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.create_task(release())

    lock.release.assert_awaited_once()


@pytest.mark.asyncio
async def test_an_outer_stop_does_not_abandon_a_task_that_lost_its_cancel(
    monkeypatch,
):
    """Nested stops with one interval: the outer re-cancel lands inside the
    inner stop first, as on 3.11 at websocket -> relay pumps."""
    monkeypatch.setattr(tasks, "CANCELS_CAN_BE_LOST", True)

    async def loses_its_first_cancel() -> None:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            pass
        await asyncio.Event().wait()

    inner = asyncio.create_task(loses_its_first_cancel())

    async def outer() -> None:
        try:
            await asyncio.Event().wait()
        finally:
            await stop_tasks([inner], again_after_s=0.05)

    outer_task = asyncio.create_task(outer())
    await asyncio.sleep(0)
    async with asyncio.timeout(5):
        await stop_tasks([outer_task], again_after_s=0.05)
        await asyncio.wait({inner}, timeout=1)

    try:
        assert inner.done()
    finally:
        inner.cancel()


def _cancel_soon() -> None:
    """Cancel the running task at its next suspension: inside the stop."""
    task = asyncio.current_task()
    assert task is not None
    asyncio.get_running_loop().call_soon(task.cancel)
