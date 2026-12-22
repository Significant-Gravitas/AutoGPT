import asyncio
from unittest.mock import AsyncMock

import pytest

from backend.integrations.credential_lease import (
    CredentialLease,
    run_with_credential_lease_guard,
)
from backend.integrations.creds_manager_test import _provider_runtime_credentials
from backend.util.testing import DroppedCancel, cancel_left_running


@pytest.mark.asyncio
async def test_checkpoint_uses_existing_lock_without_reacquiring():
    credentials = _provider_runtime_credentials()
    updated = credentials.model_copy(update={"title": "refreshed"})
    lock = AsyncMock()
    lock.locked.return_value = True
    lock.owned.return_value = True
    lock.timeout = 60
    checkpoint = AsyncMock()
    lease = CredentialLease(credentials, lock, checkpoint)

    await lease.checkpoint(updated)

    checkpoint.assert_awaited_once_with(updated, lock)
    assert lease.credentials is updated


@pytest.mark.asyncio
async def test_checkpoint_fails_closed_after_lock_ownership_is_lost():
    credentials = _provider_runtime_credentials()
    lock = AsyncMock()
    lock.locked.return_value = True
    lock.owned.return_value = False
    checkpoint = AsyncMock()
    lease = CredentialLease(credentials, lock, checkpoint)

    with pytest.raises(RuntimeError, match="lease"):
        await lease.checkpoint(credentials)

    checkpoint.assert_not_awaited()


@pytest.mark.asyncio
async def test_release_stops_heartbeat_before_unlocking():
    credentials = _provider_runtime_credentials()
    lock = AsyncMock()
    lock.locked.return_value = True
    lock.owned.return_value = True
    lock.timeout = 0.03
    lock.extend.return_value = True
    lease = CredentialLease(credentials, lock, AsyncMock())

    lease.start_heartbeat()
    for _ in range(100):
        if lock.extend.await_count:
            break
        await asyncio.sleep(0.001)
    await lease.release()

    lock.extend.assert_awaited()
    lock.release.assert_awaited_once()


@pytest.mark.asyncio
async def test_release_unlocks_when_an_extension_drops_the_cancel():
    """release stops the heartbeat, and waits for it, before unlocking. An
    extension that drops that cancel, as redis-py's can on Python 3.11,
    mustn't keep the heartbeat, and so the lock, going."""
    credentials = _provider_runtime_credentials()
    extension = DroppedCancel()
    lock = AsyncMock()
    lock.locked.return_value = True
    lock.owned.return_value = True
    lock.timeout = 0.03
    lock.extend = extension.call
    lease = CredentialLease(credentials, lock, AsyncMock())

    lease.start_heartbeat()
    await asyncio.wait_for(extension.in_flight.wait(), 10)
    releasing = asyncio.create_task(lease.release())
    try:
        done, _ = await asyncio.wait([releasing], timeout=10)
    finally:
        await cancel_left_running(releasing)

    assert releasing in done
    assert extension.dropped
    lock.release.assert_awaited_once()


@pytest.mark.asyncio
async def test_oauth_handler_lease_heartbeats_during_long_runtime_use():
    credentials = _provider_runtime_credentials().model_copy(
        update={"refresh_strategy": "oauth_handler"}
    )
    lock = AsyncMock()
    lock.locked.return_value = True
    lock.owned.return_value = True
    lock.timeout = 0.03
    lock.extend.return_value = True
    lease = CredentialLease(credentials, lock, AsyncMock())

    lease.start_heartbeat()
    for _ in range(100):
        if lock.extend.await_count:
            break
        await asyncio.sleep(0.001)
    await lease.release()

    lock.extend.assert_awaited()
    lock.release.assert_awaited_once()


@pytest.mark.asyncio
async def test_wait_for_failure_reports_heartbeat_loss_immediately():
    credentials = _provider_runtime_credentials()
    lock = AsyncMock()
    lock.locked.return_value = True
    lock.owned.return_value = True
    lock.timeout = 0.03
    lock.extend.return_value = False
    lease = CredentialLease(credentials, lock, AsyncMock())

    lease.start_heartbeat()

    with pytest.raises(RuntimeError, match="heartbeat"):
        await asyncio.wait_for(lease.wait_for_failure(), timeout=10)
    with pytest.raises(RuntimeError, match="heartbeat"):
        await lease.validate()

    await lease.release()


@pytest.mark.asyncio
async def test_lease_guard_cancels_action_when_heartbeat_is_lost():
    credentials = _provider_runtime_credentials()
    lock = AsyncMock()
    lock.locked.return_value = True
    lock.owned.return_value = True
    lease = CredentialLease(credentials, lock, AsyncMock())
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def action() -> None:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    guarded = asyncio.create_task(run_with_credential_lease_guard(action(), [lease]))
    await started.wait()
    lease._heartbeat_error = RuntimeError("redis lease lost")
    lease._heartbeat_failed.set()

    with pytest.raises(RuntimeError, match="heartbeat"):
        await asyncio.wait_for(guarded, timeout=10)
    assert cancelled.is_set()


@pytest.mark.asyncio
async def test_delete_uses_owned_lock_and_prevents_later_checkpoint():
    credentials = _provider_runtime_credentials()
    lock = AsyncMock()
    lock.locked.return_value = True
    lock.owned.return_value = True
    checkpoint = AsyncMock()
    delete = AsyncMock()
    lease = CredentialLease(credentials, lock, checkpoint, delete)

    await lease.delete()
    await lease.delete()

    delete.assert_awaited_once_with(credentials, lock)
    with pytest.raises(RuntimeError, match="deleted"):
        await lease.checkpoint(credentials)
    checkpoint.assert_not_awaited()
