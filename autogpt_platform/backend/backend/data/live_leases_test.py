"""The lease table every kind of live transaction lease shares
(`backend.data.live_leases`); each kind's body is tested in tenancy_test.py."""

import asyncio
from contextlib import asynccontextmanager

import pytest

from backend.data import live_leases
from backend.data.live_leases import LiveLeases


@pytest.mark.asyncio
async def test_a_lease_is_held_until_released_and_released_once():
    leases = LiveLeases()

    lease_id, result = await _acquire(leases)

    assert result == "held"
    assert leases.is_active(lease_id)
    assert await leases.release(lease_id) is True
    assert not leases.is_active(lease_id)
    assert await leases.release(lease_id) is False
    assert not live_leases.holders


@pytest.mark.asyncio
async def test_a_lease_whose_holder_ended_is_not_active():
    """A holder can end before its lease is recorded, as when its body fails
    the moment it is granted. The record left behind doesn't read as active."""
    leases = LiveLeases()
    lease_id, _ = await _acquire(leases)
    release, holder = leases.held[lease_id]
    holder.cancel()
    await asyncio.gather(holder, return_exceptions=True)
    leases.held[lease_id] = (release, holder)

    assert not leases.is_active(lease_id)
    leases.held.clear()


async def _acquire(leases: LiveLeases) -> tuple[str, str]:
    @asynccontextmanager
    async def held():
        yield "held"

    return await leases.acquire(
        held, timeout=5, task_name="test-lease", log_name="Test lease"
    )
