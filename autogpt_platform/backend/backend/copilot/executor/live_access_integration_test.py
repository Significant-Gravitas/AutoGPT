"""A turn runs under checks of its user's access, not a lease, here against
the real membership tables: a removal lands at once and stops the turn, and a
turn waiting on the model holds no lease slot, however long it waits."""

import asyncio
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from backend.api.features.orgs.db import create_org
from backend.copilot.executor.processor import _guard_stream_with_live_access
from backend.data import tenancy
from backend.data.db import prisma
from backend.data.db_accessors import (
    LiveResourceAccessGuard,
    LiveResourceAccessRevoked,
)
from backend.data.tenancy import (
    LIVE_TRANSACTION_LEASE_CLASS_LIMIT,
    acquire_live_resource_lease,
    connect_live_transaction_lease_database,
    disconnect_live_transaction_lease_database,
    is_live_transaction_lease_database_connected,
    release_live_resource_lease,
)


@pytest.mark.integration
@pytest.mark.asyncio(loop_scope="session")
async def test_a_removal_lands_while_a_turn_waits_on_the_model_and_stops_it(
    server, mocker
):
    """Removing the user from the team commits at once, rather than waiting
    for the turn; the turn's next check stops it before it asks the model for
    more; and a lease the turn would take for a write after that is
    refused."""
    member_id, org_id, team_id = await _team_member("turn-removal")
    mocker.patch.object(LiveResourceAccessGuard, "check_interval", 0.05)
    first_event = MagicMock()
    waiting = asyncio.Event()
    asked_again = False

    async def model():
        nonlocal asked_again
        yield first_event
        waiting.set()
        await asyncio.Event().wait()
        asked_again = True
        yield MagicMock()

    turn = _guard_stream_with_live_access(model(), member_id, org_id, team_id)
    step: asyncio.Future | None = None
    lease_client_was_connected = is_live_transaction_lease_database_connected()
    await connect_live_transaction_lease_database()
    try:
        assert await anext(turn) is first_event
        step = asyncio.ensure_future(anext(turn))
        await asyncio.wait_for(waiting.wait(), 10)

        await asyncio.wait_for(
            prisma.teammember.update(
                where={"teamId_userId": {"teamId": team_id, "userId": member_id}},
                data={"status": "SUSPENDED"},
            ),
            timeout=5,
        )

        with pytest.raises(LiveResourceAccessRevoked, match="workspace_access_revoked"):
            await asyncio.wait_for(step, 10)
        assert not asked_again
        assert (
            await acquire_live_resource_lease(member_id, org_id, team_id, "execute")
            is None
        )
    finally:
        if step is not None:
            step.cancel()
            await asyncio.gather(step, return_exceptions=True)
        await turn.aclose()
        if not lease_client_was_connected:
            await disconnect_live_transaction_lease_database()


@pytest.mark.integration
@pytest.mark.asyncio(loop_scope="session")
async def test_turns_waiting_on_the_model_leave_every_lease_slot_free(server, mocker):
    """Three turns waiting on the model at once hold none of the lease slots,
    so the writes that need a lease get every one of them without waiting."""
    member_id, org_id, team_id = await _team_member("turn-slots")
    mocker.patch.object(LiveResourceAccessGuard, "check_interval", 0.05)
    waiting = asyncio.Barrier(LIVE_TRANSACTION_LEASE_CLASS_LIMIT + 1)
    answer = asyncio.Event()

    async def model():
        await waiting.wait()
        await answer.wait()
        yield MagicMock()

    turns = [
        _guard_stream_with_live_access(model(), member_id, org_id, team_id)
        for _ in range(LIVE_TRANSACTION_LEASE_CLASS_LIMIT)
    ]
    steps = [asyncio.ensure_future(anext(turn)) for turn in turns]
    leases: list[str | None] = []
    lease_client_was_connected = is_live_transaction_lease_database_connected()
    await connect_live_transaction_lease_database()
    try:
        await asyncio.wait_for(waiting.wait(), 10)
        assert not tenancy._live_transaction_lease_holders

        leases = list(
            await asyncio.wait_for(
                asyncio.gather(
                    *(
                        acquire_live_resource_lease(
                            member_id, org_id, team_id, "execute"
                        )
                        for _ in range(LIVE_TRANSACTION_LEASE_CLASS_LIMIT)
                    )
                ),
                10,
            )
        )
        assert all(lease is not None for lease in leases)

        answer.set()
        events = await asyncio.wait_for(asyncio.gather(*steps), 10)
        assert len(events) == LIVE_TRANSACTION_LEASE_CLASS_LIMIT
    finally:
        answer.set()
        await asyncio.gather(
            *(release_live_resource_lease(lease) for lease in leases if lease)
        )
        for step in steps:
            step.cancel()
        await asyncio.gather(*steps, return_exceptions=True)
        for turn in turns:
            await turn.aclose()
        if not lease_client_was_connected:
            await disconnect_live_transaction_lease_database()


@pytest.mark.integration
@pytest.mark.asyncio(loop_scope="session")
async def test_a_turn_that_waits_past_a_leases_time_limit_goes_on(server, mocker):
    """A lease ends at its time limit; a turn holds none, so waiting on the
    model for longer than that doesn't cut it short."""
    member_id, org_id, team_id = await _team_member("turn-limit")
    mocker.patch.object(tenancy, "LIVE_RESOURCE_LEASE_TIMEOUT_SECONDS", 0.2)
    mocker.patch.object(LiveResourceAccessGuard, "check_interval", 0.05)
    answer = MagicMock()

    async def model():
        await asyncio.sleep(1)
        yield answer

    turn = _guard_stream_with_live_access(model(), member_id, org_id, team_id)
    lease_client_was_connected = is_live_transaction_lease_database_connected()
    await connect_live_transaction_lease_database()
    try:
        assert await asyncio.wait_for(anext(turn), 10) is answer
    finally:
        await turn.aclose()
        if not lease_client_was_connected:
            await disconnect_live_transaction_lease_database()


async def _team_member(prefix: str) -> tuple[str, str, str]:
    """A user who is an active member of an organization's default team:
    their id, the organization's and the team's."""
    owner_id = f"{prefix}-owner-{uuid4()}"
    member_id = f"{prefix}-member-{uuid4()}"
    for user_id in (owner_id, member_id):
        await prisma.user.create(
            data={"id": user_id, "email": f"{user_id}@example.com"}
        )
    org = await create_org(prefix, f"{prefix}-{uuid4()}", owner_id)
    team = await prisma.team.find_first(where={"orgId": org.id, "isDefault": True})
    assert team is not None
    await prisma.orgmember.create(
        data={"orgId": org.id, "userId": member_id, "status": "ACTIVE"}
    )
    await prisma.teammember.create(
        data={"teamId": team.id, "userId": member_id, "status": "ACTIVE"}
    )
    return member_id, org.id, team.id
