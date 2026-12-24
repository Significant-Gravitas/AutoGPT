"""A turn runs under checks of its user's access, here against the real
membership tables: a removal lands at once and stops the turn."""

import asyncio
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from backend.api.features.orgs.db import create_org
from backend.copilot.executor.processor import _guard_stream_with_live_access
from backend.data.db import prisma
from backend.data.db_accessors import (
    LiveResourceAccessGuard,
    LiveResourceAccessRevoked,
)
from backend.data.tenancy import has_live_resource_access


@pytest.mark.integration
@pytest.mark.asyncio(loop_scope="session")
async def test_a_removal_lands_while_a_turn_waits_on_the_model_and_stops_it(
    server, mocker
):
    """Removing the user from the team commits at once, rather than waiting
    for the turn; the turn's next check stops it before it asks the model for
    more; and the check a write of the turn's would make after that is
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
        assert not await has_live_resource_access(member_id, org_id, team_id, "execute")
    finally:
        if step is not None:
            step.cancel()
            await asyncio.gather(step, return_exceptions=True)
        await turn.aclose()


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
