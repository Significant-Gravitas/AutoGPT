"""Whose queued chat turns a change to an organization's plan gives another
look (``list_chat_session_users_by_status``), read from the database.

It needs only Postgres, so it connects Prisma itself.
"""

import uuid
from collections.abc import AsyncIterator

import pytest
import pytest_asyncio
from pydantic import BaseModel

from backend.copilot.db import list_chat_session_users_by_status
from backend.copilot.model import CHAT_STATUS_IDLE, CHAT_STATUS_QUEUED
from backend.data.db import prisma


class World(BaseModel):
    org_id: str
    another_org_id: str
    users: list[str]


@pytest_asyncio.fixture(loop_scope="session")
async def world() -> AsyncIterator[World]:
    """Two organizations and three people active in both, all removed with
    their chats afterwards."""
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
    suffix = uuid.uuid4().hex[:8]
    orgs = [
        await prisma.organization.create(
            data={"name": f"Queue {name} {suffix}", "slug": f"queue-{name}-{suffix}"}
        )
        for name in ("one", "another")
    ]
    users = [str(uuid.uuid4()) for _ in range(3)]
    try:
        for user_id in users:
            await prisma.user.create(
                data={"id": user_id, "email": f"queued-{user_id}@example.com"}
            )
            for org in orgs:
                await prisma.orgmember.create(
                    data={"orgId": org.id, "userId": user_id, "status": "ACTIVE"}
                )
        yield World(org_id=orgs[0].id, another_org_id=orgs[1].id, users=users)
    finally:
        await prisma.chatsession.delete_many(where={"userId": {"in": users}})
        await prisma.organization.delete_many(
            where={"id": {"in": [org.id for org in orgs]}}
        )
        await prisma.user.delete_many(where={"id": {"in": users}})
        if connected_here:
            await prisma.disconnect()


@pytest.mark.asyncio(loop_scope="session")
async def test_each_user_with_a_queued_chat_in_the_org_is_listed_once(world: World):
    two_queued, one_queued, none_here = world.users
    for user_id, chat_org_id, status in [
        (two_queued, world.org_id, CHAT_STATUS_QUEUED),
        (two_queued, world.org_id, CHAT_STATUS_QUEUED),
        (one_queued, world.org_id, CHAT_STATUS_QUEUED),
        (none_here, world.org_id, CHAT_STATUS_IDLE),
        (none_here, world.another_org_id, CHAT_STATUS_QUEUED),
    ]:
        await prisma.chatsession.create(
            data={
                "userId": user_id,
                "organizationId": chat_org_id,
                "chatStatus": status,
            }
        )

    listed = await list_chat_session_users_by_status(
        organization_id=world.org_id, status=CHAT_STATUS_QUEUED
    )

    assert sorted(listed) == sorted([two_queued, one_queued])
