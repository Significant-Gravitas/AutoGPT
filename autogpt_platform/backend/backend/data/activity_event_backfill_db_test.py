"""The file-event backfill against Postgres: an event takes the org of the chat
its file was made in, or without one its owner's personal org, as
``create_activity_event`` gives a new event.

Needs only Postgres, so it connects Prisma itself.
"""

import uuid
from collections.abc import AsyncIterator

import pytest
import pytest_asyncio
from prisma.models import UserWorkspaceFile

from backend.data.activity_event_backfill import _backfill_batch
from backend.data.db import prisma
from backend.data.tenancy import tenancy_for_new_row
from backend.util.json import SafeJson


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    """A user with no personal org yet, so the backfill has to make one."""
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
    uid = f"backfill-{uuid.uuid4().hex[:12]}"
    await prisma.user.create(data={"id": uid, "email": f"{uid}@example.com"})
    try:
        yield uid
    finally:
        try:
            await prisma.user.delete_many(where={"id": uid})
            await prisma.organization.delete_many(
                where={"OR": [{"bootstrapUserId": uid}, {"slug": f"shared-{uid}"}]}
            )
        finally:
            if connected_here and prisma.is_connected():
                await prisma.disconnect()


@pytest.mark.asyncio(loop_scope="session")
async def test_an_event_takes_its_chats_org_or_else_the_personal_one(user_id):
    shared = await prisma.organization.create(
        data={"name": "Shared", "slug": f"shared-{user_id}"}
    )
    # A chat of the user's in an org is one they're an active member of.
    await prisma.orgmember.create(
        data={"orgId": shared.id, "userId": user_id, "status": "ACTIVE"}
    )
    chat = await prisma.chatsession.create(
        data={"userId": user_id, "organizationId": shared.id}
    )
    chat_without_org = await prisma.chatsession.create(data={"userId": user_id})
    files = await _agent_files(
        user_id,
        {
            "made in a chat": f"/sessions/{chat.id}/report.md",
            "made in a chat with no org": f"/sessions/{chat_without_org.id}/notes.md",
            "made in no chat": "/reports/weekly.md",
        },
    )

    assert await _backfill_batch(files, dry_run=False) == 3

    personal_org_id, _ = await tenancy_for_new_row(user_id, None)
    events = await prisma.activityevent.find_many(where={"userId": user_id})
    assert {event.title: event.organizationId for event in events} == {
        "made in a chat": shared.id,
        "made in a chat with no org": personal_org_id,
        "made in no chat": personal_org_id,
    }


@pytest.mark.asyncio(loop_scope="session")
async def test_a_dry_run_makes_no_personal_org(user_id):
    files = await _agent_files(user_id, {"made in no chat": "/reports/weekly.md"})

    assert await _backfill_batch(files, dry_run=True) == 1

    assert await prisma.activityevent.count(where={"userId": user_id}) == 0
    assert await prisma.orgmember.count(where={"userId": user_id}) == 0


async def _agent_files(user_id: str, paths: dict[str, str]) -> list[UserWorkspaceFile]:
    """Files an agent made in *user_id*'s workspace: each name at its path."""
    workspace = await prisma.userworkspace.create(data={"userId": user_id})
    for name, path in paths.items():
        await prisma.userworkspacefile.create(
            data={
                "workspaceId": workspace.id,
                "name": name,
                "path": path,
                "storagePath": f"local://{uuid.uuid4().hex}",
                "mimeType": "text/markdown",
                "sizeBytes": 12,
                "metadata": SafeJson({"origin": "agent-created"}),
            }
        )
    return await prisma.userworkspacefile.find_many(
        where={"workspaceId": workspace.id}, include={"Workspace": True}
    )
