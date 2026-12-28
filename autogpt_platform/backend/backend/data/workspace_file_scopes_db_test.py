"""`get_workspace_file_scopes` against Postgres: where each of the user's live
files is, and nothing for a deleted file or another user's.

These tests need only Postgres, so they connect Prisma themselves.
"""

import uuid
from collections.abc import AsyncIterator

import pytest
import pytest_asyncio
from prisma.models import UserWorkspaceFile

from backend.data.db import prisma
from backend.data.workspace import get_workspace_file_scopes


@pytest_asyncio.fixture(loop_scope="session")
async def database() -> AsyncIterator[None]:
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
    try:
        yield
    finally:
        if connected_here and prisma.is_connected():
            await prisma.disconnect()


@pytest.mark.asyncio(loop_scope="session")
async def test_the_scopes_of_the_users_live_files_only(database: None) -> None:
    """A live file's organization and team, and none for a file made before
    organizations existed; nothing for a deleted file, another user's, or an
    id that isn't a file."""
    suffix = uuid.uuid4().hex[:8]
    owner, other = f"file-scopes-{suffix}", f"file-scopes-other-{suffix}"
    for user in (owner, other):
        await prisma.user.create(data={"id": user, "email": f"{user}@example.com"})
    org = await prisma.organization.create(
        data={"name": f"File scopes {suffix}", "slug": f"file-scopes-{suffix}"}
    )
    try:
        team = await prisma.team.create(data={"name": "Team", "orgId": org.id})
        for user in (owner, other):
            # A file's owner must be active where it lives.
            await prisma.orgmember.create(
                data={"orgId": org.id, "userId": user, "status": "ACTIVE"}
            )
            await prisma.teammember.create(
                data={"teamId": team.id, "userId": user, "status": "ACTIVE"}
            )
        mine = await prisma.userworkspace.create(data={"userId": owner})
        theirs = await prisma.userworkspace.create(data={"userId": other})
        live = await _file(mine.id, "live", org.id, team.id)
        untagged = await _file(mine.id, "untagged", None, None)
        deleted = await _file(mine.id, "deleted", org.id, team.id, deleted=True)
        others = await _file(theirs.id, "theirs", org.id, team.id)

        scopes = await get_workspace_file_scopes(
            owner, [live.id, untagged.id, deleted.id, others.id, str(uuid.uuid4())]
        )

        assert scopes == {live.id: (org.id, team.id), untagged.id: (None, None)}
    finally:
        await prisma.user.delete_many(where={"id": {"in": [owner, other]}})
        await prisma.organization.delete(where={"id": org.id})


async def _file(
    workspace_id: str,
    name: str,
    organization_id: str | None,
    team_id: str | None,
    *,
    deleted: bool = False,
) -> UserWorkspaceFile:
    return await prisma.userworkspacefile.create(
        data={
            "workspaceId": workspace_id,
            "name": f"{name}.txt",
            "path": f"/{name}.txt",
            "storagePath": f"local/{name}.txt",
            "mimeType": "text/plain",
            "sizeBytes": 1,
            "organizationId": organization_id,
            "teamId": team_id,
            "isDeleted": deleted,
        }
    )
