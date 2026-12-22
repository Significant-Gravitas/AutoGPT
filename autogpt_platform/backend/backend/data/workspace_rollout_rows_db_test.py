"""A workspace file or folder an older server writes while this release rolls
out, which knows no scope, is placed as data steps 1 and 2 place the rows that
were already there (the trigger migration 20261219120000_base_keys_and_views installs),
so this release's code finds it where it finds those: Postgres, the older
server's insert as it writes it, and the code's own reads."""

import uuid
from collections.abc import AsyncIterator

import pytest
import pytest_asyncio
from prisma.models import UserWorkspaceFile, UserWorkspaceFolder
from pydantic import BaseModel

from backend.api.features.orgs.team_plan_test_support import (
    Account,
    clean_up,
    make_account,
    make_team_org,
)
from backend.copilot.model import create_chat_session
from backend.data.db import execute_raw_with_schema, prisma
from backend.data.org_migration import personal_org_tenancy
from backend.data.workspace import (
    create_workspace_file,
    get_or_create_workspace,
    get_workspace_file_by_path,
)


class World(BaseModel):
    account: Account
    workspace_id: str
    scopes: dict[str, tuple[str, str | None]]
    chats: dict[str, str]


@pytest_asyncio.fixture(loop_scope="session")
async def world() -> AsyncIterator[World]:
    """A person with their personal organization and a team organization, a
    chat in each, and their workspace."""
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
    accounts: list[Account] = []
    try:
        account = await make_account("rollout-rows", "PRO")
        accounts.append(account)
        team_org, team = await make_team_org(account, None)
        scopes = {
            "personal": await personal_org_tenancy(account.user_id),
            "team": (team_org, team),
        }
        chats = {}
        for where, (org_id, team_id) in scopes.items():
            chat = await create_chat_session(
                account.user_id, dry_run=False, organization_id=org_id, team_id=team_id
            )
            chats[where] = chat.session_id
        workspace = await get_or_create_workspace(account.user_id)
        yield World(
            account=account, workspace_id=workspace.id, scopes=scopes, chats=chats
        )
    finally:
        try:
            await clean_up(accounts)
        finally:
            if connected_here and prisma.is_connected():
                await prisma.disconnect()


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("where", ["personal", "team"])
async def test_a_chat_file_an_older_server_writes_is_found_in_its_chats_scope(
    world: World, where: str
):
    path = f"/sessions/{world.chats[where]}/notes.txt"

    await _older_server_file(world.workspace_id, path)

    found = await get_workspace_file_by_path(
        world.workspace_id, path, *world.scopes[where]
    )
    assert found is not None, (
        "a file an older server writes during the rollout is found where the "
        "code looks for it"
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_a_skill_file_an_older_server_writes_is_found_in_the_personal_org(
    world: World,
):
    path = "/skills/weekly-report/SKILL.md"

    await _older_server_file(world.workspace_id, path)

    assert await get_workspace_file_by_path(
        world.workspace_id, path, *world.scopes["personal"]
    ), "a skill file an older server writes is where the code reads skills"


@pytest.mark.asyncio(loop_scope="session")
async def test_another_file_an_older_server_writes_is_found_in_the_personal_org(
    world: World,
):
    """An upload, or a run's file, from an older server goes where step 1 puts
    the ones already there: its owner's personal organization."""
    path = f"/uploads/{uuid.uuid4().hex[:8]}.txt"

    await _older_server_file(world.workspace_id, path)

    assert await get_workspace_file_by_path(
        world.workspace_id, path, *world.scopes["personal"]
    ), "a file an older server writes outside a chat is its owner's to find"
    assert not await get_workspace_file_by_path(
        world.workspace_id, path, *world.scopes["team"]
    ), "and never in an organization others share"


@pytest.mark.asyncio(loop_scope="session")
async def test_a_folder_an_older_server_makes_keeps_the_upload_put_in_it(
    world: World,
):
    """The folder goes to its owner's personal organization, with the file in
    it; a chat's file from another organization put in it goes to the top
    level of its own scope instead."""
    folder_id = str(uuid.uuid4())
    await execute_raw_with_schema(
        'INSERT INTO {schema_prefix}"UserWorkspaceFolder" '
        '(id, "workspaceId", name, "updatedAt") VALUES ($1, $2, $3, NOW())',
        folder_id,
        world.workspace_id,
        f"Folder {folder_id[:8]}",
    )
    upload = f"/uploads/{folder_id[:8]}/in-a-folder.txt"
    team_chat_file = f"/sessions/{world.chats['team']}/in-a-folder.txt"

    upload_id = await _older_server_file(world.workspace_id, upload, folder_id)
    chat_file_id = await _older_server_file(
        world.workspace_id, team_chat_file, folder_id
    )

    personal_org, personal_team = world.scopes["personal"]
    folder = await UserWorkspaceFolder.prisma().find_unique_or_raise(
        where={"id": folder_id}
    )
    assert (folder.organizationId, folder.teamId, folder.scopeResolved) == (
        personal_org,
        personal_team,
        True,
    )
    kept = await get_workspace_file_by_path(
        world.workspace_id, upload, personal_org, personal_team
    )
    assert kept is not None and kept.id == upload_id
    assert kept.folder_id == folder_id, "the upload stays in its folder"
    moved = await UserWorkspaceFile.prisma().find_unique_or_raise(
        where={"id": chat_file_id}
    )
    assert moved.folderId is None


@pytest.mark.asyncio(loop_scope="session")
async def test_a_row_that_names_its_organization_keeps_it(world: World):
    """An older server never names one; a writer that does chose the scope,
    and only the key is filled in."""
    org_id, team_id = world.scopes["team"]
    file_id = str(uuid.uuid4())
    path = f"/uploads/{file_id[:8]}.txt"
    await execute_raw_with_schema(
        'INSERT INTO {schema_prefix}"UserWorkspaceFile" '
        '(id, "workspaceId", name, path, "storagePath", "mimeType", "sizeBytes", '
        '"updatedAt", "organizationId", "teamId") '
        "VALUES ($1, $2, 'named.txt', $3, $4, 'text/plain', 1, NOW(), $5, $6)",
        file_id,
        world.workspace_id,
        path,
        f"local://{file_id}",
        org_id,
        team_id,
    )

    found = await get_workspace_file_by_path(world.workspace_id, path, org_id, team_id)
    assert found is not None and found.id == file_id


@pytest.mark.asyncio(loop_scope="session")
async def test_a_file_this_release_writes_stays_where_it_is_written(world: World):
    org_id, team_id = world.scopes["team"]
    path = "/reports/q4.txt"
    file_id = str(uuid.uuid4())

    await create_workspace_file(
        world.workspace_id,
        file_id,
        "q4.txt",
        path,
        f"local://{file_id}",
        "text/plain",
        1,
        organization_id=org_id,
        team_id=team_id,
    )

    row = await UserWorkspaceFile.prisma().find_unique_or_raise(where={"id": file_id})
    assert (row.organizationId, row.teamId, row.scopeKey, row.scopeResolved) == (
        org_id,
        team_id,
        f"{org_id}:{team_id}",
        True,
    )


async def _older_server_file(
    workspace_id: str, path: str, folder_id: str | None = None
) -> str:
    """A file as an older server inserts it: the columns it knows, no scope."""
    file_id = str(uuid.uuid4())
    await execute_raw_with_schema(
        'INSERT INTO {schema_prefix}"UserWorkspaceFile" '
        '(id, "workspaceId", name, path, "storagePath", "mimeType", "sizeBytes", '
        '"updatedAt", "folderId") '
        "VALUES ($1, $2, $3, $4, $5, 'text/plain', 1, NOW(), $6)",
        file_id,
        workspace_id,
        path.rsplit("/", 1)[-1],
        path,
        f"local://{file_id}",
        folder_id,
    )
    return file_id
