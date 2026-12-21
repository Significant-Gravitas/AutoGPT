"""The workspace files and folders a user had before organizations stay theirs
to see after the upgrade, end to end: rows left as the release before this one
wrote them and the migration that adds the scope columns set them aside, data
step 1's own statements (20261219130000_data_step_1), and the real app's Files
page and download by ID, signed in as the owner and as another member of a team
organization the owner runs.

Step 1 places a chat's file with its chat (a chat in a personal organization
with no team counts as its default team's) and every other file and folder in
the owner's personal organization and its default team, which nobody else can
open; a file keeps its folder."""

import re
import uuid
from collections.abc import AsyncIterator

import httpx
import pytest
import pytest_asyncio
from autogpt_libs.auth import get_user_id
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from pydantic import BaseModel

from backend.api.features.orgs.team_plan_test_support import (
    Account,
    clean_up,
    make_account,
    make_team_org,
)
from backend.api.rest_api import app
from backend.copilot.model import create_chat_session
from backend.data.db import prisma
from backend.data.org_migration import personal_org_tenancy
from backend.data.workspace import get_or_create_workspace
from backend.util.testing import migration_sql, sql_statements
from backend.util.workspace import WorkspaceManager
from backend.util.workspace_storage import LocalWorkspaceStorage

# The kinds of file a user had before organizations, each with its content.
KINDS = {
    "an upload at the top level": b"top level",
    "an upload in a folder": b"in a folder",
    "a file from a run started outside a chat": b"run output",
    "a chat's file, its chat with no team": b"chat file",
}


class World(BaseModel):
    owner: Account
    member: Account
    team_org_id: str
    workspace_id: str
    folder_id: str
    files: dict[str, str]


@pytest_asyncio.fixture(loop_scope="session")
async def world(mocker, tmp_path) -> AsyncIterator[World]:
    """An owner whose workspace holds one file of each kind, and a folder,
    left as the release before this one left them, and a team organization the
    owner runs with another member in it."""
    storage = LocalWorkspaceStorage(str(tmp_path))
    for where in ("backend.util.workspace", "backend.api.features.workspace.routes"):
        mocker.patch(f"{where}.get_workspace_storage", return_value=storage)
    mocker.patch("backend.util.workspace.scan_content_safe")
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
    accounts: list[Account] = []
    try:
        owner = await make_account("step-1-files", "PRO")
        member = await make_account("step-1-files-member", "PRO")
        accounts += [owner, member]
        team_org_id, _ = await make_team_org(owner, None, member)
        personal_org, personal_team = await personal_org_tenancy(owner.user_id)
        workspace = await get_or_create_workspace(owner.user_id)
        manager = WorkspaceManager(
            owner.user_id,
            workspace.id,
            organization_id=personal_org,
            team_id=personal_team,
        )
        chat = await create_chat_session(
            owner.user_id,
            dry_run=False,
            organization_id=personal_org,
            team_id=personal_team,
        )
        folder_id = str(uuid.uuid4())
        await _without_personal_team_normalizing(
            "UserWorkspaceFolder",
            'INSERT INTO "UserWorkspaceFolder" '
            '(id, "workspaceId", name, "updatedAt", "scopeKey", "scopeResolved") '
            "VALUES ($1, $2, 'Notes', NOW(), '__legacy_quarantine__', false)",
            folder_id,
            workspace.id,
        )
        paths = {
            "an upload at the top level": ("/report.txt", None, None),
            "an upload in a folder": ("/notes.txt", folder_id, None),
            "a file from a run started outside a chat": ("/output.txt", None, None),
            "a chat's file, its chat with no team": (
                f"/sessions/{chat.session_id}/draft.txt",
                None,
                personal_org,
            ),
        }
        files = {}
        for kind, (path, in_folder, organization_id) in paths.items():
            written = await manager.write_file(KINDS[kind], f"{uuid.uuid4().hex}.txt")
            await _as_the_previous_release_left_it(
                written.id, path, in_folder, organization_id
            )
            files[kind] = written.id
        await _without_personal_team_normalizing(
            "ChatSession",
            'UPDATE "ChatSession" SET "teamId" = NULL WHERE id = $1',
            chat.session_id,
        )
        yield World(
            owner=owner,
            member=member,
            team_org_id=team_org_id,
            workspace_id=workspace.id,
            folder_id=folder_id,
            files=files,
        )
    finally:
        try:
            await clean_up(accounts)
        finally:
            if connected_here and prisma.is_connected():
                await prisma.disconnect()


@pytest_asyncio.fixture(loop_scope="session")
async def client(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[httpx.AsyncClient]:
    # Organizations on, so the member can name the team organization.
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    previous = dict(app.dependency_overrides)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c
    app.dependency_overrides.clear()
    app.dependency_overrides.update(previous)


@pytest.mark.asyncio(loop_scope="session")
async def test_files_from_before_organizations_stay_their_owners_to_see(
    world: World, client: httpx.AsyncClient
):
    await _run_data_step_1_on(world.workspace_id)

    _sign_in(world.owner)
    listed = await client.get("/api/workspace/files")
    assert listed.status_code == 200, listed.text
    assert {f["id"] for f in listed.json()["files"]} >= set(
        world.files.values()
    ), "every file the owner had is on their Files page"
    in_folder = await client.get(
        "/api/workspace/files", params={"folder_id": world.folder_id}
    )
    assert in_folder.status_code == 200, in_folder.text
    assert [f["id"] for f in in_folder.json()["files"]] == [
        world.files["an upload in a folder"]
    ], "the file in a folder is still in it"
    for kind, file_id in world.files.items():
        opened = await client.get(f"/api/workspace/files/{file_id}/download")
        assert (opened.status_code, opened.content) == (200, KINDS[kind]), kind

    _sign_in(world.member)
    in_their_org = {"X-Org-Id": world.team_org_id}
    theirs = await client.get("/api/workspace/files", headers=in_their_org)
    assert theirs.status_code == 200, theirs.text
    assert not {f["id"] for f in theirs.json()["files"]} & set(world.files.values())
    for kind, file_id in world.files.items():
        opened = await client.get(
            f"/api/workspace/files/{file_id}/download", headers=in_their_org
        )
        assert (
            opened.status_code == 404
        ), f"{kind}: another member of the owner's team organization can't open it"


async def _as_the_previous_release_left_it(
    file_id: str, path: str, folder_id: str | None, organization_id: str | None
) -> None:
    """The file at *path*, as the release before this one wrote it (in
    *organization_id* with no team, or in none) and the scope columns'
    migration set it aside."""
    await _without_personal_team_normalizing(
        "UserWorkspaceFile",
        'UPDATE "UserWorkspaceFile" SET path = $2, "folderId" = $3, '
        '"organizationId" = $4, "teamId" = NULL, "sessionId" = NULL, '
        '"scopeResolved" = false, "scopeKey" = \'__legacy_quarantine__\' '
        "WHERE id = $1",
        file_id,
        path,
        folder_id,
        organization_id,
    )


# The workspace guards of release D (20261222120202_tenancy_guards), which
# refuse a row left unplaced and keep a placed row's scope as it is.
_WORKSPACE_GUARDS = {
    "UserWorkspaceFile": "enforce_workspace_artifact_scope",
    "UserWorkspaceFolder": "enforce_workspace_folder_scope",
}


async def _without_personal_team_normalizing(table: str, sql: str, *args) -> None:
    """Run *sql* without data step 2's trigger, which sends a personal
    organization's write that names no team to its default team, as rows from
    before that step can be, and without the workspace guards, which came
    later still."""
    triggers = ["a0_normalize_personal_team"]
    if table in _WORKSPACE_GUARDS:
        triggers.append(_WORKSPACE_GUARDS[table])
    async with prisma.tx() as tx:
        for trigger in triggers:
            await tx.execute_raw(f'ALTER TABLE "{table}" DISABLE TRIGGER {trigger}')
        await tx.execute_raw(sql, *args)
        for trigger in triggers:
            await tx.execute_raw(f'ALTER TABLE "{table}" ENABLE TRIGGER {trigger}')


async def _run_data_step_1_on(workspace_id: str) -> None:
    """Data step 1's workspace placement, its own statements, on this one
    workspace: the shard's database is shared. Each statement ends in a WHERE
    on the row it updates, without a top-level OR, so one more condition
    narrows it."""
    sql = migration_sql("20261219130000_data_step_1")
    start = sql.index("-- From 20260826180000_scope_workspace_artifacts")
    end = sql.index("-- From ", start + 1)
    statements = sql_statements(sql[start:end])
    assert statements
    # It ran before the workspace guards stood.
    async with prisma.tx() as tx:
        for table, trigger in _WORKSPACE_GUARDS.items():
            await tx.execute_raw(f'ALTER TABLE "{table}" DISABLE TRIGGER {trigger}')
        for statement in statements:
            target = re.search(
                r'UPDATE "UserWorkspace(?:File|Folder)" (\w+)\s+SET', statement
            )
            assert target is not None, statement
            await tx.execute_raw(
                f'{statement} AND {target.group(1)}."workspaceId" = $1', workspace_id
            )
        for table, trigger in _WORKSPACE_GUARDS.items():
            await tx.execute_raw(f'ALTER TABLE "{table}" ENABLE TRIGGER {trigger}')


def _sign_in(account: Account) -> None:
    app.dependency_overrides[get_jwt_payload] = lambda: {
        "sub": account.user_id,
        "role": "user",
        "email": account.email,
    }
    app.dependency_overrides[get_user_id] = lambda: account.user_id
