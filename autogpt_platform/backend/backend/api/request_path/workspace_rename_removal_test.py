"""Renaming a workspace file takes the scope's barrier around its write, end
to end through the real app: a member's removal waits for a rename already
under way, and a removal that lands first refuses the rename, which leaves
the file as it was.
"""

import asyncio
import uuid

import httpx
import pytest
import pytest_asyncio
from prisma.models import UserWorkspaceFile

from backend.api.features.workspace import routes as workspace_routes
from backend.api.request_path.conftest import Account, Accounts, waiting_on
from backend.data.db import prisma
from backend.data.workspace import get_or_create_workspace
from backend.util.testing import cancel_left_running

pytestmark = pytest.mark.asyncio(loop_scope="session")

# Far above anything here takes, so a wrong answer fails rather than hangs.
WAIT = 20


class _TeamFile:
    def __init__(self, member: Account, org_id: str, team_id: str, file_id: str):
        self.member = member
        self.org_id = org_id
        self.team_id = team_id
        self.file_id = file_id

    def rename(self, api: httpx.AsyncClient, name: str):
        return api.patch(
            f"/api/workspace/files/{self.file_id}",
            json={"name": name},
            headers=self.member.headers(self.org_id, self.team_id),
        )

    async def remove_member(self) -> None:
        await prisma.teammember.update(
            where={
                "teamId_userId": {"teamId": self.team_id, "userId": self.member.user_id}
            },
            data={"status": "SUSPENDED"},
        )

    async def name(self) -> str:
        row = await UserWorkspaceFile.prisma().find_unique_or_raise(
            where={"id": self.file_id}
        )
        return row.name


@pytest.fixture(autouse=True)
def organizations_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")


@pytest_asyncio.fixture(loop_scope="session")
async def team_file(accounts: Accounts) -> _TeamFile:
    """A file a member keeps in their team of a team organization."""
    owner, member = await accounts.personal(), await accounts.personal()
    org_id, team_id = await accounts.team_org(owner)
    await accounts.join(member, org_id, team_id)
    workspace = await get_or_create_workspace(member.user_id)
    file = await UserWorkspaceFile.prisma().create(
        data={
            "workspaceId": workspace.id,
            "name": "notes.txt",
            "path": "/notes.txt",
            "storagePath": f"local/{uuid.uuid4().hex}/notes.txt",
            "mimeType": "text/plain",
            "sizeBytes": 5,
            "organizationId": org_id,
            "teamId": team_id,
        }
    )
    return _TeamFile(member, org_id, team_id, file.id)


async def test_a_removal_waits_for_a_rename_under_way(
    api: httpx.AsyncClient, team_file: _TeamFile, monkeypatch: pytest.MonkeyPatch
):
    renaming, release = asyncio.Event(), asyncio.Event()
    rename = workspace_routes.rename_workspace_file

    async def held_rename(*args, **kwargs):
        renaming.set()
        await release.wait()
        return await rename(*args, **kwargs)

    monkeypatch.setattr(workspace_routes, "rename_workspace_file", held_rename)
    request = asyncio.create_task(team_file.rename(api, "plan.txt"))
    try:
        await asyncio.wait_for(renaming.wait(), WAIT)
    except TimeoutError:
        release.set()
        response = await asyncio.wait_for(request, WAIT)
        raise AssertionError(f"The rename never reached its write: {response.text}")
    removal = asyncio.create_task(team_file.remove_member())
    # The removal waits for the scope's lock the rename holds: Postgres shows
    # it asked for and not granted. Had it gone through, it is done first.
    blocked = asyncio.create_task(
        waiting_on([f"tenancy:org-user:{team_file.org_id}:{team_file.member.user_id}"])
    )
    try:
        done, _ = await asyncio.wait(
            {removal, blocked}, timeout=WAIT, return_when=asyncio.FIRST_COMPLETED
        )
    finally:
        await cancel_left_running(blocked)
    waited = blocked in done and removal not in done
    release.set()
    response = await asyncio.wait_for(request, WAIT)
    await asyncio.wait_for(removal, WAIT)

    assert (waited, response.status_code, await team_file.name()) == (
        True,
        200,
        "plan.txt",
    )


async def test_a_rename_after_the_removal_is_refused(
    api: httpx.AsyncClient, team_file: _TeamFile, monkeypatch: pytest.MonkeyPatch
):
    # The removal lands just after the request's quick check of its access,
    # before its write: the barrier around the write refuses it.
    check = workspace_routes._require_live_workspace

    async def checked_then_removed(*args, **kwargs) -> None:
        await check(*args, **kwargs)
        await team_file.remove_member()

    monkeypatch.setattr(
        workspace_routes, "_require_live_workspace", checked_then_removed
    )

    response = await team_file.rename(api, "plan.txt")

    assert (response.status_code, await team_file.name()) == (404, "notes.txt")
