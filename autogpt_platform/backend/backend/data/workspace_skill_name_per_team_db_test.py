"""A skill name saved in one team of an organization can be saved in another
team of the same person's workspace: the key one live file per workspace path
is gone (migration 20261222120003_drop_workspace_file_path_key), and each team
keeps its own. Saving it again in its own team still replaces only that
team's."""

import uuid
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
import pytest_mock

from backend.data.db import prisma
from backend.data.workspace import get_or_create_workspace
from backend.util.test import SpinTestServer
from backend.util.workspace import WorkspaceManager
from backend.util.workspace_storage import LocalWorkspaceStorage

SKILL = b"---\nname: weekly-report\ndescription: The weekly report\n---\nWrite it.\n"
PATH = "/skills/weekly-report/SKILL.md"


@pytest.fixture
def files_kept_here(mocker: pytest_mock.MockFixture, tmp_path: Path) -> None:
    mocker.patch(
        "backend.util.workspace.get_workspace_storage",
        return_value=LocalWorkspaceStorage(str(tmp_path)),
    )
    mocker.patch("backend.util.workspace.scan_content_safe", AsyncMock())
    mocker.patch(
        "backend.util.workspace.get_workspace_storage_limit_bytes",
        AsyncMock(return_value=0),
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_a_skill_name_is_saved_in_each_team_of_one_workspace(
    server: SpinTestServer, files_kept_here: None
):
    suffix = uuid.uuid4().hex[:8]
    user = f"skill-name-per-team-{suffix}"
    await prisma.user.create(data={"id": user, "email": f"{user}@example.com"})
    org = await prisma.organization.create(
        data={"name": f"Skill names {suffix}", "slug": f"skill-names-{suffix}"}
    )
    try:
        await prisma.orgmember.create(
            data={"orgId": org.id, "userId": user, "status": "ACTIVE", "isOwner": True}
        )
        teams = []
        for name in ("A", "B"):
            team = await prisma.team.create(data={"name": name, "orgId": org.id})
            await prisma.teammember.create(
                data={"teamId": team.id, "userId": user, "status": "ACTIVE"}
            )
            teams.append(team.id)
        workspace = await get_or_create_workspace(user)

        def in_team(team_id: str) -> WorkspaceManager:
            return WorkspaceManager(
                user,
                workspace.id,
                organization_id=org.id,
                team_id=team_id,
                access="create",
            )

        first = await in_team(teams[0]).write_file(
            content=SKILL, filename="SKILL.md", path=PATH
        )
        second = await in_team(teams[1]).write_file(
            content=SKILL, filename="SKILL.md", path=PATH
        )
        assert first.id != second.id
        assert first.path == second.path == PATH

        again = await in_team(teams[0]).write_file(
            content=SKILL + b"Then send it.\n",
            filename="SKILL.md",
            path=PATH,
            overwrite=True,
        )
        assert again.path == PATH
        live = await prisma.userworkspacefile.find_many(
            where={"workspaceId": workspace.id, "path": PATH, "isDeleted": False}
        )
        assert {(row.teamId, row.id) for row in live} == {
            (teams[0], again.id),
            (teams[1], second.id),
        }
    finally:
        await prisma.user.delete_many(where={"id": user})
        await prisma.organization.delete_many(where={"id": org.id})
