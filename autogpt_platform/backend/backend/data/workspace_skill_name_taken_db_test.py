"""A skill name saved in one team of an organization is refused in another
team of the same person's workspace, in words, until data step 3 drops the
key one per workspace path (data_steps/20261219150000_data_step_3): never as
a database error. Saving it again in its own team still replaces it."""

import uuid
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
import pytest_mock

from backend.data.db import prisma
from backend.data.skill_capacity import SkillNameTakenError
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
async def test_a_skill_name_in_another_team_is_refused_in_words(
    server: SpinTestServer, files_kept_here: None
):
    suffix = uuid.uuid4().hex[:8]
    user = f"skill-name-taken-{suffix}"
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

        saved = await in_team(teams[0]).write_file(
            content=SKILL, filename="SKILL.md", path=PATH
        )
        with pytest.raises(SkillNameTakenError, match="already saved in another team"):
            await in_team(teams[1]).write_file(
                content=SKILL, filename="SKILL.md", path=PATH
            )
        again = await in_team(teams[0]).write_file(
            content=SKILL + b"Then send it.\n",
            filename="SKILL.md",
            path=PATH,
            overwrite=True,
        )
        assert again.path == saved.path
    finally:
        await prisma.user.delete_many(where={"id": user})
        await prisma.organization.delete_many(where={"id": org.id})
