"""A skill's publication sent twice, against Postgres, through the database
manager's own app and the retrying client Otto's executor uses
(`publish_workspace_skill_file`).

The root's id, minted by the caller once per publication, keys it: a resend,
made when the first send's answer was lost, finds the root that send
published live at the path and answers "stored", rather than reading it as a
file already there. Two sends at once wait for the publication's lock, held
here; the second finds the first's root and answers so too."""

import asyncio
import uuid
from collections.abc import AsyncIterator
from typing import Any

import pytest
import pytest_asyncio

from backend.api.request_path.conftest import Account, Accounts
from backend.data.checked_writes_test_support import (
    LosesTheFirstAnswer,
    advisory_lock_held,
    database_manager,
)
from backend.data.db import prisma
from backend.data.db_manager import DatabaseManager
from backend.data.workspace import get_or_create_workspace
from backend.data.workspace_skill import WorkspaceSkillWrite

pytestmark = pytest.mark.asyncio(loop_scope="session")

_ROOT = "/skills/notes/SKILL.md"


@pytest_asyncio.fixture(loop_scope="session")
async def accounts() -> AsyncIterator[Accounts]:
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
    made = Accounts()
    try:
        yield made
    finally:
        try:
            await made.clean_up()
        finally:
            if connected_here:
                await prisma.disconnect()


def _write(me: Account, workspace_id: str) -> WorkspaceSkillWrite:
    file_id = str(uuid.uuid4())
    return WorkspaceSkillWrite(
        workspace_id=workspace_id,
        file_id=file_id,
        name="SKILL.md",
        path=_ROOT,
        storage_path=f"{workspace_id}/{file_id}/SKILL.md",
        mime_type="text/markdown",
        size_bytes=5,
        overwrite=False,
        organization_id=me.org_id,
        team_id=me.team_id,
    )


async def _roots(workspace_id: str) -> list[str]:
    rows = await prisma.userworkspacefile.find_many(
        where={"workspaceId": workspace_id, "path": _ROOT, "isDeleted": False}
    )
    return [row.id for row in rows]


async def test_a_publication_whose_answer_is_lost_answers_stored(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    me = await accounts.personal()
    workspace = await get_or_create_workspace(me.user_id)
    write = _write(me, workspace.id)
    transport = LosesTheFirstAnswer(
        DatabaseManager().build_fastapi_app(), "publish_workspace_skill_file"
    )

    async with database_manager(monkeypatch, transport) as (client, _):
        published = await client.publish_workspace_skill_file(write)

    assert {
        "lost": transport.lost,
        "answers": transport.statuses,
        "answered": (published.status, published.file and published.file.id),
        "roots": await _roots(workspace.id),
    } == {
        "lost": ["publish_workspace_skill_file"],
        "answers": [200, 200],
        "answered": ("stored", write.file_id),
        "roots": [write.file_id],
    }


async def test_two_sends_of_one_publication_at_once_both_answer_stored(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    me = await accounts.personal()
    workspace = await get_or_create_workspace(me.user_id)
    write = _write(me, workspace.id)

    async def send(client: Any) -> Any:
        return await client.publish_workspace_skill_file(write)

    async with database_manager(monkeypatch) as (client, _):
        async with advisory_lock_held(f"skill-capacity:{workspace.id}:/skills") as held:
            sends = asyncio.gather(send(client), send(client))
            try:
                await held.let_go(2)
            finally:
                answers = await sends

    assert {
        "answered": [(answer.status, answer.file.id) for answer in answers],
        "roots": await _roots(workspace.id),
    } == {
        "answered": [("stored", write.file_id)] * 2,
        "roots": [write.file_id],
    }
