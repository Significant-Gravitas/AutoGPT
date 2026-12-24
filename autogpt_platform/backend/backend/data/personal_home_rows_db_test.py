"""A personal organization's rows that the release before this one wrote at the
organization's home (no team) stay visible to their owner after this release's
migrations, end to end: rows as that release left them, the moves of
20261219140100 to 20261219140102 (their own statements), and the real app's
list of each kind, signed in as the owner. Workspace files from before this
release are data step 1's: workspace_data_step_1_db_test.py."""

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
)
from backend.api.rest_api import app
from backend.copilot.model import create_chat_session
from backend.data.db import prisma
from backend.data.org_migration import personal_org_tenancy
from backend.util.testing import migration_sql, sql_statements

# Each kind of row, the table it is in and the list that shows it (presets are
# listed per workflow).
KINDS = {
    "chat": ("ChatSession", "/api/chat/sessions"),
    "run": ("AgentGraphExecution", "/api/executions"),
    "workflow": ("AgentGraph", "/api/graphs"),
    "library entry": ("LibraryAgent", "/api/library/agents"),
    "preset": ("AgentPreset", "/api/library/presets?graph_id={workflow}"),
    "folder": ("LibraryFolder", "/api/library/folders"),
}


class World(BaseModel):
    owner: Account
    rows: dict[str, str]


@pytest_asyncio.fixture(loop_scope="session")
async def world() -> AsyncIterator[World]:
    """An owner with one row of each kind at their personal organization's
    home, as the release before this one wrote them."""
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
    accounts: list[Account] = []
    try:
        owner = await make_account("personal-home-rows", "PRO")
        accounts.append(owner)
        org_id, team_id = await personal_org_tenancy(owner.user_id)
        assert team_id is not None
        here = {"organizationId": org_id, "teamId": team_id}
        graph = await prisma.agentgraph.create(
            data={
                "id": str(uuid.uuid4()),
                "version": 1,
                "name": "From before organizations",
                "userId": owner.user_id,
                "isActive": True,
                **here,
            }
        )
        on_graph = {
            "userId": owner.user_id,
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            **here,
        }
        entry = await prisma.libraryagent.create(
            data={**on_graph, "isCreatedByUser": True}
        )
        preset = await prisma.agentpreset.create(
            data={**on_graph, "name": "Weekly", "description": ""}
        )
        run = await prisma.agentgraphexecution.create(
            data={**on_graph, "executionStatus": "COMPLETED"}
        )
        chat = await create_chat_session(
            owner.user_id, dry_run=False, organization_id=org_id, team_id=team_id
        )
        folder = await prisma.libraryfolder.create(
            data={"name": "Kept", "userId": owner.user_id, **here}
        )
        rows = {
            "chat": chat.session_id,
            "run": run.id,
            "workflow": graph.id,
            "library entry": entry.id,
            "preset": preset.id,
            "folder": folder.id,
        }
        for kind, row_id in rows.items():
            await _at_the_home(KINDS[kind][0], row_id)
        yield World(owner=owner, rows=rows)
    finally:
        try:
            await clean_up(accounts)
        finally:
            if connected_here and prisma.is_connected():
                await prisma.disconnect()


@pytest_asyncio.fixture(loop_scope="session")
async def client() -> AsyncIterator[httpx.AsyncClient]:
    previous = dict(app.dependency_overrides)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c
    app.dependency_overrides.clear()
    app.dependency_overrides.update(previous)


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("kind", list(KINDS))
async def test_rows_at_a_personal_organizations_home_stay_their_owners_to_see(
    world: World, client: httpx.AsyncClient, kind: str
):
    await _move_personal_rows_to_the_default_team()

    _sign_in(world.owner)
    listed = await client.get(KINDS[kind][1].format(**world.rows))
    assert listed.status_code == 200, listed.text
    assert world.rows[kind] in listed.text, f"the owner's {kind} is on its list"


async def _at_the_home(table: str, row_id: str) -> None:
    """The row with no team, as the release before this one wrote it, which
    data step 2's trigger would send to the default team."""
    async with prisma.tx() as tx:
        await tx.execute_raw(
            f'ALTER TABLE "{table}" DISABLE TRIGGER a0_normalize_personal_team'
        )
        await tx.execute_raw(
            f'UPDATE "{table}" SET "teamId" = NULL WHERE id = $1', row_id
        )
        await tx.execute_raw(
            f'ALTER TABLE "{table}" ENABLE TRIGGER a0_normalize_personal_team'
        )


async def _move_personal_rows_to_the_default_team() -> None:
    """The three moves, their own statements. The batched two run here in one
    transaction, without the commits between their batches, which only bound
    how long a row is held; what they move is the same."""
    async with prisma.tx() as tx:
        for statement in sql_statements(
            migration_sql("20261219140100_personal_rows_to_default_team")
        ):
            await tx.execute_raw(statement)
    for step in (
        "20261219140101_personal_chats_to_default_team",
        "20261219140102_personal_runs_to_default_team",
    ):
        block = re.sub(r"(?m)^\s*COMMIT;\n", "", migration_sql(step))
        async with prisma.tx() as tx:
            await tx.execute_raw(block)


def _sign_in(account: Account) -> None:
    app.dependency_overrides[get_jwt_payload] = lambda: {
        "sub": account.user_id,
        "role": "user",
        "email": account.email,
    }
    app.dependency_overrides[get_user_id] = lambda: account.user_id
