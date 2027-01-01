"""Deleting a team that still holds work, end to end through the real app and
database. Every team key refuses a team row's delete while the team holds a
row (ON DELETE RESTRICT, migrations 20261222120203 to 20261222120210). The
delete route archives the team instead of deleting its row, so what the team
holds stays in it, reached through it alone, and the route answers 204, never
a 500; the organization's default team is refused in words."""

import uuid

import httpx
import pytest
from prisma import Json
from prisma.errors import PrismaError

from backend.api.request_path.conftest import Account, Accounts
from backend.copilot.model import create_chat_session
from backend.data.db import prisma
from backend.data.execution import create_graph_execution

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest.fixture
def organizations_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")


def _at_home(account: Account, org_id: str) -> dict[str, str]:
    return {**account.signed_in(), "X-Org-Id": org_id}


async def test_deleting_a_team_that_holds_work_keeps_the_work_and_answers(
    api: httpx.AsyncClient, accounts: Accounts, organizations_on: None
) -> None:
    owner = await accounts.personal()
    org_id, general = await accounts.team_org(owner)
    team = await accounts.team(org_id, owner)
    # Each row as it is made, so a setup that stops partway still clears what
    # it made: a row left in the team would refuse its delete in the
    # fixture's clean-up.
    held: dict[str, str] = {}
    try:
        workflow = await accounts.workflow(owner, org_id, team)
        graph = await prisma.agentgraph.find_first_or_raise(
            where={"id": workflow.graph_id}
        )
        held["AgentGraph"] = graph.id
        held["LibraryAgent"] = workflow.library_agent_id
        held["AgentGraphExecution"] = (
            await create_graph_execution(
                graph_id=graph.id,
                graph_version=graph.version,
                starting_nodes_input=[],
                inputs={},
                user_id=owner.user_id,
                organization_id=org_id,
                team_id=team,
            )
        ).id
        held["ChatSession"] = (
            await create_chat_session(
                owner.user_id, dry_run=False, organization_id=org_id, team_id=team
            )
        ).session_id
        held["IntegrationWebhook"] = (
            await prisma.integrationwebhook.create(
                data={
                    "userId": owner.user_id,
                    "provider": "github",
                    "credentialsId": str(uuid.uuid4()),
                    "webhookType": "repo",
                    "resource": "owner/repo",
                    "events": ["created"],
                    "config": Json({}),
                    "secret": uuid.uuid4().hex,
                    "providerWebhookId": uuid.uuid4().hex,
                    "organizationId": org_id,
                    "teamId": team,
                }
            )
        ).id
        held["AgentPreset"] = (
            await prisma.agentpreset.create(
                data={
                    "name": "Team preset",
                    "description": "",
                    "userId": owner.user_id,
                    "agentGraphId": graph.id,
                    "agentGraphVersion": graph.version,
                    "organizationId": org_id,
                    "teamId": team,
                }
            )
        ).id
        held["LibraryFolder"] = (
            await prisma.libraryfolder.create(
                data={
                    "userId": owner.user_id,
                    "name": "Team folder",
                    "organizationId": org_id,
                    "teamId": team,
                }
            )
        ).id
        held["Expert"] = (
            await prisma.expert.create(
                data={
                    "ownerUserId": owner.user_id,
                    "name": "Helper",
                    "role": "Helper",
                    "identity": "Private",
                    "organizationId": org_id,
                    "teamId": team,
                }
            )
        ).id

        deleted = await api.delete(
            f"/api/orgs/{org_id}/workspaces/{team}", headers=_at_home(owner, org_id)
        )
        default_team = await api.delete(
            f"/api/orgs/{org_id}/workspaces/{general}",
            headers=_at_home(owner, org_id),
        )
        archived = await prisma.team.find_unique_or_raise(where={"id": team})
        still_held = {
            table: [
                row["teamId"]
                for row in await prisma.query_raw(
                    f'SELECT "teamId" FROM "{table}" WHERE "id" = $1', row_id
                )
            ]
            for table, row_id in held.items()
        }

        assert deleted.status_code == 204, deleted.text
        assert archived.archivedAt is not None
        assert still_held == {table: [team] for table in held}
        assert default_team.status_code == 400, default_team.text
        assert default_team.json()["detail"] == "Cannot delete the default workspace"
        # The team row itself can't go while it holds them; the route never
        # asks the database to delete it.
        with pytest.raises(PrismaError, match="violates foreign key constraint"):
            await prisma.execute_raw('DELETE FROM "Team" WHERE "id" = $1', team)
    finally:
        # What the fixture's clean-up can't delete for them, of what was
        # made: a preset refuses its workflow's delete, and a webhook its
        # owner's.
        for table in (
            "AgentPreset",
            "IntegrationWebhook",
            "Expert",
            "LibraryFolder",
            "ChatSession",
            "AgentGraphExecution",
        ):
            if table in held:
                await prisma.execute_raw(
                    f'DELETE FROM "{table}" WHERE "id" = $1', held[table]
                )
