"""An expert's workflow search, against Postgres, when its owner's library in
that workspace holds more than one page of workflows."""

import pytest

from backend.api.features.experts import experts_db
from backend.api.request_path.conftest import Account, Accounts
from backend.copilot.model import ChatSession
from backend.copilot.tools.find_library_agent import FindLibraryAgentTool
from backend.copilot.tools.models import AgentsFoundResponse
from backend.data.db import prisma

pytestmark = pytest.mark.asyncio(loop_scope="session")

# One more than the search returns: 50 with no query, 10 with one.
_MORE_THAN_A_PAGE = 51


async def _add_to_library(
    me: Account, org_id: str, team_id: str, names: list[str]
) -> list[str]:
    """My own workflows there, one library entry each, the last one newest."""
    ids = []
    for name in names:
        graph = await prisma.agentgraph.create(
            data={
                "userId": me.user_id,
                "createdByUserId": me.user_id,
                "name": name,
                "description": "",
                "organizationId": org_id,
                "teamId": team_id,
            }
        )
        entry = await prisma.libraryagent.create(
            data={
                "userId": me.user_id,
                "agentGraphId": graph.id,
                "agentGraphVersion": 1,
                "isCreatedByUser": True,
                "organizationId": org_id,
                "teamId": team_id,
            }
        )
        ids.append(entry.id)
    return ids


async def _expert_with(
    me: Account, org_id: str, team_id: str, library_agent_id: str
) -> str:
    expert = await prisma.expert.create(
        data={
            "ownerUserId": me.user_id,
            "name": "Maria",
            "role": "Marketing",
            "identity": "You are Maria.",
            "organizationId": org_id,
            "teamId": team_id,
        }
    )
    await experts_db.install_workflow(
        me.user_id, expert.id, library_agent_id=library_agent_id
    )
    return expert.id


@pytest.mark.parametrize("query", ["", "report"], ids=["list-all", "query"])
@pytest.mark.parametrize("where", ["personal", "team"])
async def test_an_expert_finds_its_workflow_behind_a_page_of_others(
    accounts: Accounts, where: str, query: str
):
    me = await accounts.personal()
    team_place = await accounts.team_org(me)
    own_place = (me.org_id, me.team_id)
    here, elsewhere = (
        (own_place, team_place) if where == "personal" else (team_place, own_place)
    )
    [installed] = await _add_to_library(me, *here, ["Weekly report"])
    [elsewheres] = await _add_to_library(me, *elsewhere, ["Report elsewhere"])
    expert_id = await _expert_with(me, *here, installed)
    other_expert_id = await _expert_with(me, *elsewhere, elsewheres)
    newer = await _add_to_library(
        me, *here, [f"Newer report {n}" for n in range(_MORE_THAN_A_PAGE)]
    )

    async def search(expert: str, place: tuple[str, str]) -> AgentsFoundResponse:
        found = await FindLibraryAgentTool()._execute(
            me.user_id,
            ChatSession.new(
                me.user_id,
                dry_run=False,
                expert_id=expert,
                organization_id=place[0],
                team_id=place[1],
            ),
            query=query,
        )
        assert isinstance(found, AgentsFoundResponse)
        return found

    found = await search(expert_id, here)

    assert [agent.id for agent in found.agents] == [installed]
    # The rest of this workspace's library is still offered to install, and
    # nothing from the other workspace is.
    assert newer[-1] in found.message
    assert elsewheres not in found.message

    # The other workspace's expert finds its own, and nothing from here.
    theirs = await search(other_expert_id, elsewhere)
    assert [agent.id for agent in theirs.agents] == [elsewheres]
    assert installed not in theirs.message
    assert newer[-1] not in theirs.message
