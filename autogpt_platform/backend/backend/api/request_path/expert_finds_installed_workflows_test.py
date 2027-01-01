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
    me: Account, org_id: str, team_id: str | None, names: list[str]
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
    me: Account, org_id: str, team_id: str | None, library_agent_id: str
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


async def _search(
    me: Account, expert_id: str, place: tuple[str, str | None], query: str
) -> AgentsFoundResponse:
    found = await FindLibraryAgentTool()._execute(
        me.user_id,
        ChatSession.new(
            me.user_id,
            dry_run=False,
            expert_id=expert_id,
            organization_id=place[0],
            team_id=place[1],
        ),
        query=query,
    )
    assert isinstance(found, AgentsFoundResponse), found
    return found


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
    # The newest of all: the first any search would name, if it could see it.
    # The expert is even linked to it, as after a workflow moved away.
    [newest_elsewhere] = await _add_to_library(me, *elsewhere, ["Newest report"])
    await prisma.expertworkflow.create(
        data={"expertId": expert_id, "libraryAgentId": newest_elsewhere}
    )

    found = await _search(me, expert_id, here, query)

    assert ([agent.id for agent in found.agents], found.count) == ([installed], 1)
    # The rest of this workspace's library is still offered to install, and
    # nothing from the other workspace is.
    assert newer[-1] in found.message
    assert newest_elsewhere not in found.message
    assert elsewheres not in found.message

    # The other workspace's expert finds its own, and nothing from here.
    theirs = await _search(me, other_expert_id, elsewhere, query)
    assert ([agent.id for agent in theirs.agents], theirs.count) == ([elsewheres], 1)
    assert newest_elsewhere in theirs.message
    assert newer[-1] not in theirs.message


@pytest.mark.parametrize("query", ["", "report"], ids=["list-all", "query"])
async def test_an_expert_in_the_orgs_home_finds_its_workflow_behind_a_teams(
    accounts: Accounts, query: str
):
    """The person sees their teams' workflows from the organization's home, but
    a page of those doesn't hide the ones that are in it."""
    me = await accounts.personal()
    org_id, team_id = await accounts.team_org(me)
    [installed] = await _add_to_library(me, org_id, None, ["Weekly report"])
    expert_id = await _expert_with(me, org_id, None, installed)
    [*_, newest_in_the_team] = await _add_to_library(
        me, org_id, team_id, [f"Team report {n}" for n in range(_MORE_THAN_A_PAGE)]
    )

    found = await _search(me, expert_id, (org_id, None), query)

    assert ([agent.id for agent in found.agents], found.count) == ([installed], 1)
    assert newest_in_the_team not in found.message
