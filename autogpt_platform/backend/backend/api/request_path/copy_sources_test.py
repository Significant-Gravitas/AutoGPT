"""A copy records what it was copied from: the workflow, and each of its
sub-workflows. End to end through the real app and Postgres, inside a team
organization: a member opens a teammate's workflow, one that runs a
sub-workflow of the teammate's, in the builder and saves it, which saves
their own copy of both, since the workflow isn't theirs.

The teammate's workflows are their own, as saved before a team owned new
work there: a team's own workflow its members edit in place, so only someone
else's is copied when saved.
"""

import httpx
import pytest
from prisma.enums import OwnerType

from backend.api.request_path.conftest import Account, Accounts
from backend.blocks.agent import AgentExecutorBlock
from backend.blocks.io import AgentInputBlock, AgentOutputBlock
from backend.data import graph as graph_db
from backend.data.db import prisma

pytestmark = pytest.mark.asyncio(loop_scope="session")


async def test_a_teammates_workflow_saved_as_ones_own_copy_records_each_source(
    server,
    api: httpx.AsyncClient,
    accounts: Accounts,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    owner, author, saver = [await accounts.personal() for _ in range(3)]
    org_id, general = await accounts.team_org(owner)
    for person in (author, saver):
        await accounts.join(person, org_id, general)
    squad = await accounts.team(org_id, author)
    await prisma.teammember.create(
        data={"teamId": squad, "userId": saver.user_id, "status": "ACTIVE"}
    )
    child, parent = await _workflow_running_a_sub_workflow(author, org_id, squad)
    in_squad = saver.headers(org_id, squad)

    opened = await api.get(f"/api/graphs/{parent.id}", headers=in_squad)
    assert opened.status_code == 200, opened.text
    assert [sub["id"] for sub in opened.json()["sub_graphs"]] == [child.id]
    saved = await api.put(
        f"/api/graphs/{parent.id}", json=opened.json(), headers=in_squad
    )
    assert saved.status_code == 200, saved.text

    copy = saved.json()["graph"]
    [sub_copy] = copy["sub_graphs"]
    assert {copy["id"], sub_copy["id"]}.isdisjoint({parent.id, child.id})
    assert {
        "the workflow": (copy["forked_from_id"], copy["forked_from_version"]),
        "its sub-workflow": (
            sub_copy["forked_from_id"],
            sub_copy["forked_from_version"],
        ),
    } == {
        "the workflow": (parent.id, parent.version),
        "its sub-workflow": (child.id, child.version),
    }


async def _workflow_running_a_sub_workflow(
    author: Account, org_id: str, team_id: str
) -> tuple[graph_db.GraphModel, graph_db.GraphModel]:
    """A sub-workflow and a workflow that runs it, in *team_id*, both
    *author*'s own."""
    child = await _saved(_brief_workflow(), author, org_id, team_id)
    runner = graph_db.Node(
        block_id=AgentExecutorBlock().id,
        input_default={
            "user_id": author.user_id,
            "graph_id": child.id,
            "graph_version": child.version,
            "inputs": {},
            "input_schema": child.input_schema,
            "output_schema": child.output_schema,
        },
    )
    parent = await _saved(
        graph_db.Graph(name="Runs the brief", description="", nodes=[runner]),
        author,
        org_id,
        team_id,
    )
    await prisma.agentgraph.update_many(
        where={"id": {"in": [child.id, parent.id]}},
        data={"ownerType": OwnerType.USER, "userId": author.user_id},
    )
    return child, parent


async def _saved(
    graph: graph_db.Graph, author: Account, org_id: str, team_id: str
) -> graph_db.GraphModel:
    return await graph_db.create_graph(
        graph_db.make_graph_model(graph, author.user_id),
        author.user_id,
        organization_id=org_id,
        team_id=team_id,
    )


def _brief_workflow() -> graph_db.Graph:
    """A brief in, the same brief out."""
    nodes = [
        graph_db.Node(block_id=AgentInputBlock().id, input_default={"name": "brief"}),
        graph_db.Node(block_id=AgentOutputBlock().id, input_default={"name": "notes"}),
    ]
    return graph_db.Graph(
        name="Weekly brief",
        description="",
        nodes=nodes,
        links=[
            graph_db.Link(
                source_id=nodes[0].id,
                sink_id=nodes[1].id,
                source_name="result",
                sink_name="value",
            )
        ],
    )
