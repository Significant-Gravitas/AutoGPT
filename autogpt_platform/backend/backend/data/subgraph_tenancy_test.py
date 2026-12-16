from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.blocks.agent import AgentExecutorBlock
from backend.data import graph as graph_db


@pytest.mark.parametrize("team_id", [None, "team-b"])
@pytest.mark.asyncio
async def test_subgraph_discovery_requires_exact_parent_scope(mocker, team_id) -> None:
    node = MagicMock(
        agentBlockId=AgentExecutorBlock().id,
        constantInput={"graph_id": "child-graph", "graph_version": 4},
    )
    parent = MagicMock(
        id="parent-graph",
        userId="owner-1",
        organizationId="org-1",
        teamId=team_id,
        Nodes=[node],
    )
    client = MagicMock(find_many=AsyncMock(return_value=[]))
    mocker.patch.object(graph_db.AgentGraph, "prisma", return_value=client)
    # The walk measures what a level names before it loads any of it: each
    # ref carries the parent's owner and placement, in the measuring too.
    sizes = mocker.patch.object(
        graph_db,
        "_sub_graph_sizes",
        AsyncMock(
            side_effect=lambda refs, *_args, **_kwargs: {
                ref: graph_db.SubGraphSize(nodes=1, links=0, bytes=1) for ref in refs
            }
        ),
    )

    assert await graph_db.get_sub_graphs(parent) == []

    assert set(sizes.await_args.args[0]) == {
        ("child-graph", 4, "owner-1", "org-1", team_id)
    }
    client.find_many.assert_awaited_once_with(
        where={
            "OR": [
                {
                    "id": "child-graph",
                    "version": 4,
                    "userId": "owner-1",
                    "organizationId": "org-1",
                    "teamId": team_id,
                }
            ]
        },
        include=graph_db.AGENT_GRAPH_INCLUDE,
    )
