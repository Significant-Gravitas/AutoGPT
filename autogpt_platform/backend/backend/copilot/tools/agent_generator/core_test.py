import uuid
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.blocks.agent import AgentExecutorBlock
from backend.blocks.generic_webhook.triggers import GenericWebhookTriggerBlock
from backend.copilot.tools.agent_generator.core import (
    MAX_LIBRARY_AGENT_IDS,
    get_agent_as_json,
    get_library_agents_by_ids,
    save_agent_to_library,
)
from backend.copilot.tools.agent_generator.validator import AgentValidator
from backend.data.graph import GraphModel, NodeModel, reads_as_owner


def _graph_owned_by(owner_id: str) -> GraphModel:
    return GraphModel(
        id="graph-1",
        version=1,
        name="Listed",
        description="",
        user_id=owner_id,
        created_at=datetime(2026, 1, 1),
        nodes=[
            NodeModel(
                id="trigger",
                block_id=GenericWebhookTriggerBlock().id,
                graph_id="graph-1",
                graph_version=1,
                input_default={"secret_token": "owner-token", "constants": {}},
            )
        ],
    )


async def _agent_json_for(user_id: str, graph: GraphModel) -> dict | None:
    db = MagicMock()
    db.get_graph = AsyncMock(return_value=graph)
    # A person's graph: who reads it whole needs no database.
    db.reads_as_owner = reads_as_owner
    with patch("backend.copilot.tools.agent_generator.core.graph_db", return_value=db):
        return await get_agent_as_json("graph-1", user_id)


@pytest.mark.asyncio
async def test_a_library_copy_of_someone_elses_workflow_comes_stripped():
    """A workflow from the marketplace is readable from the caller's library,
    but the JSON they get (written to their workspace, edited) is the one an
    export gives: no secrets the publisher stored on it."""
    agent_json = await _agent_json_for("library-member", _graph_owned_by("publisher"))

    assert agent_json is not None
    [trigger] = agent_json["nodes"]
    assert trigger["input_default"] == {"constants": {}}


@pytest.mark.asyncio
async def test_a_sub_agent_node_in_someone_elses_workflow_stays_valid():
    """A sub-agent node names the account that saved the graph. The copy
    blanks that id instead of dropping it: the field is required, and the
    validator checks an edited copy before the save stamps the saver's id."""
    graph = _graph_owned_by("publisher")
    graph.nodes.append(
        NodeModel(
            id="sub-agent",
            block_id=AgentExecutorBlock().id,
            graph_id="graph-1",
            graph_version=1,
            input_default={
                "user_id": "publisher",
                "graph_id": "child-graph",
                "graph_version": 1,
                "inputs": {},
                "input_schema": {},
                "output_schema": {},
            },
        )
    )

    agent_json = await _agent_json_for("library-member", graph)

    assert agent_json is not None
    validator = AgentValidator()
    blocks = [AgentExecutorBlock().get_info().model_dump()]
    assert validator.validate_required_inputs(agent_json, blocks), validator.errors
    sub_agent = next(n for n in agent_json["nodes"] if n["id"] == "sub-agent")
    assert sub_agent["input_default"]["user_id"] == ""


@pytest.mark.asyncio
async def test_the_owner_gets_their_workflow_as_saved():
    agent_json = await _agent_json_for("owner", _graph_owned_by("owner"))

    assert agent_json is not None
    [trigger] = agent_json["nodes"]
    assert trigger["input_default"]["secret_token"] == "owner-token"


@pytest.mark.parametrize(
    "is_update", [False, True], ids=["new workflow", "new version"]
)
async def test_each_save_is_keyed_by_an_id_of_its_own(is_update: bool):
    """A new workflow is sent with its id, and a new version with its save's
    key, each minted for the save: a resend after a lost answer finds what
    that save made. Two saves never share one."""
    library = MagicMock()
    library.create_graph_in_library = AsyncMock(return_value=("graph", "entry"))
    library.update_graph_in_library = AsyncMock(return_value=("graph", "entry"))
    agent_json = {"id": str(uuid.uuid4()), "name": "Saved", "nodes": [], "links": []}

    with patch(
        "backend.copilot.tools.agent_generator.core.library_db", return_value=library
    ):
        for _ in range(2):
            await save_agent_to_library(agent_json, "user-1", is_update=is_update)

    sent = (
        library.update_graph_in_library
        if is_update
        else library.create_graph_in_library
    )
    keys = [
        call.kwargs["save_key" if is_update else "new_graph_id"]
        for call in sent.await_args_list
    ]
    assert len(set(keys)) == 2
    assert all(uuid.UUID(key).version == 4 for key in keys)


@pytest.mark.asyncio
async def test_an_agent_listed_twice_is_fetched_once():
    db = MagicMock()
    db.get_library_agent_by_graph_id = AsyncMock(
        return_value=MagicMock(
            graph_id="graph-1",
            graph_version=1,
            description="",
            input_schema={},
            output_schema={},
        )
    )

    with patch(
        "backend.copilot.tools.agent_generator.core.library_db", return_value=db
    ):
        agents = await get_library_agents_by_ids(
            "user-1", ["graph-1", "graph-1", "graph-1"]
        )

    db.get_library_agent_by_graph_id.assert_awaited_once_with(
        "user-1",
        "graph-1",
        organization_id=None,
        team_id_restriction=None,
        exact_scope=True,
    )
    assert [agent["graph_id"] for agent in agents] == ["graph-1"]


@pytest.mark.asyncio
async def test_a_long_list_is_fetched_up_to_its_limit():
    db = MagicMock()
    db.get_library_agent_by_graph_id = AsyncMock(
        return_value=MagicMock(description="", input_schema={}, output_schema={})
    )
    agent_ids = [f"graph-{i}" for i in range(MAX_LIBRARY_AGENT_IDS + 5)]

    with patch(
        "backend.copilot.tools.agent_generator.core.library_db", return_value=db
    ):
        agents = await get_library_agents_by_ids("user-1", agent_ids)

    assert [
        call.args[1] for call in db.get_library_agent_by_graph_id.await_args_list
    ] == (agent_ids[:MAX_LIBRARY_AGENT_IDS])
    assert len(agents) == MAX_LIBRARY_AGENT_IDS
