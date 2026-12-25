"""Reads of many runs at once leave out the inputs each run was started with."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import prisma.models
import pytest
from prisma.models import AgentGraph, AgentGraphExecution, LibraryAgent, Team, User

from backend.api.features.library import db as library_db
from backend.api.features.library._get_many import get_library_agents_by_ids
from backend.api.features.orgs.db import get_user_default_team
from backend.data.execution import (
    MAX_LISTED_RUN_INPUT_BYTES,
    GraphExecutionListRow,
    get_child_graph_executions,
    get_graph_executions,
    get_graph_executions_paginated,
)
from backend.util.json import SafeJson
from backend.util.test import SpinTestServer

_INPUT_COLUMNS = {"inputs", "credentialInputs", "nodesInputMasks"}
_CREDENTIALS = {
    "key": {"id": "cred-1", "provider": "github", "type": "api_key", "title": "Mine"}
}


def test_a_list_row_has_every_run_column_but_the_inputs():
    # Relations are capitalised in schema.prisma; columns are not.
    columns = {
        name
        for name in prisma.models.AgentGraphExecution.model_fields
        if not name[0].isupper()
    }
    assert set(GraphExecutionListRow.model_fields) == columns - _INPUT_COLUMNS


@pytest.mark.asyncio(loop_scope="session")
async def test_a_run_list_adds_inputs_only_when_asked_and_small(
    server: SpinTestServer,
):
    user_id, graph_id, tenancy = await _user_with_graph()
    small = await _run(user_id, graph_id, tenancy, {"topic": "news"}, _CREDENTIALS)
    large = await _run(
        user_id,
        graph_id,
        tenancy,
        {"text": "x" * (MAX_LISTED_RUN_INPUT_BYTES + 1)},
        {},
    )

    listed = await get_graph_executions_paginated(user_id, graph_id=graph_id)
    with_inputs = await get_graph_executions_paginated(
        user_id, graph_id=graph_id, include_inputs=True
    )

    assert {r.id for r in listed.executions} == {small, large}
    for run in listed.executions:
        assert (run.inputs, run.credential_inputs, run.nodes_input_masks) == (
            None,
            None,
            None,
        )
        assert run.graph_id == graph_id
    by_id = {r.id: r for r in with_inputs.executions}
    assert by_id[small].inputs == {"topic": "news"}
    assert by_id[small].credential_inputs is not None
    assert by_id[small].credential_inputs["key"].id == "cred-1"
    assert by_id[large].inputs is None


@pytest.mark.asyncio(loop_scope="session")
async def test_the_home_dashboards_runs_and_a_runs_children_come_without_inputs(
    server: SpinTestServer,
):
    user_id, graph_id, tenancy = await _user_with_graph()
    parent = await _run(user_id, graph_id, tenancy, {"topic": "news"}, _CREDENTIALS)
    child = await _run(user_id, graph_id, tenancy, {"topic": "sub"}, {}, parent=parent)

    # The home dashboard's read: the week's runs, up to 300.
    week = await get_graph_executions(
        user_id=user_id,
        created_time_gte=datetime.now(timezone.utc) - timedelta(days=7),
        limit=300,
    )
    children = await get_child_graph_executions(parent)

    assert {r.id for r in week} == {parent, child}
    assert [r.id for r in children] == [child]
    for run in [*week, *children]:
        assert (run.inputs, run.credential_inputs, run.nodes_input_masks) == (
            None,
            None,
            None,
        )


@pytest.mark.asyncio(loop_scope="session")
async def test_a_library_agent_shows_its_latest_runs(server: SpinTestServer):
    user_id, graph_id, tenancy = await _user_with_graph()
    agent = await LibraryAgent.prisma().create(
        data={
            "userId": user_id,
            "agentGraphId": graph_id,
            "agentGraphVersion": 1,
            "name": "Digest",
            "isCreatedByUser": True,
            "organizationId": tenancy[0],
            "teamId": tenancy[1],
        }
    )
    for _ in range(2):
        await _run(user_id, graph_id, tenancy, {"topic": "news"}, {})

    single = await library_db.get_library_agent(agent.id, user_id)
    (batched,) = await get_library_agents_by_ids([agent.id], user_id)

    for read in (single, batched):
        assert [r.status for r in read.recent_executions] == ["COMPLETED"] * 2


@pytest.mark.asyncio(loop_scope="session")
async def test_a_library_agent_shows_only_the_runs_of_its_own_scope(
    server: SpinTestServer,
):
    user_id, graph_id, tenancy = await _user_with_graph()
    organization_id, team_id = tenancy
    agent = await LibraryAgent.prisma().create(
        data={
            "userId": user_id,
            "agentGraphId": graph_id,
            "agentGraphVersion": 1,
            "name": "Digest",
            "isCreatedByUser": True,
            "organizationId": organization_id,
            "teamId": team_id,
        }
    )
    await _run(user_id, graph_id, tenancy, {"topic": "news"}, {})
    team = await Team.prisma().create(data={"name": "Squad", "orgId": organization_id})
    for _ in range(2):
        await _run(user_id, graph_id, (organization_id, team.id), {"topic": "team"}, {})

    by_id = await library_db.get_library_agent(agent.id, user_id)
    by_graph = await library_db.get_library_agent_by_graph_id(
        user_id, graph_id, organization_id=organization_id, team_id_restriction=team_id
    )
    versions = MagicMock(
        find_unique=AsyncMock(
            return_value=SimpleNamespace(agentGraphId=graph_id, agentGraphVersion=1)
        )
    )
    with patch.object(
        prisma.models.StoreListingVersion, "prisma", return_value=versions
    ):
        by_store_version = await library_db.get_library_agent_by_store_version_id(
            "version-1",
            user_id,
            organization_id=organization_id,
            team_id_restriction=team_id,
        )

    for read in (by_id, by_graph, by_store_version):
        assert read is not None
        assert len(read.recent_executions) == 1


async def _user_with_graph() -> tuple[str, str, tuple[str, str | None]]:
    """A user, a graph of theirs, and the organization and team it is in."""
    user_id = f"list-rows-{uuid4()}"
    graph_id = str(uuid4())
    await User.prisma().create(
        data={"id": user_id, "email": f"{user_id}@example.com", "name": "Lister"}
    )
    organization_id, team_id = await get_user_default_team(user_id)
    assert organization_id is not None
    await AgentGraph.prisma().create(
        data={
            "id": graph_id,
            "version": 1,
            "name": "Digest",
            "description": "test",
            "userId": user_id,
            "isActive": True,
            "organizationId": organization_id,
            "teamId": team_id,
        }
    )
    return user_id, graph_id, (organization_id, team_id)


async def _run(
    user_id: str,
    graph_id: str,
    tenancy: tuple[str, str | None],
    inputs: dict,
    credentials: dict,
    parent: str | None = None,
) -> str:
    run = await AgentGraphExecution.prisma().create(
        data={
            "agentGraphId": graph_id,
            "agentGraphVersion": 1,
            "userId": user_id,
            "organizationId": tenancy[0],
            "teamId": tenancy[1],
            "inputs": SafeJson(inputs),
            "credentialInputs": SafeJson(credentials),
            "parentGraphExecutionId": parent,
        }
    )
    return run.id
