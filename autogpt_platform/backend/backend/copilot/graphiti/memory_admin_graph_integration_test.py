from collections.abc import AsyncIterator, Awaitable
from contextlib import AsyncExitStack
from typing import cast
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio
from pytest_mock import MockerFixture
from starlette.requests import Request

from backend.api.features.admin import memory_admin_routes
from backend.api.features.admin.memory_admin_routes import (
    GraphResponse,
    get_expert_graph,
    get_graph,
)
from backend.copilot.graphiti import scope_resolution
from backend.copilot.graphiti.falkordb_driver import AutoGPTFalkorDriver, open_driver
from backend.copilot.graphiti.scope import MemoryScope


@pytest.mark.integration
@pytest.mark.asyncio
async def test_memory_inspector_edge_limit_counts_only_visible_connections(
    scope_graph: tuple[AutoGPTFalkorDriver, MemoryScope],
) -> None:
    driver, scope = scope_graph
    await driver.execute_query(
        """
        CREATE (alice:Entity {uuid: 'alice', group_id: $group_id}),
               (bob:Entity {uuid: 'bob', group_id: $group_id}),
               (carol:Entity {uuid: 'carol', group_id: $group_id}),
               (alice)-[:RELATES_TO {uuid: 'alice-carol-1', group_id: $group_id}]->(carol),
               (alice)-[:RELATES_TO {uuid: 'alice-carol-2', group_id: $group_id}]->(carol),
               (bob)-[:RELATES_TO {uuid: 'bob-alice', group_id: $group_id}]->(alice),
               (carol)-[:RELATES_TO {uuid: 'carol-bob', group_id: $group_id}]->(bob)
        """,
        group_id=scope.group_id,
    )

    graph = await get_graph(
        request=Request({"type": "http"}),
        user_id="me",
        caller_id=scope.owner_user_id,
        jwt_payload={},
        node_limit=2,
        edge_limit=1,
        include_episodes=False,
        include_communities=False,
    )

    # Any two nodes have a connection, regardless of which pair FalkorDB selects.
    visible = {node.uuid for node in graph.nodes}
    assert len(visible) == 2
    assert visible <= {"alice", "bob", "carol"}
    assert len(graph.edges) == 1
    (edge,) = graph.edges
    assert {edge.source, edge.target} == visible
    assert graph.truncated is True


@pytest.mark.integration
@pytest.mark.asyncio
async def test_memory_inspector_filters_connections_before_limiting_them(
    scope_graph: tuple[AutoGPTFalkorDriver, MemoryScope],
    mocker: MockerFixture,
) -> None:
    driver, scope = scope_graph
    await driver.execute_query(
        """
        CREATE (alice:Entity {uuid: 'alice', group_id: $group_id}),
               (bob:Entity {uuid: 'bob', group_id: $group_id}),
               (episode:Episodic {uuid: 'episode', group_id: $group_id}),
               (episode)-[:MENTIONS {uuid: 'excluded-1', group_id: $group_id}]->(alice),
               (episode)-[:MENTIONS {uuid: 'excluded-2', group_id: $group_id}]->(bob),
               (alice)-[:RELATES_TO {uuid: 'visible', group_id: $group_id}]->(bob)
        """,
        group_id=scope.group_id,
    )

    execute_query = AutoGPTFalkorDriver.execute_query
    ordered_edge_queries = 0

    async def order_edges(
        driver: AutoGPTFalkorDriver, cypher_query_: str, **params: object
    ):
        nonlocal ordered_edge_queries
        # Make the two excluded edges fill the limit if FalkorDB is asked for
        # unfiltered edges. The real database still does the matching and limit.
        limit_clause = "LIMIT $limit"
        if "RETURN e.uuid AS uuid," in cypher_query_ and limit_clause in cypher_query_:
            cypher_query_ = cypher_query_.replace(
                limit_clause, f"ORDER BY e.uuid {limit_clause}", 1
            )
            ordered_edge_queries += 1
        return await execute_query(driver, cypher_query_, **params)

    mocker.patch.object(AutoGPTFalkorDriver, "execute_query", order_edges)
    graph = await get_graph(
        request=Request({"type": "http"}),
        user_id="me",
        caller_id=scope.owner_user_id,
        jwt_payload={},
        node_limit=2,
        edge_limit=1,
        include_episodes=True,
        include_communities=False,
    )

    assert ordered_edge_queries == 1
    # Entity rows fill the node budget before the endpoint reads episodes.
    assert {node.uuid for node in graph.nodes} == {"alice", "bob"}
    assert [edge.uuid for edge in graph.edges] == ["visible"]
    assert graph.truncated is True


async def _seed(driver: AutoGPTFalkorDriver, group_id: str, foreign: str) -> None:
    """Two linked entities of this memory, and a node and two links that carry
    another memory's id. The foreign rows are made first, so they are read
    first too."""
    await driver.execute_query(
        """
        CREATE (a:Entity {uuid: 'a-' + $g, group_id: $g}),
               (b:Entity {uuid: 'b-' + $g, group_id: $g}),
               (other:Entity {uuid: 'other', group_id: $foreign}),
               (a)-[:RELATES_TO {uuid: 'other-memory', group_id: $foreign}]->(b),
               (a)-[:RELATES_TO {uuid: 'other-node', group_id: $g}]->(other),
               (a)-[:RELATES_TO {uuid: 'link-' + $g, group_id: $g}]->(b)
        """,
        g=group_id,
        foreign=foreign,
    )


async def _delete_graph(driver: AutoGPTFalkorDriver) -> None:
    await cast(Awaitable[None], driver._get_graph(None).delete())


@pytest_asyncio.fixture(loop_scope="function")
async def expert_scopes(
    scope_graph: tuple[AutoGPTFalkorDriver, MemoryScope],
) -> AsyncIterator[list[MemoryScope]]:
    """One person's experts in two organizations, each with its own graph,
    beside that person's own memory."""
    driver, account = scope_graph
    owner = account.owner_user_id
    scopes = [
        MemoryScope.build(owner, f"expert-{org}", f"organization-{org}")
        for org in ("one", "two")
    ]
    groups = [account.group_id, *(scope.group_id for scope in scopes)]
    assert len(set(groups)) == 3
    await _seed(driver, account.group_id, foreign=groups[-1])
    # Each graph is deleted and each driver closed even if another one fails to.
    async with AsyncExitStack() as cleanup:
        for i, scope in enumerate(scopes):
            opened = open_driver(scope)
            cleanup.push_async_callback(opened.close)
            cleanup.push_async_callback(_delete_graph, opened)
            await _seed(opened, scope.group_id, foreign=groups[i])
        yield scopes


@pytest.mark.integration
@pytest.mark.asyncio
async def test_memory_inspector_shows_only_the_memory_it_was_asked_for(
    scope_graph: tuple[AutoGPTFalkorDriver, MemoryScope],
    expert_scopes: list[MemoryScope],
    mocker: MockerFixture,
) -> None:
    _, account = scope_graph
    organizations = {scope.expert_id: scope.organization_id for scope in expert_scopes}

    async def get_expert(user_id: str, expert_id: str, **_: object) -> MagicMock | None:
        if user_id != account.owner_user_id or expert_id not in organizations:
            return None
        expert = MagicMock(organization_id=organizations[expert_id])
        expert.id = expert_id
        return expert

    mocker.patch.object(memory_admin_routes.experts_db, "get_expert", get_expert)
    memory_db = MagicMock()
    memory_db.get_personal_memory_organization = AsyncMock(return_value="personal")
    mocker.patch.object(scope_resolution, "memory_db", return_value=memory_db)

    async def shown(scope: MemoryScope) -> GraphResponse:
        limits = {
            "node_limit": 100,
            "edge_limit": 100,
            "include_episodes": True,
            "include_communities": True,
        }
        caller = {
            "request": Request({"type": "http"}),
            "user_id": "me",
            "caller_id": account.owner_user_id,
            "jwt_payload": {},
        }
        if scope.expert_id is None:
            return await get_graph(**caller, **limits)
        return await get_expert_graph(expert_id=scope.expert_id, **caller, **limits)

    for scope in [account, *expert_scopes]:
        group_id = scope.group_id
        graph = await shown(scope)
        assert graph.group_id == group_id
        assert sorted(node.uuid for node in graph.nodes) == [
            f"a-{group_id}",
            f"b-{group_id}",
        ]
        assert [edge.uuid for edge in graph.edges] == [f"link-{group_id}"]
        assert graph.truncated is False
