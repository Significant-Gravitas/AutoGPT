"""A read loads a workflow's sub-workflows only up to a bound, measured in the
database before anything is fetched; a save that would pass it is rolled back."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from prisma.models import AgentGraph
from pydantic import ValidationError

import backend.data.graph as graph_db
from backend.api.features.library import _get_many
from backend.api.features.library import db as library_db
from backend.api.model import CreateGraph
from backend.blocks.agent import AgentExecutorBlock
from backend.blocks.basic import StoreValueBlock
from backend.data.graph import (
    Graph,
    Link,
    Node,
    create_graph,
    delete_graph,
    foreign_sub_graph_refs,
    get_graph,
    get_graph_all_versions,
)
from backend.data.user import DEFAULT_USER_ID
from backend.util.exceptions import SubGraphsTooLargeError
from backend.util.test import SpinTestServer

_LIMITS = ["MAX_SUB_GRAPHS", "MAX_SUB_GRAPH_ROWS", "MAX_SUB_GRAPH_BYTES"]


@pytest.mark.asyncio(loop_scope="session")
async def test_a_stored_graph_is_measured_in_the_database(server: SpinTestServer):
    pin = "tools_^_" + "x" * 20_000
    graph = _values(3, linked=True)
    graph.nodes[0].input_default = {"input": "y" * 10_000}
    graph.links[0].sink_name = pin
    async with _saved(graph) as (graph,):
        sizes = await graph_db._sub_graph_sizes(
            [
                (graph.id, graph.version, DEFAULT_USER_ID),
                (graph.id, graph.version, "someone-else"),
            ]
        )

    # Only the owner's lookup measures anything, and the bytes cover both the
    # node inputs and the pin names of the links loaded with them.
    [(ref, size)] = sizes.items()
    assert ref == (graph.id, graph.version, DEFAULT_USER_ID)
    assert (size.nodes, size.links) == (3, 2)
    assert size.bytes >= 10_000 + 2 * len(pin)


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("limit, value", list(zip(_LIMITS, [1, 5, 1])))
async def test_a_read_stops_before_loading_sub_graphs_past_the_bound(
    server: SpinTestServer, monkeypatch: pytest.MonkeyPatch, limit: str, value: int
):
    async with _saved(_values(3), _values(3)) as (left, right):
        async with _saved(_runs(left, right)) as (parent,):
            loaded = await _read(parent)
            assert loaded and {g.id for g in loaded.sub_graphs} == {left.id, right.id}

            monkeypatch.setattr(graph_db, limit, value)
            with pytest.raises(SubGraphsTooLargeError):
                await _read(parent)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_level_naming_more_sub_graphs_than_the_bound_is_never_sized(
    server: SpinTestServer, monkeypatch: pytest.MonkeyPatch
):
    async with _saved(_values(1), _values(1)) as (left, right):
        async with _saved(_runs(left, right)) as (parent,):
            monkeypatch.setattr(graph_db, "MAX_SUB_GRAPHS", 1)
            sizing = AsyncMock(side_effect=AssertionError("sized"))
            monkeypatch.setattr(graph_db, "_sub_graph_sizes", sizing)

            with pytest.raises(SubGraphsTooLargeError):
                await _read(parent)
    sizing.assert_not_awaited()


@pytest.mark.asyncio(loop_scope="session")
async def test_a_save_past_the_bound_stores_nothing(
    server: SpinTestServer, monkeypatch: pytest.MonkeyPatch
):
    async with _saved(_values(3), _values(3)) as (left, right):
        monkeypatch.setattr(graph_db, "MAX_SUB_GRAPH_ROWS", 5)
        parent = _runs(left, right)

        with pytest.raises(SubGraphsTooLargeError):
            await create_graph(parent, DEFAULT_USER_ID)

        assert await AgentGraph.prisma().count(where={"id": parent.id}) == 0


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "limit, value", [("MAX_SUB_GRAPHS", 1), ("MAX_SUB_GRAPH_ROWS", 5)]
)
async def test_the_marketplace_sub_graph_check_stops_past_the_bound(
    server: SpinTestServer, monkeypatch: pytest.MonkeyPatch, limit: str, value: int
):
    async with _saved(_values(3), _values(3)) as (left, right):
        async with _saved(_runs(left, right)) as (parent,):
            row = await AgentGraph.prisma().find_first_or_raise(
                where={"id": parent.id}, include={"Nodes": True}
            )
            assert await foreign_sub_graph_refs(row) == []

            monkeypatch.setattr(graph_db, limit, value)
            with pytest.raises(SubGraphsTooLargeError):
                await foreign_sub_graph_refs(row)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_version_list_bounds_each_version_on_its_own(
    server: SpinTestServer, monkeypatch: pytest.MonkeyPatch
):
    async with _saved(_values(4), _values(4)) as (first_sub, second_sub):
        async with _saved(_runs(first_sub)) as (workflow,):
            second = _runs(second_sub)
            second.id = workflow.id
            await create_graph(second, DEFAULT_USER_ID)
            monkeypatch.setattr(graph_db, "MAX_SUB_GRAPH_ROWS", 5)

            versions = await get_graph_all_versions(
                workflow.id, DEFAULT_USER_ID, include_subgraphs=True
            )

    assert [[g.id for g in v.sub_graphs] for v in versions] == [
        [second_sub.id],
        [first_sub.id],
    ]


@pytest.mark.asyncio(loop_scope="session")
async def test_a_library_batch_leaves_out_only_the_card_past_the_bound(
    server: SpinTestServer, monkeypatch: pytest.MonkeyPatch
):
    async with _saved(_values(2), _values(6)) as (small, large):
        ok, too_large = [
            await _in_library(server, _runs(sub)) for sub in (small, large)
        ]
        monkeypatch.setattr(graph_db, "MAX_SUB_GRAPH_ROWS", 5)

        batch = await _get_many.get_library_agents_by_ids(
            [ok, too_large], DEFAULT_USER_ID
        )

    assert [agent.id for agent in batch] == [ok]


@pytest.mark.asyncio(loop_scope="session")
async def test_a_version_past_the_bound_leaves_the_other_versions_listed(
    server: SpinTestServer, monkeypatch: pytest.MonkeyPatch
):
    # A version stored before this bound existed can be past it, and the
    # history still has to answer for the versions that are not: each version
    # is bounded as a read of it alone would be.
    async with _saved(_values(1), _values(1)) as (left, right):
        plain = _values(1)
        async with _saved(plain) as (stored,):
            heavy = _runs(left, right)
            heavy.id = stored.id
            await create_graph(heavy, DEFAULT_USER_ID)

            monkeypatch.setattr(graph_db, "MAX_SUB_GRAPHS", 1)
            versions = await get_graph_all_versions(
                stored.id, DEFAULT_USER_ID, include_subgraphs=True
            )

            assert [version.version for version in versions] == [stored.version]


@pytest.mark.asyncio(loop_scope="session")
async def test_a_save_stores_no_sub_workflow_that_is_itself_past_the_bound(
    server: SpinTestServer, monkeypatch: pytest.MonkeyPatch
):
    # The save stores each sub-workflow as a graph of its own, and a read of one
    # walks its own tree, so a sub-workflow past the bound is refused even when
    # the root it arrives with reaches nothing of its own.
    async with _saved(_values(1), _values(1)) as (left, right):
        monkeypatch.setattr(graph_db, "MAX_SUB_GRAPHS", 1)
        carrier = _runs(left, right)
        root = _values(1)
        root.sub_graphs = [carrier]

        with pytest.raises(SubGraphsTooLargeError):
            await create_graph(root, DEFAULT_USER_ID)

        assert await AgentGraph.prisma().count(where={"id": carrier.id}) == 0
        assert await AgentGraph.prisma().count(where={"id": root.id}) == 0


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("version", ["1", 1.0, 1, True, 1.5, "abc", {"x": 1}, None])
async def test_the_walk_reads_a_version_as_the_executor_does(
    server: SpinTestServer, version: object
):
    # The bound has to count a sub-workflow exactly when the executor would run
    # it: counting fewer lets a draft escape the bound, counting more refuses a
    # save the executor accepts. The block's own schema decides which this is.
    async with _saved(_values(1)) as (sub,):
        parent = _runs(sub)
        parent.nodes[0].input_default["graph_version"] = version
        try:
            AgentExecutorBlock.Input.model_validate(dict(parent.nodes[0].input_default))
        except ValidationError:
            runnable = False
        else:
            runnable = True

        async with _saved(parent) as (saved,):
            read = await _read(saved)
            assert read is not None
            assert [g.id for g in read.sub_graphs] == ([sub.id] if runnable else [])


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("version", [{"not": "a version"}, "2147483648", -1])
async def test_a_draft_naming_a_version_that_is_not_one_still_saves(
    server: SpinTestServer, version: object
):
    # A draft's Agent Executor fields are never schema-checked, so the walk the
    # save and the read both run has to pass over a reference it cannot use:
    # one that is not a version, and one the version column cannot hold.
    malformed = Graph(
        id=str(uuid4()),
        name="Names a version that is not one",
        description="",
        nodes=[
            Node(
                id=str(uuid4()),
                block_id=AgentExecutorBlock().id,
                input_default={
                    "user_id": DEFAULT_USER_ID,
                    "graph_id": str(uuid4()),
                    "graph_version": version,
                    "inputs": {},
                    "input_schema": {},
                    "output_schema": {},
                },
            )
        ],
    )
    async with _saved(malformed) as (saved,):
        assert await _read(saved)


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "limit, value, reported",
    [("MAX_SUB_GRAPHS", 1, "sub_graphs"), ("MAX_SUB_GRAPH_ROWS", 5, "sub_graph_rows")],
)
async def test_a_hit_is_reported_with_its_measurement(
    server: SpinTestServer,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    limit: str,
    value: int,
    reported: str,
):
    async with _saved(_values(3), _values(3)) as (left, right):
        async with _saved(_runs(left, right)) as (parent,):
            monkeypatch.setattr(graph_db, limit, value)
            caplog.clear()
            with caplog.at_level(logging.ERROR, logger=graph_db.__name__):
                with pytest.raises(SubGraphsTooLargeError):
                    await _read(parent)

    # One record per hit, with one message however the bound was passed; what
    # differs is in its fields, and the graph's own content is in none of them.
    [hit] = [
        r
        for r in caplog.records
        if r.name == graph_db.__name__ and r.levelno == logging.ERROR
    ]
    assert hit.getMessage() == "A read hit the sub-workflow bound"
    fields = hit.__dict__
    assert (fields["limit"], fields["user_id"], fields["cap"]) == (
        reported,
        DEFAULT_USER_ID,
        value,
    )
    assert fields["measured"] > fields["cap"]


async def _read(graph: Graph):
    return await get_graph(
        graph.id, graph.version, user_id=DEFAULT_USER_ID, include_subgraphs=True
    )


async def _in_library(server: SpinTestServer, graph: Graph) -> str:
    """Save *graph* the way the API does, which also adds it to the library,
    and return its library agent's id."""
    saved = await server.agent_server.test_create_graph(
        CreateGraph(graph=graph), DEFAULT_USER_ID
    )
    agent = await library_db.get_library_agent_by_graph_id(DEFAULT_USER_ID, saved.id)
    assert agent is not None
    return agent.id


def _values(count: int, *, linked: bool = False) -> Graph:
    nodes = [Node(id=str(uuid4()), block_id=StoreValueBlock().id) for _ in range(count)]
    links = (
        [
            Link(source_id=a.id, sink_id=b.id, source_name="output", sink_name="input")
            for a, b in zip(nodes, nodes[1:])
        ]
        if linked
        else []
    )
    return Graph(
        id=str(uuid4()), name="Values", description="", nodes=nodes, links=links
    )


def _runs(*sub_graphs: Graph) -> Graph:
    return Graph(
        id=str(uuid4()),
        name="Runs others",
        description="",
        nodes=[
            Node(
                id=str(uuid4()),
                block_id=AgentExecutorBlock().id,
                input_default={
                    "user_id": DEFAULT_USER_ID,
                    "graph_id": sub_graph.id,
                    "graph_version": sub_graph.version,
                    "inputs": {},
                    "input_schema": {},
                    "output_schema": {},
                },
            )
            for sub_graph in sub_graphs
        ],
    )


@asynccontextmanager
async def _saved(*graphs: Graph) -> AsyncIterator[tuple[Graph, ...]]:
    created: list[Graph] = []
    try:
        for graph in graphs:
            await create_graph(graph, DEFAULT_USER_ID)
            created.append(graph)
        yield graphs
    finally:
        for graph in created:
            await delete_graph(graph.id, user_id=DEFAULT_USER_ID)
