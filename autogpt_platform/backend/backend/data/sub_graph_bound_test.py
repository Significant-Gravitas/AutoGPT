"""A read loads a workflow's sub-workflows only up to a bound, measured in the
database before anything is fetched; a save that would pass it is rolled back."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, nullcontext
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from prisma.models import AgentGraph
from pydantic import ValidationError
from pytest_mock import MockerFixture

import backend.data.graph as graph_db
from backend.api.features.library import _get_many
from backend.api.features.library import db as library_db
from backend.api.features.orgs.db import get_user_default_team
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


@pytest.mark.asyncio(loop_scope="session")
async def test_a_stored_graph_is_measured_in_the_database(server: SpinTestServer):
    pin = "tools_^_" + "x" * 20_000
    graph = _values(3, linked=True)
    graph.nodes[0].input_default = {"input": "y" * 10_000}
    graph.links[0].sink_name = pin
    async with _saved(graph, in_personal_team=True) as (graph,):
        organization_id, team_id = await get_user_default_team(DEFAULT_USER_ID)
        sizes = await graph_db._sub_graph_sizes(
            [
                (graph.id, graph.version, DEFAULT_USER_ID, organization_id, team_id),
                (graph.id, graph.version, "someone-else", organization_id, team_id),
            ]
        )

    # Only the owner's lookup measures anything, and the bytes cover both the
    # node inputs and the pin names of the links loaded with them.
    [(ref, size)] = sizes.items()
    assert ref == (graph.id, graph.version, DEFAULT_USER_ID, organization_id, team_id)
    assert (size.nodes, size.links) == (3, 2)
    assert size.bytes >= 10_000 + 2 * len(pin)


@pytest.mark.asyncio(loop_scope="session")
async def test_refs_with_and_without_a_placement_are_measured_in_either_order(
    server: SpinTestServer,
):
    """A ref with no organization or team (`foreign_sub_graph_refs`'
    owner-only lookup) and one with them are each measured, however the calls
    alternate: a statement prepared from one call has to read the next call's
    values too."""
    async with _saved(_values(2, linked=True), in_personal_team=True) as (graph,):
        organization_id, team_id = await get_user_default_team(DEFAULT_USER_ID)
        placed = (graph.id, graph.version, DEFAULT_USER_ID, organization_id, team_id)
        unplaced = (graph.id, graph.version, DEFAULT_USER_ID, None, None)
        elsewhere = (graph.id, graph.version, DEFAULT_USER_ID, "org", "team")
        for _ in range(3):
            assert list(await graph_db._sub_graph_sizes([placed])) == [placed]
            # No row lacks an organization (#16963), so a ref with none
            # matches nothing, as one placed elsewhere doesn't,
            assert await graph_db._sub_graph_sizes([unplaced]) == {}
            assert await graph_db._sub_graph_sizes([elsewhere]) == {}
            # unless the lookup asks for the owner alone.
            for ref in (unplaced, elsewhere):
                assert list(await graph_db._sub_graph_sizes([ref], placed=False)) == [
                    ref
                ]


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "walk, limit, cap, reported",
    [
        ("read", "MAX_SUB_GRAPHS", 1, "sub_graphs"),
        ("read", "MAX_SUB_GRAPH_ROWS", 5, "sub_graph_rows"),
        ("read", "MAX_SUB_GRAPH_BYTES", 1, "sub_graph_bytes"),
        ("marketplace", "MAX_SUB_GRAPHS", 1, "sub_graphs"),
        ("marketplace", "MAX_SUB_GRAPH_ROWS", 5, "sub_graph_rows"),
    ],
)
async def test_a_walk_past_the_bound_is_refused_and_reported_once(
    server: SpinTestServer,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    walk: str,
    limit: str,
    cap: int,
    reported: str,
):
    walk_of = _read if walk == "read" else _check_for_marketplace
    async with _saved(_values(3), _values(3)) as (left, right):
        async with _saved(_runs(left, right)) as (parent,):
            await walk_of(parent)
            sizing = AsyncMock(wraps=graph_db._sub_graph_sizes)
            monkeypatch.setattr(graph_db, "_sub_graph_sizes", sizing)
            monkeypatch.setattr(graph_db, limit, cap)
            caplog.clear()
            with caplog.at_level(logging.ERROR), pytest.raises(SubGraphsTooLargeError):
                await walk_of(parent)

    # A level naming more sub-workflows than the bound is refused unmeasured.
    assert sizing.await_count == (0 if limit == "MAX_SUB_GRAPHS" else 1)
    # One message for every limit; the graph's own content is in no field.
    [hit] = _errors(caplog)
    assert (hit.name, hit.getMessage()) == (
        graph_db.__name__,
        "A read hit the sub-workflow bound",
    )
    assert (hit.limit, hit.graph_owner_id, hit.cap) == (reported, DEFAULT_USER_ID, cap)
    assert hit.measured > hit.cap


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("carried", [False, True], ids=["root", "carried"])
async def test_a_save_past_the_bound_stores_nothing(
    server: SpinTestServer, monkeypatch: pytest.MonkeyPatch, carried: bool
):
    # The save stores each sub-workflow it carries as a graph of its own, and a
    # read of one walks its own tree, so one past the bound is refused too.
    async with _saved(_values(1), _values(1)) as (left, right):
        monkeypatch.setattr(graph_db, "MAX_SUB_GRAPHS", 1)
        root = over = _runs(left, right)
        if carried:
            root = _values(1)
            root.sub_graphs = [over]

        with pytest.raises(SubGraphsTooLargeError):
            await create_graph(root, DEFAULT_USER_ID)

        stored = {"id": {"in": [root.id, over.id]}}
        assert await AgentGraph.prisma().count(where=stored) == 0


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "rows, listed",
    [(6, ["wide", "deep"]), (4, ["deep"]), (1, [])],
    ids=["each-fits", "one-over", "all-over"],
)
async def test_a_version_list_bounds_each_version_as_a_read_of_it_alone(
    server: SpinTestServer,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    rows: int,
    listed: list[str],
):
    # A version's budget carries across its own levels only; one past it is left
    # out and reported once, and with none left the history is refused, not empty.
    bottom = _values(1)
    middle = _runs(bottom)
    async with _saved(_values(3), _values(3), bottom, middle) as (left, right, *_):
        async with _saved(_runs(middle)) as (deep,):
            wide = _runs(left, right)
            wide.id = deep.id
            await create_graph(wide, DEFAULT_USER_ID)
            monkeypatch.setattr(graph_db, "MAX_SUB_GRAPH_ROWS", rows)
            caplog.clear()
            with (
                caplog.at_level(logging.ERROR),
                nullcontext() if listed else pytest.raises(SubGraphsTooLargeError),
            ):
                versions = await get_graph_all_versions(
                    deep.id, DEFAULT_USER_ID, include_subgraphs=True
                )

    subs = {"wide": {left.id, right.id}, "deep": {middle.id, bottom.id}}
    if listed:
        assert [{g.id for g in v.sub_graphs} for v in versions] == [
            subs[name] for name in listed
        ]
    left_out = len(subs) - len(listed)
    assert [r.name for r in _errors(caplog)] == [graph_db.__name__] * left_out


@pytest.mark.asyncio(loop_scope="session")
async def test_a_library_batch_leaves_out_only_the_card_past_the_bound(
    server: SpinTestServer,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    mocker: MockerFixture,
):
    # Every card runs `shared`, which puts the last one past the bound: each
    # card's budget counts it, and the cards still read share one model of it.
    async with _saved(_values(2), _values(4), in_personal_team=True) as (
        shared,
        large,
    ):
        ok, also_ok, too_large = [
            await _in_library(server, _runs(*subs))
            for subs in ((shared,), (shared,), (shared, large))
        ]
        monkeypatch.setattr(graph_db, "MAX_SUB_GRAPH_ROWS", 5)
        built = mocker.spy(graph_db, "graph_model_reusing_sub_graph_models")
        caplog.clear()
        with caplog.at_level(logging.ERROR):
            batch = await _get_many.get_library_agents_by_ids(
                [ok, also_ok, too_large], DEFAULT_USER_ID
            )

    assert [agent.id for agent in batch] == [ok, also_ok]
    # The bound reports the hit; dropping the card is the same event.
    assert [r.name for r in _errors(caplog)] == [graph_db.__name__]
    assert len({id(graph.sub_graphs[0]) for graph in built.spy_return_list}) == 1


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "version", ["1", 1.0, True, 1.5, "abc", {"x": 1}, None, "2147483648"]
)
async def test_the_walk_reads_a_version_as_the_executor_does(
    server: SpinTestServer, version: object
):
    # A draft's fields are never schema-checked, so the walk counts a sub-workflow
    # exactly when the block's own schema would run it, and passes over the rest.
    async with _saved(_values(1)) as (sub,):
        parent = _runs(sub)
        parent.nodes[0].input_default["graph_version"] = version
        try:
            accepted = AgentExecutorBlock.Input.model_validate(
                dict(parent.nodes[0].input_default)
            )
        except ValidationError:
            runs = False
        else:
            runs = accepted.graph_version == sub.version

        async with _saved(parent) as (saved,):
            read = await _read(saved)

    assert read and [g.id for g in read.sub_graphs] == ([sub.id] if runs else [])


async def _read(graph: Graph):
    return await get_graph(
        graph.id, graph.version, user_id=DEFAULT_USER_ID, include_subgraphs=True
    )


async def _check_for_marketplace(graph: Graph):
    row = await AgentGraph.prisma().find_first_or_raise(
        where={"id": graph.id}, include={"Nodes": True}
    )
    return await foreign_sub_graph_refs(row)


def _errors(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [record for record in caplog.records if record.levelno == logging.ERROR]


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
async def _saved(
    *graphs: Graph, in_personal_team: bool = False
) -> AsyncIterator[tuple[Graph, ...]]:
    """*graphs*, saved naming no workspace (in the personal org, as every
    save naming none is), or *in_personal_team*, where the API saves a
    workflow and so where its sub-workflows have to be."""
    placement: dict[str, str | None] = {}
    if in_personal_team:
        organization_id, team_id = await get_user_default_team(DEFAULT_USER_ID)
        placement = {"organization_id": organization_id, "team_id": team_id}
    created: list[Graph] = []
    try:
        for graph in graphs:
            await create_graph(graph, DEFAULT_USER_ID, **placement)
            created.append(graph)
        yield graphs
    finally:
        for graph in created:
            await delete_graph(graph.id, user_id=DEFAULT_USER_ID)
