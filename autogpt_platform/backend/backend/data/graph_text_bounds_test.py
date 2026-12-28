"""A graph's metadata text is bounded when it is saved.

`GraphMeta` and `GraphModel` read stored rows through `GraphBaseMeta`, so the
bound lives in the one write every save path reaches — a route, a fork, a copy
and the copilot — rather than on the model.
"""

from contextlib import asynccontextmanager
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import ValidationError

from backend.data import graph as graph_db
from backend.data.graph import (
    GRAPH_TEXT_MAX_LENGTHS,
    MAX_SUB_GRAPHS_PER_SAVE,
    Graph,
    GraphModel,
)
from backend.util.cron import MAX_CRON_LENGTH

# Module-level, so the name is not mangled by the class-scope rule.
_create_graph = vars(graph_db)["__create_graph"]


def _graph(**overrides) -> Graph:
    fields: dict = {
        "name": "a graph",
        "description": "what it does",
        "nodes": [],
        "links": [],
    }
    fields.update(overrides)
    return Graph.model_validate(fields)


@pytest.mark.asyncio
@pytest.mark.parametrize("field_name", sorted(GRAPH_TEXT_MAX_LENGTHS))
async def test_a_save_refuses_metadata_over_the_bound(field_name: str):
    max_length = GRAPH_TEXT_MAX_LENGTHS[field_name]
    graph = _graph(**{field_name: "x" * (max_length + 1)})

    # `tx=None` is enough: the check runs before the first query, which is the
    # point — no oversized row reaches the database on any save path.
    with pytest.raises(ValueError, match=f"Graph {field_name} is too long"):
        await _create_graph(None, graph, "user-1", organization_id="org-1")


class _ReachedTheFirstQuery(Exception):
    pass


def _stop_at_the_first_query(mocker) -> None:
    """A save's first query reads the stored versions of each graph ID. The
    lookup before it, of the default team a save into a personal org goes to
    (`canonical_personal_scope`), keeps the scope it is given here."""
    mocker.patch.object(
        graph_db,
        "canonical_personal_scope",
        AsyncMock(side_effect=lambda org, team, _tx=None: (org, team)),
    )
    stored_graphs = mocker.patch.object(graph_db, "AgentGraph")
    stored_graphs.prisma.side_effect = _ReachedTheFirstQuery


@asynccontextmanager
async def _unlocked(*_args, **_kwargs):
    yield


def _cron_of_length(length: int) -> str:
    return "0" * (length - len(" * * * *")) + " * * * *"


@pytest.mark.asyncio
@pytest.mark.parametrize("field_name", sorted(GRAPH_TEXT_MAX_LENGTHS))
async def test_a_save_accepts_metadata_at_the_bound(field_name: str, mocker):
    max_length = GRAPH_TEXT_MAX_LENGTHS[field_name]
    graph = _graph(**{field_name: "x" * max_length})
    _stop_at_the_first_query(mocker)

    with pytest.raises(_ReachedTheFirstQuery):
        await _create_graph(None, graph, "user-1", organization_id="org-1")


@pytest.mark.asyncio
async def test_a_workflow_named_at_the_bound_can_be_forked(mocker):
    source = _stored(mocker, name="x" * GRAPH_TEXT_MAX_LENGTHS["name"])

    with pytest.raises(_ReachedTheFirstQuery):
        await graph_db.fork_graph("graph-1", 1, "user-1", organization_id="org-1")
    assert source.name.endswith(" (copy)")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "copy_with", [graph_db.fork_graph, graph_db.copy_graph], ids=["fork", "copy"]
)
async def test_a_stored_name_over_the_bound_is_cut_to_fit(copy_with, mocker):
    limit = GRAPH_TEXT_MAX_LENGTHS["name"]
    over = "x" * 500
    sub = {"name": over, "description": "", "nodes": [], "links": []}
    source = _stored(mocker, name=over, sub_graphs=[sub])

    with pytest.raises(_ReachedTheFirstQuery):
        await copy_with("graph-1", 1, "user-1", organization_id="org-1")
    assert source.sub_graphs[0].name == "x" * (limit - 1) + "…"
    assert len(source.name) <= limit


def _stored(mocker, **overrides) -> GraphModel:
    """A stored workflow the fork or copy reads, which stops at its first query."""
    fields: dict = {
        "description": "",
        "nodes": [],
        "links": [],
        "user_id": "user-1",
        "created_at": datetime.now(UTC),
    }
    source = GraphModel.model_validate(fields | overrides)
    mocker.patch.object(graph_db, "get_graph", return_value=source)
    mocker.patch.object(graph_db, "agent_graph_attachment_barriers", _unlocked)
    mocker.patch.object(graph_db, "transaction", return_value=AsyncMock())
    _stop_at_the_first_query(mocker)
    return source


def test_a_short_name_is_forked_whole():
    assert graph_db.fork_name("a workflow") == "a workflow (copy)"


@pytest.mark.asyncio
async def test_a_sub_graph_is_bounded_too():
    sub = _graph(name="x" * (GRAPH_TEXT_MAX_LENGTHS["name"] + 1))
    graph = _graph(sub_graphs=[sub])

    with pytest.raises(ValueError, match="Graph name is too long"):
        await _create_graph(None, graph, "user-1", organization_id="org-1")


@pytest.mark.asyncio
async def test_a_save_refuses_more_sub_graphs_than_the_bound():
    graph = _graph(sub_graphs=[_graph() for _ in range(MAX_SUB_GRAPHS_PER_SAVE + 1)])

    with pytest.raises(ValueError, match="too many sub-workflows"):
        await _create_graph(None, graph, "user-1", organization_id="org-1")


@pytest.mark.asyncio
async def test_a_save_accepts_sub_graphs_at_the_bound(mocker):
    graph = _graph(sub_graphs=[_graph() for _ in range(MAX_SUB_GRAPHS_PER_SAVE)])
    _stop_at_the_first_query(mocker)

    with pytest.raises(_ReachedTheFirstQuery):
        await _create_graph(None, graph, "user-1", organization_id="org-1")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "sub_graphs, refusal",
    [
        (MAX_SUB_GRAPHS_PER_SAVE + 1, "too many sub-workflows"),
        (MAX_SUB_GRAPHS_PER_SAVE, "Graph name is too long"),
    ],
    ids=["too-many", "at-the-count"],
)
async def test_a_save_over_both_bounds_names_the_first_it_breaks(sub_graphs, refusal):
    over = "x" * (GRAPH_TEXT_MAX_LENGTHS["name"] + 1)
    subs = [_graph() for _ in range(sub_graphs - 1)] + [_graph(name=over)]
    graph = _graph(sub_graphs=subs)

    with pytest.raises(ValueError, match=refusal):
        await _create_graph(None, graph, "user-1", organization_id="org-1")


def _stored_schedules(mocker) -> list[str | None]:
    """Let the save run up to its first write and record the recommended
    schedule each graph row would be written with."""
    written: list[str | None] = []

    async def create_many(data):
        written.extend(row.get("recommendedScheduleCron") for row in data)
        raise _ReachedTheFirstQuery

    prisma = MagicMock()
    prisma.find_first = AsyncMock(return_value=None)
    prisma.find_many = AsyncMock(return_value=[])
    prisma.create_many = create_many
    mocker.patch.object(graph_db.AgentGraph, "prisma", return_value=prisma)
    return written


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cron",
    [
        "0 9 * * 1-999999999",
        "0 9 1 1-999999999 *",
        "0 9 1-999999999 * *",
        "*/0 * * * *",
        "60 * * * *",
        "0 9 * * 8",
        "not a cron",
        "0 9 31 2 *",
        _cron_of_length(MAX_CRON_LENGTH + 1),
    ],
)
async def test_a_save_drops_an_invalid_recommended_schedule(cron: str, mocker):
    written = _stored_schedules(mocker)
    graph = _graph(recommended_schedule_cron=cron)

    with pytest.raises(_ReachedTheFirstQuery):
        await _create_graph(None, graph, "user-1", organization_id="org-1")
    assert written == [None]


@pytest.mark.asyncio
async def test_a_sub_graph_invalid_recommended_schedule_is_dropped_too(mocker):
    written = _stored_schedules(mocker)
    sub = _graph(recommended_schedule_cron="0 9 * * 0-999999999")
    graph = _graph(recommended_schedule_cron="0 9 * * 1", sub_graphs=[sub])

    with pytest.raises(_ReachedTheFirstQuery):
        await _create_graph(None, graph, "user-1", organization_id="org-1")
    assert written == ["0 9 * * 1", None]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cron",
    ["0 9 * * 1-5", "*/15 * * * *", "0 8 1 1,6 *", _cron_of_length(MAX_CRON_LENGTH)],
)
async def test_a_save_keeps_a_valid_recommended_schedule(cron: str, mocker):
    written = _stored_schedules(mocker)
    graph = _graph(recommended_schedule_cron=cron)

    with pytest.raises(_ReachedTheFirstQuery):
        await _create_graph(None, graph, "user-1", organization_id="org-1")
    assert written == [cron]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "copy_with", [graph_db.fork_graph, graph_db.copy_graph], ids=["fork", "copy"]
)
@pytest.mark.parametrize(
    "cron",
    ["*/0 * * * *", _cron_of_length(MAX_CRON_LENGTH + 1)],
    ids=["invalid", "overlong"],
)
async def test_a_stored_invalid_schedule_does_not_block_a_fork_or_copy(
    copy_with, cron, mocker
):
    source = _stored(mocker, name="a workflow", recommended_schedule_cron=cron)

    with pytest.raises(_ReachedTheFirstQuery):
        await copy_with("graph-1", 1, "user-1", organization_id="org-1")
    assert source.recommended_schedule_cron is None


@pytest.mark.parametrize("field_name", sorted(GRAPH_TEXT_MAX_LENGTHS))
def test_metadata_with_a_nul_is_refused_by_the_model(field_name: str):
    """Postgres cannot store NUL in a text column, so a name, description
    or instructions carrying one is a validation error (422 at the route),
    not a database failure (500). No stored row can carry one, so unlike
    the length bound this check is safe on the model itself."""
    with pytest.raises(ValidationError, match="must not contain NUL"):
        _graph(**{field_name: "night\x00shift"})


def test_a_sub_graph_metadata_with_a_nul_is_refused_too():
    sub = {"name": "sub\x00graph", "description": "", "nodes": [], "links": []}

    with pytest.raises(ValidationError, match="must not contain NUL"):
        _graph(sub_graphs=[sub])


def test_other_control_characters_are_kept():
    graph = _graph(name="bell\x07 esc\x1b[31m tab\t")

    assert graph.name == "bell\x07 esc\x1b[31m tab\t"


@pytest.mark.asyncio
@pytest.mark.parametrize("field_name", sorted(GRAPH_TEXT_MAX_LENGTHS))
async def test_a_save_refuses_a_nul_assigned_after_validation(field_name: str):
    """Assignment does not re-run the model validator, so the save keeps a
    backstop next to the length bound."""
    graph = _graph()
    setattr(graph, field_name, "night\x00shift")

    with pytest.raises(ValueError, match=f"Workflow {field_name} must not contain NUL"):
        await _create_graph(None, graph, "user-1")
