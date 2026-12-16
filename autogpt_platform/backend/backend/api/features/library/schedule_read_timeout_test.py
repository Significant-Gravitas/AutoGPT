"""Library and Home reads must not wait on a slow scheduler.

Real database, real read paths; only the scheduler RPC client is replaced.
Before the bounded read, a scheduler that never answered held every one of
these reads for the 300s RPC timeout (BUILDER-8RR/8SK, 504s on
``/library/agents/{id}`` and ``/home``).
"""

import asyncio
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Literal
from unittest.mock import AsyncMock

import pytest
from pytest_mock import MockerFixture

from backend.api.features.home import service as home_service
from backend.api.features.library import _get_many, _schedule_info
from backend.api.features.library import db as library_db
from backend.api.features.library.model import ScheduleInfo
from backend.api.features.orgs.db import get_user_default_team
from backend.api.model import CreateGraph
from backend.blocks.agent import AgentExecutorBlock
from backend.blocks.basic import StoreValueBlock
from backend.blocks.code_executor import ExecuteCodeBlock
from backend.blocks.google.sheets import GoogleSheetsReadBlock
from backend.blocks.llm import AITextGeneratorBlock
from backend.data import graph as graph_db
from backend.data.user import get_or_create_user
from backend.executor.scheduler import GraphExecutionJobInfo
from backend.usecases.sample import create_test_graph
from backend.util.test import SpinTestServer

_READ_TIMEOUT_S = 0.5
# Generous enough for a slow CI database, far below the 60s the stub hangs.
_PROMPT_S = 5.0

SchedulerMode = Literal["healthy", "hangs", "errors"]


class _SchedulerStub:
    """Stands in for ``SchedulerClient`` at the RPC boundary."""

    def __init__(self, mode: SchedulerMode, schedules: list[GraphExecutionJobInfo]):
        self.mode = mode
        self.schedules = schedules

    async def get_graph_execution_schedules(
        self,
        graph_id: str | None = None,
        user_id: str | None = None,
        organization_id: str | None = None,
        team_ids: list[str] | None = None,
        include_paused: bool = False,
    ) -> list[GraphExecutionJobInfo]:
        await self._misbehave()
        return [
            s
            for s in self._visible(user_id, organization_id, team_ids)
            if graph_id in (None, s.graph_id)
        ]

    async def get_graph_schedule_next_runs(
        self, user_id: str, graph_id: str | None = None
    ) -> dict[str, str] | None:
        await self._misbehave()
        return None  # As while the index can't answer: the reader lists instead.

    async def get_execution_schedules(
        self,
        graph_id: str | None = None,
        user_id: str | None = None,
        session_id: str | None = None,
        kind: str | None = None,
        organization_id: str | None = None,
        team_ids: list[str] | None = None,
        include_paused: bool = False,
    ) -> list[GraphExecutionJobInfo]:
        await self._misbehave()
        return [
            s
            for s in self._visible(user_id, organization_id, team_ids)
            if kind in (None, "graph") and graph_id in (None, s.graph_id)
        ]

    def _visible(
        self,
        user_id: str | None,
        organization_id: str | None,
        team_ids: list[str] | None,
    ) -> list[GraphExecutionJobInfo]:
        """The caller's own schedules; with an organization, the ones at its
        home or in one of *team_ids*, as the scheduler reads them."""
        return [
            s
            for s in self.schedules
            if s.user_id == user_id
            and (
                organization_id is None
                or (
                    s.organization_id == organization_id
                    and s.team_id in (None, *(team_ids or []))
                )
            )
        ]

    async def _misbehave(self) -> None:
        if self.mode == "hangs":
            await asyncio.sleep(60)
        if self.mode == "errors":
            raise ConnectionError("scheduler unavailable")


async def _timed(coro):
    started = time.monotonic()
    result = await asyncio.wait_for(coro, timeout=30)
    return result, time.monotonic() - started


@pytest.fixture(autouse=True)
def no_image_or_embedding_work(mocker: MockerFixture):
    """Creating a library agent starts an unawaited image generation task and an
    embedding refresh. Neither is what this file reads, and the task would run on
    past the test that started it."""
    mocker.patch.object(library_db, "add_generated_agent_image")
    mocker.patch.object(library_db, "schedule_library_agent_embedding")


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("mode", ["healthy", "hangs", "errors"])
async def test_library_and_home_reads_do_not_wait_on_the_scheduler(
    server: SpinTestServer, monkeypatch: pytest.MonkeyPatch, mode: SchedulerMode
):
    # A new workflow's thumbnail is drawn in the background (locally, with no
    # image provider's key) and lands on its library entry whenever it is
    # done, which can be between two of the reads below. They are about the
    # schedule, so no thumbnail is drawn.
    monkeypatch.setattr(
        library_db, "add_generated_agent_image", AsyncMock(return_value=None)
    )
    user = await get_or_create_user(
        {
            "sub": str(uuid.uuid4()),
            "email": f"schedule-read-{uuid.uuid4().hex[:8]}@example.com",
            "name": "Schedule Read",
        }
    )
    graph = await server.agent_server.test_create_graph(
        CreateGraph(graph=create_test_graph()), user.id
    )
    agent = await library_db.get_library_agent_by_graph_id(user.id, graph.id)
    assert agent is not None

    next_run = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
    # A schedule runs in the organization and team of the workflow it was
    # made for, which is how the library matches it to its entry.
    schedule = GraphExecutionJobInfo(
        id=f"schedule-{uuid.uuid4().hex[:8]}",
        name="Hourly",
        next_run_time=next_run,
        user_id=user.id,
        graph_id=graph.id,
        graph_version=graph.version,
        cron="0 * * * *",
        input_data={},
        organization_id=agent.organization_id or "",
        team_id=agent.team_id,
    )
    scheduler = _SchedulerStub(mode, [schedule])
    for module in (_schedule_info, home_service):
        monkeypatch.setattr(module, "get_scheduler_client", lambda: scheduler)
        monkeypatch.setattr(
            module.settings.config, "schedule_read_timeout_seconds", _READ_TIMEOUT_S
        )
    scheduled = mode == "healthy"

    single, elapsed = await _timed(library_db.get_library_agent(agent.id, user.id))
    assert elapsed < _PROMPT_S
    assert (single.id, single.graph_id) == (agent.id, graph.id)
    assert single.is_scheduled is scheduled
    assert single.next_scheduled_run == (next_run if scheduled else None)
    # Without an answer the schedule is unknown, which the page must not show
    # as "not scheduled".
    assert single.schedule_info_unavailable is not scheduled

    listing, elapsed = await _timed(
        library_db.list_library_agents(user_id=user.id, page_size=50)
    )
    assert elapsed < _PROMPT_S
    [listed] = [a for a in listing.agents if a.id == agent.id]
    assert listed.is_scheduled is scheduled
    assert listed.schedule_info_unavailable is not scheduled

    batch, elapsed = await _timed(
        _get_many.get_library_agents_by_ids([agent.id, "missing-id"], user.id)
    )
    assert elapsed < _PROMPT_S
    # The batch answers exactly what the single read does, for every card.
    assert [a.model_dump() for a in batch] == [single.model_dump()]

    home, elapsed = await _timed(home_service.build_home_dashboard(user_id=user.id))
    assert elapsed < _PROMPT_S
    upcoming_ids = [task.id for task in home.upcoming_tasks]
    assert upcoming_ids == ([schedule.id] if scheduled else [])
    assert home.schedules_unavailable is not scheduled


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode, schedules, expected",
    [
        ("healthy", True, ScheduleInfo(next_runs={"graph-1": "2030-01-01T09:00:00"})),
        # A scheduler that answers with no schedules: known to be none.
        ("healthy", False, ScheduleInfo()),
        ("hangs", True, ScheduleInfo(available=False)),
        ("errors", True, ScheduleInfo(available=False)),
    ],
)
async def test_schedule_info_is_unknown_only_when_the_scheduler_did_not_answer(
    monkeypatch: pytest.MonkeyPatch,
    mode: SchedulerMode,
    schedules: bool,
    expected: ScheduleInfo,
):
    schedule = GraphExecutionJobInfo(
        id="schedule-1",
        name="Daily",
        next_run_time="2030-01-01T09:00:00",
        user_id="user-1",
        graph_id="graph-1",
        graph_version=1,
        cron="0 9 * * *",
        input_data={},
    )
    scheduler = _SchedulerStub(mode, [schedule] if schedules else [])
    monkeypatch.setattr(_schedule_info, "get_scheduler_client", lambda: scheduler)
    monkeypatch.setattr(
        _schedule_info.settings.config,
        "schedule_read_timeout_seconds",
        _READ_TIMEOUT_S,
    )

    info = await asyncio.wait_for(
        _schedule_info._fetch_schedule_info("user-1"), timeout=30
    )

    assert info == expected


@pytest.mark.asyncio(loop_scope="session")
async def test_batch_read_leaves_out_other_users_agents(server: SpinTestServer):
    owner, stranger = [
        await get_or_create_user(
            {
                "sub": str(uuid.uuid4()),
                "email": f"batch-{uuid.uuid4().hex[:8]}@example.com",
                "name": "Batch Read",
            }
        )
        for _ in range(2)
    ]
    graph = await server.agent_server.test_create_graph(
        CreateGraph(graph=create_test_graph()), owner.id
    )
    agent = await library_db.get_library_agent_by_graph_id(owner.id, graph.id)
    assert agent is not None

    assert await _get_many.get_library_agents_by_ids([agent.id], stranger.id) == []
    assert [
        a.id for a in await _get_many.get_library_agents_by_ids([agent.id], owner.id)
    ] == [agent.id]


@pytest.mark.asyncio(loop_scope="session")
async def test_batch_read_converts_and_walks_a_sub_agent_its_agents_share_once(
    server: SpinTestServer, mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch
):
    user_id, agent_ids = await _agents_running_one_sub_agent(
        graph_db.Node(block_id=ExecuteCodeBlock().id)
    )
    node_from_db = mocker.spy(graph_db.NodeModel, "from_db")
    lookups = _count_block_lookups(monkeypatch)

    async def _no_schedules(*args: object, **kwargs: object) -> ScheduleInfo:
        return ScheduleInfo()

    # Both reads answer the same about schedules, so the comparison below is
    # about the converted models: a scheduler read that times out in one of the
    # two and not the other differs on availability alone. Each module binds the
    # name itself, so both are patched.
    monkeypatch.setattr(_get_many, "_fetch_schedule_info", _no_schedules)
    monkeypatch.setattr(library_db, "_fetch_schedule_info", _no_schedules)

    batch = await _get_many.get_library_agents_by_ids(agent_ids, user_id)

    # Each agent's own node and the sub-agent's node are converted once.
    assert node_from_db.call_count == 3 + 1
    batch_lookups = lookups.pop(ExecuteCodeBlock().id, 0)
    singles = [
        await library_db.get_library_agent(agent_id, user_id) for agent_id in agent_ids
    ]
    # Read one by one, each card walks the shared sub-agent for itself; the
    # batch walks it once for all of them. The conversion count above pins that
    # exactly; this is the lookup consequence, compared by direction because a
    # batch read and a single read do not look a block up the same number of
    # times per conversion.
    assert 0 < batch_lookups < lookups.pop(ExecuteCodeBlock().id, 0)
    assert [a.model_dump() for a in batch] == [a.model_dump() for a in singles]
    for agent in batch:
        assert agent.credentials_input_schema is not None
        assert "e2b_api_key_credentials" in agent.credentials_input_schema["properties"]


@pytest.mark.asyncio(loop_scope="session")
async def test_batch_read_walks_a_failing_sub_agent_once(
    server: SpinTestServer, monkeypatch: pytest.MonkeyPatch
):
    user_id, agent_ids = await _agents_running_one_sub_agent(
        graph_db.Node(
            block_id=AITextGeneratorBlock().id,
            input_default={"prompt": "Hi", "model": "no-such-model"},
        )
    )
    lookups = _count_block_lookups(monkeypatch)

    with pytest.raises(ValueError, match="no-such-model"):
        await library_db.get_library_agent(agent_ids[0], user_id)
    single_lookups = lookups.pop(AITextGeneratorBlock().id, 0)
    assert single_lookups > 0

    healthy = await _create_graph(
        graph_db.Graph(
            name="Healthy",
            description="",
            nodes=[graph_db.Node(block_id=StoreValueBlock().id)],
        ),
        user_id,
    )
    [healthy_agent] = await library_db.create_library_agent(
        healthy, user_id, create_library_agents_for_sub_graphs=False
    )

    batch = await _get_many.get_library_agents_by_ids(
        [*agent_ids, healthy_agent.id], user_id
    )

    # The broken cards are left out; the one that reads fine still answers.
    assert [agent.id for agent in batch] == [healthy_agent.id]
    assert lookups.pop(AITextGeneratorBlock().id, 0) == single_lookups


@pytest.mark.asyncio(loop_scope="session")
async def test_batch_read_clears_picked_files_in_a_sub_agent_the_reader_does_not_own(
    server: SpinTestServer, mocker: MockerFixture
):
    owner, reader = await _new_user(), await _new_user()
    picked_file = {
        "_credentials_id": "owner-cred",
        "id": "file-123",
        "name": "test.xlsx",
        "mimeType": "application/vnd.google-apps.spreadsheet",
    }
    sub_agent = await _create_graph(
        graph_db.Graph(
            name="Sub-agent",
            description="",
            nodes=[
                graph_db.Node(
                    block_id=GoogleSheetsReadBlock().id,
                    input_default={"spreadsheet": picked_file, "range": "A1"},
                )
            ],
        ),
        owner.id,
    )
    caller = await _create_graph(
        graph_db.Graph(
            name="Caller",
            description="",
            nodes=[
                graph_db.Node(
                    block_id=AgentExecutorBlock().id,
                    input_default=_runs(sub_agent, owner.id),
                )
            ],
        ),
        owner.id,
    )
    [agent] = await library_db.create_library_agent(
        caller, reader.id, create_library_agents_for_sub_graphs=False
    )
    [owner_agent] = await library_db.create_library_agent(
        caller, owner.id, create_library_agents_for_sub_graphs=False
    )
    built = mocker.spy(graph_db, "graph_model_reusing_sub_graph_models")

    await _get_many.get_library_agents_by_ids([agent.id], reader.id)
    await _get_many.get_library_agents_by_ids([owner_agent.id], owner.id)

    # Both directions: clearing every reader's picked files would pass the
    # first assertion alone.
    reader_graph, owner_graph = built.spy_return_list
    [reader_sub_graph] = reader_graph.sub_graphs
    [owner_sub_graph] = owner_graph.sub_graphs
    assert reader_sub_graph.nodes[0].input_default["spreadsheet"] is None
    assert owner_sub_graph.nodes[0].input_default["spreadsheet"] == picked_file


def _count_block_lookups(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """Counts each `Node.block` lookup by block id; walking a graph's nodes
    looks up each node's block."""
    lookups: dict[str, int] = {}
    block = graph_db.Node.block

    def counting(node: graph_db.Node):
        lookups[node.block_id] = lookups.get(node.block_id, 0) + 1
        return block.fget(node)

    monkeypatch.setattr(graph_db.Node, "block", property(counting))
    return lookups


async def _agents_running_one_sub_agent(
    sub_agent_node: graph_db.Node,
) -> tuple[str, list[str]]:
    """A new user's id, and the ids of three of their library agents that are
    each one node running the same sub-agent, itself the one node given."""
    user = await _new_user()
    sub_agent = await _create_graph(
        graph_db.Graph(name="Sub-agent", description="", nodes=[sub_agent_node]),
        user.id,
    )
    runs_sub_agent = _runs(sub_agent, user.id)
    agent_ids: list[str] = []
    for i in range(3):
        graph = await _create_graph(
            graph_db.Graph(
                name=f"Caller {i}",
                description="",
                nodes=[
                    graph_db.Node(
                        block_id=AgentExecutorBlock().id, input_default=runs_sub_agent
                    )
                ],
            ),
            user.id,
        )
        [agent] = await library_db.create_library_agent(
            graph, user.id, create_library_agents_for_sub_graphs=False
        )
        agent_ids.append(agent.id)
    return user.id, agent_ids


async def _create_graph(graph: graph_db.Graph, user_id: str) -> graph_db.GraphModel:
    """*graph* saved in *user_id*'s personal team, where their library entries
    go: an entry is made only for a version owned where it is made."""
    organization_id, team_id = await get_user_default_team(user_id)
    return await graph_db.create_graph(
        graph, user_id, organization_id=organization_id, team_id=team_id
    )


def _runs(sub_agent: graph_db.GraphModel, user_id: str) -> dict:
    return {
        "user_id": user_id,
        "graph_id": sub_agent.id,
        "graph_version": sub_agent.version,
        "inputs": {},
        "input_schema": {},
        "output_schema": {},
    }


async def _new_user():
    return await get_or_create_user(
        {
            "sub": str(uuid.uuid4()),
            "email": f"batch-{uuid.uuid4().hex[:8]}@example.com",
            "name": "Batch Read",
        }
    )
