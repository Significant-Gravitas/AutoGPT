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

from backend.api.features.home import service as home_service
from backend.api.features.library import _get_many, _schedule_info
from backend.api.features.library import db as library_db
from backend.api.features.library.model import ScheduleInfo
from backend.api.model import CreateGraph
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
