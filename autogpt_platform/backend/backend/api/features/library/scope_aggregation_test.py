from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.api.features.library import db
from backend.api.features.library._schedule_info import _fetch_schedule_info
from backend.api.features.library.model import ScheduleInfo


def _agent(team_id: str | None):
    return SimpleNamespace(
        agentGraphId="graph-1",
        agentGraphVersion=3,
        organizationId="org-1",
        teamId=team_id,
    )


@pytest.mark.asyncio
async def test_execution_counts_are_grouped_by_exact_agent_scope(mocker) -> None:
    client = MagicMock(
        group_by=AsyncMock(
            return_value=[
                {
                    "agentGraphId": "graph-1",
                    "agentGraphVersion": 3,
                    "organizationId": "org-1",
                    "teamId": "team-b",
                    "_count": {"_all": 2},
                }
            ]
        )
    )
    mocker.patch("prisma.models.AgentGraphExecution.prisma", return_value=client)

    result = await db._fetch_execution_counts(
        "user-1", [_agent(None), _agent("team-b")]
    )

    assert result == {("graph-1", 3, "org-1", "team-b"): 2}
    where = client.group_by.await_args.kwargs["where"]
    assert where["OR"] == [
        {
            "agentGraphId": "graph-1",
            "agentGraphVersion": 3,
            "organizationId": "org-1",
            "teamId": None,
        },
        {
            "agentGraphId": "graph-1",
            "agentGraphVersion": 3,
            "organizationId": "org-1",
            "teamId": "team-b",
        },
    ]


@pytest.mark.asyncio
async def test_schedule_info_is_keyed_by_exact_agent_scope(mocker) -> None:
    scheduler = MagicMock(
        get_graph_execution_schedules=AsyncMock(
            return_value=[
                SimpleNamespace(
                    graph_id="graph-1",
                    graph_version=3,
                    organization_id="org-1",
                    team_id="team-b",
                    next_run_time="2026-08-28T12:00:00+00:00",
                )
            ]
        )
    )
    mocker.patch(
        "backend.api.features.library._schedule_info.get_scheduler_client",
        return_value=scheduler,
    )

    result = await _fetch_schedule_info("user-1", exact_scope=True)

    assert result == ScheduleInfo(
        next_runs={("graph-1", 3, "org-1", "team-b"): "2026-08-28T12:00:00+00:00"}
    )


@pytest.mark.asyncio
async def test_latest_runs_are_read_in_exact_scope(mocker) -> None:
    client = MagicMock(find_many=AsyncMock(return_value=[]))
    mocker.patch(
        "backend.data.execution.GraphExecutionListRow.prisma", return_value=client
    )
    agent = SimpleNamespace(AgentGraph=SimpleNamespace(id="graph-1", version=3))

    await db.attach_latest_runs("user-1", [agent], execution_scope=("org-1", None))

    assert client.find_many.await_args.kwargs["where"] == {
        "userId": "user-1",
        "agentGraphId": "graph-1",
        "agentGraphVersion": 3,
        "organizationId": "org-1",
        "teamId": None,
    }
