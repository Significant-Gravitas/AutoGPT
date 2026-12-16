from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.copilot.model import ChatSession
from backend.copilot.tools.models import ResponseType, ScheduleCreatedResponse
from backend.copilot.tools.run_agent import RunAgentTool
from backend.data.scoped_writes import ScopedWriteRefused
from backend.executor.scheduler import GraphExecutionJobInfo
from backend.util.tenancy_urls import library_agent_path
from backend.util.timezone_utils import convert_utc_time_to_user_timezone

_PATH = "backend.copilot.tools.run_agent"


@pytest.mark.asyncio
async def test_a_schedule_runs_the_workflow_version_it_was_asked_for():
    """The library entry can point at another version of the workflow; the
    schedule takes the version run_agent resolved and showed."""
    session = ChatSession.new("owner", dry_run=False)
    session.organization_id = "org"
    session.team_id = "team"
    scheduler = MagicMock(
        get_execution_schedules=AsyncMock(return_value=[]),
        add_execution_schedule=AsyncMock(side_effect=RuntimeError("captured")),
    )
    library_agent = MagicMock(graph_id="graph", graph_version=3)
    with (
        patch(
            f"{_PATH}.get_or_create_library_agent",
            AsyncMock(return_value=library_agent),
        ),
        patch(f"{_PATH}.emit_tool_display_name"),
        patch(f"{_PATH}.get_scheduler_client", return_value=scheduler),
    ):
        with pytest.raises(RuntimeError, match="captured"):
            await RunAgentTool()._schedule_agent(
                "owner",
                session,
                MagicMock(id="graph", version=5),
                {},
                {},
                "QA",
                "0 9 * * *",
                "UTC",
            )
    assert scheduler.add_execution_schedule.await_args.kwargs["graph_version"] == 5


@pytest.mark.asyncio
async def test_scheduling_a_workflow_already_scheduled_adds_no_second_one():
    """SECRT-2681: the same workflow, cron, inputs and accounts already have a
    schedule, so the existing one is handed back and nothing is added."""
    session = ChatSession.new("owner", dry_run=False)
    session.organization_id = "org"
    session.team_id = "team"
    existing = GraphExecutionJobInfo(
        schedule_id="noon-check",
        id="noon-check",
        user_id="owner",
        graph_id="graph",
        graph_version=5,
        cron="0 12 * * *",
        input_data={"repo": "AutoGPT"},
        organization_id="org",
        team_id="team",
        name="Trending check",
        next_run_time="2026-09-09T17:00:00+00:00",
        # Not UTC, so the answer's time shows whether it was converted.
        timezone="Europe/London",
    )
    scheduler = MagicMock(
        get_execution_schedules=AsyncMock(return_value=[existing]),
        add_execution_schedule=AsyncMock(),
    )
    library_agent = MagicMock(graph_id="graph", id="lib", graph_version=5)
    library_agent.name = "Trending"
    with (
        patch(
            f"{_PATH}.get_or_create_library_agent",
            AsyncMock(return_value=library_agent),
        ),
        patch(f"{_PATH}.emit_tool_display_name"),
        patch(f"{_PATH}.get_scheduler_client", return_value=scheduler),
    ):
        result = await RunAgentTool()._schedule_agent(
            "owner",
            session,
            MagicMock(id="graph", version=5),
            {},
            {"repo": "AutoGPT"},
            "Daily trending",
            "0 12 * * *",
            "Europe/London",
        )
    assert isinstance(result, ScheduleCreatedResponse)
    assert result.schedule_id == "noon-check"
    assert result.already_scheduled is True
    assert result.name == "Trending check"
    assert result.next_run_time == convert_utc_time_to_user_timezone(
        "2026-09-09T17:00:00+00:00", "Europe/London"
    )
    assert result.next_run_time != "2026-09-09T17:00:00+00:00"
    assert "no second schedule was added" in result.message
    scheduler.add_execution_schedule.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_refused_library_attach_schedules_nothing():
    """The library attach is a write checked where it writes
    (`create_library_agent`). Refused, the scheduler is never asked, so no
    job is made."""
    session = ChatSession.new("owner", dry_run=False)
    session.organization_id = "org"
    session.team_id = "team"
    scheduler = MagicMock(
        get_execution_schedules=AsyncMock(return_value=[]),
        add_execution_schedule=AsyncMock(),
    )
    with (
        patch(
            f"{_PATH}.get_or_create_library_agent",
            AsyncMock(side_effect=ScopedWriteRefused("no longer a member")),
        ),
        patch(f"{_PATH}.emit_tool_display_name"),
        patch(f"{_PATH}.get_scheduler_client", return_value=scheduler),
    ):
        with pytest.raises(ScopedWriteRefused):
            await RunAgentTool()._schedule_agent(
                "owner",
                session,
                MagicMock(id="graph", version=5),
                {},
                {},
                "QA",
                "0 9 * * *",
                "UTC",
            )

    scheduler.add_execution_schedule.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_new_schedule_answers_with_the_schedule_not_a_run():
    """Sent as a run, a client polled the schedule's id as one and got 'not
    found'; the reply now names the schedule and when it runs next."""
    session = ChatSession.new("owner", dry_run=False)
    session.organization_id = "org"
    session.team_id = "team"
    created = GraphExecutionJobInfo(
        schedule_id="job-1",
        id="job-1",
        user_id="owner",
        graph_id="graph",
        graph_version=5,
        cron="0 9 * * 1-5",
        input_data={},
        name="Weekday digest",
        next_run_time="2026-09-09T08:00:00+00:00",
        timezone="Europe/London",
    )
    scheduler = MagicMock(
        get_execution_schedules=AsyncMock(return_value=[]),
        add_execution_schedule=AsyncMock(return_value=created),
    )
    library_agent = MagicMock(
        graph_id="graph",
        id="lib",
        graph_version=5,
        organization_id="org",
        team_id="team",
    )
    library_agent.name = "Digest"
    with (
        patch(
            f"{_PATH}.get_or_create_library_agent",
            AsyncMock(return_value=library_agent),
        ),
        patch(f"{_PATH}.emit_tool_display_name"),
        patch(f"{_PATH}.get_scheduler_client", return_value=scheduler),
    ):
        result = await RunAgentTool()._schedule_agent(
            "owner",
            session,
            MagicMock(id="graph", version=5),
            {},
            {},
            "Weekday digest",
            "0 9 * * 1-5",
            "Europe/London",
        )

    assert isinstance(result, ScheduleCreatedResponse)
    assert result.model_dump(exclude_none=True) | {"message": ""} == {
        "type": ResponseType.SCHEDULE_CREATED,
        "message": "",
        "session_id": session.session_id,
        "schedule_id": "job-1",
        "next_run_time": convert_utc_time_to_user_timezone(
            "2026-09-09T08:00:00+00:00", "Europe/London"
        ),
        "is_recurring": True,
        "already_scheduled": False,
        "name": "Weekday digest",
        "cron": "0 9 * * 1-5",
        "timezone": "Europe/London",
        "graph_id": "graph",
        "graph_name": "Digest",
        "library_agent_id": "lib",
        "library_agent_link": library_agent_path("lib", "org", "team"),
    }
