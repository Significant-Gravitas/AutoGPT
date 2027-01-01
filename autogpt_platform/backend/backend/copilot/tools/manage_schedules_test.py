"""Tests for ListSchedulesTool and DeleteScheduleTool."""

from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from prisma.errors import ClientNotConnectedError

from backend.copilot.model import ChatSession
from backend.copilot.tools.manage_schedules import (
    DeleteScheduleTool,
    ListSchedulesTool,
    PauseScheduleTool,
    ResumeScheduleTool,
    ScheduleDeletedResponse,
    ScheduleListResponse,
    ScheduleToggledResponse,
)
from backend.copilot.tools.models import ErrorResponse
from backend.executor.scheduler import CopilotTurnJobInfo, GraphExecutionJobInfo
from backend.util.exceptions import NotFoundError

from ._test_data import make_session

_USER = "test-user-schedules"
_SCHEDULES_PATH = "backend.copilot.tools.manage_schedules"


def _make_graph_info(
    *, schedule_id: str = "sched-1", expert_id: str | None = None
) -> GraphExecutionJobInfo:
    return GraphExecutionJobInfo(
        schedule_id=schedule_id,
        user_id=_USER,
        graph_id="graph-1",
        graph_version=1,
        agent_name="My Schedule",
        cron="*/5 * * * *",
        input_data={"input": "data"},
        input_credentials={},
        id=schedule_id,
        name="My Schedule",
        next_run_time="2026-04-13T12:00:00",
        timezone="UTC",
        expert_id=expert_id,
    )


def _make_copilot_info(
    *, schedule_id: str = "cop-1", expert_id: str | None = None
) -> CopilotTurnJobInfo:
    # A day ahead, so a resume isn't refused as past due.
    run_at = datetime.now(timezone.utc).replace(microsecond=0) + timedelta(days=1)
    return CopilotTurnJobInfo(
        schedule_id=schedule_id,
        user_id=_USER,
        session_id="session-xyz",
        message="check CI on PR #999",
        run_at=run_at,
        id=schedule_id,
        name="copilot turn (session session-)",
        next_run_time=run_at.isoformat(),
        timezone="UTC",
        expert_id=expert_id,
    )


@pytest.fixture
def list_tool():
    return ListSchedulesTool()


@pytest.fixture(autouse=True)
def forget_streak(mocker):
    """The failure-streak cleanup a delete does, which reaches the database."""
    forget = AsyncMock()
    mocker.patch(
        f"{_SCHEDULES_PATH}.scheduled_chats_db",
        return_value=MagicMock(forget_scheduled_chat=forget),
    )
    return forget


@pytest.fixture
def delete_tool():
    return DeleteScheduleTool()


@pytest.fixture
def session():
    return make_session(_USER)


# ── ListSchedulesTool ──────────────────────────────────────────────


@pytest.mark.asyncio
async def test_list_schedules_no_auth(list_tool, session):
    result = await list_tool._execute(user_id=None, session=session)
    assert isinstance(result, ErrorResponse)
    assert result.error == "auth_required"


@pytest.mark.asyncio
async def test_list_schedules_returns_graph_kind(list_tool, session):
    mock_client = AsyncMock()
    mock_client.get_execution_schedules = AsyncMock(return_value=[_make_graph_info()])

    with patch(
        f"{_SCHEDULES_PATH}.get_scheduler_client",
        return_value=mock_client,
    ):
        result = await list_tool._execute(user_id=_USER, session=session)

    assert isinstance(result, ScheduleListResponse)
    assert len(result.schedules) == 1
    summary = result.schedules[0]
    assert summary.schedule_id == "sched-1"
    assert summary.kind == "graph"
    assert summary.cron == "*/5 * * * *"
    assert summary.graph_id == "graph-1"
    assert summary.graph_version == 1
    assert summary.session_id is None
    assert summary.message is None


@pytest.mark.asyncio
async def test_list_schedules_returns_copilot_turn_kind(list_tool, session):
    info = _make_copilot_info()
    mock_client = AsyncMock()
    mock_client.get_execution_schedules = AsyncMock(return_value=[info])

    with patch(
        f"{_SCHEDULES_PATH}.get_scheduler_client",
        return_value=mock_client,
    ):
        result = await list_tool._execute(user_id=_USER, session=session)

    assert isinstance(result, ScheduleListResponse)
    assert len(result.schedules) == 1
    summary = result.schedules[0]
    assert summary.schedule_id == "cop-1"
    assert summary.kind == "copilot_turn"
    assert summary.session_id == "session-xyz"
    assert summary.message == "check CI on PR #999"
    assert info.run_at is not None
    assert summary.run_at == info.run_at.isoformat()
    assert summary.graph_id is None
    assert summary.graph_version is None


@pytest.mark.asyncio
async def test_list_schedules_returns_mixed_kinds(list_tool, session):
    mock_client = AsyncMock()
    mock_client.get_execution_schedules = AsyncMock(
        return_value=[_make_graph_info(), _make_copilot_info()]
    )

    with patch(
        f"{_SCHEDULES_PATH}.get_scheduler_client",
        return_value=mock_client,
    ):
        result = await list_tool._execute(user_id=_USER, session=session)

    assert isinstance(result, ScheduleListResponse)
    assert len(result.schedules) == 2
    assert {s.kind for s in result.schedules} == {"graph", "copilot_turn"}


@pytest.mark.asyncio
async def test_list_schedules_empty(list_tool, session):
    mock_client = AsyncMock()
    mock_client.get_execution_schedules = AsyncMock(return_value=[])

    with patch(
        f"{_SCHEDULES_PATH}.get_scheduler_client",
        return_value=mock_client,
    ):
        result = await list_tool._execute(user_id=_USER, session=session)

    assert isinstance(result, ScheduleListResponse)
    assert len(result.schedules) == 0
    assert "No schedules" in result.message


@pytest.mark.asyncio
async def test_list_schedules_by_library_agent(list_tool, session):
    mock_agent = MagicMock(graph_id="graph-42", organization_id=None, team_id=None)
    mock_client = AsyncMock()
    mock_client.get_execution_schedules = AsyncMock(return_value=[])

    with (
        patch(
            f"{_SCHEDULES_PATH}.library_db",
            return_value=MagicMock(
                get_library_agent=AsyncMock(return_value=mock_agent)
            ),
        ),
        patch(
            f"{_SCHEDULES_PATH}.get_scheduler_client",
            return_value=mock_client,
        ),
    ):
        result = await list_tool._execute(
            user_id=_USER,
            session=session,
            library_agent_id="lib-agent-1",
        )

    assert isinstance(result, ScheduleListResponse)
    mock_client.get_execution_schedules.assert_called_once_with(
        graph_id="graph-42",
        user_id=_USER,
        organization_id=None,
        team_ids=[],
        include_paused=True,
    )


@pytest.mark.asyncio
async def test_list_schedules_library_agent_not_found(list_tool, session):
    with patch(
        f"{_SCHEDULES_PATH}.library_db",
        return_value=MagicMock(
            get_library_agent=AsyncMock(side_effect=NotFoundError("not found"))
        ),
    ):
        result = await list_tool._execute(
            user_id=_USER,
            session=session,
            library_agent_id="missing",
        )

    assert isinstance(result, ErrorResponse)
    assert result.error == "library_agent_not_found"


@pytest.mark.parametrize(("in_library", "listed"), [(True, True), (False, False)])
@pytest.mark.asyncio
async def test_list_schedules_by_a_graph_id_not_in_the_library_is_an_error(
    list_tool, session, in_library, listed
):
    """A graph_id filter naming no workflow in the library is graph_not_found,
    not an empty list."""
    mock_client = AsyncMock()
    mock_client.get_execution_schedules = AsyncMock(return_value=[])
    with (
        patch(
            "backend.copilot.tools.external_scope.library_db",
            return_value=MagicMock(
                get_library_agent_id_in_tenant=AsyncMock(
                    return_value="lib-9" if in_library else None
                )
            ),
        ),
        patch(f"{_SCHEDULES_PATH}.get_scheduler_client", return_value=mock_client),
    ):
        result = await list_tool._execute(
            user_id=_USER, session=session, graph_id="graph-9"
        )

    if listed:
        assert isinstance(result, ScheduleListResponse)
        # In the chat's organization and team, which `session` leaves unset.
        mock_client.get_execution_schedules.assert_awaited_once_with(
            graph_id="graph-9",
            user_id=_USER,
            organization_id=None,
            team_ids=[],
            include_paused=True,
        )
    else:
        assert isinstance(result, ErrorResponse)
        assert result.error == "graph_not_found"
        assert "Omit graph_id to list every schedule." in result.message
        mock_client.get_execution_schedules.assert_not_awaited()


@pytest.mark.parametrize("graph_id", ["", "   "], ids=["empty", "blank"])
@pytest.mark.asyncio
async def test_list_schedules_by_an_empty_graph_id_is_an_error(
    list_tool, session, graph_id
):
    """An empty graph_id names no workflow, as a blank one doesn't: an error,
    not the whole list. Only omitting it lists every schedule."""
    mock_client = AsyncMock()
    mock_client.get_execution_schedules = AsyncMock(return_value=[])
    with (
        patch(
            "backend.copilot.tools.external_scope.library_db",
            return_value=MagicMock(
                get_library_agent_id_in_tenant=AsyncMock(return_value=None)
            ),
        ),
        patch(f"{_SCHEDULES_PATH}.get_scheduler_client", return_value=mock_client),
    ):
        result = await list_tool._execute(
            user_id=_USER, session=session, graph_id=graph_id
        )

    assert isinstance(result, ErrorResponse)
    assert result.error == "graph_not_found"
    mock_client.get_execution_schedules.assert_not_awaited()


@pytest.mark.parametrize(
    ("session_expert_id", "expected_ids"),
    [
        (None, ["autopilot", "expert-a-job", "expert-b-job"]),
        ("expert-a", ["expert-a-job"]),
        ("expert-b", ["expert-b-job"]),
    ],
)
@pytest.mark.asyncio
async def test_list_schedules_autopilot_sees_all_experts_see_their_own(
    list_tool, session_expert_id, expected_ids
):
    scoped_session = make_session(_USER, expert_id=session_expert_id)
    mock_client = AsyncMock()
    mock_client.get_execution_schedules = AsyncMock(
        return_value=[
            _make_graph_info(schedule_id="autopilot", expert_id=None),
            _make_graph_info(schedule_id="expert-a-job", expert_id="expert-a"),
            _make_copilot_info(schedule_id="expert-b-job", expert_id="expert-b"),
        ]
    )

    with patch(f"{_SCHEDULES_PATH}.get_scheduler_client", return_value=mock_client):
        result = await list_tool._execute(user_id=_USER, session=scoped_session)

    assert isinstance(result, ScheduleListResponse)
    assert [schedule.schedule_id for schedule in result.schedules] == expected_ids
    assert all(
        schedule.expert_id == schedule.schedule_id.removesuffix("-job")
        for schedule in result.schedules
        if schedule.schedule_id != "autopilot"
    )


# ── DeleteScheduleTool ─────────────────────────────────────────────


@pytest.mark.asyncio
async def test_delete_schedule_no_auth(delete_tool, session):
    result = await delete_tool._execute(user_id=None, session=session)
    assert isinstance(result, ErrorResponse)
    assert result.error == "auth_required"


@pytest.mark.asyncio
async def test_delete_schedule_missing_id(delete_tool, session):
    result = await delete_tool._execute(user_id=_USER, session=session)
    assert isinstance(result, ErrorResponse)
    assert result.error == "missing_schedule_id"


@pytest.mark.asyncio
async def test_delete_schedule_success(delete_tool, session, forget_streak):
    mock_client = AsyncMock()
    mock_client.get_execution_schedules = AsyncMock(return_value=[_make_graph_info()])
    mock_client.delete_schedule = AsyncMock()

    with patch(
        f"{_SCHEDULES_PATH}.get_scheduler_client",
        return_value=mock_client,
    ):
        result = await delete_tool._execute(
            user_id=_USER,
            session=session,
            schedule_id="sched-1",
        )

    assert isinstance(result, ScheduleDeletedResponse)
    assert result.schedule_id == "sched-1"
    mock_client.delete_schedule.assert_called_once_with(
        schedule_id="sched-1",
        user_id=_USER,
        organization_id=None,
        team_ids=[],
    )
    # As the delete route does: a paused follow-up leaves no paused ghost.
    forget_streak.assert_awaited_once_with(_USER, "sched-1")


@pytest.mark.asyncio
async def test_a_delete_whose_streak_cleanup_fails_still_says_deleted(
    delete_tool, session, forget_streak
):
    forget_streak.side_effect = RuntimeError("db blip")
    mock_client = AsyncMock()
    mock_client.get_execution_schedules = AsyncMock(return_value=[_make_graph_info()])
    mock_client.delete_schedule = AsyncMock()

    with patch(f"{_SCHEDULES_PATH}.get_scheduler_client", return_value=mock_client):
        result = await delete_tool._execute(
            user_id=_USER, session=session, schedule_id="sched-1"
        )

    assert isinstance(result, ScheduleDeletedResponse)


@pytest.mark.asyncio
async def test_delete_schedule_not_found(delete_tool, session):
    mock_client = AsyncMock()
    mock_client.get_execution_schedules = AsyncMock(return_value=[_make_graph_info()])
    mock_client.delete_schedule = AsyncMock(side_effect=NotFoundError("Job not found"))

    with patch(
        f"{_SCHEDULES_PATH}.get_scheduler_client",
        return_value=mock_client,
    ):
        result = await delete_tool._execute(
            user_id=_USER,
            session=session,
            schedule_id="missing",
        )

    assert isinstance(result, ErrorResponse)
    assert result.error == "schedule_not_found"


@pytest.mark.asyncio
async def test_delete_schedule_not_authorized(delete_tool, session):
    from backend.util.exceptions import NotAuthorizedError

    mock_client = AsyncMock()
    mock_client.get_execution_schedules = AsyncMock(return_value=[_make_graph_info()])
    mock_client.delete_schedule = AsyncMock(
        side_effect=NotAuthorizedError("wrong user")
    )

    with patch(
        f"{_SCHEDULES_PATH}.get_scheduler_client",
        return_value=mock_client,
    ):
        result = await delete_tool._execute(
            user_id=_USER,
            session=session,
            schedule_id="sched-1",
        )

    assert isinstance(result, ErrorResponse)
    assert result.error == "not_authorized"


@pytest.mark.parametrize(
    ("session_expert_id", "target_expert_id"),
    [
        ("expert-a", None),
        ("expert-a", "expert-b"),
        ("expert-b", "expert-a"),
    ],
)
@pytest.mark.asyncio
async def test_delete_schedule_refuses_cross_expert_job(
    delete_tool, session_expert_id, target_expert_id
):
    scoped_session = make_session(_USER, expert_id=session_expert_id)
    mock_client = AsyncMock()
    mock_client.get_execution_schedules = AsyncMock(
        return_value=[
            _make_graph_info(schedule_id="foreign-job", expert_id=target_expert_id)
        ]
    )
    mock_client.delete_schedule = AsyncMock()

    with patch(f"{_SCHEDULES_PATH}.get_scheduler_client", return_value=mock_client):
        result = await delete_tool._execute(
            user_id=_USER,
            session=scoped_session,
            schedule_id="foreign-job",
        )

    assert isinstance(result, ErrorResponse)
    assert result.error == "schedule_not_found"
    mock_client.delete_schedule.assert_not_awaited()


@pytest.mark.asyncio
async def test_delete_schedule_allows_same_expert_job(delete_tool):
    scoped_session = make_session(_USER, expert_id="expert-a")
    mock_client = AsyncMock()
    mock_client.get_execution_schedules = AsyncMock(
        return_value=[_make_graph_info(schedule_id="expert-job", expert_id="expert-a")]
    )
    mock_client.delete_schedule = AsyncMock()

    with patch(f"{_SCHEDULES_PATH}.get_scheduler_client", return_value=mock_client):
        result = await delete_tool._execute(
            user_id=_USER,
            session=scoped_session,
            schedule_id="expert-job",
        )

    assert isinstance(result, ScheduleDeletedResponse)
    mock_client.delete_schedule.assert_awaited_once_with(
        schedule_id="expert-job",
        user_id=_USER,
        organization_id=None,
        team_ids=[],
    )


@pytest.mark.asyncio
async def test_autopilot_can_delete_an_expert_schedule(delete_tool, session):
    mock_client = AsyncMock()
    mock_client.get_execution_schedules = AsyncMock(
        return_value=[_make_graph_info(schedule_id="expert-job", expert_id="expert-a")]
    )
    mock_client.delete_schedule = AsyncMock()

    with patch(f"{_SCHEDULES_PATH}.get_scheduler_client", return_value=mock_client):
        result = await delete_tool._execute(
            user_id=_USER, session=session, schedule_id="expert-job"
        )

    assert isinstance(result, ScheduleDeletedResponse)
    mock_client.delete_schedule.assert_awaited_once()


@pytest.mark.parametrize(
    ("tool", "method", "session_expert_id"),
    [
        (PauseScheduleTool(), "pause_schedule", None),
        (ResumeScheduleTool(), "resume_schedule", None),
        (PauseScheduleTool(), "pause_schedule", "expert-a"),
    ],
)
@pytest.mark.asyncio
async def test_pause_and_resume_within_scope(tool, method, session_expert_id):
    scoped_session = make_session(_USER, expert_id=session_expert_id)
    mock_client = AsyncMock()
    mock_client.get_execution_schedules = AsyncMock(
        return_value=[_make_graph_info(schedule_id="expert-job", expert_id="expert-a")]
    )
    setattr(mock_client, method, AsyncMock(return_value=True))

    with patch(f"{_SCHEDULES_PATH}.get_scheduler_client", return_value=mock_client):
        result = await tool._execute(
            user_id=_USER, session=scoped_session, schedule_id="expert-job"
        )

    assert isinstance(result, ScheduleToggledResponse)
    getattr(mock_client, method).assert_awaited_once_with("expert-job", _USER)


@pytest.mark.asyncio
async def test_expert_cannot_pause_another_experts_schedule():
    scoped_session = make_session(_USER, expert_id="expert-b")
    mock_client = AsyncMock()
    mock_client.get_execution_schedules = AsyncMock(
        return_value=[_make_graph_info(schedule_id="expert-job", expert_id="expert-a")]
    )
    mock_client.pause_schedule = AsyncMock()

    with patch(f"{_SCHEDULES_PATH}.get_scheduler_client", return_value=mock_client):
        result = await PauseScheduleTool()._execute(
            user_id=_USER, session=scoped_session, schedule_id="expert-job"
        )

    assert isinstance(result, ErrorResponse) and result.error == "schedule_not_found"
    mock_client.pause_schedule.assert_not_awaited()


@pytest.mark.parametrize(
    ("tool", "method"),
    [
        (PauseScheduleTool(), "pause_schedule"),
        (ResumeScheduleTool(), "resume_schedule"),
    ],
)
@pytest.mark.parametrize(
    ("organization_id", "reached"), [("org-1", True), ("org-2", False)]
)
@pytest.mark.asyncio
async def test_an_mcp_call_pauses_or_resumes_only_its_organizations_schedules(
    tool, method, organization_id, reached
):
    """An MCP call is held to its credential's organization, as delete is."""
    mcp_session = ChatSession.new(
        _USER,
        dry_run=False,
        origin="automation",
        organization_id="org-1",
        team_id="team-1",
    )
    mcp_session.external_caller = True
    # In the call's team: a schedule is reached only in exactly the chat's
    # organization and team.
    job = _make_graph_info(schedule_id="org-job").model_copy(
        update={"organization_id": organization_id, "team_id": "team-1"}
    )
    mock_client = AsyncMock()
    mock_client.get_execution_schedules = AsyncMock(return_value=[job])
    setattr(mock_client, method, AsyncMock(return_value=True))

    with patch(f"{_SCHEDULES_PATH}.get_scheduler_client", return_value=mock_client):
        result = await tool._execute(
            user_id=_USER, session=mcp_session, schedule_id="org-job"
        )

    if reached:
        assert isinstance(result, ScheduleToggledResponse)
        getattr(mock_client, method).assert_awaited_once_with("org-job", _USER)
    else:
        assert isinstance(result, ErrorResponse)
        assert result.error == "schedule_not_found"
        getattr(mock_client, method).assert_not_awaited()


def _at_reset_info(kind: str) -> CopilotTurnJobInfo:
    """A resume or send the user set on a chat for the budget reset."""
    info = _make_copilot_info(schedule_id=f"at-reset-{kind}-session-xyz")
    return info.model_copy(update={"purpose": kind})


@pytest.mark.asyncio
async def test_list_schedules_leaves_out_turns_at_the_budget_reset(list_tool, session):
    mock_client = AsyncMock()
    mock_client.get_execution_schedules = AsyncMock(
        return_value=[
            _make_copilot_info(),
            _at_reset_info("resume"),
            _at_reset_info("send"),
        ]
    )

    with patch(f"{_SCHEDULES_PATH}.get_scheduler_client", return_value=mock_client):
        result = await list_tool._execute(user_id=_USER, session=session)

    assert isinstance(result, ScheduleListResponse)
    assert [schedule.schedule_id for schedule in result.schedules] == ["cop-1"]


@pytest.mark.parametrize(
    ("tool", "method"),
    [
        (DeleteScheduleTool(), "delete_schedule"),
        (PauseScheduleTool(), "pause_schedule"),
        (ResumeScheduleTool(), "resume_schedule"),
    ],
)
@pytest.mark.asyncio
async def test_the_agent_cannot_touch_a_turn_at_the_budget_reset(tool, method, session):
    """Not even personal AutoPilot, which manages every other schedule."""
    job = _at_reset_info("resume")
    mock_client = AsyncMock()
    mock_client.get_execution_schedules = AsyncMock(return_value=[job])
    setattr(mock_client, method, AsyncMock())

    with patch(f"{_SCHEDULES_PATH}.get_scheduler_client", return_value=mock_client):
        result = await tool._execute(user_id=_USER, session=session, schedule_id=job.id)

    assert isinstance(result, ErrorResponse) and result.error == "schedule_not_found"
    getattr(mock_client, method).assert_not_awaited()


@pytest.mark.asyncio
async def test_list_schedules_marks_paused_entries(list_tool, session):
    paused = _make_graph_info(schedule_id="paused-job")
    paused.next_run_time = ""
    mock_client = AsyncMock()
    mock_client.get_execution_schedules = AsyncMock(return_value=[paused])

    with patch(f"{_SCHEDULES_PATH}.get_scheduler_client", return_value=mock_client):
        result = await list_tool._execute(user_id=_USER, session=session)

    assert isinstance(result, ScheduleListResponse)
    assert result.schedules[0].paused is True
    assert (
        mock_client.get_execution_schedules.call_args.kwargs["include_paused"] is True
    )


@pytest.mark.parametrize(
    ("tool", "method"),
    [
        (DeleteScheduleTool(), "delete_schedule"),
        (ResumeScheduleTool(), "resume_schedule"),
    ],
)
@pytest.mark.asyncio
async def test_an_archived_experts_paused_schedule_is_out_of_reach(
    tool, method, session
):
    """detach_expert_triggers pauses rather than deletes so re-hire can restore
    the cadence. Deleting one loses it permanently; resuming one produces a
    schedule that fires and is refused at run time. The REST listing already
    hides these rows, so the tools have to agree."""
    paused = _make_graph_info(schedule_id="archived-job", expert_id="gone")
    paused = paused.model_copy(update={"next_run_time": ""})
    mock_client = AsyncMock()
    mock_client.get_execution_schedules = AsyncMock(return_value=[paused])

    with (
        patch(f"{_SCHEDULES_PATH}.get_scheduler_client", return_value=mock_client),
        patch(
            "backend.api.features.experts.experts_db.active_expert_ids",
            AsyncMock(return_value=set()),
        ),
    ):
        result = await tool._execute(
            user_id=_USER, session=session, schedule_id="archived-job"
        )

    assert isinstance(result, ErrorResponse) and result.error == "schedule_not_found"
    getattr(mock_client, method).assert_not_awaited()


@pytest.mark.parametrize(
    ("pause", "due_in", "paused", "naive", "refused"),
    [
        (False, timedelta(minutes=-1), True, False, True),
        (False, timedelta(minutes=-1), True, True, True),
        (False, timedelta(hours=1), True, False, False),
        (False, timedelta(minutes=-1), False, False, False),
        (True, timedelta(minutes=-1), False, False, False),
    ],
    ids=[
        "a paused one past due",
        "one past due stored without a timezone",
        "one still ahead",
        "an active one past due, already resumed",
        "pausing one past due",
    ],
)
@pytest.mark.asyncio
async def test_a_one_shot_whose_time_has_passed_is_not_resumed(
    session, pause: bool, due_in: timedelta, paused: bool, naive: bool, refused: bool
):
    """Resumed, a paused one-shot that was due would fire at once, and missed
    fires are not replayed. One still ahead resumes as any schedule does, an
    active one is left to the scheduler, and pausing is never refused."""
    run_at = datetime.now(timezone.utc) + due_in
    job = _make_copilot_info().model_copy(
        update={
            "run_at": run_at.replace(tzinfo=None) if naive else run_at,
            "next_run_time": "" if paused else run_at.isoformat(),
        }
    )
    toggle = "pause_schedule" if pause else "resume_schedule"
    mock_client = AsyncMock()
    mock_client.get_execution_schedules = AsyncMock(return_value=[job])
    setattr(mock_client, toggle, AsyncMock(return_value=True))
    tool = PauseScheduleTool() if pause else ResumeScheduleTool()

    with patch(f"{_SCHEDULES_PATH}.get_scheduler_client", return_value=mock_client):
        result = await tool._execute(user_id=_USER, session=session, schedule_id=job.id)

    if refused:
        assert isinstance(result, ErrorResponse)
        assert result.error == "schedule_expired"
        assert f"'{job.id}'" in result.message
        getattr(mock_client, toggle).assert_not_awaited()
    else:
        assert isinstance(result, ScheduleToggledResponse)
        getattr(mock_client, toggle).assert_awaited_once()


@pytest.mark.parametrize("pause", [True, False], ids=["pause", "resume"])
@pytest.mark.asyncio
async def test_a_schedule_deleted_since_the_lookup_is_not_found(session, pause: bool):
    """Gone between the lookup and the toggle, it is named as not found, not
    hidden behind a generic failure."""
    job = _make_graph_info(schedule_id="gone-job")
    toggle = "pause_schedule" if pause else "resume_schedule"
    mock_client = AsyncMock()
    mock_client.get_execution_schedules = AsyncMock(return_value=[job])
    setattr(mock_client, toggle, AsyncMock(side_effect=NotFoundError("gone-job")))
    tool = PauseScheduleTool() if pause else ResumeScheduleTool()

    with patch(f"{_SCHEDULES_PATH}.get_scheduler_client", return_value=mock_client):
        result = await tool._execute(
            user_id=_USER, session=session, schedule_id="gone-job"
        )

    assert isinstance(result, ErrorResponse) and result.error == "schedule_not_found"


@pytest.mark.asyncio
async def test_a_live_experts_paused_schedule_is_still_reachable(session):
    """The guard keys on the expert being gone, not on the schedule being
    paused — pausing one and resuming it must keep working."""
    paused = _make_graph_info(schedule_id="live-job", expert_id="expert-a")
    paused = paused.model_copy(update={"next_run_time": ""})
    mock_client = AsyncMock()
    mock_client.get_execution_schedules = AsyncMock(return_value=[paused])
    mock_client.resume_schedule = AsyncMock(return_value=True)

    with (
        patch(f"{_SCHEDULES_PATH}.get_scheduler_client", return_value=mock_client),
        patch(
            "backend.api.features.experts.experts_db.active_expert_ids",
            AsyncMock(return_value={"expert-a"}),
        ),
    ):
        result = await ResumeScheduleTool()._execute(
            user_id=_USER, session=session, schedule_id="live-job"
        )

    assert isinstance(result, ScheduleToggledResponse)
    mock_client.resume_schedule.assert_awaited_once()


@pytest.mark.asyncio
async def test_list_hides_an_archived_experts_paused_schedule(list_tool, session):
    """Listing one the mutation tools refuse is worse than not listing it: the
    model would hand its id to resume_schedule and be told it does not exist."""
    live = _make_graph_info(schedule_id="live", expert_id="expert-a")
    archived = _make_graph_info(schedule_id="archived", expert_id="gone").model_copy(
        update={"next_run_time": ""}
    )
    mock_client = AsyncMock()
    mock_client.get_execution_schedules = AsyncMock(return_value=[live, archived])

    with (
        patch(f"{_SCHEDULES_PATH}.get_scheduler_client", return_value=mock_client),
        patch(
            "backend.api.features.experts.experts_db.active_expert_ids",
            AsyncMock(return_value={"expert-a"}),
        ),
    ):
        result = await list_tool._execute(user_id=_USER, session=session)

    assert isinstance(result, ScheduleListResponse)
    assert [s.schedule_id for s in result.schedules] == ["live"]


@pytest.mark.asyncio
async def test_list_keeps_a_live_experts_paused_schedule(list_tool, session):
    """The guard keys on the expert being gone, not on the schedule being
    paused — a paused row still needs to be listable to be resumed."""
    paused = _make_graph_info(schedule_id="paused", expert_id="expert-a").model_copy(
        update={"next_run_time": ""}
    )
    mock_client = AsyncMock()
    mock_client.get_execution_schedules = AsyncMock(return_value=[paused])

    with (
        patch(f"{_SCHEDULES_PATH}.get_scheduler_client", return_value=mock_client),
        patch(
            "backend.api.features.experts.experts_db.active_expert_ids",
            AsyncMock(return_value={"expert-a"}),
        ),
    ):
        result = await list_tool._execute(user_id=_USER, session=session)

    assert isinstance(result, ScheduleListResponse)
    assert [s.schedule_id for s in result.schedules] == ["paused"]
    assert result.schedules[0].paused is True


@pytest.mark.parametrize(
    ("tool", "method", "changed", "expect_event"),
    [
        (PauseScheduleTool(), "pause_schedule", True, True),
        (PauseScheduleTool(), "pause_schedule", False, False),
        (ResumeScheduleTool(), "resume_schedule", True, True),
        (ResumeScheduleTool(), "resume_schedule", False, False),
    ],
)
@pytest.mark.asyncio
async def test_a_no_op_toggle_leaves_no_activity_event(
    tool, method, changed, expect_event, session
):
    """The scheduler returns False when the schedule was already in that state.
    The activity log is append-only, so pausing an already-paused schedule must
    not leave a schedule.paused entry the user never caused."""
    mock_client = AsyncMock()
    mock_client.get_execution_schedules = AsyncMock(
        return_value=[_make_graph_info(schedule_id="sched-1")]
    )
    setattr(mock_client, method, AsyncMock(return_value=changed))

    with patch(f"{_SCHEDULES_PATH}.get_scheduler_client", return_value=mock_client):
        result = await tool._execute(
            user_id=_USER, session=session, schedule_id="sched-1"
        )

    assert isinstance(result, ScheduleToggledResponse)
    assert result.changed is changed
    assert (tool.activity_event(session, result) is not None) is expect_event


# ── Prisma disconnected (the copilot executor) ─────────────────────


@pytest.fixture
def copilot_executor_db(mocker):
    """Prisma disconnected in-process, the DatabaseManager client answering."""
    mocker.patch("backend.data.db.is_connected", return_value=False)
    for model in ("LibraryAgent", "Expert"):
        disconnected = MagicMock()
        disconnected.find_first = AsyncMock(side_effect=ClientNotConnectedError())
        disconnected.find_many = AsyncMock(side_effect=ClientNotConnectedError())
        mocker.patch(f"prisma.models.{model}.prisma", return_value=disconnected)

    db_manager = MagicMock()
    # The library entry is in the chat's workspace.
    db_manager.get_library_agent = AsyncMock(
        return_value=MagicMock(graph_id="graph-1", organization_id=None, team_id=None)
    )
    db_manager.active_expert_ids = AsyncMock(return_value={"expert-live"})
    mocker.patch(
        "backend.util.clients.get_database_manager_async_client",
        return_value=db_manager,
    )
    return db_manager


@pytest.mark.asyncio
async def test_list_schedules_resolves_the_library_agent_without_prisma(
    list_tool, session, copilot_executor_db
):
    scheduler = AsyncMock()
    scheduler.get_execution_schedules = AsyncMock(return_value=[])

    with patch(f"{_SCHEDULES_PATH}.get_scheduler_client", return_value=scheduler):
        result = await list_tool._execute(
            user_id=_USER, session=session, library_agent_id="lib-agent-1"
        )

    assert isinstance(result, ScheduleListResponse)
    # Both read in the chat's organization and team.
    copilot_executor_db.get_library_agent.assert_awaited_once_with(
        id="lib-agent-1",
        user_id=_USER,
        organization_id=session.organization_id,
        team_id_restriction=session.team_id,
    )
    scheduler.get_execution_schedules.assert_awaited_once_with(
        graph_id="graph-1",
        user_id=_USER,
        organization_id=session.organization_id,
        team_ids=[],
        include_paused=True,
    )


@pytest.mark.asyncio
async def test_list_schedules_checks_paused_experts_without_prisma(
    list_tool, session, copilot_executor_db
):
    live = _make_graph_info(schedule_id="sched-live", expert_id="expert-live")
    gone = _make_graph_info(schedule_id="sched-gone", expert_id="expert-gone")
    live.next_run_time = gone.next_run_time = ""
    scheduler = AsyncMock()
    scheduler.get_execution_schedules = AsyncMock(return_value=[live, gone])

    with patch(f"{_SCHEDULES_PATH}.get_scheduler_client", return_value=scheduler):
        result = await list_tool._execute(user_id=_USER, session=session)

    assert isinstance(result, ScheduleListResponse)
    assert [s.schedule_id for s in result.schedules] == ["sched-live"]
    copilot_executor_db.active_expert_ids.assert_awaited_once_with(
        _USER, {"expert-live", "expert-gone"}
    )


@pytest.mark.asyncio
async def test_list_schedules_names_the_version_each_runs_now_without_prisma(
    list_tool, session, copilot_executor_db
):
    session.organization_id = "org-1"
    given = _make_graph_info().model_copy(update={"organization_id": "org-1"})
    followup = _make_copilot_info().model_copy(update={"organization_id": "org-1"})
    scheduler = AsyncMock()
    scheduler.get_execution_schedules = AsyncMock(return_value=[given, followup])
    copilot_executor_db.versions_to_run = AsyncMock(return_value=[4])

    with patch(f"{_SCHEDULES_PATH}.get_scheduler_client", return_value=scheduler):
        result = await list_tool._execute(user_id=_USER, session=session)

    assert isinstance(result, ScheduleListResponse)
    assert [(s.schedule_id, s.graph_version) for s in result.schedules] == [
        ("sched-1", 4),
        ("cop-1", None),
    ]
