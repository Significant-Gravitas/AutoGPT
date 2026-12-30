"""Tests for ScheduleFollowupTool."""

from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.copilot.model import ONBOARDING_INTERVIEW_KIND
from backend.copilot.tools.models import ErrorResponse
from backend.copilot.tools.schedule_followup import (
    ScheduleCreatedResponse,
    ScheduleFollowupTool,
)
from backend.executor.scheduler import CopilotTurnJobInfo

from ._test_data import make_session
from .schedule_duplicates import find_duplicate_followup

_USER = "test-user-followup"
_TOOL_PATH = "backend.copilot.tools.schedule_followup"


def _info(*, cron=None, run_at=None, expert_id=None) -> CopilotTurnJobInfo:
    return CopilotTurnJobInfo(
        schedule_id="cop-1",
        user_id=_USER,
        session_id="placeholder",
        message="check CI",
        cron=cron,
        run_at=run_at,
        expert_id=expert_id,
        id="cop-1",
        name="copilot turn",
        next_run_time="2026-05-22T19:00:00+00:00",
        timezone="UTC",
    )


@pytest.fixture
def tool():
    return ScheduleFollowupTool()


@pytest.fixture
def session():
    return make_session(_USER, guide_read=True)


@pytest.mark.asyncio
async def test_no_auth(tool, session):
    result = await tool._execute(user_id=None, session=session, message="x")
    assert isinstance(result, ErrorResponse)
    assert result.error == "auth_required"


@pytest.mark.asyncio
async def test_missing_message(tool, session):
    result = await tool._execute(user_id=_USER, session=session)
    assert isinstance(result, ErrorResponse)
    assert result.error == "missing_message"


@pytest.mark.asyncio
async def test_neither_cron_nor_delay(tool, session):
    result = await tool._execute(user_id=_USER, session=session, message="check CI")
    assert isinstance(result, ErrorResponse)
    assert result.error == "invalid_trigger"


@pytest.mark.asyncio
async def test_both_cron_and_delay(tool, session):
    result = await tool._execute(
        user_id=_USER,
        session=session,
        message="check CI",
        delay_seconds=60,
        cron="* * * * *",
    )
    assert isinstance(result, ErrorResponse)
    assert result.error == "invalid_trigger"


@pytest.mark.asyncio
async def test_delay_too_short(tool, session):
    result = await tool._execute(
        user_id=_USER,
        session=session,
        message="check CI",
        delay_seconds=30,
    )
    assert isinstance(result, ErrorResponse)
    assert result.error == "delay_too_short"


@pytest.mark.asyncio
async def test_one_shot_delay_omitted_session_id_passes_new_chat_sentinel(
    tool, session
):
    """Omitting session_id is the sentinel for "create a fresh chat at fire
    time" — the scheduler must receive ``session_id=None`` (not the current
    session's id) so the executor's create-session branch fires.
    """
    mock_user_db = MagicMock()
    mock_user = MagicMock(timezone="America/New_York")
    mock_user_db().get_user_by_id = AsyncMock(return_value=mock_user)

    mock_client = AsyncMock()
    mock_client.add_copilot_turn_schedule = AsyncMock(
        return_value=_info(run_at=datetime(2026, 5, 22, 19, 0, tzinfo=timezone.utc))
    )

    with (
        patch(f"{_TOOL_PATH}.user_db", return_value=mock_user_db()),
        patch(f"{_TOOL_PATH}.get_scheduler_client", return_value=mock_client),
    ):
        result = await tool._execute(
            user_id=_USER,
            session=session,
            message="check CI",
            delay_seconds=1200,
        )

    assert isinstance(result, ScheduleCreatedResponse)
    assert result.schedule_id == "cop-1"
    assert result.is_recurring is False
    call_kwargs = mock_client.add_copilot_turn_schedule.call_args.kwargs
    assert call_kwargs["session_id"] is None  # sentinel for "create fresh chat"
    assert call_kwargs["message"] == "check CI"
    assert call_kwargs["cron"] is None
    assert call_kwargs["run_at"] is not None
    assert call_kwargs["user_timezone"] == "America/New_York"
    assert call_kwargs["expert_id"] is None
    assert "fresh chat" in result.message  # user-facing copy reflects sentinel


@pytest.mark.asyncio
async def test_expert_session_attributes_followup_to_expert(tool):
    """A follow-up scheduled from an expert chat carries the expert id so the
    fresh session minted at fire time (and its runs) stays attributed to her."""
    session = make_session(_USER, expert_id="expert-1")
    mock_user_db = MagicMock()
    mock_user_db().get_user_by_id = AsyncMock(return_value=MagicMock(timezone="UTC"))
    mock_client = AsyncMock()
    mock_client.add_copilot_turn_schedule = AsyncMock(return_value=_info())

    with (
        patch(f"{_TOOL_PATH}.user_db", return_value=mock_user_db()),
        patch(f"{_TOOL_PATH}.get_scheduler_client", return_value=mock_client),
    ):
        result = await tool._execute(
            user_id=_USER, session=session, message="check CI", delay_seconds=1200
        )

    assert isinstance(result, ScheduleCreatedResponse)
    call_kwargs = mock_client.add_copilot_turn_schedule.call_args.kwargs
    assert call_kwargs["expert_id"] == "expert-1"


@pytest.mark.asyncio
async def test_expert_session_attributes_recurring_cron_followup(tool):
    """Recurring cron follow-ups from an expert chat carry the expert id too —
    every weekly fire mints a session attributed to her, not just one-shots."""
    session = make_session(_USER, expert_id="expert-1")
    mock_user_db = MagicMock()
    mock_user_db().get_user_by_id = AsyncMock(return_value=MagicMock(timezone="UTC"))
    mock_client = AsyncMock()
    mock_client.add_copilot_turn_schedule = AsyncMock(
        return_value=_info(cron="0 9 * * 1")
    )

    with (
        patch(f"{_TOOL_PATH}.user_db", return_value=mock_user_db()),
        patch(f"{_TOOL_PATH}.get_scheduler_client", return_value=mock_client),
    ):
        result = await tool._execute(
            user_id=_USER, session=session, message="weekly check", cron="0 9 * * 1"
        )

    assert isinstance(result, ScheduleCreatedResponse)
    assert result.is_recurring is True
    call_kwargs = mock_client.add_copilot_turn_schedule.call_args.kwargs
    assert call_kwargs["cron"] == "0 9 * * 1"
    assert call_kwargs["expert_id"] == "expert-1"


@pytest.mark.asyncio
async def test_plain_session_does_not_attribute_followup(tool, session):
    """A plain (non-expert) chat forwards no expert to the scheduler."""
    mock_user_db = MagicMock()
    mock_user_db().get_user_by_id = AsyncMock(return_value=MagicMock(timezone="UTC"))
    mock_client = AsyncMock()
    mock_client.add_copilot_turn_schedule = AsyncMock(return_value=_info())

    with (
        patch(f"{_TOOL_PATH}.user_db", return_value=mock_user_db()),
        patch(f"{_TOOL_PATH}.get_scheduler_client", return_value=mock_client),
    ):
        await tool._execute(
            user_id=_USER, session=session, message="check CI", delay_seconds=1200
        )

    call_kwargs = mock_client.add_copilot_turn_schedule.call_args.kwargs
    assert call_kwargs["expert_id"] is None


@pytest.mark.asyncio
async def test_explicit_null_session_id_passes_new_chat_sentinel(tool, session):
    """Explicit ``session_id=None`` is equivalent to omitting it — both are
    the sentinel for "create a fresh chat at fire time"."""
    mock_user_db = MagicMock()
    mock_user_db().get_user_by_id = AsyncMock(return_value=MagicMock(timezone="UTC"))
    mock_client = AsyncMock()
    mock_client.add_copilot_turn_schedule = AsyncMock(return_value=_info())

    with (
        patch(f"{_TOOL_PATH}.user_db", return_value=mock_user_db()),
        patch(f"{_TOOL_PATH}.get_scheduler_client", return_value=mock_client),
    ):
        result = await tool._execute(
            user_id=_USER,
            session=session,
            message="daily brief",
            delay_seconds=600,
            session_id=None,
        )

    assert isinstance(result, ScheduleCreatedResponse)
    assert mock_client.add_copilot_turn_schedule.call_args.kwargs["session_id"] is None


@pytest.mark.asyncio
async def test_expert_fresh_followup_inherits_expert_scope(tool, session):
    session.expert_id = "expert-a"
    mock_user_db = MagicMock()
    mock_user_db().get_user_by_id = AsyncMock(return_value=MagicMock(timezone="UTC"))
    mock_client = AsyncMock()
    mock_client.add_copilot_turn_schedule = AsyncMock(
        return_value=_info(expert_id="expert-a")
    )

    with (
        patch(f"{_TOOL_PATH}.user_db", return_value=mock_user_db()),
        patch(f"{_TOOL_PATH}.get_scheduler_client", return_value=mock_client),
    ):
        result = await tool._execute(
            user_id=_USER,
            session=session,
            message="daily brief",
            delay_seconds=600,
        )

    assert isinstance(result, ScheduleCreatedResponse)
    call_kwargs = mock_client.add_copilot_turn_schedule.call_args.kwargs
    assert call_kwargs["session_id"] is None
    assert call_kwargs["expert_id"] == "expert-a"
    assert "fresh chat" in result.message


@pytest.mark.asyncio
async def test_session_id_override_targets_a_different_owned_session(tool, session):
    """Passing session_id targets that session instead of the current one."""
    other_session_id = "session-other-owned-by-same-user"
    mock_user_db = MagicMock()
    mock_user = MagicMock(timezone="UTC")
    mock_user_db().get_user_by_id = AsyncMock(return_value=mock_user)

    mock_get_session = AsyncMock(
        return_value=MagicMock(organization_id=None, team_id=None, expert_id=None)
    )  # session exists + owned
    mock_client = AsyncMock()
    mock_client.add_copilot_turn_schedule = AsyncMock(return_value=_info())

    with (
        patch(f"{_TOOL_PATH}.user_db", return_value=mock_user_db()),
        patch(f"{_TOOL_PATH}.get_scheduler_client", return_value=mock_client),
        patch(f"{_TOOL_PATH}.get_chat_session", new=mock_get_session),
    ):
        result = await tool._execute(
            user_id=_USER,
            session=session,
            message="check on the long job",
            delay_seconds=600,
            session_id=other_session_id,
        )

    assert isinstance(result, ScheduleCreatedResponse)
    mock_get_session.assert_awaited_once_with(other_session_id, _USER)
    call_kwargs = mock_client.add_copilot_turn_schedule.call_args.kwargs
    assert call_kwargs["session_id"] == other_session_id


@pytest.mark.asyncio
async def test_session_id_override_rejects_session_not_owned(tool, session):
    """get_chat_session returns None when not found OR not owned — both 'session_not_found'."""
    other_session_id = "session-someone-elses"
    mock_get_session = AsyncMock(return_value=None)
    mock_client = AsyncMock()

    with (
        patch(f"{_TOOL_PATH}.get_scheduler_client", return_value=mock_client),
        patch(f"{_TOOL_PATH}.get_chat_session", new=mock_get_session),
    ):
        result = await tool._execute(
            user_id=_USER,
            session=session,
            message="x",
            delay_seconds=600,
            session_id=other_session_id,
        )

    assert isinstance(result, ErrorResponse)
    assert result.error == "session_not_found"
    mock_client.add_copilot_turn_schedule.assert_not_awaited()


@pytest.mark.asyncio
async def test_session_id_override_rejects_an_onboarding_interview(tool, session):
    """An interview takes only its owner's own messages, so it is never a
    followup's target, and is answered like a session that is not there."""
    interview = MagicMock(expert_id=session.expert_id)
    interview.metadata.kind = ONBOARDING_INTERVIEW_KIND
    mock_client = AsyncMock()

    with (
        patch(f"{_TOOL_PATH}.get_scheduler_client", return_value=mock_client),
        patch(f"{_TOOL_PATH}.get_chat_session", new=AsyncMock(return_value=interview)),
    ):
        result = await tool._execute(
            user_id=_USER,
            session=session,
            message="x",
            delay_seconds=600,
            session_id="session-interview",
        )

    assert isinstance(result, ErrorResponse)
    assert result.error == "session_not_found"
    mock_client.add_copilot_turn_schedule.assert_not_awaited()


@pytest.mark.asyncio
async def test_session_id_override_rejects_different_memory_scope(tool, session):
    session.expert_id = "expert-a"
    other_session_id = "session-for-expert-b"
    other_session = MagicMock(organization_id=None, team_id=None, expert_id="expert-b")
    mock_get_session = AsyncMock(return_value=other_session)
    mock_client = AsyncMock()

    with (
        patch(f"{_TOOL_PATH}.get_scheduler_client", return_value=mock_client),
        patch(f"{_TOOL_PATH}.get_chat_session", new=mock_get_session),
    ):
        result = await tool._execute(
            user_id=_USER,
            session=session,
            message="x",
            delay_seconds=600,
            session_id=other_session_id,
        )

    assert isinstance(result, ErrorResponse)
    assert result.error == "session_not_found"
    mock_client.add_copilot_turn_schedule.assert_not_awaited()


@pytest.mark.asyncio
async def test_session_id_override_accepts_same_expert_scope(tool, session):
    session.expert_id = "expert-a"
    other_session_id = "another-session-for-expert-a"
    mock_get_session = AsyncMock(
        return_value=MagicMock(organization_id=None, team_id=None, expert_id="expert-a")
    )
    mock_user_db = MagicMock()
    mock_user_db().get_user_by_id = AsyncMock(return_value=MagicMock(timezone="UTC"))
    mock_client = AsyncMock()
    mock_client.add_copilot_turn_schedule = AsyncMock(
        return_value=_info(expert_id="expert-a")
    )

    with (
        patch(f"{_TOOL_PATH}.user_db", return_value=mock_user_db()),
        patch(f"{_TOOL_PATH}.get_scheduler_client", return_value=mock_client),
        patch(f"{_TOOL_PATH}.get_chat_session", new=mock_get_session),
    ):
        result = await tool._execute(
            user_id=_USER,
            session=session,
            message="x",
            delay_seconds=600,
            session_id=other_session_id,
        )

    assert isinstance(result, ScheduleCreatedResponse)
    call_kwargs = mock_client.add_copilot_turn_schedule.call_args.kwargs
    assert call_kwargs["session_id"] == other_session_id
    assert call_kwargs["expert_id"] == "expert-a"


@pytest.mark.asyncio
async def test_session_id_override_to_current_session_skips_lookup(tool, session):
    """Passing session_id equal to the current session avoids the get_chat_session round-trip."""
    mock_user_db = MagicMock()
    mock_user_db().get_user_by_id = AsyncMock(return_value=MagicMock(timezone=None))
    mock_get_session = AsyncMock()  # should NOT be called
    mock_client = AsyncMock()
    mock_client.add_copilot_turn_schedule = AsyncMock(return_value=_info())

    with (
        patch(f"{_TOOL_PATH}.user_db", return_value=mock_user_db()),
        patch(f"{_TOOL_PATH}.get_scheduler_client", return_value=mock_client),
        patch(f"{_TOOL_PATH}.get_chat_session", new=mock_get_session),
    ):
        result = await tool._execute(
            user_id=_USER,
            session=session,
            message="x",
            delay_seconds=600,
            session_id=session.session_id,
        )

    assert isinstance(result, ScheduleCreatedResponse)
    mock_get_session.assert_not_awaited()


@pytest.mark.asyncio
async def test_cron_schedules_recurring(tool, session):
    mock_user_db = MagicMock()
    mock_user = MagicMock(timezone=None)
    mock_user_db().get_user_by_id = AsyncMock(return_value=mock_user)

    mock_client = AsyncMock()
    mock_client.add_copilot_turn_schedule = AsyncMock(
        return_value=_info(cron="0 9 * * 1")
    )

    with (
        patch(f"{_TOOL_PATH}.user_db", return_value=mock_user_db()),
        patch(f"{_TOOL_PATH}.get_scheduler_client", return_value=mock_client),
    ):
        result = await tool._execute(
            user_id=_USER,
            session=session,
            message="weekly check",
            cron="0 9 * * 1",
        )

    assert isinstance(result, ScheduleCreatedResponse)
    assert result.is_recurring is True
    call_kwargs = mock_client.add_copilot_turn_schedule.call_args.kwargs
    assert call_kwargs["cron"] == "0 9 * * 1"
    assert call_kwargs["run_at"] is None
    assert call_kwargs["user_timezone"] == "UTC"


@pytest.mark.asyncio
async def test_a_cron_that_never_fires_is_refused_before_the_scheduler(tool, session):
    mock_user_db = MagicMock()
    mock_user_db().get_user_by_id = AsyncMock(return_value=MagicMock(timezone=None))
    mock_client = AsyncMock()

    with (
        patch(f"{_TOOL_PATH}.user_db", return_value=mock_user_db()),
        patch(f"{_TOOL_PATH}.get_scheduler_client", return_value=mock_client),
    ):
        result = await tool._execute(
            user_id=_USER, session=session, message="check", cron="0 0 30 2 *"
        )

    assert isinstance(result, ErrorResponse)
    assert result.error == "invalid_cron"
    mock_client.add_copilot_turn_schedule.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("target", [None, "session-other-owned-by-same-user"])
async def test_schedule_created_is_attributed_to_the_scheduling_chat(
    tool, session, target
):
    # The event belongs to the chat the user was in; the target it fires
    # into (None = a fresh chat) rides along as target_chat_session_id.
    mock_user_db = MagicMock()
    mock_user_db().get_user_by_id = AsyncMock(return_value=MagicMock(timezone="UTC"))
    mock_client = AsyncMock()
    mock_client.add_copilot_turn_schedule = AsyncMock(return_value=_info())
    tracked = MagicMock()
    # The target chat is in the scheduling chat's workspace.
    target_chat = MagicMock(
        expert_id=None,
        organization_id=session.organization_id,
        team_id=session.team_id,
    )

    with (
        patch(f"{_TOOL_PATH}.user_db", return_value=mock_user_db()),
        patch(f"{_TOOL_PATH}.get_scheduler_client", return_value=mock_client),
        patch(
            f"{_TOOL_PATH}.get_chat_session",
            new=AsyncMock(return_value=target_chat),
        ),
        patch(f"{_TOOL_PATH}.track_chat_outcome", new=tracked),
    ):
        result = await tool._execute(
            user_id=_USER,
            session=session,
            message="check CI",
            delay_seconds=600,
            session_id=target,
        )

    assert isinstance(result, ScheduleCreatedResponse)
    tracked.assert_called_once_with(
        _USER,
        session.session_id,
        "schedule_created",
        target="followup",
        schedule_id="cop-1",
        target_chat_session_id=target,
        is_recurring=False,
    )


@pytest.mark.asyncio
async def test_asking_again_for_a_followup_already_set_adds_no_second_one(
    tool, session
):
    """SECRT-2681: asked twice for the same noon check, it ran twice."""
    mock_user_db = MagicMock()
    mock_user_db().get_user_by_id = AsyncMock(return_value=MagicMock(timezone="UTC"))
    existing = _info(cron="0 12 * * *").model_copy(
        update={"id": "noon-check", "session_id": None, "message": "trending check"}
    )
    mock_client = AsyncMock()
    mock_client.get_execution_schedules = AsyncMock(return_value=[existing])
    tracked = MagicMock()

    with (
        patch(f"{_TOOL_PATH}.user_db", return_value=mock_user_db()),
        patch(f"{_TOOL_PATH}.get_scheduler_client", return_value=mock_client),
        patch(f"{_TOOL_PATH}.track_chat_outcome", new=tracked),
    ):
        result = await tool._execute(
            user_id=_USER,
            session=session,
            message="trending check",
            cron="0 12 * * *",
        )

    assert isinstance(result, ScheduleCreatedResponse)
    assert result.already_scheduled is True
    assert result.schedule_id == "noon-check"
    assert "no second one was added" in result.message
    mock_client.add_copilot_turn_schedule.assert_not_awaited()
    tracked.assert_not_called()


@pytest.mark.asyncio
async def test_a_one_shot_that_has_already_fired_is_set_up_again(tool, session):
    """A job list read just before a one-shot fired can still hold it. Asked
    for the same check again, a new one is made: the old one is spent."""
    mock_user_db = MagicMock()
    mock_user_db().get_user_by_id = AsyncMock(return_value=MagicMock(timezone="UTC"))
    spent = _info(run_at=datetime.now(timezone.utc) - timedelta(minutes=1)).model_copy(
        update={"id": "spent-check", "session_id": None, "message": "trending check"}
    )
    mock_client = AsyncMock()
    mock_client.get_execution_schedules = AsyncMock(return_value=[spent])
    mock_client.add_copilot_turn_schedule = AsyncMock(
        return_value=_info(run_at=datetime.now(timezone.utc) + timedelta(minutes=1))
    )

    with (
        patch(f"{_TOOL_PATH}.user_db", return_value=mock_user_db()),
        patch(f"{_TOOL_PATH}.get_scheduler_client", return_value=mock_client),
        patch(f"{_TOOL_PATH}.track_chat_outcome", new=MagicMock()),
    ):
        result = await tool._execute(
            user_id=_USER,
            session=session,
            message="trending check",
            delay_seconds=60,
        )

    assert isinstance(result, ScheduleCreatedResponse)
    assert not result.already_scheduled
    assert result.schedule_id == "cop-1"
    mock_client.add_copilot_turn_schedule.assert_awaited_once()


def _on_endpoint(session, endpoint_id: str = "lmstudio", model: str = "qwen"):
    session.metadata.llm_endpoint_id = endpoint_id
    session.metadata.llm_endpoint_model = model
    return session


@pytest.mark.asyncio
async def test_fresh_followup_from_an_endpoint_chat_stays_on_its_endpoint(
    tool, session
):
    mock_user_db = MagicMock()
    mock_user_db.get_user_by_id = AsyncMock(return_value=MagicMock(timezone="UTC"))
    mock_client = AsyncMock()
    mock_client.add_copilot_turn_schedule = AsyncMock(return_value=_info())

    with (
        patch(f"{_TOOL_PATH}.user_db", return_value=mock_user_db),
        patch(f"{_TOOL_PATH}.get_scheduler_client", return_value=mock_client),
        patch(f"{_TOOL_PATH}.pin_schedule_credentials", AsyncMock(return_value={})),
        patch(f"{_TOOL_PATH}.track_chat_outcome", new=MagicMock()),
    ):
        await tool._execute(
            user_id=_USER,
            session=_on_endpoint(session),
            message="check CI",
            delay_seconds=1200,
        )

    call_kwargs = mock_client.add_copilot_turn_schedule.call_args.kwargs
    assert call_kwargs["llm_endpoint_id"] == "lmstudio"
    assert call_kwargs["llm_endpoint_model"] == "qwen"


@pytest.mark.asyncio
async def test_followup_from_an_endpoint_chat_into_another_providers_chat_is_refused(
    tool, session
):
    other = make_session(_USER)
    mock_user_db = MagicMock()
    mock_user_db.get_user_by_id = AsyncMock(return_value=MagicMock(timezone="UTC"))
    mock_client = AsyncMock()
    mock_client.add_copilot_turn_schedule = AsyncMock(return_value=_info())

    with (
        patch(f"{_TOOL_PATH}.get_chat_session", AsyncMock(return_value=other)),
        patch(f"{_TOOL_PATH}.user_db", return_value=mock_user_db),
        patch(f"{_TOOL_PATH}.get_scheduler_client", return_value=mock_client),
        patch(f"{_TOOL_PATH}.pin_schedule_credentials", AsyncMock(return_value={})),
        patch(f"{_TOOL_PATH}.track_chat_outcome", new=MagicMock()),
    ):
        result = await tool._execute(
            user_id=_USER,
            session=_on_endpoint(session),
            session_id=other.session_id,
            message="check CI",
            delay_seconds=1200,
        )

    assert isinstance(result, ErrorResponse)
    assert result.error == "other_model_endpoint"
    mock_client.add_copilot_turn_schedule.assert_not_awaited()


@pytest.mark.asyncio
async def test_same_followup_on_another_endpoint_is_not_a_duplicate(session):
    run_at = datetime.now(timezone.utc) + timedelta(minutes=20)
    job = _info(run_at=run_at).model_copy(
        update={
            "session_id": None,
            "message": "check CI",
            "organization_id": session.organization_id,
            "team_id": session.team_id,
        }
    )
    scheduler = AsyncMock()
    scheduler.get_execution_schedules = AsyncMock(return_value=[job])

    async def find():
        return await find_duplicate_followup(
            scheduler,
            _USER,
            session,
            message="check CI",
            target_session_id=None,
            cron=None,
            run_at=run_at,
            timezone="UTC",
            credential_pins={},
        )

    assert await find() is job
    _on_endpoint(session)
    assert await find() is None
