"""Unit tests for scheduler helpers and dispatch — no SpinTestServer required.

These cover the pure functions and the in-process dispatch paths added by
the copilot-turn scheduling feature so they're exercised by the regular
backend test job (and counted by codecov), not just the integration suite.
"""

import asyncio
import concurrent.futures
import functools
import logging
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from typing import NamedTuple
from unittest.mock import AsyncMock, MagicMock, patch
from zoneinfo import ZoneInfo

import pytest
import pytest_asyncio
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.date import DateTrigger
from apscheduler.triggers.interval import IntervalTrigger

from backend.api.features.experts.models import ExpertRoutine
from backend.api.features.onboarding_dump.storage import RECORDING_PURGE_INTERVAL
from backend.copilot.active_turns import ConcurrentTurnLimitError, SessionNotIdle
from backend.copilot.context import set_execution_context
from backend.copilot.credential_selection import CredentialPin
from backend.copilot.dream.scope_reconcile import RECONCILE_INTERVAL_MINUTES
from backend.copilot.executor.utils import ScheduledTurnOrigin
from backend.copilot.permissions import (
    ALL_TOOL_NAMES,
    CAPABILITY_GATE_NAMES,
    ROUTINE_SELF_ESCALATION_TOOLS,
    CopilotPermissions,
)
from backend.copilot.rate_limit import RateLimitExceeded, RateLimitUnavailable
from backend.copilot.scheduled_chats.notices import PlanOrganization
from backend.copilot.tools._test_data import make_session
from backend.copilot.tools.schedule_followup import (
    ScheduleCreatedResponse,
    ScheduleFollowupTool,
)
from backend.data import entitlement, org_plan
from backend.data.org_plan import OrgPlan, OrgPlanSnapshot
from backend.executor import scheduler as scheduler_module
from backend.executor.scheduler import (
    _MAX_CAP_RETRIES,
    _MAX_EXPERT_LOOKUP_RETRIES,
    _MAX_EXPERT_PAUSED_WAITS,
    _MAX_LIMITS_RETRIES,
    _MAX_PLAN_ENDED_WAITS,
    _MAX_PLAN_LOOKUP_RETRIES,
    _MAX_USAGE_WAITS,
    _RETRY_COUNT_FIELDS,
    _USAGE_WAIT_SPREAD_SECONDS,
    CopilotTurnJobArgs,
    CopilotTurnJobInfo,
    GraphExecutionJobArgs,
    GraphExecutionJobInfo,
    Scheduler,
    _best_effort_unschedule,
    _build_trigger,
    _execute_copilot_turn,
    _execute_graph,
    _expert_scope_status,
    _hold_one_shot_until_plan_renewed,
    _job_to_info,
    _next_run_time_iso,
    _reschedule_one_shot_after_cap,
    _reschedule_one_shot_after_expert_unavailable,
    _reschedule_one_shot_after_limits_unreadable,
    _reschedule_one_shot_after_plan_unreadable,
    _reschedule_one_shot_after_usage,
    _routine_turn_permissions,
    _self_delete_copilot_turn_schedule,
    execute_community_rebuild,
    execute_nightly_batch_sync,
    execute_skill_learning_sync,
    reconcile_memory_scope_crons,
    reconcile_paid_top_ups,
    reconcile_stripe_tiers,
    refresh_near_expiry_credentials,
    send_trial_last_calls,
)
from backend.util.cron import MAX_CRON_LENGTH
from backend.util.exceptions import (
    ExpertNotFoundError,
    ExpertPrivateTenancyNotFoundError,
    UserBannedError,
    UserPaywalledError,
)
from backend.util.process import AppProcess
from backend.util.service import EXPOSED_FLAG, UnhealthyServiceError
from backend.util.settings import Config
from backend.util.timezone_utils import MAX_TIMEZONE_LENGTH

_SCHEDULER_PATH = "backend.executor.scheduler"
_TURN_QUEUE_PATH = "backend.copilot.turn_queue"


@pytest.fixture(autouse=True)
def mock_external_services(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "backend.executor.scheduler.resolve_default_chat_route",
        AsyncMock(return_value=("platform", None)),
    )
    monkeypatch.setattr(
        "backend.executor.schedule_events.record_schedule_created", MagicMock()
    )


class _OwnerGate(NamedTuple):
    is_user_paywalled: AsyncMock
    check_rate_limit: AsyncMock
    has_codex_access: AsyncMock
    org_plan_has_ended: AsyncMock


@pytest.fixture(autouse=True)
def owner_gate(monkeypatch: pytest.MonkeyPatch) -> _OwnerGate:
    """An owner with a subscription, AutoPilot usage left and Codex access;
    tests that need another owner set these mocks rather than patch again.
    Patched where the shared gate resolves them."""
    gate = _OwnerGate(
        AsyncMock(return_value=False),
        AsyncMock(),
        AsyncMock(return_value=True),
        AsyncMock(return_value=False),
    )
    monkeypatch.setattr(f"{_TURN_QUEUE_PATH}.is_user_paywalled", gate.is_user_paywalled)
    monkeypatch.setattr(
        f"{_TURN_QUEUE_PATH}.org_plan_has_ended", gate.org_plan_has_ended
    )
    monkeypatch.setattr(
        f"{_TURN_QUEUE_PATH}.get_global_rate_limits",
        AsyncMock(return_value=(1_000_000, 5_000_000, None)),
    )
    monkeypatch.setattr(f"{_TURN_QUEUE_PATH}.check_rate_limit", gate.check_rate_limit)
    monkeypatch.setattr(f"{_TURN_QUEUE_PATH}.has_codex_access", gate.has_codex_access)
    return gate


@pytest_asyncio.fixture(scope="session", loop_scope="session")
async def server():
    return None


@pytest_asyncio.fixture(scope="session", loop_scope="session", autouse=True)
async def graph_cleanup():
    yield


@pytest.fixture(autouse=True)
def stub_live_tenancy_rpc(monkeypatch: pytest.MonkeyPatch):
    db = MagicMock()
    db.has_live_resource_access = AsyncMock(return_value=True)
    db.schedule_turn_if_live = AsyncMock(return_value=True)
    db.get_user_default_team = AsyncMock(return_value=(None, None))
    monkeypatch.setattr(
        f"{_SCHEDULER_PATH}.get_database_manager_async_client",
        lambda: db,
    )
    return db


@pytest.fixture(autouse=True)
def stored_chat(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """The follow-up's chat as the database has it, still open; a test
    archives it. Patched for every test so none reaches the DatabaseManager."""
    chat = MagicMock(archived_at=None)
    monkeypatch.setattr(
        f"{_SCHEDULER_PATH}.get_chat_session_metadata", AsyncMock(return_value=chat)
    )
    return chat


@pytest.fixture(autouse=True)
def post_notice(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """The note a skipped run posts into its chat, and the organization it names.
    Patched for every test so none reaches the DatabaseManager, whose client
    retries for minutes."""
    post = AsyncMock(return_value=True)
    monkeypatch.setattr(f"{_SCHEDULER_PATH}.post_notice", post)
    monkeypatch.setattr(
        f"{_SCHEDULER_PATH}.plan_organization", AsyncMock(return_value=None)
    )
    return post


# ---------------------------------------------------------------------------
# _build_trigger
# ---------------------------------------------------------------------------


def test_build_trigger_requires_exactly_one_of_cron_or_run_at():
    with pytest.raises(ValueError, match="Exactly one"):
        _build_trigger(cron=None, run_at=None, user_timezone="UTC")
    with pytest.raises(ValueError, match="Exactly one"):
        _build_trigger(
            cron="* * * * *",
            run_at=datetime.now(tz=timezone.utc),
            user_timezone="UTC",
        )


def test_build_trigger_cron_returns_crontrigger():
    trigger = _build_trigger(cron="0 9 * * 1", run_at=None, user_timezone="UTC")
    assert isinstance(trigger, CronTrigger)


def test_build_trigger_accepts_the_rarest_cron_and_leaves_it_open_ended():
    # Feb 29 on a Monday: decades between fires, but it does fire.
    trigger = _build_trigger(cron="0 0 29 2 1", run_at=None, user_timezone="UTC")
    assert isinstance(trigger, CronTrigger)
    assert trigger.end_date is None


@pytest.mark.parametrize("cron", ["0 0 30 2 *", "0 0 31 4,6,9,11 *"])
def test_build_trigger_refuses_a_cron_that_never_fires(cron: str):
    with pytest.raises(ValueError, match="never fires"):
        _build_trigger(cron=cron, run_at=None, user_timezone="UTC")


def test_build_trigger_refuses_an_overlong_cron_before_parsing_it():
    cron = "0 9 * * *" + " " * MAX_CRON_LENGTH
    with (
        patch.object(CronTrigger, "from_crontab") as parse,
        pytest.raises(ValueError, match="too long"),
    ):
        _build_trigger(cron=cron, run_at=None, user_timezone="UTC")
    parse.assert_not_called()


def test_build_trigger_refuses_an_overlong_timezone_before_looking_it_up():
    timezone = "Europe/" + "a/" * MAX_TIMEZONE_LENGTH
    with (
        patch.object(CronTrigger, "from_crontab") as parse,
        pytest.raises(ValueError, match="too long"),
    ):
        _build_trigger(cron="0 9 * * *", run_at=None, user_timezone=timezone)
    parse.assert_not_called()


def test_build_trigger_run_at_returns_datetrigger():
    when = datetime.now(tz=timezone.utc) + timedelta(hours=1)
    trigger = _build_trigger(cron=None, run_at=when, user_timezone="UTC")
    assert isinstance(trigger, DateTrigger)


@pytest.mark.parametrize(
    "cron",
    [
        "0 * * * *",  # 60 minutes → hourly
        "0 0 * * *",  # 24 hours → daily
        "*/59 * * * *",
        "0 */23 * * *",
        "15 9 */30 * *",  # day cap 30, not 31
        "*/1 * * * *",
    ],
)
def test_build_trigger_accepts_frontend_custom_interval_crons(cron: str):
    """Every interval the frontend's custom-interval clamp emits must build a
    trigger."""
    trigger = _build_trigger(cron=cron, run_at=None, user_timezone="UTC")
    assert isinstance(trigger, CronTrigger)
    assert trigger.end_date is None


@pytest.mark.parametrize(
    "cron",
    ["*/60 * * * *", "0 */24 * * *", "0 0 */31 * *", "*/0 * * * *"],
)
def test_build_trigger_rejects_out_of_range_custom_interval_crons(cron: str):
    with pytest.raises(ValueError):
        _build_trigger(cron=cron, run_at=None, user_timezone="UTC")


# ---------------------------------------------------------------------------
# _next_run_time_iso
# ---------------------------------------------------------------------------


def test_next_run_time_iso_returns_isoformat_when_set():
    job = MagicMock()
    job.next_run_time = datetime(2026, 5, 22, 10, 0, tzinfo=timezone.utc)
    assert _next_run_time_iso(job) == "2026-05-22T10:00:00+00:00"


def test_next_run_time_iso_returns_empty_for_fired_job():
    job = MagicMock()
    job.next_run_time = None
    assert _next_run_time_iso(job) == ""


# ---------------------------------------------------------------------------
# _job_to_info dispatch on kind
# ---------------------------------------------------------------------------


def _mock_job(kwargs: dict) -> MagicMock:
    job = MagicMock()
    job.kwargs = kwargs
    job.id = kwargs.get("schedule_id", "fake-id")
    job.name = "fake-name"
    job.next_run_time = datetime(2026, 5, 22, 10, 0, tzinfo=timezone.utc)
    job.trigger = MagicMock()
    job.trigger.timezone = "UTC"
    return job


def test_job_to_info_graph_kind():
    job = _mock_job(
        {
            "kind": "graph",
            "user_id": "u",
            "graph_id": "g",
            "graph_version": 1,
            "cron": "* * * * *",
            "input_data": {},
            "input_credentials": {},
        }
    )
    info = _job_to_info(job)
    assert isinstance(info, GraphExecutionJobInfo)
    assert info.graph_id == "g"


def test_job_to_info_copilot_turn_kind():
    job = _mock_job(
        {
            "kind": "copilot_turn",
            "user_id": "u",
            "session_id": "s",
            "message": "m",
            "cron": "* * * * *",
        }
    )
    info = _job_to_info(job)
    assert isinstance(info, CopilotTurnJobInfo)
    assert info.session_id == "s"
    assert info.expert_id is None


def test_job_to_info_legacy_rows_without_kind_default_to_graph():
    job = _mock_job(
        {
            # no 'kind' key — predates the discriminator
            "user_id": "u",
            "graph_id": "g",
            "graph_version": 1,
            "cron": "* * * * *",
            "input_data": {},
            "input_credentials": {},
        }
    )
    info = _job_to_info(job)
    assert isinstance(info, GraphExecutionJobInfo)


def test_job_to_info_unknown_kind_returns_none():
    job = _mock_job({"kind": "future_kind_we_dont_know"})
    assert _job_to_info(job) is None


def test_job_to_info_unparseable_returns_none():
    # graph kind but missing required fields
    job = _mock_job({"kind": "graph", "user_id": "u"})
    assert _job_to_info(job) is None


# ---------------------------------------------------------------------------
# _expert_scope_status
# ---------------------------------------------------------------------------


def _patched_experts_db(get_expert: AsyncMock):
    accessor = MagicMock()
    accessor.return_value.get_expert = get_expert
    # The scope gate consults the visibility-blind existence probe before
    # ruling "missing"; default it to False so get_expert=None means the
    # row is truly gone.
    accessor.return_value.expert_row_exists = AsyncMock(return_value=False)
    return patch(f"{_SCHEDULER_PATH}.experts_db", new=accessor)


def _expert_row(*, is_archived: bool = False, schedules_paused_at=None) -> MagicMock:
    return MagicMock(is_archived=is_archived, schedules_paused_at=schedules_paused_at)


@pytest.mark.asyncio
async def test_expert_scope_status_active():
    get_expert = AsyncMock(return_value=_expert_row())
    with _patched_experts_db(get_expert):
        assert await _expert_scope_status("user-1", "expert-1") == "active"
    # include_archived=True is load-bearing: without it an archived expert is
    # indistinguishable from a deleted one and the schedule would be deleted.
    get_expert.assert_awaited_once_with(
        "user-1", "expert-1", include_workflows=False, include_archived=True
    )


@pytest.mark.asyncio
async def test_expert_scope_status_archived_is_not_missing():
    get_expert = AsyncMock(return_value=_expert_row(is_archived=True))
    with _patched_experts_db(get_expert):
        assert await _expert_scope_status("user-1", "expert-1") == "archived"


@pytest.mark.asyncio
async def test_expert_scope_status_paused_is_not_missing():
    get_expert = AsyncMock(
        return_value=_expert_row(schedules_paused_at=datetime.now(tz=timezone.utc))
    )
    with _patched_experts_db(get_expert):
        assert await _expert_scope_status("user-1", "expert-1") == "paused"


@pytest.mark.asyncio
async def test_expert_scope_status_missing_when_expert_does_not_exist():
    get_expert = AsyncMock(return_value=None)
    with _patched_experts_db(get_expert):
        assert await _expert_scope_status("user-1", "expert-1") == "missing"


@pytest.mark.asyncio
async def test_expert_scope_status_unavailable_on_lookup_failure():
    get_expert = AsyncMock(side_effect=RuntimeError("db down"))
    with _patched_experts_db(get_expert):
        assert await _expert_scope_status("user-1", "expert-1") == "unavailable"


# ---------------------------------------------------------------------------
# _execute_copilot_turn
# ---------------------------------------------------------------------------


def _args(**overrides) -> CopilotTurnJobArgs:
    base = dict(
        schedule_id="sched-1",
        user_id="user-1",
        session_id="session-1",
        message="check CI",
        run_at=datetime.now(tz=timezone.utc) + timedelta(seconds=60),
    )
    base.update(overrides)
    return CopilotTurnJobArgs(**base)


@pytest.mark.asyncio
async def test_execute_copilot_turn_stops_after_resource_role_downgrade(
    stub_live_tenancy_rpc,
):
    args = _args(organization_id="org-1", team_id="team-1")
    stub_live_tenancy_rpc.has_live_resource_access.return_value = False
    get_session = AsyncMock()
    schedule_turn = AsyncMock()

    with (
        patch(f"{_SCHEDULER_PATH}.get_chat_session", new=get_session),
        patch(f"{_SCHEDULER_PATH}.schedule_turn", new=schedule_turn),
    ):
        await _execute_copilot_turn(**args.model_dump(mode="json"))

    stub_live_tenancy_rpc.has_live_resource_access.assert_awaited_once_with(
        "user-1", "org-1", "team-1", "execute"
    )
    get_session.assert_not_awaited()
    schedule_turn.assert_not_awaited()


@pytest.mark.asyncio
async def test_execute_copilot_turn_skips_and_self_deletes_when_session_gone():
    args = _args()
    mock_schedule_turn = AsyncMock()
    mock_get_session = AsyncMock(return_value=None)
    mock_create_session = AsyncMock()
    mock_self_delete = AsyncMock()

    with (
        patch("backend.executor.scheduler.schedule_turn", new=mock_schedule_turn),
        patch("backend.executor.scheduler.get_chat_session", new=mock_get_session),
        patch(
            "backend.executor.scheduler.create_chat_session", new=mock_create_session
        ),
        patch(
            f"{_SCHEDULER_PATH}._self_delete_copilot_turn_schedule",
            new=mock_self_delete,
        ),
    ):
        await _execute_copilot_turn(**args.model_dump(mode="json"))

    mock_get_session.assert_awaited_once_with("session-1", "user-1")
    mock_create_session.assert_not_awaited()  # only fires when session_id is None
    mock_schedule_turn.assert_not_awaited()
    mock_self_delete.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cached_archived_at",
    [
        datetime.now(tz=timezone.utc),
        # The reset could not evict the cached chat, which still says open.
        None,
    ],
)
async def test_execute_copilot_turn_retires_a_follow_up_into_an_archived_chat(
    stored_chat: MagicMock, cached_archived_at: datetime | None
):
    """Resetting an expert archives its chats; a follow-up aimed at one must
    not run another turn on the old history, whatever the cache says."""
    args = _args()
    stored_chat.archived_at = datetime.now(tz=timezone.utc)
    # The user's own chat, so nothing but the archive check could skip it.
    cached = MagicMock(
        archived_at=cached_archived_at, session_id="session-1", expert_id=None
    )
    mock_schedule_turn = AsyncMock()
    mock_self_delete = AsyncMock()

    with (
        patch("backend.executor.scheduler.schedule_turn", new=mock_schedule_turn),
        patch(
            "backend.executor.scheduler.get_chat_session",
            new=AsyncMock(return_value=cached),
        ),
        patch(
            f"{_SCHEDULER_PATH}._self_delete_copilot_turn_schedule",
            new=mock_self_delete,
        ),
    ):
        await _execute_copilot_turn(**args.model_dump(mode="json"))

    mock_schedule_turn.assert_not_awaited()
    mock_self_delete.assert_awaited_once()


@pytest.mark.asyncio
async def test_execute_copilot_turn_creates_fresh_session_when_session_id_is_none():
    """Sentinel: when ``session_id`` is ``None`` the executor creates a brand-
    new chat at fire-time and routes the turn into it.  This is the path that
    powers ``schedule_followup`` calls with no explicit session_id.

    The fresh session must land in the org/team captured at schedule time —
    not the user's default org — so an org chat's followups stay in-tenant,
    and it must be stamped ``origin="automation"``: the message it fires was
    written by the scheduling turn rather than typed by the user, so the
    team-staffing tools have to refuse it."""
    args = _args(session_id=None, organization_id="org-sched", team_id="team-sched")
    mock_schedule_turn = AsyncMock()
    mock_get_session = AsyncMock()  # should NOT be called
    new_session = MagicMock(
        session_id="new-session-uuid",
        organization_id="org-sched",
        team_id="team-sched",
        expert_id=None,
    )
    mock_create_session = AsyncMock(return_value=new_session)

    with (
        patch("backend.executor.scheduler.schedule_turn", new=mock_schedule_turn),
        patch("backend.executor.scheduler.get_chat_session", new=mock_get_session),
        patch(
            "backend.executor.scheduler.create_chat_session", new=mock_create_session
        ),
    ):
        await _execute_copilot_turn(**args.model_dump(mode="json"))

    mock_create_session.assert_awaited_once_with(
        "user-1",
        dry_run=False,
        organization_id="org-sched",
        team_id="team-sched",
        expert_id=None,
        origin="automation",
        llm_auth_provider="platform",
        llm_credential_id=None,
    )
    mock_get_session.assert_not_awaited()  # we created a new one, no lookup
    mock_schedule_turn.assert_awaited_once()
    call_kwargs = mock_schedule_turn.call_args.kwargs
    assert call_kwargs["session_id"] == "new-session-uuid"
    assert call_kwargs["message"] == "check CI"
    assert call_kwargs["organization_id"] == "org-sched"
    assert call_kwargs["team_id"] == "team-sched"
    # Marks the turn as scheduled so the executor alerts if it fails later.
    assert call_kwargs["scheduled"] == ScheduledTurnOrigin(schedule_id="sched-1")


@pytest.mark.parametrize(
    "organization_id, chat_team, runs",
    [("org-personal", "team-default", True), ("org-team", "team-x", False)],
    ids=["personal-chat-moved-to-default-team", "team-org-chat-moved-teams"],
)
@pytest.mark.asyncio
async def test_a_turn_saved_at_org_home_follows_only_a_personal_chat(
    stub_live_tenancy_rpc, organization_id: str, chat_team: str, runs: bool
):
    """Migration 20261104140000 moved personal org-home chats to the default
    team. A turn saved before it still names org-home: it runs there, while a
    team organization's chat that changed teams still ends its schedule."""
    stub_live_tenancy_rpc.get_user_default_team.return_value = (
        "org-personal",
        "team-default",
    )
    args = _args(organization_id=organization_id, team_id=None)
    chat = MagicMock(
        organization_id=organization_id,
        team_id=chat_team,
        session_id="session-1",
        expert_id=None,
    )
    schedule_turn = AsyncMock()
    self_delete = AsyncMock()

    with (
        patch(f"{_SCHEDULER_PATH}.schedule_turn", new=schedule_turn),
        patch(f"{_SCHEDULER_PATH}.get_chat_session", new=AsyncMock(return_value=chat)),
        patch(f"{_SCHEDULER_PATH}._self_delete_copilot_turn_schedule", new=self_delete),
    ):
        await _execute_copilot_turn(**args.model_dump(mode="json"))

    if not runs:
        self_delete.assert_awaited_once()
        schedule_turn.assert_not_awaited()
        return
    self_delete.assert_not_awaited()
    assert schedule_turn.call_args.kwargs["team_id"] == "team-default"
    stub_live_tenancy_rpc.has_live_resource_access.assert_awaited_once_with(
        "user-1", "org-personal", "team-default", "execute"
    )


@pytest.mark.asyncio
async def test_execute_copilot_turn_into_the_users_chat_is_marked_unattended():
    """A follow-up pinned to the user's own chat still has nobody watching it,
    so its tools must not hand questions back to the user (SECRT-2804)."""
    args = _args()
    mock_schedule_turn = AsyncMock()
    users_chat = MagicMock(
        archived_at=None,
        organization_id=None,
        team_id=None,
        session_id="session-1",
        expert_id=None,
    )

    with (
        patch("backend.executor.scheduler.schedule_turn", new=mock_schedule_turn),
        patch(
            "backend.executor.scheduler.get_chat_session",
            new=AsyncMock(return_value=users_chat),
        ),
    ):
        await _execute_copilot_turn(**args.model_dump(mode="json"))

    mock_schedule_turn.assert_awaited_once()
    assert mock_schedule_turn.call_args.kwargs["unattended"] is True


_WORK_KEY = CredentialPin(id="exa-new", title="Work key")


async def _fire_into_users_chat(args: CopilotTurnJobArgs, routine=None) -> dict:
    mock_schedule_turn = AsyncMock()
    users_chat = MagicMock(
        archived_at=None,
        organization_id=routine.organization_id if routine else None,
        team_id=None,
        session_id="session-1",
        expert_id=None,
    )
    store = MagicMock(get_routine=AsyncMock(return_value=routine))
    with (
        patch("backend.executor.scheduler.schedule_turn", new=mock_schedule_turn),
        patch(
            "backend.executor.scheduler.get_chat_session",
            new=AsyncMock(return_value=users_chat),
        ),
        patch(f"{_SCHEDULER_PATH}.experts_db", return_value=store),
    ):
        await _execute_copilot_turn(**args.model_dump(mode="json"))
    mock_schedule_turn.assert_awaited_once()
    return mock_schedule_turn.call_args.kwargs


@pytest.mark.asyncio
async def test_a_followups_turn_runs_on_the_accounts_picked_when_it_was_made():
    kwargs = await _fire_into_users_chat(_args(credential_pins={"exa": _WORK_KEY}))
    assert kwargs["credential_pins"] == {"exa": _WORK_KEY}


@pytest.mark.asyncio
async def test_a_routines_turn_runs_on_the_accounts_on_its_row():
    """A routine keeps its pins on the row, so they survive it being switched
    off and on, which re-creates its jobs."""
    routine = ExpertRoutine(
        id="routine-1",
        title="Briefing",
        user_id="user-1",
        organization_id="routine-org",
        prompt="Brief me",
        crons=["0 9 * * *"],
        enabled=True,
        grants_credentials=True,
        credential_pins={"exa": _WORK_KEY},
    )
    kwargs = await _fire_into_users_chat(
        _args(routine_id="routine-1", run_at=None, cron="0 9 * * *"), routine
    )
    assert kwargs["credential_pins"] == {"exa": _WORK_KEY}


@pytest.mark.asyncio
async def test_a_schedule_made_before_pins_fires_with_none(caplog):
    legacy = CopilotTurnJobArgs.model_validate(
        {"user_id": "user-1", "session_id": "session-1", "message": "check CI"}
    )
    with caplog.at_level(logging.INFO, logger=_SCHEDULER_PATH):
        kwargs = await _fire_into_users_chat(legacy)
    assert kwargs["credential_pins"] == {}
    assert "no pinned credentials" in caplog.text


@pytest.mark.asyncio
async def test_reschedule_after_cap_keeps_the_pinned_accounts():
    args = _args(cap_retry_count=0, credential_pins={"exa": _WORK_KEY})
    mock_client = AsyncMock()
    with patch(f"{_SCHEDULER_PATH}.get_scheduler_client", return_value=mock_client):
        await _reschedule_one_shot_after_cap(args)
    kwargs = mock_client.add_copilot_turn_schedule.call_args.kwargs
    assert kwargs["credential_pins"] == {"exa": _WORK_KEY}


@pytest.mark.asyncio
async def test_execute_copilot_turn_creates_fresh_expert_session_in_same_scope():
    args = _args(
        session_id=None,
        expert_id="expert-1",
        organization_id="org-sched",
        team_id="team-sched",
    )
    mock_schedule_turn = AsyncMock()
    new_session = MagicMock(
        archived_at=None,
        session_id="new-expert-session",
        organization_id="org-sched",
        team_id="team-sched",
        expert_id="expert-1",
    )
    mock_create_session = AsyncMock(return_value=new_session)

    with (
        patch("backend.executor.scheduler.schedule_turn", new=mock_schedule_turn),
        patch(
            f"{_SCHEDULER_PATH}._expert_scope_status",
            new=AsyncMock(return_value="active"),
        ),
        patch(
            "backend.executor.scheduler.create_chat_session", new=mock_create_session
        ),
    ):
        await _execute_copilot_turn(**args.model_dump(mode="json"))

    mock_create_session.assert_awaited_once_with(
        "user-1",
        dry_run=False,
        organization_id="org-sched",
        team_id="team-sched",
        expert_id="expert-1",
        origin="automation",
        llm_auth_provider="platform",
        llm_credential_id=None,
    )
    assert mock_schedule_turn.call_args.kwargs["session_id"] == "new-expert-session"


@pytest.mark.asyncio
@pytest.mark.parametrize("session_id", [None, "session-1"], ids=["new", "existing"])
@pytest.mark.parametrize(
    "still_a_member, tenancy",
    [(True, ("org-sched", "team-sched")), (False, None)],
)
async def test_a_turn_runs_in_its_scheduled_org_only_while_its_owner_belongs(
    stub_live_tenancy_rpc, still_a_member, tenancy, session_id
):
    orgs = stub_live_tenancy_rpc
    orgs.has_live_resource_access.return_value = still_a_member
    orgs.resolve_default_tenancy.return_value = ("personal-org", "personal-team")
    args = _args(
        session_id=session_id, organization_id="org-sched", team_id="team-sched"
    )
    chat = MagicMock(
        archived_at=None,
        session_id="new-session",
        expert_id=None,
        organization_id="org-sched",
        team_id="team-sched",
    )
    mock_schedule_turn = AsyncMock()
    mock_create_session = AsyncMock(return_value=chat)

    with (
        patch("backend.executor.scheduler.schedule_turn", new=mock_schedule_turn),
        patch(
            "backend.executor.scheduler.create_chat_session", new=mock_create_session
        ),
        patch(f"{_SCHEDULER_PATH}.get_chat_session", AsyncMock(return_value=chat)),
        patch(
            f"{_SCHEDULER_PATH}.get_chat_session_metadata", AsyncMock(return_value=chat)
        ),
    ):
        await _execute_copilot_turn(**args.model_dump(mode="json"))

    if not still_a_member:
        mock_schedule_turn.assert_not_awaited()
        mock_create_session.assert_not_awaited()
        orgs.resolve_default_tenancy.assert_not_called()
        return
    dispatched = mock_schedule_turn.call_args.kwargs
    assert (dispatched["organization_id"], dispatched["team_id"]) == tenancy
    if session_id is None:
        created = mock_create_session.await_args.kwargs
        assert (created["organization_id"], created["team_id"]) == tenancy
    orgs.has_live_resource_access.assert_awaited_once_with(
        "user-1", "org-sched", "team-sched", "execute"
    )
    orgs.resolve_default_tenancy.assert_not_called()


@pytest.mark.asyncio
async def test_a_follow_up_whose_membership_cannot_be_read_is_not_dispatched(
    stub_live_tenancy_rpc,
):
    stub_live_tenancy_rpc.has_live_resource_access.side_effect = RuntimeError(
        "database manager unavailable"
    )
    args = _args(session_id=None, organization_id="org-sched", team_id="team-sched")
    mock_schedule_turn = AsyncMock()
    mock_create_session = AsyncMock()

    with (
        patch("backend.executor.scheduler.schedule_turn", new=mock_schedule_turn),
        patch(
            "backend.executor.scheduler.create_chat_session", new=mock_create_session
        ),
    ):
        await _execute_copilot_turn(**args.model_dump(mode="json"))

    mock_create_session.assert_not_awaited()
    mock_schedule_turn.assert_not_awaited()


@pytest.mark.asyncio
async def test_execute_copilot_turn_rejects_missing_expert_before_fresh_session():
    args = _args(session_id=None, expert_id="archived-expert")
    mock_schedule_turn = AsyncMock()
    mock_create_session = AsyncMock()
    mock_self_delete = AsyncMock()

    with (
        patch("backend.executor.scheduler.schedule_turn", new=mock_schedule_turn),
        patch(
            f"{_SCHEDULER_PATH}._expert_scope_status",
            new=AsyncMock(return_value="missing"),
        ),
        patch(
            "backend.executor.scheduler.create_chat_session", new=mock_create_session
        ),
        patch(
            f"{_SCHEDULER_PATH}._self_delete_copilot_turn_schedule",
            new=mock_self_delete,
        ),
    ):
        await _execute_copilot_turn(**args.model_dump(mode="json"))

    mock_create_session.assert_not_awaited()
    mock_schedule_turn.assert_not_awaited()
    mock_self_delete.assert_awaited_once_with(args)


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["archived"])
async def test_execute_copilot_turn_skips_but_keeps_schedule_for_inactive_expert(
    status,
):
    """Archive is reversible, and copilot-turn schedules have no persisted
    cadence to revive from — so the firing is skipped WITHOUT deleting the
    schedule, and without burning the transient-lookup retry. (A paused
    expert holds a one-shot instead; see the paused-expert tests below.)"""
    args = _args(session_id=None, expert_id="expert-1")
    mock_create_session = AsyncMock()
    mock_self_delete = AsyncMock()
    mock_reschedule = AsyncMock()

    with (
        patch(
            f"{_SCHEDULER_PATH}._expert_scope_status",
            new=AsyncMock(return_value=status),
        ),
        patch(
            f"{_SCHEDULER_PATH}.create_chat_session",
            new=mock_create_session,
        ),
        patch(
            f"{_SCHEDULER_PATH}._self_delete_copilot_turn_schedule",
            new=mock_self_delete,
        ),
        patch(
            f"{_SCHEDULER_PATH}._reschedule_one_shot_after_expert_unavailable",
            new=mock_reschedule,
        ),
    ):
        await _execute_copilot_turn(**args.model_dump(mode="json"))

    mock_create_session.assert_not_awaited()
    mock_self_delete.assert_not_awaited()
    mock_reschedule.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["archived"])
async def test_explicit_session_skips_but_keeps_schedule_for_inactive_expert(status):
    args = _args(expert_id="expert-1")
    mock_schedule_turn = AsyncMock()
    mock_get_session = AsyncMock(
        return_value=MagicMock(
            archived_at=None, organization_id=None, team_id=None, expert_id="expert-1"
        )
    )
    mock_self_delete = AsyncMock()
    mock_reschedule = AsyncMock()

    with (
        patch(f"{_SCHEDULER_PATH}.schedule_turn", new=mock_schedule_turn),
        patch(f"{_SCHEDULER_PATH}.get_chat_session", new=mock_get_session),
        patch(
            f"{_SCHEDULER_PATH}._expert_scope_status",
            new=AsyncMock(return_value=status),
        ),
        patch(
            f"{_SCHEDULER_PATH}._self_delete_copilot_turn_schedule",
            new=mock_self_delete,
        ),
        patch(
            f"{_SCHEDULER_PATH}._reschedule_one_shot_after_expert_unavailable",
            new=mock_reschedule,
        ),
    ):
        await _execute_copilot_turn(**args.model_dump(mode="json"))

    mock_schedule_turn.assert_not_awaited()
    mock_self_delete.assert_not_awaited()
    mock_reschedule.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "session_id", [None, "session-1"], ids=["fresh-chat", "explicit-session"]
)
async def test_a_one_shot_on_a_paused_expert_waits_for_the_resume(session_id):
    """APScheduler drops a one-shot once it fires, so skipped while its
    expert is paused it would never run. It goes back an hour out instead,
    starting its other retries over, and isn't recorded as a new follow-up."""
    args = _args(
        session_id=session_id,
        expert_id="expert-1",
        expert_paused_wait_count=4,
        cap_retry_count=2,
    )
    client = AsyncMock()
    mock_create_session = AsyncMock()
    mock_schedule_turn = AsyncMock()
    mock_self_delete = AsyncMock()

    with (
        patch(
            f"{_SCHEDULER_PATH}._expert_scope_status",
            new=AsyncMock(return_value="paused"),
        ),
        patch(
            f"{_SCHEDULER_PATH}.get_chat_session",
            new=AsyncMock(
                return_value=MagicMock(
                    archived_at=None,
                    organization_id=None,
                    team_id=None,
                    expert_id="expert-1",
                )
            ),
        ),
        patch(f"{_SCHEDULER_PATH}.create_chat_session", new=mock_create_session),
        patch(f"{_SCHEDULER_PATH}.schedule_turn", new=mock_schedule_turn),
        patch(
            f"{_SCHEDULER_PATH}._self_delete_copilot_turn_schedule",
            new=mock_self_delete,
        ),
        patch(f"{_SCHEDULER_PATH}.get_scheduler_client", return_value=client),
    ):
        await _execute_copilot_turn(**args.model_dump(mode="json"))

    mock_create_session.assert_not_awaited()
    mock_schedule_turn.assert_not_awaited()
    mock_self_delete.assert_not_awaited()
    put_back = client.add_copilot_turn_schedule.await_args.kwargs
    assert put_back["session_id"] == session_id
    assert put_back["expert_id"] == "expert-1"
    assert put_back["expert_paused_wait_count"] == 5
    assert put_back["cap_retry_count"] == 0
    assert put_back["plan_hold"] is True
    wait = put_back["run_at"] - datetime.now(tz=timezone.utc)
    assert timedelta(minutes=55) < wait <= timedelta(hours=1)


@pytest.mark.asyncio
async def test_a_one_shot_held_for_a_paused_expert_is_dropped_after_90_days():
    args = _args(
        expert_id="expert-1", expert_paused_wait_count=_MAX_EXPERT_PAUSED_WAITS
    )
    client = AsyncMock()
    mock_drop = AsyncMock()

    with (
        patch(
            f"{_SCHEDULER_PATH}._expert_scope_status",
            new=AsyncMock(return_value="paused"),
        ),
        patch(
            f"{_SCHEDULER_PATH}.get_chat_session",
            new=AsyncMock(
                return_value=MagicMock(
                    archived_at=None,
                    organization_id=None,
                    team_id=None,
                    expert_id="expert-1",
                )
            ),
        ),
        patch(f"{_SCHEDULER_PATH}.schedule_turn", new=AsyncMock()),
        patch(f"{_SCHEDULER_PATH}._drop_job_from_routine", new=mock_drop),
        patch(f"{_SCHEDULER_PATH}.get_scheduler_client", return_value=client),
    ):
        await _execute_copilot_turn(**args.model_dump(mode="json"))

    client.add_copilot_turn_schedule.assert_not_awaited()
    mock_drop.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_cron_on_a_paused_expert_stays_registered_untouched():
    """A cron schedule outlives the pause by staying registered: its next
    tick asks again, so nothing is put back or removed."""
    args = _args(session_id=None, expert_id="expert-1", run_at=None, cron="0 9 * * *")
    client = AsyncMock()
    mock_create_session = AsyncMock()
    mock_self_delete = AsyncMock()

    with (
        patch(
            f"{_SCHEDULER_PATH}._expert_scope_status",
            new=AsyncMock(return_value="paused"),
        ),
        patch(f"{_SCHEDULER_PATH}.create_chat_session", new=mock_create_session),
        patch(
            f"{_SCHEDULER_PATH}._self_delete_copilot_turn_schedule",
            new=mock_self_delete,
        ),
        patch(f"{_SCHEDULER_PATH}.get_scheduler_client", return_value=client),
    ):
        await _execute_copilot_turn(**args.model_dump(mode="json"))

    mock_create_session.assert_not_awaited()
    mock_self_delete.assert_not_awaited()
    client.add_copilot_turn_schedule.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_one_shot_on_a_resumed_expert_fires_and_starts_its_hold_over():
    args = _args(expert_id="expert-1", expert_paused_wait_count=40)
    mock_schedule_turn = AsyncMock()

    with (
        patch(f"{_SCHEDULER_PATH}.schedule_turn", new=mock_schedule_turn),
        patch(
            f"{_SCHEDULER_PATH}.get_chat_session",
            new=AsyncMock(
                return_value=MagicMock(
                    archived_at=None,
                    organization_id=None,
                    team_id=None,
                    expert_id="expert-1",
                )
            ),
        ),
        patch(
            f"{_SCHEDULER_PATH}._expert_scope_status",
            new=AsyncMock(return_value="active"),
        ),
        patch(
            f"{_SCHEDULER_PATH}._admit_scheduled_turn",
            new=AsyncMock(side_effect=lambda job_args, *_: job_args),
        ) as admit,
    ):
        await _execute_copilot_turn(**args.model_dump(mode="json"))

    mock_schedule_turn.assert_awaited_once()
    assert admit.await_args.args[0].expert_paused_wait_count == 0


@pytest.mark.asyncio
async def test_execute_copilot_turn_fails_closed_when_expert_lost_during_creation():
    """The scope pre-check can race an archive/delete, after which
    ``create_chat_session`` drops the attribution and hands back a plain
    session. Dispatching there would write an expert's follow-up into
    Otto memory scope, so the turn is skipped — but the schedule is
    kept, because this window can't tell reversible archive from deletion;
    the next firing's scope check deletes it iff the expert is truly gone."""
    args = _args(session_id=None, expert_id="expert-1")
    new_session = MagicMock(
        archived_at=None,
        session_id="new-session-uuid",
        organization_id=None,
        team_id=None,
        expert_id=None,
    )
    mock_create_session = AsyncMock(return_value=new_session)
    mock_schedule_turn = AsyncMock()
    mock_self_delete = AsyncMock()

    with (
        patch("backend.executor.scheduler.schedule_turn", new=mock_schedule_turn),
        patch(
            f"{_SCHEDULER_PATH}._expert_scope_status",
            new=AsyncMock(return_value="active"),
        ),
        patch(
            "backend.executor.scheduler.create_chat_session", new=mock_create_session
        ),
        patch(
            f"{_SCHEDULER_PATH}._self_delete_copilot_turn_schedule",
            new=mock_self_delete,
        ),
    ):
        await _execute_copilot_turn(**args.model_dump(mode="json"))

    mock_schedule_turn.assert_not_awaited()
    mock_self_delete.assert_not_awaited()


@pytest.mark.asyncio
async def test_fresh_expert_one_shot_retries_when_lookup_is_unavailable():
    args = _args(session_id=None, expert_id="expert-1")
    mock_create_session = AsyncMock()
    mock_reschedule = AsyncMock()

    with (
        patch(
            f"{_SCHEDULER_PATH}._expert_scope_status",
            new=AsyncMock(return_value="unavailable"),
        ),
        patch(
            f"{_SCHEDULER_PATH}.create_chat_session",
            new=mock_create_session,
        ),
        patch(
            f"{_SCHEDULER_PATH}._reschedule_one_shot_after_expert_unavailable",
            new=mock_reschedule,
        ),
    ):
        await _execute_copilot_turn(**args.model_dump(mode="json"))

    mock_create_session.assert_not_awaited()
    mock_reschedule.assert_awaited_once_with(args)


@pytest.mark.asyncio
async def test_fresh_expert_one_shot_retries_when_workspace_is_unavailable():
    args = _args(session_id=None, expert_id="expert-1")
    mock_schedule_turn = AsyncMock()
    mock_create_session = AsyncMock(
        side_effect=ExpertPrivateTenancyNotFoundError("expert-1")
    )
    mock_reschedule = AsyncMock()

    with (
        patch(f"{_SCHEDULER_PATH}.schedule_turn", new=mock_schedule_turn),
        patch(
            f"{_SCHEDULER_PATH}._expert_scope_status",
            new=AsyncMock(return_value="active"),
        ),
        patch(
            f"{_SCHEDULER_PATH}.create_chat_session",
            new=mock_create_session,
        ),
        patch(
            f"{_SCHEDULER_PATH}._reschedule_one_shot_after_expert_unavailable",
            new=mock_reschedule,
        ),
    ):
        await _execute_copilot_turn(**args.model_dump(mode="json"))

    mock_schedule_turn.assert_not_awaited()
    mock_reschedule.assert_awaited_once_with(args)


@pytest.mark.asyncio
async def test_execute_copilot_turn_preserves_legacy_fresh_autopilot_job():
    args = _args(session_id=None)
    payload = args.model_dump(mode="json", exclude={"expert_id"})
    mock_schedule_turn = AsyncMock()
    new_session = MagicMock(
        archived_at=None,
        session_id="new-legacy-session",
        organization_id=None,
        team_id=None,
        expert_id=None,
    )
    mock_create_session = AsyncMock(return_value=new_session)
    mock_self_delete = AsyncMock()

    with (
        patch("backend.executor.scheduler.schedule_turn", new=mock_schedule_turn),
        patch(
            "backend.executor.scheduler.create_chat_session", new=mock_create_session
        ),
        patch(
            f"{_SCHEDULER_PATH}._self_delete_copilot_turn_schedule",
            new=mock_self_delete,
        ),
    ):
        await _execute_copilot_turn(**payload)

    mock_create_session.assert_awaited_once_with(
        "user-1",
        dry_run=False,
        organization_id=None,
        team_id=None,
        expert_id=None,
        origin="automation",
        llm_auth_provider="platform",
        llm_credential_id=None,
    )
    assert mock_schedule_turn.call_args.kwargs["session_id"] == "new-legacy-session"
    mock_self_delete.assert_not_awaited()


@pytest.mark.asyncio
async def test_execute_copilot_turn_dispatches_when_session_exists():
    args = _args()
    mock_schedule_turn = AsyncMock()
    mock_get_session = AsyncMock(
        return_value=MagicMock(
            archived_at=None, organization_id=None, team_id=None, expert_id=None
        )
    )

    with (
        patch("backend.executor.scheduler.schedule_turn", new=mock_schedule_turn),
        patch("backend.executor.scheduler.get_chat_session", new=mock_get_session),
    ):
        await _execute_copilot_turn(**args.model_dump(mode="json"))

    mock_schedule_turn.assert_awaited_once()
    call_kwargs = mock_schedule_turn.call_args.kwargs
    assert call_kwargs["session_id"] == "session-1"
    assert call_kwargs["message"] == "check CI"
    assert call_kwargs["tool_name"] == "schedule_followup"


@pytest.mark.asyncio
async def test_execute_copilot_turn_into_an_existing_session_is_not_a_user_turn():
    """A follow-up fired into a chat the user already owns must not persist as
    role="user".

    ``origin`` is a property of the session, so an interactive Otto chat
    stays interactive when a schedule fires into it — the confirm gate in
    ``expert_proposal`` falls back to the newest user-message sequence to prove
    a human answered the preview. A machine-authored turn landing as role="user"
    would raise that watermark and let a scheduled follow-up approve the expert
    change the scheduling turn previewed."""
    args = _args()
    mock_schedule_turn = AsyncMock()
    mock_get_session = AsyncMock(
        return_value=MagicMock(
            archived_at=None, organization_id=None, team_id=None, expert_id=None
        )
    )

    with (
        patch("backend.executor.scheduler.schedule_turn", new=mock_schedule_turn),
        patch("backend.executor.scheduler.get_chat_session", new=mock_get_session),
    ):
        await _execute_copilot_turn(**args.model_dump(mode="json"))

    assert mock_schedule_turn.call_args.kwargs["is_user_message"] is False


@pytest.mark.asyncio
async def test_execute_copilot_turn_into_a_fresh_session_stays_a_user_turn():
    """The sentinel path keeps the opener as the user turn: the fresh chat is
    stamped ``origin="automation"`` so no proposal can be parked in it, and the
    user-role first message is what titles the session."""
    args = _args(session_id=None)
    mock_schedule_turn = AsyncMock()
    mock_create_session = AsyncMock(
        return_value=MagicMock(
            session_id="new-session-uuid",
            organization_id=None,
            team_id=None,
            expert_id=None,
        )
    )

    with (
        patch("backend.executor.scheduler.schedule_turn", new=mock_schedule_turn),
        patch(
            "backend.executor.scheduler.create_chat_session", new=mock_create_session
        ),
    ):
        await _execute_copilot_turn(**args.model_dump(mode="json"))

    assert mock_schedule_turn.call_args.kwargs["is_user_message"] is True


@pytest.mark.asyncio
async def test_execute_copilot_turn_dispatches_when_expert_scope_matches():
    args = _args(expert_id="expert-1")
    mock_schedule_turn = AsyncMock()
    mock_get_session = AsyncMock(
        return_value=MagicMock(
            archived_at=None, organization_id=None, team_id=None, expert_id="expert-1"
        )
    )

    with (
        patch("backend.executor.scheduler.schedule_turn", new=mock_schedule_turn),
        patch("backend.executor.scheduler.get_chat_session", new=mock_get_session),
        patch(
            f"{_SCHEDULER_PATH}._expert_scope_status",
            new=AsyncMock(return_value="active"),
        ),
    ):
        await _execute_copilot_turn(**args.model_dump(mode="json"))

    mock_schedule_turn.assert_awaited_once()


@pytest.mark.asyncio
async def test_explicit_expert_one_shot_retries_when_lookup_is_unavailable():
    args = _args(expert_id="expert-1")
    mock_schedule_turn = AsyncMock()
    mock_get_session = AsyncMock(
        return_value=MagicMock(
            archived_at=None, organization_id=None, team_id=None, expert_id="expert-1"
        )
    )
    mock_reschedule = AsyncMock()

    with (
        patch(f"{_SCHEDULER_PATH}.schedule_turn", new=mock_schedule_turn),
        patch(f"{_SCHEDULER_PATH}.get_chat_session", new=mock_get_session),
        patch(
            f"{_SCHEDULER_PATH}._expert_scope_status",
            new=AsyncMock(return_value="unavailable"),
        ),
        patch(
            f"{_SCHEDULER_PATH}._reschedule_one_shot_after_expert_unavailable",
            new=mock_reschedule,
        ),
    ):
        await _execute_copilot_turn(**args.model_dump(mode="json"))

    mock_schedule_turn.assert_not_awaited()
    mock_reschedule.assert_awaited_once_with(args)


@pytest.mark.asyncio
async def test_expert_cron_does_not_duplicate_retry_when_lookup_is_unavailable():
    args = _args(
        session_id=None,
        expert_id="expert-1",
        run_at=None,
        cron="* * * * *",
    )
    mock_reschedule = AsyncMock()

    with (
        patch(
            f"{_SCHEDULER_PATH}._expert_scope_status",
            new=AsyncMock(return_value="unavailable"),
        ),
        patch(
            f"{_SCHEDULER_PATH}._reschedule_one_shot_after_expert_unavailable",
            new=mock_reschedule,
        ),
    ):
        await _execute_copilot_turn(**args.model_dump(mode="json"))

    mock_reschedule.assert_not_awaited()


@pytest.mark.asyncio
async def test_execute_copilot_turn_recovers_legacy_scope_from_owned_session():
    args = _args()
    payload = args.model_dump(mode="json", exclude={"expert_id"})
    session = MagicMock(
        archived_at=None, organization_id=None, team_id=None, expert_id="expert-1"
    )
    mock_schedule_turn = AsyncMock()
    mock_get_session = AsyncMock(return_value=session)
    mock_self_delete = AsyncMock()

    with (
        patch("backend.executor.scheduler.schedule_turn", new=mock_schedule_turn),
        patch("backend.executor.scheduler.get_chat_session", new=mock_get_session),
        patch(
            f"{_SCHEDULER_PATH}._expert_scope_status",
            new=AsyncMock(return_value="active"),
        ) as scope_status,
        patch(
            f"{_SCHEDULER_PATH}._self_delete_copilot_turn_schedule",
            new=mock_self_delete,
        ),
    ):
        await _execute_copilot_turn(**payload)

    scope_status.assert_awaited_once_with("user-1", "expert-1")
    mock_schedule_turn.assert_awaited_once()
    mock_self_delete.assert_not_awaited()


@pytest.mark.asyncio
async def test_execute_copilot_turn_rejects_changed_explicit_session_scope():
    args = _args(expert_id="expert-1")
    mock_schedule_turn = AsyncMock()
    mock_get_session = AsyncMock(
        return_value=MagicMock(
            archived_at=None, organization_id=None, team_id=None, expert_id="expert-2"
        )
    )
    mock_self_delete = AsyncMock()

    with (
        patch("backend.executor.scheduler.schedule_turn", new=mock_schedule_turn),
        patch("backend.executor.scheduler.get_chat_session", new=mock_get_session),
        patch(
            f"{_SCHEDULER_PATH}._self_delete_copilot_turn_schedule",
            new=mock_self_delete,
        ),
    ):
        await _execute_copilot_turn(**args.model_dump(mode="json"))

    mock_schedule_turn.assert_not_awaited()
    mock_self_delete.assert_awaited_once_with(args)


@pytest.mark.asyncio
@pytest.mark.parametrize("refusal", [ConcurrentTurnLimitError, SessionNotIdle])
async def test_execute_copilot_turn_slot_refusal_reschedules_one_shot(
    refusal, chat_blocked_events
):
    args = _args()  # run_at set → one-shot
    mock_schedule_turn = AsyncMock(side_effect=refusal("busy"))
    mock_get_session = AsyncMock(
        return_value=MagicMock(
            archived_at=None, organization_id=None, team_id=None, expert_id=None
        )
    )
    mock_reschedule = AsyncMock()

    with (
        patch("backend.executor.scheduler.schedule_turn", new=mock_schedule_turn),
        patch("backend.executor.scheduler.get_chat_session", new=mock_get_session),
        patch(f"{_SCHEDULER_PATH}._reschedule_one_shot_after_cap", new=mock_reschedule),
    ):
        await _execute_copilot_turn(**args.model_dump(mode="json"))

    mock_reschedule.assert_awaited_once()
    # The turn cap is a limit; a chat already busy with a turn is not.
    expected = (
        [("concurrency", "refused", "schedule")]
        if refusal is ConcurrentTurnLimitError
        else []
    )
    assert [
        (e["limit"], e["outcome"], e["surface"]) for e in chat_blocked_events
    ] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("refusal", [ConcurrentTurnLimitError, SessionNotIdle])
async def test_execute_copilot_turn_slot_refusal_does_not_reschedule_cron(refusal):
    """Cron schedules don't need an explicit reschedule — APScheduler will
    re-fire on the next cron tick."""
    args = _args(run_at=None, cron="* * * * *")  # recurring
    mock_schedule_turn = AsyncMock(side_effect=refusal("busy"))
    mock_get_session = AsyncMock(
        return_value=MagicMock(
            archived_at=None, organization_id=None, team_id=None, expert_id=None
        )
    )
    mock_reschedule = AsyncMock()

    with (
        patch("backend.executor.scheduler.schedule_turn", new=mock_schedule_turn),
        patch("backend.executor.scheduler.get_chat_session", new=mock_get_session),
        patch(f"{_SCHEDULER_PATH}._reschedule_one_shot_after_cap", new=mock_reschedule),
    ):
        await _execute_copilot_turn(**args.model_dump(mode="json"))

    mock_reschedule.assert_not_awaited()


@pytest.mark.asyncio
async def test_execute_copilot_turn_swallows_generic_exceptions():
    """Non-concurrency errors should be logged but not crash the scheduler."""
    args = _args()
    mock_schedule_turn = AsyncMock(side_effect=RuntimeError("transient queue error"))
    mock_get_session = AsyncMock(
        return_value=MagicMock(
            archived_at=None, organization_id=None, team_id=None, expert_id=None
        )
    )

    with (
        patch("backend.executor.scheduler.schedule_turn", new=mock_schedule_turn),
        patch("backend.executor.scheduler.get_chat_session", new=mock_get_session),
    ):
        # Must not raise — scheduler can't propagate exceptions out of jobs.
        await _execute_copilot_turn(**args.model_dump(mode="json"))


# ---------------------------------------------------------------------------
# _self_delete_copilot_turn_schedule
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_self_delete_copilot_turn_no_op_without_schedule_id():
    args = CopilotTurnJobArgs(
        schedule_id=None,
        user_id="u",
        session_id="s",
        message="m",
        run_at=datetime.now(tz=timezone.utc),
    )
    mock_client = AsyncMock()
    with patch(f"{_SCHEDULER_PATH}.get_scheduler_client", return_value=mock_client):
        await _self_delete_copilot_turn_schedule(args)
    mock_client.delete_schedule.assert_not_awaited()


@pytest.mark.asyncio
async def test_self_delete_copilot_turn_calls_delete_schedule():
    args = _args()
    mock_client = AsyncMock()
    with patch(f"{_SCHEDULER_PATH}.get_scheduler_client", return_value=mock_client):
        await _self_delete_copilot_turn_schedule(args)
    mock_client.delete_schedule.assert_awaited_once_with(
        schedule_id="sched-1", user_id="user-1"
    )


@pytest.mark.asyncio
async def test_self_delete_copilot_turn_swallows_errors():
    args = _args()
    mock_client = AsyncMock()
    mock_client.delete_schedule.side_effect = RuntimeError("scheduler down")
    with patch(f"{_SCHEDULER_PATH}.get_scheduler_client", return_value=mock_client):
        # Must not raise — best-effort cleanup.
        await _self_delete_copilot_turn_schedule(args)


@pytest.mark.asyncio
async def test_self_delete_switches_off_the_routine_that_lost_the_job():
    store = MagicMock(mark_routine_unscheduled=AsyncMock())
    with (
        patch(f"{_SCHEDULER_PATH}.get_scheduler_client", return_value=AsyncMock()),
        patch(f"{_SCHEDULER_PATH}.experts_db", return_value=store),
    ):
        await _self_delete_copilot_turn_schedule(_args(routine_id="routine-1"))
    store.mark_routine_unscheduled.assert_awaited_once_with(
        "routine-1", "sched-1", job_permissions=None
    )


# ---------------------------------------------------------------------------
# _best_effort_unschedule
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_unschedule_without_id_is_a_no_op():
    mock_client = AsyncMock()
    with patch(f"{_SCHEDULER_PATH}.get_scheduler_client", return_value=mock_client):
        await _best_effort_unschedule(None, "user-1", reason="test")
    mock_client.delete_schedule.assert_not_awaited()
    mock_client.get_execution_schedules.assert_not_awaited()


# ---------------------------------------------------------------------------
# _reschedule_one_shot_after_cap
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reschedule_after_cap_creates_new_schedule_and_bumps_counter():
    args = _args(cap_retry_count=0)
    mock_client = AsyncMock()
    with patch(f"{_SCHEDULER_PATH}.get_scheduler_client", return_value=mock_client):
        await _reschedule_one_shot_after_cap(args)
    mock_client.add_copilot_turn_schedule.assert_awaited_once()
    kwargs = mock_client.add_copilot_turn_schedule.call_args.kwargs
    assert kwargs["session_id"] == "session-1"
    assert kwargs["message"] == "check CI"
    assert kwargs["cap_retry_count"] == 1
    assert kwargs["run_at"] is not None


@pytest.mark.asyncio
async def test_reschedule_after_cap_preserves_user_timezone():
    """The reschedule path must forward the original user_timezone, otherwise
    the new one-shot job's trigger defaults to UTC and the timezone surfaced
    in the job info / logs no longer matches what the user requested."""
    args = _args(cap_retry_count=0, user_timezone="America/New_York")
    mock_client = AsyncMock()
    with patch(f"{_SCHEDULER_PATH}.get_scheduler_client", return_value=mock_client):
        await _reschedule_one_shot_after_cap(args)
    kwargs = mock_client.add_copilot_turn_schedule.call_args.kwargs
    assert kwargs["user_timezone"] == "America/New_York"


@pytest.mark.asyncio
async def test_reschedule_after_cap_preserves_expert_scope():
    """The reschedule path must forward the original expert_id, otherwise a
    capped expert follow-up retries into a plain session and its work escapes
    the expert's thread, budget, and isolated memory scope."""
    args = _args(cap_retry_count=0, expert_id="expert-1")
    mock_client = AsyncMock()
    with patch(f"{_SCHEDULER_PATH}.get_scheduler_client", return_value=mock_client):
        await _reschedule_one_shot_after_cap(args)
    kwargs = mock_client.add_copilot_turn_schedule.call_args.kwargs
    assert kwargs["expert_id"] == "expert-1"


@pytest.mark.asyncio
async def test_reschedule_after_cap_drops_when_max_retries_reached():
    args = _args(cap_retry_count=_MAX_CAP_RETRIES)
    mock_client = AsyncMock()
    with patch(f"{_SCHEDULER_PATH}.get_scheduler_client", return_value=mock_client):
        await _reschedule_one_shot_after_cap(args)
    mock_client.add_copilot_turn_schedule.assert_not_awaited()


@pytest.mark.asyncio
async def test_reschedule_after_cap_swallows_errors():
    args = _args(cap_retry_count=0)
    mock_client = AsyncMock()
    mock_client.add_copilot_turn_schedule.side_effect = RuntimeError("scheduler down")
    with patch(f"{_SCHEDULER_PATH}.get_scheduler_client", return_value=mock_client):
        # Must not raise — best-effort retry.
        await _reschedule_one_shot_after_cap(args)


@pytest.mark.asyncio
async def test_expert_lookup_retry_preserves_scope_and_is_bounded():
    args = _args(
        cap_retry_count=0,
        expert_id="expert-1",
        organization_id="org-1",
        team_id="team-1",
    )
    mock_client = AsyncMock()
    with patch(f"{_SCHEDULER_PATH}.get_scheduler_client", return_value=mock_client):
        await _reschedule_one_shot_after_expert_unavailable(args)

    kwargs = mock_client.add_copilot_turn_schedule.await_args.kwargs
    assert kwargs["cap_retry_count"] == 0
    assert kwargs["expert_lookup_retry_count"] == 1
    assert kwargs["expert_id"] == "expert-1"
    assert kwargs["organization_id"] == "org-1"
    assert kwargs["team_id"] == "team-1"

    exhausted = args.model_copy(
        update={"expert_lookup_retry_count": _MAX_EXPERT_LOOKUP_RETRIES}
    )
    mock_client.reset_mock()
    with patch(f"{_SCHEDULER_PATH}.get_scheduler_client", return_value=mock_client):
        await _reschedule_one_shot_after_expert_unavailable(exhausted)
    mock_client.add_copilot_turn_schedule.assert_not_awaited()


@pytest.mark.asyncio
async def test_expert_lookup_and_cap_retries_have_independent_budgets():
    mock_client = AsyncMock()
    after_expert_retry = _args(
        cap_retry_count=0,
        expert_lookup_retry_count=_MAX_EXPERT_LOOKUP_RETRIES,
        expert_id="expert-1",
    )
    with patch(f"{_SCHEDULER_PATH}.get_scheduler_client", return_value=mock_client):
        await _reschedule_one_shot_after_cap(after_expert_retry)

    cap_kwargs = mock_client.add_copilot_turn_schedule.await_args.kwargs
    assert cap_kwargs["cap_retry_count"] == 1
    assert cap_kwargs["expert_lookup_retry_count"] == _MAX_EXPERT_LOOKUP_RETRIES

    mock_client.reset_mock()
    after_cap_retry = _args(
        cap_retry_count=_MAX_CAP_RETRIES,
        expert_lookup_retry_count=0,
        expert_id="expert-1",
    )
    with patch(f"{_SCHEDULER_PATH}.get_scheduler_client", return_value=mock_client):
        await _reschedule_one_shot_after_expert_unavailable(after_cap_retry)

    expert_kwargs = mock_client.add_copilot_turn_schedule.await_args.kwargs
    assert expert_kwargs["cap_retry_count"] == _MAX_CAP_RETRIES
    assert expert_kwargs["expert_lookup_retry_count"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("retry", "kind", "max_retries"),
    [
        (
            _reschedule_one_shot_after_plan_unreadable,
            "plan_lookup",
            _MAX_PLAN_LOOKUP_RETRIES,
        ),
        (_reschedule_one_shot_after_limits_unreadable, "limits", _MAX_LIMITS_RETRIES),
    ],
    ids=["plan-lookup", "limits"],
)
async def test_an_outage_retry_and_a_cap_retry_have_independent_budgets(
    retry, kind, max_retries
):
    mock_client = AsyncMock()
    with patch(f"{_SCHEDULER_PATH}.get_scheduler_client", return_value=mock_client):
        await retry(_args(cap_retry_count=_MAX_CAP_RETRIES))
        outage_kwargs = mock_client.add_copilot_turn_schedule.await_args.kwargs
        mock_client.reset_mock()
        await _reschedule_one_shot_after_cap(
            _args(**{f"{kind}_retry_count": max_retries})
        )
        cap_kwargs = mock_client.add_copilot_turn_schedule.await_args.kwargs

    assert outage_kwargs["cap_retry_count"] == _MAX_CAP_RETRIES
    assert outage_kwargs[f"{kind}_retry_count"] == 1
    assert cap_kwargs["cap_retry_count"] == 1
    assert cap_kwargs[f"{kind}_retry_count"] == max_retries


# ---------------------------------------------------------------------------
# GraphExecutionJobArgs back-compat — legacy rows have no `kind`
# ---------------------------------------------------------------------------


def test_graph_args_defaults_kind_to_graph():
    """Existing persisted job kwargs predate the kind discriminator. The
    default must let them deserialize unchanged."""
    args = GraphExecutionJobArgs(
        user_id="u",
        graph_id="g",
        graph_version=1,
        cron="* * * * *",
        input_data={},
        input_credentials={},
    )
    assert args.kind == "graph"


def test_graph_args_expert_id_defaults_to_none():
    """Legacy persisted job kwargs predate expert attribution; they must
    deserialize with ``expert_id=None``."""
    args = GraphExecutionJobArgs(
        user_id="u",
        graph_id="g",
        graph_version=1,
        cron="* * * * *",
        input_data={},
        input_credentials={},
    )
    assert args.expert_id is None


@pytest.mark.asyncio
async def test_execute_graph_forwards_expert_id_and_schedule_id():
    """An expert-attributed schedule must stamp its expert_id and its own id
    onto the execution it creates, so any surface can answer "who ran this"
    and "did it run on schedule"."""
    args = GraphExecutionJobArgs(
        schedule_id="sched-1",
        user_id="user-1",
        graph_id="graph-1",
        graph_version=3,
        cron="0 7 * * *",
        input_data={},
        input_credentials={},
        organization_id="expert-org",
        team_id="expert-team",
        expert_id="expert-1",
    )
    mock_add = AsyncMock(return_value=MagicMock(id="exec-1"))
    mock_db = MagicMock()
    mock_db.has_live_resource_access = AsyncMock(return_value=True)
    mock_db.resolve_unique_library_agent_scope = AsyncMock(
        return_value=("personal-org", "personal-team")
    )
    mock_db.resolve_private_expert_tenancy = AsyncMock(
        return_value=("personal-org", "personal-team")
    )
    mock_db.has_live_resource_access = AsyncMock(return_value=True)
    mock_db.increment_onboarding_runs = AsyncMock()

    with (
        patch(f"{_SCHEDULER_PATH}.execution_utils.add_graph_execution", new=mock_add),
        patch(
            f"{_SCHEDULER_PATH}.get_database_manager_async_client",
            return_value=mock_db,
        ),
    ):
        await _execute_graph(**args.model_dump(mode="json"))

    assert mock_add.call_args.kwargs["expert_id"] == "expert-1"
    assert mock_add.call_args.kwargs["schedule_id"] == "sched-1"


def _team_plan_ending(ends_at: datetime) -> OrgPlanSnapshot:
    return OrgPlanSnapshot(
        org_id="team-org",
        exists=True,
        is_live=True,
        plan=OrgPlan(
            tier="BUSINESS",
            seats=3,
            status="active",
            ends_at=ends_at,
            note=None,
            updated_at=ends_at,
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("grace_days", "fires_while_ended"),
    [(0, False), (7, True)],
    ids=["no-grace", "within-7-grace-days"],
)
async def test_a_workflow_schedule_in_an_org_whose_plan_ended_pauses_until_renewed(
    mocker, caplog, grace_days, fires_while_ended
):
    """While the org is read-only the schedule doesn't fire and creates no
    failed run; it fires again by itself once an admin extends the plan.
    The grace days keep it running until they are over."""
    plan = {"ends_at": datetime.now(tz=timezone.utc) - timedelta(days=1)}
    mocker.patch.object(
        entitlement,
        "get_org_plan_snapshot",
        AsyncMock(side_effect=lambda _org: _team_plan_ending(plan["ends_at"])),
    )
    mocker.patch.object(entitlement, "is_platform_payment_enabled", return_value=True)
    mocker.patch.object(org_plan.settings.config, "org_plan_grace_days", grace_days)
    # The real check, under the conftest's default of no ended plans.
    mocker.patch(
        f"{_SCHEDULER_PATH}.org_plan_has_ended", new=entitlement.org_plan_has_ended
    )
    args = GraphExecutionJobArgs(
        schedule_id="sched-1",
        user_id="user-1",
        graph_id="graph-1",
        graph_version=3,
        cron="* * * * *",
        input_data={},
        input_credentials={},
        organization_id="team-org",
        team_id="team-1",
    )
    add_run = AsyncMock(return_value=MagicMock(id="exec-1"))
    db = MagicMock()
    db.has_live_resource_access = AsyncMock(return_value=True)
    db.increment_onboarding_runs = AsyncMock()

    with (
        patch(f"{_SCHEDULER_PATH}.execution_utils.add_graph_execution", new=add_run),
        patch(f"{_SCHEDULER_PATH}.get_database_manager_async_client", return_value=db),
        patch(f"{_SCHEDULER_PATH}.schedule_skips.note_run_started", AsyncMock()),
        caplog.at_level(logging.INFO, logger=_SCHEDULER_PATH),
    ):
        await _execute_graph(**args.model_dump(mode="json"))
        assert add_run.await_count == int(fires_while_ended)
        assert not any(record.levelno >= logging.ERROR for record in caplog.records)

        plan["ends_at"] = datetime.now(tz=timezone.utc) + timedelta(days=365)
        await _execute_graph(**args.model_dump(mode="json"))

    assert add_run.await_count == int(fires_while_ended) + 1
    assert add_run.call_args.kwargs["schedule_id"] == "sched-1"
    paused = "Schedule sched-1 of graph #graph-1 is paused" in caplog.text
    assert paused is not fires_while_ended


@pytest.mark.asyncio
async def test_a_workflow_schedule_whose_plan_cant_be_read_still_runs(caplog):
    """As the turn queue and the HTTP gate do: an outage must not skip the
    tick of an organization whose plan may be fine. The run's own
    entitlement check reads the plan again (``add_graph_execution``)."""
    args = GraphExecutionJobArgs(
        schedule_id="sched-1",
        user_id="user-1",
        graph_id="graph-1",
        graph_version=3,
        cron="* * * * *",
        input_data={},
        input_credentials={},
        organization_id="team-org",
        team_id="team-1",
    )
    add_run = AsyncMock(return_value=MagicMock(id="exec-1"))
    db = MagicMock()
    db.has_live_resource_access = AsyncMock(return_value=True)
    db.increment_onboarding_runs = AsyncMock()
    unreadable = AsyncMock(side_effect=ConnectionError("database unavailable"))

    with (
        patch(f"{_SCHEDULER_PATH}.org_plan_has_ended", new=unreadable),
        patch(f"{_SCHEDULER_PATH}.execution_utils.add_graph_execution", new=add_run),
        patch(f"{_SCHEDULER_PATH}.get_database_manager_async_client", return_value=db),
        patch(f"{_SCHEDULER_PATH}.schedule_skips.note_run_started", AsyncMock()),
        caplog.at_level(logging.INFO, logger=_SCHEDULER_PATH),
    ):
        await _execute_graph(**args.model_dump(mode="json"))

    add_run.assert_awaited_once()
    assert add_run.call_args.kwargs["organization_id"] == "team-org"
    assert "Could not read whether the plan of org team-org ended" in caplog.text
    assert not any(record.levelno >= logging.ERROR for record in caplog.records)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "refusal",
    [
        UserPaywalledError("A subscription is required to run agents."),
        UserBannedError("This account is banned, so its workflows can't run."),
    ],
)
async def test_execute_graph_quietly_skips_a_refused_owner(caplog, refusal):
    args = GraphExecutionJobArgs(
        schedule_id="sched-1",
        user_id="user-1",
        graph_id="graph-1",
        graph_version=3,
        cron="* * * * *",
        input_data={},
        input_credentials={},
    )
    mock_add = AsyncMock(side_effect=refusal)
    mock_db = MagicMock()
    mock_db.resolve_unique_library_agent_scope = AsyncMock(
        return_value=("personal-org", "personal-team")
    )
    mock_db.resolve_private_expert_tenancy = AsyncMock(
        return_value=("personal-org", "personal-team")
    )
    mock_db.has_live_resource_access = AsyncMock(return_value=True)
    mock_db.increment_onboarding_runs = AsyncMock()

    with (
        patch(f"{_SCHEDULER_PATH}.execution_utils.add_graph_execution", new=mock_add),
        patch(
            f"{_SCHEDULER_PATH}.get_database_manager_async_client",
            return_value=mock_db,
        ),
        caplog.at_level(logging.INFO, logger=_SCHEDULER_PATH),
    ):
        await _execute_graph(**args.model_dump(mode="json"))

    mock_db.increment_onboarding_runs.assert_not_awaited()
    assert any(
        record.levelno == logging.INFO
        and "Skipping scheduled run for graph #graph-1" in record.getMessage()
        for record in caplog.records
    )
    assert not any(record.levelno >= logging.ERROR for record in caplog.records)


@pytest.mark.asyncio
async def test_a_refused_scheduled_run_logs_why_and_where_not_the_refusal(caplog):
    """The refusal's words are for the person refused, so the log records
    its reason and the organization instead: whatever the words say, such as
    a name, stays out of it."""
    args = GraphExecutionJobArgs(
        schedule_id="sched-1",
        user_id="user-1",
        graph_id="graph-1",
        graph_version=3,
        cron="* * * * *",
        input_data={},
        input_credentials={},
        organization_id="team-org",
        team_id="team-1",
    )
    refusal = UserPaywalledError(
        "This organization's plan has ended. Ask Dana to renew it.",
        reason="org_plan_ended",
        org_id="team-org",
    )
    mock_db = MagicMock()
    mock_db.has_live_resource_access = AsyncMock(return_value=True)
    mock_db.increment_onboarding_runs = AsyncMock()

    with (
        patch(
            f"{_SCHEDULER_PATH}.execution_utils.add_graph_execution",
            new=AsyncMock(side_effect=refusal),
        ),
        patch(
            f"{_SCHEDULER_PATH}.get_database_manager_async_client",
            return_value=mock_db,
        ),
        patch(
            f"{_SCHEDULER_PATH}._paused_for_an_ended_plan",
            AsyncMock(return_value=False),
        ),
        caplog.at_level(logging.DEBUG),
    ):
        await _execute_graph(**args.model_dump(mode="json"))

    assert not [r for r in caplog.records if "Dana" in r.getMessage()]
    assert any(
        "org_plan_ended" in record.getMessage() and "team-org" in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.parametrize(
    "job, work",
    [
        (
            execute_community_rebuild,
            "backend.copilot.graphiti.maintenance.rebuild_all_memory_communities",
        ),
        (
            execute_nightly_batch_sync,
            "backend.copilot.graphiti.maintenance.run_all_memory_nightly",
        ),
        (
            execute_skill_learning_sync,
            "backend.copilot.learning.nightly.run_skill_learning_pass",
        ),
    ],
)
def test_a_nightly_job_does_no_work_for_a_banned_owner(job, work):
    def flag_on_and_owner_banned(coro, *args, **kwargs):
        coro.close()
        return True

    with (
        patch(f"{_SCHEDULER_PATH}.run_async", side_effect=flag_on_and_owner_banned),
        patch(work) as work_fn,
    ):
        assert job("user-1") is None

    work_fn.assert_not_called()


def test_a_memory_cron_skips_when_the_ban_is_unreadable():
    """Bounded by the registry gate's own budget, and skipped like it."""
    timeouts = []

    def ban_lookup_times_out(coro, *args, **kwargs):
        coro.close()
        timeouts.append(kwargs.get("timeout"))
        raise concurrent.futures.TimeoutError()

    with (
        patch(f"{_SCHEDULER_PATH}.run_async", side_effect=ban_lookup_times_out),
        patch("backend.copilot.graphiti.maintenance.run_all_memory_nightly") as work,
    ):
        assert execute_nightly_batch_sync("user-1") is None

    work.assert_not_called()
    assert timeouts == [scheduler_module.bridge_timeout()]


@pytest.mark.asyncio
async def test_execute_graph_checks_live_tenancy_through_rpc(
    stub_live_tenancy_rpc,
):
    args = GraphExecutionJobArgs(
        schedule_id="sched-1",
        user_id="user-1",
        graph_id="graph-1",
        graph_version=1,
        cron="0 7 * * *",
        input_data={},
        input_credentials={},
        organization_id="org-1",
        team_id="team-1",
    )
    stub_live_tenancy_rpc.has_live_resource_access.return_value = False
    mock_add = AsyncMock()

    with patch(
        f"{_SCHEDULER_PATH}.execution_utils.add_graph_execution",
        new=mock_add,
    ):
        await _execute_graph(**args.model_dump(mode="json"))

    stub_live_tenancy_rpc.has_live_resource_access.assert_awaited_once_with(
        "user-1", "org-1", "team-1", "execute"
    )
    mock_add.assert_not_awaited()


@pytest.mark.asyncio
async def test_execute_legacy_graph_fails_closed_when_scope_is_ambiguous(
    stub_live_tenancy_rpc,
):
    args = GraphExecutionJobArgs(
        schedule_id="sched-legacy",
        user_id="user-1",
        graph_id="graph-in-team-a-and-b",
        graph_version=1,
        cron="0 7 * * *",
        input_data={},
        input_credentials={},
    )
    stub_live_tenancy_rpc.resolve_unique_library_agent_scope = AsyncMock(
        return_value=None
    )
    mock_add = AsyncMock()

    with patch(
        f"{_SCHEDULER_PATH}.execution_utils.add_graph_execution",
        new=mock_add,
    ):
        await _execute_graph(**args.model_dump(mode="json"))

    stub_live_tenancy_rpc.resolve_unique_library_agent_scope.assert_awaited_once_with(
        "user-1", "graph-in-team-a-and-b", 1
    )
    stub_live_tenancy_rpc.has_live_resource_access.assert_not_awaited()
    mock_add.assert_not_awaited()


@pytest.mark.asyncio
async def test_execute_graph_quietly_skips_unavailable_expert(caplog):
    args = GraphExecutionJobArgs(
        schedule_id="sched-1",
        user_id="user-1",
        graph_id="graph-1",
        graph_version=3,
        cron="0 7 * * *",
        input_data={},
        input_credentials={},
        expert_id="expert-1",
    )
    mock_add = AsyncMock(side_effect=ExpertNotFoundError("expert-1"))
    mock_db = MagicMock()
    mock_db.has_live_resource_access = AsyncMock(return_value=True)
    mock_db.resolve_unique_library_agent_scope = AsyncMock(
        return_value=("personal-org", "personal-team")
    )
    mock_db.resolve_private_expert_tenancy = AsyncMock(
        return_value=("personal-org", "personal-team")
    )
    mock_db.has_live_resource_access = AsyncMock(return_value=True)
    mock_db.increment_onboarding_runs = AsyncMock()

    with (
        patch(f"{_SCHEDULER_PATH}.execution_utils.add_graph_execution", new=mock_add),
        patch(
            f"{_SCHEDULER_PATH}.get_database_manager_async_client",
            return_value=mock_db,
        ),
        caplog.at_level(logging.INFO, logger=_SCHEDULER_PATH),
    ):
        await _execute_graph(**args.model_dump(mode="json"))

    mock_db.increment_onboarding_runs.assert_not_awaited()
    assert "Skipping scheduled expert run" in caplog.text
    assert not any(record.levelno >= logging.ERROR for record in caplog.records)


@pytest.mark.asyncio
async def test_execute_graph_retries_missing_workspace_on_next_tick(caplog):
    args = GraphExecutionJobArgs(
        schedule_id="sched-1",
        user_id="user-1",
        graph_id="graph-1",
        graph_version=3,
        cron="0 7 * * *",
        input_data={},
        input_credentials={},
        expert_id="expert-1",
    )
    mock_add = AsyncMock(side_effect=ExpertPrivateTenancyNotFoundError("expert-1"))
    mock_db = MagicMock()
    mock_db.has_live_resource_access = AsyncMock(return_value=True)
    mock_db.resolve_unique_library_agent_scope = AsyncMock(
        return_value=("personal-org", "personal-team")
    )
    mock_db.resolve_private_expert_tenancy = AsyncMock(
        return_value=("personal-org", "personal-team")
    )
    mock_db.has_live_resource_access = AsyncMock(return_value=True)
    mock_db.increment_onboarding_runs = AsyncMock()

    with (
        patch(f"{_SCHEDULER_PATH}.execution_utils.add_graph_execution", new=mock_add),
        patch(
            f"{_SCHEDULER_PATH}.get_database_manager_async_client",
            return_value=mock_db,
        ),
        caplog.at_level(logging.WARNING, logger=_SCHEDULER_PATH),
    ):
        await _execute_graph(**args.model_dump(mode="json"))

    mock_db.increment_onboarding_runs.assert_not_awaited()
    assert "next schedule tick will retry" in caplog.text
    assert not any(record.levelno >= logging.ERROR for record in caplog.records)


# ---------------------------------------------------------------------------
# _expert_scope_status
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_expert_scope_status_active_for_accessible_expert():
    store = MagicMock()
    store.get_expert = AsyncMock(
        return_value=MagicMock(is_archived=False, schedules_paused_at=None)
    )
    store.expert_row_exists = AsyncMock()

    with patch(f"{_SCHEDULER_PATH}.experts_db", return_value=store):
        assert await _expert_scope_status("user-1", "expert-1") == "active"

    store.expert_row_exists.assert_not_awaited()


@pytest.mark.asyncio
async def test_expert_scope_status_existing_but_inaccessible_is_unavailable():
    """An expert that still EXISTS but is archived or no longer PRIVATE must
    map to the non-deleting skip path — only a truly-gone row may trigger the
    irreversible schedule self-delete."""
    store = MagicMock()
    store.get_expert = AsyncMock(return_value=None)
    store.expert_row_exists = AsyncMock(return_value=True)

    with patch(f"{_SCHEDULER_PATH}.experts_db", return_value=store):
        assert await _expert_scope_status("user-1", "expert-1") == "unavailable"

    store.expert_row_exists.assert_awaited_once_with("user-1", "expert-1")


@pytest.mark.asyncio
async def test_expert_scope_status_missing_only_when_row_is_gone():
    store = MagicMock()
    store.get_expert = AsyncMock(return_value=None)
    store.expert_row_exists = AsyncMock(return_value=False)

    with patch(f"{_SCHEDULER_PATH}.experts_db", return_value=store):
        assert await _expert_scope_status("user-1", "expert-1") == "missing"


@pytest.mark.asyncio
async def test_expert_scope_status_lookup_failure_is_unavailable():
    store = MagicMock()
    store.get_expert = AsyncMock(side_effect=RuntimeError("db down"))

    with patch(f"{_SCHEDULER_PATH}.experts_db", return_value=store):
        assert await _expert_scope_status("user-1", "expert-1") == "unavailable"


def test_copilot_turn_args_expert_id_defaults_to_none():
    """Legacy persisted copilot-turn kwargs predate expert attribution; they
    must deserialize with ``expert_id=None``."""
    args = CopilotTurnJobArgs(
        user_id="u",
        session_id="s",
        message="m",
        run_at=datetime.now(tz=timezone.utc),
    )
    assert args.expert_id is None


def test_copilot_turn_args_cap_retry_count_defaults_to_zero():
    args = CopilotTurnJobArgs(
        user_id="u",
        session_id="s",
        message="m",
        run_at=datetime.now(tz=timezone.utc),
    )
    assert args.cap_retry_count == 0
    assert args.expert_lookup_retry_count == 0
    assert args.expert_id is None


def test_add_copilot_turn_schedule_persists_expert_scope():
    scheduler = Scheduler(register_system_tasks=False)
    job = _mock_job({})
    run_at = datetime.now(tz=timezone.utc) + timedelta(hours=1)
    expert_store = MagicMock()
    expert_store.resolve_private_expert_tenancy = AsyncMock(
        return_value=("personal-org", "personal-team")
    )

    with (
        patch(f"{_SCHEDULER_PATH}.experts_db", return_value=expert_store),
        patch(
            f"{_SCHEDULER_PATH}.run_async",
            side_effect=lambda coro, *a, **k: asyncio.run(coro),
        ),
        patch.object(scheduler, "_persist_schedule", return_value=job) as persist,
    ):
        info = scheduler.add_copilot_turn_schedule(
            user_id="user-1",
            session_id=None,
            message="daily brief",
            run_at=run_at,
            user_timezone="UTC",
            cap_retry_count=1,
            expert_lookup_retry_count=1,
            organization_id="shared-org",
            team_id="shared-team",
            expert_id="expert-1",
        )

    expert_store.resolve_private_expert_tenancy.assert_awaited_once_with(
        "user-1", "expert-1"
    )
    job_args = persist.call_args.kwargs["job_args"]

    assert job_args.cap_retry_count == 1
    assert job_args.expert_lookup_retry_count == 1
    assert job_args.expert_id == "expert-1"
    # Expert validation at creation also pins the job to personal tenancy,
    # mirroring add_graph_execution_schedule.
    assert job_args.organization_id == "personal-org"
    assert job_args.team_id == "personal-team"
    assert info.expert_id == "expert-1"


def test_add_copilot_turn_schedule_rejects_invalid_expert_before_persisting():
    scheduler = Scheduler(register_system_tasks=False)
    run_at = datetime.now(tz=timezone.utc) + timedelta(hours=1)
    expert_store = MagicMock()
    expert_store.resolve_private_expert_tenancy = AsyncMock(
        side_effect=ValueError("not found")
    )

    with (
        patch(f"{_SCHEDULER_PATH}.experts_db", return_value=expert_store),
        patch(
            f"{_SCHEDULER_PATH}.run_async",
            side_effect=lambda coro, *a, **k: asyncio.run(coro),
        ),
        patch.object(scheduler, "_persist_schedule") as persist,
        pytest.raises(ValueError, match="not found"),
    ):
        scheduler.add_copilot_turn_schedule(
            user_id="attacker",
            session_id=None,
            message="daily brief",
            run_at=run_at,
            user_timezone="UTC",
            expert_id="victim-expert",
        )

    persist.assert_not_called()


def test_add_copilot_turn_schedule_skips_expert_lookup_for_autopilot():
    scheduler = Scheduler(register_system_tasks=False)
    job = _mock_job({})
    run_at = datetime.now(tz=timezone.utc) + timedelta(hours=1)
    expert_store = MagicMock()
    expert_store.resolve_private_expert_tenancy = AsyncMock()

    with (
        patch(f"{_SCHEDULER_PATH}.experts_db", return_value=expert_store),
        patch.object(scheduler, "_persist_schedule", return_value=job) as persist,
    ):
        scheduler.add_copilot_turn_schedule(
            user_id="user-1",
            session_id=None,
            message="daily brief",
            run_at=run_at,
            user_timezone="UTC",
            organization_id="org-1",
            team_id="team-1",
        )

    expert_store.resolve_private_expert_tenancy.assert_not_awaited()
    job_args = persist.call_args.kwargs["job_args"]
    assert job_args.expert_id is None
    assert job_args.organization_id == "org-1"
    assert job_args.team_id == "team-1"


def test_add_graph_schedule_pins_expert_to_personal_tenancy():
    scheduler = Scheduler(register_system_tasks=False)
    job = _mock_job({})
    expert_store = MagicMock()
    expert_store.resolve_private_expert_tenancy = AsyncMock(
        return_value=("personal-org", "personal-team")
    )
    call_count = 0

    def fake_run_async(coro, *args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return asyncio.run(coro)
        coro.close()
        return None

    with (
        patch(f"{_SCHEDULER_PATH}.experts_db", return_value=expert_store),
        patch(f"{_SCHEDULER_PATH}.run_async", side_effect=fake_run_async),
        patch.object(scheduler, "_persist_schedule", return_value=job) as persist,
    ):
        info = scheduler.add_graph_execution_schedule(
            user_id="owner-1",
            graph_id="graph-1",
            graph_version=1,
            cron="0 9 * * *",
            input_data={},
            input_credentials={},
            user_timezone="UTC",
            organization_id=None,
            team_id=None,
            expert_id="expert-1",
        )

    expert_store.resolve_private_expert_tenancy.assert_awaited_once_with(
        "owner-1", "expert-1"
    )
    job_args = persist.call_args.kwargs["job_args"]
    assert job_args.organization_id == "personal-org"
    assert job_args.team_id == "personal-team"
    assert job_args.expert_id == "expert-1"
    assert info.organization_id == "personal-org"
    assert info.team_id == "personal-team"


def test_add_graph_schedule_rejects_invalid_expert_before_persisting():
    scheduler = Scheduler(register_system_tasks=False)
    expert_store = MagicMock()
    expert_store.resolve_private_expert_tenancy = AsyncMock(
        side_effect=ValueError("not found")
    )

    def reject_run_async(coro, *args, **kwargs):
        return asyncio.run(coro)

    with (
        patch(f"{_SCHEDULER_PATH}.experts_db", return_value=expert_store),
        patch(f"{_SCHEDULER_PATH}.run_async", side_effect=reject_run_async),
        patch.object(scheduler, "_persist_schedule") as persist,
        pytest.raises(ValueError, match="not found"),
    ):
        scheduler.add_graph_execution_schedule(
            user_id="attacker",
            graph_id="graph-1",
            graph_version=1,
            cron="0 9 * * *",
            input_data={},
            input_credentials={},
            user_timezone="UTC",
            organization_id="victim-org",
            team_id="victim-team",
            expert_id="victim-expert",
        )

    persist.assert_not_called()


def test_add_graph_schedule_keeps_autopilot_tenancy():
    scheduler = Scheduler(register_system_tasks=False)
    job = _mock_job({})
    expert_store = MagicMock()
    expert_store.resolve_private_expert_tenancy = AsyncMock()

    def fake_run_async(coro, *args, **kwargs):
        coro.close()
        return None

    with (
        patch(f"{_SCHEDULER_PATH}.experts_db", return_value=expert_store),
        patch(f"{_SCHEDULER_PATH}.run_async", side_effect=fake_run_async),
        patch.object(scheduler, "_persist_schedule", return_value=job) as persist,
    ):
        scheduler.add_graph_execution_schedule(
            user_id="owner-1",
            graph_id="graph-1",
            graph_version=1,
            cron="0 9 * * *",
            input_data={},
            input_credentials={},
            user_timezone="UTC",
            organization_id="shared-org",
            team_id="shared-team",
        )

    expert_store.resolve_private_expert_tenancy.assert_not_awaited()
    job_args = persist.call_args.kwargs["job_args"]
    assert job_args.organization_id == "shared-org"
    assert job_args.team_id == "shared-team"
    assert job_args.expert_id is None


# ---------------------------------------------------------------------------
# System-job registration — the Stripe tier reconciliation sweep
# ---------------------------------------------------------------------------


class _StartupRun(NamedTuple):
    add_job_calls: list
    embedding_backfill: MagicMock
    backfill_calls_at_readiness: int
    scheduler_calls: list


def _registered_jobs(
    monkeypatch,
    interval_hours: int,
    startup_embedding_backfill: bool = True,
    on_start: Callable[[], object] | None = None,
    existing_idle_job=None,
) -> _StartupRun:
    """Drive ``Scheduler.run_service`` with every heavy dependency stubbed and
    a mock APScheduler, recording what it registered and what it ran before
    handing over to ``AppService.run_service``. *on_start* runs as the mock
    APScheduler starts, as a job due then would."""
    monkeypatch.setattr(
        f"{_SCHEDULER_PATH}.config.stripe_tier_reconcile_interval_hours",
        interval_hours,
    )
    monkeypatch.setattr(
        f"{_SCHEDULER_PATH}.config.scheduler_startup_embedding_backfill",
        startup_embedding_backfill,
    )
    mock_scheduler = MagicMock()
    mock_scheduler.start.side_effect = on_start

    mock_scheduler.get_job.side_effect = lambda job_id, **_: (
        existing_idle_job
        if mock_scheduler.start.called and job_id == "refresh_near_expiry_credentials"
        else None
    )
    embedding_backfill = MagicMock(return_value=None)
    at_readiness = []
    with (
        patch(
            f"{_SCHEDULER_PATH}.StopSafeBackgroundScheduler",
            return_value=mock_scheduler,
        ),
        patch(f"{_SCHEDULER_PATH}.load_dotenv"),
        patch(f"{_SCHEDULER_PATH}.asyncio.new_event_loop", return_value=MagicMock()),
        patch(f"{_SCHEDULER_PATH}.threading.Thread", return_value=MagicMock()),
        patch(f"{_SCHEDULER_PATH}.create_engine", return_value=MagicMock()),
        patch(
            f"{_SCHEDULER_PATH}.ResilientSQLAlchemyJobStore",
            return_value=MagicMock(get_parked_job_ids=MagicMock(return_value=[])),
        ),
        patch(f"{_SCHEDULER_PATH}.MemoryJobStore", return_value=MagicMock()),
        patch(
            f"{_SCHEDULER_PATH}._extract_schema_from_url",
            return_value=("public", "sqlite://"),
        ),
        patch(f"{_SCHEDULER_PATH}.ensure_embeddings_coverage", embedding_backfill),
        # super().run_service() blocks forever keeping the service alive; no-op it.
        patch(
            "backend.util.service.AppService.run_service",
            side_effect=lambda: at_readiness.append(embedding_backfill.call_count),
        ),
    ):
        Scheduler(register_system_tasks=True).run_service()
    return _StartupRun(
        mock_scheduler.add_job.call_args_list,
        embedding_backfill,
        at_readiness[0],
        mock_scheduler.mock_calls,
    )


def test_reconcile_stripe_tiers_job_registered_with_interval_and_single_instance(
    monkeypatch,
):
    """The sweep must be registered as an interval job keyed off the configured
    interval setting and capped to a single concurrent instance."""
    calls = _registered_jobs(monkeypatch, interval_hours=6).add_job_calls

    matches = [c for c in calls if c.args and c.args[0] is reconcile_stripe_tiers]
    assert len(matches) == 1
    call = matches[0]
    assert call.kwargs["id"] == "reconcile_stripe_tiers"
    assert call.kwargs["trigger"] == "interval"
    assert call.kwargs["max_instances"] == 1
    # 6 hours -> 6 * 3600 seconds, driven by the config setting.
    assert call.kwargs["seconds"] == 6 * 3600


def test_paid_top_up_job_registered_on_its_interval_setting_and_single_instance(
    monkeypatch,
):
    """The job that finishes paid top-ups left inactive runs every
    ``stripe_top_up_reconcile_interval_minutes``, one run at a time."""
    monkeypatch.setattr(
        f"{_SCHEDULER_PATH}.config.stripe_top_up_reconcile_interval_minutes", 7
    )
    calls = _registered_jobs(monkeypatch, interval_hours=6).add_job_calls

    [call] = [c for c in calls if c.args and c.args[0] is reconcile_paid_top_ups]
    assert call.kwargs["id"] == "reconcile_paid_top_ups"
    assert call.kwargs["trigger"] == "interval"
    assert call.kwargs["max_instances"] == 1
    assert call.kwargs["minutes"] == 7


def test_trial_last_call_pass_registered_hourly_and_single_instance(monkeypatch):
    """The last-call notice window is seven hours wide, so an hourly pass
    reaches every canceled trial inside it at least once."""
    calls = _registered_jobs(monkeypatch, interval_hours=6).add_job_calls

    [call] = [c for c in calls if c.args and c.args[0] is send_trial_last_calls]
    assert call.kwargs["id"] == "send_trial_last_calls"
    assert call.kwargs["max_instances"] == 1
    assert call.kwargs["jobstore"] == scheduler_module.Jobstores.EXECUTION.value
    assert isinstance(call.args[1], CronTrigger)
    hourly = CronTrigger.from_crontab("15 * * * *")
    assert [str(f) for f in call.args[1].fields] == [str(f) for f in hourly.fields]


def test_memory_cron_reconcile_registered_after_start_on_its_interval(
    monkeypatch,
):
    """The level-triggered backstop of the memory registry runs every
    ``RECONCILE_INTERVAL_MINUTES``, one at a time per scheduler, a missed run
    coalesced. Each process gets an immediate pass in its own memory store."""
    calls = _registered_jobs(monkeypatch, interval_hours=6).scheduler_calls

    names = [name for name, _, _ in calls]
    [at] = [
        i
        for i, (name, args, _) in enumerate(calls)
        if name == "add_job" and args and args[0] is reconcile_memory_scope_crons
    ]
    _, args, kwargs = calls[at]
    assert names.index("start") < at
    assert str(args[1]) == str(IntervalTrigger(minutes=RECONCILE_INTERVAL_MINUTES))
    assert RECONCILE_INTERVAL_MINUTES == 30
    assert kwargs["id"] == "reconcile_memory_scope_crons"
    assert kwargs["max_instances"] == 1
    assert kwargs["coalesce"] is True
    assert kwargs["jobstore"] == scheduler_module.Jobstores.MEMORY_CRON_RECONCILE.value
    assert kwargs["next_run_time"] <= datetime.now(timezone.utc)


def test_recording_purge_registered_after_start_on_its_interval(monkeypatch):
    """The brain-dump recording sweep keeps "deleted within 48 hours". It is
    registered once the scheduler has started, so an unchanged job keeps its
    next run; a start that stopped calling ``_register_recording_purge``
    would leave no sweep at all."""
    calls = _registered_jobs(monkeypatch, interval_hours=6).scheduler_calls

    names = [name for name, _, _ in calls]
    [at] = [
        i
        for i, (name, args, _) in enumerate(calls)
        if name == "add_job"
        and args
        and args[0] is scheduler_module.purge_expired_recordings_job
    ]
    _, args, kwargs = calls[at]
    assert names.index("start") < at
    assert kwargs["id"] == scheduler_module.RECORDING_PURGE_JOB_ID
    assert args[1].interval == RECORDING_PURGE_INTERVAL
    assert kwargs["max_instances"] == 1
    assert kwargs["jobstore"] == scheduler_module.Jobstores.EXECUTION.value


def test_a_system_job_due_at_start_reaches_the_scheduler(monkeypatch):
    """An immediately due system job reaches the service only through
    ``_scheduler_instance``, so that is published before ``start``; published
    after it, the pass was skipped as "scheduler not running" and the crons
    waited a whole interval more."""
    monkeypatch.setattr(f"{_SCHEDULER_PATH}._scheduler_instance", None)
    reconciled = MagicMock()
    monkeypatch.setattr(Scheduler, "_reconcile_memory_crons", reconciled)

    _registered_jobs(
        monkeypatch, interval_hours=6, on_start=reconcile_memory_scope_crons
    )

    reconciled.assert_called_once_with()


@pytest.mark.parametrize("offset_days", [-2, 1, None])
def test_idle_credentials_startup_preserves_existing_daily_job(
    monkeypatch, offset_days
):
    existing = MagicMock(
        trigger=CronTrigger(hour=3, minute=0, timezone=timezone.utc),
        next_run_time=(
            datetime.now(timezone.utc) + timedelta(days=offset_days)
            if offset_days is not None
            else None
        ),
    )
    calls = _registered_jobs(
        monkeypatch, interval_hours=6, existing_idle_job=existing
    ).add_job_calls

    assert not [
        call
        for call in calls
        if call.args and call.args[0] is refresh_near_expiry_credentials
    ]


def test_idle_credentials_job_is_registered_daily(monkeypatch):
    calls = _registered_jobs(monkeypatch, interval_hours=6).add_job_calls

    matches = [
        call
        for call in calls
        if call.args and call.args[0] is refresh_near_expiry_credentials
    ]

    assert len(matches) == 1
    call = matches[0]
    assert call.kwargs["id"] == "refresh_near_expiry_credentials"
    assert str(call.kwargs["trigger"]) == str(
        CronTrigger(hour=3, minute=0, timezone=timezone.utc)
    )
    assert call.kwargs["replace_existing"] is True
    assert call.kwargs["max_instances"] == 1
    assert call.kwargs["jobstore"] == "execution"


def test_the_credentials_sweep_covers_peoples_and_teams_sign_ins(monkeypatch):
    manager = MagicMock(
        refresh_idle_credentials=AsyncMock(),
        refresh_idle_shared_credentials=AsyncMock(),
    )
    monkeypatch.setattr(
        scheduler_module, "IntegrationCredentialsManager", lambda: manager
    )
    monkeypatch.setattr(
        scheduler_module, "run_async", lambda coro, timeout=None: coro.close()
    )

    refresh_near_expiry_credentials()

    manager.refresh_idle_credentials.assert_called_once_with()
    manager.refresh_idle_shared_credentials.assert_called_once_with()


def test_a_failed_peoples_sweep_still_runs_the_teams_one(monkeypatch):
    manager = MagicMock(
        refresh_idle_credentials=AsyncMock(),
        refresh_idle_shared_credentials=AsyncMock(),
    )
    swept: list[str] = []

    def run_async(coro, timeout=None):
        coro.close()
        swept.append("people" if not swept else "teams")
        if swept == ["people"]:
            raise RuntimeError("could not list the candidates")

    monkeypatch.setattr(
        scheduler_module, "IntegrationCredentialsManager", lambda: manager
    )
    monkeypatch.setattr(scheduler_module, "run_async", run_async)

    refresh_near_expiry_credentials()

    assert swept == ["people", "teams"]
    manager.refresh_idle_shared_credentials.assert_called_once_with()


@pytest.mark.parametrize(
    "job_function",
    [refresh_near_expiry_credentials, scheduler_module.deliver_background_subtasks],
)
def test_sweep_job_stays_active_until_the_coroutine_finishes(monkeypatch, job_function):
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    started, release, completed = (threading.Event() for _ in range(3))
    run_async = scheduler_module.run_async

    async def sweep():
        started.set()
        await asyncio.to_thread(release.wait)
        completed.set()

    def short_timeout(coro, timeout=0.01):
        return run_async(coro, timeout=None if timeout is None else 0.01)

    monkeypatch.setattr(scheduler_module, "_event_loop", loop)
    monkeypatch.setattr(scheduler_module, "run_async", short_timeout)
    monkeypatch.setattr(scheduler_module, "reconcile_background_subtasks", sweep)
    monkeypatch.setattr(
        scheduler_module,
        "IntegrationCredentialsManager",
        lambda: MagicMock(
            refresh_idle_credentials=sweep, refresh_idle_shared_credentials=sweep
        ),
    )
    thread.start()
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            job = pool.submit(job_function)
            try:
                assert started.wait(timeout=2)
                assert not completed.wait(timeout=0.1)
                assert not job.done()
            finally:
                release.set()
                assert completed.wait(timeout=2)
            job.result(timeout=2)
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=2)
        loop.close()


def test_reconcile_stripe_tiers_interval_follows_config_setting(monkeypatch):
    """Changing the configured interval changes the registered ``seconds``."""
    calls = _registered_jobs(monkeypatch, interval_hours=12).add_job_calls
    match = next(c for c in calls if c.args and c.args[0] is reconcile_stripe_tiers)
    assert match.kwargs["seconds"] == 12 * 3600


def test_dream_pass_reaper_and_retention_are_registered_at_start(monkeypatch):
    ids = [c.kwargs["id"] for c in _registered_jobs(monkeypatch, 6).add_job_calls]

    assert ids.count("dream_pass_reaper") == 1
    assert ids.count("dream_pass_retention") == 1


def test_dream_pass_retention_defaults_to_ninety_days():
    assert Config.model_fields["dream_pass_retention_days"].default == 90


@pytest.mark.parametrize("enabled", [False, True])
def test_orphan_sweep_registered_only_when_switched_on(monkeypatch, enabled):
    monkeypatch.setattr(
        f"{_SCHEDULER_PATH}.config.auth_identity_orphan_sweep_enabled", enabled
    )
    calls = _registered_jobs(monkeypatch, interval_hours=6).add_job_calls

    ids = [c.kwargs.get("id") for c in calls]
    assert ids.count("report_orphaned_auth_identities") == int(enabled)


@pytest.mark.parametrize(
    "report, payment", [(True, True), (True, False), (False, True)]
)
def test_no_plan_activity_report_registered_only_where_it_can_list_anyone(
    monkeypatch, set_platform_payment, report, payment
):
    monkeypatch.setattr(
        "backend.data.api_activity.config.no_plan_activity_report_enabled", report
    )
    set_platform_payment(payment)
    calls = _registered_jobs(monkeypatch, interval_hours=6).add_job_calls

    ids = [c.kwargs.get("id") for c in calls]
    assert ids.count("report_no_plan_api_activity") == int(report and payment)


def test_no_plan_activity_report_fires_daily_at_a_fixed_utc_time(
    monkeypatch, set_platform_payment
):
    """A cron, so the report runs just after the UTC day it covers ends."""
    set_platform_payment(True)
    calls = _registered_jobs(monkeypatch, interval_hours=6).add_job_calls
    (job,) = [c for c in calls if c.kwargs.get("id") == "report_no_plan_api_activity"]
    trigger = job.args[1]

    restart = datetime(2026, 10, 28, 13, 0, tzinfo=timezone.utc)
    assert isinstance(trigger, CronTrigger)
    assert trigger.get_next_fire_time(None, restart) == datetime(
        2026, 10, 29, 0, 5, tzinfo=timezone.utc
    )


@pytest.mark.parametrize("enabled", [False, True])
def test_stalled_erasure_check_runs_whether_the_erasure_job_is_on_or_not(
    monkeypatch, enabled
):
    """The erase-account CLI claims requests too, so a stalled erasure is
    checked for even while the hourly job is off."""
    monkeypatch.setattr(
        f"{_SCHEDULER_PATH}.config.account_erasure_sweep_enabled", enabled
    )
    calls = _registered_jobs(monkeypatch, interval_hours=6).add_job_calls

    match = [
        c for c in calls if c.kwargs.get("id") == "report_stalled_account_erasures"
    ]
    assert len(match) == 1
    assert (
        match[0].kwargs["seconds"] == Config().account_erasure_stall_check_interval_secs
    )


@pytest.mark.parametrize(
    "mode, sentry_environment, registered",
    [("off", "", 0), ("dry_run", "", 1), ("on", "", 1), ("on", "pr-1234", 0)],
)
def test_session_file_sweep_is_daily_and_never_in_a_preview(
    monkeypatch, mode, sentry_environment, registered
):
    """An interval, whose stored next run a restart keeps."""
    for name, value in {
        "copilot_session_file_sweep": mode,
        "sentry_environment": sentry_environment,
        "platform_base_url": "",
        "frontend_base_url": "",
        "private_user_data_bucket": "private-bucket",
    }.items():
        monkeypatch.setattr(f"{_SCHEDULER_PATH}.config.{name}", value)
    calls = _registered_jobs(monkeypatch, interval_hours=6).add_job_calls

    jobs = [c for c in calls if c.kwargs.get("id") == "sweep_copilot_session_files"]
    assert len(jobs) == registered
    assert all(
        (j.kwargs["trigger"], j.kwargs["hours"]) == ("interval", 24) for j in jobs
    )


def test_startup_embedding_backfill_defaults_on():
    assert Config.model_fields["scheduler_startup_embedding_backfill"].default is True


def test_startup_embedding_backfill_can_be_disabled(monkeypatch):
    before = datetime.now(timezone.utc)
    run = _registered_jobs(
        monkeypatch, interval_hours=6, startup_embedding_backfill=False
    )

    run.embedding_backfill.assert_not_called()
    job = next(
        c for c in run.add_job_calls if c.kwargs["id"] == "ensure_embeddings_coverage"
    )
    assert job.kwargs["trigger"] == "interval"
    assert job.kwargs["hours"] == 6
    assert before + timedelta(hours=6) <= job.kwargs["next_run_time"]


def test_startup_embedding_backfill_runs_in_the_existing_background_job(monkeypatch):
    before = datetime.now(timezone.utc)
    run = _registered_jobs(monkeypatch, interval_hours=6)

    run.embedding_backfill.assert_not_called()
    jobs = [
        c for c in run.add_job_calls if c.kwargs["id"] == "ensure_embeddings_coverage"
    ]
    assert len(jobs) == 1
    job = jobs[0]
    assert before <= job.kwargs["next_run_time"] <= datetime.now(timezone.utc)
    assert job.kwargs["trigger"] == "interval"
    assert job.kwargs["hours"] == 6
    assert job.kwargs["max_instances"] == 1
    assert job.kwargs["misfire_grace_time"] is None
    assert job.kwargs["coalesce"] is True
    job.args[0]()
    run.embedding_backfill.assert_called_once_with()


def test_embedding_backfill_does_not_delay_rpc_readiness(monkeypatch):
    """``AppService.run_service`` starts the event loop uvicorn is scheduled
    onto, so anything run before it keeps the RPC port closed. The backfill
    takes minutes on a fresh stack; it must not sit on that path."""
    run = _registered_jobs(monkeypatch, interval_hours=6)

    assert run.backfill_calls_at_readiness == 0


def test_embedding_backfill_is_registered_to_run_immediately(monkeypatch):
    """Dropping the startup call must not delay coverage: the six-hourly job
    is due now, and cannot be skipped as a misfire however late it starts."""
    before = datetime.now(timezone.utc)
    run = _registered_jobs(monkeypatch, interval_hours=6)

    jobs = [
        c for c in run.add_job_calls if c.kwargs["id"] == "ensure_embeddings_coverage"
    ]
    assert len(jobs) == 1
    job = jobs[0]
    assert job.args[0] is run.embedding_backfill
    assert before <= job.kwargs["next_run_time"] <= datetime.now(timezone.utc)
    assert job.kwargs["trigger"] == "interval"
    assert job.kwargs["hours"] == 6
    assert job.kwargs["max_instances"] == 1
    assert job.kwargs["misfire_grace_time"] is None
    assert job.kwargs["coalesce"] is True


class TestScheduleOrgVisibility:
    """Org/team visibility filtering in get_execution_schedules."""

    def _scheduler_with_jobs(self, infos):
        from unittest.mock import MagicMock

        from backend.executor.scheduler import Scheduler

        sched = Scheduler.__new__(Scheduler)
        jobs = []
        for info in infos:
            job = MagicMock()
            job.next_run_time = datetime(2026, 5, 22, 10, 0, tzinfo=timezone.utc)
            jobs.append((job, info))

        def fake_job_to_info(job):
            for j, i in jobs:
                if j is job:
                    return i
            return None

        return sched, [j for j, _ in jobs], fake_job_to_info

    def _graph_info(
        self,
        *,
        user_id,
        organization_id="",
        team_id=None,
        expert_id=None,
        sid="s1",
    ):
        return GraphExecutionJobInfo(
            id=sid,
            name="n",
            next_run_time="2026-05-22T10:00:00+00:00",
            schedule_id=sid,
            user_id=user_id,
            graph_id="g1",
            graph_version=1,
            cron="* * * * *",
            input_data={},
            input_credentials={},
            organization_id=organization_id,
            team_id=team_id,
            expert_id=expert_id,
        )

    def _copilot_info(
        self,
        *,
        user_id,
        organization_id=None,
        team_id=None,
        sid="c1",
    ):
        return CopilotTurnJobInfo(
            id=sid,
            name="follow-up",
            next_run_time="2026-05-22T10:00:00+00:00",
            schedule_id=sid,
            user_id=user_id,
            session_id="session-1",
            message="check status",
            cron="* * * * *",
            organization_id=organization_id,
            team_id=team_id,
        )

    def _run(self, infos, **kwargs):
        from unittest.mock import patch

        sched, jobs, fake_job_to_info = self._scheduler_with_jobs(infos)
        with (
            patch.object(Scheduler, "_get_jobs_cached", lambda self: jobs),
            # None of these fixture jobs are paused, so the active-only path
            # (what get_execution_schedules actually calls unless
            # include_paused=True) can return the same list.
            patch.object(Scheduler, "_get_active_jobs_cached", lambda self: jobs),
            patch(
                "backend.executor.scheduler._job_to_info",
                side_effect=fake_job_to_info,
            ),
        ):
            return sched.get_execution_schedules(**kwargs)

    def test_own_schedules_always_visible_in_org_mode(self):
        infos = [self._graph_info(user_id="me", organization_id="", sid="mine")]
        result = self._run(infos, user_id="me", organization_id="org-1", team_ids=[])
        assert [r.schedule_id for r in result] == ["mine"]

    def test_org_home_schedule_visible_to_member(self):
        infos = [
            self._graph_info(
                user_id="teammate", organization_id="org-1", sid="org-home"
            )
        ]
        result = self._run(infos, user_id="me", organization_id="org-1", team_ids=[])
        assert [r.schedule_id for r in result] == ["org-home"]

    def test_team_schedule_only_visible_to_team_members(self):
        infos = [
            self._graph_info(
                user_id="teammate",
                organization_id="org-1",
                team_id="team-x",
                sid="team-x-job",
            )
        ]
        visible = self._run(
            infos, user_id="me", organization_id="org-1", team_ids=["team-x"]
        )
        hidden = self._run(
            infos, user_id="me", organization_id="org-1", team_ids=["team-y"]
        )
        assert [r.schedule_id for r in visible] == ["team-x-job"]
        assert hidden == []

    def test_copilot_followups_are_owner_only_inside_shared_team(self):
        infos = [
            self._copilot_info(
                user_id="teammate",
                organization_id="org-1",
                team_id="team-x",
                sid="private-followup",
            )
        ]

        result = self._run(
            infos,
            user_id="me",
            organization_id="org-1",
            team_ids=["team-x"],
        )

        assert result == []

    def test_other_org_schedule_hidden(self):
        infos = [
            self._graph_info(
                user_id="stranger", organization_id="org-OTHER", sid="foreign"
            )
        ]
        result = self._run(infos, user_id="me", organization_id="org-1", team_ids=[])
        assert result == []

    def test_expert_schedule_hidden_from_shared_team_members(self):
        infos = [
            self._graph_info(
                user_id="expert-owner",
                organization_id="shared-org",
                team_id="shared-team",
                expert_id="expert-1",
                sid="legacy-shared-expert-job",
            )
        ]
        result = self._run(
            infos,
            user_id="shared-team-member",
            organization_id="shared-org",
            team_ids=["shared-team"],
        )
        assert result == []

    def test_global_no_filter_includes_expert_schedules(self):
        infos = [
            self._graph_info(
                user_id="expert-owner",
                organization_id="personal-org",
                expert_id="expert-1",
                sid="expert-job",
            )
        ]

        result = self._run(infos)

        assert [r.schedule_id for r in result] == ["expert-job"]

    def test_no_org_mode_is_strict_ownership(self):
        infos = [
            self._graph_info(user_id="me", sid="mine"),
            self._graph_info(user_id="other", organization_id="org-1", sid="theirs"),
        ]
        result = self._run(infos, user_id="me")
        assert [r.schedule_id for r in result] == ["mine"]


# ---------------------------------------------------------------------------
# add_morning_briefing_schedule / execute_morning_briefing
# ---------------------------------------------------------------------------


class TestMorningBriefingSchedule:
    """Registration kwargs and the job body's failure containment."""

    def _register(self, existing=None, **kwargs) -> MagicMock:
        sched = Scheduler.__new__(Scheduler)
        sched.scheduler = MagicMock()
        sched.scheduler.get_job.return_value = existing
        sched.scheduler.add_job.return_value = MagicMock(
            id="morning_briefing_user-1", next_run_time=None
        )
        Scheduler.add_morning_briefing_schedule(sched, **kwargs)
        return sched.scheduler.add_job

    @pytest.mark.parametrize("requested_timezone", ["America/Chicago", "UTC"])
    def test_learning_reregistration_preserves_an_overdue_job_unless_timezone_changes(
        self, requested_timezone
    ):
        sched = Scheduler.__new__(Scheduler)
        sched.scheduler = MagicMock()
        overdue = datetime(2026, 8, 7, 8, tzinfo=timezone.utc)
        existing = MagicMock(
            id="skill_learning_nightly_user-1",
            next_run_time=overdue,
            trigger=CronTrigger.from_crontab("0 3 * * *", timezone="America/Chicago"),
        )
        sched.scheduler.get_job.return_value = existing

        def enabled(coro):
            coro.close()
            return True

        with patch(f"{_SCHEDULER_PATH}.run_async", side_effect=enabled):
            result = Scheduler.add_skill_learning_schedule(
                sched, user_id="user-1", user_timezone=requested_timezone
            )
        if requested_timezone == "America/Chicago":
            sched.scheduler.add_job.assert_not_called()
            assert result["next_run_time"] == overdue.isoformat()
        else:
            sched.scheduler.add_job.assert_called_once()
            assert (
                str(sched.scheduler.add_job.call_args.kwargs["trigger"].timezone)
                == "UTC"
            )

    def test_registers_daily_9am_cron_in_the_users_timezone(self):
        add_job = self._register(user_id="user-1", user_timezone="America/New_York")

        add_job.assert_called_once()
        call_kwargs = add_job.call_args.kwargs
        assert call_kwargs["id"] == "morning_briefing_user-1"
        assert call_kwargs["kwargs"] == {"user_id": "user-1"}
        assert call_kwargs["replace_existing"] is True
        assert call_kwargs["max_instances"] == 1

        trigger = call_kwargs["trigger"]
        assert str(trigger.timezone) == "America/New_York"
        # CronTrigger stringifies its fields; pin the 09:00 daily contract.
        # The minute is spread per user, so only the hour is fixed.
        assert "hour='9'" in str(trigger)

    def test_empty_timezone_falls_back_to_utc(self):
        add_job = self._register(user_id="user-1", user_timezone="")

        assert str(add_job.call_args.kwargs["trigger"].timezone) == "UTC"

    def test_reregistering_the_same_timezone_leaves_the_job_alone(self):
        """APScheduler recomputes next_run_time on the replace path, so
        re-adding an unchanged job would push an already-overdue 09:00 fire to
        tomorrow and silently lose that day's briefing."""
        existing = MagicMock(
            id="morning_briefing_user-1",
            next_run_time=datetime(2026, 8, 7, 13, 0, tzinfo=timezone.utc),
            trigger=CronTrigger.from_crontab("7 9 * * *", timezone="America/New_York"),
        )

        add_job = self._register(
            existing=existing, user_id="user-1", user_timezone="America/New_York"
        )

        add_job.assert_not_called()

    def test_a_changed_timezone_still_rewrites_the_job(self):
        existing = MagicMock(
            id="morning_briefing_user-1",
            next_run_time=None,
            trigger=CronTrigger.from_crontab("7 9 * * *", timezone="America/New_York"),
        )

        add_job = self._register(
            existing=existing, user_id="user-1", user_timezone="Europe/Madrid"
        )

        add_job.assert_called_once()
        assert str(add_job.call_args.kwargs["trigger"].timezone) == "Europe/Madrid"

    def test_the_fire_minute_is_stable_per_user_and_spread_across_users(self):
        """A fixed "0 9 * * *" fires every user in a timezone at once; the
        minute must vary by user but never move between restarts."""
        from backend.executor.scheduler import _morning_briefing_crontab

        assert _morning_briefing_crontab("user-1") == _morning_briefing_crontab(
            "user-1"
        )
        minutes = {
            _morning_briefing_crontab(f"user-{i}").split(" ")[0] for i in range(50)
        }
        assert len(minutes) > 10
        assert all(0 <= int(m) < 60 for m in minutes)

    def test_job_body_swallows_and_logs_generation_failures(self, caplog):
        """The cron body exists to keep one user's failure off the scheduler."""
        from backend.executor.scheduler import execute_morning_briefing

        with (
            # MagicMock, not AsyncMock: run_async is stubbed out, so an
            # unawaited coroutine here would only raise a RuntimeWarning.
            patch(
                "backend.copilot.briefing.generate.generate_and_deliver_briefing",
                new=MagicMock(),
            ),
            patch(
                f"{_SCHEDULER_PATH}.run_async",
                side_effect=RuntimeError("briefing boom"),
            ),
            caplog.at_level(logging.ERROR),
        ):
            execute_morning_briefing("user-1")  # must not raise

        assert any(
            r.levelno == logging.ERROR and "Morning briefing failed" in r.getMessage()
            for r in caplog.records
        )

    def _remove(self, existing=None, user_id="user-1"):
        sched = Scheduler.__new__(Scheduler)
        sched.scheduler = MagicMock()
        sched.scheduler.get_job.return_value = existing
        sched._invalidate_jobs_cache = MagicMock()
        result = Scheduler.remove_morning_briefing_schedule(sched, user_id=user_id)
        return sched, result

    def test_removing_deletes_the_job_and_invalidates_the_read_cache(self):
        job = MagicMock(id="morning_briefing_user-1")

        sched, result = self._remove(existing=job)

        job.remove.assert_called_once()
        sched._invalidate_jobs_cache.assert_called_once()
        assert result == {
            "id": "morning_briefing_user-1",
            "user_id": "user-1",
            "removed": True,
        }

    def test_removing_a_job_that_is_already_gone_is_a_no_op(self):
        """The job body retries on every fire, so a second pass must not
        raise once the first one removed the schedule."""
        sched, result = self._remove(existing=None)

        sched._invalidate_jobs_cache.assert_not_called()
        assert result["removed"] is False

    @pytest.mark.parametrize(
        "result",
        [
            {"status": "skipped", "reason": "nothing_to_say"},
            {"status": "skipped", "reason": "already_delivered"},
            {"status": "skipped", "reason": "banned"},
            {"status": "delivered", "briefing_id": "b-1", "session_id": "s-1"},
        ],
    )
    def test_job_body_keeps_the_schedule_after_generation(self, result):
        from backend.executor.scheduler import execute_morning_briefing

        with (
            patch(
                "backend.copilot.briefing.generate.generate_and_deliver_briefing",
                new=MagicMock(),
            ),
            patch(f"{_SCHEDULER_PATH}.run_async", return_value=result) as run,
        ):
            execute_morning_briefing("user-1")

        run.assert_called_once()


def test_graph_schedule_listing_can_include_paused_jobs():
    fixtures = TestScheduleOrgVisibility()
    info = fixtures._graph_info(user_id="owner")
    sched, jobs, decode = fixtures._scheduler_with_jobs([info])
    jobs[0].next_run_time = None
    # Two caches, not one: the default path reads the SQL-filtered
    # _get_active_jobs_cached and only include_paused reads the unfiltered
    # _get_jobs_cached. Patching one leaves the other on the real jobstore,
    # which this Scheduler.__new__ instance does not have.
    active = [j for j in jobs if j.next_run_time is not None]
    with (
        patch.object(Scheduler, "_get_jobs_cached", return_value=jobs),
        patch.object(Scheduler, "_get_active_jobs_cached", return_value=active),
        patch("backend.executor.scheduler._job_to_info", side_effect=decode),
    ):
        assert sched.get_graph_execution_schedules(user_id="owner") == []
        assert sched.get_graph_execution_schedules(
            user_id="owner", include_paused=True
        ) == [info]
        assert (
            sched.get_graph_execution_schedules(user_id="other", include_paused=True)
            == []
        )


class TestRoutineTurnPermissions:
    """What a routine's unattended turn is allowed to do.

    This is the single decision the whole safety story rests on, and it is
    made here rather than in the session, so it is worth pinning directly
    instead of only through the set that feeds it.
    """

    @staticmethod
    def _routine(**overrides) -> ExpertRoutine:
        return ExpertRoutine(
            **{
                "id": "routine-1",
                "title": "Sweep the queue",
                "prompt": "Read the queue.",
                "crons": ["0 9 * * 1-5"],
                "source": "TEMPLATE",
                "grants_credentials": False,
                **overrides,
            }
        )

    def _denied(self, routine: ExpertRoutine | None) -> set[str]:
        return set(_routine_turn_permissions(routine).tools)

    def test_a_template_routine_reaches_nothing_outside_the_platform(self):
        denied = self._denied(self._routine())

        assert "run_agent" in denied
        assert "post_to_chat_platform" in denied
        assert CAPABILITY_GATE_NAMES <= denied

    def test_granting_a_template_routine_is_the_owners_call_and_it_counts(self):
        """The grant is the whole rule at fire time. A template the owner
        looked at and bound to their queue must actually reach it, or the
        question they were asked meant nothing."""
        denied = self._denied(self._routine(grants_credentials=True))

        assert "run_agent" not in denied
        assert not CAPABILITY_GATE_NAMES & denied

    def test_a_routine_the_owner_dictated_is_not_muted_like_a_template(self):
        """``create_routine`` grants an OWNER row by default, which is what
        settles the complaint this came from: the same words typed into the
        same chat already run with these, so muting somebody's own morning
        briefing protected nobody. Fire time reads only the grant — provenance
        is what decided the grant's starting value."""
        denied = self._denied(self._routine(source="OWNER", grants_credentials=True))

        assert "run_agent" not in denied
        assert not CAPABILITY_GATE_NAMES & denied

    def test_an_owner_who_asked_for_hands_off_still_gets_hands_off(self):
        denied = self._denied(self._routine(source="OWNER", grants_credentials=False))

        assert "run_agent" in denied

    @pytest.mark.parametrize(
        "routine",
        [
            None,
            _routine.__func__(),
            _routine.__func__(source="OWNER", grants_credentials=True),
        ],
    )
    def test_no_routine_turn_may_schedule_another(self, routine):
        """An unattended turn reads pages nobody is watching it read. Without
        this, one injected page buys standing access to the account forever —
        a routine that can write a routine can grant itself the credentials
        its own prompt was denied."""
        denied = set(_routine_turn_permissions(routine).tools)

        assert ROUTINE_SELF_ESCALATION_TOOLS <= denied

    def test_a_routine_that_could_not_be_loaded_is_trusted_least(self):
        """The row is gone or the lookup failed; the turn still fires, and
        guessing that it was granted something is the wrong way to be wrong."""
        denied = self._denied(None)

        assert "run_agent" in denied
        assert CAPABILITY_GATE_NAMES <= denied

    def test_the_filter_is_always_a_denylist_never_an_empty_one(self):
        """``effective_allowed_tools`` reads an empty ``tools`` as "everything
        allowed", so a filter that narrowed to nothing would silently widen."""
        for routine in (None, self._routine(), self._routine(source="OWNER")):
            permissions = _routine_turn_permissions(routine)
            assert permissions.tools
            assert permissions.tools_exclude is True


@pytest.mark.asyncio
async def test_reschedule_after_cap_keeps_the_routine_behind_the_turn():
    """The retried job has to still be a routine's.

    Without ``routine_id`` the replacement resolves no routine, so
    ``_execute_copilot_turn`` passes ``permissions=None`` and the turn runs
    with whatever the session allows. An ungranted routine that merely lost a
    race to the concurrency cap would come back holding everything the mute
    exists to withhold — and it would never be marked as having fired.
    """
    args = _args(cap_retry_count=0, routine_id="routine-1")
    mock_client = AsyncMock()
    with patch(f"{_SCHEDULER_PATH}.get_scheduler_client", return_value=mock_client):
        await _reschedule_one_shot_after_cap(args)

    assert (
        mock_client.add_copilot_turn_schedule.call_args.kwargs["routine_id"]
        == "routine-1"
    )


_FILTERED = CopilotPermissions(
    tools=["web_fetch", "schedule_followup", "schedule_routine"],
    tools_exclude=False,
    blocks=["HTTP Request"],
    blocks_exclude=False,
)


@pytest.mark.asyncio
async def test_a_followup_fires_under_the_filter_of_the_turn_that_scheduled_it():
    """From the tool that sets it, through the job as its store keeps it, to
    the turn its fire starts."""
    service = Scheduler(register_system_tasks=False)
    job = MagicMock(id="job-1", next_run_time=None)
    job.name = "Check CI"
    client = MagicMock()
    client.add_copilot_turn_schedule = AsyncMock(
        side_effect=lambda **kwargs: service.add_copilot_turn_schedule(**kwargs)
    )
    client.get_execution_schedules = AsyncMock(return_value=[])
    users = MagicMock()
    users.get_user_by_id = AsyncMock(return_value=MagicMock(timezone="UTC"))
    session = make_session("user-1")
    set_execution_context("user-1", session, permissions=_FILTERED)
    try:
        with (
            patch.object(service, "_persist_schedule", return_value=job) as persist,
            patch(
                "backend.copilot.tools.schedule_followup.get_scheduler_client",
                return_value=client,
            ),
            patch(
                "backend.copilot.tools.schedule_followup.user_db", return_value=users
            ),
        ):
            created = await ScheduleFollowupTool()._execute(
                user_id="user-1",
                session=session,
                session_id=session.session_id,
                message="check CI",
                delay_seconds=600,
            )
    finally:
        set_execution_context(None, None)
    assert isinstance(created, ScheduleCreatedResponse)

    stored = persist.call_args.kwargs["job_args"].model_dump(mode="json")
    schedule_turn = AsyncMock()
    with (
        patch(f"{_SCHEDULER_PATH}.schedule_turn", schedule_turn),
        patch(f"{_SCHEDULER_PATH}.get_chat_session", AsyncMock(return_value=session)),
    ):
        await _execute_copilot_turn(**stored)

    assert schedule_turn.await_args is not None
    assert schedule_turn.await_args.kwargs["permissions"] == _FILTERED


@pytest.mark.asyncio
async def test_a_routine_fires_under_its_own_filter_and_the_one_it_was_set_under():
    args = _args(
        routine_id="routine-1", permissions=_FILTERED, organization_id="routine-org"
    )
    granted = ExpertRoutine(
        id="routine-1",
        title="Sweep",
        user_id="user-1",
        organization_id="routine-org",
        prompt="Read the queue.",
        crons=["0 9 * * 1"],
        enabled=True,
        grants_credentials=True,
    )
    db = MagicMock()
    db.get_routine = AsyncMock(return_value=granted)
    schedule_turn = AsyncMock()
    session = make_session("user-1").model_copy(
        update={"organization_id": "routine-org"}
    )

    with (
        patch(f"{_SCHEDULER_PATH}.experts_db", return_value=db),
        patch(f"{_SCHEDULER_PATH}.schedule_turn", schedule_turn),
        patch(f"{_SCHEDULER_PATH}.get_chat_session", AsyncMock(return_value=session)),
    ):
        await _execute_copilot_turn(**args.model_dump(mode="json"))

    assert schedule_turn.await_args is not None
    permissions = schedule_turn.await_args.kwargs["permissions"]
    allowed = permissions.effective_allowed_tools(ALL_TOOL_NAMES)
    assert "web_fetch" in allowed
    # Granted, the routine's own filter alone would leave this.
    assert "bash_exec" not in allowed
    assert not ROUTINE_SELF_ESCALATION_TOOLS & allowed
    assert permissions.is_block_allowed("id", "HTTP Request")
    assert not permissions.is_block_allowed("id", "Send Email")


@pytest.mark.asyncio
async def test_reschedule_after_cap_keeps_the_filter_it_was_set_under():
    args = _args(cap_retry_count=0, permissions=_FILTERED)
    mock_client = AsyncMock()
    with patch(f"{_SCHEDULER_PATH}.get_scheduler_client", return_value=mock_client):
        await _reschedule_one_shot_after_cap(args)

    kwargs = mock_client.add_copilot_turn_schedule.call_args.kwargs
    assert kwargs["permissions"] == _FILTERED


@pytest.mark.asyncio
async def test_a_switched_off_routine_does_not_fire_and_its_job_is_removed():
    """Deleting a routine's jobs is best effort, so "off" has to mean
    something at fire time too. Otherwise a job the scheduler refused to
    delete keeps running work its owner stopped, forever."""
    args = _args(routine_id="routine-1")
    off = ExpertRoutine(
        id="routine-1",
        title="Stopped",
        user_id="user-1",
        organization_id="routine-org",
        prompt="Read it.",
        crons=["0 9 * * 1"],
        enabled=False,
    )
    schedule_turn = AsyncMock()
    self_delete = AsyncMock()
    db = MagicMock()
    db.get_routine = AsyncMock(return_value=off)

    with (
        patch(f"{_SCHEDULER_PATH}.experts_db", return_value=db),
        patch(f"{_SCHEDULER_PATH}.schedule_turn", schedule_turn),
        patch(f"{_SCHEDULER_PATH}._self_delete_copilot_turn_schedule", self_delete),
    ):
        await _execute_copilot_turn(**args.model_dump())

    schedule_turn.assert_not_awaited()
    self_delete.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_job_whose_routine_was_deleted_does_not_fire_and_removes_itself():
    """A switch-off that could not delete a job leaves it off the row, so the
    routine's later delete misses it. Firing with no row would run the work
    the owner removed, so the job goes instead."""
    args = _args(routine_id="routine-1")
    schedule_turn = AsyncMock()
    unschedule = AsyncMock()
    db = MagicMock()
    db.get_routine = AsyncMock(return_value=None)

    with (
        patch(f"{_SCHEDULER_PATH}.experts_db", return_value=db),
        patch(f"{_SCHEDULER_PATH}.schedule_turn", schedule_turn),
        patch(f"{_SCHEDULER_PATH}._best_effort_unschedule", unschedule),
    ):
        await _execute_copilot_turn(**args.model_dump())

    schedule_turn.assert_not_awaited()
    unschedule.assert_awaited_once()
    assert unschedule.call_args.args == (args.schedule_id, args.user_id)


@pytest.mark.asyncio
async def test_a_routine_that_cannot_be_looked_up_skips_its_turn_but_keeps_its_job():
    """Only a lookup that answers "no such routine" stops the job. One that
    fails skips this turn rather than run it without the routine's saved
    organization and team, and keeps the job for the next. A one-shot has no
    next, so it is tried once more."""
    args = _args(routine_id="routine-1")
    schedule_turn = AsyncMock()
    unschedule = AsyncMock()
    scheduler = MagicMock(add_copilot_turn_schedule=AsyncMock())
    db = MagicMock()
    db.get_routine = AsyncMock(side_effect=RuntimeError("db down"))
    session = MagicMock(
        archived_at=None,
        session_id="session-1",
        expert_id=None,
        metadata=MagicMock(llm_auth_provider=None, llm_credential_id=None),
    )

    with (
        patch(f"{_SCHEDULER_PATH}.experts_db", return_value=db),
        patch(f"{_SCHEDULER_PATH}.schedule_turn", schedule_turn),
        patch(f"{_SCHEDULER_PATH}._best_effort_unschedule", unschedule),
        patch(f"{_SCHEDULER_PATH}.get_chat_session", AsyncMock(return_value=session)),
        patch(f"{_SCHEDULER_PATH}.get_scheduler_client", return_value=scheduler),
    ):
        weekly = args.model_copy(update={"run_at": None, "cron": "0 9 * * 1"})
        await _execute_copilot_turn(**weekly.model_dump())
        scheduler.add_copilot_turn_schedule.assert_not_awaited()
        await _execute_copilot_turn(**args.model_dump())

    retry = scheduler.add_copilot_turn_schedule.await_args.kwargs
    assert retry["routine_schedule_id"] == args.schedule_id
    assert retry["expert_lookup_retry_count"] == 1
    schedule_turn.assert_not_awaited()
    unschedule.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_switched_on_routine_still_fires():
    """The guard above must not be the thing that stops every routine."""
    args = _args(routine_id="routine-1")
    on = ExpertRoutine(
        id="routine-1",
        title="Running",
        user_id="user-1",
        organization_id="routine-org",
        prompt="Read it.",
        crons=["0 9 * * 1"],
        enabled=True,
    )
    schedule_turn = AsyncMock()
    self_delete = AsyncMock()
    db = MagicMock()
    db.get_routine = AsyncMock(return_value=on)
    db.record_routine_fired = AsyncMock()
    session = MagicMock(
        archived_at=None,
        organization_id="routine-org",
        team_id=None,
        session_id="session-1",
        expert_id=None,
        metadata=MagicMock(llm_auth_provider=None, llm_credential_id=None),
    )

    with (
        patch(f"{_SCHEDULER_PATH}.experts_db", return_value=db),
        patch(f"{_SCHEDULER_PATH}.schedule_turn", schedule_turn),
        patch(f"{_SCHEDULER_PATH}._self_delete_copilot_turn_schedule", self_delete),
        patch(f"{_SCHEDULER_PATH}.get_chat_session", AsyncMock(return_value=session)),
    ):
        await _execute_copilot_turn(**args.model_dump())

    schedule_turn.assert_awaited_once()
    self_delete.assert_not_awaited()


def _routine_on(*schedule_ids: str) -> ExpertRoutine:
    return ExpertRoutine(
        id="routine-1",
        title="Running",
        user_id="user-1",
        organization_id="routine-org",
        prompt="Read it.",
        crons=["0 9 * * 1"],
        enabled=True,
        schedule_ids=list(schedule_ids),
    )


async def _fire_for(
    args: CopilotTurnJobArgs, *rows: ExpertRoutine
) -> tuple[AsyncMock, AsyncMock]:
    """Fire *args* with the routine read as each of *rows* in turn, the last
    one from then on. Returns the turn's and the job removal's mocks."""
    reads = [*rows]
    schedule_turn, removed = AsyncMock(), AsyncMock()
    db = MagicMock(
        get_routine=AsyncMock(
            side_effect=lambda _: reads.pop(0) if len(reads) > 1 else reads[0]
        ),
        record_routine_fired=AsyncMock(),
        mark_routine_unscheduled=AsyncMock(),
    )
    session = MagicMock(
        archived_at=None,
        organization_id="routine-org",
        team_id=None,
        session_id="session-1",
        expert_id=None,
        metadata=MagicMock(llm_auth_provider=None, llm_credential_id=None),
    )
    with (
        patch(f"{_SCHEDULER_PATH}.experts_db", return_value=db),
        patch(f"{_SCHEDULER_PATH}.schedule_turn", schedule_turn),
        patch(f"{_SCHEDULER_PATH}._best_effort_unschedule", removed),
        patch(f"{_SCHEDULER_PATH}._ROUTINE_ROW_RECHECK_SECONDS", 0),
        patch(f"{_SCHEDULER_PATH}.get_chat_session", AsyncMock(return_value=session)),
    ):
        await _execute_copilot_turn(**args.model_dump())
    return schedule_turn, removed


@pytest.mark.asyncio
async def test_a_job_left_from_before_a_routine_was_switched_on_again_is_removed():
    """Its removal failed when the routine went off. The routine is on again on
    another job, so this one would run the old prompt beside it."""
    turn, removed = await _fire_for(_args(routine_id="routine-1"), _routine_on("new"))

    turn.assert_not_awaited()
    removed.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "job",
    [
        {"schedule_id": "sched-1"},
        {"schedule_id": "retry", "routine_schedule_id": "sched-1"},
        {"schedule_id": None},
    ],
    ids=["named", "a-retry-of-one-named", "from-before-jobs-kept-their-id"],
)
async def test_a_job_its_routine_runs_on_fires(job):
    turn, removed = await _fire_for(
        _args(routine_id="routine-1", **job), _routine_on("sched-1")
    )

    turn.assert_awaited_once()
    removed.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_job_due_before_its_routine_names_it_waits_for_the_row():
    """Switching on makes the job, then writes the row."""
    args = _args(
        routine_id="routine-1",
        run_at=None,
        cron="0 9 * * 1",
        created_at=datetime.now(tz=timezone.utc),
    )

    turn, removed = await _fire_for(
        args, _routine_on("old"), _routine_on("old"), _routine_on("sched-1")
    )
    turn.assert_awaited_once()
    removed.assert_not_awaited()

    # The row never came: this run is skipped, and the next one settles the job.
    turn, removed = await _fire_for(args, _routine_on("old"))
    turn.assert_not_awaited()
    removed.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_one_shot_its_routine_does_not_name_yet_is_tried_once_more():
    """The scheduler drops a one-shot once it fires, so skipping it would lose
    the run while the routine still says it is on."""
    now = datetime.now(tz=timezone.utc)
    scheduler = MagicMock(add_copilot_turn_schedule=AsyncMock())
    with patch(f"{_SCHEDULER_PATH}.get_scheduler_client", return_value=scheduler):
        turn, removed = await _fire_for(
            _args(routine_id="routine-1", created_at=now), _routine_on("old")
        )
    turn.assert_not_awaited()
    removed.assert_not_awaited()
    retry = scheduler.add_copilot_turn_schedule.await_args.kwargs
    assert retry["routine_schedule_id"] == "sched-1"
    # Old enough by then to be judged for good, however long adding it takes.
    assert retry["run_at"] - retry["created_at"] > timedelta(minutes=2)
    assert retry["created_at"] == now
    # A later expert lookup that fails still has its own retry.
    assert retry["expert_lookup_retry_count"] == 0

    later = _args(
        schedule_id="retry",
        routine_id="routine-1",
        routine_schedule_id="sched-1",
        created_at=now - timedelta(minutes=5),
    )
    turn, removed = await _fire_for(later, _routine_on("sched-1"))
    turn.assert_awaited_once()
    turn, removed = await _fire_for(later, _routine_on("old"))
    turn.assert_not_awaited()
    removed.assert_awaited_once()


def _routine(**overrides) -> ExpertRoutine:
    return ExpertRoutine(
        **{
            "id": "routine-1",
            "title": "Briefing",
            "user_id": "user-1",
            "organization_id": "routine-org",
            "prompt": "Brief me",
            "crons": ["0 9 * * *"],
            "enabled": True,
            **overrides,
        }
    )


class _JobStore:
    """The scheduler's job store as the fire sees it: one recurring job."""

    def __init__(self) -> None:
        self.job = MagicMock(next_run_time=datetime.now(tz=timezone.utc))

    def get_job(self, schedule_id: str, jobstore: str):
        assert jobstore == "execution"
        return self.job if schedule_id == "sched-1" else None

    def pause(self) -> None:
        self.job.next_run_time = None


async def _fire_while(
    args: CopilotTurnJobArgs,
    db: MagicMock,
    during_the_fire: Callable[[], None],
    *,
    store: _JobStore | None = None,
    while_creating_the_chat: bool = False,
) -> dict[str, AsyncMock]:
    """Fire *args* and run *during_the_fire* inside the awaits between the
    fire's first read of the routine and the start of its run: before the
    fresh chat is created, or while it is being created."""

    async def _owner_acts(admitted: CopilotTurnJobArgs, *_args, **_kwargs):
        if not while_creating_the_chat:
            during_the_fire()
        return admitted

    users_chat = MagicMock(
        archived_at=None,
        organization_id="routine-org",
        team_id=None,
        session_id="session-1",
        expert_id=None,
        metadata=MagicMock(llm_auth_provider=None, llm_credential_id=None),
    )
    mocks = {
        "schedule_turn": AsyncMock(),
        "create_chat_session": AsyncMock(return_value=users_chat),
        "self_delete": AsyncMock(),
        "unschedule": AsyncMock(),
    }
    if while_creating_the_chat:

        async def _create_while_owner_acts(*_args, **_kwargs):
            during_the_fire()
            return users_chat

        mocks["create_chat_session"].side_effect = _create_while_owner_acts
    service = MagicMock(scheduler=store or _JobStore())
    with (
        patch(f"{_SCHEDULER_PATH}.experts_db", return_value=db),
        patch(f"{_SCHEDULER_PATH}.schedule_turn", mocks["schedule_turn"]),
        patch(f"{_SCHEDULER_PATH}.create_chat_session", mocks["create_chat_session"]),
        patch(
            f"{_SCHEDULER_PATH}._self_delete_copilot_turn_schedule",
            mocks["self_delete"],
        ),
        patch(
            f"{_SCHEDULER_PATH}.get_chat_session", AsyncMock(return_value=users_chat)
        ),
        patch(
            f"{_SCHEDULER_PATH}.get_chat_session_metadata",
            AsyncMock(return_value=users_chat),
        ),
        patch(
            f"{_SCHEDULER_PATH}.resolve_default_chat_route",
            AsyncMock(return_value=(None, None)),
        ),
        patch(f"{_SCHEDULER_PATH}._best_effort_unschedule", mocks["unschedule"]),
        patch(f"{_SCHEDULER_PATH}._admit_scheduled_turn", _owner_acts),
        patch.object(scheduler_module, "_scheduler_instance", service),
    ):
        await _execute_copilot_turn(**args.model_dump())
    return mocks


@pytest.mark.asyncio
@pytest.mark.parametrize("session_id", [None, "session-1"])
async def test_a_routine_switched_off_while_it_fires_does_not_start_its_run(
    session_id,
):
    """The fire reads the routine once, at its start, then awaits several
    checks before the run begins. Switching it off in that window must still
    stop the run, in a fresh chat or in the routine's thread."""
    db = MagicMock(record_routine_fired=AsyncMock())
    db.get_routine = AsyncMock(return_value=_routine())

    def _switch_off() -> None:
        db.get_routine.return_value = _routine(enabled=False)

    mocks = await _fire_while(
        _args(
            routine_id="routine-1", session_id=session_id, run_at=None, cron="0 9 * * *"
        ),
        db,
        _switch_off,
    )

    mocks["create_chat_session"].assert_not_awaited()
    mocks["schedule_turn"].assert_not_awaited()
    mocks["self_delete"].assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "lookup,job_state",
    [(1, "active"), (1, "missing"), (1, "unavailable"), (2, "missing")],
)
async def test_a_routine_switched_off_during_the_job_lookup_does_not_fire(
    lookup: int, job_state: str
):
    """A switch-off persists before job deletion, which can lag or fail.
    The job can also disappear during the final pause check."""
    db = MagicMock(record_routine_fired=AsyncMock())
    db.get_routine = AsyncMock(return_value=_routine())
    store = _JobStore()

    def _check_job(schedule_id: str, jobstore: str) -> MagicMock | None:
        if get_job.call_count < lookup:
            return store.job
        db.get_routine.return_value = _routine(enabled=False)
        if job_state == "unavailable":
            raise RuntimeError("job store unavailable")
        return store.job if job_state == "active" else None

    args = _args(routine_id="routine-1", run_at=None, cron="0 9 * * *")
    with patch.object(store, "get_job", side_effect=_check_job) as get_job:
        mocks = await _fire_while(args, db, lambda: None, store=store)

    get_job.assert_any_call(args.schedule_id, jobstore="execution")
    mocks["schedule_turn"].assert_not_awaited()
    mocks["self_delete"].assert_awaited_once()
    # The fire runs in the routine's scope, so only its job id is compared.
    assert mocks["self_delete"].await_args.args[0].schedule_id == args.schedule_id


@pytest.mark.asyncio
async def test_a_routine_paused_during_the_routine_lookup_does_not_fire():
    """A failure streak can pause the job while the final routine read is
    in flight. The routine itself stays enabled, and the job can be resumed."""
    db = MagicMock(record_routine_fired=AsyncMock())
    db.get_routine = AsyncMock(return_value=_routine())
    store = _JobStore()

    def _pause_during_read(routine_id: str) -> ExpertRoutine:
        store.pause()
        return _routine()

    def _pause_on_next_read() -> None:
        db.get_routine.side_effect = _pause_during_read

    args = _args(routine_id="routine-1", run_at=None, cron="0 9 * * *")
    mocks = await _fire_while(args, db, _pause_on_next_read, store=store)

    mocks["schedule_turn"].assert_not_awaited()
    mocks["self_delete"].assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [None, RuntimeError("job store unavailable")],
    ids=["missing", "unavailable"],
)
async def test_an_enabled_routine_still_fires_without_a_readable_job(error):
    db = MagicMock(record_routine_fired=AsyncMock())
    db.get_routine = AsyncMock(return_value=_routine())
    store = _JobStore()
    args = _args(routine_id="routine-1", run_at=None, cron="0 9 * * *")

    with patch.object(store, "get_job", return_value=None, side_effect=error):
        mocks = await _fire_while(args, db, lambda: None, store=store)

    mocks["schedule_turn"].assert_awaited_once()
    mocks["self_delete"].assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["switch_off", "pause"])
async def test_a_routine_stopped_while_its_chat_is_created_does_not_start_its_run(
    stop,
):
    """Creating the fresh chat awaits too. Stopping the routine during it
    must still keep the turn from being dispatched."""
    db = MagicMock(record_routine_fired=AsyncMock())
    db.get_routine = AsyncMock(return_value=_routine())
    store = _JobStore()

    def _switch_off() -> None:
        db.get_routine.return_value = _routine(enabled=False)

    mocks = await _fire_while(
        _args(routine_id="routine-1", session_id=None, run_at=None, cron="0 9 * * *"),
        db,
        _switch_off if stop == "switch_off" else store.pause,
        store=store,
        while_creating_the_chat=True,
    )

    mocks["create_chat_session"].assert_awaited_once()
    mocks["schedule_turn"].assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("session_id", [None, "session-1"])
async def test_a_routine_paused_while_it_fires_does_not_start_its_run(session_id):
    """A pause, by the owner or a failure streak, only clears the job's next
    run time; the routine row still reads as on. The run must not start, and
    the job must survive, since a pause is resumed later."""
    db = MagicMock(record_routine_fired=AsyncMock())
    db.get_routine = AsyncMock(return_value=_routine())
    store = _JobStore()

    mocks = await _fire_while(
        _args(
            routine_id="routine-1", session_id=session_id, run_at=None, cron="0 9 * * *"
        ),
        db,
        store.pause,
        store=store,
    )

    mocks["create_chat_session"].assert_not_awaited()
    mocks["schedule_turn"].assert_not_awaited()
    mocks["self_delete"].assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "args",
    [
        _args(routine_id="routine-1", run_at=None, cron="0 9 * * *"),
        # A one-shot has left the job store once it fires, which is no pause.
        _args(routine_id="routine-1"),
    ],
)
async def test_a_routine_left_running_while_it_fires_still_starts_its_run(args):
    db = MagicMock(record_routine_fired=AsyncMock())
    db.get_routine = AsyncMock(return_value=_routine())
    store = _JobStore()
    if args.cron is None:
        store.job = None

    mocks = await _fire_while(args, db, lambda: None, store=store)

    mocks["schedule_turn"].assert_awaited_once()
    mocks["self_delete"].assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("session_id", [None, "session-1"])
async def test_a_routine_deleted_while_it_fires_does_not_start_its_run(session_id):
    """The re-read finds no row: the routine was deleted after the fire's
    first read, so the job that outlived it is removed and nothing runs."""
    db = MagicMock(record_routine_fired=AsyncMock())
    db.get_routine = AsyncMock(return_value=_routine())

    def _delete() -> None:
        db.get_routine.return_value = None

    args = _args(
        routine_id="routine-1", session_id=session_id, run_at=None, cron="0 9 * * *"
    )
    mocks = await _fire_while(args, db, _delete)

    mocks["create_chat_session"].assert_not_awaited()
    mocks["schedule_turn"].assert_not_awaited()
    mocks["unschedule"].assert_awaited_once_with(
        args.schedule_id, args.user_id, reason="routine deleted"
    )


def _paywalled(gate: _OwnerGate) -> None:
    gate.is_user_paywalled.return_value = True


def _lost_codex(gate: _OwnerGate) -> None:
    gate.has_codex_access.return_value = False


def _over_a_cap(gate: _OwnerGate) -> None:
    resets_at = datetime.now(tz=timezone.utc) + timedelta(hours=3)
    gate.check_rate_limit.side_effect = RateLimitExceeded("daily", resets_at)


def _limits_unreadable(gate: _OwnerGate) -> None:
    gate.check_rate_limit.side_effect = RateLimitUnavailable()


def _lookup_fails(gate: _OwnerGate) -> None:
    gate.is_user_paywalled.side_effect = RuntimeError("tier lookup down")


def _plan_ended(gate: _OwnerGate) -> None:
    """The owner works in a team org whose plan has ended: read-only."""
    gate.org_plan_has_ended.return_value = True


async def _fire_hourly(session_id: str | None, provider: str) -> dict[str, AsyncMock]:
    args = _args(session_id=session_id, run_at=None, cron="9 * * * *")
    mocks = {
        "schedule_turn": AsyncMock(),
        "create_chat_session": AsyncMock(
            return_value=MagicMock(
                archived_at=None,
                organization_id=None,
                team_id=None,
                session_id="new-session",
                expert_id=None,
            )
        ),
        "_self_delete_copilot_turn_schedule": AsyncMock(),
    }
    session = MagicMock(
        archived_at=None,
        organization_id=None,
        team_id=None,
        session_id="session-1",
        expert_id=None,
    )
    session.metadata.llm_auth_provider = provider
    with (
        patch(
            f"{_SCHEDULER_PATH}.resolve_default_chat_route",
            AsyncMock(return_value=(provider, None)),
        ),
        patch(f"{_SCHEDULER_PATH}.get_chat_session", AsyncMock(return_value=session)),
        patch(f"{_SCHEDULER_PATH}.schedule_turn", mocks["schedule_turn"]),
        patch(f"{_SCHEDULER_PATH}.create_chat_session", mocks["create_chat_session"]),
        patch(
            f"{_SCHEDULER_PATH}._self_delete_copilot_turn_schedule",
            mocks["_self_delete_copilot_turn_schedule"],
        ),
    ):
        await _execute_copilot_turn(**args.model_dump(mode="json"))
    return mocks


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "session_id", [None, "session-1"], ids=["fresh-chat", "existing-chat"]
)
@pytest.mark.parametrize(
    ("refuse", "provider"),
    [
        (_paywalled, "platform"),
        (_over_a_cap, "platform"),
        (_limits_unreadable, "platform"),
        (_lost_codex, "codex"),
        (_lookup_fails, "platform"),
        (_plan_ended, "platform"),
        (_plan_ended, "codex"),
    ],
    ids=[
        "paywalled",
        "over-a-cap",
        "limits-unreadable",
        "lost-codex",
        "lookup-fails",
        "org-plan-ended",
        "org-plan-ended-on-chatgpt",
    ],
)
async def test_a_tick_that_may_not_start_is_skipped_and_the_schedule_kept(
    owner_gate, refuse, provider, session_id, caplog
):
    """No turn and no empty chat per tick, and nothing deleted, so the schedule
    resumes by itself once the owner has access or the usage window resets."""
    refuse(owner_gate)
    with caplog.at_level(logging.INFO, logger=_SCHEDULER_PATH):
        mocks = await _fire_hourly(session_id, provider)

    mocks["schedule_turn"].assert_not_awaited()
    mocks["create_chat_session"].assert_not_awaited()
    mocks["_self_delete_copilot_turn_schedule"].assert_not_awaited()
    assert "Skipping scheduled copilot turn sched-1" in caplog.text
    assert "the schedule stays registered" in caplog.text
    assert not any(record.levelno >= logging.ERROR for record in caplog.records)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "session_id", [None, "session-1"], ids=["fresh-chat", "existing-chat"]
)
async def test_a_tick_that_may_start_fires(owner_gate, session_id):
    mocks = await _fire_hourly(session_id, "platform")

    mocks["schedule_turn"].assert_awaited_once()
    # Asked in the organization the scheduled chat runs in: here, none.
    owner_gate.is_user_paywalled.assert_awaited_once_with("user-1", None)
    owner_gate.check_rate_limit.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_codex_billed_tick_is_not_held_to_the_platform_paywall(owner_gate):
    """A Codex-routed turn spends no platform dollars, as the chat route and
    the queue dispatcher already treat it."""
    _paywalled(owner_gate)
    mocks = await _fire_hourly("session-1", "codex")

    mocks["schedule_turn"].assert_awaited_once()
    owner_gate.has_codex_access.assert_awaited_once_with("user-1")


_ONE_SHOT = {"run_at": datetime.now(tz=timezone.utc) + timedelta(minutes=5)}
_HOURLY = {"run_at": None, "cron": "9 * * * *"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("refuse", "timing", "dropped", "budget"),
    [
        (_paywalled, _ONE_SHOT, [("routine-1", "sched-1")], None),
        (_over_a_cap, _ONE_SHOT, [], "usage_wait_count"),
        (_limits_unreadable, _ONE_SHOT, [], "limits_retry_count"),
        (_lookup_fails, _ONE_SHOT, [], "plan_lookup_retry_count"),
        (_plan_ended, _ONE_SHOT, [], "plan_ended_wait_count"),
        (_paywalled, _HOURLY, [], None),
        (_limits_unreadable, _HOURLY, [], None),
        (_lookup_fails, _HOURLY, [], None),
        (_plan_ended, _HOURLY, [], None),
    ],
    ids=[
        "paywalled-one-shot",
        "over-a-cap-one-shot",
        "brown-out-one-shot",
        "lookup-fails-one-shot",
        "org-plan-ended-one-shot",
        "paywalled-cron",
        "brown-out-cron",
        "lookup-fails-cron",
        "org-plan-ended-cron",
    ],
)
async def test_a_refused_one_shot_routine_is_retried_or_switched_off(
    owner_gate, refuse, timing, dropped, budget
):
    """APScheduler drops a one-shot once it fires. An outage (unreadable limits
    or plan) is ours, so the one-shot comes back in a few minutes, and a used-up
    limit has a reset to wait for; otherwise, left on, it would read as pending
    for a time that has passed."""
    refuse(owner_gate)
    scheduler_client = AsyncMock()
    routine = ExpertRoutine(
        id="routine-1",
        title="CI",
        prompt="Check CI.",
        enabled=True,
        user_id="user-1",
        organization_id="routine-org",
    )
    store = MagicMock(
        get_routine=AsyncMock(return_value=routine),
        mark_routine_unscheduled=AsyncMock(),
    )
    session = MagicMock(
        archived_at=None,
        organization_id="routine-org",
        team_id=None,
        session_id="session-1",
        expert_id=None,
    )
    session.metadata.llm_auth_provider = "platform"
    schedule_turn = AsyncMock()
    args = _args(routine_id="routine-1", **timing)
    with (
        patch(f"{_SCHEDULER_PATH}.experts_db", return_value=store),
        patch(f"{_SCHEDULER_PATH}.get_chat_session", AsyncMock(return_value=session)),
        patch(f"{_SCHEDULER_PATH}.schedule_turn", schedule_turn),
        patch(f"{_SCHEDULER_PATH}.get_scheduler_client", return_value=scheduler_client),
    ):
        await _execute_copilot_turn(**args.model_dump(mode="json"))

    schedule_turn.assert_not_awaited()
    calls = store.mark_routine_unscheduled.await_args_list
    assert [c.args for c in calls] == dropped
    retry = scheduler_client.add_copilot_turn_schedule
    assert retry.await_count == int(budget is not None)
    if budget is not None:
        assert retry.call_args.kwargs["routine_id"] == "routine-1"
        assert retry.call_args.kwargs["routine_schedule_id"] == "sched-1"
        assert retry.call_args.kwargs[budget] == 1


def _over_the_daily_limit(gate: _OwnerGate, resets_at: datetime) -> None:
    gate.check_rate_limit.side_effect = RateLimitExceeded("daily", resets_at)


@pytest.mark.asyncio
@pytest.mark.parametrize("window", ["daily", "weekly"])
async def test_a_one_shot_refused_by_a_used_up_limit_waits_for_the_reset(
    owner_gate, post_notice, chat_blocked_events, window
):
    """Nick (2026-10-10): once usage comes back, the run should happen. A
    one-shot is moved to the reset, spread over a few minutes, and its chat is
    told when it will run."""
    resets_at = datetime.now(tz=timezone.utc).replace(microsecond=0) + timedelta(
        hours=3
    )
    owner_gate.check_rate_limit.side_effect = RateLimitExceeded(window, resets_at)
    scheduler_client = AsyncMock()
    with patch(
        f"{_SCHEDULER_PATH}.get_scheduler_client", return_value=scheduler_client
    ):
        mocks = await _fire(_args(run_at=_ONE_SHOT["run_at"]))

    mocks["schedule_turn"].assert_not_awaited()
    kwargs = scheduler_client.add_copilot_turn_schedule.call_args.kwargs
    assert resets_at <= kwargs["run_at"]
    assert kwargs["run_at"] < resets_at + timedelta(seconds=_USAGE_WAIT_SPREAD_SECONDS)
    assert kwargs["usage_wait_count"] == 1
    notice = post_notice.call_args.args[0]
    assert notice.body.startswith("“check CI” will run when the limit resets")
    # Held back to the reset, not refused.
    assert [(e["limit"], e["outcome"]) for e in chat_blocked_events] == [
        (window, "queued")
    ]


@pytest.mark.asyncio
async def test_a_one_shot_still_over_its_limit_after_waiting_is_dropped(
    owner_gate, post_notice, chat_blocked_events
):
    _over_the_daily_limit(
        owner_gate, datetime.now(tz=timezone.utc) + timedelta(hours=3)
    )
    scheduler_client = AsyncMock()
    # A routine job fires only with its routine loaded and owned by the job's
    # owner; one whose routine is gone is skipped before any of this.
    routine = ExpertRoutine(
        id="routine-1",
        title="check CI",
        prompt="check CI",
        enabled=True,
        user_id="user-1",
        organization_id="routine-org",
    )
    store = MagicMock(get_routine=AsyncMock(return_value=routine))
    store.mark_routine_unscheduled = AsyncMock()
    with (
        patch(f"{_SCHEDULER_PATH}.get_scheduler_client", return_value=scheduler_client),
        patch(f"{_SCHEDULER_PATH}.experts_db", return_value=store),
    ):
        await _fire(
            _args(
                routine_id="routine-1",
                organization_id="routine-org",
                usage_wait_count=_MAX_USAGE_WAITS,
            )
        )

    scheduler_client.add_copilot_turn_schedule.assert_not_awaited()
    store.mark_routine_unscheduled.assert_awaited_once_with(
        "routine-1", "sched-1", job_permissions=None
    )
    assert post_notice.call_args.args[0].body == "“check CI” didn't run."
    assert [(e["limit"], e["outcome"]) for e in chat_blocked_events] == [
        ("daily", "refused")
    ]


async def _fire(
    args: CopilotTurnJobArgs, *, schedule_turn: AsyncMock | None = None
) -> dict[str, AsyncMock]:
    """Fire *args* into its chat, the existing one or, with no session id, a
    new one, with the dispatch mocked (or *schedule_turn*, such as one a busy
    slot refuses)."""
    mocks = {"schedule_turn": schedule_turn or AsyncMock()}
    # The chat is in the job's own scope, or the fire refuses it as moved.
    session = MagicMock(
        archived_at=None,
        organization_id=args.organization_id,
        team_id=args.team_id,
        session_id=args.session_id or "new-session",
        expert_id=None,
    )
    session.metadata.llm_auth_provider = "platform"
    with (
        patch(f"{_SCHEDULER_PATH}.get_chat_session", AsyncMock(return_value=session)),
        patch(
            f"{_SCHEDULER_PATH}.resolve_default_chat_route",
            AsyncMock(return_value=("platform", None)),
        ),
        patch(
            f"{_SCHEDULER_PATH}.create_chat_session", AsyncMock(return_value=session)
        ),
        patch(f"{_SCHEDULER_PATH}.schedule_turn", mocks["schedule_turn"]),
    ):
        await _execute_copilot_turn(**args.model_dump(mode="json"))
    return mocks


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "session_id", [None, "session-1"], ids=["fresh-chat", "existing-chat"]
)
@pytest.mark.parametrize(
    ("refuse", "provider", "reason"),
    [
        (_paywalled, "platform", "no_plan"),
        (_over_a_cap, "platform", "usage"),
        (_lost_codex, "codex", "codex_access"),
    ],
    ids=["paywalled", "over-a-cap", "lost-codex"],
)
async def test_a_skipped_run_tells_its_chat_why(
    owner_gate, post_notice, refuse, provider, reason, session_id
):
    """SECRT-2879: skipping without a word is what left the trial account's
    owner with 33 missing runs a day and nothing to say why."""
    refuse(owner_gate)
    await _fire_hourly(session_id, provider)

    post_notice.assert_awaited_once()
    notice = post_notice.call_args.args[0]
    kwargs = post_notice.call_args.kwargs
    assert notice.reason == reason
    assert kwargs["user_id"] == "user-1"
    assert kwargs["schedule_key"] == "sched-1"
    assert kwargs["title"] == "check CI"
    # A fresh-chat schedule has no chat yet; the note goes to its fallback.
    assert kwargs["session_id"] == session_id
    assert kwargs["expert_id"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("waited", "reschedules", "told"),
    [
        (_MAX_PLAN_ENDED_WAITS - 1, True, False),
        (_MAX_PLAN_ENDED_WAITS, True, True),
        # Lost to our own fault long before, so it didn't wait the days.
        (3, False, False),
    ],
    ids=["still-waits", "waited-out", "could-not-be-held"],
)
async def test_a_one_shot_that_waited_out_the_renewal_tells_its_chat(
    owner_gate, post_notice, monkeypatch, waited, reschedules, told
):
    _plan_ended(owner_gate)
    client = AsyncMock()
    if not reschedules:
        client.add_copilot_turn_schedule.side_effect = RuntimeError("unreachable")
    monkeypatch.setattr(f"{_SCHEDULER_PATH}.get_scheduler_client", lambda: client)
    of = AsyncMock(return_value=PlanOrganization(name="Acme"))
    monkeypatch.setattr(f"{_SCHEDULER_PATH}.plan_organization", of)

    await _fire(
        _args(organization_id="org-1", team_id="team-1", plan_ended_wait_count=waited)
    )

    assert post_notice.await_count == int(told)
    assert client.add_copilot_turn_schedule.await_count == int(not told)
    if told:
        assert of.await_args.kwargs["run"] == "waited_out"
        assert post_notice.call_args.args[0].content == (
            "Skipped: waited 90 days for the plan to be renewed. “check CI” never "
            "ran. Ask for it again once Acme's plan is renewed."
        )


@pytest.mark.asyncio
async def test_a_run_skipped_in_an_organization_names_it(
    owner_gate, post_notice, monkeypatch
):
    _paywalled(owner_gate)
    of = AsyncMock(return_value=PlanOrganization(name="Acme"))
    monkeypatch.setattr(f"{_SCHEDULER_PATH}.plan_organization", of)

    await _fire(_args(organization_id="org-1", team_id="team-1"))

    assert of.await_args.args[1] == "org-1"
    assert post_notice.call_args.args[0].body == (
        "“check CI” didn't run. Scheduled chats need a plan. Ask for it again once "
        "Acme has one."
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("refuse", "expected"),
    [
        (_over_a_cap, [("daily", "refused", "schedule")]),
        (_paywalled, []),
        (_limits_unreadable, []),
    ],
    ids=["over-a-cap", "paywalled", "brown-out"],
)
async def test_only_a_run_skipped_on_a_usage_limit_is_sent_to_posthog(
    owner_gate, post_notice, chat_blocked_events, refuse, expected
):
    refuse(owner_gate)
    await _fire_hourly("session-1", "platform")

    assert [
        (e["limit"], e["outcome"], e["surface"]) for e in chat_blocked_events
    ] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "refuse", [_limits_unreadable, _lookup_fails], ids=["brown-out", "lookup-fails"]
)
async def test_a_run_skipped_by_our_outage_tells_nobody(
    owner_gate, post_notice, refuse
):
    refuse(owner_gate)
    await _fire_hourly("session-1", "platform")

    post_notice.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "session_id", [None, "session-1"], ids=["fresh-chat", "existing-chat"]
)
async def test_a_scheduled_chat_in_an_org_whose_plan_ended_pauses_until_renewed(
    owner_gate, post_notice, session_id
):
    """The chat and the Scheduled page say why while it waits, so no note piles
    up in the chat each week; nothing is deleted, and it fires again by itself once an
    admin extends the plan."""
    _plan_ended(owner_gate)

    paused = await _fire_hourly(session_id, "platform")

    paused["schedule_turn"].assert_not_awaited()
    paused["create_chat_session"].assert_not_awaited()
    paused["_self_delete_copilot_turn_schedule"].assert_not_awaited()
    post_notice.assert_not_awaited()

    owner_gate.org_plan_has_ended.return_value = False  # the plan is renewed
    renewed = await _fire_hourly(session_id, "platform")

    renewed["schedule_turn"].assert_awaited_once()


_RETRY_COUNTS = (
    "cap_retry_count",
    "expert_lookup_retry_count",
    "plan_lookup_retry_count",
    "limits_retry_count",
    "usage_wait_count",
)


def test_every_retry_count_of_a_turn_job_is_in_the_one_list():
    """The retry path and the plan hold read ``_RETRY_COUNT_FIELDS``: a count
    missing from it would be lost on a retry, or carry across the hold."""
    counts = {
        name
        for name in CopilotTurnJobArgs.model_fields
        if name.endswith(("_retry_count", "_wait_count"))
    }

    assert counts == set(_RETRY_COUNT_FIELDS.values())


@pytest.mark.asyncio
async def test_a_follow_up_held_for_its_plan_is_recorded_as_created_once():
    """Each hourly re-check puts the held one-shot back as a new job. The
    feed and the schedule metrics count the follow-up its owner set, once,
    not once an hour for 90 days."""
    service = Scheduler(register_system_tasks=False)
    job = MagicMock(id="job", next_run_time=None)
    job.name = "job"
    client = MagicMock(
        add_copilot_turn_schedule=AsyncMock(
            side_effect=lambda **kwargs: service.add_copilot_turn_schedule(**kwargs)
        )
    )
    with (
        patch.object(service, "_persist_schedule", return_value=job) as persist,
        patch("backend.executor.schedule_events.record_schedule_created") as record,
        patch(f"{_SCHEDULER_PATH}.get_scheduler_client", return_value=client),
    ):
        service.add_copilot_turn_schedule(
            user_id="user-1",
            session_id="session-1",
            message="check CI",
            run_at=datetime.now(tz=timezone.utc) + timedelta(hours=1),
            user_timezone="UTC",
        )
        for _ in range(3):
            held = persist.call_args.kwargs["job_args"]
            assert await _hold_one_shot_until_plan_renewed(held)

    assert persist.call_count == 4
    record.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "retry",
    [
        _reschedule_one_shot_after_cap,
        functools.partial(
            _reschedule_one_shot_after_usage,
            resets_at=datetime.now(tz=timezone.utc) + timedelta(hours=3),
        ),
        _reschedule_one_shot_after_limits_unreadable,
        _reschedule_one_shot_after_plan_unreadable,
    ],
    ids=["busy-slot", "used-up-limit", "unreadable-limits", "unreadable-plan"],
)
async def test_a_follow_up_retried_after_a_refused_fire_is_recorded_again(retry):
    """Each retry is a new job, which the feed and the schedule metrics count
    as they always have; only the plan hold's hourly re-checks aren't."""
    service = Scheduler(register_system_tasks=False)
    job = MagicMock(id="job", next_run_time=None)
    job.name = "job"
    client = MagicMock(
        add_copilot_turn_schedule=AsyncMock(
            side_effect=lambda **kwargs: service.add_copilot_turn_schedule(**kwargs)
        )
    )
    with (
        patch.object(service, "_persist_schedule", return_value=job) as persist,
        patch("backend.executor.schedule_events.record_schedule_created") as record,
        patch(f"{_SCHEDULER_PATH}.get_scheduler_client", return_value=client),
    ):
        service.add_copilot_turn_schedule(
            user_id="user-1",
            session_id="session-1",
            message="check CI",
            run_at=datetime.now(tz=timezone.utc) + timedelta(hours=1),
            user_timezone="UTC",
        )
        await retry(persist.call_args.kwargs["job_args"])

    assert persist.call_count == 2
    assert record.call_count == 2


@pytest.mark.asyncio
async def test_a_follow_up_whose_plan_ends_again_after_its_renewal_is_held_from_zero(
    owner_gate, post_notice, chat_blocked_events
):
    """A renewal starts the hold's 90 days over. Here the first fire after it
    finds the daily limit used up and waits for the reset, and the plan ends
    again before then: carried on, the earlier hold's checks would drop the
    follow-up that much sooner."""
    client = AsyncMock()
    job = _args(run_at=_ONE_SHOT["run_at"], plan_ended_wait_count=40)
    resets_at = datetime.now(tz=timezone.utc) + timedelta(hours=3)
    owner_gate.check_rate_limit.side_effect = RateLimitExceeded("daily", resets_at)

    with patch(f"{_SCHEDULER_PATH}.get_scheduler_client", return_value=client):
        await _fire(job)
        waits = client.add_copilot_turn_schedule.await_args.kwargs
        assert waits["usage_wait_count"] == 1
        job = job.model_copy(
            update={
                count: waits[count]
                for count in (*_RETRY_COUNTS, "plan_ended_wait_count")
            }
        )

        _plan_ended(owner_gate)
        await _fire(job)

    held = client.add_copilot_turn_schedule.await_args.kwargs
    assert held["plan_ended_wait_count"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "session_id", [None, "session-1"], ids=["new-chat", "existing-chat"]
)
@pytest.mark.parametrize("refused_by", ["used-up-limit", "busy-slot"])
@pytest.mark.parametrize("plan, hold_count_after", [("renewed", 0), ("unreadable", 40)])
async def test_only_a_plan_read_as_live_starts_a_held_follow_ups_hold_over(
    owner_gate,
    post_notice,
    chat_blocked_events,
    refused_by,
    plan,
    hold_count_after,
    session_id,
):
    """A fire 40 checks into a hold finds the plan renewed, or can't read it
    and lets the turn through; either way a used-up daily limit or a busy slot
    then refuses the turn, and it is retried. Only a plan read as live starts
    the hold over: after an outage the retry keeps the hold's checks, so its
    90 days still end on time. A follow-up into a new chat is admitted before
    the chat is made, and keeps to the same rule."""
    client = AsyncMock()
    if plan == "unreadable":
        owner_gate.org_plan_has_ended.side_effect = ConnectionError(
            "database unavailable"
        )
    dispatch = AsyncMock()
    if refused_by == "used-up-limit":
        owner_gate.check_rate_limit.side_effect = RateLimitExceeded(
            "daily", datetime.now(tz=timezone.utc) + timedelta(hours=3)
        )
    else:
        dispatch.side_effect = ConcurrentTurnLimitError("busy")

    with patch(f"{_SCHEDULER_PATH}.get_scheduler_client", return_value=client):
        await _fire(
            _args(
                session_id=session_id,
                run_at=_ONE_SHOT["run_at"],
                plan_ended_wait_count=40,
            ),
            schedule_turn=dispatch,
        )

    retried = client.add_copilot_turn_schedule.await_args.kwargs
    assert retried["plan_ended_wait_count"] == hold_count_after


@pytest.mark.asyncio
async def test_each_hourly_recheck_of_a_held_one_shot_starts_its_retries_over():
    """An unreadable plan an hour into the hold and another a month later are
    two outages. Carried across the hold, the second would drop the one-shot,
    and switch its routine off, so it would never run after the renewal."""
    client = AsyncMock()
    held = _args(
        plan_ended_wait_count=5,
        cap_retry_count=_MAX_CAP_RETRIES,
        expert_lookup_retry_count=_MAX_EXPERT_LOOKUP_RETRIES,
        plan_lookup_retry_count=_MAX_PLAN_LOOKUP_RETRIES,
        limits_retry_count=_MAX_LIMITS_RETRIES,
        usage_wait_count=_MAX_USAGE_WAITS,
    )
    with patch(f"{_SCHEDULER_PATH}.get_scheduler_client", return_value=client):
        assert await _hold_one_shot_until_plan_renewed(held)
        put_back = client.add_copilot_turn_schedule.await_args.kwargs
        next_check = held.model_copy(
            update={
                count: put_back[count]
                for count in (*_RETRY_COUNTS, "plan_ended_wait_count")
            }
        )

        # The next check can't read the plan: tried again, not dropped.
        assert await _reschedule_one_shot_after_plan_unreadable(next_check)

    assert [put_back[count] for count in _RETRY_COUNTS] == [0] * len(_RETRY_COUNTS)
    assert put_back["plan_ended_wait_count"] == 6


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("timing", "outcome"),
    [
        ({"run_at": None, "cron": "9 * * * *"}, "the schedule stays registered"),
        ({}, "the one-shot is dropped"),
    ],
    ids=["recurring", "one-shot"],
)
async def test_a_banned_owners_run_is_skipped_and_its_chat_told_nothing(
    post_notice, timing, outcome, caplog
):
    """Nothing new starts for a banned account: a recurring schedule stays for
    when the ban is lifted, a one-shot is dropped as a paywalled one is, and
    nothing is posted into its chats."""
    with (
        patch(f"{_TURN_QUEUE_PATH}.is_user_refused", AsyncMock(return_value=True)),
        caplog.at_level(logging.INFO, logger=_SCHEDULER_PATH),
    ):
        mocks = await _fire(_args(**timing))

    mocks["schedule_turn"].assert_not_awaited()
    post_notice.assert_not_awaited()
    assert "owner is banned" in caplog.text
    assert outcome in caplog.text


@pytest.mark.asyncio
async def test_a_routine_is_named_by_its_title_and_keyed_by_its_id(
    owner_gate, post_notice
):
    _paywalled(owner_gate)
    routine = ExpertRoutine(
        id="routine-1",
        title="Morning briefing",
        prompt="Brief me.",
        enabled=True,
        user_id="user-1",
        organization_id="routine-org",
    )
    store = MagicMock(get_routine=AsyncMock(return_value=routine))
    with patch(f"{_SCHEDULER_PATH}.experts_db", return_value=store):
        await _fire(
            _args(
                routine_id="routine-1",
                organization_id="routine-org",
                run_at=None,
                cron="0 6 * * *",
            )
        )

    kwargs = post_notice.call_args.kwargs
    assert kwargs["schedule_key"] == "routine-1"
    assert kwargs["title"] == "Morning briefing"
    # A note opening a chat opens it where the routine's run would have gone.
    assert kwargs["organization_id"] == "routine-org"
    assert kwargs["team_id"] is None


@pytest.mark.asyncio
async def test_an_hourly_schedule_over_its_limit_is_offered_to_run_less_often(
    owner_gate, post_notice
):
    _over_a_cap(owner_gate)
    await _fire_hourly("session-1", "platform")

    actions = [action.kind for action in post_notice.call_args.args[0].actions]
    assert actions == ["link", "run_less_often"]


@pytest.mark.asyncio
async def test_a_routine_is_offered_less_often_by_all_of_its_times(
    owner_gate, post_notice
):
    """Each job carries one fire time; whether the routine can run less often
    depends on all of them. Two weekly times make twice a week, which can."""
    _over_a_cap(owner_gate)
    routine = ExpertRoutine(
        id="routine-1",
        title="Weekly review",
        prompt="Review the week.",
        crons=["0 9 * * mon", "0 9 * * thu"],
        enabled=True,
        user_id="user-1",
        organization_id="routine-org",
    )
    store = MagicMock(get_routine=AsyncMock(return_value=routine))
    with patch(f"{_SCHEDULER_PATH}.experts_db", return_value=store):
        await _fire(
            _args(
                routine_id="routine-1",
                organization_id="routine-org",
                run_at=None,
                cron="0 9 * * mon",
            )
        )

    actions = [action.kind for action in post_notice.call_args.args[0].actions]
    assert actions == ["link", "run_less_often"]


@pytest.mark.asyncio
async def test_a_note_that_cannot_be_posted_does_not_fail_the_tick(
    owner_gate, post_notice, caplog
):
    _paywalled(owner_gate)
    post_notice.side_effect = RuntimeError("database manager down")

    with caplog.at_level(logging.INFO, logger=_SCHEDULER_PATH):
        mocks = await _fire(_args(run_at=None, cron="9 * * * *"))

    mocks["schedule_turn"].assert_not_awaited()
    assert "Could not tell the owner why scheduled copilot turn sched-1" in caplog.text
    assert "the schedule stays registered" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("budget_left", "happened", "did_not"),
    [
        (True, "the one-shot is retried", "the one-shot is dropped"),
        (False, "the one-shot is dropped", "the one-shot is retried"),
    ],
    ids=["retried", "budget-spent"],
)
async def test_a_skipped_one_shot_logs_what_became_of_it(
    owner_gate, budget_left, happened, did_not, caplog
):
    _lookup_fails(owner_gate)
    args = _args(plan_lookup_retry_count=0 if budget_left else _MAX_PLAN_LOOKUP_RETRIES)
    session = MagicMock(
        archived_at=None,
        organization_id=None,
        team_id=None,
        session_id="session-1",
        expert_id=None,
    )
    session.metadata.llm_auth_provider = "platform"
    with (
        patch(f"{_SCHEDULER_PATH}.get_chat_session", AsyncMock(return_value=session)),
        patch(f"{_SCHEDULER_PATH}.schedule_turn", AsyncMock()),
        patch(f"{_SCHEDULER_PATH}.get_scheduler_client", return_value=AsyncMock()),
        caplog.at_level(logging.INFO, logger=_SCHEDULER_PATH),
    ):
        await _execute_copilot_turn(**args.model_dump(mode="json"))

    assert happened in caplog.text
    assert did_not not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("give_up", ["exhausted", "scheduler-down"])
async def test_a_one_shot_retry_that_gives_up_switches_its_routine_off(give_up):
    """The retry's own schedule_id is new to the routine's row, so it has to
    carry the one the row holds, or the routine stays on with nothing behind it."""
    args = _args(
        schedule_id="sched-retry",
        routine_id="routine-1",
        routine_schedule_id="sched-0",
        plan_lookup_retry_count=(
            _MAX_PLAN_LOOKUP_RETRIES if give_up == "exhausted" else 0
        ),
    )
    scheduler_client = AsyncMock()
    scheduler_client.add_copilot_turn_schedule.side_effect = RuntimeError("down")
    store = MagicMock(mark_routine_unscheduled=AsyncMock())
    with (
        patch(f"{_SCHEDULER_PATH}.get_scheduler_client", return_value=scheduler_client),
        patch(f"{_SCHEDULER_PATH}.experts_db", return_value=store),
    ):
        await _reschedule_one_shot_after_plan_unreadable(args)

    store.mark_routine_unscheduled.assert_awaited_once_with(
        "routine-1", "sched-0", job_permissions=None
    )


@pytest.mark.parametrize("name", ["", " ", "\t\n", "\u2003"])
def test_graph_schedule_rejects_blank_names_before_validation_or_persistence(name):
    scheduler = Scheduler(register_system_tasks=False)
    with (
        patch(f"{_SCHEDULER_PATH}.run_async") as run,
        patch.object(scheduler, "_persist_schedule") as persist,
        pytest.raises(ValueError, match="at least 1 character"),
    ):
        scheduler.add_graph_execution_schedule(
            user_id="user-1",
            graph_id="graph-1",
            graph_version=1,
            cron="0 9 * * *",
            input_data={},
            input_credentials={},
            name=name,
        )
    run.assert_not_called()
    persist.assert_not_called()


@pytest.mark.parametrize(
    "existing, registered",
    [
        (None, True),
        (CronTrigger(hour=0, minute=5, timezone=ZoneInfo("UTC")), False),
        (CronTrigger(hour=3, minute=0, timezone=ZoneInfo("UTC")), True),
    ],
    ids=["missing", "unchanged", "changed"],
)
def test_an_unchanged_no_plan_report_job_keeps_its_overdue_run(
    set_platform_payment, existing, registered
):
    set_platform_payment(True)
    sched = Scheduler.__new__(Scheduler)
    sched.scheduler = MagicMock()
    sched.scheduler.get_job.return_value = existing and MagicMock(trigger=existing)

    Scheduler._register_no_plan_activity_report(sched)

    assert sched.scheduler.add_job.called == registered


class TestPostHogLifecycleSweepRegistration:
    """An unchanged daily sweep job is left alone, so a restart after 04:15
    can't push that day's overdue run to tomorrow."""

    def _register(self, existing=None) -> MagicMock:
        sched = Scheduler.__new__(Scheduler)
        sched.scheduler = MagicMock()
        sched.scheduler.get_job.return_value = existing
        Scheduler._register_posthog_lifecycle_sweep(sched)
        return sched.scheduler.add_job

    def test_registers_the_daily_cron_when_missing(self):
        add_job = self._register()

        add_job.assert_called_once()
        assert add_job.call_args.kwargs["id"] == "sync_posthog_lifecycles"
        assert "hour='4', minute='15'" in str(add_job.call_args.args[1])

    def test_leaves_an_unchanged_job_alone(self):
        existing = MagicMock(trigger=CronTrigger.from_crontab("15 4 * * *"))

        self._register(existing=existing).assert_not_called()

    def test_replaces_a_job_whose_schedule_changed(self):
        existing = MagicMock(trigger=CronTrigger.from_crontab("0 3 * * *"))

        self._register(existing=existing).assert_called_once()

    def test_morning_briefing_stays_an_rpc_endpoint(self):
        # The sweep registrar sits next to it; the @expose must stay on the
        # RPC method, not slide onto the private helper.
        assert getattr(Scheduler.add_morning_briefing_schedule, EXPOSED_FLAG, False)
        assert not getattr(
            Scheduler._register_posthog_lifecycle_sweep, EXPOSED_FLAG, False
        )


class TestScheduleListCache:
    """One jobstore read per cache miss, and no caller waits a scan while an
    expired list can answer it. Both cached reads share the logic, so every
    test runs against each."""

    @pytest.fixture(params=["all", "active"])
    def cache(self, request, monkeypatch: pytest.MonkeyPatch):
        sched = Scheduler(register_system_tasks=False)
        sched.scheduler = MagicMock()
        sched._execution_jobstore = MagicMock()
        fetch = _GatedFetch()
        if request.param == "all":
            sched.scheduler.get_jobs = fetch
            read = sched._get_jobs_cached
        else:
            sched._execution_jobstore._get_jobs = fetch
            read = sched._get_active_jobs_cached
        # Every list expires the moment it is cached, so each read after the
        # first is an expired one.
        monkeypatch.setattr(Scheduler, "_JOBS_CACHE_TTL_S", 0.0)
        monkeypatch.setattr(Scheduler, "_jobs_cache_lock", _CountingLock())
        yield sched, read, fetch
        fetch.release_all()

    def test_eight_misses_run_one_query(self, cache):
        sched, read, fetch = cache
        results = _read_concurrently(read, fetch, callers=8)

        assert fetch.calls == 1
        assert all(r is results[0] for r in results)

    def test_a_failed_query_fails_every_waiter_once(self, cache):
        sched, read, fetch = cache
        fetch.fail_with = RuntimeError("QueuePool limit reached")

        results = _read_concurrently(read, fetch, callers=8)

        assert fetch.calls == 1
        assert all(isinstance(r, RuntimeError) for r in results)

    def test_an_expired_list_is_served_while_one_refresh_runs(self, cache):
        sched, read, fetch = cache
        fetch.release(1)
        old = read()

        assert _within(read) is old  # starts the refresh, does not wait for it
        fetch.wait_for_calls(2)
        assert _within(read) is old
        assert fetch.calls == 2

        fetch.release(2)
        _join_refreshes()
        assert _within(read) == ["list-2"]

    def test_a_failed_refresh_keeps_the_old_list_and_retries(self, cache):
        sched, read, fetch = cache
        fetch.release(1)
        old = read()
        fetch.fail_with = RuntimeError("database timeout")

        assert _within(read) is old
        fetch.release(2)
        _join_refreshes()
        assert _within(read) is old  # and starts refresh #3: #2 did not wedge it
        fetch.wait_for_calls(3)

    def test_an_invalidation_is_never_answered_from_the_old_list(self, cache):
        sched, read, fetch = cache
        fetch.release(1)
        old = read()
        assert _within(read) is old
        fetch.wait_for_calls(2)  # refresh #2 started before the write

        sched._invalidate_jobs_cache()
        after = _start(read)
        fetch.wait_for_calls(3)  # a fresh read, not a wait on refresh #2
        assert after.is_alive()

        fetch.release(3)
        assert after.result() == ["list-3"]
        fetch.release(2)
        _join_refreshes()
        # Refresh #2 read before the write, so it must not land in the cache.
        assert _within(read) == ["list-3"]

    def test_a_failing_gauge_update_still_answers_the_waiters(self, monkeypatch):
        sched = Scheduler(register_system_tasks=False)
        sched._execution_jobstore = MagicMock()
        fetch = sched._execution_jobstore._get_jobs = _GatedFetch()
        monkeypatch.setattr(Scheduler, "_jobs_cache_lock", _CountingLock())
        monkeypatch.setattr(
            f"{_SCHEDULER_PATH}.SCHEDULER_JOBS.labels",
            MagicMock(side_effect=RuntimeError("registry")),
        )

        results = _read_concurrently(sched._get_active_jobs_cached, fetch, callers=8)

        assert fetch.calls == 1
        assert sum(isinstance(r, RuntimeError) for r in results) == 1  # the fetcher
        assert [r for r in results if isinstance(r, list)] == [["list-1"]] * 7


# ── stopped before `run_service` started the APScheduler ───────────────────


@pytest.mark.parametrize(
    "built", [False, True], ids=["not built", "built, not started"]
)
def test_cleanup_of_a_scheduler_stopped_before_run_service_finishes_the_chain(
    monkeypatch: pytest.MonkeyPatch, mocker, built: bool
):
    monkeypatch.setattr(scheduler_module, "_event_loop", None)
    monkeypatch.setattr(scheduler_module, "_event_loop_thread", None)
    process_cleanup = mocker.patch.object(AppProcess, "cleanup")
    service = Scheduler(register_system_tasks=False)
    if built:
        service.scheduler = BackgroundScheduler()

    service.cleanup()

    process_cleanup.assert_called_once_with()


async def test_a_scheduler_before_run_service_reports_itself_initializing():
    with pytest.raises(UnhealthyServiceError, match="initializing"):
        await Scheduler(register_system_tasks=False).health_check()


class _GatedFetch:
    """A jobstore read that counts its calls and holds each until released."""

    def __init__(self) -> None:
        self.calls = 0
        self.fail_with: Exception | None = None
        self._lock = threading.Lock()
        self._gates: dict[int, threading.Event] = {}

    def __call__(self, *_args, **_kwargs) -> list[str]:
        with self._lock:
            self.calls += 1
            call = self.calls
            failure = self.fail_with
        self._gate(call).wait(timeout=10)
        if failure is not None:
            raise failure
        return [f"list-{call}"]

    def release(self, call: int) -> None:
        self._gate(call).set()

    def release_all(self) -> None:
        for call in range(1, self.calls + 2):
            self.release(call)

    def wait_for_calls(self, count: int) -> None:
        _wait_until(lambda: self.calls >= count)

    def _gate(self, call: int) -> threading.Event:
        with self._lock:
            return self._gates.setdefault(call, threading.Event())


class _CountingLock:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.acquired = 0

    def __enter__(self) -> "_CountingLock":
        self._lock.acquire()
        self.acquired += 1
        return self

    def __exit__(self, *_exc) -> None:
        self._lock.release()


class _Call(threading.Thread):
    def __init__(self, fn) -> None:
        super().__init__(daemon=True)
        self._fn = fn
        self._outcome: object = None

    def run(self) -> None:
        try:
            self._outcome = self._fn()
        except Exception as e:
            self._outcome = e

    def result(self, timeout: float = 5.0) -> object:
        self.join(timeout)
        assert not self.is_alive(), "the read is still waiting"
        return self._outcome


def _start(fn) -> _Call:
    call = _Call(fn)
    call.start()
    return call


def _within(fn, timeout: float = 2.0) -> object:
    return _start(fn).result(timeout)


def _read_concurrently(read, fetch: _GatedFetch, callers: int) -> list[object]:
    lock = Scheduler._jobs_cache_lock
    assert isinstance(lock, _CountingLock)
    calls = [_start(read) for _ in range(callers)]
    # Each caller takes the lock once to check the cache; the fetcher's
    # write-back is held behind the gate, so this counts arrivals only.
    _wait_until(lambda: lock.acquired >= callers)
    fetch.release_all()
    return [call.result() for call in calls]


def _join_refreshes() -> None:
    for thread in threading.enumerate():
        if thread.name == "ScheduleListRefresh":
            thread.join(timeout=5)
            assert not thread.is_alive(), "a background refresh is still running"


def _wait_until(condition, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)
