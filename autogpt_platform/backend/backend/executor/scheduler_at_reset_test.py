"""The scheduler's side of resume and send at the budget reset: the job's
id and shape, and what a due one does (``copilot/at_reset.py`` decides)."""

import asyncio
import logging
import threading
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from apscheduler.jobstores.memory import MemoryJobStore
from apscheduler.schedulers.background import BackgroundScheduler
from redis.exceptions import ConnectionError as RedisConnectionError

from backend.copilot.active_turns import ConcurrentTurnLimitError
from backend.copilot.at_reset import at_reset_schedule_id, reset_jitter_seconds
from backend.copilot.at_reset_lock import at_reset_job_lock
from backend.copilot.at_reset_lock_fixtures import FakeAtResetRedis, FakeTransaction
from backend.copilot.continuation import RESUMED_AT_RESET_NOTE
from backend.copilot.db import PaginatedMessages
from backend.copilot.executor.utils import ScheduledTurnOrigin
from backend.copilot.limit_tracking import LimitReading
from backend.copilot.model import ChatMessage, ChatSessionInfo, ChatSessionMetadata
from backend.copilot.rate_limit import (
    CoPilotUsageStatus,
    RateLimitExceeded,
    SubscriptionTier,
    UsageWindow,
)
from backend.executor.scheduler import (
    _MAX_AT_RESET_RETRIES,
    _MAX_EXPERT_PAUSED_WAITS,
    _MAX_PLAN_ENDED_WAITS,
    CopilotTurnJobArgs,
    Jobstores,
    Scheduler,
    _at_reset_cancelled_at,
    _execute_copilot_turn,
    _share_at_reset_cancel,
)

_SCHEDULER = "backend.executor.scheduler"
_AT_RESET = "backend.copilot.at_reset"
_LOCK = "backend.copilot.scheduler_write_lock"
# Only stops a hung test; a passing run ends at its own short deadline.
_HANG_SECONDS = 10
USER = "user-1"
SESSION = "0d3f7a52-61c4-4f0e-a8b2-9c1e5d7f3a64"
SET_AT = datetime(2026, 10, 14, 15, 0, tzinfo=UTC)
DAILY_RESET = datetime(2026, 10, 15, tzinfo=UTC)
WEEKLY_RESET = datetime(2026, 10, 19, tzinfo=UTC)


def _args(kind: str = "resume", **overrides) -> CopilotTurnJobArgs:
    payload = {
        "schedule_id": f"at-reset-{kind}-{SESSION}",
        "user_id": USER,
        "session_id": SESSION,
        "message": "also check the invoices" if kind == "send" else "Resume.",
        "run_at": SET_AT + timedelta(hours=9),
        "user_timezone": "UTC",
        "purpose": kind,
        "created_at": SET_AT,
        **overrides,
    }
    return CopilotTurnJobArgs.model_validate(payload)


def _chat(*rows: ChatMessage, expert_id: str | None = None) -> PaginatedMessages:
    session = ChatSessionInfo(
        session_id=SESSION,
        user_id=USER,
        usage=[],
        started_at=SET_AT - timedelta(hours=1),
        updated_at=SET_AT,
        expert_id=expert_id,
        metadata=ChatSessionMetadata(llm_auth_provider="platform"),
    )
    return PaginatedMessages(
        messages=list(rows), has_more=False, oldest_sequence=0, session=session
    )


async def _fire(args: CopilotTurnJobArgs) -> None:
    await _execute_copilot_turn(**args.model_dump(mode="json"))


@pytest.fixture(autouse=True)
def no_cancels():
    """Each replica also remembers cancels itself: no test sees another's."""
    with patch.dict(f"{_SCHEDULER}._at_reset_cancels", clear=True):
        yield


@pytest.fixture(autouse=True)
def shared_redis():
    """Redis as every replica sees it: each chat's job lock, and the cancels."""
    redis = FakeAtResetRedis()
    with (
        patch(f"{_SCHEDULER}.get_redis_async", AsyncMock(return_value=redis)),
        patch(f"{_LOCK}.get_redis_async", AsyncMock(return_value=redis)),
    ):
        yield redis


@pytest.fixture
def fire_env():
    """A due at-reset turn on an idle, platform-route chat with budget left."""
    store = MagicMock(get_latest_user_message_in_session=AsyncMock(return_value=None))
    client = MagicMock(
        add_copilot_turn_schedule=AsyncMock(), delete_schedule=AsyncMock()
    )
    limits = (3_000_000, 6_000_000, SubscriptionTier.PRO)
    access = MagicMock(has_live_resource_access=AsyncMock(return_value=True))
    with (
        patch(f"{_SCHEDULER}.get_database_manager_async_client", return_value=access),
        patch(
            f"{_SCHEDULER}.load_at_reset_chat", AsyncMock(return_value=_chat())
        ) as load,
        patch(f"{_SCHEDULER}.schedule_turn", AsyncMock()) as dispatch,
        patch(f"{_SCHEDULER}.get_scheduler_client", return_value=client) as factory,
        patch(f"{_AT_RESET}.chat_db", return_value=store),
        patch(f"{_AT_RESET}.is_turn_in_flight", AsyncMock(return_value=False)) as busy,
        patch(f"{_AT_RESET}.get_global_rate_limits", AsyncMock(return_value=limits)),
        patch(f"{_AT_RESET}.check_rate_limit", AsyncMock()) as gate,
        patch(f"{_AT_RESET}.get_usage_status", AsyncMock()) as usage,
    ):
        yield SimpleNamespace(
            access=access.has_live_resource_access,
            load=load,
            dispatch=dispatch,
            client=client,
            factory=factory,
            busy=busy,
            gate=gate,
            usage=usage,
        )


@pytest.mark.asyncio
async def test_at_reset_refuses_revoked_saved_scope_without_moving_it(fire_env):
    fire_env.access.return_value = False
    await _fire(_args("send"))
    fire_env.dispatch.assert_not_awaited()
    fire_env.access.assert_awaited_once_with(USER, None, None, "execute")
    retried = fire_env.client.add_copilot_turn_schedule.await_args.kwargs
    assert retried["organization_id"] is None
    assert retried["team_id"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["user_id", "organization_id", "team_id"])
async def test_at_reset_refuses_a_chat_outside_saved_scope(fire_env, field):
    setattr(fire_env.load.return_value.session, field, "foreign")
    await _fire(_args("send"))
    fire_env.dispatch.assert_not_awaited()
    fire_env.access.assert_not_awaited()


@pytest.fixture
def live_scheduler():
    """The service over an in-memory jobstore, paused so nothing fires, with
    the event loop its handlers hand their async work to."""
    loop = asyncio.new_event_loop()
    loop_thread = threading.Thread(target=loop.run_forever, daemon=True)
    loop_thread.start()
    service = Scheduler(register_system_tasks=False)
    service.scheduler = BackgroundScheduler(
        jobstores={Jobstores.EXECUTION.value: MemoryJobStore()}
    )
    service.scheduler.start(paused=True)
    with patch(f"{_SCHEDULER}._event_loop", loop):
        yield service
    service.scheduler.shutdown(wait=False)
    loop.call_soon_threadsafe(loop.stop)
    loop_thread.join()
    loop.close()


def test_a_row_from_before_the_field_loads_as_a_followup():
    legacy = CopilotTurnJobArgs.model_validate(
        {"user_id": USER, "session_id": SESSION, "message": "check CI"}
    )
    assert legacy.purpose == "followup"
    assert legacy.created_at is None
    roundtrip = CopilotTurnJobArgs.model_validate(_args("send").model_dump(mode="json"))
    assert roundtrip.purpose == "send"
    assert roundtrip.created_at == SET_AT


def test_an_at_reset_job_is_named_for_what_it_does_and_not_recorded():
    service = Scheduler(register_system_tasks=False)
    job = MagicMock(id="job", next_run_time=None)
    job.name = "job"
    with (
        patch.object(service, "_persist_schedule", return_value=job) as persist,
        patch("backend.executor.schedule_events.record_schedule_created") as record,
    ):
        service.add_copilot_turn_schedule(
            user_id=USER,
            session_id=SESSION,
            message="Resume.",
            run_at=SET_AT,
            user_timezone="UTC",
            purpose="resume",
            schedule_id=at_reset_schedule_id("resume", SESSION),
        )
        record.assert_not_called()
        service.add_copilot_turn_schedule(
            user_id=USER, session_id=SESSION, message="check CI", run_at=SET_AT
        )
        record.assert_called_once()
    at_reset, followup = (c.kwargs for c in persist.call_args_list)
    assert at_reset["job_args"].schedule_id == f"at-reset-resume-{SESSION}"
    assert at_reset["job_args"].purpose == "resume"
    assert at_reset["job_args"].created_at is not None
    assert at_reset["name"] == "Resume when the budget resets"
    assert followup["job_args"].purpose == "followup"
    assert followup["job_args"].schedule_id != at_reset["job_args"].schedule_id


def test_setting_it_again_replaces_the_earlier_job(live_scheduler):
    job_id = at_reset_schedule_id("send", SESSION)
    first = datetime.now(UTC) + timedelta(hours=3)
    for run_at, message in ((first, "draft"), (first + timedelta(days=1), "final")):
        live_scheduler.add_copilot_turn_schedule(
            user_id=USER,
            session_id=SESSION,
            message=message,
            run_at=run_at,
            user_timezone="UTC",
            purpose="send",
            schedule_id=job_id,
        )
    jobs = live_scheduler.scheduler.get_jobs(jobstore=Jobstores.EXECUTION.value)
    assert [job.id for job in jobs] == [job_id]
    assert jobs[0].kwargs["message"] == "final"
    assert jobs[0].next_run_time == first + timedelta(days=1)


def test_cancel_leaves_the_jobs_schedule_index_row(live_scheduler):
    # A row with no job is skipped on read, while the chat's next turn at reset
    # reuses the id: deleting the row could hide a job set again meanwhile.
    live_scheduler._schedule_index = MagicMock()
    live_scheduler.add_copilot_turn_schedule(
        user_id=USER,
        session_id=SESSION,
        message="Resume.",
        run_at=datetime.now(UTC) + timedelta(hours=3),
        user_timezone="UTC",
        purpose="resume",
        schedule_id=at_reset_schedule_id("resume", SESSION),
    )

    assert live_scheduler.cancel_at_reset_turn(USER, SESSION, "resume") is True
    live_scheduler._schedule_index.delete_many.assert_not_called()


def test_cancel_removes_only_the_owners_job_and_is_idempotent(live_scheduler):
    live_scheduler.add_copilot_turn_schedule(
        user_id=USER,
        session_id=SESSION,
        message="Resume.",
        run_at=datetime.now(UTC) + timedelta(hours=3),
        user_timezone="UTC",
        purpose="resume",
        schedule_id=at_reset_schedule_id("resume", SESSION),
    )
    assert (
        live_scheduler.cancel_at_reset_turn("someone-else", SESSION, "resume") is False
    )
    assert live_scheduler.cancel_at_reset_turn(USER, SESSION, "send") is False
    assert live_scheduler.cancel_at_reset_turn(USER, SESSION, "resume") is True
    assert live_scheduler.scheduler.get_jobs(jobstore=Jobstores.EXECUTION.value) == []
    assert live_scheduler.cancel_at_reset_turn(USER, SESSION, "resume") is False


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["platform", "codex"])
@pytest.mark.parametrize("kind", ["send", "resume"])
async def test_one_in_an_org_whose_plan_ended_waits_for_the_renewal(
    fire_env, kind, route
):
    """Neither fired into the read-only organization (a chat on the person's
    own connection) nor dropped for the allowance the ended plan leaves (one
    on the platform's): put back under its own id an hour on, it fires at the
    first check after an admin renews the plan."""
    chat = _chat()
    chat.session.organization_id = "team-org"
    chat.session.team_id = "team-1"
    chat.session.metadata.llm_auth_provider = route
    fire_env.load.return_value = chat
    held = _args(kind, organization_id="team-org", team_id="team-1")
    ended = AsyncMock(return_value=True)

    with patch(f"{_SCHEDULER}.org_plan_has_ended", ended):
        await _fire(held)

        fire_env.dispatch.assert_not_awaited()
        ended.assert_awaited_once_with("team-org")
        put_back = fire_env.client.add_copilot_turn_schedule.await_args.kwargs
        assert put_back["schedule_id"] == held.schedule_id
        assert put_back["purpose"] == kind
        assert put_back["created_at"] == SET_AT
        assert put_back["plan_ended_wait_count"] == 1
        wait = put_back["run_at"] - datetime.now(UTC)
        assert timedelta(minutes=55) < wait <= timedelta(hours=1)

        ended.return_value = False  # the plan is renewed
        await _fire(held.model_copy(update={"plan_ended_wait_count": 1}))

    fire_env.dispatch.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "waits, put_back",
    [(_MAX_PLAN_ENDED_WAITS - 1, True), (_MAX_PLAN_ENDED_WAITS, False)],
    ids=["the-last-check-of-90-days", "after-90-days"],
)
async def test_a_hold_ends_after_90_days_of_hourly_checks(fire_env, waits, put_back):
    """A plan not renewed in 90 days drops the turn rather than checking
    forever; up to then each check puts it back."""
    chat = _chat()
    chat.session.organization_id = "team-org"
    chat.session.team_id = "team-1"
    fire_env.load.return_value = chat
    held = _args(
        "send",
        organization_id="team-org",
        team_id="team-1",
        plan_ended_wait_count=waits,
    )

    with patch(f"{_SCHEDULER}.org_plan_has_ended", AsyncMock(return_value=True)):
        await _fire(held)

    fire_env.dispatch.assert_not_awaited()
    assert fire_env.client.add_copilot_turn_schedule.await_count == int(put_back)


@pytest.mark.asyncio
async def test_a_plan_that_ends_again_after_its_renewal_holds_it_from_zero(fire_env):
    """A renewal starts the hold's 90 days over. Carried on, an earlier
    hold's checks would drop the turn that much sooner when the plan ends
    again."""
    chat = _chat()
    chat.session.organization_id = "team-org"
    chat.session.team_id = "team-1"
    fire_env.load.return_value = chat
    job = _args(
        "send", organization_id="team-org", team_id="team-1", plan_ended_wait_count=40
    )
    ended = AsyncMock(return_value=True)
    added = fire_env.client.add_copilot_turn_schedule

    with patch(f"{_SCHEDULER}.org_plan_has_ended", ended):
        await _fire(job)
        job = _as_put_back(job, added.await_args.kwargs)
        assert job.plan_ended_wait_count == 41

        ended.return_value = False  # staff renew the plan
        fire_env.busy.return_value = True  # its chat is busy: back in 5 minutes
        await _fire(job)
        job = _as_put_back(job, added.await_args.kwargs)

        ended.return_value = True  # the plan ends again
        fire_env.busy.return_value = False
        await _fire(job)

    fire_env.dispatch.assert_not_awaited()
    assert added.await_args.kwargs["plan_ended_wait_count"] == 1


def _as_put_back(job: CopilotTurnJobArgs, put_back: dict) -> CopilotTurnJobArgs:
    """*job* as its put-back added it again."""
    return job.model_copy(
        update={
            count: put_back[count]
            for count in ("cap_retry_count", "plan_ended_wait_count")
        }
    )


@pytest.mark.asyncio
async def test_a_resume_the_user_already_picked_up_is_dropped(fire_env):
    newer = ChatMessage(
        role="user", content="do this instead", created_at=SET_AT + timedelta(minutes=5)
    )
    fire_env.load.return_value = _chat(newer)
    await _fire(_args("resume"))
    fire_env.dispatch.assert_not_awaited()
    fire_env.client.add_copilot_turn_schedule.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kind, message, as_user",
    [
        ("resume", RESUMED_AT_RESET_NOTE, False),
        ("send", "also check the invoices", True),
    ],
    ids=["resume-fires-the-note-not-as-the-user", "send-fires-the-users-words"],
)
async def test_it_fires_into_its_chat(fire_env, kind, message, as_user):
    await _fire(_args(kind))
    sent = fire_env.dispatch.await_args.kwargs
    assert (sent["message"], sent["is_user_message"]) == (message, as_user)
    assert sent["session_id"] == SESSION
    assert sent["unattended"] is True
    assert sent["llm_auth_provider"] == "platform"
    assert sent["scheduled"] == ScheduledTurnOrigin(
        schedule_id=f"at-reset-{kind}-{SESSION}", purpose=kind
    )


@pytest.mark.asyncio
async def test_a_busy_chat_puts_it_back_in_five_minutes_under_its_own_id(fire_env):
    fire_env.busy.return_value = True
    before = datetime.now(UTC)
    await _fire(_args("send", cap_retry_count=2))
    fire_env.dispatch.assert_not_awaited()
    readded = fire_env.client.add_copilot_turn_schedule.await_args.kwargs
    assert readded["schedule_id"] == f"at-reset-send-{SESSION}"
    assert readded["purpose"] == "send"
    assert readded["message"] == "also check the invoices"
    assert readded["created_at"] == SET_AT
    assert readded["cap_retry_count"] == 3
    assert timedelta(minutes=5) <= readded["run_at"] - before < timedelta(minutes=6)


@pytest.mark.asyncio
async def test_a_put_back_lost_in_transit_is_repeated(fire_env):
    # Dropped, it would lose the user's turn; under its own id it is safe to
    # repeat on a connection the scheduler had just closed.
    fire_env.busy.return_value = True
    await _fire(_args("send"))
    fire_env.client.add_copilot_turn_schedule.assert_awaited_once()
    fire_env.factory.assert_called_once_with(should_retry=True)


@pytest.mark.asyncio
async def test_retries_are_bounded(fire_env):
    fire_env.busy.return_value = True
    await _fire(_args("send", cap_retry_count=_MAX_AT_RESET_RETRIES))
    fire_env.client.add_copilot_turn_schedule.assert_not_awaited()


@pytest.mark.asyncio
async def test_still_out_of_budget_moves_it_to_the_next_reset(fire_env):
    fire_env.gate.side_effect = RateLimitExceeded("daily", DAILY_RESET)
    fire_env.usage.return_value = CoPilotUsageStatus(
        daily=UsageWindow(used=3_000_000, limit=3_000_000, resets_at=DAILY_RESET),
        weekly=UsageWindow(used=0, limit=6_000_000, resets_at=WEEKLY_RESET),
        tier=SubscriptionTier.PRO,
    )
    await _fire(_args("resume", cap_retry_count=4))
    fire_env.dispatch.assert_not_awaited()
    moved = fire_env.client.add_copilot_turn_schedule.await_args.kwargs
    jitter = timedelta(seconds=reset_jitter_seconds(SESSION))
    assert moved["run_at"] == DAILY_RESET + timedelta(seconds=180) + jitter
    assert moved["schedule_id"] == f"at-reset-resume-{SESSION}"
    assert moved["cap_retry_count"] == 0


@pytest.mark.asyncio
async def test_still_out_of_budget_is_sent_to_posthog_as_queued(
    fire_env, chat_blocked_events
):
    fire_env.gate.side_effect = RateLimitExceeded(
        "daily", DAILY_RESET, reading=LimitReading(tier="PRO", used=3.0, cap=3.0)
    )
    fire_env.usage.return_value = CoPilotUsageStatus(
        daily=UsageWindow(used=3_000_000, limit=3_000_000, resets_at=DAILY_RESET),
        weekly=UsageWindow(used=0, limit=6_000_000, resets_at=WEEKLY_RESET),
        tier=SubscriptionTier.PRO,
    )
    await _fire(_args("send"))
    moved = fire_env.client.add_copilot_turn_schedule.await_args.kwargs
    (event,) = chat_blocked_events
    assert event == {
        "distinct_id": "user-1",
        "reason": "usage_limit",
        "limit": "daily",
        "outcome": "queued",
        "surface": "schedule",
        "tier": "PRO",
        "used": 3.0,
        "cap": 3.0,
        # When the window refills, not the later, jittered time it fires.
        "resets_at": DAILY_RESET.isoformat(),
    }
    assert moved["run_at"] > DAILY_RESET


@pytest.mark.asyncio
async def test_an_allowance_that_never_refills_is_sent_as_refused(
    fire_env, chat_blocked_events
):
    with (
        patch(
            f"{_AT_RESET}.get_global_rate_limits",
            AsyncMock(return_value=(0, 0, SubscriptionTier.NO_TIER)),
        ),
        patch(
            "backend.copilot.rate_limit.get_ready_usage_state",
            AsyncMock(return_value=MagicMock(tier=SubscriptionTier.TRIAL)),
        ),
    ):
        await _fire(_args("send"))
    fire_env.dispatch.assert_not_awaited()
    (event,) = chat_blocked_events
    assert (event["limit"], event["outcome"], event["cap"], event["resets_at"]) == (
        "trial",
        "refused",
        0.0,
        None,
    )


@pytest.mark.asyncio
async def test_a_spent_trial_is_sent_as_refused_with_its_reading(
    fire_env, chat_blocked_events
):
    reading = LimitReading(tier="TRIAL", used=5.0, cap=5.0)
    fire_env.gate.side_effect = RateLimitExceeded(
        "trial", WEEKLY_RESET, reading=reading
    )
    with (
        patch(
            f"{_AT_RESET}.get_global_rate_limits",
            AsyncMock(return_value=(3_000_000, 6_000_000, SubscriptionTier.TRIAL)),
        ),
        patch(f"{_AT_RESET}._trial_allowance_spent", AsyncMock(return_value=True)),
    ):
        await _fire(_args("send"))
    fire_env.dispatch.assert_not_awaited()
    (event,) = chat_blocked_events
    assert (event["limit"], event["outcome"], event["resets_at"]) == (
        "trial",
        "refused",
        None,
    )
    assert (event["tier"], event["used"], event["cap"]) == ("TRIAL", 5.0, 5.0)


@pytest.mark.asyncio
async def test_a_refused_dispatch_puts_it_back(fire_env, chat_blocked_events):
    fire_env.dispatch.side_effect = ConcurrentTurnLimitError("cap", cap=5)
    await _fire(_args("send"))
    readded = fire_env.client.add_copilot_turn_schedule.await_args.kwargs
    assert readded["purpose"] == "send"
    assert readded["cap_retry_count"] == 1
    assert [(e["limit"], e["outcome"], e["cap"]) for e in chat_blocked_events] == [
        ("concurrency", "refused", 5)
    ]


@pytest.mark.asyncio
async def test_a_membership_that_cannot_be_read_puts_it_back(fire_env):
    fire_env.access.side_effect = RuntimeError("database manager unavailable")
    fire_env.load.return_value.session.organization_id = "org-sched"
    fire_env.load.return_value.session.team_id = "team-sched"
    await _fire(_args("send", organization_id="org-sched", team_id="team-sched"))
    fire_env.dispatch.assert_not_awaited()
    readded = fire_env.client.add_copilot_turn_schedule.await_args.kwargs
    assert (readded["purpose"], readded["cap_retry_count"]) == ("send", 1)


@pytest.mark.asyncio
async def test_a_turn_that_fires_sends_nothing(fire_env, chat_blocked_events):
    await _fire(_args("send"))
    fire_env.dispatch.assert_awaited_once()
    assert chat_blocked_events == []


@pytest.mark.asyncio
@pytest.mark.parametrize("chat", [None, _chat(expert_id="expert-2")])
async def test_a_gone_or_rescoped_chat_removes_the_job(fire_env, chat):
    fire_env.load.return_value = chat
    await _fire(_args("resume"))
    fire_env.dispatch.assert_not_awaited()
    fire_env.client.delete_schedule.assert_awaited_once_with(
        schedule_id=f"at-reset-resume-{SESSION}", user_id=USER
    )


@pytest.mark.asyncio
async def test_an_unreadable_expert_puts_it_back_as_itself(fire_env):
    fire_env.load.return_value = _chat(expert_id="expert-1")
    with patch(
        f"{_SCHEDULER}._expert_scope_status", AsyncMock(return_value="unavailable")
    ):
        await _fire(_args("resume", expert_id="expert-1"))
    readded = fire_env.client.add_copilot_turn_schedule.await_args.kwargs
    assert readded["purpose"] == "resume"
    assert readded["schedule_id"] == f"at-reset-resume-{SESSION}"
    assert readded["expert_id"] == "expert-1"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["resume", "send"])
async def test_one_on_a_paused_expert_waits_for_the_resume(fire_env, kind):
    """APScheduler drops the job once it fires, so skipped while its expert
    is paused it would be lost for good. Put back under its own id an hour
    on, it fires at the first check after the expert is resumed."""
    fire_env.load.return_value = _chat(expert_id="expert-1")
    held = _args(kind, expert_id="expert-1")
    status = AsyncMock(return_value="paused")

    with patch(f"{_SCHEDULER}._expert_scope_status", status):
        await _fire(held)

        fire_env.dispatch.assert_not_awaited()
        fire_env.client.delete_schedule.assert_not_awaited()
        put_back = fire_env.client.add_copilot_turn_schedule.await_args.kwargs
        assert put_back["schedule_id"] == held.schedule_id
        assert put_back["purpose"] == kind
        assert put_back["created_at"] == SET_AT
        assert put_back["expert_id"] == "expert-1"
        assert put_back["expert_paused_wait_count"] == 1
        assert put_back["cap_retry_count"] == 0
        wait = put_back["run_at"] - datetime.now(UTC)
        assert timedelta(minutes=55) < wait <= timedelta(hours=1)

        status.return_value = "active"  # the expert is resumed
        await _fire(held.model_copy(update={"expert_paused_wait_count": 1}))

    fire_env.dispatch.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "waits, put_back",
    [(_MAX_EXPERT_PAUSED_WAITS - 1, True), (_MAX_EXPERT_PAUSED_WAITS, False)],
    ids=["the-last-check-of-90-days", "after-90-days"],
)
async def test_a_paused_expert_hold_ends_after_90_days_of_hourly_checks(
    fire_env, waits, put_back
):
    """An expert not resumed in 90 days drops the turn rather than checking
    forever; up to then each check puts it back."""
    fire_env.load.return_value = _chat(expert_id="expert-1")
    held = _args("send", expert_id="expert-1", expert_paused_wait_count=waits)

    with patch(f"{_SCHEDULER}._expert_scope_status", AsyncMock(return_value="paused")):
        await _fire(held)

    fire_env.dispatch.assert_not_awaited()
    assert fire_env.client.add_copilot_turn_schedule.await_count == int(put_back)


@pytest.mark.asyncio
async def test_an_expert_paused_again_after_its_resume_holds_it_from_zero(fire_env):
    """A resume starts the hold's 90 days over: a turn the active expert's
    ended plan puts back carries no count from the earlier pause."""
    chat = _chat(expert_id="expert-1")
    chat.session.organization_id = "team-org"
    chat.session.team_id = "team-1"
    fire_env.load.return_value = chat
    job = _args(
        "send",
        expert_id="expert-1",
        organization_id="team-org",
        team_id="team-1",
        expert_paused_wait_count=40,
    )

    with (
        patch(f"{_SCHEDULER}._expert_scope_status", AsyncMock(return_value="active")),
        patch(f"{_SCHEDULER}.org_plan_has_ended", AsyncMock(return_value=True)),
    ):
        await _fire(job)

    fire_env.dispatch.assert_not_awaited()
    put_back = fire_env.client.add_copilot_turn_schedule.await_args.kwargs
    assert put_back["plan_ended_wait_count"] == 1
    assert put_back["expert_paused_wait_count"] == 0


@pytest.mark.asyncio
async def test_one_on_an_archived_expert_is_skipped_as_before(fire_env):
    """Archive is left as it was: an expert reset archives its chats, which
    removes their turns, and an archived expert takes no new schedule."""
    fire_env.load.return_value = _chat(expert_id="expert-1")

    with patch(
        f"{_SCHEDULER}._expert_scope_status", AsyncMock(return_value="archived")
    ):
        await _fire(_args("resume", expert_id="expert-1"))

    fire_env.dispatch.assert_not_awaited()
    fire_env.client.add_copilot_turn_schedule.assert_not_awaited()
    fire_env.client.delete_schedule.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["resume", "send"])
async def test_an_at_reset_turn_into_an_archived_chat_retires(fire_env, kind):
    """Resetting an expert archives its chats; a resume or send set before
    the reset must not dispatch into one."""
    archived = _chat()
    archived.session.archived_at = SET_AT
    fire_env.load.return_value = archived

    await _fire(_args(kind))

    fire_env.dispatch.assert_not_awaited()
    fire_env.client.delete_schedule.assert_awaited_once()


@pytest.mark.asyncio
async def test_followups_keep_their_own_path(fire_env):
    followup = CopilotTurnJobArgs(
        schedule_id="sched-1", user_id=USER, session_id=SESSION, message="check CI"
    )
    # A follow-up fires only while its owner still has live access to the
    # chat's org/team, and only into a chat still in the job's scope.
    rpc = MagicMock(has_live_resource_access=AsyncMock(return_value=True))
    with (
        patch(
            f"{_SCHEDULER}.get_chat_session",
            AsyncMock(
                return_value=MagicMock(
                    archived_at=None, expert_id=None, organization_id=None, team_id=None
                )
            ),
        ),
        patch(f"{_SCHEDULER}.get_database_manager_async_client", return_value=rpc),
        patch(
            f"{_SCHEDULER}.get_chat_session_metadata",
            AsyncMock(
                return_value=MagicMock(
                    archived_at=None, expert_id=None, organization_id=None, team_id=None
                )
            ),
        ),
    ):
        await _fire(followup)
    fire_env.load.assert_not_awaited()
    assert fire_env.dispatch.await_args.kwargs["message"] == "check CI"


@pytest.mark.asyncio
async def test_a_job_cancelled_while_it_runs_neither_fires_nor_comes_back(
    fire_env, live_scheduler
):
    # The cancel finds no job (it is out of the store while it runs) but is
    # remembered, so the run that was deciding stands down either way.
    assert live_scheduler.cancel_at_reset_turn(USER, SESSION, "send") is False
    await _fire(_args("send", created_at=datetime.now(UTC) - timedelta(minutes=1)))
    fire_env.dispatch.assert_not_awaited()

    fire_env.busy.return_value = True
    await _fire(_args("send", created_at=datetime.now(UTC) - timedelta(minutes=1)))
    fire_env.client.add_copilot_turn_schedule.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_send_set_again_after_a_cancel_still_fires(fire_env, live_scheduler):
    live_scheduler.cancel_at_reset_turn(USER, SESSION, "send")
    await _fire(_args("send", created_at=datetime.now(UTC) + timedelta(seconds=1)))
    fire_env.dispatch.assert_awaited_once()


def _cancel_on_another_replica(service: Scheduler) -> None:
    """A cancel taken by a replica other than the one running the job: that
    replica's own memory of it stays there, and only Redis is shared."""
    with patch.dict(f"{_SCHEDULER}._at_reset_cancels", clear=True):
        service.cancel_at_reset_turn(USER, SESSION, "send")


def test_a_cancel_is_kept_in_redis_for_two_hours(live_scheduler, shared_redis):
    before = datetime.now(UTC)
    assert live_scheduler.cancel_at_reset_turn(USER, SESSION, "send") is False
    key = f"copilot:at_reset_cancel:at-reset-send-{SESSION}"
    micros = shared_redis.scores[key]["cancelled_at"]
    assert datetime(1970, 1, 1, tzinfo=UTC) + timedelta(microseconds=micros) >= before
    assert shared_redis.expiries[key] == timedelta(hours=2)


@pytest.mark.asyncio
async def test_a_cancel_written_late_never_moves_the_time_back():
    # A write that stalled can land after a newer cancel on another replica.
    # The newer time has to stand, or a send set between the two would fire.
    job = at_reset_schedule_id("send", SESSION)
    newer = datetime.now(UTC)
    await _share_at_reset_cancel(job, newer)
    await _share_at_reset_cancel(job, newer - timedelta(seconds=30))
    assert await _at_reset_cancelled_at(job) == newer


@pytest.mark.asyncio
async def test_a_redis_that_never_answers_leaves_this_replicas_own_cancels(
    shared_redis,
):
    job = at_reset_schedule_id("send", SESSION)
    here = datetime.now(UTC)

    async def never_answers(*_: object) -> None:
        await asyncio.Event().wait()

    with (
        patch.dict(f"{_SCHEDULER}._at_reset_cancels", {job: here}),
        patch(f"{_SCHEDULER}._AT_RESET_CANCEL_SHARE_TIMEOUT_SECONDS", 0.05),
        patch.object(shared_redis, "zscore", never_answers),
    ):
        assert (
            await asyncio.wait_for(_at_reset_cancelled_at(job), _HANG_SECONDS) == here
        )


@pytest.mark.asyncio
async def test_a_cancel_redis_never_takes_gives_up_by_itself():
    # Its waiter in the request thread gives up too, but the write itself
    # must not linger and land late.
    never = asyncio.Event()
    # Its own deadline raises inside; this test's guard would raise out of
    # the `async with` instead, past `pytest.raises`.
    async with asyncio.timeout(_HANG_SECONDS):
        with (
            patch(f"{_SCHEDULER}._AT_RESET_CANCEL_SHARE_TIMEOUT_SECONDS", 0.05),
            patch.object(FakeTransaction, "execute", AsyncMock(side_effect=never.wait)),
            pytest.raises(TimeoutError),
        ):
            await _share_at_reset_cancel(
                at_reset_schedule_id("send", SESSION), datetime.now(UTC)
            )


@pytest.mark.asyncio
async def test_a_cancel_on_another_replica_stops_the_job_firing(
    fire_env, live_scheduler
):
    _cancel_on_another_replica(live_scheduler)
    await _fire(_args("send", created_at=datetime.now(UTC) - timedelta(minutes=1)))
    fire_env.dispatch.assert_not_awaited()
    fire_env.client.add_copilot_turn_schedule.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_cancel_on_another_replica_keeps_the_job_from_being_put_back(
    fire_env, live_scheduler
):
    # The user cancels while the queue turns the send away: the cancel finds
    # no job to remove, so only the put-back's own check can stop it.
    def refused_as_the_user_cancels(**_):
        _cancel_on_another_replica(live_scheduler)
        raise ConcurrentTurnLimitError("cap")

    fire_env.dispatch.side_effect = refused_as_the_user_cancels
    await _fire(_args("send", created_at=datetime.now(UTC) - timedelta(minutes=1)))
    fire_env.client.add_copilot_turn_schedule.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_send_set_again_after_a_cancel_on_another_replica_fires(
    fire_env, live_scheduler
):
    _cancel_on_another_replica(live_scheduler)
    await _fire(_args("send", created_at=datetime.now(UTC) + timedelta(seconds=1)))
    fire_env.dispatch.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_cancel_waits_for_a_put_back_under_way(fire_env, live_scheduler):
    # A cancel landing between the put-back's check and its re-add found no
    # job to remove, and the re-add then brought the cancelled job back.
    job_id = at_reset_schedule_id("send", SESSION)
    adding, let_go = asyncio.Event(), asyncio.Event()

    async def put_back(**job) -> None:
        adding.set()
        await let_go.wait()
        live_scheduler.add_copilot_turn_schedule(**job)

    async def cancel_as_the_route_does() -> None:
        async with at_reset_job_lock(job_id) as locked:
            assert locked
            live_scheduler.cancel_at_reset_turn(USER, SESSION, "send")

    fire_env.client.add_copilot_turn_schedule.side_effect = put_back
    fire_env.busy.return_value = True
    set_at = datetime.now(UTC) - timedelta(minutes=1)
    firing = asyncio.create_task(_fire(_args("send", created_at=set_at)))
    await adding.wait()
    cancelling = asyncio.create_task(cancel_as_the_route_does())
    await asyncio.wait({cancelling}, timeout=0.2)
    let_go.set()
    await asyncio.gather(firing, cancelling)

    assert (
        live_scheduler.scheduler.get_job(job_id, jobstore=Jobstores.EXECUTION.value)
        is None
    )


@pytest.mark.asyncio
async def test_a_put_back_that_cannot_lock_its_job_still_puts_it_back(fire_env, caplog):
    # Losing the user's turn would be worse than racing their write.
    fire_env.busy.return_value = True
    down = AsyncMock(side_effect=RedisConnectionError("down"))
    with (
        patch(f"{_LOCK}.get_redis_async", down),
        caplog.at_level(logging.WARNING, logger=_SCHEDULER),
    ):
        await _fire(_args("send"))
    fire_env.client.add_copilot_turn_schedule.assert_awaited_once()
    assert any("without its lock" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_without_redis_a_replica_still_keeps_its_own_cancels(
    fire_env, live_scheduler
):
    # As before cancels were shared: the replica that took the cancel keeps
    # the job from coming back.
    def refused_as_the_user_cancels(**_):
        live_scheduler.cancel_at_reset_turn(USER, SESSION, "send")
        raise ConcurrentTurnLimitError("cap")

    fire_env.dispatch.side_effect = refused_as_the_user_cancels
    down = AsyncMock(side_effect=RedisConnectionError("down"))
    with (
        patch(f"{_SCHEDULER}.get_redis_async", down),
        patch(f"{_LOCK}.get_redis_async", down),
    ):
        await _fire(_args("send", created_at=datetime.now(UTC) - timedelta(minutes=1)))
    fire_env.client.add_copilot_turn_schedule.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_builder_chat_keeps_its_tool_limits(fire_env):
    chat = _chat()
    chat.session.metadata = ChatSessionMetadata(
        llm_auth_provider="platform", builder_graph_id="graph-1"
    )
    fire_env.load.return_value = chat
    await _fire(_args("resume"))
    permissions = fire_env.dispatch.await_args.kwargs["permissions"]
    assert permissions is not None and permissions.tools


def _job_args(service: Scheduler, kind: str) -> CopilotTurnJobArgs:
    job = service.scheduler.get_job(
        at_reset_schedule_id(kind, SESSION), jobstore=Jobstores.EXECUTION.value
    )
    return CopilotTurnJobArgs(**job.kwargs)


def _add(service: Scheduler, kind: str, message: str, created_at=None) -> None:
    service.add_copilot_turn_schedule(
        user_id=USER,
        session_id=SESSION,
        message=message,
        run_at=datetime.now(UTC) + timedelta(hours=3),
        user_timezone="UTC",
        purpose=kind,
        schedule_id=at_reset_schedule_id(kind, SESSION),
        created_at=created_at,
    )


def test_a_send_put_back_joins_one_written_while_it_ran(live_scheduler):
    # The user set a new send while the old one was out of the store,
    # deciding; putting the old one back must not drop what they wrote.
    _add(live_scheduler, "send", "also the changelog")
    _add(
        live_scheduler,
        "send",
        "draft the launch post",
        created_at=datetime.now(UTC) - timedelta(minutes=1),
    )
    args = _job_args(live_scheduler, "send")
    assert args.message == "draft the launch post\n\nalso the changelog"


@pytest.mark.parametrize(
    "count",
    ["plan_ended_wait_count", "rollout_wait_count", "expert_paused_wait_count"],
)
def test_a_send_put_back_joins_with_the_newer_sends_own_hourly_holds(
    live_scheduler, count
):
    # The old send was held hourly (ended plan, organizations off, paused
    # expert); the joined send is the newer one the user set, so it keeps that
    # one's full 90 days.
    _add(live_scheduler, "send", "also the changelog")
    live_scheduler.add_copilot_turn_schedule(
        user_id=USER,
        session_id=SESSION,
        message="draft the launch post",
        run_at=datetime.now(UTC) + timedelta(hours=1),
        user_timezone="UTC",
        purpose="send",
        schedule_id=at_reset_schedule_id("send", SESSION),
        created_at=datetime.now(UTC) - timedelta(minutes=1),
        **{count: _MAX_EXPERT_PAUSED_WAITS},
    )
    args = _job_args(live_scheduler, "send")
    assert args.message == "draft the launch post\n\nalso the changelog"
    assert getattr(args, count) == 0


def test_a_put_back_repeated_after_its_first_try_landed_adds_nothing(
    live_scheduler,
):
    # The put-back call is retried when its answer is lost in transit, which
    # can happen after the scheduler already put it back.
    _add(live_scheduler, "send", "also the changelog")
    set_at = datetime.now(UTC) - timedelta(minutes=1)
    for _ in range(2):
        _add(live_scheduler, "send", "draft the launch post", created_at=set_at)
    args = _job_args(live_scheduler, "send")
    assert args.message == "draft the launch post\n\nalso the changelog"


def test_a_resume_put_back_leaves_one_set_while_it_ran(live_scheduler):
    _add(live_scheduler, "resume", "Resume.")
    newer = _job_args(live_scheduler, "resume").created_at
    _add(
        live_scheduler,
        "resume",
        "Resume.",
        created_at=datetime.now(UTC) - timedelta(minutes=1),
    )
    assert _job_args(live_scheduler, "resume").created_at == newer


def test_a_put_back_with_nothing_newer_is_itself(live_scheduler):
    set_at = datetime.now(UTC) - timedelta(minutes=1)
    _add(live_scheduler, "send", "draft the launch post", created_at=set_at)
    args = _job_args(live_scheduler, "send")
    assert (args.message, args.created_at) == ("draft the launch post", set_at)
