"""An Otto turn a schedule starts, a follow-up or a resume at the budget reset,
asks the organization rollout's start gate (`backend.api.org_rollout.
background_start_refusal`) about the scope it would start in, as a workflow
schedule's firing does. A refused cron turn waits for its next tick; a
refused one-shot, which APScheduler drops once it fires, checks again hourly
for up to 90 days. The gate's own cases are in
``backend/api/org_rollout_background_*test.py``."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from prometheus_client import REGISTRY

from backend.executor import scheduler

ORG, TEAM = "team-org", "team"
HOUR = timedelta(hours=1)


def _turn(**overrides) -> scheduler.CopilotTurnJobArgs:
    """A one-shot follow-up into a fresh chat in a team org."""
    fields = dict(
        schedule_id="sched-1",
        user_id="owner",
        session_id=None,
        message="Check in on the launch",
        run_at=datetime.now(tz=timezone.utc) + timedelta(minutes=1),
        organization_id=ORG,
        team_id=TEAM,
    )
    fields.update(overrides)
    return scheduler.CopilotTurnJobArgs(**fields)


@pytest.fixture
def otto(mocker) -> SimpleNamespace:
    """The gate, answering as each test sets it, and what a turn past it
    reaches first, its admission, which starts nothing here. A one-shot put
    back for later, or dropped, is recorded."""
    gate = mocker.patch(
        "backend.executor.scheduler.background_start_refusal",
        new=mocker.AsyncMock(return_value=None),
    )
    db = mocker.MagicMock()
    db.has_live_resource_access = mocker.AsyncMock(return_value=True)
    mocker.patch.object(scheduler, "get_database_manager_async_client", return_value=db)
    mocker.patch.object(
        scheduler,
        "resolve_default_chat_route",
        new=mocker.AsyncMock(return_value=("platform", None)),
    )
    admitted = mocker.patch.object(
        scheduler, "_admit_scheduled_turn", new=mocker.AsyncMock(return_value=None)
    )
    client = mocker.MagicMock()
    client.add_copilot_turn_schedule = mocker.AsyncMock()
    mocker.patch.object(scheduler, "get_scheduler_client", return_value=client)
    dropped = mocker.patch.object(
        scheduler, "_drop_job_from_routine", new=mocker.AsyncMock()
    )
    return SimpleNamespace(
        gate=gate,
        db=db,
        admitted=admitted,
        put_back=client.add_copilot_turn_schedule,
        dropped=dropped,
    )


async def _fire(args: scheduler.CopilotTurnJobArgs) -> None:
    await scheduler._execute_copilot_turn(**args.model_dump(mode="json"))


def _refused(reason: str) -> float:
    return (
        REGISTRY.get_sample_value(
            "autogpt_background_starts_refused_total",
            {"start": "otto_schedule", "reason": reason},
        )
        or 0.0
    )


async def test_a_turn_asks_the_gate_about_its_scope_and_starts_when_allowed(otto):
    """Asked with the turn's owner, organization and team, after its access
    read. Allowed, it goes on to its admission, and a hold it had waited
    through starts over: a later refusal gets its 90 days again."""
    await _fire(_turn(rollout_wait_count=7))

    otto.gate.assert_awaited_once_with("owner", ORG, TEAM)
    otto.db.has_live_resource_access.assert_awaited_once()
    otto.admitted.assert_awaited_once()
    assert otto.admitted.await_args.args[0].rollout_wait_count == 0


@pytest.mark.parametrize("reason", ["off", "flag_unanswered", "flag_unconfigured"])
async def test_a_refused_one_shot_checks_again_in_an_hour(otto, reason: str):
    """Refused, nothing starts and nothing is deleted: the one-shot is put
    back an hour on, as one held for an ended plan is, its hold counted and
    its other retries started over, and the refusal is counted with the
    reason the gate gave."""
    otto.gate.return_value = reason
    counted_before = _refused(reason)
    before = datetime.now(tz=timezone.utc)

    await _fire(_turn(rollout_wait_count=3, cap_retry_count=2))

    otto.admitted.assert_not_awaited()
    otto.dropped.assert_not_awaited()
    put_back = otto.put_back.await_args.kwargs
    assert {
        "counted": _refused(reason) - counted_before,
        "an hour on": before + HOUR <= put_back["run_at"] <= before + HOUR * 1.1,
        "hold": put_back["rollout_wait_count"],
        "other retries": put_back["cap_retry_count"],
        "recorded as a new follow-up": not put_back["plan_hold"],
        "scope": (put_back["organization_id"], put_back["team_id"]),
    } == {
        "counted": 1,
        "an hour on": True,
        "hold": 4,
        "other retries": 0,
        "recorded as a new follow-up": False,
        "scope": (ORG, TEAM),
    }


async def test_a_refused_cron_turn_waits_for_its_next_tick(otto):
    """A cron schedule stays registered and asks again at its next tick:
    nothing is put back, dropped or started."""
    otto.gate.return_value = "off"

    await _fire(_turn(run_at=None, cron="0 9 * * *"))

    otto.admitted.assert_not_awaited()
    otto.put_back.assert_not_awaited()
    otto.dropped.assert_not_awaited()


async def test_a_one_shot_refused_for_ninety_days_is_dropped(otto):
    otto.gate.return_value = "off"

    await _fire(_turn(rollout_wait_count=24 * 90))

    otto.put_back.assert_not_awaited()
    otto.dropped.assert_awaited_once()


async def test_a_turn_saved_before_turns_had_a_scope_starts_without_asking(otto):
    """It names no organization and runs as its owner's own, as its access
    read lets it. Asked about no scope, the gate would refuse it for every
    account with organizations off, so it isn't asked."""
    otto.gate.return_value = "off"

    await _fire(_turn(organization_id=None, team_id=None))

    otto.gate.assert_not_awaited()
    otto.admitted.assert_awaited_once()


def _saved_without_a_scope(mocker, **overrides) -> dict:
    """A one-shot saved before turns had a scope, into an existing chat in
    ``ORG``/``TEAM``, whose scope is recovered from the chat."""
    chat = mocker.MagicMock(
        organization_id=ORG, team_id=TEAM, expert_id=None, archived_at=None
    )
    chat.metadata.llm_auth_provider = "platform"
    mocker.patch.object(
        scheduler, "get_chat_session", new=mocker.AsyncMock(return_value=chat)
    )
    mocker.patch.object(
        scheduler,
        "get_chat_session_metadata",
        new=mocker.AsyncMock(return_value=SimpleNamespace(archived_at=None)),
    )
    saved = _turn(session_id="session-1", **overrides).model_dump(mode="json")
    for scope in ("organization_id", "team_id", "expert_id"):
        del saved[scope]
    return saved


async def test_a_turn_saved_without_a_scope_is_asked_once_its_chats_is_recovered(
    otto, mocker
):
    """A follow-up saved before turns had a scope, into an existing chat, runs
    in that chat's scope, which is recovered from the chat: the gate is asked
    about that scope then, and refuses it there as it would any other turn.
    It is put back with the recovered scope, so the next check asks there."""
    otto.gate.return_value = "off"

    await scheduler._execute_copilot_turn(**_saved_without_a_scope(mocker))

    otto.gate.assert_awaited_once_with("owner", ORG, TEAM)
    otto.admitted.assert_not_awaited()
    put_back = otto.put_back.await_args.kwargs
    assert {
        "hold": put_back["rollout_wait_count"],
        "scope": (put_back["organization_id"], put_back["team_id"]),
    } == {"hold": 1, "scope": (ORG, TEAM)}


async def test_a_turn_saved_without_a_scope_refused_for_ninety_days_is_dropped(
    otto, mocker
):
    """Held in its recovered scope as long as any other one-shot, and no
    longer: after 90 days of hourly checks it is dropped, not put back."""
    otto.gate.return_value = "off"

    await scheduler._execute_copilot_turn(
        **_saved_without_a_scope(mocker, rollout_wait_count=24 * 90)
    )

    otto.put_back.assert_not_awaited()
    otto.dropped.assert_awaited_once()


async def test_a_one_shot_whose_gate_read_fails_is_held_not_lost(otto):
    """Whether organizations are on couldn't be read: no start, and the
    one-shot, which APScheduler has dropped once fired, is put back an hour
    on rather than lost, counted as unreadable."""
    otto.gate.side_effect = ConnectionError("The database manager is gone")
    counted_before = _refused("unreadable")

    await _fire(_turn())

    otto.admitted.assert_not_awaited()
    assert {
        "counted": _refused("unreadable") - counted_before,
        "held": otto.put_back.await_args.kwargs["rollout_wait_count"],
    } == {"counted": 1, "held": 1}


def _expert_turn(mocker, recovered_scope: bool, **overrides) -> dict:
    """A one-shot of expert ``expert-1``: into a fresh chat, or one saved
    before turns had an organization scope, into an existing chat whose
    organization and team are recovered from it (the gate's second site)."""
    if not recovered_scope:
        return _turn(expert_id="expert-1", **overrides).model_dump(mode="json")
    saved = _saved_without_a_scope(mocker, expert_id="expert-1", **overrides)
    saved["expert_id"] = "expert-1"
    chat = scheduler.get_chat_session.return_value
    chat.expert_id = "expert-1"
    return saved


@pytest.mark.parametrize(
    "recovered_scope", [False, True], ids=["fresh-chat", "recovered-scope"]
)
async def test_a_rollout_hold_starts_a_resumed_experts_pause_wait_over(
    otto, mocker, recovered_scope: bool
):
    """The rollout gate can hold a one-shot before its expert is checked.
    Held for a pause until the last hour of its 90 days, the expert is then
    resumed but the gate can't be read: the hold starts the pause wait over,
    so a pause after it gets its own 90 days instead of dropping the turn."""
    status = mocker.patch.object(
        scheduler, "_expert_scope_status", new=mocker.AsyncMock(return_value="active")
    )
    otto.gate.side_effect = ConnectionError("The database manager is gone")
    waits = scheduler._MAX_EXPERT_PAUSED_WAITS - 1

    await scheduler._execute_copilot_turn(
        **_expert_turn(mocker, recovered_scope, expert_paused_wait_count=waits)
    )

    held = otto.put_back.await_args.kwargs
    assert (held["rollout_wait_count"], held["expert_paused_wait_count"]) == (1, 0)

    # The gate answers again, and the expert is paused again.
    otto.gate.side_effect = None
    status.return_value = "paused"
    otto.put_back.reset_mock()
    await scheduler._execute_copilot_turn(
        **_expert_turn(mocker, recovered_scope, expert_paused_wait_count=0)
    )

    otto.dropped.assert_not_awaited()
    assert otto.put_back.await_args.kwargs["expert_paused_wait_count"] == 1


async def test_a_rollout_hold_keeps_a_still_paused_experts_pause_wait(otto, mocker):
    """Only a resume starts the wait over: an expert still paused keeps
    counting toward its 90 days through the rollout hold."""
    mocker.patch.object(
        scheduler, "_expert_scope_status", new=mocker.AsyncMock(return_value="paused")
    )
    otto.gate.return_value = "off"

    await _fire(_turn(expert_id="expert-1", expert_paused_wait_count=7))

    assert otto.put_back.await_args.kwargs["expert_paused_wait_count"] == 7


@pytest.fixture
def at_reset(mocker, otto) -> SimpleNamespace:
    """A resume at the budget reset of a chat in a team org: the chat is
    found, and the turn put back under its own id is recorded."""
    chat = mocker.MagicMock()
    mocker.patch.object(
        scheduler, "_at_reset_chat", new=mocker.AsyncMock(return_value=chat)
    )
    readded = mocker.patch.object(
        scheduler, "_readd_at_reset_turn", new=mocker.AsyncMock()
    )
    plan_ended = mocker.patch.object(
        scheduler, "org_plan_has_ended", new=mocker.AsyncMock(return_value=True)
    )
    held_for_the_plan = mocker.patch.object(
        scheduler,
        "_hold_at_reset_turn_until_plan_renewed",
        new=mocker.AsyncMock(),
    )
    return SimpleNamespace(
        readded=readded, plan_ended=plan_ended, held_for_the_plan=held_for_the_plan
    )


def _resume(**overrides) -> scheduler.CopilotTurnJobArgs:
    return _turn(
        purpose="resume", session_id="session-1", schedule_id="at-reset-1", **overrides
    )


async def test_a_refused_resume_at_reset_checks_again_in_an_hour(otto, at_reset):
    """Put back under its own id an hour on, its hold counted, before its
    plan or its budget is read."""
    otto.gate.return_value = "off"
    counted_before = _refused("off")
    before = datetime.now(tz=timezone.utc)

    await _fire(_resume(rollout_wait_count=5))

    otto.gate.assert_awaited_once_with("owner", ORG, TEAM)
    at_reset.plan_ended.assert_not_awaited()
    readded = at_reset.readded.await_args
    assert {
        "counted": _refused("off") - counted_before,
        "hold": readded.args[0].rollout_wait_count,
        "an hour on": before + HOUR <= readded.kwargs["run_at"] <= before + HOUR * 1.1,
    } == {"counted": 1, "hold": 6, "an hour on": True}


async def test_a_resume_at_reset_refused_for_ninety_days_is_dropped(otto, at_reset):
    otto.gate.return_value = "off"

    await _fire(_resume(rollout_wait_count=24 * 90))

    at_reset.readded.assert_not_awaited()
    at_reset.plan_ended.assert_not_awaited()


async def test_an_allowed_resume_at_reset_goes_on_with_its_hold_started_over(
    otto, at_reset
):
    """Allowed, it goes on to its plan's read (here, an ended plan, which
    holds it in turn), its rollout hold started over."""
    await _fire(_resume(rollout_wait_count=5))

    at_reset.plan_ended.assert_awaited_once()
    held = at_reset.held_for_the_plan.await_args.args[0]
    assert held.rollout_wait_count == 0
