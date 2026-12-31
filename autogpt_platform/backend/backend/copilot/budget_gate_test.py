import asyncio
import json
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from backend.copilot.budget_gate import (
    AutoContinueGate,
    _ask_database_manager,
    expert_refusal_for,
    gate_auto_continue,
    record_refusal,
    refusal_for,
)
from backend.copilot.limit_tracking import LimitReading
from backend.copilot.model import ChatMessage, ChatSession
from backend.copilot.rate_limit import (
    RateLimitExceeded,
    RateLimitUnavailable,
    SubscriptionTier,
)
from backend.copilot.turn_pause import TurnPause, pause_of
from backend.util.exceptions import ExpertRunPausedError

_MOD = "backend.copilot.budget_gate"
WEEKLY_RESET = datetime(2026, 10, 19, tzinfo=UTC)


@pytest.fixture
def allowance():
    """The rate-limit reads; tests set what ``check_rate_limit`` does."""
    with (
        patch(
            f"{_MOD}.get_global_rate_limits",
            AsyncMock(return_value=(3_000_000, 6_000_000, SubscriptionTier.PRO)),
        ) as limits,
        patch(f"{_MOD}.check_rate_limit", AsyncMock()) as check,
    ):
        yield limits, check


def _usage_state(tier: SubscriptionTier):
    return patch(
        "backend.copilot.rate_limit.get_ready_usage_state",
        AsyncMock(return_value=MagicMock(tier=tier)),
    )


def _session(*, expert_id: str | None = None) -> ChatSession:
    session = ChatSession.new("u-1", dry_run=False, expert_id=expert_id)
    session.messages = [
        ChatMessage(role="user", content="summarise my inbox", sequence=0),
        ChatMessage(role="assistant", content="Done.", sequence=1),
    ]
    return session


@pytest.mark.asyncio
async def test_a_turn_with_allowance_left_runs(allowance):
    _, check = allowance
    assert await refusal_for("u-1", None) is None
    check.assert_awaited_once_with(
        user_id="u-1",
        daily_cost_limit=3_000_000,
        weekly_cost_limit=6_000_000,
        expected_tier=SubscriptionTier.PRO,
        org_id=None,
    )


@pytest.mark.asyncio
async def test_a_turn_without_a_user_is_not_checked(allowance):
    limits, _ = allowance
    assert await refusal_for(None, None) is None
    limits.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_used_up_window_refuses_the_turn_until_it_refills(allowance):
    _, check = allowance
    reading = LimitReading(tier="PRO", used=6.0, cap=6.0)
    check.side_effect = RateLimitExceeded("weekly", WEEKLY_RESET, reading=reading)
    pause = await refusal_for("u-1", None)
    assert pause == TurnPause(
        reason="weekly",
        resets_at=WEEKLY_RESET,
        checkpoint_saved=False,
        started=False,
        reading=reading,
    )


@pytest.mark.asyncio
async def test_a_spent_trial_refuses_the_turn_with_no_reset(allowance):
    # The trial's end rides on the exception, but it is not a refill.
    _, check = allowance
    check.side_effect = RateLimitExceeded("trial", WEEKLY_RESET)
    pause = await refusal_for("u-1", None)
    assert pause is not None
    assert (pause.reason, pause.resets_at, pause.started) == ("trial", None, False)


@pytest.mark.asyncio
async def test_a_window_that_allows_nothing_refuses_with_no_reset(allowance):
    # No plan, or a trial that is over: zero limits never refill on their own,
    # so the pause can't offer to pick the task up at the next reset.
    limits, check = allowance
    limits.return_value = (0, 0, SubscriptionTier.NO_TIER)
    check.side_effect = RateLimitExceeded("weekly", WEEKLY_RESET)
    with _usage_state(SubscriptionTier.NO_TIER):
        pause = await refusal_for("u-1", None)
    assert pause is not None
    assert (pause.reason, pause.resets_at, pause.started) == ("weekly", None, False)


@pytest.mark.asyncio
async def test_an_ended_trial_is_refused_without_reading_its_stale_tier(allowance):
    # get_global_rate_limits reports an ended trial as NO_TIER with no
    # allowance while its usage state still says TRIAL; check_rate_limit's
    # tier guard would call that unavailable and fail the turn with "try
    # again in a moment" instead of saying it can't run.
    limits, check = allowance
    limits.return_value = (0, 0, SubscriptionTier.NO_TIER)
    check.side_effect = RateLimitUnavailable("Subscription changed")
    with _usage_state(SubscriptionTier.TRIAL):
        pause = await refusal_for("u-1", None)
    # Named as the trial, which is what ended: Upgrade, not a reset.
    assert pause == TurnPause(
        reason="trial",
        resets_at=None,
        checkpoint_saved=False,
        started=False,
        reading=LimitReading(tier="TRIAL", cap=0.0),
    )
    check.assert_not_awaited()


@pytest.mark.asyncio
async def test_an_unreadable_allowance_is_raised_for_the_caller(allowance):
    _, check = allowance
    check.side_effect = RateLimitUnavailable()
    with pytest.raises(RateLimitUnavailable):
        await refusal_for("u-1", None)


@pytest.mark.asyncio
async def test_a_refusal_is_saved_as_a_marker_row():
    session = _session()
    pause = TurnPause(reason="daily", started=False, checkpoint_saved=False)
    with (
        patch(f"{_MOD}.get_chat_session", AsyncMock(return_value=None)),
        patch(f"{_MOD}.upsert_chat_session", AsyncMock()) as save,
    ):
        await record_refusal(session, pause)
    save.assert_awaited_once_with(session)
    assert pause_of(session.messages[-1]) == pause


@pytest.mark.asyncio
async def test_a_refusal_reloads_the_session_before_caching_the_marker():
    session = _session(expert_id="expert-1")
    fresh = _session(expert_id="expert-1")
    fresh.session_id = session.session_id
    fresh.messages.append(
        ChatMessage(role="assistant", content="weekly budget reached", sequence=2)
    )
    pause = TurnPause(
        reason="weekly",
        started=False,
        checkpoint_saved=False,
        expert_id="expert-1",
    )
    with (
        patch(f"{_MOD}.get_chat_session", AsyncMock(return_value=fresh)),
        patch(f"{_MOD}.upsert_chat_session", AsyncMock()) as save,
    ):
        await record_refusal(session, pause)
    saved = save.await_args.args[0]
    assert saved.messages[-2].content == "weekly budget reached"
    assert pause_of(saved.messages[-1]) == pause


@pytest.mark.asyncio
async def test_a_refusal_keeps_a_request_the_reload_does_not_have():
    session = _session(expert_id="expert-1")
    session.messages.append(
        ChatMessage(role="user", content="and the calendar", sequence=2)
    )
    fresh = _session(expert_id="expert-1")
    fresh.session_id = session.session_id
    fresh.messages.append(
        ChatMessage(role="assistant", content="weekly budget reached", sequence=2)
    )
    pause = TurnPause(
        reason="weekly",
        started=False,
        checkpoint_saved=False,
        expert_id="expert-1",
    )
    with (
        patch(f"{_MOD}.get_chat_session", AsyncMock(return_value=fresh)),
        patch(f"{_MOD}.upsert_chat_session", AsyncMock()) as save,
    ):
        await record_refusal(session, pause)
    saved = save.await_args.args[0]
    assert [message.content for message in saved.messages] == [
        "summarise my inbox",
        "Done.",
        "weekly budget reached",
        "and the calendar",
        saved.messages[-1].content,
    ]
    assert pause_of(saved.messages[-1]) == pause


@pytest.mark.asyncio
async def test_a_failed_save_does_not_fail_the_refusal():
    session = _session()
    pause = TurnPause(reason="daily", started=False, checkpoint_saved=False)
    with (
        patch(f"{_MOD}.get_chat_session", AsyncMock(return_value=None)),
        patch(f"{_MOD}.upsert_chat_session", AsyncMock(side_effect=OSError)),
    ):
        await record_refusal(session, pause)
    assert pause_of(session.messages[-1]) == pause


@pytest.mark.asyncio
async def test_a_chat_already_ending_in_a_marker_gets_no_second_one():
    session = _session()
    first = TurnPause(reason="daily", started=False, checkpoint_saved=False)
    with (
        patch(f"{_MOD}.get_chat_session", AsyncMock(return_value=None)),
        patch(f"{_MOD}.upsert_chat_session", AsyncMock()) as save,
    ):
        await record_refusal(session, first)
        await record_refusal(session, first.model_copy(update={"reason": "weekly"}))
    save.assert_awaited_once()
    assert pause_of(session.messages[-1]) == first


@pytest.fixture
def queued():
    with patch(f"{_MOD}.peek_pending_count", AsyncMock(return_value=2)) as peek:
        yield peek


@pytest.mark.asyncio
async def test_a_chatgpt_turn_continues_unchecked(allowance, queued):
    limits, _ = allowance
    gate = await gate_auto_continue(_session(), "u-1", platform_billed=False)
    assert gate == AutoContinueGate(proceed=True)
    queued.assert_not_awaited()
    limits.assert_not_awaited()


@pytest.mark.asyncio
async def test_nothing_queued_needs_no_check(allowance, queued):
    limits, _ = allowance
    queued.return_value = 0
    gate = await gate_auto_continue(_session(), "u-1", platform_billed=True)
    assert gate == AutoContinueGate(proceed=True)
    limits.assert_not_awaited()


@pytest.mark.asyncio
async def test_queued_messages_continue_while_the_allowance_lasts(allowance, queued):
    gate = await gate_auto_continue(_session(), "u-1", platform_billed=True)
    assert gate == AutoContinueGate(proceed=True)


@pytest.mark.asyncio
async def test_queued_messages_wait_when_the_allowance_is_used_up(allowance, queued):
    _, check = allowance
    check.side_effect = RateLimitExceeded("weekly", WEEKLY_RESET)
    session = _session()
    with (
        patch(f"{_MOD}.get_chat_session", AsyncMock(return_value=None)),
        patch(f"{_MOD}.upsert_chat_session", AsyncMock()) as save,
    ):
        gate = await gate_auto_continue(session, "u-1", platform_billed=True)

    assert not gate.proceed
    assert gate.pause is not None and not gate.pause.started
    assert (gate.pause.reason, gate.pause.resets_at) == ("weekly", WEEKLY_RESET)
    # Recorded in the chat; the queue itself was only looked at, never drained.
    # The marker keeps what the card shows, not the analytics reading.
    assert pause_of(session.messages[-1]) == gate.pause.model_copy(
        update={"reading": None}
    )
    save.assert_awaited_once_with(session)
    queued.assert_awaited_once_with(session.session_id)


@pytest.mark.asyncio
async def test_queued_messages_wait_when_the_allowance_is_unreadable(allowance, queued):
    _, check = allowance
    check.side_effect = RateLimitUnavailable()
    session = _session()
    gate = await gate_auto_continue(session, "u-1", platform_billed=True)
    assert gate == AutoContinueGate(proceed=False)
    assert pause_of(session.messages[-1]) is None


@pytest.mark.asyncio
async def test_an_expert_limit_becomes_a_not_started_pause():
    with (
        patch("backend.data.db.is_connected", return_value=True),
        patch(
            "backend.api.features.experts.scheduling.enforce_expert_chat_budget",
            AsyncMock(
                side_effect=ExpertRunPausedError(
                    "Maria hit her weekly credit budget (10/10)", "expert-1"
                )
            ),
        ),
    ):
        pause = await expert_refusal_for("u-1", "expert-1")
    assert pause is not None
    assert pause.reason == "weekly"
    assert pause.resets_at is not None
    assert pause.checkpoint_saved is False
    assert pause.started is False
    assert pause.expert_id == "expert-1"


@pytest.mark.asyncio
async def test_a_daily_expert_refusal_is_not_classified_as_weekly():
    detail = (
        "Maria hit her daily credit limit (10/10); "
        "new chat turns and runs can start again when it resets. "
        "Resetting the weekly budget does not clear this limit."
    )
    with (
        patch("backend.data.db.is_connected", return_value=True),
        patch(
            "backend.api.features.experts.scheduling.enforce_expert_chat_budget",
            AsyncMock(side_effect=ExpertRunPausedError(detail, "expert-1")),
        ),
    ):
        pause = await expert_refusal_for("u-1", "expert-1")
    assert pause is not None
    assert pause.reason == "daily"
    assert pause.resets_at is not None
    assert pause.expert_id == "expert-1"


@pytest.mark.asyncio
async def test_a_daily_refusal_keeps_the_reset_of_the_window_that_failed():
    checked_reset = datetime(2026, 12, 23, tzinfo=UTC)
    detail = (
        "Maria hit her daily credit limit (10/10); "
        "new chat turns and runs can start again when it resets. "
        "Resetting the weekly budget does not clear this limit."
    )
    with (
        patch("backend.data.db.is_connected", return_value=True),
        patch(
            "backend.api.features.experts.scheduling.enforce_expert_chat_budget",
            AsyncMock(
                side_effect=ExpertRunPausedError(detail, "expert-1", checked_reset)
            ),
        ),
        patch(
            f"{_MOD}.spend_now", return_value=datetime(2026, 12, 23, 0, 1, tzinfo=UTC)
        ),
    ):
        pause = await expert_refusal_for("u-1", "expert-1")
    assert pause is not None
    assert pause.resets_at == checked_reset


@pytest.mark.asyncio
async def test_a_five_hour_expert_refusal_is_not_classified_as_weekly():
    detail = (
        "Maria hit her 5-hour credit limit (10/10); "
        "new chat turns and runs can start again when it resets. "
        "Resetting the weekly budget does not clear this limit."
    )
    with (
        patch("backend.data.db.is_connected", return_value=True),
        patch(
            "backend.api.features.experts.scheduling.enforce_expert_chat_budget",
            AsyncMock(side_effect=ExpertRunPausedError(detail, "expert-1")),
        ),
    ):
        pause = await expert_refusal_for("u-1", "expert-1")
    assert pause is not None
    assert pause.reason == "daily"
    assert pause.resets_at is not None
    assert pause.expert_id == "expert-1"


@pytest.mark.asyncio
async def test_the_executor_checks_the_expert_budget_through_the_database_manager():
    client = AsyncMock()
    client.enforce_expert_chat_budget = AsyncMock()
    with (
        patch("backend.data.db.is_connected", return_value=False),
        patch(
            "backend.util.clients.get_database_manager_async_client",
            return_value=client,
        ),
    ):
        assert await expert_refusal_for("u-1", "expert-1") is None
    client.enforce_expert_chat_budget.assert_awaited_once_with(
        "u-1", "expert-1", short_windows=True
    )


@pytest.mark.asyncio
async def test_ottos_own_session_has_no_expert_pause():
    assert await expert_refusal_for("u-1", None) is None


@pytest.mark.asyncio
async def test_queued_follow_ups_wait_when_the_expert_is_over_budget(allowance, queued):
    session = _session(expert_id="expert-1")
    pause = TurnPause(
        reason="daily", resets_at=None, checkpoint_saved=False, started=False
    )
    with (
        patch(f"{_MOD}.expert_refusal_for", AsyncMock(return_value=pause)),
        patch(f"{_MOD}.get_chat_session", AsyncMock(return_value=None)),
        patch(f"{_MOD}.upsert_chat_session", AsyncMock()) as save,
    ):
        gate = await gate_auto_continue(session, "u-1", platform_billed=True)

    assert gate == AutoContinueGate(proceed=False, pause=pause)
    save.assert_awaited_once_with(session)
    queued.assert_awaited_once_with(session.session_id)


@pytest.mark.asyncio
async def test_a_chatgpt_expert_turn_still_checks_the_expert_budget(allowance, queued):
    limits, _ = allowance
    session = _session(expert_id="expert-1")
    pause = TurnPause(
        reason="weekly", resets_at=None, checkpoint_saved=False, started=False
    )
    with (
        patch(f"{_MOD}.expert_refusal_for", AsyncMock(return_value=pause)),
        patch(f"{_MOD}.get_chat_session", AsyncMock(return_value=None)),
        patch(f"{_MOD}.upsert_chat_session", AsyncMock()),
    ):
        gate = await gate_auto_continue(session, "u-1", platform_billed=False)

    assert not gate.proceed
    assert gate.pause == pause
    limits.assert_not_awaited()


def _manager_answer(status: int, body: object) -> httpx.Response:
    request = httpx.Request("POST", "http://db")
    return httpx.Response(status, content=json.dumps(body), request=request)


@pytest.mark.parametrize(
    ("answers", "requests"),
    [
        # A manager on the previous release, mid-rollout, has no such route:
        # the turn must not wait while the client asks it again and again.
        ([_manager_answer(404, {"detail": "Not Found"})], 1),
        # A manager restarting for a few seconds is waited out.
        ([*[httpx.ConnectError("refused")] * 5, _manager_answer(200, None)], 6),
    ],
    ids=["no-route", "restarting"],
)
async def test_the_executor_does_not_wait_on_the_database_manager(
    answers: list[object], requests: int
) -> None:
    post = AsyncMock(side_effect=answers)
    with (
        patch("backend.data.db.is_connected", return_value=False),
        patch("httpx.AsyncClient.post", post),
        patch.object(_ask_database_manager.retry, "sleep", AsyncMock()),
    ):
        refusal = await asyncio.wait_for(
            expert_refusal_for("u-1", "expert-1"), timeout=5
        )

    assert refusal is None
    assert post.await_count == requests


def test_a_saved_message_with_a_new_id_is_not_added_twice() -> None:
    from backend.copilot.budget_gate import _messages_with_unsaved

    stored = [ChatMessage(id="db-id", role="user", content="hi", sequence=0)]
    local = [
        ChatMessage(role="user", content="hi", sequence=0),
        ChatMessage(role="user", content="not saved yet"),
    ]

    merged = _messages_with_unsaved(stored, local)

    assert [m.content for m in merged] == ["hi", "not saved yet"]
