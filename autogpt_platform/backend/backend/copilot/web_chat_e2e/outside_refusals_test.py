"""Every refusal an outside app can meet reaches it with its code.

The refusal scenarios of the web sweep, sent through the chat service by an
outside app instead (``outside_test.py`` says how), plus the refusals only an
app meets. Each must raise a ``ChatRefusal`` whose code is the one listed:
none may fall back to a code for want of one, and the words the app is told
for it are copy, not the web's detail.
"""

import asyncio
import re
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

import prisma
import prisma.models
import pytest
import redis.exceptions
from prisma.enums import SubscriptionTier

from backend.api.features.experts import experts_db
from backend.api.features.experts.reset import _archive_chats
from backend.copilot import pending_message_helpers, pending_messages
from backend.copilot.active_turns import get_inflight_turn_limit, get_running_turn_limit
from backend.copilot.billing_e2e.trial_account import TOTAL_LIMIT, active_trial
from backend.copilot.chat_client import ChatClient
from backend.copilot.chats import admission
from backend.copilot.chats.models import NewChat, OutgoingMessage
from backend.copilot.chats.refusals import (
    OUTSIDE_MESSAGES,
    REFUSAL_CODES,
    chat_service_degraded,
    outside_refusal,
)
from backend.copilot.chats.send import send_message
from backend.copilot.chats.start import start_chat
from backend.copilot.expert_kickoff import scoped_client_message_id
from backend.copilot.onboarding_interview import (
    get_or_create_onboarding_interview_session,
)
from backend.copilot.pending_message_helpers import (
    PENDING_CALL_LIMIT,
    check_pending_call_rate,
)
from backend.copilot.pending_messages import MAX_PENDING_MESSAGES, claim_client_message
from backend.util.exceptions import OrganizationBusyError

from .harness import World

pytestmark = pytest.mark.real_org_access

APP = ChatClient(
    kind="api_key", id="key-app", name="My script", credential_id=str(uuid.uuid4())
)
PLAN = OutgoingMessage(message="Plan my week")
# Words an app's person never reads from AutoGPT, and route talk.
_BARRED = re.compile(r"\b(agents?|graphs?|sessions?|reviews?|POST|GET)\b|/", re.I)


async def a_chat_that_does_not_exist(w: World) -> None:
    you = await w.account("you")
    await send_message(await w.outside(you, APP), str(uuid.uuid4()), PLAN)


async def someone_elses_chat(w: World) -> None:
    owner = await w.account("owner")
    you = await w.account("you")
    chat = await w.chat(owner, "their chat")
    await send_message(await w.outside(you, APP), chat, PLAN)


async def a_fired_experts_chat(w: World) -> None:
    you = await w.account("you")
    expert = await w.expert(you)
    chat = await w.chat(you, "expert chat", expert_id=expert)
    await experts_db.archive_expert(you.user_id, expert)
    await send_message(await w.outside(you, APP), chat, PLAN)


async def a_reset_experts_chat(w: World) -> None:
    you = await w.account("you")
    expert = await w.expert(you)
    chat = await w.chat(you, "expert chat", expert_id=expert)
    await _archive_chats(you.user_id, expert)
    await send_message(await w.outside(you, APP), chat, PLAN)


async def a_message_with_nothing_of_the_users_own(w: World) -> None:
    you = await w.account("you")
    chat = await w.chat(you, "chat")
    only_ours = OutgoingMessage(message="<user_context>\nA note.\n</user_context>")
    await send_message(await w.outside(you, APP), chat, only_ours)


async def a_copy_of_a_send_still_being_scheduled(w: World) -> None:
    # The first copy holds its id for the whole scenario, however slow the
    # run, and the second waits a moment for it, not the product's seconds.
    w.environment.setattr(pending_messages, "_CLIENT_MESSAGE_RESERVE_TTL_SECONDS", 600)
    w.environment.setattr(pending_messages, "_CLIENT_MESSAGE_WAIT_SECONDS", 0.5)
    you = await w.account("you")
    chat = await w.chat(you, "chat")
    scoped = scoped_client_message_id(you.user_id, chat, "m-1")
    assert await claim_client_message(chat, scoped, uuid.uuid4().hex) == "claimed"
    copy = OutgoingMessage(message="Plan my week", message_id="m-1")
    await send_message(await w.outside(you, APP), chat, copy)


async def a_send_past_the_in_flight_cap(w: World) -> None:
    you = await w.account("you")
    for n in range(get_running_turn_limit()):
        await w.start(you, await w.chat(you, f"running chat {n}"), "Plan my week")
    for n in range(get_inflight_turn_limit() - get_running_turn_limit()):
        queued = await w.send(
            you, await w.chat(you, f"queued chat {n}"), {"message": "Plan my week"}
        )
        assert queued["status"] == 200, queued
    chat = await w.chat(you, "chat")
    await send_message(await w.outside(you, APP), chat, PLAN)


async def a_send_without_a_plan(w: World) -> None:
    you = await w.account("you", tier=SubscriptionTier.NO_TIER)
    w.set_payment(False)
    chat = await w.chat(you, "chat")
    w.set_payment(True)
    await send_message(await w.outside(you, APP), chat, PLAN)


async def a_send_with_the_trials_allowance_spent(w: World) -> None:
    # A running trial's allowance is spent; it never refills, as the trial
    # ends first.
    you = await w.account("you", tier=SubscriptionTier.TRIAL)
    trial = active_trial(you.user_id, spent=TOTAL_LIMIT)
    await prisma.models.SubscriptionTrial.prisma().create(
        data={
            "userId": you.user_id,
            "offer": prisma.Json(trial.offer.model_dump(mode="json")),
            "stripeCustomerId": trial.customer_id,
            "checkoutSuccessUrl": trial.success_url,
            "checkoutCancelUrl": trial.cancel_url,
            "status": trial.status,
            "cardVerifiedAt": trial.card_verified_at,
            "startedAt": trial.started_at,
            "endsAt": trial.ends_at,
            "costMicrodollars": trial.cost_microdollars,
        }
    )
    chat = await w.chat(you, "chat")
    await send_message(await w.outside(you, APP), chat, PLAN)


async def a_send_with_the_days_allowance_spent(w: World) -> None:
    you = await w.account("you")
    chat = await w.chat(you, "chat")
    await w.spend_the_days_allowance(you)
    await send_message(await w.outside(you, APP), chat, PLAN)


async def a_follow_up_with_the_queue_full(w: World) -> None:
    you = await w.account("you")
    chat = await w.chat(you, "chat")
    await w.start(you, chat, "Plan my week")
    for n in range(MAX_PENDING_MESSAGES):
        queued = await w.send(you, chat, {"message": f"Also item {n}"})
        assert queued["status"] == 200, queued
    await send_message(await w.outside(you, APP), chat, OutgoingMessage(message="More"))


async def a_follow_up_past_the_per_minute_cap(w: World) -> None:
    # The count holds for the whole scenario, however slow the run.
    w.environment.setattr(pending_message_helpers, "PENDING_CALL_WINDOW_SECONDS", 600)
    you = await w.account("you")
    chat = await w.chat(you, "chat")
    await w.start(you, chat, "Plan my week")
    for _ in range(PENDING_CALL_LIMIT):
        await check_pending_call_rate(you.user_id)
    await send_message(await w.outside(you, APP), chat, OutgoingMessage(message="More"))


async def a_chat_sent_from_another_organization(w: World) -> None:
    you = await w.account("you")
    team = await w.organization(you)
    other = await w.organization(you, label="other")
    chat = await w.chat(you, "chat", headers=team.home())
    await send_message(await w.outside(you, APP, other), chat, PLAN)


async def a_chat_sent_from_another_team(w: World) -> None:
    you = await w.account("you")
    team = await w.organization(you)
    other = await w.another_team(team, you)
    chat = await w.chat(you, "chat", headers=team.team())
    await send_message(await w.outside(you, APP, other), chat, PLAN)


async def a_chat_in_a_team_you_left(w: World) -> None:
    owner = await w.account("owner")
    you = await w.account("you")
    team = await w.organization(owner, you)
    chat = await w.chat(you, "chat", headers=team.team())
    await w.leave_team(you, team)
    await send_message(await w.outside(you, APP, team), chat, PLAN)


async def a_message_while_someone_elses_turn_runs(w: World) -> None:
    owner = await w.account("owner")
    you = await w.account("you")
    team = await w.organization(owner, you)
    chat = await w.chat(owner, "their chat", headers=team.team())
    await w.add_to_chat(owner, chat, you)
    await w.start(owner, chat, "Plan my week", headers=team.team())
    await send_message(await w.outside(you, APP, team), chat, PLAN)


async def a_message_to_your_own_chat_with_others_in_it(w: World) -> None:
    friend = await w.account("friend")
    you = await w.account("you")
    team = await w.organization(you, friend)
    chat = await w.chat(you, "your chat", headers=team.team())
    await w.add_to_chat(you, chat, friend)
    await send_message(await w.outside(you, APP, team), chat, PLAN)


async def a_message_at_the_creators_running_cap(w: World) -> None:
    owner = await w.account("owner")
    you = await w.account("you")
    team = await w.organization(owner, you)
    chat = await w.chat(owner, "their chat", headers=team.team())
    await w.add_to_chat(owner, chat, you)
    for n in range(get_running_turn_limit()):
        await w.start(owner, await w.chat(owner, f"running chat {n}"), "Plan my week")
    await send_message(await w.outside(you, APP, team), chat, PLAN)


async def a_send_in_an_organization_whose_plan_ended(w: World) -> None:
    owner = await w.account("owner")
    you = await w.account("you")
    team = await w.organization(owner, you)
    chat = await w.chat(you, "chat", headers=team.team())
    await w.end_plan(team)
    await send_message(await w.outside(you, APP, team), chat, PLAN)


async def a_send_with_the_organizations_allowance_spent(w: World) -> None:
    owner = await w.account("owner")
    you = await w.account("you")
    team = await w.organization(owner, you)
    chat = await w.chat(you, "chat", headers=team.team())
    await w.spend_the_days_allowance_in(you, team)
    await send_message(await w.outside(you, APP, team), chat, PLAN)


async def a_send_to_the_sign_up_interview(w: World) -> None:
    you = await w.account("you")
    interview = await get_or_create_onboarding_interview_session(you.user_id)
    w.chats.add(interview.session_id)
    await send_message(await w.outside(you, APP), interview.session_id, PLAN)


async def a_send_to_a_local_pc_chat_whose_computer_is_offline(w: World) -> None:
    w.environment.setenv("FORCE_FLAG_LOCAL_PC_EXECUTOR", "true")
    you = await w.account("you")
    chat = await w.chat_on_local_pc(you, "chat")
    await send_message(await w.outside(you, APP), chat, PLAN)


async def a_send_while_the_computer_cannot_be_looked_up(w: World) -> None:
    w.environment.setenv("FORCE_FLAG_LOCAL_PC_EXECUTOR", "true")
    you = await w.account("you")
    chat = await w.chat_on_local_pc(you, "chat")
    w.environment.setattr(admission, "get_shim_manager", _ComputersOutOfReach)
    await send_message(await w.outside(you, APP), chat, PLAN)


class _ComputersOutOfReach:
    """What a computer said as it connected is kept in a Redis out of reach."""

    async def get_hello_async(self, session_id: str) -> None:
        raise redis.exceptions.ConnectionError("Redis is out of reach")


async def a_start_with_an_expert_you_never_hired(w: World) -> None:
    you = await w.account("you")
    owner = await w.account("owner")
    theirs = await w.expert(owner, "their expert")
    await start_chat(await w.outside(you, APP), NewChat(expert_id=theirs), PLAN)


async def a_start_without_a_plan(w: World) -> None:
    you = await w.account("you", tier=SubscriptionTier.NO_TIER)
    await start_chat(await w.outside(you, APP), NewChat(), PLAN)


async def a_start_on_a_chat_id_someone_else_took(w: World) -> None:
    owner = await w.account("owner")
    you = await w.account("you")
    named = w.name(str(uuid.uuid4()), "<named chat>")
    w.chats.add(named)
    taken = await w.request(owner, "POST", "/api/chat/sessions", {"session_id": named})
    assert taken["status"] == 200, taken
    await start_chat(await w.outside(you, APP), NewChat(chat_id=named), PLAN)


async def a_start_in_an_organization_whose_plan_ended(w: World) -> None:
    owner = await w.account("owner")
    you = await w.account("you")
    team = await w.organization(owner, you)
    await w.end_plan(team)
    await start_chat(await w.outside(you, APP, team), NewChat(), PLAN)


async def a_start_in_a_team_you_left(w: World) -> None:
    owner = await w.account("owner")
    you = await w.account("you")
    team = await w.organization(owner, you)
    app = await w.outside(you, APP, team)
    await w.leave_team(you, team)
    await start_chat(app, NewChat(), PLAN)


async def a_start_in_an_organization_you_were_removed_from(w: World) -> None:
    owner = await w.account("owner")
    you = await w.account("you")
    team = await w.organization(owner, you)
    app = await w.outside(you, APP, team)
    await prisma.models.OrgMember.prisma().update_many(
        where={"orgId": team.org_id, "userId": you.user_id},
        data={"status": "REMOVED"},
    )
    await start_chat(app, NewChat(), PLAN)


async def a_start_looser_than_the_platforms_mode(w: World) -> None:
    w.environment.setenv("FORCE_FLAG_COPILOT_AUTO_MODE", "true")
    you = await w.account("you")
    looser = NewChat(autopilot_mode="unsupervised")
    await start_chat(await w.outside(you, APP), looser, PLAN)


REFUSALS: tuple[tuple[Callable[[World], Awaitable[None]], str], ...] = (
    (a_chat_that_does_not_exist, "chat_not_found"),
    (someone_elses_chat, "chat_not_found"),
    (a_fired_experts_chat, "expert_not_found"),
    (a_reset_experts_chat, "chat_not_found"),
    (a_message_with_nothing_of_the_users_own, "empty_message"),
    (a_copy_of_a_send_still_being_scheduled, "still_sending"),
    (a_send_past_the_in_flight_cap, "too_many_running"),
    (a_send_without_a_plan, "plan_required"),
    (a_send_with_the_trials_allowance_spent, "plan_required"),
    (a_send_with_the_days_allowance_spent, "usage_limit_reached"),
    (a_follow_up_with_the_queue_full, "too_many_queued"),
    (a_follow_up_past_the_per_minute_cap, "slow_down"),
    (a_chat_sent_from_another_organization, "chat_not_found"),
    (a_chat_sent_from_another_team, "chat_not_found"),
    (a_chat_in_a_team_you_left, "chat_not_found"),
    # An app writes to no chat with other people in it.
    (a_message_while_someone_elses_turn_runs, "not_sendable"),
    (a_message_to_your_own_chat_with_others_in_it, "not_sendable"),
    (a_message_at_the_creators_running_cap, "not_sendable"),
    (a_send_in_an_organization_whose_plan_ended, "plan_required"),
    (a_send_with_the_organizations_allowance_spent, "usage_limit_reached"),
    (a_send_to_the_sign_up_interview, "not_sendable"),
    (a_send_to_a_local_pc_chat_whose_computer_is_offline, "computer_not_connected"),
    (a_send_while_the_computer_cannot_be_looked_up, "temporarily_unavailable"),
    (a_start_with_an_expert_you_never_hired, "expert_not_found"),
    (a_start_without_a_plan, "plan_required"),
    (a_start_on_a_chat_id_someone_else_took, "chat_id_in_use"),
    (a_start_in_an_organization_whose_plan_ended, "plan_required"),
    (a_start_in_an_organization_you_were_removed_from, "organization_not_available"),
    (a_start_in_a_team_you_left, "organization_not_available"),
    (a_start_looser_than_the_platforms_mode, "mode_looser_than_default"),
)


@pytest.mark.parametrize(
    "scenario, code", REFUSALS, ids=[scenario.__name__ for scenario, _ in REFUSALS]
)
async def test_every_refusal_an_app_meets_carries_its_code(
    world: World,
    scenario: Callable[[World], Awaitable[None]],
    code: str,
) -> None:
    error: BaseException | None = None
    try:
        await scenario(world)
    except Exception as refused:
        error = refused

    assert error is not None, "the app's request was taken"
    refusal = outside_refusal(error)
    assert refusal is error, f"refused without a code: {error!r}"
    assert refusal.code == code
    assert refusal.outside_message == OUTSIDE_MESSAGES[code]
    # A reset time only for an allowance that refills.
    assert ("resets_at" in refusal.details) == (code == "usage_limit_reached")
    if code == "usage_limit_reached":
        assert isinstance(refusal.details["resets_at"], int)
    # What the app's person reads is true: nothing of it was kept.
    if "Nothing was sent." in OUTSIDE_MESSAGES[code]:
        assert await world.sent_as(APP) == []


def test_every_code_has_words_an_apps_person_can_read() -> None:
    assert set(OUTSIDE_MESSAGES) == REFUSAL_CODES
    for code, words in OUTSIDE_MESSAGES.items():
        assert words.endswith("."), code
        assert not _BARRED.search(words), (code, words)


@pytest.mark.parametrize(
    "failure",
    [
        ConnectionError("to 10.0.0.7:6379 dropped"),
        TimeoutError(),
        redis.exceptions.ConnectionError("to 10.0.0.7:6379 dropped"),
        OrganizationBusyError(),
    ],
    ids=lambda failure: type(failure).__name__,
)
def test_a_failure_that_passes_is_answered_with_when_to_ask_again(
    failure: BaseException, caplog: pytest.LogCaptureFixture
) -> None:
    refusal: Any = outside_refusal(failure)

    degraded = chat_service_degraded()
    assert (refusal.code, refusal.status_code, refusal.detail, refusal.headers) == (
        degraded.code,
        degraded.status_code,
        degraded.detail,
        degraded.headers,
    )
    assert refusal.retry_after_seconds == 30
    assert f"without a code: {type(failure).__module__}." in caplog.text
    assert not str(failure) or str(failure) not in caplog.text


@pytest.mark.parametrize(
    "failure",
    [RuntimeError("boom at /srv/app"), KeyError("secret_key"), ValueError("bad 42")],
    ids=lambda failure: type(failure).__name__,
)
def test_any_other_failure_is_answered_without_asking_again(
    failure: BaseException, caplog: pytest.LogCaptureFixture
) -> None:
    refusal: Any = outside_refusal(failure)

    assert (refusal.code, refusal.status_code) == ("request_failed", 500)
    assert refusal.retry_after_seconds is None
    assert str(failure) not in refusal.outside_message
    assert str(failure) not in str(refusal.detail)
    # The failure is logged by its type alone: what it says may carry what
    # it was handed.
    assert f"without a code: {type(failure).__module__}." in caplog.text
    assert str(failure) not in caplog.text


@pytest.mark.parametrize(
    "stop",
    [asyncio.CancelledError(), KeyboardInterrupt()],
    ids=lambda stop: type(stop).__name__,
)
def test_a_cancel_is_raised_again_rather_than_answered(stop: BaseException) -> None:
    with pytest.raises(type(stop)):
        outside_refusal(stop)
