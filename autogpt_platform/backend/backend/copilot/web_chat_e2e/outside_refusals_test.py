"""Every refusal an outside app can meet reaches it with its code.

The refusal scenarios of the web sweep, sent through the chat service by an
outside app instead (``outside_test.py`` says how), plus the refusals only an
app meets. Each must raise a ``ChatRefusal`` whose code is the one listed:
none may fall back to ``temporarily_unavailable`` for want of a code, and
the words the app is told for it are copy, not the web's detail.
"""

import re
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

import pytest
from prisma.enums import SubscriptionTier

from backend.api.features.experts import experts_db
from backend.api.features.experts.reset import _archive_chats
from backend.copilot.active_turns import get_inflight_turn_limit, get_running_turn_limit
from backend.copilot.chat_client import ChatClient
from backend.copilot.chats.models import NewChat, OutgoingMessage
from backend.copilot.chats.refusals import (
    OUTSIDE_MESSAGES,
    REFUSAL_CODES,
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
    (a_copy_of_a_send_still_being_scheduled, "temporarily_unavailable"),
    (a_send_past_the_in_flight_cap, "too_many_running"),
    (a_send_without_a_plan, "plan_required"),
    (a_send_with_the_days_allowance_spent, "usage_limit_reached"),
    (a_follow_up_with_the_queue_full, "too_many_queued"),
    (a_follow_up_past_the_per_minute_cap, "slow_down"),
    (a_chat_sent_from_another_organization, "chat_not_found"),
    (a_chat_sent_from_another_team, "chat_not_found"),
    (a_chat_in_a_team_you_left, "chat_not_found"),
    (a_message_while_someone_elses_turn_runs, "chat_busy"),
    (a_message_at_the_creators_running_cap, "too_many_running"),
    (a_send_in_an_organization_whose_plan_ended, "plan_required"),
    (a_send_with_the_organizations_allowance_spent, "usage_limit_reached"),
    (a_send_to_the_sign_up_interview, "not_sendable"),
    (a_send_to_a_local_pc_chat_whose_computer_is_offline, "computer_not_connected"),
    (a_start_with_an_expert_you_never_hired, "expert_not_found"),
    (a_start_without_a_plan, "plan_required"),
    (a_start_on_a_chat_id_someone_else_took, "chat_id_in_use"),
    (a_start_in_an_organization_whose_plan_ended, "plan_required"),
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
    if code == "usage_limit_reached":
        assert isinstance(refusal.details["resets_at"], int)


def test_every_code_has_words_an_apps_person_can_read() -> None:
    assert set(OUTSIDE_MESSAGES) == REFUSAL_CODES
    for code, words in OUTSIDE_MESSAGES.items():
        assert words.endswith("."), code
        assert not _BARRED.search(words), (code, words)


def test_a_refusal_without_a_code_falls_back_and_says_so(
    caplog: pytest.LogCaptureFixture,
) -> None:
    refusal: Any = outside_refusal(RuntimeError("boom"))

    assert (refusal.code, refusal.status_code) == ("temporarily_unavailable", 503)
    assert refusal.retry_after_seconds == 30
    assert "without a code" in caplog.text
