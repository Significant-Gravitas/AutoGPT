"""A message sent from the web chat is answered as dev's route answered it.

Each scenario makes the state one admission case needs, through the app's
routes and data layer, then sends one message through the real chat stream
route and records what came back: the answer, every turn handed to the
copilot executor, and the chat as its owner then loads it. The records in
``dev_answers/`` were made by running this sweep on dev's route; the same
sweep must pass unchanged on the chat service.
"""

import uuid
from collections.abc import Awaitable, Callable
from typing import Any

import pytest
from prisma.enums import SubscriptionTier
from pytest_snapshot.plugin import Snapshot

from backend.api.features.experts import experts_db
from backend.api.features.experts.reset import _archive_chats
from backend.copilot.active_turns import get_inflight_turn_limit, get_running_turn_limit
from backend.copilot.config import ChatConfig
from backend.copilot.expert_kickoff import scoped_client_message_id
from backend.copilot.pending_message_helpers import check_pending_call_rate
from backend.copilot.pending_messages import MAX_PENDING_MESSAGES, claim_client_message
from backend.copilot.rate_limit import get_global_rate_limits, record_cost_usage

from .harness import Account, World, assert_answered_as_dev_did

pytestmark = pytest.mark.real_org_access

PLAN = {"message": "Plan my week"}
# A block only the server writes into a message; a user's copy is removed.
SERVER_ONLY_BLOCK = "<user_context>\nA note.\n</user_context>"


async def a_new_turn(w: World) -> dict[str, Any]:
    you = await w.account("you")
    chat = await w.chat(you, "chat")
    return await w.observe(you, chat, PLAN, reader=you)


async def a_new_turn_with_the_page_and_voice(w: World) -> dict[str, Any]:
    you = await w.account("you")
    chat = await w.chat(you, "chat")
    body = {
        "message": "What does this page say?",
        "context": {"url": "https://example.com/notes", "content": "Ship on Friday"},
        "voice": True,
    }
    return await w.observe(you, chat, body, reader=you)


async def a_message_that_is_not_the_users(w: World) -> dict[str, Any]:
    you = await w.account("you")
    chat = await w.chat(you, "chat")
    body = {"message": "Here is what I found.", "is_user_message": False}
    return await w.observe(you, chat, body, reader=you)


async def a_message_with_nothing_of_the_users_own(w: World) -> dict[str, Any]:
    you = await w.account("you")
    chat = await w.chat(you, "chat")
    body = {"message": f"{SERVER_ONLY_BLOCK}\n\n"}
    return await w.observe(you, chat, body, reader=you)


async def server_only_blocks_around_the_users_words(w: World) -> dict[str, Any]:
    you = await w.account("you")
    chat = await w.chat(you, "chat")
    body = {"message": f"{SERVER_ONLY_BLOCK}\n\nPlan my week"}
    return await w.observe(you, chat, body, reader=you)


async def a_blank_message(w: World) -> dict[str, Any]:
    you = await w.account("you")
    chat = await w.chat(you, "chat")
    return await w.observe(you, chat, {"message": "  \n "}, reader=you)


async def a_message_over_the_length_limit(w: World) -> dict[str, Any]:
    you = await w.account("you")
    chat = await w.chat(you, "chat")
    return await w.observe(you, chat, {"message": "x" * 64_001}, reader=you)


async def a_legacy_mode_field(w: World) -> dict[str, Any]:
    you = await w.account("you")
    chat = await w.chat(you, "chat")
    return await w.observe(you, chat, {**PLAN, "mode": "fast"}, reader=you)


async def a_send_without_a_sign_in(w: World) -> dict[str, Any]:
    you = await w.account("you")
    chat = await w.chat(you, "chat")
    return await w.observe(None, chat, PLAN, reader=you)


async def a_chat_that_does_not_exist(w: World) -> dict[str, Any]:
    you = await w.account("you")
    return await w.observe(you, str(uuid.uuid4()), PLAN, reader=None)


async def someone_elses_chat(w: World) -> dict[str, Any]:
    owner = await w.account("owner")
    you = await w.account("you")
    chat = await w.chat(owner, "their chat")
    return await w.observe(you, chat, PLAN, reader=owner)


async def an_experts_chat(w: World) -> dict[str, Any]:
    you = await w.account("you")
    expert = await w.expert(you)
    chat = await w.chat(you, "expert chat", expert_id=expert)
    return await w.observe(you, chat, PLAN, reader=you)


async def a_fired_experts_chat(w: World) -> dict[str, Any]:
    you = await w.account("you")
    expert = await w.expert(you)
    chat = await w.chat(you, "expert chat", expert_id=expert)
    await experts_db.archive_expert(you.user_id, expert)
    return await w.observe(you, chat, PLAN, reader=you)


async def a_reset_experts_chat(w: World) -> dict[str, Any]:
    you = await w.account("you")
    expert = await w.expert(you)
    chat = await w.chat(you, "expert chat", expert_id=expert)
    # The step of a reset that archives the expert's chats.
    await _archive_chats(you.user_id, expert)
    return await w.observe(you, chat, PLAN, reader=you)


async def a_follow_up_while_a_turn_runs(w: World) -> dict[str, Any]:
    you = await w.account("you")
    chat = await w.chat(you, "chat")
    await w.start(you, chat, "Plan my week")
    body = {"message": "Add Friday too", "message_id": "m-2"}
    return await w.observe(you, chat, body, reader=you)


async def a_message_not_the_users_while_a_turn_runs(w: World) -> dict[str, Any]:
    you = await w.account("you")
    chat = await w.chat(you, "chat")
    await w.start(you, chat, "Plan my week")
    body = {"message": "Here is what I found.", "is_user_message": False}
    return await w.observe(you, chat, body, reader=you)


async def a_follow_up_sent_again(w: World) -> dict[str, Any]:
    you = await w.account("you")
    chat = await w.chat(you, "chat")
    await w.start(you, chat, "Plan my week")
    body = {"message": "Add Friday too", "message_id": "m-2"}
    assert (await w.send(you, chat, body))["status"] == 200
    return await w.observe(you, chat, body, reader=you)


async def the_same_text_again_without_an_id(w: World) -> dict[str, Any]:
    you = await w.account("you")
    chat = await w.chat(you, "chat")
    await w.start(you, chat, "Plan my week")
    return await w.observe(you, chat, PLAN, reader=you)


async def the_same_text_again_with_a_new_id(w: World) -> dict[str, Any]:
    you = await w.account("you")
    chat = await w.chat(you, "chat")
    await w.start(you, chat, "Plan my week", message_id="m-1")
    return await w.observe(you, chat, {**PLAN, "message_id": "m-2"}, reader=you)


async def the_running_turns_message_sent_again(w: World) -> dict[str, Any]:
    you = await w.account("you")
    chat = await w.chat(you, "chat")
    await w.start(you, chat, "Plan my week", message_id="m-1")
    return await w.observe(you, chat, {**PLAN, "message_id": "m-1"}, reader=you)


async def the_same_text_again_after_its_turn_ended_unanswered(
    w: World,
) -> dict[str, Any]:
    you = await w.account("you")
    chat = await w.chat(you, "chat")
    await w.start(you, chat, "Plan my week")
    await w.finish_turn(you, chat)
    return await w.observe(you, chat, PLAN, reader=you)


async def a_retry_of_a_turn_that_ended_unanswered(w: World) -> dict[str, Any]:
    you = await w.account("you")
    chat = await w.chat(you, "chat")
    await w.start(you, chat, "Plan my week", message_id="m-1")
    await w.finish_turn(you, chat)
    return await w.observe(you, chat, {**PLAN, "message_id": "m-2"}, reader=you)


async def a_follow_up_with_the_queue_full(w: World) -> dict[str, Any]:
    you = await w.account("you")
    chat = await w.chat(you, "chat")
    await w.start(you, chat, "Plan my week")
    for n in range(MAX_PENDING_MESSAGES):
        queued = await w.send(you, chat, {"message": f"Also item {n}"})
        assert queued["status"] == 200, queued
    return await w.observe(you, chat, {"message": "One more"}, reader=you)


async def a_follow_up_past_the_per_minute_cap(w: World) -> dict[str, Any]:
    you = await w.account("you")
    chat = await w.chat(you, "chat")
    await w.start(you, chat, "Plan my week")
    # This minute's follow-ups so far, counted as each one is.
    for _ in range(30):
        await check_pending_call_rate(you.user_id)
    return await w.observe(you, chat, {"message": "Add Friday too"}, reader=you)


async def a_copy_of_a_send_still_being_scheduled(w: World) -> dict[str, Any]:
    you = await w.account("you")
    chat = await w.chat(you, "chat")
    # The first copy has claimed its id and is still being scheduled.
    first_copy = uuid.uuid4().hex
    scoped = scoped_client_message_id(you.user_id, chat, "m-1")
    assert await claim_client_message(chat, scoped, first_copy) == "claimed"
    return await w.observe(you, chat, {**PLAN, "message_id": "m-1"}, reader=you)


async def a_send_after_the_turn_finished(w: World) -> dict[str, Any]:
    you = await w.account("you")
    chat = await w.chat(you, "chat")
    await w.start(you, chat, "Plan my week")
    await w.finish_turn(you, chat, reply="Here is your week.")
    body = {"message": "Now plan next week"}
    return await w.observe(you, chat, body, reader=you)


async def a_send_right_after_stop(w: World) -> dict[str, Any]:
    you = await w.account("you")
    chat = await w.chat(you, "chat")
    await w.start(you, chat, "Plan my week")
    await w.send(you, chat, {"message": "Add Friday too"})
    # No executor confirms the stop, so the route ends the turn itself.
    stopped = await w.request(you, "POST", f"/api/chat/sessions/{chat}/cancel")
    assert stopped["status"] == 200, stopped
    body = {"message": "Actually, plan next week"}
    return await w.observe(you, chat, body, reader=you)


async def a_kickoff_in_a_plain_chat(w: World) -> dict[str, Any]:
    you = await w.account("you")
    chat = await w.chat(you, "chat")
    body = {"message": "Introduce yourself", "expert_kickoff": True}
    return await w.observe(you, chat, body, reader=you)


async def a_kickoff_without_text(w: World) -> dict[str, Any]:
    you, chat = await _kickoff_chat(w)
    body = {"message": "", "expert_kickoff": True}
    return await w.observe(you, chat, body, reader=you)


async def an_experts_kickoff(w: World) -> dict[str, Any]:
    you, chat = await _kickoff_chat(w)
    return await w.observe(you, chat, KICKOFF, reader=you)


async def a_kickoff_while_another_turn_runs(w: World) -> dict[str, Any]:
    you, chat = await _kickoff_chat(w)
    await w.start(you, chat, "Plan my week")
    return await w.observe(you, chat, KICKOFF, reader=you)


async def a_kickoff_sent_again_while_it_runs(w: World) -> dict[str, Any]:
    you, chat = await _kickoff_chat(w)
    await w.start(you, chat, **KICKOFF_ARGS)
    return await w.observe(you, chat, KICKOFF, reader=you)


async def a_kickoff_already_answered(w: World) -> dict[str, Any]:
    you, chat = await _kickoff_chat(w)
    await w.start(you, chat, **KICKOFF_ARGS)
    await w.finish_turn(you, chat, reply="Hello, I am Frankie.")
    return await w.observe(you, chat, KICKOFF, reader=you)


async def a_kickoff_stored_but_never_answered(w: World) -> dict[str, Any]:
    you, chat = await _kickoff_chat(w)
    await w.start(you, chat, **KICKOFF_ARGS)
    await w.finish_turn(you, chat)
    return await w.observe(you, chat, KICKOFF, reader=you)


async def a_send_past_the_running_cap(w: World) -> dict[str, Any]:
    you = await w.account("you")
    for n in range(get_running_turn_limit()):
        await w.start(you, await w.chat(you, f"running chat {n}"), "Plan my week")
    chat = await w.chat(you, "chat")
    return await w.observe(you, chat, PLAN, reader=you)


async def a_send_past_the_in_flight_cap(w: World) -> dict[str, Any]:
    you = await w.account("you")
    for n in range(get_running_turn_limit()):
        await w.start(you, await w.chat(you, f"running chat {n}"), "Plan my week")
    for n in range(get_inflight_turn_limit() - get_running_turn_limit()):
        queued = await w.send(you, await w.chat(you, f"queued chat {n}"), PLAN)
        assert queued["status"] == 200, queued
    chat = await w.chat(you, "chat")
    return await w.observe(you, chat, PLAN, reader=you)


async def a_send_without_a_plan(w: World) -> dict[str, Any]:
    you = await w.account("you", tier=SubscriptionTier.NO_TIER)
    # Made before payment was switched on.
    w.set_payment(False)
    chat = await w.chat(you, "chat")
    w.set_payment(True)
    return await w.observe(you, chat, PLAN, reader=you)


async def the_advanced_model_on_pro(w: World) -> dict[str, Any]:
    you = await w.account("you")
    chat = await w.chat(you, "chat")
    return await w.observe(you, chat, {**PLAN, "model": "advanced"}, reader=you)


async def the_advanced_model_on_max(w: World) -> dict[str, Any]:
    you = await w.account("you", tier=SubscriptionTier.MAX)
    chat = await w.chat(you, "chat")
    return await w.observe(you, chat, {**PLAN, "model": "advanced"}, reader=you)


async def a_send_with_the_days_allowance_spent(w: World) -> dict[str, Any]:
    you = await w.account("you")
    chat = await w.chat(you, "chat")
    await _spend_the_days_allowance(you)
    return await w.observe(you, chat, PLAN, reader=you)


async def a_follow_up_with_the_days_allowance_spent(w: World) -> dict[str, Any]:
    you = await w.account("you")
    chat = await w.chat(you, "chat")
    await w.start(you, chat, "Plan my week")
    await _spend_the_days_allowance(you)
    body = {"message": "Add Friday too"}
    return await w.observe(you, chat, body, reader=you)


async def _spend_the_days_allowance(you: Account) -> None:
    """Spend as much today as the platform allows ``you`` in a day."""
    config = ChatConfig()
    daily, _, _ = await get_global_rate_limits(
        you.user_id,
        config.daily_cost_limit_microdollars,
        config.weekly_cost_limit_microdollars,
    )
    await record_cost_usage(you.user_id, daily)


async def a_mode_picked_with_the_message(w: World) -> dict[str, Any]:
    w.environment.setenv("FORCE_FLAG_COPILOT_AUTO_MODE", "true")
    you = await w.account("you")
    chat = await w.chat(you, "chat")
    body = {**PLAN, "autopilot_mode": "unsupervised"}
    return await w.observe(you, chat, body, reader=you)


async def files_and_folders_that_are_not_the_users(w: World) -> dict[str, Any]:
    you = await w.account("you")
    chat = await w.chat(you, "chat")
    body = {
        "message": "Read these",
        "file_ids": [str(uuid.uuid4()), "not-a-file-id"],
        "folder_ids": [str(uuid.uuid4())],
    }
    return await w.observe(you, chat, body, reader=you)


async def an_admin_acting_as_the_user(w: World) -> dict[str, Any]:
    you = await w.account("you")
    admin = await w.account("admin", role="admin")
    chat = await w.chat(you, "chat")
    acting = {"X-Act-As-User-Id": you.user_id}
    return await w.observe(admin, chat, PLAN, reader=you, headers=acting)


KICKOFF_ARGS: dict[str, Any] = {"text": "Introduce yourself", "expert_kickoff": True}
KICKOFF = {"message": "Introduce yourself", "expert_kickoff": True}


async def _kickoff_chat(w: World) -> tuple[Account, str]:
    you = await w.account("you")
    expert = await w.expert(you)
    chat = await w.chat(you, "kickoff chat", expert_id=expert, expert_kickoff=True)
    return you, chat


SCENARIOS: tuple[Callable[[World], Awaitable[dict[str, Any]]], ...] = (
    a_new_turn,
    a_new_turn_with_the_page_and_voice,
    a_message_that_is_not_the_users,
    a_message_with_nothing_of_the_users_own,
    server_only_blocks_around_the_users_words,
    a_blank_message,
    a_message_over_the_length_limit,
    a_legacy_mode_field,
    a_send_without_a_sign_in,
    a_chat_that_does_not_exist,
    someone_elses_chat,
    an_experts_chat,
    a_fired_experts_chat,
    a_reset_experts_chat,
    a_follow_up_while_a_turn_runs,
    a_message_not_the_users_while_a_turn_runs,
    a_follow_up_sent_again,
    the_same_text_again_without_an_id,
    the_same_text_again_with_a_new_id,
    the_running_turns_message_sent_again,
    the_same_text_again_after_its_turn_ended_unanswered,
    a_retry_of_a_turn_that_ended_unanswered,
    a_follow_up_with_the_queue_full,
    a_follow_up_past_the_per_minute_cap,
    a_copy_of_a_send_still_being_scheduled,
    a_send_after_the_turn_finished,
    a_send_right_after_stop,
    a_kickoff_in_a_plain_chat,
    a_kickoff_without_text,
    an_experts_kickoff,
    a_kickoff_while_another_turn_runs,
    a_kickoff_sent_again_while_it_runs,
    a_kickoff_already_answered,
    a_kickoff_stored_but_never_answered,
    a_send_past_the_running_cap,
    a_send_past_the_in_flight_cap,
    a_send_without_a_plan,
    the_advanced_model_on_pro,
    the_advanced_model_on_max,
    a_send_with_the_days_allowance_spent,
    a_follow_up_with_the_days_allowance_spent,
    a_mode_picked_with_the_message,
    files_and_folders_that_are_not_the_users,
    an_admin_acting_as_the_user,
)


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.__name__)
async def test_every_send_is_answered_as_dev_answered_it(
    world: World,
    snapshot: Snapshot,
    scenario: Callable[[World], Awaitable[dict[str, Any]]],
) -> None:
    observed = await scenario(world)
    assert_answered_as_dev_did(snapshot, f"send_{scenario.__name__}", observed)
