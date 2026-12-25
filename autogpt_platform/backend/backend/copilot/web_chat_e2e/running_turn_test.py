"""A message that meets a running or finished turn is answered as dev's
route answered it: follow-ups, copies and retries, Stop, and an expert's
kickoff.

Like ``send_test.py``, each scenario sends one message through the real chat
stream route and records the answer, the turns handed to the copilot
executor and the chat as its owner then loads it, against the records in
``dev_answers/`` made on dev's route. No executor runs, so a turn a scenario
starts stays running until the scenario ends it as the executor would.
"""

from collections.abc import Awaitable, Callable
from typing import Any

import pytest
from pytest_snapshot.plugin import Snapshot

from backend.copilot.pending_message_helpers import (
    PENDING_CALL_LIMIT,
    check_pending_call_rate,
)
from backend.copilot.pending_messages import MAX_PENDING_MESSAGES

from .harness import Account, World
from .records import assert_answered_as_dev_did

pytestmark = pytest.mark.real_org_access

PLAN = {"message": "Plan my week"}
KICKOFF_ARGS: dict[str, Any] = {"text": "Introduce yourself", "expert_kickoff": True}
KICKOFF = {"message": "Introduce yourself", "expert_kickoff": True}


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
    for _ in range(PENDING_CALL_LIMIT):
        await check_pending_call_rate(you.user_id)
    return await w.observe(you, chat, {"message": "Add Friday too"}, reader=you)


async def a_follow_up_with_the_days_allowance_spent(w: World) -> dict[str, Any]:
    you = await w.account("you")
    chat = await w.chat(you, "chat")
    await w.start(you, chat, "Plan my week")
    await w.spend_the_days_allowance(you)
    body = {"message": "Add Friday too"}
    return await w.observe(you, chat, body, reader=you)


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


async def _kickoff_chat(w: World) -> tuple[Account, str]:
    you = await w.account("you")
    expert = await w.expert(you)
    chat = await w.chat(you, "kickoff chat", expert_id=expert, expert_kickoff=True)
    return you, chat


SCENARIOS: tuple[Callable[[World], Awaitable[dict[str, Any]]], ...] = (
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
    a_follow_up_with_the_days_allowance_spent,
    a_send_after_the_turn_finished,
    a_send_right_after_stop,
    a_kickoff_in_a_plain_chat,
    a_kickoff_without_text,
    an_experts_kickoff,
    a_kickoff_while_another_turn_runs,
    a_kickoff_sent_again_while_it_runs,
    a_kickoff_already_answered,
    a_kickoff_stored_but_never_answered,
)


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.__name__)
async def test_every_send_to_a_running_turn_is_answered_as_dev_answered_it(
    world: World,
    snapshot: Snapshot,
    scenario: Callable[[World], Awaitable[dict[str, Any]]],
) -> None:
    observed = await scenario(world)
    assert_answered_as_dev_did(snapshot, f"send_{scenario.__name__}", observed)
