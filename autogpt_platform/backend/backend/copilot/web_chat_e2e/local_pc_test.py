"""A message sent from the web chat to a Local PC chat is answered as dev's
route answered it, whether the chat's computer is connected or not.

A Local PC chat runs its turns on a computer the person connected, in a
folder they picked there. The web send asks nothing about that computer: it
takes the message and starts the turn, and a turn that finds no computer
ends with ``local_pc_executor_unavailable``. The computer is connected the
way the desktop app connects it (``computer_test_support.py``). Like ``send_test.py``,
each scenario records the answer, the turns handed to the copilot executor
and the chat as its owner then loads it, against ``dev_answers/``.
"""

from collections.abc import Awaitable, Callable
from typing import Any

import pytest
from pytest_snapshot.plugin import Snapshot

from .harness import World
from .records import assert_answered_as_dev_did

pytestmark = pytest.mark.real_org_access

PLAN = {"message": "Plan my week"}


async def a_local_pc_chat_whose_computer_is_offline(w: World) -> dict[str, Any]:
    w.environment.setenv("FORCE_FLAG_LOCAL_PC_EXECUTOR", "true")
    you = await w.account("you")
    chat = await w.chat_on_local_pc(you, "chat")
    return await w.observe(you, chat, PLAN, reader=you)


async def a_local_pc_chat_whose_computer_is_online(w: World) -> dict[str, Any]:
    w.environment.setenv("FORCE_FLAG_LOCAL_PC_EXECUTOR", "true")
    you = await w.account("you")
    chat = await w.chat_on_local_pc(you, "chat")
    async with w.computer(you, chat):
        return await w.observe(you, chat, PLAN, reader=you)


SCENARIOS: tuple[Callable[[World], Awaitable[dict[str, Any]]], ...] = (
    a_local_pc_chat_whose_computer_is_offline,
    a_local_pc_chat_whose_computer_is_online,
)


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.__name__)
async def test_every_send_to_a_local_pc_chat_is_answered_as_dev_answered_it(
    world: World,
    snapshot: Snapshot,
    scenario: Callable[[World], Awaitable[dict[str, Any]]],
) -> None:
    observed = await scenario(world)
    assert_answered_as_dev_did(snapshot, f"send_{scenario.__name__}", observed)
