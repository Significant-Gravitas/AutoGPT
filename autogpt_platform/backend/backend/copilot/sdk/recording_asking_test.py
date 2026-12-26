"""How a recorded skill's dry run asks. It works the mouse and keyboard, so it
asks as computer use does, in whichever way the chat asks
(``computer_use_asking_test``)."""

from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from backend.copilot.gate import Decision, check_action, mcp_seam
from backend.copilot.sdk import computer_use_asking, recording_tools
from backend.copilot.sdk.computer_use_harness_test import (
    CLICK,
    SEE,
    Scene,
    Turn,
    held_for_a_card,
    read,
)
from backend.copilot.sdk.recording_tools_test import _two_row_recording
from backend.copilot.tools.recording_skill import generate_skill_from_recording

RUN = {
    "recording_id": "rec_2",
    "data_rows": [{"first_name": "Alice"}, {"first_name": "Bob"}],
}


@pytest_asyncio.fixture
async def scene() -> AsyncIterator[Scene]:
    with Scene().playing() as scene:
        skill = generate_skill_from_recording(_two_row_recording())
        recording_tools._state_for(scene.computer).skills["rec_2"] = skill
        yield scene
        await scene.settle()
        recording_tools._SESSION_STATE.clear()


async def dry_run(turn: Turn, args: dict[str, Any] = RUN) -> dict[str, Any]:
    return await turn.tools["dry_run_skill"](args)


def typed(scene: Scene) -> list[str]:
    sent = scene.computer.computer.sent
    return [arguments["text"] for tool, arguments, _ in sent if tool == "type_text"]


@pytest.mark.parametrize("mode", ["auto", "ask_first"])
async def test_it_asks_on_the_card_of_computer_use(scene: Scene, mode):
    chat = scene.chat(mode)

    assert held_for_a_card(await dry_run(await scene.turn(chat)))

    assert typed(scene) == []
    (card,) = scene.cards.waiting()
    assert card.instructions == "Use your computer “OFFICE-PC”"
    assert isinstance(card.payload, dict)
    assert card.payload["approve_covers_chat"] is True
    assert not await scene.popup_opens(chat)

    await scene.answer()
    turn = await scene.turn(chat)

    assert typed(scene) == ["Alice", "Bob"]
    # One yes, for the dry runs and Otto's own calls alike.
    assert not held_for_a_card(await dry_run(turn))
    assert not held_for_a_card(await turn.call(CLICK))


async def test_a_yes_to_computer_use_covers_it(scene: Scene):
    chat = scene.chat()
    await (await scene.turn(chat)).call(SEE)
    await scene.answer()

    result = await dry_run(await scene.turn(chat))

    assert read(result)["rows_attempted"] == 2
    assert typed(scene) == ["Alice", "Bob"]


async def test_a_yes_on_its_card_is_found_by_a_stop_from_another_chat(scene: Scene):
    """In a chat where nothing else has asked."""
    first = scene.chat()
    await dry_run(await scene.turn(first))
    await scene.answer(rule="allow", scope="expert")
    await scene.turn(first)

    await scene.stop_allowing(scene.chat(id="session-2"))

    assert held_for_a_card(await dry_run(await scene.turn(first)))


async def test_one_approved_before_a_stop_does_not_start_after_it(scene: Scene):
    chat = scene.chat()
    await dry_run(await scene.turn(chat))
    await scene.answer()

    await scene.stop_allowing(chat)
    turn = await scene.turn(chat)

    (late,) = turn.delivered
    assert "`dry_run_skill` was stopped" in late.content
    assert "pressed Stop allowing" in late.content
    assert typed(scene) == []


async def test_a_stop_ends_one_that_is_running(scene: Scene):
    """It types a value for each row, and each goes to the computer by itself. None is
    tried after the stop, and Otto hears of it as it does for any other call."""
    chat = scene.chat()
    await (await scene.turn(chat)).call(SEE)
    await scene.answer()
    turn = await scene.turn(chat)
    send = scene.computer.computer.call.side_effect

    async def then_stopped(*args: Any, **kwargs: Any) -> dict[str, Any]:
        result = await send(*args, **kwargs)
        if typed(scene) == ["Alice"]:
            await scene.stop_allowing(chat)
        return result

    scene.computer.computer.call.side_effect = then_stopped
    rows = [*RUN["data_rows"], {"first_name": "Carol"}]
    answer = read(await dry_run(turn, {**RUN, "data_rows": rows}))

    assert typed(scene) == ["Alice"]
    assert answer["code"] == "APPROVAL_REQUIRED"
    assert "`dry_run_skill` was stopped" in answer["error"]
    # What it did until then.
    alice, bob = answer["details"]["per_row"]
    assert alice["steps"][0]["ok"]
    assert bob["steps"] == []
    assert "pressed Stop allowing" in bob["error"]


async def test_nobody_is_asked_for_a_yes_that_nothing_could_take_back(
    scene: Scene, monkeypatch: pytest.MonkeyPatch
):
    turn = await scene.turn(scene.chat())
    out_of_reach = AsyncMock(side_effect=ConnectionError("out of reach"))
    monkeypatch.setattr(computer_use_asking, "get_redis_async", out_of_reach)

    refused = read(await dry_run(turn))

    assert "could not be checked just now" in refused["error"]
    assert scene.cards.rows == {}
    assert typed(scene) == []


async def test_an_unsupervised_chat_is_asked_nothing(scene: Scene):
    result = await dry_run(await scene.turn(scene.chat("unsupervised")))

    assert read(result)["rows_attempted"] == 2
    assert scene.cards.rows == {}


async def test_nobody_is_asked_about_one_that_cannot_go_ahead(scene: Scene):
    turn = await scene.turn(scene.chat("ask_first"))

    result = await dry_run(turn, {**RUN, "recording_id": "rec_x"})

    assert read(result)["code"] == "SKILL_NOT_GENERATED"
    assert scene.cards.rows == {}


@pytest.mark.parametrize("approvals", [False, "shadow"])
async def test_where_the_popup_asks_it_runs_on_the_popups_yes(scene: Scene, approvals):
    scene.approvals = approvals
    chat = scene.chat("ask_first")

    refused = read(await dry_run(await scene.turn(chat)))
    assert refused["code"] == "COMPUTER_USE_CONSENT_REQUIRED"
    assert typed(scene) == []

    await scene.answer_the_popup(chat, allow=True)
    result = await dry_run(await scene.turn(chat))

    assert read(result)["rows_attempted"] == 2
    assert scene.cards.rows == {}


async def test_the_popups_yes_does_not_run_it_once_approvals_are_on(scene: Scene):
    scene.approvals = False
    chat = scene.chat()
    await scene.answer_the_popup(chat, allow=True)
    turn = await scene.turn(chat)

    scene.approvals = True

    assert held_for_a_card(await dry_run(turn))
    assert typed(scene) == []


async def test_switched_on_after_the_gate_looked_it_does_not_run(
    scene: Scene, monkeypatch: pytest.MonkeyPatch
):
    """The gate was off and allowed it, which is nobody's yes on a card."""
    scene.approvals = False
    chat = scene.chat()
    await scene.answer_the_popup(chat, allow=True)
    turn = await scene.turn(chat)

    async def check_then_switch(*args: Any, **kwargs: Any) -> Decision:
        decision = await check_action(*args, **kwargs)
        scene.approvals = True
        return decision

    monkeypatch.setattr(mcp_seam, "check_action", check_then_switch)

    assert read(await dry_run(turn))["code"] == "APPROVAL_REQUIRED"
    assert typed(scene) == []
