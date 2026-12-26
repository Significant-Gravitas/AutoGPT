"""A chat whose organization keeps Otto off its members' screens.

No tool for the screen is there in its turns, no card and no pop-up asks about
one, and a call that arrives all the same is answered with why, whatever the
person allowed before. Played as a person meets it (``computer_use_harness_test``).
"""

from collections.abc import AsyncIterator
from typing import Any, get_args
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from backend.api.features.orgs.computers import OrgComputers
from backend.copilot.autopilot_mode import AutopilotMode
from backend.copilot.sdk.computer_use_harness_test import (
    ACME,
    CLICK,
    OWN,
    PASTE,
    SEE,
    Scene,
    held_for_a_card,
    read,
)
from backend.copilot.sdk.computer_use_tools import LOCAL_PC_COMPUTER_TOOLS
from backend.copilot.sdk.recording_tools import RECORDING_TOOLS

EVERY_SCREEN_TOOL = {name for name, *_ in [*LOCAL_PC_COMPUTER_TOOLS, *RECORDING_TOOLS]}
OFF = "COMPUTER_USE_OFF_IN_ORGANIZATION"
UNCHECKED = "COMPUTER_USE_ORGANIZATION_UNCHECKED"
# What Acme says once it no longer lets Otto use the screen, and what Otto is
# told: it was turned off, with or without the computers, or can't be read.
NO: list[Any] = [
    pytest.param(OrgComputers(name="Acme", screens=False), OFF, id="screens-off"),
    pytest.param(
        OrgComputers(name="Acme", computers=False, screens=False),
        OFF,
        id="computers-off",
    ),
    pytest.param(None, UNCHECKED, id="unreadable"),
]


@pytest_asyncio.fixture
async def scene() -> AsyncIterator[Scene]:
    with Scene().playing() as scene:
        yield scene
        await scene.settle()


@pytest.mark.parametrize(("says", "_code"), NO)
@pytest.mark.parametrize("approvals", [True, False], ids=["card", "popup"])
async def test_the_turn_has_no_tool_for_the_screen_and_nobody_is_asked(
    scene: Scene, approvals: bool, says: OrgComputers | None, _code: str
) -> None:
    scene.approvals = approvals
    chat = scene.chat(organization=ACME)
    await scene.answer_the_popup(chat, allow=True)
    assert set((await scene.turn(chat)).tools) == EVERY_SCREEN_TOOL

    scene.rule = says

    assert (await scene.turn(chat)).tools == {}
    assert scene.cards.waiting() == []
    # The person's own organization has no such setting.
    own = scene.chat(id="session-2", organization=OWN)
    await scene.answer_the_popup(own, allow=True)
    assert set((await scene.turn(own)).tools) == EVERY_SCREEN_TOOL


@pytest.mark.parametrize(("says", "code"), NO)
@pytest.mark.parametrize("mode", get_args(AutopilotMode))
async def test_a_call_that_still_arrives_is_told_why_and_opens_no_card(
    scene: Scene, mode: AutopilotMode, says: OrgComputers | None, code: str
) -> None:
    """The switch goes off while a turn runs. No approval mode is a way past
    it: an Unsupervised chat asks nobody, and its call runs no more than any."""
    turn = await scene.turn(scene.chat(mode, organization=ACME))
    scene.rule = says

    for tool in EVERY_SCREEN_TOOL:
        answer = read(await turn.tools[tool]({**SEE, "recording_id": "rec-1"}))
        assert answer["code"] == code, tool

    assert scene.cards.waiting() == []
    assert scene.sent() == []
    scene.computer.computer.tools.assert_not_awaited()
    assert scene.computer.recording.mock_calls == []


async def test_a_yes_for_the_rest_of_the_chat_does_not_outweigh_it(
    scene: Scene,
) -> None:
    chat = scene.chat(organization=ACME)
    await (await scene.turn(chat)).call(SEE)
    await scene.answer()
    turn = await scene.turn(chat)
    assert not held_for_a_card(await turn.call(CLICK))
    ran = scene.sent()

    scene.rule = OrgComputers(name="Acme", screens=False)

    assert read(await turn.call(CLICK))["code"] == OFF
    assert scene.sent() == ran
    # On again, the person's yes still stands.
    scene.rule = OrgComputers(name="Acme")
    assert not held_for_a_card(await (await scene.turn(chat)).call(CLICK))


@pytest.mark.parametrize(("says", "code"), NO)
@pytest.mark.parametrize("call", [SEE, PASTE], ids=["screen", "clipboard"])
async def test_an_approved_call_that_waited_says_why_it_did_not_run(
    scene: Scene, call: dict[str, Any], says: OrgComputers | None, code: str
) -> None:
    """The person approved the card and then the switch went off, before the
    turn that would have run it."""
    chat = scene.chat(organization=ACME)
    assert held_for_a_card(await (await scene.turn(chat)).call(call))
    await scene.answer()
    scene.rule = says

    turn = await scene.turn(chat)

    (late,) = turn.delivered
    assert code in late.content
    assert "no longer exists" not in late.content
    assert scene.sent() == []


async def test_the_page_never_opens_the_popup_there(
    scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nor in a tab from before organizations could decide this."""
    monkeypatch.setattr(
        "backend.api.features.local_executor.routes.local_executor_turned_off",
        AsyncMock(return_value=False),
    )
    scene.approvals = False
    chat = scene.chat(organization=ACME)
    assert await scene.popup_opens(chat)

    scene.rule = OrgComputers(name="Acme", screens=False)

    assert not await scene.popup_opens(chat)
    assert (await scene.status(chat)).kind == "shim"
