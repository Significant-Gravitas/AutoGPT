"""A chat whose organization keeps Otto off its members' screens.

Its turns have the tools for the screen all the same: each call is answered with
why it doesn't run, whatever the person allowed before, so that Otto can tell them.
No card and no pop-up asks about one. Played as a person meets it
(``computer_use_harness_test``).
"""

from collections.abc import AsyncIterator
from typing import Any, get_args
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio
from claude_agent_sdk import ClaudeAgentOptions

from backend.api.features.orgs.computers import OrgComputers
from backend.copilot.autopilot_mode import AutopilotMode
from backend.copilot.sdk import retry_scenarios_test as scenarios
from backend.copilot.sdk import service
from backend.copilot.sdk.cli_prelaunch_turn_test import _patched_turn
from backend.copilot.sdk.computer_use_harness_test import (
    ACME,
    CLICK,
    OWN,
    PASTE,
    SEE,
    USER,
    Scene,
    begin_turn,
    held_for_a_card,
    read,
)
from backend.copilot.sdk.computer_use_policy import LOCAL_PC_COMPUTER_TOOL
from backend.copilot.sdk.computer_use_tools import LOCAL_PC_COMPUTER_TOOLS
from backend.copilot.sdk.env import build_sdk_env
from backend.copilot.sdk.recording_tools import RECORDING_TOOLS
from backend.copilot.sdk.tool_adapter import (
    MCP_TOOL_PREFIX,
    get_copilot_tool_names,
    set_execution_context,
)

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


@pytest.mark.parametrize(("says", "code"), NO)
@pytest.mark.parametrize("approvals", [True, False], ids=["card", "popup"])
@pytest.mark.parametrize("allowed_before", [True, False])
async def test_the_next_turns_calls_are_told_why_and_nobody_is_asked(
    scene: Scene,
    approvals: bool,
    allowed_before: bool,
    says: OrgComputers | None,
    code: str,
) -> None:
    """Also in a chat where the pop-up never asked, as it doesn't open there."""
    scene.approvals = approvals
    chat = scene.chat(organization=ACME)
    if allowed_before:
        await scene.answer_the_popup(chat, allow=True)
    scene.rule = says

    turn = await scene.turn(chat)

    assert set(turn.tools) == EVERY_SCREEN_TOOL
    for tool in EVERY_SCREEN_TOOL:
        answer = read(await turn.tools[tool]({**SEE, "recording_id": "rec-1"}))
        assert answer["code"] == code, tool
    assert scene.cards.waiting() == []
    assert scene.sent() == []


async def test_where_nobody_refuses_the_popups_answer_decides(scene: Scene) -> None:
    """In the organization while it allows screens, and in the person's own, which has
    no such setting: no yes yet, no tools."""
    scene.approvals = False
    for id, organization_id in (("session-1", ACME), ("session-2", OWN)):
        chat = scene.chat(id=id, organization=organization_id)
        assert LOCAL_PC_COMPUTER_TOOL not in (await scene.turn(chat)).tools
        await scene.answer_the_popup(chat, allow=True)
        assert set((await scene.turn(chat)).tools) == EVERY_SCREEN_TOOL


@pytest.mark.parametrize(
    ("approvals", "whose_turn"),
    [(False, USER), (False, "somebody-else"), (True, "somebody-else")],
    ids=["popup-unanswered", "popup-another-person", "card-another-person"],
)
async def test_tools_that_were_there_to_say_no_allow_nothing_later(
    scene: Scene, approvals: bool, whose_turn: str
) -> None:
    """Screens are allowed again, but not to this turn: nobody has answered the pop-up,
    or it is another person's, and the computer is that of the chat's own."""
    scene.approvals = approvals
    chat = scene.chat(organization=ACME)
    scene.rule = OrgComputers(name="Acme", screens=False)
    turn = await begin_turn(whose_turn, chat, scene.computer)
    assert read(await turn.call(SEE))["code"] == OFF

    scene.rule = OrgComputers(name="Acme")

    assert read(await turn.call(SEE))["code"] == "COMPUTER_USE_CONSENT_REQUIRED"
    assert scene.cards.waiting() == []
    assert scene.sent() == []
    later = await begin_turn(whose_turn, chat, scene.computer)
    assert LOCAL_PC_COMPUTER_TOOL not in later.tools


async def test_a_computer_that_only_records_says_so_by_those_tools_alone(
    scene: Scene,
) -> None:
    scene.computer.capabilities = ["recording"]
    scene.computer.capability_set = frozenset(scene.computer.capabilities)
    scene.rule = OrgComputers(name="Acme", screens=False)

    turn = await scene.turn(scene.chat(organization=ACME))

    assert set(turn.tools) == {name for name, *_ in RECORDING_TOOLS}
    for tool, call in turn.tools.items():
        assert read(await call({"recording_id": "rec-1"}))["code"] == OFF, tool
    assert scene.computer.recording.mock_calls == []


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
@pytest.mark.parametrize(
    ("tool", "args"),
    [
        (LOCAL_PC_COMPUTER_TOOL, SEE),
        (LOCAL_PC_COMPUTER_TOOL, PASTE),
        ("generate_skill_from_recording", {"recording_id": "rec-1"}),
    ],
    ids=["screen", "clipboard", "recording"],
)
async def test_an_approved_call_that_waited_says_why_it_did_not_run(
    scene: Scene,
    tool: str,
    args: dict[str, Any],
    says: OrgComputers | None,
    code: str,
) -> None:
    """The person approved the card and then the switch went off, before the
    turn that would have run it."""
    chat = scene.chat("ask_first", organization=ACME)
    assert held_for_a_card(await (await scene.turn(chat)).tools[tool](args))
    await scene.answer()
    scene.rule = says

    turn = await scene.turn(chat)

    (late,) = turn.delivered
    assert code in late.content
    assert "no longer exists" not in late.content
    assert scene.sent() == []
    assert scene.computer.recording.mock_calls == []


async def test_a_card_that_was_open_already_brings_the_reason_with_its_answer(
    scene: Scene,
) -> None:
    """The switch goes off while a card waits. The same call then still waits for that
    card, and once the person approves it Otto hears why nothing ran."""
    chat = scene.chat("ask_first", organization=ACME)
    assert held_for_a_card(await (await scene.turn(chat)).call(SEE))
    scene.rule = OrgComputers(name="Acme", screens=False)

    turn = await scene.turn(chat)
    assert held_for_a_card(await turn.call(SEE))
    assert read(await turn.call(CLICK))["code"] == OFF
    assert len(scene.cards.waiting()) == 1
    await scene.answer()

    (late,) = (await scene.turn(chat)).delivered
    assert OFF in late.content
    assert scene.sent() == []


async def test_no_call_that_waited_gets_a_tool_that_the_account_has_not(
    scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The organization's no is told by the tools the chat would have without it, not
    by one whose rollout has passed the person by."""
    chat = scene.chat(organization=ACME)
    scene.rule = OrgComputers(name="Acme", screens=False)

    screen = await service._screen_tools(scene.computer, chat, USER)
    assert set(screen.held_handlers()) == EVERY_SCREEN_TOOL

    monkeypatch.setattr(service, "is_feature_enabled", AsyncMock(return_value=False))
    screen = await service._screen_tools(scene.computer, chat, USER)
    assert set(screen.held_handlers()) == {name for name, *_ in LOCAL_PC_COMPUTER_TOOLS}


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


@pytest.mark.parametrize("screens", [True, False], ids=["allowed", "screens-off"])
async def test_the_engine_launches_a_turn_with_those_tools(
    scene: Scene, screens: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The engine's own turn, up to what it hands the model, and what runs a call that
    was approved earlier. The provider's computer-use mode is only for a chat that may
    use the screen."""
    scene.rule = OrgComputers(name="Acme", screens=screens)
    monkeypatch.setattr(
        service, "_setup_local_pc_executor", AsyncMock(return_value=scene.computer)
    )
    monkeypatch.setattr(service, "_refresh_local_folders", AsyncMock())
    monkeypatch.setattr(service, "_detach_turn_local_executor", AsyncMock())
    turns = scenarios.TestStreamChatCompletionRetryIntegration()
    launched: list[ClaudeAgentOptions] = []
    ran_with: list[set[str]] = []
    answers: list[dict[str, Any]] = []

    def client(*_: Any, options: ClaudeAgentOptions, **__: Any) -> Any:
        launched.append(options)
        return turns._make_client_mock(result_message=turns._make_result_message())

    async def resolve(*_: Any, mcp_handlers: dict[str, Any], **__: Any):
        ran_with.append(set(mcp_handlers))
        answers.append(await mcp_handlers[LOCAL_PC_COMPUTER_TOOL](SEE))
        return
        yield

    chat = scene.chat(organization=ACME)
    with (
        _patched_turn(client, chat, resolve=resolve),
        patch.object(service, "create_copilot_mcp_server") as served,
        patch.object(service, "build_sdk_env", wraps=build_sdk_env) as environment,
        patch.object(service, "get_copilot_tool_names", get_copilot_tool_names),
        patch.object(service, "set_execution_context", set_execution_context),
    ):
        async for _ in service.stream_chat_completion_sdk(
            session_id=chat.session_id,
            message=chat.messages[-1].content,
            is_user_message=True,
            user_id=chat.user_id,
            session=chat,
        ):
            pass

    (launch,) = launched
    allowed = {name.removeprefix(MCP_TOOL_PREFIX) for name in launch.allowed_tools}
    assert EVERY_SCREEN_TOOL <= allowed
    groups = ("use_local_pc_computer", "use_recording")
    assert [served.call_args.kwargs[group] for group in groups] == [True] * 2
    assert environment.call_args.kwargs["enable_computer_use_beta"] is screens
    assert ran_with == [EVERY_SCREEN_TOOL]
    (answer,) = answers
    assert held_for_a_card(answer) if screens else read(answer)["code"] == OFF
