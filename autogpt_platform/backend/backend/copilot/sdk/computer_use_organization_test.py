"""A chat whose organization keeps Otto off its members' screens.

No tool for the screen is there in its turns, no card and no pop-up asks about
one, and a call that arrives all the same is answered with why, whatever the
person allowed before. Played as a person meets it (``computer_use_harness_test``).
"""

from collections.abc import AsyncIterator
from typing import Any, get_args
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from claude_agent_sdk import ClaudeAgentOptions

from backend.api.features.local_executor import organization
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
    connected,
    held_for_a_card,
    read,
)
from backend.copilot.sdk.computer_use_policy import LOCAL_PC_COMPUTER_TOOL
from backend.copilot.sdk.computer_use_tools import LOCAL_PC_COMPUTER_TOOLS
from backend.copilot.sdk.recording_tools import RECORDING_TOOLS
from backend.copilot.sdk.tool_adapter import MCP_TOOL_PREFIX, get_copilot_tool_names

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


@pytest.mark.parametrize(
    ("says", "offered"),
    [
        (OrgComputers(name="Acme"), EVERY_SCREEN_TOOL),
        (OrgComputers(name="Acme", screens=False), set()),
    ],
    ids=["allowed", "screens-off"],
)
async def test_the_engine_launches_a_turn_with_those_tools_and_no_others(
    says: OrgComputers, offered: set[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The engine's own turn, up to what it hands the model. Either way a call
    approved earlier still reaches what runs it, or says why it doesn't."""
    for flag in (
        "LOCAL_PC_EXECUTOR",
        "LOCAL_PC_COMPUTER_USE",
        "WORKFLOW_RECORDING",
        "COPILOT_AUTO_MODE",
    ):
        monkeypatch.setenv(f"FORCE_FLAG_{flag}", "true")
    monkeypatch.setattr(
        organization, "team_org_snapshot", AsyncMock(return_value=MagicMock())
    )
    monkeypatch.setattr(
        organization,
        "orgs_db",
        lambda: MagicMock(get_org_computers=AsyncMock(return_value=says)),
    )
    monkeypatch.setattr(
        service, "_setup_local_pc_executor", AsyncMock(return_value=connected())
    )
    monkeypatch.setattr(service, "_refresh_local_folders", AsyncMock())
    monkeypatch.setattr(service, "_detach_turn_local_executor", AsyncMock())
    turns = scenarios.TestStreamChatCompletionRetryIntegration()
    launched: list[ClaudeAgentOptions] = []
    ran_with: list[set[str]] = []

    def client(*_: Any, options: ClaudeAgentOptions, **__: Any) -> Any:
        launched.append(options)
        return turns._make_client_mock(result_message=turns._make_result_message())

    async def resolve(*_: Any, mcp_handlers: dict[str, Any], **__: Any):
        ran_with.append(set(mcp_handlers))
        return
        yield

    chat = Scene().chat(organization=ACME)
    with (
        _patched_turn(client, chat, resolve=resolve),
        patch.object(service, "create_copilot_mcp_server") as served,
        patch.object(service, "get_copilot_tool_names", get_copilot_tool_names),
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
    assert allowed & EVERY_SCREEN_TOOL == offered
    groups = ("use_local_pc_computer", "use_recording")
    assert [served.call_args.kwargs[group] for group in groups] == [bool(offered)] * 2
    assert ran_with == [EVERY_SCREEN_TOOL]
