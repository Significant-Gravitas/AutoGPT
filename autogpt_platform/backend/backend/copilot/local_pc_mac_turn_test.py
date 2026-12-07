"""The owner's first chat on his Mac, replayed as whole turns (SECRT-4001).

The Mac app had computer use turned on and macOS had not yet allowed it
(Accessibility and Screen Recording), so the chat had files and commands.
Asked what was on the screen, the model ran `screencapture` as a command,
macOS asked for Screen Recording, and the model told him to allow it "for
the app that runs me (Terminal or similar)". The app in his list was AutoGPT.
After macOS had allowed it and he had allowed computer use for the chat, in
the dialog each chat then had, the two computer use tools were in the model's
list for three turns, and it went on with `screencapture`.

The dialog is gone: a call of the tool asks on the approval system's card
(SECRT-3966). The last test here is that chat's next turn as it runs now.

Here those turns run for real, up to the model: the turn's own tool list, MCP
handlers and CLI hook, and a computer that answers what its hello said. What
the model learns, it learns from a tool: the prompt is the one ``dev`` has.
"""

from collections.abc import Iterator
from typing import Any
from unittest.mock import PropertyMock, patch

import pytest

from backend.copilot.capabilities.registry import reset_registry
from backend.copilot.config import ChatConfig
from backend.copilot.gate import held
from backend.copilot.local_pc_turn_harness_test import (
    THE_USER_APPROVES_FROM_NOW_ON,
    USER,
    a_yes_from_before,
    chat,
    computer,
)
from backend.copilot.sdk.computer_use_approvals_harness_test import Approvals
from backend.copilot.tools.local_pc_shim import LocalPCShim

_SEE_A_WINDOW: tuple[str, dict[str, Any]] = (
    "local_pc_computer",
    {"tool": "get_window_state", "arguments": {"pid": 1}},
)
_READ_THE_TOOLS: tuple[str, dict[str, Any]] = ("local_pc_computer_tools", {})
# What the model ran that day in place of computer use.
_SCREENCAPTURE: tuple[str, dict[str, Any]] = (
    "bash_exec",
    {"command": "screencapture -x /tmp/screen.png"},
)
_NAMED = (
    "Commands run as AutoGPT on that computer: what macOS asks the user to "
    "allow for a command, and what its Privacy & Security lists show, is named "
    '"AutoGPT"'
)
_ALSO = (
    "To see the screen or work in an app's window, this chat also has "
    "`local_pc_computer`."
)


@pytest.fixture(autouse=True, params=[None, "e2b-key"], ids=["no-e2b", "e2b"])
def _with_and_without_a_cloud_sandbox(request: pytest.FixtureRequest) -> Iterator[None]:
    with patch.object(
        ChatConfig,
        "active_e2b_api_key",
        new_callable=PropertyMock,
        return_value=request.param,
    ):
        reset_registry()
        yield
        reset_registry()


def _his_mac(*, allowed_by_macos: bool, says_why: bool = True) -> LocalPCShim:
    """The owner's Mac, with computer use turned on in the app. An app from
    before the reason was handed over leaves computer use out and says no
    more (*says_why* false)."""
    mac = computer(commands=True, screen=allowed_by_macos, platform="darwin")
    mac.display_name = "Nicks-MacBook-Pro"
    if not allowed_by_macos and says_why:
        mac.computer_use_problem = "accessibility+screen_recording"
    return mac


async def test_before_macos_allows_it_a_call_says_what_to_allow_and_names_autogpt():
    mac = _his_mac(allowed_by_macos=False)

    turn = await chat(mac, [_SEE_A_WINDOW, _READ_THE_TOOLS])

    for name, answer in zip(
        ("local_pc_computer", "local_pc_computer_tools"), turn.answers, strict=True
    ):
        assert (
            f"`{name}` did not run. Computer use is not working on "
            '\\"Nicks-MacBook-Pro\\": macOS has not allowed it yet.' in answer
        )
        assert "in System Settings, under Privacy & Security" in answer
        assert "under Accessibility and under Screen Recording" in answer
        assert 'It is in those lists as \\"AutoGPT\\"' in answer
        assert "then start AutoGPT again" in answer
        # What the model said that day, and what a switch that is off says.
        assert "Terminal or similar" not in answer
        assert "Computer use is off" not in answer
        assert "no other way" not in answer
    mac.computer.call.assert_not_awaited()
    mac.computer.tools.assert_not_awaited()


async def test_the_command_tool_says_whose_name_macos_asks_under():
    """He was sent to Terminal's permissions by a model that had run the
    command itself, and had been told nothing of who runs it."""
    mac = _his_mac(allowed_by_macos=False)

    turn = await chat(mac, [_SCREENCAPTURE])

    assert _NAMED in turn.descriptions["bash_exec"]
    # A command is still the model's to run: the owner said so.
    mac.commands.run.assert_awaited_once()
    assert mac.commands.run.await_args.args == ("screencapture -x /tmp/screen.png",)


async def test_none_of_it_is_in_the_prompt_or_the_message():
    """The owner: "Don't put that in the main prompt please. I meant to
    ensure that the tool calls and such work well"."""
    turn = await chat(_his_mac(allowed_by_macos=False), [_SEE_A_WINDOW])

    for told in (turn.system_prompt, turn.query):
        assert "Privacy & Security" not in told
        assert "Screen Recording" not in told
        assert "Commands run as AutoGPT" not in told
        assert "local_pc_computer" not in told


async def test_an_older_app_gives_no_reason_and_the_call_says_what_is_known():
    mac = _his_mac(allowed_by_macos=False, says_why=False)

    turn = await chat(mac, [_SEE_A_WINDOW])
    [answer] = turn.answers

    assert (
        '`local_pc_computer` did not run. Computer use is off on \\"Nicks-MacBook-Pro\\": '
        "AutoGPT on that computer is not offering it" in answer
    )
    assert "macOS" not in answer
    mac.computer.call.assert_not_awaited()


async def test_once_it_is_allowed_the_command_tool_points_at_the_screens_own_tool():
    """The three turns in which the model had computer use and ran
    `screencapture`. What it is given now, at the tool it reached for."""
    mac = _his_mac(allowed_by_macos=True)

    turn = await chat(
        mac, [_SCREENCAPTURE, _SEE_A_WINDOW], approvals=await a_yes_from_before(mac)
    )
    command, window = turn.answers

    assert {"bash_exec", "local_pc_computer", "local_pc_computer_tools"} <= turn.tools
    assert turn.cli_beta is True
    assert _ALSO in turn.descriptions["bash_exec"]
    # Both ways work: neither is refused for the other.
    assert "Volume in drive C" in command
    mac.commands.run.assert_awaited_once()
    assert "Inbox - Mail" in window
    mac.computer.call.assert_awaited_once()


async def test_a_turn_without_the_screens_tool_is_not_pointed_at_it():
    """Outside the rollout there is no such tool, and a permission can take
    it from a turn."""
    outside = await chat(_his_mac(allowed_by_macos=True), [], rolled_out=False)
    taken = await chat(
        _his_mac(allowed_by_macos=True), [], taken=frozenset({"local_pc_computer"})
    )

    for turn in (outside, taken):
        assert "local_pc_computer" not in turn.tools
        assert "local_pc_computer`" not in turn.descriptions["bash_exec"]
        assert _NAMED in turn.descriptions["bash_exec"]


async def test_a_windows_computer_is_told_nothing_of_macos():
    """Windows asks a person nothing of this kind."""
    turn = await chat(computer(commands=True, screen=True), [])

    assert "macOS" not in turn.descriptions["bash_exec"]
    assert "Commands run as" not in turn.descriptions["bash_exec"]
    assert _ALSO in turn.descriptions["bash_exec"]


async def test_his_chats_first_computer_use_call_asks_on_a_card_and_his_yes_runs_it():
    """macOS has allowed AutoGPT, and this chat answered the dialog that used
    to ask. That dialog is not the ask any more: the first call of the
    screen's own tool waits on the approval system's card, a command goes on
    working beside it, and after his "from now on" the same turn sees the
    window."""
    mac = _his_mac(allowed_by_macos=True)
    approvals = Approvals(USER)

    turn = await chat(
        mac,
        [_SCREENCAPTURE, _SEE_A_WINDOW, THE_USER_APPROVES_FROM_NOW_ON, _SEE_A_WINDOW],
        approvals=approvals,
    )
    command, waiting, window = turn.answers

    assert "Volume in drive C" in command
    assert "Held for the user's approval" in waiting
    assert "Inbox - Mail" in window
    # The call made again ran on the card's approval, which it spent.
    assert approvals.rows == {}
    mac.computer.call.assert_awaited_once()

    # His answer wakes the chat. The call it was for has run, once.
    await chat(mac, [], approvals=approvals, message=held.WAKE_MESSAGE)

    mac.computer.call.assert_awaited_once()
    # And the next turn asks nothing: the yes was for this Mac from now on.
    later = await chat(mac, [_SEE_A_WINDOW], approvals=approvals, message="and now?")
    assert "Inbox - Mail" in later.answers[0]
    assert approvals.rows == {}
