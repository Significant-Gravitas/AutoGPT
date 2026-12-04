"""A whole turn of a chat that works on the user's own computer: what Otto
is told about that computer, and which tools the turn has (SECRT-3953).

The input is what the computer said in its hello, the account's rollout flag
and this chat's approval; the output is what reaches the model.
"""

import contextlib
import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.copilot.local_pc_access import CONNECTED_COMPUTER_TAG
from backend.copilot.model import ChatSession, LocalExecutionTargetMetadata
from backend.copilot.prompting import get_local_pc_sdk_supplement
from backend.copilot.response_model import StreamError
from backend.copilot.sdk import retry_scenarios_test as scenarios
from backend.copilot.sdk.cli_prelaunch_turn_test import _patched_turn
from backend.copilot.sdk.service import stream_chat_completion_sdk
from backend.copilot.sdk.tool_adapter import MCP_TOOL_PREFIX, get_copilot_tool_names
from backend.copilot.tools.local_pc_shim import ComputerUseDriver, LocalPCShim

_SVC = "backend.copilot.sdk.service"
_FOLDER = r"C:\Users\ada\AutoGPT"
_ASKED = "whats on my screen"


def _computer(
    *, commands: bool, screen: bool, platform: str = "windows"
) -> LocalPCShim:
    """A connected computer, as its hello described it."""
    capabilities = ["files"]
    if commands:
        capabilities.append("shell")
    if screen:
        capabilities.append("computer_use")
    shim = LocalPCShim.__new__(LocalPCShim)
    shim.sandbox_id = "test-session-id"
    shim.machine_id = "machine-1"
    shim.display_name = "OFFICE-PC"
    shim.platform = platform
    shim.arch = "x86_64"
    shim.allowed_root = _FOLDER
    shim.capabilities = capabilities
    shim.capability_set = frozenset(capabilities)
    shim.computer_use_driver = (
        ComputerUseDriver(name="cua-driver", version="0.38.0", runtime="direct")
        if screen
        else None
    )
    shim.computer_use_tools = ["click", "get_window_state"] if screen else []
    shim._connection_generation = 1
    return shim


class _Turn:
    """What one turn handed the model."""

    def __init__(
        self, query: Any, options: Any, session: ChatSession, context: MagicMock
    ) -> None:
        self.query = query if isinstance(query, str) else json.dumps(query)
        # What the turn's tools read: a refusal and a search go by these.
        self.hidden = context.call_args.kwargs["hidden_tools"]
        self.access = context.call_args.kwargs["local_pc_access"]
        self.system_prompt = (
            options.system_prompt
            if isinstance(options.system_prompt, str)
            else options.system_prompt["append"]
        )
        self.tools = {
            name.removeprefix(MCP_TOOL_PREFIX) for name in options.allowed_tools
        }
        self.stored = "\n".join(m.content or "" for m in session.messages)

    @property
    def block(self) -> str:
        open_tag, close_tag = (
            f"<{CONNECTED_COMPUTER_TAG}>",
            f"</{CONNECTED_COMPUTER_TAG}>",
        )
        assert self.query.count(open_tag) == 1
        return self.query.split(open_tag, 1)[1].split(close_tag, 1)[0]


async def _turn_on(
    computer: LocalPCShim, *, rolled_out: bool = True, consent: str = "approved"
) -> _Turn:
    turns = scenarios.TestStreamChatCompletionRetryIntegration()
    clients: list[Any] = []
    launches: list[dict] = []

    def client(*_args, **kwargs):
        launches.append(kwargs)
        mock = turns._make_client_mock(result_message=turns._make_result_message())
        clients.append(mock.__aenter__.return_value)
        return mock

    session = turns._make_session()
    # The route saves the message before the turn runs, so the turn finds it
    # already in the session and doesn't save it again.
    session.messages[-1].content = _ASKED
    session.metadata = session.metadata.model_copy(
        update={
            "execution_target": LocalExecutionTargetMetadata(
                machine_id="machine-1",
                directory_ref="directory-1",
                allowed_root=_FOLDER,
                root_fingerprint="a" * 64,
                root_grant="grant-1",
                revision=1,
            )
        }
    )
    events = []
    context = MagicMock()
    with contextlib.ExitStack() as stack:
        stack.enter_context(_patched_turn(client, session))
        for target, value in (
            # The harness stubs both; the tool list is what is under test.
            ("get_copilot_tool_names", MagicMock(wraps=get_copilot_tool_names)),
            ("set_execution_context", context),
            ("_setup_local_pc_executor", AsyncMock(return_value=computer)),
            ("_detach_turn_local_executor", AsyncMock()),
            ("is_computer_use_enabled", AsyncMock(return_value=rolled_out)),
            ("get_computer_use_consent", AsyncMock(return_value=consent)),
            ("approval_mode_supplement", MagicMock(return_value="")),
        ):
            stack.enter_context(patch(f"{_SVC}.{target}", value))
        async for event in stream_chat_completion_sdk(
            session_id="test-session-id",
            message=_ASKED,
            is_user_message=True,
            user_id="test-user",
            session=session,
        ):
            events.append(event)

    assert not [e for e in events if isinstance(e, StreamError)], events
    assert len(clients) == 1
    return _Turn(
        clients[0].query.call_args.args[0],
        launches[0]["options"],
        session,
        context,
    )


async def test_the_owners_first_use_says_what_is_off_and_where_the_switch_is():
    """Commands and screen control were off on his PC. Otto was given
    instructions that said ``bash_exec`` runs on his machine, no tool for it,
    and nothing at all about his screen."""
    turn = await _turn_on(_computer(commands=False, screen=False))

    assert 'the user\'s own computer, "OFFICE-PC" (Windows)' in turn.block
    assert f"in the folder `{_FOLDER}`" in turn.block
    assert "- Files are on, inside that folder." in turn.block
    assert '- Commands are off on "OFFICE-PC"' in turn.block
    assert 'then "Commands"' in turn.block
    assert '- Screen control is off on "OFFICE-PC"' in turn.block
    assert 'then "Computer use"' in turn.block
    assert not turn.tools & {
        "bash_exec",
        "grep",
        "start_desktop",
        "desktop_browser",
        "local_pc_computer",
        "local_pc_computer_tools",
    }
    assert {"read_file", "write_file", "edit_file", "glob"} <= turn.tools
    # A call to one that slips through, and a search, go by the same view.
    assert turn.access.commands_off == "not_offered"
    assert turn.access.screen_off == "not_offered"
    assert turn.access.hidden_tools() <= turn.hidden


async def test_everything_on_names_the_tools_and_the_turn_has_them():
    turn = await _turn_on(_computer(commands=True, screen=True, platform="darwin"))

    assert "- Commands are on: `bash_exec` runs them with its POSIX shell" in turn.block
    assert "- Screen control is on. Call `local_pc_computer_tools` first" in turn.block
    assert {"bash_exec", "grep", "local_pc_computer", "local_pc_computer_tools"} <= (
        turn.tools
    )
    assert not turn.tools & {"start_desktop", "desktop_browser"}


@pytest.mark.parametrize(
    ("rolled_out", "offered", "consent", "sentence"),
    [
        (False, True, "approved", "is not available for this account yet"),
        (True, False, "approved", 'Screen control is off on "OFFICE-PC"'),
        (True, True, "pending", "off until the user allows it for this chat"),
        (True, True, "denied", "was asked to allow it for this chat and said no"),
    ],
)
async def test_screen_control_off_says_which_of_the_reasons_it_is(
    rolled_out: bool, offered: bool, consent: str, sentence: str
):
    turn = await _turn_on(
        _computer(commands=True, screen=offered),
        rolled_out=rolled_out,
        consent=consent,
    )

    assert sentence in turn.block
    assert "local_pc_computer" not in turn.block
    assert not turn.tools & {"local_pc_computer", "local_pc_computer_tools"}


@pytest.mark.parametrize("commands", [True, False])
@pytest.mark.parametrize("screen", [True, False])
async def test_the_turn_is_told_of_no_tool_it_does_not_have(
    commands: bool, screen: bool
):
    """The static instructions and the turn's own block, read together."""
    turn = await _turn_on(_computer(commands=commands, screen=screen))

    told = turn.system_prompt + turn.block
    for name in (
        "bash_exec",
        "grep",
        "start_desktop",
        "desktop_browser",
        "local_pc_computer",
        "local_pc_computer_tools",
    ):
        if name not in turn.tools:
            assert f"`{name}`" not in told, name
    assert get_local_pc_sdk_supplement() in turn.system_prompt


async def test_the_block_is_sent_with_the_turn_and_stored_with_none():
    """What is on can change before the next message, so a stored copy would
    go on saying what was true when it was written."""
    turn = await _turn_on(_computer(commands=False, screen=False))

    assert CONNECTED_COMPUTER_TAG in turn.query
    assert CONNECTED_COMPUTER_TAG not in turn.stored
    assert _ASKED in turn.stored
