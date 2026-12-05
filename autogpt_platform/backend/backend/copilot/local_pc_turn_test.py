"""The owner's first use of a connected computer, replayed as a whole turn
(SECRT-3953).

He connected his Windows PC, where commands and screen control were off, and
asked "whats on my screen". Otto had no tool for either, searched for
"screenshot screen capture" and got cloud tools, called ``start_desktop`` and
a ``bash_exec`` it found by search, was told both were "not available in this
session", and told him to open a chat where desktop access is enabled.

Here the same turn runs for real, up to the model: the turn's own tool list,
MCP handlers and CLI hook, and a computer that answers what its hello said.
The model's part is the calls it made that day. Nothing in the prompt helps:
it is the prompt ``dev`` has.
"""

import contextlib
import json
from collections.abc import Iterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

import pytest

from backend.copilot.capabilities.ranking import ConnectionState
from backend.copilot.capabilities.registry import reset_registry
from backend.copilot.config import ChatConfig
from backend.copilot.model import LocalExecutionTargetMetadata
from backend.copilot.prompting import get_local_pc_sdk_supplement
from backend.copilot.response_model import StreamError
from backend.copilot.sdk import retry_scenarios_test as scenarios
from backend.copilot.sdk.cli_prelaunch_turn_test import _patched_turn
from backend.copilot.sdk.security_hooks import create_security_hooks
from backend.copilot.sdk.service import stream_chat_completion_sdk
from backend.copilot.sdk.tool_adapter import (
    MCP_TOOL_PREFIX,
    create_copilot_mcp_server,
    get_copilot_tool_names,
    set_execution_context,
)
from backend.copilot.tools.local_pc_shim import ComputerUseDriver, LocalPCShim

_SVC = "backend.copilot.sdk.service"
_FOLDER = r"C:\Users\ada\AutoGPT"
_ASKED = "whats on my screen"
_SCREEN_TOOLS = {"local_pc_computer", "local_pc_computer_tools"}
# In place of a call: the user answers yes to this chat's request.
_THE_USER_APPROVES = ("the user approves", {})
_DRIVER_TOOLS = ["click", "get_window_state"]
_CATALOG = {
    "driver": {"name": "cua-driver", "version": "0.38.0"},
    "instructions": "Work window by window.",
    "tools": [
        {
            "name": "get_window_state",
            "description": "Read a window.",
            "input_schema": {"type": "object", "properties": {"pid": {}}},
        },
        {
            "name": "click",
            "description": "Click an element.",
            "input_schema": {"type": "object", "properties": {"element_token": {}}},
        },
    ],
}


@pytest.fixture(autouse=True, params=[None, "e2b-key"], ids=["no-e2b", "e2b"])
def _with_and_without_a_cloud_sandbox(request: pytest.FixtureRequest) -> Iterator[None]:
    """With E2B, as on dev and in production, the cloud desktop tools exist
    and are in the search index; without it they are in neither."""
    with patch.object(
        ChatConfig,
        "active_e2b_api_key",
        new_callable=PropertyMock,
        return_value=request.param,
    ):
        reset_registry()
        yield
        reset_registry()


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
    shim.computer_use_tools = list(_DRIVER_TOOLS) if screen else []
    shim._connection_generation = 1
    shim.commands = MagicMock()
    shim.commands.run = AsyncMock(
        return_value=MagicMock(
            exit_code=0,
            stdout="Volume in drive C",
            stderr="",
            timed_out=False,
            output_truncated=False,
        )
    )
    shim.computer = MagicMock()
    shim.computer.tools = AsyncMock(return_value=_CATALOG)
    shim.computer.call = AsyncMock(
        return_value={
            "tool": "get_window_state",
            "is_error": False,
            "content": [{"type": "text", "text": "Inbox - Mail"}],
            "structured_content": {},
        }
    )
    return shim


class _Turn:
    """What one turn gave the model, and what its calls came back with."""

    def __init__(self) -> None:
        self.tools: set[str] = set()
        self.descriptions: dict[str, str] = {}
        self.system_prompt = ""
        self.query = ""
        # Whether the CLI subprocess was started with the computer-use beta.
        self.cli_beta = False
        self.answers: list[str] = []
        self._handlers: dict[str, Any] = {}
        self._hook: Any = None

    def registered(self, **server: Any) -> MagicMock:
        """Stands in for the SDK's MCP server: keeps the tools the turn
        registered, whose handlers are what a call reaches."""
        for registered_tool in server["tools"]:
            self._handlers[registered_tool.name] = registered_tool.handler
            self.descriptions[registered_tool.name] = registered_tool.description
        return MagicMock()

    def hooks(self, *args: Any, **kwargs: Any) -> Any:
        hooks = create_security_hooks(*args, **kwargs)
        self._hook = hooks["PreToolUse"][0].hooks[0]
        return hooks

    async def call(self, name: str, args: dict[str, Any]) -> str:
        """One tool call by the model, as the CLI makes it: its PreToolUse
        hook first, then the tool's own handler."""
        verdict = await self._hook(
            {"tool_name": f"{MCP_TOOL_PREFIX}{name}", "tool_input": args},
            tool_use_id=f"call-{len(self.answers)}",
            context={},
        )
        decision = verdict.get("hookSpecificOutput", {})
        if decision.get("permissionDecision") == "deny":
            return decision["permissionDecisionReason"]
        result = await self._handlers[name](args)
        return "\n".join(
            block["text"] for block in result["content"] if block.get("type") == "text"
        )


async def _chat(
    computer: LocalPCShim,
    calls: list[tuple[str, dict[str, Any]]],
    *,
    rolled_out: bool = True,
    consent: str = "approved",
) -> _Turn:
    """One turn of a chat on *computer* in which the model makes *calls*.
    *consent* is this chat's approval when the turn begins."""
    turns = scenarios.TestStreamChatCompletionRetryIntegration()
    turn = _Turn()
    launches: list[dict] = []
    clients: list[Any] = []
    answered = [consent]

    def client(*_args: Any, **kwargs: Any) -> Any:
        launches.append(kwargs)
        mock = turns._make_client_mock(result_message=turns._make_result_message())
        inner = mock.__aenter__.return_value
        reply = inner.receive_response

        async def receive():
            for step in calls:
                if step is _THE_USER_APPROVES:
                    answered[0] = "approved"
                    continue
                turn.answers.append(await turn.call(*step))
            async for message in reply():
                yield message

        inner.receive_response = receive
        clients.append(inner)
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
    flag = AsyncMock(return_value=rolled_out)
    cli_env = MagicMock(return_value={})
    approval = AsyncMock(side_effect=lambda *_args, **_kwargs: answered[0])
    events = []
    with contextlib.ExitStack() as stack:
        stack.enter_context(_patched_turn(client, session))
        for target, value in (
            (f"{_SVC}._setup_local_pc_executor", AsyncMock(return_value=computer)),
            (f"{_SVC}._detach_turn_local_executor", AsyncMock()),
            (f"{_SVC}.approval_mode_supplement", MagicMock(return_value="")),
            (f"{_SVC}.build_sdk_env", cli_env),
            # The account's rollout flag and this chat's approval, as the
            # turn reads them and as each call reads them again.
            (f"{_SVC}.is_computer_use_enabled", flag),
            (f"{_SVC}.get_computer_use_consent", approval),
            ("backend.copilot.sdk.computer_use_tools.is_computer_use_enabled", flag),
            (
                "backend.copilot.sdk.computer_use_tools.get_computer_use_consent",
                approval,
            ),
            # The harness stubs these four; they are what is under test. Each
            # is the one the service imports: a stand-in for the setter once
            # hid a keyword the real one refused, on every turn.
            (f"{_SVC}.get_copilot_tool_names", get_copilot_tool_names),
            (f"{_SVC}.create_copilot_mcp_server", create_copilot_mcp_server),
            (f"{_SVC}.create_security_hooks", turn.hooks),
            (f"{_SVC}.set_execution_context", set_execution_context),
            ("backend.copilot.sdk.tool_adapter.create_sdk_mcp_server", turn.registered),
            # No approval mode is on, and a search reads nothing of the user's.
            ("backend.copilot.gate.gate_active", AsyncMock(return_value=False)),
            (
                "backend.copilot.tools.find_capability.load_connection_state",
                AsyncMock(return_value=ConnectionState()),
            ),
            (
                "backend.copilot.tools.session_registry.is_skills_feature_enabled",
                AsyncMock(return_value=False),
            ),
            (
                "backend.copilot.tools.session_registry.session_expert_entries",
                AsyncMock(return_value=[]),
            ),
        ):
            stack.enter_context(patch(target, value))
        try:
            async for event in stream_chat_completion_sdk(
                session_id="test-session-id",
                message=_ASKED,
                is_user_message=True,
                user_id="test-user",
                session=session,
            ):
                events.append(event)
        finally:
            set_execution_context(None, None)

    assert not [e for e in events if isinstance(e, StreamError)], events
    assert len(clients) == 1
    assert len(turn.answers) == len([c for c in calls if c is not _THE_USER_APPROVES])
    options = launches[0]["options"]
    turn.tools = {name.removeprefix(MCP_TOOL_PREFIX) for name in options.allowed_tools}
    turn.system_prompt = (
        options.system_prompt
        if isinstance(options.system_prompt, str)
        else options.system_prompt["append"]
    )
    turn.cli_beta = cli_env.call_args.kwargs["enable_computer_use_beta"]
    query = clients[0].query.call_args.args[0]
    turn.query = query if isinstance(query, str) else json.dumps(query)
    return turn


def _found(answer: str) -> list[str]:
    return [listing["name"] for listing in json.loads(answer)["capabilities"]]


# What the model called that day, in order.
_THAT_DAY: list[tuple[str, dict[str, Any]]] = [
    ("find_capability", {"query": "screenshot screen capture"}),
    ("local_pc_computer", {"tool": "get_window_state", "arguments": {"pid": 1}}),
    ("start_desktop", {}),
    ("bash_exec", {"command": "dir"}),
]


async def test_with_both_off_every_call_says_what_is_off_and_where_the_switch_is():
    computer = _computer(commands=False, screen=False)

    turn = await _chat(computer, _THAT_DAY)
    search, screen, desktop, command = turn.answers

    # The tools are in the list, off or not: that is how Otto knows what a
    # connected computer can do. Each says in a clause that it may be off.
    assert {"bash_exec", *_SCREEN_TOOLS} <= turn.tools
    assert {"bash_exec", *_SCREEN_TOOLS} <= set(turn.descriptions)
    assert not turn.tools & {"start_desktop", "desktop_browser", "grep"}
    assert (
        "The user can turn commands off on that computer: a call then says so, "
        "and how they are turned on." in turn.descriptions["bash_exec"]
    )
    assert "explicitly enabled" not in turn.descriptions["bash_exec"]
    assert (
        "Screen control can be off on that computer or not yet allowed for this "
        "chat: a call then says which, and what the user does."
        in turn.descriptions["local_pc_computer_tools"]
    )
    assert (
        "If screen control is off, the call says why and what the user does."
        in turn.descriptions["local_pc_computer"]
    )
    # Having the tools changed nothing else about the turn.
    assert turn.cli_beta is False

    # The search leads to the user's own screen and offers no cloud desktop.
    found = _found(search)
    assert found[0] == "local_pc_computer"
    assert not set(found) & {"start_desktop", "desktop_browser"}
    assert "Don't use a cloud tool from this list as a stand-in" in search

    # Each call comes back with the reason and the switch, and reaches nothing.
    assert (
        '`local_pc_computer` did not run. Screen control is off on \\"OFFICE-PC\\"'
        in (screen)
    )
    assert "AutoGPT's icon by the clock" in screen
    assert 'then \\"Computer use\\"' in screen
    computer.computer.call.assert_not_awaited()
    computer.computer.tools.assert_not_awaited()

    assert '`bash_exec` did not run. Commands are off on \\"OFFICE-PC\\"' in command
    assert "AutoGPT's icon by the clock" in command
    assert 'then \\"Commands\\"' in command
    computer.commands.run.assert_not_awaited()

    assert (
        "`start_desktop` did not run. This chat works on the user's own computer"
        in (desktop)
    )
    assert "so it has no cloud desktop" in desktop

    for answer in (search, screen, desktop, command):
        assert "not available in this session" not in answer


async def test_with_both_on_the_same_calls_reach_the_computer():
    computer = _computer(commands=True, screen=True)

    turn = await _chat(computer, _THAT_DAY)
    search, screen, desktop, command = turn.answers

    assert {"bash_exec", *_SCREEN_TOOLS} <= turn.tools
    assert turn.cli_beta is True
    assert _found(search)[0] == "local_pc_computer"

    assert "Inbox - Mail" in screen
    computer.computer.call.assert_awaited_once()
    assert computer.computer.call.await_args.args[:2] == (
        "get_window_state",
        {"pid": 1},
    )

    assert "Volume in drive C" in command
    computer.commands.run.assert_awaited_once()
    assert computer.commands.run.await_args.args == ("dir",)

    # There is still no cloud desktop here: the user's own screen is the way.
    assert "so it has no cloud desktop" in desktop
    assert "Call `local_pc_computer_tools` first" in desktop


async def test_nothing_in_the_prompt_tells_the_model_what_is_off():
    """The instructions and the message are what they are on ``dev``: the
    tools carry it."""
    turn = await _chat(_computer(commands=False, screen=False), [])

    assert get_local_pc_sdk_supplement() in turn.system_prompt
    told = turn.system_prompt + turn.query
    for phrase in ("connected_computer", "are off", "is off", "by the clock"):
        assert phrase not in told, phrase
    assert _ASKED in turn.query


@pytest.mark.parametrize(
    ("offered", "consent", "says"),
    [
        (False, "approved", 'Screen control is off on \\"OFFICE-PC\\"'),
        (True, "pending", "Screen control is off until the user allows it"),
        (True, "denied", "was asked to allow it for this chat and said no"),
    ],
)
async def test_the_screen_tools_are_there_whatever_is_off_and_a_call_says_which(
    offered: bool, consent: str, says: str
):
    computer = _computer(commands=True, screen=offered)

    turn = await _chat(computer, _THAT_DAY[1:2], consent=consent)

    assert _SCREEN_TOOLS <= turn.tools
    assert says in turn.answers[0]
    computer.computer.call.assert_not_awaited()
    # The tools being there is all that changed: the CLI subprocess starts as
    # it did for a turn without screen control.
    assert turn.cli_beta is False


async def test_outside_the_rollout_there_is_no_screen_control_to_find():
    """The feature does not exist for that account: no tool, no search
    result, no mention."""
    computer = _computer(commands=True, screen=True)

    turn = await _chat(
        computer, [_THAT_DAY[0], _THAT_DAY[2]], rolled_out=False, consent="approved"
    )
    search, desktop = turn.answers

    assert not turn.tools & _SCREEN_TOOLS
    assert not set(turn.descriptions) & _SCREEN_TOOLS
    assert "local_pc_computer" not in search
    assert "local_pc_computer" not in desktop
    assert "so it has no cloud desktop." in desktop


async def test_a_call_made_after_the_user_approves_in_the_same_turn_runs():
    """The tools are registered when the turn begins and the approval is read
    when a call is made, so a call that follows the user's yes is let through
    by the same check that refused the one before it."""
    computer = _computer(commands=True, screen=True)

    turn = await _chat(
        computer,
        [_THAT_DAY[1], _THE_USER_APPROVES, _THAT_DAY[1]],
        consent="pending",
    )

    before, after = turn.answers
    assert "Screen control is off until the user allows it" in before
    assert "Inbox - Mail" in after
    computer.computer.call.assert_awaited_once()
    # Its CLI subprocess was started before the yes, without the beta.
    assert turn.cli_beta is False
