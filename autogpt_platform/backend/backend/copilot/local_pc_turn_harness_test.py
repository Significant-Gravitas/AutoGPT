"""A whole SDK turn of a chat on a connected computer, for
``local_pc_turn_test``: the turn's own tool list, MCP handlers and CLI hook,
a computer that answers what its hello said, and the model's part played by a
list of the calls it makes. No tests of its own.

Everything the service does between the user's message and the model runs
for real, the approval system included where a test hands one in
(``sdk/computer_use_approvals_harness_test``). What stands in: the model, the
computer at the other end of the connection, and the stores a unit test has
not got.
"""

import contextlib
import json
from collections.abc import Iterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

from backend.copilot import context
from backend.copilot.capabilities.ranking import ConnectionState
from backend.copilot.gate import chat_rules, held
from backend.copilot.model import (
    AutopilotMode,
    ChatSession,
    LocalExecutionTargetMetadata,
)
from backend.copilot.permissions import CopilotPermissions
from backend.copilot.response_model import StreamError
from backend.copilot.sdk import retry_scenarios_test as scenarios
from backend.copilot.sdk.cli_prelaunch_turn_test import _patched_turn
from backend.copilot.sdk.computer_use_approval import use_subject_key
from backend.copilot.sdk.computer_use_approvals_harness_test import Approvals
from backend.copilot.sdk.computer_use_reviews_harness_test import Reviews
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
_SCREEN = "backend.copilot.sdk.computer_use_tools"
FOLDER = r"C:\Users\ada\AutoGPT"
ASKED = "whats on my screen"
USER = "test-user"
# In place of a call, the user answers the card that waits in the chat:
# Approve, or the menu's "Approve computer use on “OFFICE-PC” from now on".
THE_USER_APPROVES = ("the user approves", {})
THE_USER_APPROVES_FROM_NOW_ON = ("the user approves from now on", {})
_ANSWERS = (THE_USER_APPROVES, THE_USER_APPROVES_FROM_NOW_ON)
# The shared turn patches stand in for this lookup, which reads Redis; with
# an approval system handed in, it reads that instead.
_ANSWERED_CARDS = held.answered
Call = tuple[str, dict[str, Any]]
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


def computer(*, commands: bool, screen: bool, platform: str = "windows") -> LocalPCShim:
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
    shim.allowed_root = FOLDER
    shim.capabilities = capabilities
    shim.capability_set = frozenset(capabilities)
    shim.computer_use_driver = (
        ComputerUseDriver(name="cua-driver", version="0.38.0", runtime="direct")
        if screen
        else None
    )
    shim.computer_use_tools = ["click", "get_window_state"] if screen else []
    shim._connection_generation = 1
    _answers(shim)
    return shim


def _answers(shim: LocalPCShim) -> None:
    """What the computer answers a command and a screen call with."""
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


async def a_yes_from_before(shim: LocalPCShim) -> Approvals:
    """The approval system of an account whose user once chose "Approve
    computer use on “OFFICE-PC” from now on", for Otto in every chat."""
    with Approvals(USER).in_place() as approvals:
        await chat_rules.set_scoped_rule(
            "expert", USER, None, use_subject_key(shim.machine_id), "allow"
        )
    return approvals


class Turn:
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

    def read(self, options: Any, query: Any, cli_env: MagicMock) -> None:
        """Keep what the turn handed the CLI and the model."""
        self.tools = {n.removeprefix(MCP_TOOL_PREFIX) for n in options.allowed_tools}
        prompt = options.system_prompt
        self.system_prompt = prompt if isinstance(prompt, str) else prompt["append"]
        self.query = query if isinstance(query, str) else json.dumps(query)
        self.cli_beta = cli_env.call_args.kwargs["enable_computer_use_beta"]


async def chat(
    shim: LocalPCShim,
    calls: list[Call],
    *,
    rolled_out: bool = True,
    approvals: Approvals | None = None,
    reviews: Reviews | None = None,
    mode: AutopilotMode | None = None,
    message: str = ASKED,
    taken: frozenset[str] = frozenset(),
) -> Turn:
    """One turn of a chat on *shim* in which the model makes *calls*.
    *approvals* is the approval system as the account has it, kept from turn
    to turn; without one the account has no approval system, and a
    computer-use call asks on a review card in *reviews*, the review table as
    it stands (an empty one when left out). *mode* is the chat's, Auto when
    left out. *message* starts the turn. *taken* are tools the turn's
    permissions take away."""
    turns = scenarios.TestStreamChatCompletionRetryIntegration()
    turn = Turn()
    launches: list[dict] = []
    clients: list[Any] = []
    cli_env = MagicMock(return_value={})

    def client(*_args: Any, **kwargs: Any) -> Any:
        launches.append(kwargs)
        mock = turns._make_client_mock(result_message=turns._make_result_message())
        clients.append(
            _calling(mock.__aenter__.return_value, turn, calls, approvals, reviews)
        )
        return mock

    session = _session_on_the_computer(turns, mode, message)
    events = []
    with contextlib.ExitStack() as stack:
        stack.enter_context(_patched_turn(client, session))
        for target, value in {
            **_the_computer(shim, rolled_out),
            **_the_turns_own_parts(turn, cli_env),
            **_stores_a_unit_test_has_not_got(approvals),
        }.items():
            stack.enter_context(patch(target, value))
        if approvals is not None:
            stack.enter_context(approvals.in_place())
            stack.enter_context(patch.object(held, "answered", _ANSWERED_CARDS))
        else:
            reviews = reviews if reviews is not None else Reviews(USER)
            stack.enter_context(reviews.in_place())
        with _context_cleared_after():
            events = [event async for event in _stream(session, message, taken)]

    assert not [e for e in events if isinstance(e, StreamError)], events
    assert len(clients) == 1
    assert len(turn.answers) == len([c for c in calls if c not in _ANSWERS])
    turn.read(launches[0]["options"], clients[0].query.call_args.args[0], cli_env)
    return turn


def _calling(
    inner: Any,
    turn: Turn,
    calls: list[Call],
    approvals: Approvals | None,
    reviews: Reviews | None,
) -> Any:
    """The model: it makes *calls*, in order, before it replies. The user
    answers a card between two of them: the approval system's, or a review
    card where the account has no approval system."""
    reply = inner.receive_response

    async def receive():
        for step in calls:
            if step in _ANSWERS and approvals is not None:
                await approvals.answer(
                    rule="allow" if step is THE_USER_APPROVES_FROM_NOW_ON else None
                )
                continue
            if step in _ANSWERS:
                assert reviews is not None
                await reviews.answer(remember=step is THE_USER_APPROVES_FROM_NOW_ON)
                continue
            turn.answers.append(await turn.call(*step))
        async for message in reply():
            yield message

    inner.receive_response = receive
    return inner


def _session_on_the_computer(
    turns: Any, mode: AutopilotMode | None, message: str
) -> ChatSession:
    session = turns._make_session()
    # The route saves the message before the turn runs, so the turn finds it
    # already in the session and doesn't save it again.
    session.messages[-1].content = message
    session.metadata = session.metadata.model_copy(
        update={
            # A chat on a computer is one a person opened in the web app.
            "origin": "interactive",
            "autopilot_mode": mode,
            "execution_target": LocalExecutionTargetMetadata(
                machine_id="machine-1",
                directory_ref="directory-1",
                allowed_root=FOLDER,
                root_fingerprint="a" * 64,
                root_grant="grant-1",
                revision=1,
            ),
        }
    )
    return session


def _the_computer(shim: LocalPCShim, rolled_out: bool) -> dict[str, Any]:
    """The connected computer and the account's rollout flag, as the turn
    reads them and as each call reads them again."""
    flag = AsyncMock(return_value=rolled_out)
    return {
        f"{_SVC}._setup_local_pc_executor": AsyncMock(return_value=shim),
        f"{_SVC}._detach_turn_local_executor": AsyncMock(),
        f"{_SVC}.is_computer_use_enabled": flag,
        f"{_SCREEN}.is_computer_use_enabled": flag,
    }


def _the_turns_own_parts(turn: Turn, cli_env: MagicMock) -> dict[str, Any]:
    """The harness stubs the first four; they are what is under test. Each is
    the one the service imports: a stand-in for the setter once hid a keyword
    the real one refused, on every turn."""
    return {
        f"{_SVC}.get_copilot_tool_names": get_copilot_tool_names,
        f"{_SVC}.create_copilot_mcp_server": create_copilot_mcp_server,
        f"{_SVC}.create_security_hooks": turn.hooks,
        f"{_SVC}.set_execution_context": set_execution_context,
        "backend.copilot.sdk.tool_adapter.create_sdk_mcp_server": turn.registered,
        f"{_SVC}.build_sdk_env": cli_env,
        f"{_SVC}.approval_mode_supplement": MagicMock(return_value=""),
    }


def _stores_a_unit_test_has_not_got(approvals: Approvals | None) -> dict[str, Any]:
    """A search reads nothing of the user's. Without *approvals* the account
    has no approval system; with it the gate runs on its stores, and what a
    result read from outside is judged by passes through. The read-screen
    switch is off either way: a turn here must not depend on how a flag
    happens to be set where the tests run."""
    gate: dict[str, Any] = (
        {"backend.copilot.gate.gate_active": AsyncMock(return_value=False)}
        if approvals is None
        else {
            # In place of saving an answered card's result as a row of the chat.
            f"{_SVC}.persist_pending_as_user_rows": AsyncMock(return_value=True),
            "backend.copilot.sdk.tool_adapter.release_non_registry_read": AsyncMock(
                return_value=None
            ),
            "backend.copilot.sdk.tool_adapter.screen_non_registry_read": AsyncMock(
                side_effect=lambda *args, **_kwargs: args[4]
            ),
        }
    )
    return {
        **gate,
        "backend.copilot.gate.reads.screen_mode": AsyncMock(return_value="off"),
        "backend.copilot.tools.find_capability.load_connection_state": AsyncMock(
            return_value=ConnectionState()
        ),
        "backend.copilot.tools.session_registry.is_skills_feature_enabled": AsyncMock(
            return_value=False
        ),
        "backend.copilot.tools.session_registry.session_expert_entries": AsyncMock(
            return_value=[]
        ),
    }


@contextlib.contextmanager
def _context_cleared_after() -> Iterator[None]:
    try:
        yield
    finally:
        context.set_execution_context(None, None)


def _stream(session: ChatSession, message: str, taken: frozenset[str]) -> Any:
    return stream_chat_completion_sdk(
        session_id="test-session-id",
        message=message,
        is_user_message=True,
        user_id=USER,
        session=session,
        permissions=CopilotPermissions(tools=sorted(taken)) if taken else None,
    )
