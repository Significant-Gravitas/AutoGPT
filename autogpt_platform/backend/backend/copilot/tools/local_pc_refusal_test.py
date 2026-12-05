"""A tool of the chat's computer that is off or not there answers with why,
and how the user turns it on, every way the call can arrive (SECRT-3953).

Otto called ``start_desktop`` and ``bash_exec`` in a Local PC chat whose
computer had computer use and commands off. Both answered "not available
in this session", which it told the user as "open a chat where desktop access
is enabled".
"""

import json
from collections.abc import Iterator
from unittest.mock import AsyncMock, patch

import pytest

from backend.copilot.context import set_execution_context
from backend.copilot.local_pc_access import _TAKEN_AS, LocalPCAccess, off_sentence
from backend.copilot.model import LocalExecutionTargetMetadata
from backend.copilot.permissions import ALL_TOOL_NAMES, CopilotPermissions
from backend.copilot.sdk.security_hooks import create_security_hooks
from backend.copilot.sdk.tool_adapter import (
    MCP_TOOL_PREFIX,
    _normalize_hidden_tool_names,
)

from . import execute_tool
from ._test_data import make_session
from .capability_gates import (
    gate_denied,
    gate_denied_error,
    local_pc_answer,
    off_on_the_computer,
    tool_refused_message,
)
from .describe_capability import DescribeCapabilityTool
from .local_pc_shim import LocalPCShim
from .models import ErrorResponse
from .run_capability import RunCapabilityTool
from .start_desktop import StartDesktopTool

USER = "user-local-pc"
OLD_ANSWER = "not available in this session"
# The two computer use tools: the one that acts and the one that lists.
ACTS = "local_pc_computer"
CATALOG = "local_pc_computer_tools"


def _computer(*, commands: bool, platform: str = "windows") -> LocalPCShim:
    shim = LocalPCShim.__new__(LocalPCShim)
    shim.display_name = "OFFICE-PC"
    shim.platform = platform
    shim.allowed_root = "C:\\work"
    capabilities = {"files", "shell"} if commands else {"files"}
    shim.capability_set = frozenset(capabilities)
    return shim


@pytest.fixture
def session():
    return make_session(USER)


@pytest.fixture(autouse=True)
def _clear_the_turn() -> Iterator[None]:
    yield
    set_execution_context(None, None)


def _in_a_local_pc_turn(
    session,
    *,
    commands: bool = False,
    platform: str = "windows",
    screen_off: str | None = "not_offered",
    also_hidden: frozenset[str] = frozenset(),
    permissions: CopilotPermissions | None = None,
) -> LocalPCAccess:
    """The turn as the engine sets it up for a chat on a connected computer.
    *also_hidden* and *permissions* are what the turn's own gates took."""
    computer = _computer(commands=commands, platform=platform)
    access = LocalPCAccess(
        name=computer.display_name,
        platform=platform,
        commands=commands,
        screen_off=screen_off,
    )
    set_execution_context(
        USER,
        session,
        sandbox=computer,
        permissions=permissions,
        hidden_tools=access.hidden_tools() | also_hidden,
        local_pc_access=access,
    )
    return access


def _as_a_permission_is_answered(session, name: str) -> str:
    """What a turn that is on no computer answers a call to *name* its
    permissions took."""
    set_execution_context(USER, session, hidden_tools=frozenset({name}))
    answer = tool_refused_message(name)
    assert OLD_ANSWER in answer
    return answer


async def _hook_reason(name: str) -> str:
    """What the CLI's hook answers a call to *name* the turn did not list."""
    pre = create_security_hooks(USER, allowed_tools=set())["PreToolUse"][0].hooks[0]
    result = await pre(
        {"tool_name": f"{MCP_TOOL_PREFIX}{name}", "tool_input": {}},
        tool_use_id=None,
        context={},
    )
    return result["hookSpecificOutput"]["permissionDecisionReason"]


async def _call(session, name: str, args: dict) -> dict:
    result = await execute_tool(
        name, args, USER, session, "call-1", disabled_groups=[], disabled_tools=[]
    )
    assert result.success is False
    return json.loads(result.output)


class TestCommandsOff:
    """``bash_exec`` is in the turn's tool list whether or not the computer
    offers commands; a call is where the model learns they are off."""

    def test_the_turn_still_has_the_tool(self, session):
        _in_a_local_pc_turn(session, commands=False)
        assert not gate_denied("bash_exec")

    async def test_a_call_says_why_and_where_the_switch_is(self, session):
        access = _in_a_local_pc_turn(session, commands=False)
        body = await _call(session, "bash_exec", {"command": "dir"})
        assert body["error"] == "tool_disabled"
        assert body["message"] == (
            "`bash_exec` did not run. "
            f"{off_sentence('commands', 'not_offered', access)} Tell the user "
            "what is off and how it is turned on, as said here, and offer no "
            "other way around it."
        )
        assert 'then "Commands"' in body["message"]
        assert OLD_ANSWER not in body["message"]

    async def test_it_is_refused_before_the_user_is_asked_to_approve_it(self, session):
        """In Ask First the call would otherwise raise an approval card for a
        command that cannot run."""
        _in_a_local_pc_turn(session, commands=False)
        with patch(
            "backend.copilot.gate.check_action",
            AsyncMock(side_effect=AssertionError("the approval gate was asked")),
        ):
            body = await _call(session, "bash_exec", {"command": "dir"})
        assert 'Commands are off on "OFFICE-PC"' in body["message"]

    def test_it_is_read_from_the_computer_when_the_call_is_made(self, session):
        """Not from what the turn saw when it began: the user may have turned
        commands on, or off, since."""
        _in_a_local_pc_turn(session, commands=False)
        assert off_on_the_computer("bash_exec") is not None
        set_execution_context(
            USER, session, sandbox=_computer(commands=True), hidden_tools=frozenset()
        )
        assert off_on_the_computer("bash_exec") is None

    def test_nothing_else_is_off_on_the_computer_this_way(self, session):
        _in_a_local_pc_turn(session, commands=False)
        assert off_on_the_computer("web_search") is None
        assert off_on_the_computer("read_workspace_file") is None

    def test_a_cloud_chat_has_no_computer_to_be_off(self, session):
        set_execution_context(USER, session)
        assert off_on_the_computer("bash_exec") is None

    @pytest.mark.parametrize("platform", ["darwin", "windows"])
    def test_grep_stays_hidden_and_says_what_works_meanwhile(self, session, platform):
        """On Windows too, where `findstr` would need the commands that are
        off: the model is not sent to `bash_exec` to be refused there."""
        access = _in_a_local_pc_turn(session, commands=False, platform=platform)
        refusal = tool_refused_message("grep")
        assert refusal == (
            "`grep` did not run. "
            f"{off_sentence('commands', 'not_offered', access)} Until then, "
            "find files with `glob` and read one with `read_file`."
        )
        assert "bash_exec" not in refusal


class TestAToolTheTurnsPermissionsTook:
    """Answered as a permission is answered in any chat, whatever is off on
    the computer as well: the switch there would not bring the tool back, so
    naming it sends the user to do something that does not help."""

    @pytest.mark.parametrize("commands", [True, False], ids=["on", "off"])
    @pytest.mark.parametrize(
        "permissions",
        [None, CopilotPermissions(tools=["bash_exec"])],
        ids=["hidden", "hidden-and-denied"],
    )
    async def test_bash_exec_is_not_said_to_be_off_on_the_computer(
        self, session, commands, permissions
    ):
        as_a_permission = _as_a_permission_is_answered(session, "bash_exec")
        _in_a_local_pc_turn(
            session,
            commands=commands,
            also_hidden=frozenset({"bash_exec"}),
            permissions=permissions,
        )

        # The gate's own words, a call through the tool, and the CLI's hook.
        assert tool_refused_message("bash_exec") == as_a_permission
        body = await _call(session, "bash_exec", {"command": "dir"})
        assert body["message"] == as_a_permission
        assert await _hook_reason("bash_exec") == (
            f"[SECURITY] {as_a_permission} This is enforced by the platform "
            "and cannot be bypassed."
        )
        for phrase in ("Commands", "by the clock", "--disable-shell"):
            assert phrase not in as_a_permission
        # The computer is still read: it is not what the answer is about.
        assert (off_on_the_computer("bash_exec") is None) == commands

    async def test_a_permission_alone_is_enough_for_bash_exec(self, session):
        """Not in the hidden set, as on an engine that hides nothing."""
        as_a_permission = _as_a_permission_is_answered(session, "bash_exec")
        _in_a_local_pc_turn(
            session,
            commands=False,
            permissions=CopilotPermissions(tools=["bash_exec"]),
        )
        body = await _call(session, "bash_exec", {"command": "dir"})
        assert body["message"] == as_a_permission

    @pytest.mark.parametrize(
        ("platform", "commands"),
        [("darwin", False), ("windows", False), ("windows", True)],
    )
    async def test_grep_is_not_said_to_wait_on_commands(
        self, session, platform, commands
    ):
        """A permission takes ``grep`` by the SDK's name for it."""
        as_a_permission = _as_a_permission_is_answered(session, "grep")
        _in_a_local_pc_turn(
            session,
            commands=commands,
            platform=platform,
            also_hidden=frozenset({"Grep"}),
        )
        assert tool_refused_message("grep") == as_a_permission
        assert (await _hook_reason("grep")).startswith(f"[SECURITY] {as_a_permission}")
        assert "Commands" not in as_a_permission

    @pytest.mark.parametrize("name", [ACTS, CATALOG])
    @pytest.mark.parametrize("screen_off", [None, "not_offered", "declined"])
    async def test_a_computer_use_tool_is_not_said_to_be_off_on_the_computer(
        self, session, name, screen_off
    ):
        as_a_permission = _as_a_permission_is_answered(session, name)
        _in_a_local_pc_turn(
            session, screen_off=screen_off, also_hidden=frozenset({name})
        )
        assert tool_refused_message(name) == as_a_permission
        reason = await _hook_reason(name)
        assert reason.startswith(f"[SECURITY] {as_a_permission}")
        assert "omputer use is off" not in reason
        assert local_pc_answer(f"tool:{name}", session.session_id) is None

    def test_the_file_tools_are_taken_by_the_names_the_wording_looks_for(self):
        """The sentences about ``grep`` read a permission on a file tool
        from the SDK's name for it in the turn's hidden set: a name a
        permission can hold, which the turn then hides the tool for."""
        for tool, taken_as in _TAKEN_AS.items():
            assert taken_as in ALL_TOOL_NAMES
            hides = _normalize_hidden_tool_names({taken_as}, use_e2b=True)
            assert tool in hides - {taken_as}, taken_as


class TestHiddenTools:
    def test_outside_a_local_pc_chat_the_answer_is_as_it_was(self, session):
        set_execution_context(USER, session, hidden_tools=frozenset({"bash_exec"}))
        assert OLD_ANSWER in tool_refused_message("bash_exec")

    def test_a_tool_hidden_for_another_reason_keeps_the_general_answer(self, session):
        """Commands are on here; the turn's permissions took ``bash_exec``."""
        _in_a_local_pc_turn(
            session, commands=True, also_hidden=frozenset({"bash_exec"})
        )
        assert OLD_ANSWER in tool_refused_message("bash_exec")

    @pytest.mark.parametrize("name", ["start_desktop", "desktop_browser"])
    def test_a_cloud_desktop_tool_points_at_the_users_own_screen(self, session, name):
        _in_a_local_pc_turn(session)
        message = tool_refused_message(name)
        assert message.startswith(
            f"`{name}` did not run. This chat works on the user's own computer, "
            '"OFFICE-PC", so it has no cloud desktop.'
        )
        assert "Call `local_pc_computer_tools` first" in message
        assert OLD_ANSWER not in message

    def test_grep_on_windows_says_what_to_use_instead(self, session):
        _in_a_local_pc_turn(session, commands=True)
        assert tool_refused_message("grep") == (
            "`grep` did not run. A Windows computer has no grep. Find files "
            "with `glob`, read one with `read_file`, or run `findstr` with "
            "`bash_exec`."
        )

    async def test_a_call_the_engine_already_denied_gets_the_reason(self, session):
        _in_a_local_pc_turn(session)
        result = await execute_tool(
            "start_desktop",
            {},
            USER,
            session,
            "call-1",
            disabled_groups=[],
            disabled_tools=["start_desktop"],
        )
        message = json.loads(result.output)["message"]
        assert OLD_ANSWER not in message
        assert "so it has no cloud desktop" in message

    @pytest.mark.parametrize("name", ["start_desktop", "grep"])
    async def test_the_cli_hook_refuses_with_the_reason_and_no_security_banner(
        self, session, name
    ):
        """ "Enforced by the platform and cannot be bypassed" reads as nothing
        the user can do."""
        _in_a_local_pc_turn(session)
        pre = create_security_hooks(USER, allowed_tools=set())["PreToolUse"][0].hooks[0]
        result = await pre(
            {"tool_name": f"{MCP_TOOL_PREFIX}{name}", "tool_input": {}},
            tool_use_id=None,
            context={},
        )
        output = result["hookSpecificOutput"]
        reason = output["permissionDecisionReason"]
        assert output["permissionDecision"] == "deny"
        assert reason == tool_refused_message(name)
        assert "[SECURITY]" not in reason
        assert "cannot be bypassed" not in reason

    async def test_the_cli_hook_keeps_its_banner_for_any_other_tool(self, session):
        _in_a_local_pc_turn(session)
        pre = create_security_hooks(USER, allowed_tools=set())["PreToolUse"][0].hooks[0]
        result = await pre(
            {"tool_name": f"{MCP_TOOL_PREFIX}web_search", "tool_input": {}},
            tool_use_id=None,
            context={},
        )
        reason = result["hookSpecificOutput"]["permissionDecisionReason"]
        assert reason.startswith("[SECURITY]")
        assert OLD_ANSWER in reason

    def test_describing_says_why_without_saying_something_did_not_run(self, session):
        _in_a_local_pc_turn(session)
        error = gate_denied_error("start_desktop", session.session_id, describing=True)
        assert error.message.startswith(
            "`start_desktop` is not part of this chat. This chat works on the "
            "user's own computer"
        )
        assert "did not run" not in error.message
        assert "permissions" not in error.message

    @pytest.mark.parametrize(
        ("tool", "lead"),
        [
            (DescribeCapabilityTool, "is not part of this chat"),
            (RunCapabilityTool, "did not run"),
        ],
    )
    @pytest.mark.parametrize("name", ["grep", "start_desktop", "desktop_browser"])
    async def test_reaching_one_by_id_gets_the_reason(self, session, tool, lead, name):
        """Whether or not the deployment has the tool: without E2B the cloud
        desktop tools are in no registry, and "unknown capability id" would
        say nothing about the user's own screen."""
        _in_a_local_pc_turn(session)
        result = await tool()._execute(USER, session, id=f"tool:{name}", input={})
        assert isinstance(result, ErrorResponse)
        assert result.error == "tool_disabled"
        assert result.message.startswith(f"`{name}` {lead}. ")
        assert OLD_ANSWER not in result.message


@pytest.mark.parametrize("tool", [DescribeCapabilityTool, RunCapabilityTool])
@pytest.mark.parametrize(
    "capability_id", ["tool:local_pc_computer", "local_pc_computer_tools"]
)
class TestComputerUseByID:
    """A search lists computer use, whose two tools are in the model's own
    list and outside the registry these tools reach."""

    @pytest.mark.parametrize("screen_off", [None, "not_offered", "not_approved"])
    async def test_it_says_to_call_the_tool_by_name(
        self, session, tool, capability_id, screen_off
    ):
        """On or off: the call says which."""
        _in_a_local_pc_turn(session, screen_off=screen_off)
        result = await tool()._execute(USER, session, id=capability_id, input={})
        assert isinstance(result, ErrorResponse)
        assert result.error == "call_by_name"
        assert "is in your tool list: call it by name" in result.message
        assert "Call `local_pc_computer_tools` first" in result.message

    async def test_outside_the_rollout_there_is_no_such_thing(
        self, session, tool, capability_id
    ):
        _in_a_local_pc_turn(session, screen_off="not_rolled_out")
        result = await tool()._execute(USER, session, id=capability_id, input={})
        assert isinstance(result, ErrorResponse)
        assert result.message.startswith("Unknown capability id.")


class TestATurnWhosePermissionsTookOneOfTheTwoTools:
    """A turn's permissions can take one computer use tool from a chat whose
    account has the feature and leave the other. Nothing then says the one
    it took is in the tool list, and nothing names it as the way to the
    user's screen, wherever that is said."""

    def test_the_one_taken_is_not_said_to_be_in_the_tool_list(self, session):
        _in_a_local_pc_turn(session, also_hidden=frozenset({ACTS}))
        assert local_pc_answer(f"tool:{ACTS}", session.session_id) is None
        assert local_pc_answer(f"tool:{CATALOG}", session.session_id) is not None

    @pytest.mark.parametrize("tool", [DescribeCapabilityTool, RunCapabilityTool])
    async def test_an_id_for_the_tool_that_acts_does_not_send_it_to_the_catalog(
        self, session, tool
    ):
        _in_a_local_pc_turn(session, also_hidden=frozenset({CATALOG}))
        result = await tool()._execute(USER, session, id=f"tool:{ACTS}", input={})
        assert isinstance(result, ErrorResponse)
        assert result.error == "call_by_name"
        assert result.message == (
            "`local_pc_computer` is in your tool list: call it by name, not "
            "through run_capability or describe_capability. Call "
            "`local_pc_computer` to see a window or act in it."
        )

    @pytest.mark.parametrize("tool", [DescribeCapabilityTool, RunCapabilityTool])
    async def test_an_id_for_the_catalog_does_not_send_it_to_the_tool_that_acts(
        self, session, tool
    ):
        _in_a_local_pc_turn(session, also_hidden=frozenset({ACTS}))
        result = await tool()._execute(USER, session, id=f"tool:{CATALOG}", input={})
        assert isinstance(result, ErrorResponse)
        assert result.error == "call_by_name"
        assert result.message == (
            "`local_pc_computer_tools` is in your tool list: call it by name, "
            "not through run_capability or describe_capability."
        )

    @pytest.mark.parametrize("name", ["start_desktop", "desktop_browser"])
    def test_a_cloud_desktop_refusal_without_the_catalog_tool(self, session, name):
        _in_a_local_pc_turn(session, also_hidden=frozenset({CATALOG}))
        assert tool_refused_message(name) == (
            f"`{name}` did not run. This chat works on the user's own computer, "
            '"OFFICE-PC", so it has no cloud desktop. Computer use on that '
            "computer is the way to see or use the user's screen. Call "
            "`local_pc_computer` to see a window or act in it. If computer use "
            "is off, the call says why."
        )

    @pytest.mark.parametrize("name", ["start_desktop", "desktop_browser"])
    def test_a_cloud_desktop_refusal_without_the_tool_that_acts(self, session, name):
        _in_a_local_pc_turn(session, also_hidden=frozenset({ACTS}))
        assert tool_refused_message(name) == (
            f"`{name}` did not run. This chat works on the user's own computer, "
            '"OFFICE-PC", so it has no cloud desktop.'
        )

    @pytest.mark.parametrize("took", [ACTS, CATALOG])
    @pytest.mark.parametrize("name", ["start_desktop", "desktop_browser"])
    async def test_every_way_a_cloud_desktop_call_arrives_says_the_same(
        self, session, name, took
    ):
        """The gate, a call the engine already denied, the CLI hook, a lookup
        by id and the tool's own guard."""
        session.metadata.execution_target = LocalExecutionTargetMetadata(
            machine_id="machine-1",
            directory_ref="ref",
            allowed_root="C:\\work",
            root_fingerprint="0" * 64,
            root_grant="grant",
        )
        _in_a_local_pc_turn(session, also_hidden=frozenset({took}))
        expected = tool_refused_message(name)
        assert f"`{took}`" not in expected

        denied = await execute_tool(
            name,
            {},
            USER,
            session,
            "call-1",
            disabled_groups=[],
            disabled_tools=[name],
        )
        assert json.loads(denied.output)["message"] == expected

        pre = create_security_hooks(USER, allowed_tools=set())["PreToolUse"][0].hooks[0]
        hooked = await pre(
            {"tool_name": f"{MCP_TOOL_PREFIX}{name}", "tool_input": {}},
            tool_use_id=None,
            context={},
        )
        assert hooked["hookSpecificOutput"]["permissionDecisionReason"] == expected

        by_id = await RunCapabilityTool()._execute(
            USER, session, id=f"tool:{name}", input={}
        )
        assert isinstance(by_id, ErrorResponse)
        assert by_id.message == expected

        described = gate_denied_error(name, session.session_id, describing=True)
        assert f"`{took}`" not in described.message

        if name == "start_desktop":
            guarded = await StartDesktopTool()._execute(USER, session)
            assert isinstance(guarded, ErrorResponse)
            assert guarded.message == expected

    def test_grep_on_windows_without_bash_exec_does_not_send_it_there(self, session):
        """Commands are on; the turn's permissions took ``bash_exec``."""
        _in_a_local_pc_turn(
            session, commands=True, also_hidden=frozenset({"bash_exec"})
        )
        assert tool_refused_message("grep") == (
            "`grep` did not run. A Windows computer has no grep. Find files "
            "with `glob` and read one with `read_file`."
        )


def test_a_computer_use_id_means_nothing_outside_a_local_pc_chat(session):
    set_execution_context(USER, session)
    assert local_pc_answer("tool:local_pc_computer", session.session_id) is None


def test_any_other_id_is_left_to_the_registry(session):
    _in_a_local_pc_turn(session, commands=False)
    assert local_pc_answer("tool:web_search", session.session_id) is None
    # In the tool list on or off, so the registry describes it as it is.
    assert local_pc_answer("tool:bash_exec", session.session_id) is None


async def test_the_cloud_desktop_tools_own_guard_gives_the_same_answer(session):
    """``_execute`` is reached only where the gate above did not refuse
    first; it must not then say less than the gate would have."""
    session.metadata.execution_target = LocalExecutionTargetMetadata(
        machine_id="machine-1",
        directory_ref="ref",
        allowed_root="C:\\work",
        root_fingerprint="0" * 64,
        root_grant="grant",
    )
    _in_a_local_pc_turn(session)
    result = await StartDesktopTool()._execute(USER, session)
    assert isinstance(result, ErrorResponse)
    assert result.error == "local_pc_session"
    assert result.message == tool_refused_message("start_desktop")

    set_execution_context(USER, session)
    result = await StartDesktopTool()._execute(USER, session)
    assert isinstance(result, ErrorResponse)
    assert result.message == (
        "This chat works on the user's own computer, so it has no cloud "
        "desktop to turn on."
    )
