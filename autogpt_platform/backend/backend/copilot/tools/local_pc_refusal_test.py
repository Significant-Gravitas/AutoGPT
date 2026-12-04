"""A tool that is off on the chat's computer answers with why it is off and
how the user turns it on, every way the call can arrive (SECRT-3953).

Otto called ``start_desktop`` and ``bash_exec`` in a Local PC chat whose
computer had screen control and commands off. Both answered "not available
in this session", which it told the user as "open a chat where desktop access
is enabled".
"""

import json
from collections.abc import Iterator

import pytest

from backend.copilot.context import set_execution_context
from backend.copilot.local_pc_access import LocalPCAccess, off_sentence
from backend.copilot.model import LocalExecutionTargetMetadata
from backend.copilot.sdk.security_hooks import create_security_hooks
from backend.copilot.sdk.tool_adapter import MCP_TOOL_PREFIX

from . import execute_tool
from ._test_data import make_session
from .capability_gates import (
    gate_denied_error,
    local_pc_answer,
    tool_refused_message,
)
from .describe_capability import DescribeCapabilityTool
from .models import ErrorResponse
from .run_capability import RunCapabilityTool
from .start_desktop import StartDesktopTool

USER = "user-local-pc"
BOTH_OFF = LocalPCAccess(
    name="OFFICE-PC",
    platform="windows",
    folder=r"C:\Users\ada\AutoGPT",
    commands_off="not_offered",
    screen_off="not_offered",
)
SCREEN_ON = LocalPCAccess(name="OFFICE-PC", platform="windows", folder="C:\\work")
OLD_ANSWER = "not available in this session"


@pytest.fixture
def session():
    return make_session(USER)


@pytest.fixture(autouse=True)
def _clear_the_turn() -> Iterator[None]:
    yield
    set_execution_context(None, None)


def _in_a_local_pc_turn(session, access: LocalPCAccess) -> None:
    set_execution_context(
        USER, session, hidden_tools=access.hidden_tools(), local_pc_access=access
    )


def test_outside_a_local_pc_chat_the_answer_is_as_it_was(session):
    set_execution_context(USER, session, hidden_tools=frozenset({"bash_exec"}))
    assert OLD_ANSWER in tool_refused_message("bash_exec")


def test_a_tool_hidden_for_another_reason_keeps_the_general_answer(session):
    """Commands are on here; the turn's permissions took ``bash_exec`` away."""
    set_execution_context(
        USER,
        session,
        hidden_tools=frozenset({"bash_exec"}),
        local_pc_access=SCREEN_ON,
    )
    assert OLD_ANSWER in tool_refused_message("bash_exec")


@pytest.mark.parametrize(
    ("name", "capability"),
    [
        ("bash_exec", "commands"),
        ("grep", "commands"),
        ("local_pc_computer", "screen"),
        ("local_pc_computer_tools", "screen"),
        ("start_desktop", "screen"),
        ("desktop_browser", "screen"),
    ],
)
def test_the_refusal_is_the_reason_and_the_switch(session, name, capability):
    _in_a_local_pc_turn(session, BOTH_OFF)
    message = tool_refused_message(name)
    assert OLD_ANSWER not in message
    assert message.startswith(f"`{name}` did not run. ")
    assert off_sentence(capability, BOTH_OFF) in message
    assert "AutoGPT's icon by the clock" in message


async def test_a_direct_call_is_refused_with_the_reason(session):
    """``BaseTool.execute`` is where a hidden tool's call lands, named
    directly or resolved out of ``run_capability``."""
    _in_a_local_pc_turn(session, BOTH_OFF)
    result = await execute_tool(
        "bash_exec",
        {"command": "dir"},
        USER,
        session,
        "call-1",
        disabled_groups=[],
        disabled_tools=[],
    )
    body = json.loads(result.output)
    assert result.success is False
    assert body["error"] == "tool_disabled"
    assert OLD_ANSWER not in body["message"]
    assert 'Commands are off on "OFFICE-PC"' in body["message"]
    assert 'then "Commands"' in body["message"]


async def test_a_call_the_engine_already_denied_is_refused_with_the_reason(session):
    _in_a_local_pc_turn(session, BOTH_OFF)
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
    assert 'Screen control is off on "OFFICE-PC"' in message
    assert 'then "Computer use"' in message


@pytest.mark.parametrize("name", ["bash_exec", "start_desktop", "local_pc_computer"])
async def test_the_cli_hook_refuses_with_the_reason_and_no_security_banner(
    session, name
):
    """ "Enforced by the platform and cannot be bypassed" reads as nothing the
    user can do, and here there is a switch."""
    _in_a_local_pc_turn(session, BOTH_OFF)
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


async def test_the_cli_hook_keeps_its_banner_for_any_other_tool(session):
    _in_a_local_pc_turn(session, BOTH_OFF)
    pre = create_security_hooks(USER, allowed_tools=set())["PreToolUse"][0].hooks[0]
    result = await pre(
        {"tool_name": f"{MCP_TOOL_PREFIX}web_search", "tool_input": {}},
        tool_use_id=None,
        context={},
    )
    reason = result["hookSpecificOutput"]["permissionDecisionReason"]
    assert reason.startswith("[SECURITY]")
    assert OLD_ANSWER in reason


def test_describing_says_why_without_saying_something_did_not_run(session):
    _in_a_local_pc_turn(session, BOTH_OFF)
    error = gate_denied_error("bash_exec", session.session_id, describing=True)
    assert error.message.startswith("`bash_exec` is not part of this chat. ")
    assert off_sentence("commands", BOTH_OFF) in error.message
    assert "did not run" not in error.message
    assert "permissions" not in error.message


@pytest.mark.parametrize(
    ("tool", "lead"),
    [
        (DescribeCapabilityTool, "is not part of this chat"),
        (RunCapabilityTool, "did not run"),
    ],
)
@pytest.mark.parametrize("name", ["bash_exec", "grep", "start_desktop"])
async def test_reaching_a_hidden_tool_by_id_gets_the_reason(session, tool, lead, name):
    """Whether or not the deployment has the tool: without E2B the cloud
    desktop tools are in no registry, and "unknown capability id" would say
    nothing about the user's own screen."""
    _in_a_local_pc_turn(session, BOTH_OFF)
    result = await tool()._execute(USER, session, id=f"tool:{name}", input={})
    assert isinstance(result, ErrorResponse)
    assert result.error == "tool_disabled"
    assert result.message.startswith(f"`{name}` {lead}. ")
    assert OLD_ANSWER not in result.message
    assert 'off on "OFFICE-PC"' in result.message


@pytest.mark.parametrize("tool", [DescribeCapabilityTool, RunCapabilityTool])
@pytest.mark.parametrize(
    "capability_id", ["tool:local_pc_computer", "local_pc_computer_tools"]
)
class TestScreenControlById:
    """A search lists screen control, whose two tools are in the model's own
    list and outside the registry these tools reach."""

    async def test_off_it_answers_with_the_reason(self, session, tool, capability_id):
        _in_a_local_pc_turn(session, BOTH_OFF)
        result = await tool()._execute(USER, session, id=capability_id, input={})
        assert isinstance(result, ErrorResponse)
        assert result.error == "tool_disabled"
        assert off_sentence("screen", BOTH_OFF) in result.message
        assert "Unknown capability id" not in result.message

    async def test_on_it_says_to_call_the_tool_by_name(
        self, session, tool, capability_id
    ):
        _in_a_local_pc_turn(session, SCREEN_ON)
        result = await tool()._execute(USER, session, id=capability_id, input={})
        assert isinstance(result, ErrorResponse)
        assert result.error == "call_by_name"
        assert "is in your tool list: call it by name" in result.message
        assert "Call `local_pc_computer_tools` first" in result.message


def test_a_screen_control_id_means_nothing_outside_a_local_pc_chat(session):
    set_execution_context(USER, session)
    assert local_pc_answer("tool:local_pc_computer", session.session_id) is None


def test_any_other_id_is_left_to_the_registry(session):
    _in_a_local_pc_turn(session, BOTH_OFF)
    assert local_pc_answer("tool:web_search", session.session_id) is None
    # Commands are on here, so ``bash_exec`` is the registry's to answer for.
    _in_a_local_pc_turn(session, SCREEN_ON)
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
    _in_a_local_pc_turn(session, BOTH_OFF)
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
