"""A routine's own run may switch a routine off, and still starts none.

Switching one off stops work, as pausing its schedule does, which a routine's
run may do. Refused with the rest of ``schedule_routine``, a routine whose work
was done could only ask its owner to switch it off. The calls go in through
``run_capability``, the way the model makes them on either engine.
"""

import json
import re
from contextlib import contextmanager
from functools import partial
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.api.features.experts.models import ExpertRoutine
from backend.copilot.capabilities.registry import get_registry
from backend.copilot.context import set_execution_context, set_turn_unattended
from backend.copilot.model import ChatSession
from backend.copilot.permissions import (
    CopilotPermissions,
    denied_tool_names,
    routine_disabled_tools,
)
from backend.copilot.sdk.security_hooks import _deny_unlisted
from backend.copilot.sdk.tool_adapter import (
    MCP_TOOL_PREFIX,
    _make_truncating_wrapper,
    _text_from_mcp_result,
    reset_pending_tool_outputs,
    reset_tool_failure_counters,
)
from backend.copilot.tools import (
    execute_tool,
    expert_tool_disabled_groups,
    tool_names_in_groups,
)
from backend.copilot.tools.describe_capability import DescribeCapabilityTool
from backend.copilot.tools.models import CapabilityDetailsResponse, ErrorResponse
from backend.copilot.tools.run_capability import RunCapabilityTool
from backend.copilot.tree import (
    SpawnRequest,
    TurnEnvelope,
    derive_child_envelope,
    root_envelope,
)

USER = "user-switch-off"
SWITCH_OFF = {"routine_id": "routine-1", "enabled": False}
CREATE = {"title": "More", "prompt": "Look again.", "crons": ["0 9 * * *"]}
HOW_TO_SWITCH_OFF = "It can still switch one off"
CALL_IT_NAMES = re.compile(r'run_capability\(id="(.+?)", input=(\{.+?\})\)')


def _routine_filter(*also_denied: str, granted: bool = True) -> CopilotPermissions:
    denied = routine_disabled_tools(granted=granted) | set(also_denied)
    return CopilotPermissions(tools=sorted(denied))


def _routine(enabled: bool) -> ExpertRoutine:
    return ExpertRoutine(
        id="routine-1",
        title="Sell the corn",
        prompt="Sell a lot a day until it is gone.",
        crons=["0 13 * * *"],
        enabled=enabled,
        grants_credentials=True,
    )


@pytest.fixture
def experts():
    db = MagicMock()
    db.disable_routine = AsyncMock(return_value=_routine(False))
    db.enable_routine = AsyncMock(return_value=_routine(True))
    db.create_routine = AsyncMock(return_value=_routine(False))
    with patch("backend.copilot.tools.routines.experts_db", return_value=db):
        yield db


@pytest.fixture(autouse=True)
def activity():
    db = AsyncMock()
    with patch("backend.copilot.tools.base.activity_event_db", return_value=db):
        yield db


@contextmanager
def _scheduled_run(
    permissions: CopilotPermissions,
    envelope: TurnEnvelope | None = None,
    also_hidden: frozenset[str] = frozenset(),
):
    """A turn the scheduler fired under *permissions*, with what they deny
    hidden the way both engines hide it. With an *envelope*, one it spawned.
    The approval gate leaves a chat an automation opened alone, so the turn
    reads no flag."""
    session = ChatSession.new(USER, dry_run=False, origin="automation")
    set_execution_context(
        USER,
        session,
        permissions=permissions,
        envelope=envelope,
        hidden_tools=denied_tool_names(permissions) | also_hidden,
    )
    set_turn_unattended(session, scheduled=True)
    reset_pending_tool_outputs()
    reset_tool_failure_counters()
    try:
        yield session
    finally:
        watched = ChatSession.new(USER, dry_run=False)
        set_turn_unattended(watched, scheduled=False)
        set_execution_context(None, None)


async def _schedule_routine(
    engine: str, session: ChatSession, given: dict[str, Any]
) -> dict[str, Any]:
    call = {"id": "tool:schedule_routine", "input": given}
    if engine == "sdk":
        run_capability = _make_truncating_wrapper(
            AsyncMock(side_effect=AssertionError("resolves to schedule_routine")),
            "run_capability",
            required_args=["id"],
        )
        return json.loads(_text_from_mcp_result(await run_capability(call)))
    return await _execute("run_capability", session, call)


async def _execute(
    name: str, session: ChatSession, parameters: dict[str, Any]
) -> dict[str, Any]:
    result = await execute_tool(
        tool_name=name,
        parameters=parameters,
        user_id=USER,
        session=session,
        tool_call_id="call-1",
        disabled_groups=[],
        disabled_tools=frozenset(),
    )
    return json.loads(result.output)


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["sdk", "baseline"])
@pytest.mark.parametrize("granted", [True, False])
async def test_a_routine_whose_work_is_done_switches_itself_off(
    experts, activity, engine, granted
):
    with _scheduled_run(_routine_filter(granted=granted)) as session:
        answer = await _schedule_routine(engine, session, SWITCH_OFF)

    assert answer["type"] == "routine"
    assert "'Sell the corn' is switched off" in answer["message"]
    experts.disable_routine.assert_awaited_once_with(
        USER, None, "routine-1", organization_id=None
    )
    [recorded] = activity.create_activity_event.await_args_list
    assert recorded.kwargs["draft"].title == "Switched off 'Sell the corn'"


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["sdk", "baseline"])
@pytest.mark.parametrize(
    "given",
    [
        {**CREATE, "enabled": True},
        # Without a routine_id this makes a new one, only switched off.
        {**CREATE, "enabled": False},
        {"routine_id": "routine-1", "enabled": True},
        {"routine_id": "routine-1", "enabled": True, "grants_credentials": True},
        # Not the boolean the tool takes, so not read as "off".
        {"routine_id": "routine-1", "enabled": "false"},
        {"routine_id": "routine-1", "enabled": ""},
        {"routine_id": "routine-1"},
    ],
    ids=["new", "new-off", "on", "on-with-accounts", "text", "empty", "left-out"],
)
async def test_a_routines_run_still_starts_nothing(experts, engine, given):
    with _scheduled_run(_routine_filter()) as session:
        answer = await _schedule_routine(engine, session, given)

    assert answer["error"] == "tool_disabled"
    assert "can be set up from a chat with the user" in answer["message"]
    assert HOW_TO_SWITCH_OFF in answer["message"]
    experts.create_routine.assert_not_awaited()
    experts.enable_routine.assert_not_awaited()
    experts.disable_routine.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["sdk", "baseline"])
async def test_the_call_a_refusal_names_switches_the_routine_off(experts, engine):
    """The tool runs only through ``run_capability``. A model that names it
    directly is refused, and a hint without the whole call would send it back
    to the one it just made."""
    with _scheduled_run(_routine_filter()) as session:
        if engine == "sdk":
            hook = _deny_unlisted(f"{MCP_TOOL_PREFIX}schedule_routine")
            refusal = hook["hookSpecificOutput"]["permissionDecisionReason"]
        else:
            refusal = (await _execute("schedule_routine", session, SWITCH_OFF))[
                "message"
            ]
        experts.disable_routine.assert_not_awaited()

        named = CALL_IT_NAMES.search(refusal)
        assert named is not None and named[1] == "tool:schedule_routine"
        answer = await _schedule_routine(
            engine, session, {**json.loads(named[2]), "routine_id": "routine-1"}
        )

    assert "'Sell the corn' is switched off" in answer["message"]


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["sdk", "baseline"])
async def test_edits_sent_with_a_switch_off_are_not_made(experts, engine):
    """A run may not change a routine, on the way out either."""
    edits = {"prompt": "Buy more corn.", "crons": ["* * * * *"]}
    with _scheduled_run(_routine_filter()) as session:
        await _schedule_routine(engine, session, {**SWITCH_OFF, **edits})

    experts.disable_routine.assert_awaited_once_with(
        USER, None, "routine-1", organization_id=None
    )
    experts.enable_routine.assert_not_awaited()
    experts.create_routine.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["sdk", "baseline"])
async def test_a_feature_that_is_off_keeps_the_whole_tool_off(experts, engine):
    """Pausing stays available without it, and doesn't bring this tool back."""
    groups = expert_tool_disabled_groups(experts_enabled=False, expert_id=None)
    off = tool_names_in_groups(groups)
    assert "schedule_routine" in off and "pause_schedule" not in off

    with _scheduled_run(_routine_filter(), also_hidden=off) as session:
        answer = await _schedule_routine(engine, session, SWITCH_OFF)
        described = await DescribeCapabilityTool()._execute(
            USER, session=session, id="tool:schedule_routine"
        )

    assert answer["error"] == "tool_disabled"
    assert HOW_TO_SWITCH_OFF not in answer["message"]
    assert isinstance(described, ErrorResponse)
    experts.disable_routine.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["sdk", "baseline"])
@pytest.mark.parametrize("denied", ["pause_schedule", "list_routines"])
async def test_a_run_that_may_not_pause_may_not_switch_off(experts, engine, denied):
    """Whoever limited the turn that set the routine up kept it from stopping
    scheduled work, or from its routines, and that holds here too."""
    with _scheduled_run(_routine_filter(denied)) as session:
        answer = await _schedule_routine(engine, session, SWITCH_OFF)

    assert answer["error"] == "tool_disabled"
    assert HOW_TO_SWITCH_OFF not in answer["message"]
    experts.disable_routine.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["sdk", "baseline"])
async def test_a_routines_subtask_may_do_no_more_than_the_routine(experts, engine):
    """It is listed and described there too, so it has to work there too."""
    permissions = _routine_filter()
    subtask = derive_child_envelope(
        root_envelope("turn-1"),
        SpawnRequest(shares_memory=True),
        spawner_permissions=permissions,
    )
    with _scheduled_run(permissions, subtask) as session:
        started = await _schedule_routine(engine, session, {**CREATE, "enabled": True})
        stopped = await _schedule_routine(engine, session, SWITCH_OFF)

    assert "not available in this delegated turn" in started["message"]
    experts.create_routine.assert_not_awaited()
    assert "'Sell the corn' is switched off" in stopped["message"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "allowed, may_switch_off, may_create",
    [
        (["schedule_routine"], True, True),
        (["list_routines", "pause_schedule"], True, False),
        (["pause_schedule"], False, False),
        (["list_routines"], False, False),
    ],
)
async def test_what_a_filter_has_to_allow(experts, allowed, may_switch_off, may_create):
    only = CopilotPermissions(tools=allowed, tools_exclude=False)
    with _scheduled_run(only) as session:
        await _schedule_routine("baseline", session, SWITCH_OFF)
        await _schedule_routine("baseline", session, {**CREATE, "enabled": False})

    assert experts.disable_routine.await_count == int(may_switch_off)
    assert experts.create_routine.await_count == int(may_create)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "look_up",
    [
        partial(DescribeCapabilityTool()._execute, USER),
        partial(RunCapabilityTool()._execute, USER, validate_only=True),
    ],
    ids=["describe_capability", "validate_only"],
)
async def test_a_routines_run_can_look_up_how_to_switch_off(look_up):
    """The model often reads a tool's description before its first call, and a
    refusal there would send it back to asking the owner."""
    with _scheduled_run(_routine_filter()) as session:
        shown = await look_up(session=session, id="tool:schedule_routine")
        refused = await look_up(session=session, id="tool:schedule_followup")

    assert isinstance(shown, CapabilityDetailsResponse)
    assert isinstance(refused, ErrorResponse)
    assert refused.error == "tool_disabled"


@pytest.mark.parametrize(
    "permissions, listed",
    [
        (_routine_filter(), True),
        (_routine_filter("pause_schedule"), False),
        (_routine_filter("list_routines"), False),
        (None, True),
    ],
    ids=["routine", "may-not-pause", "may-not-see-routines", "chat"],
)
def test_a_search_lists_it_where_it_can_do_something(permissions, listed):
    found = get_registry().search("switch a routine off", permissions=permissions)

    assert ("schedule_routine" in found.names) is listed
    if permissions is not None:
        assert "schedule_followup" not in found.names
