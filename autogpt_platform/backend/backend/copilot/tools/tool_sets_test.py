"""The ``workflow`` tool group: what a turn is offered, what its catalogue and
``describe_capability`` answer, and where a member named directly is sent."""

import re
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.copilot.builder_context import build_builder_system_prompt_suffix
from backend.copilot.capabilities.sources import TOOL_SETS, as_group_calls
from backend.copilot.context import set_execution_context
from backend.copilot.model import ChatSession
from backend.copilot.permissions import CopilotPermissions

from . import TOOL_REGISTRY, deferred_name_message, get_available_tools
from ._test_data import make_session
from .describe_capability import DescribeCapabilityTool
from .helpers import BUILD_TOOLS, hidden_build_tools, require_guide_read
from .models import CapabilityDetailsResponse, ErrorResponse
from .run_capability import RunCapabilityTool
from .skills import DEFAULT_SKILLS, _load_default_body
from .tool_sets import TOOL_SET_TOOLS, ToolSetCatalogueResponse

USER = "user-tool-groups"
WORKFLOW = TOOL_SET_TOOLS["workflow"]
FOLDER_ACTIONS = [a for a in TOOL_SETS["workflow"] if a.startswith("folder.")]


@pytest.fixture(autouse=True)
def _context():
    set_execution_context(USER, make_session(USER))
    yield
    set_execution_context(None, None)


@pytest.fixture(autouse=True)
def _empty_registry_sources():
    """Keep the capability lookup off the expert database, Redis and the workspace."""
    with (
        patch(
            "backend.copilot.tools.session_registry.experts_db",
            return_value=MagicMock(
                list_experts=AsyncMock(return_value=[]),
                list_templates=AsyncMock(return_value=[]),
            ),
        ),
        patch(
            "backend.copilot.tools.session_registry.list_all_skills",
            AsyncMock(return_value=[]),
        ),
    ):
        yield


def _building(state: str) -> ChatSession:
    """A session in each state ``require_guide_read`` distinguishes."""
    session = make_session(USER, guide_read=state == "guide_read")
    if state == "builder":
        session.metadata.builder_graph_id = "graph-1"
    elif state == "external":
        session.external_caller = True
    elif state == "guide_in_prompt":
        session.guide_in_system_prompt = True
    return session


@pytest.mark.parametrize(
    "state, hidden",
    [
        ("fresh", BUILD_TOOLS),
        ("guide_read", frozenset()),
        ("builder", frozenset()),
        ("external", frozenset()),
        ("guide_in_prompt", frozenset()),
    ],
)
def test_the_build_tools_are_hidden_exactly_while_their_gate_refuses(state, hidden):
    session = _building(state)
    assert hidden_build_tools(session) == hidden
    refused = {name for name in BUILD_TOOLS if require_guide_read(session, name)}
    assert refused == hidden


async def test_the_catalogue_folds_folders_and_waits_for_building_mode():
    fresh = await WORKFLOW._execute(USER, _building("fresh"))
    building = await WORKFLOW._execute(USER, _building("guide_in_prompt"))

    assert isinstance(fresh, ToolSetCatalogueResponse)
    assert isinstance(building, ToolSetCatalogueResponse)
    folders = "folder.{list, create, update, move, delete, add_workflows}"
    assert folders in fresh.actions
    assert not set(FOLDER_ACTIONS) & set(fresh.actions)
    build = {"create", "edit", "validate", "fix"}
    assert not build & set(fresh.actions)
    assert build <= set(building.actions)
    assert {"find", "run", "start_building", "preset.list"} <= set(fresh.actions)
    assert fresh.actions["run"].startswith("(username_agent_slug?")
    assert 'describe_capability(id="workflow.<action>")' in fresh.message


async def test_the_catalogue_leaves_out_an_action_the_permissions_deny():
    session = _building("guide_in_prompt")
    permissions = CopilotPermissions(tools=["delete_preset"], tools_exclude=True)
    set_execution_context(USER, session, permissions=permissions)

    result = await WORKFLOW._execute(USER, session)

    assert isinstance(result, ToolSetCatalogueResponse)
    assert "preset.delete" not in result.actions
    assert "preset.update" in result.actions


def test_the_offered_enum_drops_the_hidden_actions():
    every = WORKFLOW.for_turn(frozenset()).parameters["properties"]["action"]["enum"]
    narrowed = WORKFLOW.for_turn(BUILD_TOOLS).parameters["properties"]["action"]
    assert every == list(TOOL_SETS["workflow"])
    assert set(every) - set(narrowed["enum"]) == {"create", "edit", "validate", "fix"}


def test_baseline_offers_the_narrowed_group_and_hides_it_when_nothing_is_left():
    def offered(disabled: frozenset[str]) -> dict:
        tools = get_available_tools(disabled_tools=disabled)
        return {t["function"]["name"]: t["function"] for t in tools}

    narrowed = offered(BUILD_TOOLS)["workflow"]["parameters"]["properties"]
    assert "create" not in narrowed["action"]["enum"]
    assert "workflow" not in offered(frozenset(TOOL_SETS["workflow"].values()))


@pytest.mark.parametrize(
    "kwargs, says",
    [
        ({"action": "find", "input": "Lead scraper"}, 'input={"name": "value"}'),
        ({"action": "nope"}, "use one of find, plan"),
    ],
)
async def test_a_call_that_reaches_the_group_says_what_to_change(kwargs, says):
    result = await WORKFLOW._execute(USER, make_session(USER), **kwargs)
    assert isinstance(result, ErrorResponse) and says in result.message


@pytest.mark.parametrize(
    "name, says",
    [
        ("run_agent", 'Run it with workflow(action="run", input={...}).'),
        ("create_agent", 'after workflow(action="start_building")'),
    ],
)
def test_a_member_named_directly_is_sent_to_its_action(name, says):
    assert says in deferred_name_message(name)


async def test_describe_gives_an_action_its_member_inputs():
    result = await DescribeCapabilityTool()._execute(
        USER, make_session(USER), id="workflow.folder.create"
    )
    assert isinstance(result, CapabilityDetailsResponse)
    assert result.capability["id"] == "workflow.folder.create"
    assert result.parameters == TOOL_REGISTRY["create_folder"].model_parameters
    assert 'workflow(action="folder.create"' in result.message


@pytest.mark.parametrize(
    "kwargs", [{"validate_only": True}, {"input": {"connect": True}}]
)
async def test_run_capability_answers_an_action_it_does_not_run(kwargs):
    """The engines leave these calls to the dispatcher, which reads the action
    id as its member's ``tool:`` id."""
    result = await RunCapabilityTool()._execute(
        USER, make_session(USER), id="workflow.folder.create", **kwargs
    )
    assert isinstance(result, CapabilityDetailsResponse), result
    assert result.parameters == TOOL_REGISTRY["create_folder"].model_parameters


@pytest.mark.parametrize(
    ("tool", "kwargs"),
    [(DescribeCapabilityTool(), {}), (RunCapabilityTool(), {"validate_only": True})],
    ids=["describe", "validate_only"],
)
async def test_a_build_action_is_refused_before_building_mode(tool, kwargs):
    result = await tool._execute(
        USER, _building("fresh"), id="workflow.create", **kwargs
    )
    assert isinstance(result, ErrorResponse)
    assert 'workflow(action="start_building")' in result.message


async def test_after_a_guide_read_mid_turn_the_refusal_names_a_call_that_runs():
    """The SDK picks a turn's offered actions at its start, so after the guide is
    read another way, only the id the refusal names reaches the action that turn."""
    session = _building("fresh")
    refusal = require_guide_read(session, "create_agent")
    assert refusal is not None
    named = re.search(r'run_capability\(id="([^"]+)"\)', refusal.message)
    assert named, refusal.message

    session.announce_inflight_tool_call("read_skill", {"name": "agent_building_guide"})
    result = await RunCapabilityTool()._execute(
        USER, session, id=named[1], validate_only=True
    )

    assert isinstance(result, CapabilityDetailsResponse), result
    assert result.parameters == TOOL_REGISTRY["create_agent"].model_parameters


async def test_otto_reads_the_building_guide_with_group_actions():
    in_prompt = await build_builder_system_prompt_suffix(_building("fresh"), force=True)
    as_skill = _load_default_body(DEFAULT_SKILLS[0])
    for guide in (in_prompt, as_skill):
        assert "`workflow.create`" in guide and "`workflow.run`" in guide
        for member in TOOL_SETS["workflow"].values():
            assert f"tool:{member}" not in guide, member


def test_only_group_members_are_rewritten():
    text = "`tool:run_agent`, `tool:list_schedules`, run_agent"
    assert as_group_calls(text) == "`workflow.run`, `tool:list_schedules`, run_agent"


def test_a_group_writes_files_while_it_offers_a_member_that_does():
    """The SDK runs a tool marked as writing alone, so a file is never copied mid-build."""
    with patch.object(TOOL_REGISTRY["find_library_agent"], "writes_files", True):
        assert WORKFLOW.for_turn(frozenset()).writes_files
        assert not WORKFLOW.for_turn(frozenset({"find_library_agent"})).writes_files
