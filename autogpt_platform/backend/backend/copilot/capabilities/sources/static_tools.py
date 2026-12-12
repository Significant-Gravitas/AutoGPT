"""Platform tools (``TOOL_REGISTRY``) as capability entries.

The tool mapping is passed in rather than imported: ``backend.copilot.tools``
imports the registry tools, which import this package, so the tools package
hands its registry over at call time instead of at import time.
"""

import re
from collections.abc import Mapping
from typing import TYPE_CHECKING

from backend.copilot.capabilities.models import (
    CapabilityEntry,
    Implementation,
    clip_purpose,
    normalize_text,
)
from backend.copilot.capabilities.text import tokenize

if TYPE_CHECKING:
    from backend.copilot.tools.base import BaseTool

# Tool groups: one eager tool per group whose ``action`` names a member tool,
# run as that tool's own call. Dotted actions group a sub-noun's verbs.
TOOL_SETS: dict[str, dict[str, str]] = {
    "workflow": {
        "find": "find_library_agent",
        "plan": "decompose_goal",
        "customize": "customize_agent",
        "start_building": "enter_agent_building_mode",
        "run": "run_agent",
        "view_run": "view_agent_output",
        "create": "create_agent",
        "edit": "edit_agent",
        "validate": "validate_agent_graph",
        "fix": "fix_agent_graph",
        "trigger.set_up": "setup_agent_webhook_trigger",
        "trigger.list": "list_agent_triggers",
        "preset.list": "list_presets",
        "preset.update": "update_preset",
        "preset.delete": "delete_preset",
        "folder.list": "list_folders",
        "folder.create": "create_folder",
        "folder.update": "update_folder",
        "folder.move": "move_folder",
        "folder.delete": "delete_folder",
        "folder.add_workflows": "move_agents_to_folder",
    },
}
TOOL_SET_OF: dict[str, tuple[str, str]] = {
    tool: (set_name, action)
    for set_name, actions in TOOL_SETS.items()
    for action, tool in actions.items()
}


def group_call(name: str) -> str:
    """How Otto calls *name*: its group action (``workflow.run``), else its name."""
    return ".".join(TOOL_SET_OF[name]) if name in TOOL_SET_OF else name


def as_group_calls(text: str) -> str:
    """*text* with each ``tool:<member>`` written as its group action, for Otto:
    text shared with external clients names the member tools themselves."""
    return _TOOL_ID.sub(
        lambda m: group_call(m[1]) if m[1] in TOOL_SET_OF else m[0], text
    )


_TOOL_ID = re.compile(r"\btool:([a-z_]+)")


def set_action_member(capability_id: str) -> tuple[str, str, str] | None:
    """``(group, action, member tool)`` for an id like ``workflow.folder.create``."""
    group, _, action = capability_id.strip().partition(".")
    member = TOOL_SETS.get(group, {}).get(action)
    return (group, action, member) if member else None


# Tools that stay in the model's tool list.  Everything else in the registry
# is reached through find/describe/run_capability.  The registry tools are
# listed so the eager set is complete once they exist.
EAGER_CORE: frozenset[str] = frozenset(
    {
        "find_capability",
        "describe_capability",
        "run_capability",
        "resume_capability",
        "bash_exec",
        "ask_question",
        # A presentation tool: Otto would never go searching for one.
        "render_ui",
        "web_search",
        "web_fetch",
        # The three go together: read and write take a file id or path that
        # only a listing hands over, and a model asked where the user's files
        # are calls ``list_workspace_files`` by name. Deferred, that call was
        # refused, and the model fell back to ``ls`` on the sandbox, a
        # different store, and told the user their files were gone.
        "list_workspace_files",
        "read_workspace_file",
        "write_workspace_file",
        "run_sub_session",
        "delegate_to_expert",
        "handoff_to_expert",
        "TodoWrite",
        # The expert prompt tells the model to use ``start_desktop`` by name,
        # and a deferred tool named directly is refused. Eager, the screen
        # goes on in one call instead of a find/run round trip every turn.
        "start_desktop",
        # The computer note names it next to ``start_desktop``, for the same
        # reason.
        "desktop_browser",
        # The memory supplement orders a search before answering anything a
        # past conversation could hold, and a deferred tool named directly is
        # refused, so that order can only be followed eager.
        "memory_search",
        # ``kickoff_turn_disabled_tools`` narrows a hire's first turn to this
        # one tool. Deferred, that gate leaves the turn with no tools at all:
        # the card it exists to open is unreachable, and so is the
        # ``run_capability`` that would reach it.
        "expert_onboarding",
        # The onboarding interview's end signal. An interview is offered no
        # ``run_capability``, so a deferred end signal could never be called;
        # every other chat has it hidden (``interview_disabled_tools``).
        "end_interview",
        # Both open a chat card, and a deferred tool renders as a generic
        # tool row instead of its card.
        "request_work_check",
        "flag_mistake",
        *TOOL_SETS,
    }
)

# Legacy discovery/execution tools the registry replaces.  They get no entry:
# a search for "run a block" should land on the block, not on run_block.
RETIRED_TOOLS: frozenset[str] = frozenset(
    {"find_block", "run_block", "run_mcp_tool", "get_mcp_guide"}
)


def tool_entries(
    tools: "Mapping[str, BaseTool]", groups: Mapping[str, str]
) -> list[CapabilityEntry]:
    """One entry per available tool, skipping the retired discovery tools."""
    return [
        _tool_entry(name, tool, groups.get(name))
        for name, tool in tools.items()
        if name not in RETIRED_TOOLS and name not in TOOL_SETS and tool.is_available
    ]


def _tool_entry(name: str, tool: "BaseTool", group: str | None) -> CapabilityEntry:
    properties = (tool.parameters or {}).get("properties") or {}
    tags = sorted(set(tokenize(name)))
    if group:
        tags.append(group)
    tags += tool.search_keywords
    return CapabilityEntry(
        id=f"tool:{name}",
        kind="tool",
        klass="service",
        name=name,
        purpose=clip_purpose(tool.description),
        description=normalize_text(tool.description),
        tags=tags,
        context="direct",
        implementations=[
            Implementation(kind="tool", ref=name, name=name, context="direct")
        ],
        argument_names=list(properties),
        schema_ref=f"tool:{name}",
        eager=name in EAGER_CORE,
    )
