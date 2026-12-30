"""What every tool does, and what each mode does about it — the part no model decides.

The supervisor (``gate/classifier.py``) only ever adds a question: every
decision here must hold even if it always answered "allow".
"""

from enum import Enum
from typing import Any

from backend.copilot.autopilot_mode import DEFAULT_MODE as DEFAULT_MODE
from backend.copilot.autopilot_mode import AutopilotMode
from backend.copilot.autopilot_mode import strictest_mode as strictest_mode


class Effect(str, Enum):
    READ = "read"
    WORKSPACE = "workspace"
    SHELL = "shell"
    # Work handed to a chat of one of the user's Experts, which the gate covers itself.
    TEAM = "team"
    PLATFORM = "platform"
    # Outward, but cheap to get wrong: Auto lets the supervisor judge it.
    EXTERNAL_JUDGED = "external_judged"
    EXTERNAL = "external"
    # Never gated: the call is itself a question to the user, finishes a
    # review that is already open, or runs nothing.
    UNGATED = "ungated"


# What the gate can hold for an answer, and so what a rule can be set on.
PARKABLE = frozenset(
    {
        Effect.SHELL,
        Effect.TEAM,
        Effect.PLATFORM,
        Effect.EXTERNAL_JUDGED,
        Effect.EXTERNAL,
    }
)


class Verdict(str, Enum):
    RUN = "run"
    JUDGE = "judge"
    ASK = "ask"


_VERDICTS_BY_STRICTNESS = (Verdict.ASK, Verdict.JUDGE, Verdict.RUN)


def is_stricter(verdict: Verdict, than: Verdict) -> bool:
    order = _VERDICTS_BY_STRICTNESS.index
    return order(verdict) < order(than)


_READ = frozenset(
    {
        "ask_question",
        # One bounded model call with no tools; a paid read.
        "consult_teammate",
        "decompose_goal",
        "describe_capability",
        "expert_onboarding",
        "find_agent",
        "find_capability",
        "find_library_agent",
        "find_session",
        "flag_mistake",
        "get_agent_building_guide",
        "get_doc_page",
        "get_platform_info",
        "get_sub_session_result",
        "list_agent_triggers",
        "list_chat_platform_channels",
        "list_expert_chats",
        "list_expert_credentials",
        "list_expert_workflows",
        "list_folders",
        "list_presets",
        "list_routines",
        "list_schedules",
        "list_skills",
        "list_team",
        "list_workspace_files",
        "memory_forget_search",
        "memory_search",
        "read_expert_chat",
        "read_last_result",
        "request_work_check",
        "read_skill",
        "read_workspace_file",
        # Draws cards from what Otto wrote; touches nothing.
        "render_ui",
        "search_docs",
        "search_feature_requests",
        "validate_agent_graph",
        "view_agent_output",
        "web_fetch",
        "web_search",
        "browser_navigate",
        "browser_screenshot",
    }
)

_WORKSPACE = frozenset(
    {
        "TodoWrite",
        "add_understanding",
        "memory_store",
        "start_desktop",
        "store_skill",
        "write_workspace_file",
    }
)

_PLATFORM = frozenset(
    {
        "create_agent",
        "customize_agent",
        "edit_agent",
        "enter_agent_building_mode",
        "fix_agent_graph",
        "create_folder",
        "delete_folder",
        "move_agents_to_folder",
        "move_folder",
        "update_folder",
        "delete_preset",
        "update_preset",
        "delete_schedule",
        "pause_schedule",
        "resume_schedule",
        "schedule_followup",
        "schedule_routine",
        "setup_agent_webhook_trigger",
        # Turn a run's public link on or off. Judged, not asked, in Auto: the
        # supervisor holds a share the person didn't ask for. The link comes
        # back to the chat, which can hand it on with any tool it has,
        # web_fetch and browser_navigate included.
        "share_run",
        "unshare_run",
        "create_feature_request",
        "confirm_expert_change",
        "confirm_expert_soul_update",
        "grant_expert_credential",
        "install_expert_workflow",
        "remove_expert_workflow",
        "revoke_expert_credential",
        "message_session",
        "run_sub_session",
        # Deletes inside the workspace: the user may have put the thing there.
        "delete_skill",
        "delete_workspace_file",
        "memory_forget_confirm",
    }
)

# The chat they open keeps this one's origin, so the gate judges what the Expert does
# there; Ask First still asks, as that chat runs in Auto.
_TEAM = frozenset({"delegate_to_expert", "handoff_to_expert"})

_EXTERNAL = frozenset({"browser_act", "desktop_browser"})

# A bot post in a chat platform the user linked: the supervisor judges it.
_EXTERNAL_JUDGED = frozenset({"edit_chat_platform_message", "post_to_chat_platform"})

_UNGATED = frozenset(
    {
        "connect_integration",
        "request_credential_grant",
        "resume_capability",
        # Closes the onboarding interview it is called in, and reaches nothing
        # outside that chat.
        "end_interview",
        # Previews: they only park a proposal and put it to the user on its own
        # card. The confirm that applies it is what the gate holds.
        "hire_expert",
        "raise_expert",
        "update_expert",
        "update_expert_soul",
    }
)

# Decided by the block or workflow they run (``gate_subject``); without one
# they cannot be read, and unreadable asks.
_BY_SUBJECT = frozenset({"run_agent", "run_capability"})

# Registered straight onto the MCP server by ``create_copilot_mcp_server``, so
# the second seam in ``sdk/tool_adapter.py`` is the only gate they reach.
MCP_FILE_WRITE_TOOLS = frozenset({"Edit", "Write", "edit_file", "write_file"})
MCP_FILE_READ_TOOLS = frozenset(
    {"Read", "glob", "grep", "read_file", "read_tool_result"}
)
# Registered the same way when a Local PC executor offers computer use: the
# tool list it reads is a read. ``local_pc_computer`` stays unclassified: its
# subject says what a call acts on (``sdk/computer_use_approval.py``).
MCP_COMPUTER_READ_TOOLS = frozenset({"local_pc_computer_tools"})

_EFFECTS: dict[str, Effect] = {
    **{
        name: Effect.READ
        for name in _READ | MCP_FILE_READ_TOOLS | MCP_COMPUTER_READ_TOOLS
    },
    **{name: Effect.WORKSPACE for name in _WORKSPACE | MCP_FILE_WRITE_TOOLS},
    "bash_exec": Effect.SHELL,
    **{name: Effect.TEAM for name in _TEAM},
    **{name: Effect.PLATFORM for name in _PLATFORM},
    **{name: Effect.EXTERNAL_JUDGED for name in _EXTERNAL_JUDGED},
    **{name: Effect.EXTERNAL for name in _EXTERNAL | _BY_SUBJECT},
    **{name: Effect.UNGATED for name in _UNGATED},
}

# What a rule on the person's own computer names, before the ``@`` that says which one
# (``sdk/computer_use_approval``): that it is there, and commands. ``bash_exec`` alone is
# the sandbox's, so a rule on commands in one place says nothing of another.
LOCAL_PC = "local_pc_computer"
LOCAL_PC_SHELL = f"{LOCAL_PC}:shell"

# The policy a recorded verdict was reached under: ``chat_gate_shadow_decision``
# carries it beside the supervisor's ``rubric_version``, so verdicts from two
# policies are never counted as one. Raise it with any change to what the gate
# decides for some call: this table, an effect, what can be parked, or a step
# of ``check_action``. ``policy_test.py`` fails a change to this table until
# the version moves with it.
POLICY_VERSION = 6

_MODE_VERDICTS: dict[AutopilotMode, dict[Effect, Verdict]] = {
    # Work in the chat's own sandbox never asks; the supervisor still holds a
    # command that reaches outside it.
    "ask_first": {
        Effect.READ: Verdict.RUN,
        Effect.WORKSPACE: Verdict.RUN,
        Effect.SHELL: Verdict.JUDGE,
        Effect.TEAM: Verdict.ASK,
        Effect.PLATFORM: Verdict.ASK,
        Effect.EXTERNAL_JUDGED: Verdict.ASK,
        Effect.EXTERNAL: Verdict.ASK,
    },
    # An outward act asks until the user's rule on it says otherwise; one cheap
    # to get wrong goes to the supervisor instead.
    "auto": {
        Effect.READ: Verdict.RUN,
        Effect.WORKSPACE: Verdict.RUN,
        Effect.SHELL: Verdict.JUDGE,
        Effect.TEAM: Verdict.RUN,
        Effect.PLATFORM: Verdict.JUDGE,
        Effect.EXTERNAL_JUDGED: Verdict.JUDGE,
        Effect.EXTERNAL: Verdict.ASK,
    },
    "unsupervised": {effect: Verdict.RUN for effect in Effect},
}


# A paid read with no subject to price it: consult_teammate is one bounded
# call on the cheap aux model, well under a cent.
_ESTIMATES = {"consult_teammate": 10_000}


def estimate_for(tool_name: str) -> int:
    """What one call of a tool is expected to cost, in microdollars."""
    return _ESTIMATES.get(tool_name, 0)


# Deletes that destroy data no restore path brings back. A folder delete is not
# one: its agents move to the root and its rows are only flagged deleted.
_IRREVERSIBLE = frozenset({"delete_schedule", "delete_skill", "delete_workspace_file"})


def is_irreversible(tool_name: str, args: dict[str, Any]) -> bool:
    if tool_name == "memory_forget_confirm":
        # The default retracts the memory; only a hard delete destroys it.
        return args.get("hard_delete") is True
    return tool_name in _IRREVERSIBLE


def effect_for(tool_name: str) -> Effect:
    # A tool nobody classified is a platform edit: judged in Auto, asked in Ask First.
    return _EFFECTS.get(tool_name, Effect.PLATFORM)


def is_shell(rule_key: str) -> bool:
    """Whether a rule on this subject would be one on the shell: on every command there
    is, in the sandbox or on the person's own computer."""
    what, _, _ = rule_key.partition("@")
    return what == LOCAL_PC_SHELL or effect_for(rule_key) is Effect.SHELL


def is_computer_use(rule_key: str) -> bool:
    """Whether a rule on this subject would be one on the person's own computer, but not
    on commands there."""
    return rule_key.startswith(f"{LOCAL_PC}:") and not is_shell(rule_key)


def verdict_for(mode: AutopilotMode, tool_name: str) -> Verdict:
    return verdict_for_effect(mode, effect_for(tool_name))


def verdict_for_effect(mode: AutopilotMode, effect: Effect) -> Verdict:
    if effect is Effect.UNGATED:
        return Verdict.RUN
    return _MODE_VERDICTS[mode][effect]


def classified_tools() -> frozenset[str]:
    return frozenset(_EFFECTS)
