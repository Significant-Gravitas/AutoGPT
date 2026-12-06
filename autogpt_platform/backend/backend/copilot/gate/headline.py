"""How a held call is named to the user: the one table the card, the chain row,
Home and the channels all read, so none of them can word it differently."""

from typing import Any

from pydantic import BaseModel

from .references import Reference

# Tool -> (the action, the arguments that name its object, first match wins).
# Every tool the gate can hold; built from our registry, never from the reason.
_ASK: dict[str, tuple[str, tuple[str, ...]]] = {
    "bash_exec": ("Run a command in the sandbox", ()),
    "browser_act": ("Act on the open page", ()),
    "desktop_browser": ("Act in the desktop browser", ()),
    "post_to_chat_platform": ("Post a message", ()),
    "edit_chat_platform_message": ("Edit a posted message", ()),
    "create_agent": ("Create a workflow", ()),
    "customize_agent": ("Customize a workflow", ()),
    "edit_agent": ("Edit a workflow", ()),
    "fix_agent_graph": ("Fix a workflow", ()),
    "enter_agent_building_mode": ("Start building a workflow", ()),
    "create_folder": ("Create library folder", ("name",)),
    "update_folder": ("Update library folder", ("name",)),
    "move_folder": ("Move library folder", ()),
    "delete_folder": ("Delete library folder", ()),
    "move_agents_to_folder": ("Move workflows into library folder", ()),
    "update_preset": ("Update preset", ("name",)),
    "delete_preset": ("Delete a preset", ()),
    "schedule_followup": ("Schedule a follow-up", ("name",)),
    "schedule_routine": ("Schedule a routine", ("title",)),
    "pause_schedule": ("Pause a schedule", ()),
    "resume_schedule": ("Resume a schedule", ()),
    "delete_schedule": ("Delete a schedule", ()),
    "setup_agent_webhook_trigger": ("Set up the trigger", ("name",)),
    "create_feature_request": ("File a feature request", ("title",)),
    "confirm_expert_change": ("Confirm the team change", ()),
    "confirm_expert_soul_update": ("Confirm the teammate change", ()),
    "install_expert_workflow": ("Give a teammate a workflow", ()),
    "remove_expert_workflow": ("Take a workflow from a teammate", ()),
    "grant_expert_credential": ("Give a teammate an account", ()),
    "revoke_expert_credential": ("Take an account from a teammate", ()),
    "delegate_to_expert": ("Hand a task to a teammate", ()),
    "handoff_to_expert": ("Hand this chat to a teammate", ()),
    "message_session": ("Message another chat", ()),
    "run_sub_session": ("Start a subtask", ()),
    "delete_skill": ("Delete skill", ("name",)),
    "delete_workspace_file": ("Delete workspace file", ("path",)),
    "memory_forget_confirm": ("Forget memories", ()),
    # The card names the block or workflow from the call's subject instead.
    "run_capability": ("Run a block", ()),
    "run_agent": ("Run a workflow", ()),
}
# Tool -> the ask for several of its held calls at once, naming the things
# ("create these 3 library folders"). A tool without one keeps its own ask,
# counted ("give a teammate a workflow, all 3").
_GROUP_ASK: dict[str, str] = {
    "bash_exec": "run these {n} commands in the sandbox",
    "post_to_chat_platform": "post these {n} messages",
    "edit_chat_platform_message": "edit these {n} posted messages",
    "create_agent": "create these {n} workflows",
    "customize_agent": "customize these {n} workflows",
    "edit_agent": "edit these {n} workflows",
    "fix_agent_graph": "fix these {n} workflows",
    "create_folder": "create these {n} library folders",
    "update_folder": "update these {n} library folders",
    "move_folder": "move these {n} library folders",
    "delete_folder": "delete these {n} library folders",
    "update_preset": "update these {n} presets",
    "delete_preset": "delete these {n} presets",
    "schedule_followup": "schedule these {n} follow-ups",
    "schedule_routine": "schedule these {n} routines",
    "pause_schedule": "pause these {n} schedules",
    "resume_schedule": "resume these {n} schedules",
    "delete_schedule": "delete these {n} schedules",
    "setup_agent_webhook_trigger": "set up these {n} triggers",
    "create_feature_request": "file these {n} feature requests",
    "run_sub_session": "start these {n} subtasks",
    "delete_skill": "delete these {n} skills",
    "delete_workspace_file": "delete these {n} workspace files",
}
# Tool -> the id whose resolved name is the object when no argument names one.
_OBJECT_ID: dict[str, str] = {
    "edit_agent": "agent_id",
    "update_folder": "folder_id",
    "move_folder": "folder_id",
    "delete_folder": "folder_id",
    "move_agents_to_folder": "folder_id",
    "update_preset": "preset_id",
    "delete_preset": "preset_id",
    "schedule_routine": "routine_id",
    "pause_schedule": "schedule_id",
    "resume_schedule": "schedule_id",
    "delete_schedule": "schedule_id",
    "confirm_expert_change": "confirmation_id",
    "confirm_expert_soul_update": "confirmation_id",
    "install_expert_workflow": "library_agent_id",
    "remove_expert_workflow": "workflow_id",
    "grant_expert_credential": "credential_id",
    "revoke_expert_credential": "credential_id",
    "delegate_to_expert": "expert_id",
    "handoff_to_expert": "expert_id",
    "message_session": "session_id",
    "run_sub_session": "sub_autopilot_session_id",
}
_MAX_OBJECT_CHARS = 60


class Headline(BaseModel):
    ask: str
    object: str | None = None
    # The argument the object came from, which the card does not list again.
    object_key: str | None = None

    @property
    def text(self) -> str:
        return f"{self.ask} “{self.object}”" if self.object else self.ask


def headline_for(
    tool_name: str,
    args: dict[str, Any],
    references: list[Reference] | None = None,
) -> Headline:
    ask, keys = _ASK.get(tool_name, (f"Run {tool_name.replace('_', ' ')}", ()))
    headline = named(ask, keys, args)
    if headline.object:
        return headline
    id_key = _OBJECT_ID.get(tool_name)
    for ref in references or []:
        if ref.key == id_key and ref.name:
            return _named(ask, ref.key, ref.name)
    return headline


def named(ask: str, keys: tuple[str, ...], args: dict[str, Any]) -> Headline:
    """``ask`` plus the first of ``keys`` that holds a name, shortened."""
    for key in keys:
        value = args.get(key)
        if isinstance(value, str) and value.strip():
            return _named(ask, key, value)
    return Headline(ask=ask)


def gated_tools() -> frozenset[str]:
    return frozenset(_ASK)


def group_ask(ask: str, count: int) -> str | None:
    """The ask for *count* held calls that each ask *ask*, naming the things
    ("create these 3 library folders"); None when the table has none."""
    for tool, (single, _) in _ASK.items():
        if single == ask and tool in _GROUP_ASK:
            return _GROUP_ASK[tool].format(n=count)
    return None


def _named(ask: str, key: str, value: str) -> Headline:
    name = " ".join(value.split())
    if len(name) > _MAX_OBJECT_CHARS:
        name = name[: _MAX_OBJECT_CHARS - 1] + "…"
    # The card hides the argument only when the headline shows all of it.
    return Headline(ask=ask, object=name, object_key=key if name == value else None)
