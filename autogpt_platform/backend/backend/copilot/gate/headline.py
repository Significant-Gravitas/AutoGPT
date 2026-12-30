"""How a held call is named to the user: the one table the card, the chain row,
Home and the channels all read, so none of them can word it differently."""

from typing import Any

from pydantic import BaseModel

from .plain_words import sub_work_title
from .references import Reference


class Ask(BaseModel, frozen=True):
    """How a held call asks: *alone* when nothing names its object, *named*
    before the object's name when something does (None: *alone* there too).
    Plain words for the customer: no tool, block, sandbox or subtask."""

    alone: str
    # The arguments that name its object, first match wins.
    keys: tuple[str, ...] = ()
    named: str | None = None

    @property
    def before_name(self) -> str:
        return self.named or self.alone


# Every tool the gate can hold; built from our registry, never from the reason.
_ASK: dict[str, Ask] = {
    "bash_exec": Ask(alone="Run a command"),
    "browser_act": Ask(alone="Use the open web page"),
    "desktop_browser": Ask(alone="Use the browser on your computer"),
    "post_to_chat_platform": Ask(alone="Post a message"),
    "edit_chat_platform_message": Ask(alone="Edit a posted message"),
    "create_agent": Ask(alone="Create a workflow"),
    "customize_agent": Ask(alone="Customize a workflow"),
    "edit_agent": Ask(alone="Edit a workflow"),
    "fix_agent_graph": Ask(alone="Fix a workflow"),
    "enter_agent_building_mode": Ask(alone="Start building a workflow"),
    "create_folder": Ask(alone="Create a library folder", keys=("name",)),
    "update_folder": Ask(alone="Update a library folder", keys=("name",)),
    "move_folder": Ask(alone="Move a library folder"),
    "delete_folder": Ask(alone="Delete a library folder"),
    "move_agents_to_folder": Ask(alone="Move workflows into a library folder"),
    "update_preset": Ask(alone="Update a preset", keys=("name",)),
    "delete_preset": Ask(alone="Delete a preset"),
    "schedule_followup": Ask(alone="Schedule a follow-up", keys=("name",)),
    "schedule_routine": Ask(alone="Schedule a routine", keys=("title",)),
    "pause_schedule": Ask(alone="Pause a schedule"),
    "resume_schedule": Ask(alone="Resume a schedule"),
    "delete_schedule": Ask(alone="Delete a schedule"),
    "setup_agent_webhook_trigger": Ask(alone="Set up the trigger", keys=("name",)),
    "share_run": Ask(alone="Share a run publicly"),
    "unshare_run": Ask(alone="Stop sharing a run"),
    "create_feature_request": Ask(alone="File a feature request", keys=("title",)),
    "confirm_expert_change": Ask(alone="Confirm the team change"),
    "confirm_expert_soul_update": Ask(alone="Confirm the Expert change"),
    "install_expert_workflow": Ask(alone="Give an Expert a workflow"),
    "remove_expert_workflow": Ask(alone="Take a workflow from an Expert"),
    "grant_expert_credential": Ask(alone="Give an Expert an account"),
    "revoke_expert_credential": Ask(alone="Take an account from an Expert"),
    "delegate_to_expert": Ask(alone="Give a task to an Expert", named="Give a task to"),
    "handoff_to_expert": Ask(
        alone="Hand this chat to an Expert", named="Hand this chat to"
    ),
    "message_session": Ask(
        alone="Send a message to another chat", named="Send a message to"
    ),
    # Named by its title, or one made from its prompt (``sub_work_title``).
    "run_sub_session": Ask(
        alone="Start a part of the task", keys=("title",), named="Start"
    ),
    "delete_skill": Ask(alone="Delete a skill", keys=("name",)),
    "delete_workspace_file": Ask(alone="Delete a file", keys=("path",)),
    "memory_forget_confirm": Ask(alone="Forget memories"),
    # The card names the block or workflow from the call's subject instead.
    "run_capability": Ask(alone="Run a step"),
    "run_agent": Ask(alone="Run a workflow"),
}
# Tool -> the arguments its card may show, in order (``card_fields``): what
# leaves the platform or changes something the customer owns, the named things
# it acts on (shown only as the names they resolved to) and schedules (only in
# words). Never a model setting, an id, or instructions written for another
# model: the prompt of a part of the task, a delegation, a hand-over or a
# routine. The stored arguments stay whole; only the card leaves these out.
CARD_SHOWS: dict[str, tuple[str, ...]] = {
    "bash_exec": ("command",),
    "browser_act": ("action", "target", "value"),
    "desktop_browser": ("actions",),
    "post_to_chat_platform": (
        "platform",
        "channel",
        "target",
        "thread_name",
        "content",
    ),
    "edit_chat_platform_message": ("platform", "target", "content"),
    "create_agent": ("folder_id",),
    "customize_agent": ("folder_id",),
    "edit_agent": (),
    "fix_agent_graph": (),
    "enter_agent_building_mode": (),
    "create_folder": ("name", "parent_id"),
    "update_folder": ("folder_id", "name"),
    "move_folder": ("folder_id", "target_parent_id"),
    "delete_folder": ("folder_id",),
    "move_agents_to_folder": ("agent_ids", "folder_id"),
    "update_preset": ("preset_id", "name", "description", "is_active"),
    "delete_preset": ("preset_id",),
    # Its message is what runs then, written for the chat it lands in.
    "schedule_followup": ("name", "delay_seconds", "cron", "session_id"),
    "schedule_routine": ("title", "crons", "delay_seconds", "expert_id"),
    "pause_schedule": ("schedule_id",),
    "resume_schedule": ("schedule_id",),
    "delete_schedule": ("schedule_id",),
    "setup_agent_webhook_trigger": (
        "name",
        "library_agent_id",
        "graph_id",
        "description",
    ),
    "share_run": ("run_id",),
    "unshare_run": ("run_id",),
    "create_feature_request": ("title", "description"),
    "confirm_expert_change": ("confirmation_id",),
    "confirm_expert_soul_update": ("confirmation_id",),
    "install_expert_workflow": (
        "library_agent_id",
        "store_listing_version_id",
        "expert_id",
    ),
    "remove_expert_workflow": ("workflow_id", "library_agent_id", "expert_id"),
    "grant_expert_credential": ("expert_id", "credential_id"),
    "revoke_expert_credential": ("expert_id", "credential_id"),
    "delegate_to_expert": ("expert_id",),
    "handoff_to_expert": ("expert_id",),
    # Its message is an instruction to the other chat.
    "message_session": ("session_id",),
    # Its title when the headline had to cut it, and the summary the model
    # wrote for the customer, each only when it reads plain.
    "run_sub_session": ("title", "summary"),
    "delete_skill": ("name", "expert_id"),
    "delete_workspace_file": ("path", "file_id"),
    "memory_forget_confirm": (),
    # A block or a connected server's card lists the call's own input instead.
    "run_capability": (),
    "run_agent": (
        "library_agent_id",
        "preset_id",
        "inputs",
        "schedule_name",
        "cron",
        "timezone",
    ),
}
# Tool -> the ask for several of its held calls at once, naming the things
# ("create these 3 library folders"). A tool without one keeps its own ask,
# counted ("give an Expert a workflow, all 3").
_GROUP_ASK: dict[str, str] = {
    "bash_exec": "run these {n} commands",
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
    "share_run": "share these {n} runs publicly",
    "unshare_run": "stop sharing these {n} runs",
    "create_feature_request": "file these {n} feature requests",
    "run_sub_session": "start these {n} parts of the task",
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
    ask = _ASK.get(tool_name) or Ask(alone=f"Run {tool_name.replace('_', ' ')}")
    if tool_name == "run_sub_session":
        headline = _sub_work_headline(ask, args)
    else:
        headline = named(ask.alone, ask.keys, args, ask.named)
    if headline.object:
        return headline
    id_key = _OBJECT_ID.get(tool_name)
    for ref in references or []:
        if ref.key == id_key and ref.name:
            return _named(ask.before_name, ref.key, ref.name)
    return Headline(ask=ask.alone)


def named(
    ask: str,
    keys: tuple[str, ...],
    args: dict[str, Any],
    before_name: str | None = None,
) -> Headline:
    """``ask`` plus the first of ``keys`` that holds a name, shortened; the
    name follows *before_name* instead when given ("Give a task to")."""
    for key in keys:
        value = args.get(key)
        if isinstance(value, str) and value.strip():
            return _named(before_name or ask, key, value)
    return Headline(ask=ask)


def gated_tools() -> frozenset[str]:
    return frozenset(_ASK)


def group_ask(tool_name: str, count: int) -> str | None:
    """The ask for *count* held calls of *tool_name*, naming the things
    ("create these 3 library folders"); None when the table has none."""
    line = _GROUP_ASK.get(tool_name)
    return line.format(n=count) if line else None


def alone_ask(tool_name: str, ask: str) -> str:
    """*ask* as it reads with no name after it: a tool's ask before a name
    ("Give a task to") reads as its ask alone ("Give a task to an Expert");
    any other ask is kept."""
    entry = _ASK.get(tool_name)
    if entry is not None and entry.named is not None and ask == entry.named:
        return entry.alone
    return ask


def _sub_work_headline(ask: Ask, args: dict[str, Any]) -> Headline:
    title = sub_work_title(args)
    if title is None:
        return Headline(ask=ask.alone)
    # The card hides the argument only when the headline shows all of it.
    raw = args.get("title")
    whole = isinstance(raw, str) and title == " ".join(raw.split()).rstrip(".")
    return Headline(
        ask=ask.before_name, object=title, object_key="title" if whole else None
    )


def _named(ask: str, key: str, value: str) -> Headline:
    name = " ".join(value.split())
    if len(name) > _MAX_OBJECT_CHARS:
        name = name[: _MAX_OBJECT_CHARS - 1] + "…"
    # The card hides the argument only when the headline shows all of it.
    return Headline(ask=ask, object=name, object_key=key if name == value else None)
