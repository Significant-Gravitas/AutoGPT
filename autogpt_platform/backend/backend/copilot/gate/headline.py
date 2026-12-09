"""How a held call is named to the user: the one table the card, the chain row,
Home and the channels all read, so none of them can word it differently."""

import re
from typing import Any

from pydantic import BaseModel

from backend.copilot.tasks.words import card_line, trim_words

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
    "create_folder": Ask(alone="Create library folder", keys=("name",)),
    "update_folder": Ask(alone="Update library folder", keys=("name",)),
    "move_folder": Ask(alone="Move library folder"),
    "delete_folder": Ask(alone="Delete library folder"),
    "move_agents_to_folder": Ask(alone="Move workflows into library folder"),
    "update_preset": Ask(alone="Update preset", keys=("name",)),
    "delete_preset": Ask(alone="Delete a preset"),
    "schedule_followup": Ask(alone="Schedule a follow-up", keys=("name",)),
    "schedule_routine": Ask(alone="Schedule a routine", keys=("title",)),
    "pause_schedule": Ask(alone="Pause a schedule"),
    "resume_schedule": Ask(alone="Resume a schedule"),
    "delete_schedule": Ask(alone="Delete a schedule"),
    "setup_agent_webhook_trigger": Ask(alone="Set up the trigger", keys=("name",)),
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
    "delete_skill": Ask(alone="Delete skill", keys=("name",)),
    "delete_workspace_file": Ask(alone="Delete workspace file", keys=("path",)),
    "memory_forget_confirm": Ask(alone="Forget memories"),
    # The card names the block or workflow from the call's subject instead.
    "run_capability": Ask(alone="Run a step"),
    "run_agent": Ask(alone="Run a workflow"),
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
# A part of the task's title, as the tool's schema asks for it.
_TITLE_WORDS = 8
# What a prompt holds that names how the platform runs the work, not the
# work: code, a file reference, a block or tool reference, a tool it is run
# through, an id.
_PROMPT_IDS = re.compile(
    r"`[^`]*`|@@agptfile:\S+|\b(?:block|tool):\S+|\bvia\s+run_\w+"
    r"|\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
    re.IGNORECASE,
)
# Words a customer never reads on a card, and tool names ("web_fetch").
_PLATFORM_WORDS = re.compile(
    r"\b(?:subtasks?|blocks?|sandbox(?:es)?)\b|\w_\w", re.IGNORECASE
)
# Where an id was taken out, and the word that led to it ("Use block:...").
_CUT = "\x00"
_LED_TO_CUT = re.compile(
    rf"\b(?:use|using|call|run|via|with|in|from|on|through|see)\s+(?:{_CUT}\s*)+",
    re.IGNORECASE,
)
# What is left leading a sentence once its tool is out ("to find" -> "find").
_LEAD_LEFT_BARE = re.compile(r"^(?:please\s+)?(?:to|then|and)\s+", re.IGNORECASE)
_HEADINGS = re.compile(r"^\s*#.*$", re.MULTILINE)
_PERSONA = re.compile(r"(?:you are|you're|act as|your role)\b", re.IGNORECASE)
_SPACE_BEFORE_MARK = re.compile(r"\s+([,.;:!?])")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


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


def sub_work_title(args: dict[str, Any]) -> str | None:
    """A part of the task as its card names it: the call's ``title`` when it
    reads as a card line, cut to 8 words and 60 characters; else the first
    sentence of its prompt without ids, code or tool names; None when
    neither leaves a plain line. A call without a title still runs: the SDK
    drops ``required`` from the schema and the baseline engine does not
    check it."""
    title = args.get("title")
    if isinstance(title, str) and (line := _title_line(title)):
        return line
    prompt = args.get("prompt")
    return _prompt_title(prompt) if isinstance(prompt, str) else None


def _prompt_title(prompt: str) -> str | None:
    """The prompt's first sentence that is not a persona ("You are a..."),
    with what names how the work runs taken out, and the words that only
    led to it ("Use block:... to find" reads "Find")."""
    text = _PROMPT_IDS.sub(_CUT, _HEADINGS.sub(" ", prompt)).replace("**", "")
    text = _LED_TO_CUT.sub(" ", text).replace(_CUT, " ")
    plain = _SPACE_BEFORE_MARK.sub(r"\1", " ".join(text.split()))
    sentences = (s for s in _SENTENCE_END.split(plain) if not _PERSONA.match(s))
    first = _LEAD_LEFT_BARE.sub("", next(sentences, "").lstrip(" ,.;:"))
    return _title_line(first[:1].upper() + first[1:])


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


def _title_line(text: str) -> str | None:
    words = text.split()
    line = " ".join(words[:_TITLE_WORDS])
    if len(words) > _TITLE_WORDS:
        line = f"{line.rstrip(',.;:')}…"
    line = trim_words(line, _MAX_OBJECT_CHARS).rstrip(".").rstrip()
    if _PROMPT_IDS.search(line) or _PLATFORM_WORDS.search(line):
        return None
    return card_line(line, _MAX_OBJECT_CHARS)


def _named(ask: str, key: str, value: str) -> Headline:
    name = " ".join(value.split())
    if len(name) > _MAX_OBJECT_CHARS:
        name = name[: _MAX_OBJECT_CHARS - 1] + "…"
    # The card hides the argument only when the headline shows all of it.
    return Headline(ask=ask, object=name, object_key=key if name == value else None)
