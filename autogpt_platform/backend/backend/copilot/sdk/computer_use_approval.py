"""What a computer-use call acts on, for the approval system.

Computer use reaches past the folders the user shared, so every call of
``local_pc_computer`` is an outward act: where approvals are enforced it asks
in Ask First and in Auto, until the user's rule says otherwise. A call is one
of three subjects:

- Computer use: seeing the screen and working the mouse and keyboard,
  whatever driver tool the call names. One subject, and its card's main
  button approves it for the rest of the chat.
- The clipboard (``clipboard_read``, ``clipboard_write``): asked about by
  name, so it never runs on a yes to computer use given before the user
  turned the clipboard on.
- A call that reaches the disk. The shim names each tool's approval arguments
  in its tool list (``approval_arguments``): ``screenshot_out_file``,
  ``click.debug_image_out``, clipboard ``file_path`` and ``image_path``,
  ``browser_set_input_files.files``, ``run_script.script``, whose calls
  inside the driver can save a screenshot to a file, and what ``launch_app``
  runs out of sight (a command line, a program's path, extra arguments,
  links or files to open, an inspector port). Its card shows the path, the
  script or what runs.

A command there (``bash_exec``) is a subject of its own too, which the gate
rules on as it does in the sandbox.

Each is keyed to the :class:`Place` the call runs in, so a rule on it counts
for one computer, in one organization, and for no other.

The handler sends an argument to the shim as approved only when the gate
decided on that call's own subject, or the user approved the exact call on a
card that named it (``mcp_seam.approved_for``), and the shim refuses it
otherwise.
"""

from typing import Any

from pydantic import BaseModel, ConfigDict, field_validator

from backend.blocks._preview import ChangePreview
from backend.copilot.constants import AUTOPILOT_NAME
from backend.copilot.gate.policy import LOCAL_PC, Effect
from backend.copilot.gate.subject import Subject
from backend.copilot.local_pc_name import one_line

# Offered only where the user turned the clipboard on, maybe long after a yes
# to computer use.
CLIPBOARD_TOOLS = frozenset({"clipboard_read", "clipboard_write"})
# The arguments of ``local_pc_computer`` itself. The computer-use card leaves
# them out: they name the driver's tool and its numbers, and its yes covers
# every one of them.
_CALL_ARGUMENTS = ["tool", "arguments", "timeout_seconds"]
_THEIR_COMPUTER = "your computer"
# What the card asks, per tool and argument; another approval argument gets a
# general ask and the shim's own words in the reason. A call that uses more
# than one is asked about by the first of them listed here.
_ASKS: dict[tuple[str, str], str] = {
    ("get_window_state", "screenshot_out_file"): "Save a screenshot on your computer",
    ("get_desktop_state", "screenshot_out_file"): "Save a screenshot on your computer",
    # On a Mac: a picture of the window, saved before the click.
    ("click", "debug_image_out"): "Save a screenshot on your computer",
    ("clipboard_write", "file_path"): "Copy a file on your computer to its clipboard",
    ("clipboard_write", "image_path"): (
        "Copy an image on your computer to its clipboard"
    ),
    ("browser_set_input_files", "files"): "Give a web page files from your computer",
    ("run_script", "script"): "Run a script on your computer",
    # The shim starts these out of sight, with no window of their own.
    ("launch_app", "launch_path"): "Run a program on your computer",
    ("launch_app", "path"): "Run a program on your computer",
    ("launch_app", "additional_arguments"): (
        "Start an app on your computer with command-line arguments"
    ),
    ("launch_app", "urls"): "Open links or files on your computer",
    ("launch_app", "webkit_inspector_port"): (
        "Open a debugging port into an app on your computer"
    ),
}
# The arguments a launch names its app with, shown before what it runs.
_LAUNCHED_APP = ("name", "bundle_id", "aumid")
# Arguments the card's headline shows on one line: a script's line breaks.
_ONE_LINE = frozenset({"script"})
# Arguments that write a file, which can replace one already there.
_WRITES = frozenset({"screenshot_out_file", "debug_image_out"})
_MAX_PATHS_CHARS = 300


class Place(BaseModel):
    """Where a call runs, which is where a rule on it counts."""

    model_config = ConfigDict(frozen=True)

    machine_id: str
    organization_id: str | None = None

    @field_validator("machine_id", "organization_id")
    @classmethod
    def _cannot_spell_another_place(cls, part: str | None) -> str | None:
        # A key ends ``@<machine>@<organization>``: a part holding ``@`` could
        # spell another place's key, and an empty machine id names none. A
        # HELLO with either is refused (``ShimHello``); nothing here leans on
        # that.
        if part is not None and (not part or "@" in part):
            raise ValueError("a rule is keyed to ids with no @ in them")
        return part

    def key(self, what: str) -> str:
        return f"{LOCAL_PC}:{what}@{self.machine_id}@{self.organization_id or ''}"


class Computer(BaseModel):
    """The computer a call would run on, as its card names it."""

    model_config = ConfigDict(frozen=True)

    place: Place
    name: str = ""
    # The organization's name where it is a team's, empty where it is the
    # person's own.
    team: str = ""
    # The chat works in more than one of its folders.
    several_folders: bool = False

    @property
    def shown(self) -> str | None:
        return one_line(self.name) or None

    @property
    def where(self) -> str:
        """Where a rule counts, in the words of the card's menu."""
        computer = f"“{self.shown}”" if self.shown else _THEIR_COMPUTER
        team = one_line(self.team)
        return f"{computer} in {team}" if team else computer

    @property
    def past_the_folders(self) -> str:
        folders = "folders" if self.several_folders else "folder"
        return f"That reaches past the {folders} you shared"


def computer_subject(
    tool: str,
    arguments: dict[str, Any],
    spec: dict[str, Any] | None,
    computer: Computer,
) -> Subject:
    """The subject of one computer-use call on *computer*: its own when it
    reaches the disk, the clipboard's for a clipboard tool, else computer
    use."""
    used = used_approval_arguments(spec, arguments)
    if used:
        return _disk_subject(tool, arguments, spec, used, computer)
    if tool in CLIPBOARD_TOOLS:
        return _clipboard_subject(computer)
    return use_subject(computer)


def subject_key(tool: str, used: list[str], place: Place) -> str:
    """The key of :func:`computer_subject`, for a call that uses the approval
    arguments *used*."""
    if used:
        return place.key(f"{tool}:{','.join(sorted(used))}")
    return place.key("clipboard") if tool in CLIPBOARD_TOOLS else use_key(place)


def use_key(place: Place) -> str:
    return place.key("use")


def use_subject(computer: Computer) -> Subject:
    """Seeing the screen of *computer* and working its mouse and keyboard."""
    return Subject(
        key=use_key(computer.place),
        name=f"computer use on {computer.where}",
        effect=Effect.EXTERNAL,
        reason=(
            f"{AUTOPILOT_NAME} can see what is on this computer's screen, and "
            f"click and type in its apps. {computer.past_the_folders}, so he "
            "asks first."
        ),
        preview=ChangePreview(
            ask="Use your computer", object=computer.shown, covers=_CALL_ARGUMENTS
        ),
        approve_covers_chat=True,
    )


def shell_subject(computer: Computer) -> Subject:
    """Commands on *computer*. Which of them ask is for a judge to say, as in the
    sandbox."""
    return Subject(
        key=computer.place.key("shell"),
        name=f"commands on {computer.where}",
        effect=Effect.SHELL,
        preview=ChangePreview(
            ask=f"Run a command on {_THEIR_COMPUTER}", object=computer.shown
        ),
    )


def approval_arguments(spec: dict[str, Any] | None) -> dict[str, str]:
    """The tool's arguments that need the user's approval, as the shim named
    them, each with what it does on the disk."""
    named = (spec or {}).get("approval_arguments")
    if not isinstance(named, dict):
        return {}
    return {name: str(why) for name, why in named.items() if isinstance(name, str)}


def used_approval_arguments(
    spec: dict[str, Any] | None, arguments: dict[str, Any]
) -> list[str]:
    return sorted(
        name
        for name in approval_arguments(spec)
        if arguments.get(name) not in (None, "", [])
    )


def tool_spec(catalog: dict[str, Any], tool: str) -> dict[str, Any] | None:
    return next(
        (
            spec
            for spec in catalog.get("tools") or []
            if isinstance(spec, dict) and spec.get("name") == tool
        ),
        None,
    )


def _clipboard_subject(computer: Computer) -> Subject:
    return Subject(
        key=subject_key("clipboard_read", [], computer.place),
        name=f"clipboard use on {computer.where}",
        effect=Effect.EXTERNAL,
        reason=(
            f"{AUTOPILOT_NAME} can read this computer's clipboard and put text "
            "on it. Something you copied may be there, so he asks about the "
            "clipboard apart from computer use."
        ),
        preview=ChangePreview(
            ask="Use your computer's clipboard", object=computer.shown
        ),
    )


def _disk_subject(
    tool: str,
    arguments: dict[str, Any],
    spec: dict[str, Any] | None,
    used: list[str],
    computer: Computer,
) -> Subject:
    ranked = [argument for (named, argument) in _ASKS if named == tool]
    ordered = sorted(
        used, key=lambda a: ranked.index(a) if a in ranked else len(ranked)
    )
    lead = ordered[0]
    ask = _ASKS.get((tool, lead), f"Use a file on {_THEIR_COMPUTER}")
    why = approval_arguments(spec)[lead]
    return Subject(
        key=subject_key(tool, used, computer.place),
        # A rule on it is for this one computer, so the menu names it.
        name=ask.replace(_THEIR_COMPUTER, computer.where),
        effect=Effect.EXTERNAL,
        reason=(
            f"`{tool}` {why}. {computer.past_the_folders}, so "
            f"{AUTOPILOT_NAME} asks first."
        ),
        irreversible=any(argument in _WRITES for argument in used),
        preview=ChangePreview(ask=ask, object=_shown(tool, arguments, ordered)),
    )


def _shown(tool: str, arguments: dict[str, Any], used: list[str]) -> str:
    """The paths, the script, or the app and what it runs, that the card's
    headline names."""
    values: list[str] = []
    if tool == "launch_app":
        values += [
            str(arguments[name]) for name in _LAUNCHED_APP if arguments.get(name)
        ][:1]
    for name in used:
        value = arguments.get(name)
        items = (
            [str(item) for item in value] if isinstance(value, list) else [str(value)]
        )
        values += [
            " ".join(item.split()) if name in _ONE_LINE else item for item in items
        ]
    shown = ", ".join(values)
    if len(shown) <= _MAX_PATHS_CHARS:
        return shown
    return shown[: _MAX_PATHS_CHARS - 1] + "…"
