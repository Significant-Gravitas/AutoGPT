"""What a computer-use call acts on, for the approval system.

Computer use reaches past the folder the user shared, so every call of
``local_pc_computer`` is an outward act: it asks in Ask First and in Auto
until the user's rule says otherwise, on a card the approval system draws.
Nothing else asks: a chat keeps no answer of its own.

A call is one of three subjects, each keyed to the computer it would run on,
so a rule the user sets holds for that computer and no other:

- Computer use: seeing a window and working the mouse and keyboard, whatever
  driver tool the call names. One subject, so "from now on" covers it all.
- The clipboard (``clipboard_read``, ``clipboard_write``): asked for by name,
  so it never runs on a yes to computer use given before it was turned on.
- A call that reaches the disk. The shim names each tool's approval
  arguments in its tool list (``approval_arguments``): ``screenshot_out_file``,
  ``click.debug_image_out``, clipboard ``file_path`` and ``image_path``,
  ``browser_set_input_files.files``, ``run_script.script``, whose calls
  inside the driver can save a screenshot to a file, and what ``launch_app``
  runs out of sight (a command line, a program's path, extra arguments,
  links or files to open, an inspector port). A call that uses one asks on
  a card that shows the path, the script or what runs.

A call made while the tool list could not be read is asked about as computer
use, with why it asks: nobody can tell yet which of the three it is.

The handler runs a call only on a verdict the gate reached on that call's
subject as the tool list reads when it runs, or on the user's approval of the
exact call (``mcp_seam.approved_for``), and the shim refuses a disk argument
it was not sent as approved.
"""

from typing import Any

from pydantic import BaseModel, ConfigDict, field_validator

from backend.blocks._preview import ChangePreview
from backend.copilot import gate
from backend.copilot.constants import AUTOPILOT_NAME
from backend.copilot.context import get_execution_context
from backend.copilot.gate.policy import Effect
from backend.copilot.gate.subject import Subject
from backend.copilot.local_pc_access import LocalPCAccess, off_refusal, one_line
from backend.copilot.tools.local_pc_shim import LocalPCShim, ShimConnectionGuard

_KEY_PREFIX = "local_pc_computer"
# Offered only where the user turned the clipboard on, maybe long after a yes
# to computer use.
CLIPBOARD_TOOLS = frozenset({"clipboard_read", "clipboard_write"})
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


class Computer(BaseModel):
    """The computer a call would run on: the id a rule is keyed to, and the
    name its card shows."""

    model_config = ConfigDict(frozen=True)

    machine_id: str
    name: str = ""

    @classmethod
    def of(cls, shim: LocalPCShim, guard: ShimConnectionGuard) -> "Computer":
        """The computer behind *shim*, on the connection *guard* was taken on."""
        return cls(machine_id=guard.machine_id, name=shim.display_name)

    @field_validator("machine_id")
    @classmethod
    def _names_one_computer(cls, machine_id: str) -> str:
        # A key ends ``@<machine id>``: an id holding ``@`` could spell another
        # computer's key, and an empty one names none. A HELLO with either is
        # refused (``ShimHello``); nothing here leans on that.
        if not machine_id or "@" in machine_id:
            raise ValueError("a rule is keyed to a machine id with no @ in it")
        return machine_id

    @property
    def shown(self) -> str:
        """The name as a card shows it; empty for a computer that gave none."""
        return one_line(self.name)

    @property
    def placed(self) -> str:
        """Where a rule's name says the subject is."""
        return f"on “{self.shown}”" if self.shown else "on your computer"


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


def use_subject(computer: Computer) -> Subject:
    """Seeing the screen of *computer* and working its mouse and keyboard."""
    return Subject(
        key=use_subject_key(computer.machine_id),
        name=f"computer use {computer.placed}",
        effect=Effect.EXTERNAL,
        reason=(
            f"{AUTOPILOT_NAME} can see what is on this computer's screen, and "
            "click and type in its apps. That reaches past the folder you "
            "shared, so he asks first."
        ),
        preview=ChangePreview(ask="Use your computer", object=computer.shown or None),
    )


def unreadable_subject(computer: Computer) -> Subject:
    """The tool list could not be read, so nobody can tell whether the call
    reaches the disk. It is asked about as computer use on *computer*, with
    why it asks, the way the gate asks about a workflow with a step it cannot
    read: under that workflow's own key (``gate.subject.workflow_subject``).
    So the rule its card offers is the one computer use keeps. The handler
    still runs the call only as what the tool list says it is, once it reads."""
    return use_subject(computer).model_copy(
        update={
            "reason": (
                f"{AUTOPILOT_NAME} could not read which of this computer's tools "
                "reach its disk, so he asks."
            )
        }
    )


async def unapproved_refusal(name: str, shim: LocalPCShim, call: str = "") -> str:
    """Why a call of the tool *name* that no verdict of the gate covers did
    not run: this chat cannot ask, or the gate's verdict is on what the call
    was when it was checked. *call* names the call in the second sentence,
    where *name* carries a driver tool's."""
    user_id, session = get_execution_context()
    if session is None or not await gate.gate_active(user_id, session):
        access = LocalPCAccess(name=shim.display_name, platform=shim.platform)
        return off_refusal(name, "screen", "cannot_ask", access)
    return (
        f"`{call or name}` did not run: the call no longer matches what was "
        "approved, so nothing approved it as it stands. Nothing ran. Make the "
        "call again."
    )


def use_subject_key(machine_id: str) -> str:
    return f"{_KEY_PREFIX}:use@{machine_id}"


def disk_subject_key(tool: str, used: list[str], machine_id: str) -> str:
    # A machine id holds no ``@`` (``Computer``), so the last one always ends
    # the call's part.
    return f"{_KEY_PREFIX}:{tool}:{','.join(sorted(used))}@{machine_id}"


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
        key=_clipboard_subject_key(computer.machine_id),
        name=f"clipboard use {computer.placed}",
        effect=Effect.EXTERNAL,
        reason=(
            f"{AUTOPILOT_NAME} can read this computer's clipboard and put text "
            "on it. Something you copied may be there, so he asks about the "
            "clipboard apart from computer use."
        ),
        preview=ChangePreview(
            ask="Use your computer's clipboard", object=computer.shown or None
        ),
    )


def _clipboard_subject_key(machine_id: str) -> str:
    return f"{_KEY_PREFIX}:clipboard@{machine_id}"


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
    ask = _ASKS.get((tool, lead), "Use a file on your computer")
    why = approval_arguments(spec)[lead]
    return Subject(
        key=disk_subject_key(tool, used, computer.machine_id),
        name=ask,
        effect=Effect.EXTERNAL,
        reason=(
            f"`{tool}` {why}. That reaches past the folders you shared, so "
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
