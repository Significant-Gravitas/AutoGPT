"""What the assistant wrote on the person's own computer in a chat, as far as the chat's
own words tell: its file tools, a tool that saves to a path, and what its commands wrote
to. What a program wrote by itself is not among it, and is looked for on the disk
(``changed_on_disk``), for which this also tells where the chat's commands went.
"""

import contextlib
import functools
import json
import posixpath
import re
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from backend.copilot.context import get_workdir, resolve_executor_path
from backend.copilot.model import ChatMessage

from .policy import MCP_FILE_WRITE_TOOLS
from .shell_commands import Shell, read_commands, resolve_path
from .shell_syntax import SimpleCommand
from .windows_commands import names_written

if TYPE_CHECKING:
    from backend.copilot.tools.local_pc_shim import LocalPCShim

# Of a long command only this much is read for what it writes to: it starts with that.
_COMMAND_CHARS = 20_000
# A path is no longer than this, but on a Windows that is set up for it.
_PATH_CHARS = 4_096
# Of the folders, so many are looked for, the newest.
_MOST_FOLDERS = 500
_MAY_WRITE = re.compile(
    r">|\b(tee|cp|mv|ln|install|rsync|sed|curl|wget|copy|move|ren)\b|\s-(o|O|-output)|-"
    r"(content|item|file|webrequest|object)\b",
    re.IGNORECASE,
)
# What a command redirects into. Not another descriptor, as `2>&1` does.
_INTO = re.compile(r"(?:&|\d)?>>?\|?[ \t]*(?!&)(\"[^\"]*\"|'[^']*'|[^\s;&|<>()\"']+)")
_PUTS_LAST = frozenset({"cp", "mv", "ln", "install", "rsync"})
_INTO_OPTIONS = frozenset({"-o", "-O", "--output", "--output-document"})
# A word that may name a file, and not a folder, a value or a variable.
_FILE_NAME = re.compile(r"[./\\]|file$", re.IGNORECASE)
# Anything in a command that is written as a path is, code for an interpreter included.
# It starts only where a word does, else a long one is gone through from every character.
_PATH = re.compile(
    r"(?<![\w.@+/\\-])(?:[A-Za-z]:)?[/\\]?[\w.@+-]++(?:[/\\]++[\w.@+-]++)+"
)
_GOES_TO = re.compile(
    r"\b(?:cd|chdir|pushd)\s+(?:/d\s+)?(\"[^\"]+\"|'[^']+'|[^\s&|;]+)"
)
_ENDING = re.compile(r"\w\.\w+$")
# These load nothing that they are not given. Not `rg`, which can run a program.
_LOOKS = frozenset("cat cd df du echo grep head ls printf pwd stat tail wc".split())


class InChat(BaseModel):
    """Each by its path, the newest first."""

    files: list[str] = []
    # Where those are, and those that its commands went to or named.
    folders: list[str] = []


def written_in_chat(messages: list[ChatMessage], pc: "LocalPCShim") -> InChat:
    is_windows, root = pc.platform == "windows", get_workdir(pc)
    by_command: Callable[[str], list[str]] = (
        names_written if is_windows else functools.partial(_written_by, root=root)
    )
    files: dict[str, None] = {}
    named: dict[str, None] = {}
    for message in reversed(messages):
        for call in reversed(message.tool_calls or []):
            tool, args = _call(call.get("function") or {})
            command = str(args.get("command") or "") if tool == "bash_exec" else ""
            command = command[:_COMMAND_CHARS]
            names = by_command(command) if _MAY_WRITE.search(command) else []
            names = [name for name in names if _FILE_NAME.search(name)]
            to = args.get(
                "file_path" if tool in MCP_FILE_WRITE_TOOLS else "save_to_path"
            )
            files |= _inside([*names, str(to)] if to else names, pc)
            if len(named) < _MOST_FOLDERS:
                named |= _inside(_folders_in(command), pc)
    parents = dict.fromkeys(_folder_of(path) for path in files)
    folders = [*list(parents)[:_MOST_FOLDERS], *list(named)[:_MOST_FOLDERS]]
    return InChat(files=list(files), folders=list(dict.fromkeys(folders)))


def folders_named(text: str, pc: "LocalPCShim") -> list[str]:
    """Those of the chat's folders that a command or a script goes to, or names by a
    path."""
    named = list(dict.fromkeys(_folders_in(text)))[:_MOST_FOLDERS]
    return list(_inside(named, pc))


def only_looks(command: str, pc: "LocalPCShim") -> bool:
    """Whether it starts nothing that loads a file which it is not given. On Windows
    nothing here can tell."""
    if pc.platform == "windows":
        return False
    read = read_commands(command, _shell(get_workdir(pc)))
    return not (read.unfinished or read.functions or read.assigned) and all(
        placed.command.words and placed.command.words[0] in _LOOKS
        for placed in read.commands
    )


def _call(function: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """A call's tool and arguments. None for one that makes no sense."""
    tool = str(function.get("name"))
    try:
        args: Any = json.loads(function.get("arguments") or "{}")
    except (json.JSONDecodeError, TypeError):
        return tool, {}
    if tool == "run_capability" and isinstance(args, dict):
        tool, args = str(args.get("id")).removeprefix("tool:"), args.get("input")
    return tool, args if isinstance(args, dict) else {}


@functools.lru_cache(maxsize=1_000)
def _written_by(command: str, root: str) -> list[str]:
    """What a shell on macOS or Linux writes to when it is given ``command``."""
    names: list[str] = []
    for placed in read_commands(command, _shell(root)).commands:
        for word in _targets(placed.command):
            names += sorted(resolve_path(placed.folders, word, new_home=True) or ())
    return names


def _targets(command: SimpleCommand) -> list[str]:
    into = [name.strip("\"'") for name in _INTO.findall(command.text)]
    program = posixpath.basename(command.words[0]) if command.words else ""
    given = command.words[1:]
    files = [word for word in given if not word.startswith("-")]
    if program == "tee":
        into += files
    elif program in _PUTS_LAST and len(files) > 1:
        *sources, last = files
        into += [last, *(posixpath.join(last, posixpath.basename(s)) for s in sources)]
    elif program == "sed" and any(word.startswith("-i") for word in given):
        into += files[-1:]
    into += [
        posixpath.basename(word) if "://" in word else word
        for option, word in zip(given, given[1:])
        if option in _INTO_OPTIONS
    ]
    return [word for word in into if _FILE_NAME.search(word) and word[-1] != "/"]


def _folders_in(command: str) -> list[str]:
    went_to = [folder.strip("\"'") for folder in _GOES_TO.findall(command)]
    named = [
        _folder_of(path) if _ENDING.search(path) else path
        for path in _PATH.findall(command)
    ]
    return [*went_to, *named]


def _folder_of(path: str) -> str:
    return re.sub(r"[/\\]+[^/\\]*$", "", path)


def _shell(root: str) -> Shell:
    return Shell(folders=frozenset({root}), new_home=True, on_path=())


def _inside(names: list[str], pc: "LocalPCShim") -> dict[str, None]:
    """Their paths, without those outside the chat's folders, where nothing is read."""
    paths: dict[str, None] = {}
    for name in names:
        with contextlib.suppress(ValueError):
            path = resolve_executor_path(name, pc)
            if len(path) <= _PATH_CHARS:
                paths[path] = None
    return paths
