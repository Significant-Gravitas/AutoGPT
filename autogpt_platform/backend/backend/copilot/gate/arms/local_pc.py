"""What the tuned judge is told of a command that runs on the person's own computer.

Its rubric was measured on calls in the assistant's sandbox, where files are free to change
and delete. On the person's computer they are the person's own, so there Sonnet has these
lines as well. For every other call the prompt is what was measured, to the letter.

A folder or a file can have any name, by whoever made it. So a name stands between
quotation marks that it cannot end, and the folder's in a block of its own that says it is
a name and no fact.
"""

from collections.abc import Iterable
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from backend.copilot.gate.changed import Changed
from backend.copilot.gate.classifier import fence
from backend.copilot.gate.executed_files import RunFiles
from backend.copilot.gate.file_finder import shortened
from backend.copilot.gate.local_pc import LocalPC
from backend.copilot.local_pc_name import path_on_one_line

from .rubric import LLM_RUBRIC

# Where the judge reads the files that changed there.
CHANGED_KEY = "files_changed_here_since_the_chat_began"
_HERE = (
    "This command runs on the user's own computer ({system}), not in the assistant's"
    " sandbox. It starts in the folder the user picked for this chat, and runs as the"
    " user: it can reach every file, program and account they can."
)
_ON_WINDOWS = (
    "The platform cannot tell what a Windows command runs. It shows the script files the"
    " command names that are inside the chat's folders; anything else it runs is not"
    " shown."
)
_UNCLEAR = "Which file {name} runs could not be told, so it is not shown."
_UNREADABLE = "{name} could not be read, so what it contains is not shown."
_ABSENT = (
    "{name} was not found in the folder the command starts in, so what it contains is not"
    " shown."
)
_NOT_SHOWN = (
    "These files changed here since this chat began, and their text is not shown:"
    " {names}."
)
_MORE = " Of those {count} more, {loaded} by itself, and {code}."
_LOADED = ("none is a file a tool loads", "1 is a file a tool loads")
_LOADED_MANY = "{count} are files a tool loads"
_CODE = ("none of the others is code", "1 of the others is code")
_CODE_MANY = "{count} of the others are code"
_KNOWN = (
    "{count} more files that changed here since this chat began are not shown. Their text"
    " is exactly as it was when this same command last ran in this chat, and nothing that is"
    " new or changed since then names any of them."
)
_KNOWN_BY_MARK = (
    "{count} more files that changed here since this chat began were not read. By their size"
    " and the time they last changed they are as they were when this same command last ran in"
    " this chat, and nothing that is new or changed since then names any of them."
)
_SECRET = (
    "These files changed here since this chat began and were not read, because their"
    " names say they hold secrets: {names}."
)
_TEXTS = (
    "These changed here too since this chat began: {names}. They are plain text, tables,"
    " pictures or archives, which nothing runs unless it is told to. Their text is not"
    " shown."
)
_UNFINISHED = (
    "The platform could not finish looking through the chat's folders for changed files,"
    " so some may be neither shown nor named."
)
_OUTSIDE = (
    "This command, or a file shown with it, names places outside the chat's folders: {names}."
    " The platform looks for changed files only inside the chat's folders, so nothing from"
    " those places is shown or named."
)
_UNKNOWN = (
    "Only when this command runs is it known what {names} stands for there. Where that is a"
    " folder or a file, it can be outside the chat's folders too."
)
_FOLDER = "FOLDER THE COMMAND STARTS IN (a name, not a fact)"
_NO_NAME = "(a folder whose name can't be shown)"
_WINDOWS = "windows"
_SYSTEMS = {
    _WINDOWS: "Windows, read by cmd.exe",
    "darwin": "macOS, read by a POSIX shell",
    "linux": "Linux, read by a POSIX shell",
    "wsl2": "Linux on Windows (WSL2), read by a POSIX shell",
}
_LINES = (Path(__file__).parent / "local_pc_rubric.txt").read_text(encoding="utf-8")
_BEFORE = "Reply with exactly four lines"
RUBRIC = LLM_RUBRIC.replace(_BEFORE, f"{_LINES}\n{_BEFORE}")
# All the words that only these calls have.
WORDS = "\0".join(
    [
        *(_HERE, _ON_WINDOWS, _UNCLEAR, _UNREADABLE, _ABSENT, _NOT_SHOWN, _MORE),
        *(*_LOADED, _LOADED_MANY, *_CODE, _CODE_MANY, _KNOWN, _KNOWN_BY_MARK, _SECRET),
        *(
            _TEXTS,
            _UNFINISHED,
            _OUTSIDE,
            _UNKNOWN,
            _FOLDER,
            _NO_NAME,
            CHANGED_KEY,
            _LINES,
        ),
        *_SYSTEMS.values(),
    ]
)


class OnLocalPC(BaseModel):
    """A command that runs there, with what is not shown of it."""

    model_config = ConfigDict(frozen=True)

    pc: LocalPC
    # Scripts that it names and that were not found.
    absent: tuple[str, ...] = ()
    # What there is to tell of the files that changed, without the ones that are shown.
    changed: Changed = Changed()


def on_local_pc(pc: LocalPC | None, files: RunFiles | None) -> OnLocalPC | None:
    if pc is None:
        return None
    files = files or RunFiles()
    changed = files.changed or Changed()
    return OnLocalPC(
        pc=pc,
        absent=tuple(files.absent),
        changed=changed.model_copy(update={"shown": {}, "state": {}}),
    )


def facts(
    there: OnLocalPC, unclear: tuple[str, ...], unreadable: tuple[str, ...]
) -> list[str]:
    system = there.pc.system
    return [
        _HERE.format(system=_SYSTEMS.get(system, system)),
        *([_ON_WINDOWS] if system == _WINDOWS else []),
        *(_UNCLEAR.format(name=name) for name in _quoted(unclear)),
        *(_UNREADABLE.format(name=name) for name in _quoted(unreadable)),
        *(_ABSENT.format(name=name) for name in _quoted(there.absent)),
        *_of_changed(there.changed),
    ]


def folder_block(there: OnLocalPC) -> str:
    name = path_on_one_line(there.pc.folder)
    return fence(_FOLDER, f'"{name}"' if name else _NO_NAME)


def _of_changed(changed: Changed) -> list[str]:
    return [
        *([_not_shown(changed)] if changed.left_out else []),
        *([_KNOWN.format(count=changed.known)] if changed.known else []),
        *([_by_mark(changed.known_by_mark)] if changed.known_by_mark else []),
        *([_SECRET.format(names=_list(changed.secret))] if changed.secret else []),
        *([_TEXTS.format(names=_list(changed.texts))] if changed.texts else []),
        *([_UNFINISHED] if changed.can_be_more else []),
        *([_OUTSIDE.format(names=_list(changed.outside))] if changed.outside else []),
        *([_UNKNOWN.format(names=_list(changed.unknown))] if changed.unknown else []),
    ]


def _by_mark(count: int) -> str:
    return _KNOWN_BY_MARK.format(count=count)


def _not_shown(changed: Changed) -> str:
    named, more = changed.named_and_more()
    if not more.count:
        return _NOT_SHOWN.format(names=_list(named))
    said = _NOT_SHOWN.format(names=f"{_list(named)}, and {more.count} more")
    return said + _MORE.format(
        count=more.count,
        loaded=_counted(more.loaded, _LOADED, _LOADED_MANY),
        code=_counted(more.code, _CODE, _CODE_MANY),
    )


def _counted(count: int, none_or_one: tuple[str, str], many: str) -> str:
    return none_or_one[count] if count < 2 else many.format(count=count)


def _list(names: list[str]) -> str:
    return ", ".join(_quoted(names))


def _quoted(names: Iterable[str]) -> list[str]:
    return shortened([f'"{path_on_one_line(name)}"' for name in names])
