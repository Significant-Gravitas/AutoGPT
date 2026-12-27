"""What the models are shown that say in plain words what a call's code does
(``plain_words``): the code, the files that it runs or may load, and where it runs, each in
a block of its own. Nothing of the chat, so that only the code itself can try to steer them.

A folder or a file can have any name, by whoever made it, so a name stands between
quotation marks that it cannot end.
"""

import json
import re
from typing import Any

from backend.copilot.local_pc_name import one_line, path_on_one_line
from backend.copilot.sharing.redaction import _redact_secret_keys

from .changed import Changed
from .classifier import fence
from .executed_files import RunFiles
from .file_finder import shortened
from .local_pc import LocalPC
from .policy import is_computer_use, is_shell
from .subject import Subject

_CLOUD = (
    "A cloud computer that this chat uses. The person's own computer and files are not on"
    " it; the files there are working copies."
)
_THEIR_OWN = (
    "The person's own computer ({system}). The code starts in a folder of theirs, named in"
    " a block of its own. It runs as the person and can reach everything they can. Nothing"
    " keeps an older version of a file it deletes or replaces."
)
_THEIR_APPS = (
    "The person's own computer, whose apps this script works as they would: it can see the"
    " screen, click, type and start programs, wherever they are signed in. Nothing keeps"
    " an older version of a file it deletes or replaces."
)
_A_TOOL = (
    "The tool “{name}”. It acts on the platform or in the person's connected accounts, as"
    " that tool does."
)
_SYSTEMS = {"windows": "Windows", "darwin": "macOS", "linux": "Linux", "wsl2": "Linux"}
_WHERE = "WHERE IT RUNS"
_FOLDER = "FOLDER IT STARTS IN (only a name)"
_NO_NAME = "(a folder whose name can't be shown)"
_SETTINGS = "OTHER SETTINGS OF THE CALL"
_RUNS = "FILE IT RUNS"
_UNSEEN = "WHAT ELSE IT RUNS, NOT SHOWN"
_CHANGED = "FILE CHANGED SINCE THE CHAT BEGAN, WHICH IT MAY LOAD"
_CHANGED_UNSEEN = "CHANGED SINCE THE CHAT BEGAN, NOT SHOWN"
_MORE = (
    "and {count} more: {loaded} of them files a tool loads by itself, {code} of the others"
    " code"
)
_AS_BEFORE = "{count} more are as they were when this same code last ran, and nothing new names them"
_SECRET = "not read, because the name says it holds secrets: {name}"
_TEXT = "a text, a table, a picture or an archive: {name}"
_UNFINISHED = "and maybe others: the platform could not finish looking for them"
_OUTSIDE = "PLACES NAMED HERE OUTSIDE THE CHAT'S FOLDERS, NOT LOOKED AT"
_UNKNOWN = "known only once it runs, and maybe no place at all: {name}"
# All of the words that they are told besides the call and their instructions.
WORDS = "\0".join(
    [
        *(_CLOUD, _THEIR_OWN, _THEIR_APPS, _A_TOOL, *_SYSTEMS.values()),
        *(_WHERE, _FOLDER, _NO_NAME, _SETTINGS, _RUNS, _UNSEEN, _CHANGED),
        *(_CHANGED_UNSEEN, _MORE, _AS_BEFORE, _SECRET, _TEXT, _UNFINISHED),
        *(_OUTSIDE, _UNKNOWN),
    ]
)


def of_the_call(
    code: dict[str, str],
    others: dict[str, Any],
    subject: Subject | None,
    pc: LocalPC | None,
    files: RunFiles,
) -> str:
    """``others``: the arguments that are no code. ``pc``: the person's own computer, for a
    command there."""
    blocks = [fence(_WHERE, _where_it_runs(subject, pc))]
    if pc is not None:
        blocks.append(fence(_FOLDER, _folder(pc)))
    blocks += [
        fence("CODE" if len(code) == 1 else f"CODE: {name}", text)
        for name, text in code.items()
    ]
    if others:
        hidden = _redact_secret_keys(others)
        settings = json.dumps(hidden, indent=1, default=str, ensure_ascii=False)
        blocks.append(fence(_SETTINGS, settings))
    blocks += [
        fence(f"{_RUNS}: {_quoted(path)}", text)
        for path, text in files.shown.items()
        if text is not None
    ]
    if unseen := [*files.unreadable, *files.unclear, *files.absent]:
        blocks.append(fence(_UNSEEN, "\n".join(map(_quoted, unseen))))
    return _utf8("\n\n".join(blocks))


def of_what_changed(changed: Changed) -> str:
    """The files on the person's own computer that changed since the chat began, and the
    places there where nobody looked for any."""
    blocks = [
        fence(f"{_CHANGED}: {_quoted(path)}", text)
        for path, text in changed.shown.items()
    ]
    if unseen := _changed_and_unseen(changed):
        blocks.append(fence(_CHANGED_UNSEEN, "\n".join(unseen)))
    unknown = [_UNKNOWN.format(name=_quoted(place)) for place in changed.unknown]
    if places := [*map(_quoted, changed.outside), *unknown]:
        blocks.append(fence(_OUTSIDE, "\n".join(shortened(places))))
    return _utf8("\n\n".join(blocks))


def _changed_and_unseen(changed: Changed) -> list[str]:
    named, more = changed.named_and_more()
    as_before = changed.known + changed.known_by_mark
    return [
        *map(_quoted, named),
        *([_MORE.format(**more.model_dump())] if more.count else []),
        *([_AS_BEFORE.format(count=as_before)] if as_before else []),
        *(_SECRET.format(name=_quoted(name)) for name in changed.secret),
        *shortened([_TEXT.format(name=_quoted(name)) for name in changed.texts]),
        *([_UNFINISHED] if changed.can_be_more else []),
    ]


def _where_it_runs(subject: Subject | None, pc: LocalPC | None) -> str:
    if pc is not None:
        return _THEIR_OWN.format(system=_SYSTEMS.get(pc.system, pc.system))
    if subject is None or is_shell(subject.key):
        return _CLOUD
    if is_computer_use(subject.key):
        return _THEIR_APPS
    return _A_TOOL.format(name=one_line(subject.name))


def _folder(pc: LocalPC) -> str:
    """Its last part: anyone can have named it."""
    name = one_line(re.split(r"[/\\]", pc.folder.rstrip("/\\"))[-1])
    return f'"{name}"' if name else _NO_NAME


def _quoted(name: str) -> str:
    return f'"{path_on_one_line(name)}"'


def _utf8(text: str) -> str:
    return text.encode("utf-8", "backslashreplace").decode("utf-8")
