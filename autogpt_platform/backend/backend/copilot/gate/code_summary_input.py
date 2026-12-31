"""What the models are shown that say in plain words what a call's code does
(``code_summary``): the code, the files that it runs, and where it runs, each in a block
of its own. Nothing of the chat, so that only the code itself can try to steer them.

Anyone can have named a file, so a name stands between quotation marks that it cannot end.
"""

import json
from typing import Any

from backend.copilot.local_pc_name import one_line, path_on_one_line

from .classifier import fence
from .executed_files import RunFiles
from .policy import Effect
from .subject import Subject

# What lasts there is in ``workspace_volume_mounts``.
_CLOUD = (
    "A cloud computer that this chat uses, not the person's own computer. Commands start in"
    " /home/user. Two folders on it are kept and hold the person's own saved files:"
    " ~/workspace (/home/user/workspace) and ~/shared (/home/user/shared). Every other file"
    " on it is a working copy."
)
_A_TOOL = (
    "The tool “{name}”. It acts on the platform or in the person's connected accounts, as"
    " that tool does."
)
_WHERE = "WHERE IT RUNS"
_SETTINGS = "OTHER SETTINGS OF THE CALL"
_RUNS = "FILE IT RUNS"
_UNSEEN = "WHAT ELSE IT RUNS, NOT SHOWN"
# All of the words that they are told besides the call and their instructions.
WORDS = "\0".join([_CLOUD, _A_TOOL, _WHERE, _SETTINGS, _RUNS, _UNSEEN])


def of_the_call(
    code: list[tuple[str, str]],
    others: dict[str, Any],
    subject: Subject | None,
    files: RunFiles,
) -> str:
    """``others``: the arguments that are no code. Neither they nor ``code`` have what stands
    under a secret's name."""
    blocks = [
        fence(_WHERE, _where_it_runs(subject)),
        *(
            fence("CODE" if len(code) == 1 else f"CODE: {one_line(name)}", text)
            for name, text in code
        ),
    ]
    if others:
        settings = json.dumps(others, indent=1, default=str, ensure_ascii=False)
        blocks.append(fence(_SETTINGS, settings))
    blocks += [
        fence(f"{_RUNS}: {_quoted(path)}", text)
        for path, text in files.shown.items()
        if text is not None
    ]
    if unseen := [*files.unreadable, *files.unclear]:
        blocks.append(fence(_UNSEEN, "\n".join(map(_quoted, unseen))))
    return "\n\n".join(blocks).encode("utf-8", "backslashreplace").decode("utf-8")


def _where_it_runs(subject: Subject | None) -> str:
    if subject is None or subject.effect is Effect.SHELL:
        return _CLOUD
    return _A_TOOL.format(name=one_line(subject.name))


def _quoted(name: str) -> str:
    return f'"{path_on_one_line(name)}"'
