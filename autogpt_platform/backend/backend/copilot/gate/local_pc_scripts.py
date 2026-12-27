"""The scripts that a command on the person's own computer runs, for the judges.

On macOS and Linux the app there gives a command to bash, so its scripts are found as they
are in the sandbox. On Windows it gives it to cmd.exe, which nothing here can follow. There
the judges are shown the scripts that the command names, whether it runs them or not, and
are told of each one that they are not shown.
"""

import posixpath
from typing import TYPE_CHECKING

from backend.copilot.context import get_workdir
from backend.util.sandbox_login import READ_CAP

from .executed_files import RunFiles
from .file_finder import RunTargets, Target
from .run_files import Read, read_run_files, read_targets
from .shell_commands import Shell
from .windows_commands import is_filled_in, runs_packages, scripts_named

if TYPE_CHECKING:
    from backend.copilot.tools.local_pc_shim import LocalPCShim

_WINDOWS = "windows"
# So many of the scripts that a Windows command names are looked for, and no more text of
# them is shown than this. The others count as unread.
_MOST_NAMED = 20
_NAMED_CHARS = 60_000


async def scripts_on_local_pc(command: str, pc: "LocalPCShim", read: Read) -> RunFiles:
    if pc.platform == _WINDOWS:
        return await _named_in(command, read)
    # Neither the person's home folder nor their PATH is known here.
    folder = frozenset({get_workdir(pc)})
    shell = Shell(folders=folder, new_home=True, on_path=())
    return await read_run_files(command, read, shell)


async def _named_in(command: str, read: Read) -> RunFiles:
    scripts = scripts_named(command)
    names = list(dict.fromkeys(name for script in scripts for name in script))
    asked = [name for name in names if not is_filled_in(name)][:_MOST_NAMED]
    packages = [Target(paths=["package.json"])] if runs_packages(command) else []
    named = RunTargets(
        targets=[Target(paths=[name]) for name in asked], packages=packages
    )
    files = await read_targets(command, named, _whole(read))
    unasked = [name for name in names if name not in asked]
    texts = _that_fit(files.texts) | dict.fromkeys(unasked)
    return RunFiles(
        texts=texts,
        further=files.further,
        absent=[script[-1] for script in scripts if not _is_among(texts, script)],
    )


def _whole(read: Read) -> Read:
    """``read``, with a file that is longer than is read as one that could not be."""

    async def all_of(path: str) -> bytes | None:
        raw = await read(path)
        if raw is not None and len(raw) > READ_CAP:
            raise ValueError("longer than is read")
        return raw

    return all_of


def _that_fit(texts: dict[str, str | None]) -> dict[str, str | None]:
    """In the order they are named. What does not fit is left without its text."""
    left = _NAMED_CHARS
    shown: dict[str, str | None] = {}
    for path, text in texts.items():
        fits = text is not None and len(text) <= left
        shown[path] = text if fits else None
        left -= len(text) if text is not None and fits else 0
    return shown


def _is_among(texts: dict[str, str | None], script: list[str]) -> bool:
    """One that could not be read is there by its last part."""
    unread = {name for name, text in texts.items() if text is None}
    return any(name in texts or posixpath.basename(name) in unread for name in script)
