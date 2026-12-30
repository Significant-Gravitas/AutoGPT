"""The files that the judges are shown of a command on the person's own computer.

They are read as the assistant's file tools read there: through the app on that computer,
and only in the folders that the person picked for the chat.
"""

import asyncio
import contextlib
from collections.abc import Awaitable, Callable
from functools import partial
from typing import TYPE_CHECKING, Any

from backend.copilot.context import (
    get_current_sandbox,
    is_local_pc_executor,
    resolve_executor_path,
)
from backend.copilot.local_executor import when_it_has_room
from backend.copilot.model import ChatSession
from backend.util.sandbox_login import READ_CAP

from .changed_files import changed_files
from .executed_files import RunFiles
from .file_kinds import ends_as_code
from .installed_programs import is_installed
from .local_pc_scripts import scripts_on_local_pc
from .run_files import Read
from .settings_files import for_a_model

if TYPE_CHECKING:
    from backend.copilot.tools.local_pc_shim import LocalPCShim

# The app refuses a chat's fifth request at a time, and a call of the assistant's own may
# need one of the four.
_AT_ONCE = 3


async def scripts_there(command: str, pc: "LocalPCShim") -> RunFiles:
    """The scripts that ``command`` runs there, and those that they run."""
    files = await scripts_on_local_pc(command, pc, _reader(pc))
    # Off the event loop, as there can be many of them, and long ones.
    return await asyncio.to_thread(_as_shown, files)


def _as_shown(files: RunFiles) -> RunFiles:
    """As a model may be shown them, and whole for what is told of them besides."""
    shown = {
        path: text if text is None else for_a_model(path, text.encode(), runs=True)
        for path, text in files.shown.items()
    }
    further = {path: shown[path] for path in files.further if shown[path] is not None}
    # One that no model is shown counts as unread, whatever runs it.
    texts = {path: text for path, text in shown.items() if path not in further}
    whole = {path: text for path, text in files.shown.items() if text}
    return files.model_copy(update={"texts": texts, "further": further, "whole": whole})


async def with_changed_files(
    args: dict[str, Any],
    session: ChatSession,
    files_of: Callable[[], Awaitable[RunFiles | None]] | None,
) -> RunFiles | None:
    """The files that a call runs. For a command there, also those that changed there in
    the chat, which take a while to read: only who is shown them asks for these."""
    files = await files_of() if files_of is not None else None
    pc, command = get_current_sandbox(), args.get("command")
    if files is None or not is_local_pc_executor(pc) or not isinstance(command, str):
        return files
    changed = await changed_files(command, session, pc, _reader(pc), files)
    return files.model_copy(update={"changed": changed, "whole": {}})


def _reader(pc: "LocalPCShim") -> Read:
    turns = asyncio.Semaphore(_AT_ONCE)

    async def read(path: str) -> bytes | None:
        try:
            inside = resolve_executor_path(path, pc)
        except ValueError:  # It is outside the chat's folders, and so counts as unread.
            if is_installed(path) and not ends_as_code(path):
                # But for a program, which is no script and which its name tells of.
                return None
            raise
        async with turns:
            with contextlib.suppress(FileNotFoundError):
                return await when_it_has_room(
                    partial(pc.files.read_capped, inside, READ_CAP)
                )
        return None

    return read
