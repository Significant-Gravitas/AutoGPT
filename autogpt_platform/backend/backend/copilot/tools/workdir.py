"""Writing files into the turn's working directory.

The model's shell and file tools run on an E2B sandbox in production, on the
user's own machine in a Local PC chat (inside the folder the chat is bound
to), and in a bubblewrap-isolated ``/tmp/copilot-<session>`` directory
locally. Every branch lives here so every tool that puts a file where the
model can reach it —
``read_workspace_file``'s ``save_to_path``, ``read_skill``'s package
materialisation — resolves and validates the destination the same way.
"""

import functools
import logging
import os
import shlex
from typing import TYPE_CHECKING

from backend.copilot.context import (
    MAX_LOCAL_PATH_LENGTH,
    get_current_sandbox,
    get_workdir,
    is_local_pc_executor,
    resolve_executor_path,
)
from backend.copilot.host_fs import open_no_follow, unlink_no_follow
from backend.copilot.tools.sandbox import make_session_path
from backend.util.sandbox_login import run_internal
from backend.util.sandbox_output import read_sandbox_file
from backend.util.settings import Config

from .models import ErrorResponse

if TYPE_CHECKING:
    from .local_pc_shim import LocalPCShim

logger = logging.getLogger(__name__)


def workdir_root(session_id: str) -> str:
    """Directory the model's shell starts in for this turn."""
    sandbox = get_current_sandbox()
    if sandbox is not None:
        return get_workdir(sandbox)
    return make_session_path(session_id)


async def save_to_workdir(
    path: str, content: bytes, session_id: str
) -> str | ErrorResponse:
    """Write *content* to *path* on E2B sandbox or local ephemeral directory.

    Returns the resolved path on success, or an ``ErrorResponse`` on failure.
    """

    sandbox = get_current_sandbox()
    if sandbox is not None:
        remote = resolve_sandbox_path_or_error(path, session_id, "save_to_path")
        if isinstance(remote, ErrorResponse):
            return remote
        try:
            await sandbox.files.write(remote, content)
        except Exception as exc:
            return ErrorResponse(
                message=f"Failed to write to sandbox: {path} ({exc})",
                session_id=session_id,
            )
        return remote

    validated = validate_ephemeral_path(
        path, param_name="save_to_path", session_id=session_id
    )
    if isinstance(validated, ErrorResponse):
        return validated
    try:
        with open(
            validated, "wb", opener=functools.partial(open_no_follow, make_parents=True)
        ) as f:
            f.write(content)
    except Exception as exc:
        return ErrorResponse(
            message=f"Failed to write to local path: {path} ({exc})",
            session_id=session_id,
        )
    return validated


async def read_workdir_bytes(path: str, session_id: str) -> bytes | None:
    """Read *path* back out of the working directory, or ``None`` when it is
    absent, unreadable or over the workspace file limit — callers use this for
    bookkeeping files whose absence is the ordinary first-run case."""
    max_size = Config().max_file_size_mb * 1024 * 1024
    sandbox = get_current_sandbox()
    try:
        if sandbox is not None:
            remote = resolve_sandbox_path_or_error(path, session_id, "path")
            if isinstance(remote, ErrorResponse):
                return None
            data = (
                await sandbox.files.read_capped(remote, max_size)
                if is_local_pc_executor(sandbox)
                else await read_sandbox_file(sandbox, remote, max_size)
            )
        else:
            validated = validate_ephemeral_path(
                path, param_name="path", session_id=session_id
            )
            if isinstance(validated, ErrorResponse):
                return None
            with open(validated, "rb", opener=open_no_follow) as f:
                data = f.read(max_size + 1)
    except Exception:
        return None
    return data if len(data) <= max_size else None


async def remove_from_workdir(paths: list[str], session_id: str) -> list[str]:
    """Best-effort delete, returning the paths that are still there.

    A file left behind is one the model can still read or run after it has
    left the package, so the caller needs to know which ones to try again
    rather than record as gone.  The sandbox runs one command for the batch,
    so a failure there is reported against all of them.
    """
    if not paths:
        return []
    sandbox = get_current_sandbox()
    if is_local_pc_executor(sandbox):
        return await _remove_on_local_pc(sandbox, paths, session_id)
    try:
        if sandbox is not None:
            quoted = " ".join(shlex.quote(p) for p in paths)
            await run_internal(sandbox, f"rm -f {quoted}")
            return []
    except Exception:
        logger.warning(
            "[workdir] failed to remove %d stale file(s) in session %s",
            len(paths),
            session_id,
            exc_info=True,
        )
        return list(paths)
    failed: list[str] = []
    for path in paths:
        try:
            unlink_no_follow(_ephemeral_parent_or_raise(path, session_id))
        except FileNotFoundError:
            pass
        except Exception:
            logger.warning(
                "[workdir] failed to remove %s in session %s",
                path,
                session_id,
                exc_info=True,
            )
            failed.append(path)
    return failed


async def _remove_on_local_pc(
    sandbox: "LocalPCShim", paths: list[str], session_id: str
) -> list[str]:
    """Delete through the companion's file op, one path at a time, so a path
    it refuses is reported on its own."""
    failed: list[str] = []
    for path in paths:
        try:
            await sandbox.files.delete(path, missing_ok=True)
        except Exception:
            logger.warning(
                "[workdir] failed to remove %s on the Local PC in session %s",
                path,
                session_id,
                exc_info=True,
            )
            failed.append(path)
    return failed


async def set_executable(
    paths: list[str], executable: bool, session_id: str
) -> list[str]:
    """Best-effort ``chmod +x`` / ``-x``, returning the paths it could not set.

    Rewriting a file does not change an existing mode, so clearing the bit
    needs its own call.  A package whose scripts are not executable is still
    usable through ``python script.py``, so this never raises — but the caller
    must not record a mode that was not applied, or the retry never comes.
    The sandbox runs one command for the batch, so a failure there is reported
    against all of them.
    """
    if not paths:
        return []
    sandbox = get_current_sandbox()
    if is_local_pc_executor(sandbox):
        # The companion has no mode op, and a shell there is the user's own:
        # report every path unset rather than run chmod on their machine.
        return list(paths)
    try:
        if sandbox is not None:
            quoted = " ".join(shlex.quote(p) for p in paths)
            await run_internal(sandbox, f"chmod {'+' if executable else '-'}x {quoted}")
            return []
    except Exception:
        logger.warning(
            "[workdir] failed to set executable=%s on %d file(s) in session %s",
            executable,
            len(paths),
            session_id,
            exc_info=True,
        )
        return list(paths)
    if os.name == "nt":
        logger.warning(
            "[workdir] POSIX executable modes are unavailable on Windows; "
            "left %d file(s) as they are in session %s",
            len(paths),
            session_id,
        )
        return list(paths)
    failed: list[str] = []
    for path in paths:
        try:
            validated = validate_ephemeral_path(
                path, param_name="path", session_id=session_id
            )
            if isinstance(validated, ErrorResponse):
                raise PermissionError(validated.message)
            fd = open_no_follow(validated, os.O_RDONLY)
            try:
                mode = os.fstat(fd).st_mode
                os.fchmod(fd, mode | 0o111 if executable else mode & ~0o111)
            finally:
                os.close(fd)
        except Exception:
            logger.warning(
                "[workdir] failed to set executable=%s on %s in session %s",
                executable,
                path,
                session_id,
                exc_info=True,
            )
            failed.append(path)
    return failed


def resolve_sandbox_path_or_error(
    path: str, session_id: str | None, param_name: str
) -> str | ErrorResponse:
    """Normalize *path* to an absolute path on the turn's executor: under
    ``/home/user`` on E2B, under the bound folder on a Local PC.

    Delegates to :func:`~backend.copilot.context.resolve_executor_path` and
    wraps any ``ValueError`` into an :class:`ErrorResponse`.
    """
    sandbox = get_current_sandbox()
    try:
        return resolve_executor_path(path, sandbox)
    except ValueError:
        return ErrorResponse(
            message=f"{param_name} must be within {get_workdir(sandbox)}",
            session_id=session_id,
        )


def validate_ephemeral_path(
    path: str, *, param_name: str, session_id: str
) -> ErrorResponse | str:
    """Validate that *path* is inside the session's ephemeral directory.

    Uses the session-specific directory (``make_session_path(session_id)``)
    rather than the bare prefix, so ``/tmp/copilot-evil/...`` is rejected.

    Returns the resolved real path on success, or an ``ErrorResponse`` when the
    path escapes the session directory.  Act on the result through ``host_fs``.
    """
    if len(path) > MAX_LOCAL_PATH_LENGTH:
        return ErrorResponse(
            message=f"{param_name} is longer than {MAX_LOCAL_PATH_LENGTH} characters",
            session_id=session_id,
        )
    real = os.path.realpath(path)
    if not _inside_session_dir(real, session_id):
        return ErrorResponse(
            message=_outside_message(param_name, session_id), session_id=session_id
        )
    return real


def _ephemeral_parent_or_raise(path: str, session_id: str) -> str:
    """*path* with only its parent resolved, so a link it names is what goes."""
    if len(path) > MAX_LOCAL_PATH_LENGTH:
        raise PermissionError(f"path is longer than {MAX_LOCAL_PATH_LENGTH} characters")
    parent = os.path.realpath(os.path.dirname(path))
    name = os.path.basename(path)
    if name in ("", ".", "..") or not _inside_session_dir(
        parent, session_id, or_equal=True
    ):
        raise PermissionError(_outside_message("path", session_id))
    return os.path.join(parent, name)


def _inside_session_dir(real: str, session_id: str, *, or_equal: bool = False) -> bool:
    session_dir = os.path.realpath(make_session_path(session_id))
    return real.startswith(session_dir + os.sep) or (or_equal and real == session_dir)


def _outside_message(param_name: str, session_id: str) -> str:
    return (
        f"{param_name} must be within the ephemeral working "
        f"directory ({make_session_path(session_id)})"
    )
