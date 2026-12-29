"""LocalPCShim-side file operations.

When the active executor is a :class:`LocalPCShim`, the platform's file
tools delegate here instead of running POSIX shell commands. Each helper
maps directly onto a wire-level FILE_* message (defined in
``autogpt-local-executor/docs/PROTOCOL.md``) and trusts the shim to enforce
the real path jail (``autogpt-local-executor/docs/CROSS_PLATFORM.md``
"Path Jail Strategy"). Platform-side validation in :func:`resolve_executor_path`
is a best-effort lexical check, not a security boundary.
"""

from __future__ import annotations

from typing import Any

from typing_extensions import TypeIs

from backend.copilot.context import is_local_pc_executor, resolve_executor_path
from backend.copilot.tools.local_pc_shim import LocalPCShim


async def read_file_via_shim(
    sandbox: LocalPCShim,
    file_path: str,
    max_bytes: int,
) -> bytes:
    """FILE_READ through a size limit: at most ``max_bytes + 1`` bytes, as
    ``read_sandbox_file`` reads E2B, so a longer result means the file is over
    *max_bytes*.

    Raises :class:`OSError` on shim ERROR (e.g. PATH_OUTSIDE_ALLOWED_ROOT,
    PATH_NOT_FOUND, FILE_TOO_LARGE).
    """
    remote = resolve_executor_path(file_path, sandbox)
    return await sandbox.files.read_capped(remote, max_bytes)


async def run_argv_via_shim(
    sandbox: LocalPCShim,
    argv: list[str],
    *,
    cwd: str,
    timeout: int,
) -> Any:
    """EXECUTE_COMMAND with *argv* and no shell, its output limited while it
    is read: the companion keeps a bounded prefix of both streams (and says
    ``output_truncated``), and the relay refuses a reply over its envelope
    limit."""
    return await sandbox.commands.run(argv=argv, cwd=cwd, timeout=timeout)


async def write_file_via_shim(
    sandbox: LocalPCShim,
    file_path: str,
    content: str | bytes,
) -> None:
    """FILE_WRITE — no `/tmp` base64 trick; the shim runs file and command
    ops as the same OS user, so the E2B sticky-bit workaround in
    :func:`_sandbox_write` doesn't apply."""
    remote = resolve_executor_path(file_path, sandbox)
    await sandbox.files.write(remote, content)


async def stat_via_shim(
    sandbox: LocalPCShim,
    file_path: str,
    *,
    follow_symlinks: bool = True,
) -> dict:
    """FILE_STAT — portable replacement for `readlink -f`, `stat`, `test -e`."""
    remote = resolve_executor_path(file_path, sandbox)
    return await sandbox.files.stat(remote, follow_symlinks=follow_symlinks)


async def list_via_shim(
    sandbox: LocalPCShim,
    path: str,
    *,
    glob: str | None = None,
    recursive: bool = False,
    include_hidden: bool = False,
    max_entries: int = 1000,
) -> dict:
    """FILE_LIST — portable replacement for shell `ls` / `find`."""
    remote = resolve_executor_path(path, sandbox)
    return await sandbox.files.list(
        remote,
        glob=glob,
        recursive=recursive,
        include_hidden=include_hidden,
        max_entries=max_entries,
    )


async def delete_via_shim(
    sandbox: LocalPCShim,
    path: str,
    *,
    recursive: bool = False,
    missing_ok: bool = False,
) -> None:
    """FILE_DELETE — portable replacement for shell `rm` / `del`."""
    remote = resolve_executor_path(path, sandbox)
    await sandbox.files.delete(remote, recursive=recursive, missing_ok=missing_ok)


async def move_via_shim(
    sandbox: LocalPCShim,
    src: str,
    dst: str,
    *,
    overwrite: bool = False,
) -> None:
    """FILE_MOVE — portable replacement for shell `mv` / `move`."""
    remote_src = resolve_executor_path(src, sandbox)
    remote_dst = resolve_executor_path(dst, sandbox)
    await sandbox.files.move(remote_src, remote_dst, overwrite=overwrite)


def is_local_pc(sandbox: object | None) -> TypeIs[LocalPCShim]:
    """Narrow an executor to the Local PC adapter.

    Use this at the top of e2b_file_tools handlers to branch on executor
    kind before falling into E2B-specific shell quirks.
    """
    return is_local_pc_executor(sandbox)


def describe_workspace(sandbox: object | None) -> str:
    """Render a human-readable workspace description for MCP tool prompts.

    E2B: "cloud sandbox (/home/user or /tmp)".
    LocalPCShim: the shim's allowed_root, with the OS surfaced so the LLM
    knows it's writing to a real machine.

    Used by tool description renderers to avoid hard-coding `/home/user`
    in prompts that may target a shim with allowed_root=`C:\\workspace`.
    """
    if is_local_pc(sandbox):
        platform_display = {
            "darwin": "macOS",
            "linux": "Linux",
            "windows": "Windows",
            "wsl2": "Windows (WSL2)",
        }.get(sandbox.platform, sandbox.platform or "local machine")
        root = sandbox.allowed_root or "<unconfigured workspace>"
        extra = [
            f.allowed_root for f in sandbox.folder_shims.values() if f.allowed_root
        ]
        if extra:
            roots = ", ".join([root, *extra])
            return f"local workspace on {platform_display} (folders: {roots})"
        return f"local workspace on {platform_display} ({root})"
    return "cloud sandbox (/home/user or /tmp)"
