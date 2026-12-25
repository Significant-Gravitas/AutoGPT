"""Shared Local PC executor helpers."""

import unicodedata
from collections.abc import Sequence
from html import escape


class LocalPCExecutorMarker:
    pass


_UNREACHABLE = "unreachable: "


def folders_to_name(reachable: Sequence[str], unreachable: Sequence[str]) -> list[str]:
    """A chat's folders after the first, as the model is told of them and as
    that is recorded: a root it can use, or one of the chat's that the computer
    can't open right now, marked so. The model then hears when that changes."""
    return [*reachable, *(f"{_UNREACHABLE}{root}" for root in unreachable)]


def named_unreachable(folders: Sequence[str]) -> set[str]:
    """The roots that *folders*, from ``folders_to_name``, marks unreachable."""
    return {
        folder.removeprefix(_UNREACHABLE)
        for folder in folders
        if folder.startswith(_UNREACHABLE)
    }


def _folder_line(folder: str) -> str:
    if folder.startswith(_UNREACHABLE):
        root = _escape_context_value(folder.removeprefix(_UNREACHABLE))
        return (
            f"unreachable_folder: {root} (still one of this chat's folders, but the "
            "computer can't open it right now)"
        )
    return f"additional_folder: {_escape_context_value(folder)}"


def build_local_pc_env_context(
    *,
    platform: str | None,
    arch: str | None,
    allowed_root: str | None,
    folders: Sequence[str] = (),
) -> str:
    """Build the trusted prompt block without trusting shim-provided text.
    *folders* are the chat's others, from ``folders_to_name``."""
    safe_platform = _escape_context_value(platform or "unknown")
    safe_arch = _escape_context_value(arch or "unknown")
    safe_root = _escape_context_value(allowed_root or "unknown")
    return "\n".join(
        (
            "execution_environment: local_pc",
            f"platform: {safe_platform}",
            f"architecture: {safe_arch}",
            f"working_dir: {safe_root}",
            *(_folder_line(folder) for folder in folders),
            "shell_scope: real user-level machine; not limited to working_dir",
        )
    )


def _escape_context_value(value: str) -> str:
    single_line = "".join(
        (
            " "
            if unicodedata.category(character).startswith("C")
            or character in {"\u2028", "\u2029"}
            else character
        )
        for character in value
    )
    return escape(single_line, quote=True)


def build_folder_update_notice(
    current: Sequence[str],
    last_named: Sequence[str],
    *,
    force: bool = False,
) -> str:
    """The per-turn ``<folder_update>`` notice for a follow-up Local PC message.

    The ``<env_context>`` of the first user message names the folders the chat
    had then. Once they differ from what the model was last told, by that block
    or by a notice, a follow-up message carries the current list. Both lists are
    from ``folders_to_name``, so a folder that can't be reached for a while is
    told as that, and not as removed. *force* names the list again on a query
    built anew. Empty for a chat that has only ever had its first folder.
    Query-only: re-derived every turn.
    """
    if set(last_named) == set(current) and not (force and current):
        return ""
    lines = [
        "The folders you can reach on this machine changed since the first "
        "message. Use this list instead of the one in <env_context>:",
        *(_folder_line(folder) for folder in current),
    ]
    if not current:
        lines.append("(no additional folders)")
    return "<folder_update>\n" + "\n".join(lines) + "\n</folder_update>\n\n"
