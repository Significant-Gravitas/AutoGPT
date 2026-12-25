"""Shared Local PC executor helpers."""

import unicodedata
from collections.abc import Sequence
from html import escape


class LocalPCExecutorMarker:
    pass


def build_local_pc_env_context(
    *,
    platform: str | None,
    arch: str | None,
    allowed_root: str | None,
    extra_roots: Sequence[str] = (),
) -> str:
    """Build the trusted prompt block without trusting shim-provided text."""
    safe_platform = _escape_context_value(platform or "unknown")
    safe_arch = _escape_context_value(arch or "unknown")
    safe_root = _escape_context_value(allowed_root or "unknown")
    return "\n".join(
        (
            "execution_environment: local_pc",
            f"platform: {safe_platform}",
            f"architecture: {safe_arch}",
            f"working_dir: {safe_root}",
            *(
                f"additional_folder: {_escape_context_value(root)}"
                for root in extra_roots
            ),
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
    current_extra_roots: Sequence[str],
    last_reported_roots: Sequence[str],
    *,
    force: bool = False,
) -> str:
    """The per-turn ``<folder_update>`` notice for a follow-up Local PC message.

    The ``<env_context>`` of the first user message names the folders the chat
    had then. Once they differ from what the model was last told, by that block
    or by a notice, a follow-up message carries the current list. *force* names
    it again on a query built anew. Empty for a chat that has only ever had its
    first folder. Query-only: re-derived every turn.
    """
    if set(last_reported_roots) == set(current_extra_roots) and not (
        force and current_extra_roots
    ):
        return ""
    lines = [
        "The folders you can reach on this machine changed since the first "
        "message. Use this list instead of the one in <env_context>:",
        *(
            f"additional_folder: {_escape_context_value(root)}"
            for root in current_extra_roots
        ),
    ]
    if not current_extra_roots:
        lines.append("(no additional folders)")
    return "<folder_update>\n" + "\n".join(lines) + "\n</folder_update>\n\n"
