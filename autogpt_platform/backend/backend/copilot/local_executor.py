"""Shared Local PC executor helpers."""

import re
import unicodedata
from collections.abc import Sequence
from html import escape, unescape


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


_ENV_CONTEXT_RE = re.compile(r"<env_context>(.*?)</env_context>", re.DOTALL)
_ADDITIONAL_FOLDER_RE = re.compile(r"^additional_folder: (.*)$", re.MULTILINE)


def build_folder_update_notice(
    first_user_message: str | None,
    current_extra_roots: Sequence[str],
) -> str:
    """The per-turn ``<folder_update>`` notice for a follow-up Local PC message.

    The ``<env_context>`` of the first user message names the folders granted
    when the conversation started. Folders added or removed since then are not
    in it, so the model is told the current list with each follow-up message.
    Empty when the list is unchanged, or when the first message carries no
    ``<env_context>`` to compare against. Query-only: re-derived every turn.
    """
    match = _ENV_CONTEXT_RE.search(first_user_message or "")
    if match is None:
        return ""
    baseline = [
        unescape(root) for root in _ADDITIONAL_FOLDER_RE.findall(match.group(1))
    ]
    if set(baseline) == set(current_extra_roots):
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
