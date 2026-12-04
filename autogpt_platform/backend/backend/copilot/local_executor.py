"""Shared Local PC executor helpers."""

import unicodedata
from html import escape


class LocalPCExecutorMarker:
    pass


# The two MCP tools that are screen control on a connected computer
# (``sdk/computer_use_tools.py``). Named here so the text the model is given
# about them needs nothing from the modules that run them.
LOCAL_PC_COMPUTER_TOOLS_TOOL = "local_pc_computer_tools"
LOCAL_PC_COMPUTER_TOOL = "local_pc_computer"


def build_local_pc_env_context(
    *, platform: str | None, arch: str | None, allowed_root: str | None
) -> str:
    """Build the trusted prompt block without trusting the computer's own text.

    Only what stays true for the whole chat goes here, because the first
    message keeps it. What the computer allows can change between two
    messages, so each turn is told that in its own ``<connected_computer>``
    block (``local_pc_access.py``).
    """
    safe_platform = _escape_context_value(platform or "unknown")
    safe_arch = _escape_context_value(arch or "unknown")
    safe_root = _escape_context_value(allowed_root or "unknown")
    return "\n".join(
        (
            "execution_environment: local_pc",
            f"platform: {safe_platform}",
            f"architecture: {safe_arch}",
            f"working_dir: {safe_root}",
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
