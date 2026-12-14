"""Shared support for tests that run the real Claude Code CLI.

Which binary a test runs, the settings that make the CLI compact a
conversation quickly against ``fake_anthropic_test_support``'s fake API, and
the scan for what an OpenRouter endpoint refuses in a request the CLI sends.
"""

import json
import os
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

from claude_agent_sdk._internal.transport.subprocess_cli import SubprocessCLITransport

# Small enough that two ``BIG_TURN`` prompts push the CLI over its compaction
# trigger (``compacting_cli_env``).
CONTEXT_WINDOW_TOKENS = 50_000
BIG_TURN = "The quick brown fox jumps over the lazy dog near the riverbank. " * 1_800

# The beta OpenRouter refuses ("No endpoints available that support
# Anthropic's context management features"), in a request body or its
# ``anthropic-beta`` header: anthropics/claude-agent-sdk-python#789.
FORBIDDEN_CONTEXT_MANAGEMENT_BETA = "context-management-2025-06-27"


def bundled_cli_path() -> Path | None:
    """The CLI shipped in the installed ``claude-agent-sdk`` wheel, or None
    when the wheel has none (the Windows wheel, for one)."""
    # A __file__-based lookup that never touches self, as cli_warmup.py uses it.
    finder = cast(
        Callable[[object], str | None], SubprocessCLITransport._find_bundled_cli
    )
    bundled = finder(None)
    return Path(bundled) if bundled else None


def configured_cli_path() -> Path | None:
    """The CLI the copilot runs: ``CHAT_CLAUDE_AGENT_CLI_PATH`` or
    ``CLAUDE_AGENT_CLI_PATH`` when one is set (None when that file is
    missing), as ``ChatConfig.get_claude_agent_cli_path`` reads them, else the
    bundled one."""
    override = os.environ.get("CHAT_CLAUDE_AGENT_CLI_PATH") or os.environ.get(
        "CLAUDE_AGENT_CLI_PATH"
    )
    if override:
        candidate = Path(override)
        return candidate if candidate.is_file() else None
    return bundled_cli_path()


def compacting_cli_env(port: int, config_dir: Path) -> dict[str, str]:
    """The CLI's env for a fake API on *port*: a small context window, so it
    compacts after a couple of ``BIG_TURN`` prompts, and its own config dir."""
    return {
        "ANTHROPIC_BASE_URL": f"http://127.0.0.1:{port}",
        "ANTHROPIC_AUTH_TOKEN": "stub",
        "CLAUDE_CONFIG_DIR": str(config_dir),
        "CLAUDE_CODE_AUTO_COMPACT_WINDOW": str(CONTEXT_WINDOW_TOKENS),
        "CLAUDE_CODE_MAX_CONTEXT_TOKENS": str(CONTEXT_WINDOW_TOKENS),
        "CLAUDE_AUTOCOMPACT_PCT_OVERRIDE": "90",
        "DISABLE_TELEMETRY": "1",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    }


def scan_request_for_forbidden_patterns(
    body_text: str, headers: dict[str, str]
) -> list[str]:
    """What an OpenRouter endpoint refuses in one request, as findings; an
    empty list for a clean request."""
    findings: list[str] = []
    if _body_contains_tool_reference_block(body_text):
        findings.append(
            "`tool_reference` content block in request body — "
            "PR #12294 / CLI 2.1.69 regression"
        )
    if FORBIDDEN_CONTEXT_MANAGEMENT_BETA in body_text:
        findings.append(
            f"{FORBIDDEN_CONTEXT_MANAGEMENT_BETA!r} in request body — "
            "anthropics/claude-agent-sdk-python#789"
        )
    # Header names are case-insensitive; values are kept as sent.
    for header_name, header_value in headers.items():
        if (
            header_name.lower() == "anthropic-beta"
            and FORBIDDEN_CONTEXT_MANAGEMENT_BETA in header_value
        ):
            findings.append(
                f"{FORBIDDEN_CONTEXT_MANAGEMENT_BETA!r} in "
                "`anthropic-beta` header — issue #789"
            )
    return findings


def _body_contains_tool_reference_block(body_text: str) -> bool:
    """Whether the body holds a ``tool_reference`` content block anywhere.

    Walks the parsed JSON, so the compact and spaced forms both count; a body
    that is not JSON falls back to a whitespace-tolerant search.
    """
    try:
        payload = json.loads(body_text)
    except (ValueError, TypeError):
        return bool(re.search(r'"type"\s*:\s*"tool_reference"', body_text))
    return _has_tool_reference(payload)


def _has_tool_reference(node: Any) -> bool:
    if isinstance(node, dict):
        if node.get("type") == "tool_reference":
            return True
        return any(_has_tool_reference(value) for value in node.values())
    if isinstance(node, list):
        return any(_has_tool_reference(value) for value in node)
    return False
