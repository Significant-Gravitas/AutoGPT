"""The real CLI hands the model every part of the post-compaction re-send whole.

Drives the Claude Code CLI against a stub Anthropic API, makes it compact,
and checks the request that follows: the ``SessionStart`` hooks wired by
``create_security_hooks`` re-send a context well over the CLI's 10,000-
character hook-output cap, and the model must get all of it, in order, with
no ``<persisted-output>`` preview in its place.  A CLI bump that changes the
cap, shares it between callbacks or reorders them fails here.

Uses the CLI ``CHAT_CLAUDE_AGENT_CLI_PATH`` / ``CLAUDE_AGENT_CLI_PATH`` names,
else the one bundled with ``claude-agent-sdk``; skips only when neither is set
and none is bundled.
"""

import asyncio
import json
import os
from collections.abc import Awaitable, Callable
from pathlib import Path

import pytest
from claude_agent_sdk import ClaudeAgentOptions, ClaudeSDKClient
from pydantic import BaseModel

from backend.copilot.context_blocks import ContextBlock, render_context_blocks

from . import after_compaction_handout
from .after_compaction import fit_after_compaction, utf16_len
from .compaction import CompactionTracker
from .fake_anthropic_test_support import (
    CapturedRequest,
    is_summary_request,
    start_fake_anthropic_api,
)
from .real_cli_test_support import BIG_TURN, compacting_cli_env, configured_cli_path
from .security_hooks import create_security_hooks

_CLI_HOOK_CAP = 10_000
_LEAD = "The conversation was just compacted; here are its first blocks again:\n\n"
_REMINDER = "SessionStart hook additional context: "


def _block(tag: str, lines: int, line: str) -> ContextBlock:
    return ContextBlock(
        tag=tag,
        head=f"Header line for {tag}.",
        items=tuple(f"- {line} {i}" for i in range(lines)),
    )


def _first_turn_blocks() -> list[ContextBlock]:
    return [
        _block("available_skills", 260, "name: skill — does a thing — triggers: x"),
        _block("expert_workflows", 150, "Workflow (library_agent_id: abc) : desc"),
        _block("team_context", 160, "Expert — role (expert id: e1); workflows"),
        ContextBlock(tag="session_context", head="session_id: s1"),
        ContextBlock(tag="env_context", head="working_dir: /tmp/copilot-s1"),
        _block("user_context", 40, "Business detail line for the user"),
    ]


@pytest.mark.asyncio
async def test_over_cap_context_reaches_the_model_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cli = configured_cli_path()
    if cli is None:
        pytest.skip("No Claude Code CLI binary bundled or configured")
    # A run inside Claude Code inherits its CLAUDE_* flags.
    for key in [k for k in os.environ if k.startswith("CLAUDE")]:
        monkeypatch.delenv(key)
    # The order checked below is the handout's, not the 2-second fallback's,
    # which a stalled runner could outlast.
    monkeypatch.setattr(after_compaction_handout, "_ORDER_WAIT_S", 60.0)
    blocks = _first_turn_blocks()
    assert utf16_len(_LEAD + render_context_blocks(blocks)) > 2 * _CLI_HOOK_CAP
    fitted = fit_after_compaction(_LEAD, blocks)
    assert len(fitted.parts) > 1

    async def _context() -> list[str]:
        return fitted.parts

    requests = await asyncio.wait_for(
        _requests_around_a_compaction(cli, tmp_path, _context), timeout=180
    )

    after = [r for r in requests if _REMINDER in json.dumps(r)]
    assert after, "no request after the compaction carried the SessionStart context"
    (reminder,) = [t for t in _texts(after[0]) if _REMINDER in t]
    assert "<persisted-output>" not in reminder
    assert _REMINDER + "\n".join(fitted.parts) in reminder


@pytest.mark.asyncio
async def test_each_compaction_counts_once_for_the_tracker_and_the_resend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """The PreCompact hook (what ``CompactionTracker`` counts) and the
    SessionStart re-send each fire once per compaction the CLI runs, so
    every compaction the turn records gets its context back."""
    cli = configured_cli_path()
    if cli is None:
        pytest.skip("No Claude Code CLI binary bundled or configured")
    for key in [k for k in os.environ if k.startswith("CLAUDE")]:
        monkeypatch.delenv(key)
    tracker = CompactionTracker()
    rebuilds: list[int] = []

    async def _context() -> list[str]:
        rebuilds.append(len(rebuilds))
        return [_LEAD + _block("user_context", 4, "Business detail").text]

    requests = await asyncio.wait_for(
        _requests_around_a_compaction(
            cli, tmp_path, _context, on_compact=tracker.on_compact, turns=5
        ),
        timeout=180,
    )

    summaries = sum(1 for r in requests if is_summary_request(r))
    assert summaries >= 2
    assert tracker.attempt_count == len(rebuilds) == summaries


async def _requests_around_a_compaction(
    cli: Path,
    tmp_path: Path,
    context_after_compaction: Callable[[], Awaitable[list[str]]],
    *,
    on_compact: Callable[[str], None] | None = None,
    turns: int = 3,
) -> list[dict]:
    captured: list[CapturedRequest] = []
    runner, port = await start_fake_anthropic_api(captured)
    try:
        await _drive_cli(
            cli,
            tmp_path,
            port,
            context_after_compaction,
            on_compact=on_compact,
            turns=turns,
        )
    finally:
        await runner.cleanup()
    return [request.payload() for request in captured]


async def _drive_cli(
    cli: Path,
    tmp_path: Path,
    port: int,
    context_after_compaction: Callable[[], Awaitable[list[str]]],
    *,
    on_compact: Callable[[str], None] | None,
    turns: int,
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    env = compacting_cli_env(port, tmp_path / "config")
    options = ClaudeAgentOptions(
        cwd=str(work),
        env=env,
        model="claude-sonnet-4-5",
        hooks=create_security_hooks(
            "u1",
            sdk_cwd=str(work),
            on_compact=on_compact,
            context_after_compaction=context_after_compaction,
            allowed_tools=(),
        ),
        setting_sources=[],
        permission_mode="bypassPermissions",
        system_prompt="You are a test.",
        cli_path=cli,
    )
    async with ClaudeSDKClient(options=options) as client:
        for _ in range(turns):
            await client.query(BIG_TURN)
            async for _ in client.receive_response():
                pass


class _Block(BaseModel):
    """A content block of a request message; only text blocks carry text."""

    type: str
    text: str = ""


class _Message(BaseModel):
    """A request message: its content is one string or a list of blocks."""

    content: str | list[_Block]

    def texts(self) -> list[str]:
        match self.content:
            case str() as text:
                return [text]
            case blocks:
                return [block.text for block in blocks if block.type == "text"]


class _Request(BaseModel):
    messages: list[_Message] = []


def _texts(payload: dict) -> list[str]:
    """Every text a request sends the model, in message order; a request of
    another shape fails validation rather than being read as empty."""
    request = _Request.model_validate(payload)
    return [text for message in request.messages for text in message.texts()]
