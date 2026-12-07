"""The post-compaction re-send survives a resume in a fresh CLI process.

Every later turn of a chat starts a new CLI with ``--resume``. Run 1 here
makes the CLI compact, so the ``SessionStart`` hooks wired by
``create_security_hooks`` re-send a marked part. Run 2 then resumes that
session in a new process twice: once from the config dir as run 1 left it,
and once from a copy whose session file went through ``strip_for_upload``,
as a session restored from storage does. Each time the first model call must
carry run 1's re-send after the summary, and run 2 must neither compact nor
rebuild. A strip that drops the hook's attachment fails the stripped half; a
CLI that stops keeping it in the session fails both.

Uses the CLI ``CHAT_CLAUDE_AGENT_CLI_PATH`` / ``CLAUDE_AGENT_CLI_PATH`` names,
else the one bundled with ``claude-agent-sdk``; skips only when neither is set
and none is bundled.
"""

import asyncio
import os
import shutil
from pathlib import Path

import pytest
from claude_agent_sdk import ClaudeAgentOptions, ClaudeSDKClient
from pydantic import BaseModel

from backend.copilot.transcript import strip_for_upload

from .fake_anthropic_test_support import (
    CapturedRequest,
    is_summary_request,
    start_fake_anthropic_api,
)
from .real_cli_test_support import BIG_TURN, compacting_cli_env, configured_cli_path
from .security_hooks import create_security_hooks

# Only stops a hung test: each run takes seconds.
_HANG_SECONDS = 300
_MARK_1 = "first-run-resend-6c2e"
_MARK_2 = "second-run-resend-91ab"
_REMINDER = "SessionStart hook additional context: "


class _Run(BaseModel):
    """One CLI process's model calls, and how often its hooks rebuilt."""

    calls: list[CapturedRequest]
    rebuilds: int


class _Resume(BaseModel):
    """Run 2 from one config dir, and the session file it resumed."""

    session_file: str
    run: _Run


@pytest.mark.asyncio
async def test_the_resend_reaches_the_model_after_a_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cli = configured_cli_path()
    if cli is None:
        pytest.skip("No Claude Code CLI binary bundled or configured")
    # A run inside Claude Code inherits its CLAUDE_* flags.
    for key in [k for k in os.environ if k.startswith("CLAUDE")]:
        monkeypatch.delenv(key)

    first, resumes = await asyncio.wait_for(
        _compact_then_resume(cli, tmp_path), _HANG_SECONDS
    )

    assert [c for c in first.calls if _summary(c)], "run 1 never compacted"
    for mode, resume in resumes.items():
        assert _MARK_1 in resume.session_file, f"{mode}: the session lost it"
        turns = [c for c in resume.run.calls if not _summary(c)]
        assert turns, f"{mode}: run 2 made no model call"
        assert _REMINDER + _MARK_1 in turns[0].body, f"{mode}: not re-sent"
        assert "Earlier turns." in turns[0].body, f"{mode}: no summary"
        assert len(turns) == len(resume.run.calls), f"{mode}: compacted again"
        assert resume.run.rebuilds == 0, f"{mode}: rebuilt again"
        assert not [c for c in resume.run.calls if _MARK_2 in c.body], mode


async def _compact_then_resume(
    cli: Path, tmp_path: Path
) -> tuple[_Run, dict[str, _Resume]]:
    """Run 1 until it compacts, then run 2 from the raw and the stripped
    session. One compaction serves both: the stripped copy is taken before
    either resume writes to the session."""
    work = tmp_path / "work"
    work.mkdir()
    raw = tmp_path / "config"
    first = await _run(cli, work, raw, _MARK_1, [BIG_TURN] * 3)
    (session_file,) = raw.glob("projects/*/*.jsonl")
    stripped = tmp_path / "config-stripped"
    shutil.copytree(raw, stripped)
    (stripped_file,) = stripped.glob("projects/*/*.jsonl")
    stripped_file.write_text(
        strip_for_upload(stripped_file.read_text(encoding="utf-8")) + "\n",
        encoding="utf-8",
    )
    resumes: dict[str, _Resume] = {}
    for mode, config, file in (
        ("raw", raw, session_file),
        ("stripped", stripped, stripped_file),
    ):
        text = file.read_text(encoding="utf-8")
        run = await _run(
            cli, work, config, _MARK_2, ["And then?"], resume=session_file.stem
        )
        resumes[mode] = _Resume(session_file=text, run=run)
    return first, resumes


async def _run(
    cli: Path,
    work: Path,
    config: Path,
    mark: str,
    prompts: list[str],
    *,
    resume: str | None = None,
) -> _Run:
    """One CLI process whose hooks would re-send *mark* after a compaction."""
    rebuilds: list[int] = []

    async def _context() -> list[str]:
        rebuilds.append(1)
        return [mark]

    captured: list[CapturedRequest] = []
    runner, port = await start_fake_anthropic_api(captured)
    try:
        options = ClaudeAgentOptions(
            cwd=str(work),
            env=compacting_cli_env(port, config),
            model="claude-sonnet-4-5",
            hooks=create_security_hooks(
                "u1",
                sdk_cwd=str(work),
                context_after_compaction=_context,
                allowed_tools=(),
            ),
            setting_sources=[],
            permission_mode="bypassPermissions",
            system_prompt="You are a test.",
            cli_path=cli,
            resume=resume,
        )
        async with ClaudeSDKClient(options=options) as client:
            for prompt in prompts:
                await client.query(prompt)
                async for _ in client.receive_response():
                    pass
    finally:
        await runner.cleanup()
    return _Run(calls=captured, rebuilds=len(rebuilds))


def _summary(call: CapturedRequest) -> bool:
    return is_summary_request(call.payload())
