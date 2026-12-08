"""A sub-agent's compaction reaches the compaction hooks and they ignore it, on the real CLI.

One scripted turn makes a sub-agent compact and then the main thread: the
main thread calls ``Agent``; the sub-agent's third model call is refused as
too long, so it compacts and then finishes; the main thread's next call is
refused too, so it compacts and then replies.  The stub refuses rather than
reporting a large usage because ``CLAUDE_CODE_AUTO_COMPACT_WINDOW`` does not
govern sub-agents: they compact at the model's real window.

The hooks ``create_security_hooks`` wires must count the main thread's
compaction once and the sub-agent's not at all: one compaction for
``CompactionTracker``, one rebuild, and the re-send in the main thread's next
call and in none of the sub-agent's.  The CLI calls PreCompact and
SessionStart for the sub-agent's compaction too, with its ``agent_id``, and
the test fails unless it does.  Deleting either hook's ``agent_id`` guard
fails the counts.  Keying a guard on ``agent_type`` passes here; the unit
tests catch that.

Uses the CLI ``CHAT_CLAUDE_AGENT_CLI_PATH`` / ``CLAUDE_AGENT_CLI_PATH`` names,
else the one bundled with ``claude-agent-sdk``; skips only when neither is set
and none is bundled.
"""

import asyncio
import os
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest
from claude_agent_sdk import ClaudeAgentOptions, ClaudeSDKClient
from claude_agent_sdk.types import (
    HookCallback,
    HookContext,
    HookEvent,
    HookInput,
    HookJSONOutput,
    HookMatcher,
)
from pydantic import BaseModel

from backend.copilot.context import set_execution_context

from .compaction import CompactionTracker
from .fake_anthropic_test_support import (
    CapturedRequest,
    PromptTooLong,
    ToolUse,
    is_summary_request,
    start_fake_anthropic_api,
)
from .real_cli_test_support import compacting_cli_env, configured_cli_path
from .security_hooks import create_security_hooks

# Only stops a hung test: the turn takes seconds.
_HANG_SECONDS = 300
_MARKER = "re-sent-after-compaction-4f1c"
# The hooks a compaction calls; the test records every input they get.
_COMPACTION_EVENTS = ("PreCompact", "SessionStart")


@pytest.mark.asyncio
async def test_a_subagents_compaction_reaches_the_hooks_and_is_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cli = configured_cli_path()
    if cli is None:
        pytest.skip("No Claude Code CLI binary bundled or configured")
    # A run inside Claude Code inherits its CLAUDE_* flags.
    for key in [k for k in os.environ if k.startswith("CLAUDE")]:
        monkeypatch.delenv(key)
    tracker = CompactionTracker()
    rebuilds: list[int] = []
    hook_inputs: list[dict[str, Any]] = []

    async def _context() -> list[str]:
        rebuilds.append(1)
        return [_MARKER]

    calls = await asyncio.wait_for(
        _one_turn(cli, tmp_path, _context, tracker, hook_inputs), _HANG_SECONDS
    )

    # Each message carries the turn as it ran, so a failure explains itself.
    trace = _trace(calls, hook_inputs)
    summaries = [c for c in calls if is_summary_request(c.payload())]
    assert [
        c for c in summaries if c.subagent_id()
    ], f"no sub-agent compaction\n{trace}"
    assert [c for c in summaries if not c.subagent_id()], f"no main compaction\n{trace}"
    # Both compactions must reach both hooks, the sub-agent's with its
    # ``agent_id``; otherwise the counts below prove nothing about the guards.
    reached = {
        (i["hook_event_name"], bool(i.get("agent_id")))
        for i in hook_inputs
        if i["hook_event_name"] == "PreCompact" or i.get("source") == "compact"
    }
    assert reached == {
        ("PreCompact", True),
        ("SessionStart", True),
        ("PreCompact", False),
        ("SessionStart", False),
    }, trace
    assert tracker.attempt_count == 1, f"PreCompact guard\n{trace}"
    assert len(rebuilds) == 1, f"SessionStart guard\n{trace}"
    main = [c for c in calls if not c.subagent_id()]
    compacted = next(i for i, c in enumerate(main) if is_summary_request(c.payload()))
    after = main[compacted + 1 : compacted + 2]
    assert after and _MARKER in after[0].body, f"no re-send after it\n{trace}"
    assert not [c for c in calls if c.subagent_id() and _MARKER in c.body], trace


_CALL_SUBAGENT = ToolUse(
    name="Agent",
    input={
        "description": "Read the note",
        "prompt": "Read the note and report back.",
        "subagent_type": "general-purpose",
    },
)


class _Script:
    """Answers the turn's model calls; one it has no answer for gets the
    stub's text reply, which ends that thread's turn.

    The main thread's replies follow what each call carries, so an extra call
    the CLI makes cannot shift them: a call that offers no ``Agent`` tool is
    not the turn itself; the turn's first call calls ``Agent``; and its first
    call that carries the sub-agent's result is refused as too long.  Each
    sub-agent's calls are counted, compaction requests left out: two
    ``Read`` calls, which AutoPilot's hooks refuse, give it a conversation
    to compact, and its third call is refused.
    """

    def __init__(self, work: Path) -> None:
        read = ToolUse(name="Read", input={"file_path": str(work / "note.txt")})
        self._subagent: dict[int, ToolUse | PromptTooLong] = {
            1: read,
            2: read,
            3: PromptTooLong(),
        }
        self._subagent_calls: dict[str, int] = {}
        self._called_agent = False
        self._refused_main = False

    def __call__(self, call: CapturedRequest) -> ToolUse | PromptTooLong | None:
        if is_summary_request(call.payload()):
            return None
        thread = call.subagent_id()
        if thread is not None:
            number = self._subagent_calls.get(thread, 0) + 1
            self._subagent_calls[thread] = number
            return self._subagent.get(number)
        request = _Request.model_validate(call.payload())
        if not request.offers("Agent"):
            return None
        if not request.has_tool_result():
            if self._called_agent:
                return None
            self._called_agent = True
            return _CALL_SUBAGENT
        if self._refused_main:
            return None
        self._refused_main = True
        return PromptTooLong()


class _Block(BaseModel):
    type: str


class _Message(BaseModel):
    content: str | list[_Block]

    def block_types(self) -> list[str]:
        match self.content:
            case str():
                return ["text"]
            case blocks:
                return [block.type for block in blocks]


class _Tool(BaseModel):
    name: str = ""


class _Request(BaseModel):
    """The parts of a model call the script reads."""

    messages: list[_Message] = []
    tools: list[_Tool] = []

    def offers(self, tool: str) -> bool:
        return any(offered.name == tool for offered in self.tools)

    def has_tool_result(self) -> bool:
        return any("tool_result" in m.block_types() for m in self.messages)


def _trace(calls: list[CapturedRequest], hook_inputs: list[dict[str, Any]]) -> str:
    """The model calls and the compaction hooks' inputs, each in the order
    they came."""
    call_lines = [
        "call "
        + ("sub-agent" if c.subagent_id() else "main")
        + (" compaction" if is_summary_request(c.payload()) else "")
        + (" re-send" if _MARKER in c.body else "")
        for c in calls
    ]
    hook_lines = [
        f"hook {i['hook_event_name']} source={i.get('source')!r}"
        f" agent_id={i.get('agent_id')!r}"
        for i in hook_inputs
    ]
    return "\n".join(["calls:", *call_lines, "hooks:", *hook_lines])


async def _one_turn(
    cli: Path,
    tmp_path: Path,
    context_after_compaction: Callable[[], Awaitable[list[str]]],
    tracker: CompactionTracker,
    hook_inputs: list[dict[str, Any]],
) -> list[CapturedRequest]:
    work = tmp_path / "work"
    work.mkdir()
    # No chat session, whatever an earlier test left in the context: the
    # hooks would otherwise drain its follow-up messages from Redis.
    set_execution_context(user_id=None, session=None)
    hooks = create_security_hooks(
        "u1",
        sdk_cwd=str(work),
        on_compact=tracker.on_compact,
        builtin_tool_spans=False,
        allowed_tools=("Agent", "Task"),
        context_after_compaction=context_after_compaction,
    )
    captured: list[CapturedRequest] = []
    runner, port = await start_fake_anthropic_api(captured, _Script(work))
    options = ClaudeAgentOptions(
        cwd=str(work),
        # Foreground sub-agents, as build_sdk_env runs them; in the background
        # one can still be compacting when the turn ends.
        env={
            **compacting_cli_env(port, tmp_path / "config"),
            "CLAUDE_CODE_DISABLE_BACKGROUND_TASKS": "1",
        },
        model="claude-sonnet-4-5",
        hooks=_recording(hooks, hook_inputs),
        setting_sources=[],
        permission_mode="bypassPermissions",
        system_prompt="You are a test.",
        cli_path=cli,
    )
    try:
        async with ClaudeSDKClient(options=options) as client:
            await client.query("Hand the note to a sub-agent.")
            async for _ in client.receive_response():
                pass
    finally:
        await runner.cleanup()
    return captured


def _recording(
    hooks: dict[HookEvent, list[HookMatcher]], inputs: list[dict[str, Any]]
) -> dict[HookEvent, list[HookMatcher]]:
    """The same hooks; each compaction hook records its raw input first."""
    return {
        event: (
            [
                HookMatcher(
                    matcher=matcher.matcher,
                    hooks=[_recorded(hook, inputs) for hook in matcher.hooks],
                    timeout=matcher.timeout,
                )
                for matcher in matchers
            ]
            if event in _COMPACTION_EVENTS
            else matchers
        )
        for event, matchers in hooks.items()
    }


def _recorded(hook: HookCallback, inputs: list[dict[str, Any]]) -> HookCallback:
    async def record(
        input_data: HookInput, tool_use_id: str | None, context: HookContext
    ) -> HookJSONOutput:
        inputs.append(dict(input_data))
        return await hook(input_data, tool_use_id, context)

    return record
