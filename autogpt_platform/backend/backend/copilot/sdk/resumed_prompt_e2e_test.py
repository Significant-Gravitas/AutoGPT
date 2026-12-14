"""A resumed turn sends the model the system prompt and tools built for it.

Two turns through ``stream_chat_completion_sdk`` with the bundled CLI, the
second restored from the first turn's uploaded session file on a fresh disk.
The prompt and the tool list differ between the turns, as when a chat enters
building mode; the fake provider records what the CLI sent.
"""

import shutil
import uuid
from datetime import UTC, datetime
from typing import Any

import pytest
from aiohttp import web
from claude_agent_sdk import ClaudeSDKClient, create_sdk_mcp_server, tool

from backend.copilot.model import ChatMessage, ChatSession
from backend.copilot.transcript import TranscriptDownload

from .cli_openrouter_compat_test import _resolve_cli_path
from .env import SYSTEM_PROMPT_SNAPSHOT_FLAG
from .launch_env import launch_options
from .turn_cost_e2e_test import _MODEL, _run_turn, _streamed_reply

# The same tool with a wider action list, as `workflow` gains its build actions.
_TURNS = (
    ("You are the first turn's prompt.", ["find"]),
    ("You are the second turn's prompt.", ["find", "create"]),
)


@pytest.mark.asyncio
@pytest.mark.parametrize("recorded_before", [False, True])
async def test_a_resumed_turn_sends_its_own_prompt_and_tools(
    tmp_path, monkeypatch, recorded_before
):
    """``recorded_before``: the first turn ran without the flag, so the session
    file holds the CLI's recorded prompt, as in a chat started before it."""
    cli = _resolve_cli_path()
    if cli is None or not cli.is_file():
        pytest.skip("No Claude Code CLI binary available")
    config_dir = tmp_path / "config"
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(config_dir))
    bodies: list[dict[str, Any]] = []
    runner, port = await _start_recording_provider(bodies)
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(tmp_path),
        "CLAUDE_CONFIG_DIR": str(config_dir),
        "ANTHROPIC_BASE_URL": f"http://127.0.0.1:{port}",
        "ANTHROPIC_API_KEY": "sk-test-fake-key-not-real",
        "DISABLE_TELEMETRY": "1",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS": "1",
    }
    session_id = str(uuid.uuid4())
    stored: dict[str, TranscriptDownload] = {}
    turn = {"index": 0}
    per_turn: list[list[dict[str, Any]]] = []

    def _bundled_cli_client(*args, options, **kwargs):
        prompt, actions = _TURNS[turn["index"]]
        options.cli_path = str(cli)
        options.env = env
        options.model = _MODEL
        options.fallback_model = None
        options.mcp_servers = {"probe": _server_with(actions)}
        options.hooks = None
        options.allowed_tools = []
        options.disallowed_tools = []
        options.system_prompt = prompt
        if recorded_before and turn["index"] == 0:
            options.extra_args = {
                k: v
                for k, v in options.extra_args.items()
                if k != SYSTEM_PROMPT_SNAPSHOT_FLAG
            }
        return ClaudeSDKClient(*args, options=launch_options(options), **kwargs)

    async def _upload(*, session_id, content, message_count, mode, **_):
        stored[session_id] = TranscriptDownload(
            content=content, message_count=message_count, mode=mode
        )

    async def _download(user_id, session_id, log_prefix="", **_):
        return stored.get(session_id)

    try:
        history: list[ChatMessage] = []
        for index, message in enumerate(("hello", "again")):
            turn["index"] = index
            history.append(ChatMessage(role="user", content=message))
            session = ChatSession(
                session_id=session_id,
                user_id="test-user",
                usage=[],
                started_at=datetime.now(UTC),
                updated_at=datetime.now(UTC),
                messages=list(history),
                title="Prompt check",
            )
            sent_before = len(bodies)
            await _run_turn(
                session, message, tmp_path, env, _bundled_cli_client, _upload, _download
            )
            per_turn.append(bodies[sent_before:])
            history = list(session.messages)
            # The next turn runs on another pod: only uploaded state survives.
            shutil.rmtree(config_dir / "projects", ignore_errors=True)
    finally:
        await runner.cleanup()

    first, second = per_turn
    assert first and second, "each turn reached the model"
    (session_file,) = stored.values()
    assert (b'"prompt_snapshot"' in session_file.content) is recorded_before
    for body in first:
        assert _TURNS[0][0] in _system_text(body)
        assert _offered_actions(body) == _TURNS[0][1]
    for body in second:
        assert _TURNS[1][0] in _system_text(body)
        assert _TURNS[0][0] not in _system_text(body)
        assert _offered_actions(body) == _TURNS[1][1]
        assert len(body["messages"]) > 1, "the second turn resumed the first"


def _server_with(actions: list[str]):
    schema = {
        "type": "object",
        "properties": {"action": {"type": "string", "enum": actions}},
        "required": ["action"],
    }

    @tool("workflow", "Works on workflows.", schema)
    async def workflow(_args: dict[str, Any]) -> dict[str, Any]:
        return {"content": [{"type": "text", "text": "ok"}]}

    return create_sdk_mcp_server("probe", tools=[workflow])


def _system_text(body: dict[str, Any]) -> str:
    system = body.get("system") or []
    if isinstance(system, str):
        return system
    return "".join(block.get("text", "") for block in system)


def _offered_actions(body: dict[str, Any]) -> list[str]:
    (workflow,) = [
        t for t in body.get("tools") or [] if t["name"] == "mcp__probe__workflow"
    ]
    return workflow["input_schema"]["properties"]["action"]["enum"]


async def _start_recording_provider(
    bodies: list[dict[str, Any]],
) -> tuple[web.AppRunner, int]:
    async def messages(request: web.Request) -> web.StreamResponse:
        bodies.append(await request.json())
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await response.write(_streamed_reply().encode())
        await response.write_eof()
        return response

    app = web.Application()
    app.router.add_post("/v1/messages", messages)
    app.router.add_route("*", "/{tail:.*}", lambda _r: web.Response(status=404))
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    assert site._server is not None
    return runner, site._server.sockets[0].getsockname()[1]
