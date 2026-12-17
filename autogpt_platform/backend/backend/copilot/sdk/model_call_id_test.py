"""A copilot tool runs under the model's own id for its call.

The chat saves a call and its result under the model's tool_use id, so an
approval card the call parks must name that id. The CLI names it in each MCP
request's ``_meta``; the copilot server's handler runs the tool under it. The
last test runs the bundled CLI itself, so a claude-agent-sdk bump whose CLI
stops naming the call fails here.
"""

import os
import platform
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKClient,
    ToolUseBlock,
    create_sdk_mcp_server,
    tool,
)
from mcp.shared.memory import create_connected_server_and_client_session

from backend.copilot.billing_e2e.invoice import SONNET
from backend.copilot.billing_e2e.provider import FakeProvider
from backend.copilot.billing_e2e.replies import TOOL_MARKER
from backend.copilot.model import ChatSession
from backend.copilot.response_model import StreamToolOutputAvailable
from backend.copilot.tools import TOOL_REGISTRY

from .cli_openrouter_compat_test import _resolve_cli_path
from .launch_env import launch_options
from .tool_adapter import (
    MCP_TOOL_PREFIX,
    _execute_tool_sync,
    create_copilot_mcp_server,
    set_execution_context,
)

_TOOL = "find_capability"
_CALL = "toolu_01ModelOwnCallId"
_STAND_IN = re.compile(r"sdk-[0-9a-f]{12}")


@pytest.fixture
def runs(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The call id each run of the tool got, with a chat to run it in."""
    seen: list[str] = []

    async def execute(*, tool_call_id: str, **_kwargs: Any):
        seen.append(tool_call_id)
        return StreamToolOutputAvailable(toolCallId=tool_call_id, output="{}")

    monkeypatch.setattr(TOOL_REGISTRY[_TOOL], "execute", execute)
    set_execution_context("user", _chat())
    yield seen
    set_execution_context(None, None)


@pytest.mark.parametrize(
    "meta,ran_under",
    [
        pytest.param({"claudecode/toolUseId": _CALL}, _CALL, id="named"),
        pytest.param(None, None, id="not-named"),
        pytest.param({"claudecode/toolUseId": "../../etc"}, None, id="a-path"),
        pytest.param({"claudecode/toolUseId": 7}, None, id="not-text"),
    ],
)
@pytest.mark.asyncio
async def test_a_copilot_tool_runs_under_the_call_its_request_names(
    runs: list[str], meta: dict[str, Any] | None, ran_under: str | None
):
    server = create_copilot_mcp_server()["instance"]
    async with create_connected_server_and_client_session(server) as client:
        await client.call_tool(_TOOL, {"query": "post"}, meta=meta)

    [ran] = runs
    if ran_under is None:
        assert _STAND_IN.fullmatch(ran)
    else:
        assert ran == ran_under


@pytest.mark.asyncio
async def test_another_servers_request_names_no_call_of_ours(runs: list[str]):
    """The External API's MCP server runs tools through the same function;
    what its client puts in ``_meta`` names none of the copilot's calls."""

    @tool(_TOOL, "external", {"type": "object", "properties": {}})
    async def external(args: dict[str, Any]) -> dict[str, Any]:
        return await _execute_tool_sync(TOOL_REGISTRY[_TOOL], "user", _chat(), args)

    server = create_sdk_mcp_server("external", tools=[external])["instance"]
    async with create_connected_server_and_client_session(server) as client:
        await client.call_tool(_TOOL, {}, meta={"claudecode/toolUseId": _CALL})

    [ran] = runs
    assert _STAND_IN.fullmatch(ran)


@pytest.mark.asyncio
async def test_the_bundled_cli_names_the_models_call(
    runs: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _require_cli()
    # A run inside Claude Code inherits its CLAUDE_* flags.
    for key in [k for k in os.environ if k.startswith("CLAUDE")]:
        monkeypatch.delenv(key)
    async with FakeProvider() as provider:
        provider.tool_name = f"{MCP_TOOL_PREFIX}{_TOOL}"
        options = ClaudeAgentOptions(
            setting_sources=[],
            extra_args={"strict-mcp-config": None},
            allowed_tools=[provider.tool_name],
            mcp_servers={"copilot": create_copilot_mcp_server()},
            cwd=str(tmp_path),
            model=SONNET,
            env={
                "ANTHROPIC_BASE_URL": f"{provider.url}/anthropic",
                "ANTHROPIC_API_KEY": "sk-test",
                "HOME": str(tmp_path),
                "CLAUDE_CONFIG_DIR": str(tmp_path / ".claude"),
                "NO_PROXY": "127.0.0.1,localhost",
            },
        )
        async with ClaudeSDKClient(launch_options(options)) as client:
            await client.query(f"Find it {TOOL_MARKER}")
            calls = [
                block.id
                async for message in client.receive_response()
                if isinstance(message, AssistantMessage)
                for block in message.content
                if isinstance(block, ToolUseBlock)
            ]

    assert len(calls) == 1 and calls[0].startswith("toolu_")
    assert runs == calls


def _chat() -> ChatSession:
    now = datetime.now(UTC)
    return ChatSession(
        session_id="chat",
        user_id="user",
        messages=[],
        usage=[],
        started_at=now,
        updated_at=now,
    )


def _require_cli() -> None:
    """The Linux SDK wheel bundles the CLI, so there a missing one fails the
    test instead of skipping it."""
    if _resolve_cli_path() is not None:
        return
    if platform.system() == "Linux":
        pytest.fail("No Claude Code CLI binary: the Linux SDK wheel bundles one")
    pytest.skip("No Claude Code CLI binary: this platform's SDK wheel has none")
