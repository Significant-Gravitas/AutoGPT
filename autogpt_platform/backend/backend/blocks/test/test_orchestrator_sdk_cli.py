"""The OrchestratorBlock's SDK mode on the bundled Claude Code CLI.

Runs ``_execute_tools_sdk_mode`` end to end: the block's own key relay
forwards the CLI's model calls to a fake Anthropic API, which records them.
The model must be handed the graph's tools as ordinary tools, not hidden
behind the CLI's ToolSearch, and no call may carry what an OpenRouter
endpoint refuses. The CLI starts with the copilot's hardened settings
(``cli_flags.py``). Skips only when the SDK wheel bundles no CLI.
"""

import asyncio
import json
import os
from collections.abc import Callable
from unittest.mock import MagicMock

import pytest
from claude_agent_sdk import ClaudeAgentOptions
from pydantic import SecretStr

from backend.blocks import orchestrator
from backend.blocks.orchestrator import OrchestratorBlock
from backend.copilot.sdk.cli_flags import hardened_cli_flags
from backend.copilot.sdk.fake_anthropic_test_support import (
    CapturedRequest,
    start_fake_anthropic_api,
)
from backend.copilot.sdk.launch_env import launch_options
from backend.copilot.sdk.real_cli_test_support import (
    bundled_cli_path,
    scan_request_for_forbidden_patterns,
)
from backend.data.model import APIKeyCredentials

# Only a hang ends here: the stub answers at once.
_HANG_SECONDS = 120
_PROMPT = "Look up pelicans."
_GRAPH_TOOL = {
    "type": "function",
    "function": {
        "name": "search_web",
        "description": "Search the web and return the top results.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
}


@pytest.mark.asyncio
async def test_sdk_mode_hands_the_model_its_graph_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if bundled_cli_path() is None:
        pytest.skip("No Claude Code CLI binary bundled")
    # A run inside Claude Code inherits its CLAUDE_* flags.
    for key in [k for k in os.environ if k.startswith("CLAUDE")]:
        monkeypatch.delenv(key)
    launched: list[ClaudeAgentOptions] = []
    monkeypatch.setattr(orchestrator, "launch_options", _recording(launched))
    calls = await asyncio.wait_for(_model_calls(monkeypatch), _HANG_SECONDS)

    (options,) = launched
    assert hardened_cli_flags().items() <= options.env.items()
    graph_tool = f"mcp__{OrchestratorBlock._SDK_MCP_SERVER_NAME}__search_web"
    offered = [
        [tool["name"] for tool in json.loads(body).get("tools", [])]
        for body, _ in calls
    ]
    # Every call offers the graph's tool or nothing: no ToolSearch in its
    # place, and no other CLI built-in beside it.
    assert any(graph_tool in names for names in offered), offered
    assert all(set(names) <= {graph_tool} for names in offered), offered
    for body, headers in calls:
        assert scan_request_for_forbidden_patterns(body, headers) == []


async def _model_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[str, dict[str, str]]]:
    """The body and headers of every model call the block's CLI made."""
    captured: list[CapturedRequest] = []
    runner, port = await start_fake_anthropic_api(captured)
    try:
        # Where the block's key relay sends Anthropic traffic.
        monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{port}")
        input_data = MagicMock(sys_prompt="", prompt=_PROMPT)
        input_data.model.value = "claude-sonnet-5-5"
        credentials = APIKeyCredentials(
            id="test-anthropic-id",
            provider="anthropic",
            api_key=SecretStr("sk-ant-orchestrator-test"),
            title="Test Anthropic key",
            expires_at=None,
        )
        async for _ in OrchestratorBlock()._execute_tools_sdk_mode(
            input_data=input_data,
            credentials=credentials,
            tool_functions=[_GRAPH_TOOL],
            prompt=[{"role": "user", "content": _PROMPT}],
            execution_params=MagicMock(graph_exec_id="graph-exec-1"),
            execution_processor=MagicMock(),
        ):
            pass
    finally:
        await runner.cleanup()
    return [
        (request.body, request.headers)
        for request in captured
        if request.path.rstrip("/").endswith("/v1/messages")
    ]


def _recording(
    launched: list[ClaudeAgentOptions],
) -> Callable[[ClaudeAgentOptions], ClaudeAgentOptions]:
    """``launch_options``, also keeping what each launch got."""

    def record(options: ClaudeAgentOptions) -> ClaudeAgentOptions:
        launched.append(launch_options(options))
        return launched[-1]

    return record
