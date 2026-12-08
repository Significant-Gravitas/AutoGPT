"""A claude-agent-sdk bump that ships a new CLI built-in fails here until it is classified."""

import asyncio
import os
from pathlib import Path

import pytest
from claude_agent_sdk import ClaudeAgentOptions, ClaudeSDKClient, SystemMessage
from mcp.types import ListToolsRequest

from .env import build_sdk_env, config
from .launch_env import launch_options
from .tool_adapter import (
    create_copilot_mcp_server,
    get_copilot_tool_names,
    get_sdk_disallowed_tools,
)

_NO_SANDBOX = pytest.param((False, None, False, False), id="no-sandbox")
_E2B_ACTIVE = pytest.param((True, "test-e2b-key", False, True), id="e2b-active")


def _apply_sandbox_case(
    case: tuple[bool, str | None, bool, bool], monkeypatch: pytest.MonkeyPatch
) -> bool:
    e2b_enabled, e2b_key, local_sandbox, available = case
    monkeypatch.setattr(config, "use_e2b_sandbox", e2b_enabled)
    monkeypatch.setattr(config, "e2b_api_key", e2b_key)
    monkeypatch.setattr(
        "backend.copilot.tools.bash_exec.has_full_sandbox", lambda: local_sandbox
    )
    return available


@pytest.fixture(
    params=[
        _NO_SANDBOX,
        pytest.param((False, None, True, True), id="full-sandbox"),
        _E2B_ACTIVE,
        pytest.param((False, "test-e2b-key", False, False), id="e2b-disabled"),
        pytest.param((True, None, False, False), id="e2b-missing-key"),
        pytest.param((True, "", False, False), id="e2b-empty-key"),
        pytest.param((True, None, True, True), id="e2b-missing-key-local"),
        pytest.param((False, "test-e2b-key", True, True), id="e2b-disabled-local"),
    ]
)
def bash_available(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch):
    return _apply_sandbox_case(request.param, monkeypatch)


# Each case launches the real CLI (about 5 s). The MCP test below checks all
# eight sandbox settings; the CLI sees one without bash and e2b-active, which
# offers the most tools of any case (bash and the E2B desktop tools).
@pytest.fixture(params=[_NO_SANDBOX, _E2B_ACTIVE])
def cli_bash_available(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> bool:
    return _apply_sandbox_case(request.param, monkeypatch)


@pytest.mark.parametrize("use_e2b", [False, True])
@pytest.mark.asyncio
async def test_cli_offers_only_allowed_tools(
    use_e2b: bool,
    cli_bash_available: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    # A run inside Claude Code inherits its CLAUDE_* flags, which change the tool set.
    for key in [
        k
        for k in os.environ
        if k.startswith("CLAUDE") and k != "CLAUDE_AGENT_SDK_SKIP_VERSION_CHECK"
    ]:
        monkeypatch.delenv(key)
    allowed = get_copilot_tool_names(use_e2b=use_e2b)
    offered = await asyncio.wait_for(
        _cli_offered_tools(
            allowed,
            get_sdk_disallowed_tools(),
            tmp_path,
            use_e2b=use_e2b,
        ),
        timeout=60,
    )
    assert {"Task", "TodoWrite"} <= set(offered), offered
    assert ("mcp__copilot__bash_exec" in offered) is cli_bash_available, offered
    unclassified = sorted(set(offered) - set(allowed))
    assert not unclassified, (
        f"The bundled Claude CLI offers {unclassified}, which security_hooks "
        "denies and nothing classifies. Add each to SDK_DISALLOWED_TOOLS in "
        "sdk/tool_adapter.py, or to _SDK_BUILTIN_ALWAYS if the copilot should use it."
    )


@pytest.mark.parametrize("use_e2b", [False, True])
@pytest.mark.asyncio
async def test_mcp_advertises_bash_only_with_a_supported_sandbox(
    use_e2b: bool, bash_available: bool
):
    server = create_copilot_mcp_server(use_e2b=use_e2b)["instance"]
    result = await server.request_handlers[ListToolsRequest](
        ListToolsRequest(method="tools/list")
    )
    offered = {f"mcp__copilot__{t.name}" for t in result.root.tools}

    assert ("mcp__copilot__bash_exec" in offered) is bash_available
    assert offered <= set(get_copilot_tool_names(use_e2b=use_e2b))
    assert "Bash" in get_sdk_disallowed_tools()
    assert "Bash" not in get_copilot_tool_names(use_e2b=use_e2b)
    if bash_available:
        bash_tool = next(t for t in result.root.tools if t.name == "bash_exec")
        assert bash_tool.annotations is not None
        assert bash_tool.annotations.readOnlyHint is False


async def _cli_offered_tools(
    allowed: list[str], disallowed: list[str], tmp_path: Path, *, use_e2b: bool
) -> list[str]:
    """The tool list in the CLI's ``init`` message, which precedes any API call."""
    sdk_cwd = tmp_path / "copilot-session"
    sdk_cwd.mkdir()
    # A closed loopback port: the CLI only ever retries, so no network or key is needed.
    env = build_sdk_env(
        sdk_cwd=str(sdk_cwd),
        codex_gateway_url="http://127.0.0.1:9",
        codex_gateway_token="unused",
    )
    env["HOME"] = str(tmp_path)
    options = ClaudeAgentOptions(
        setting_sources=[],
        extra_args={"strict-mcp-config": None},
        allowed_tools=allowed,
        disallowed_tools=disallowed,
        mcp_servers={"copilot": create_copilot_mcp_server(use_e2b=use_e2b)},
        cwd=str(sdk_cwd),
        env=env,
    )
    async with ClaudeSDKClient(launch_options(options)) as client:
        await client.query("hi")
        async for message in client.receive_messages():
            if isinstance(message, SystemMessage) and message.subtype == "init":
                return message.data["tools"]
    raise AssertionError("The CLI ended without an init message")
