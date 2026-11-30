"""The platform's MCP client against the journeys stack's fake MCP server: what
it sends each era's endpoint, and how each of the fake's tools comes back.

The fake lives in autogpt_platform/scripted_model, which the backend can't
import, so it runs as its container runs it (``python -m scripted_model``) and
the client reaches it over HTTP, trusted as an operator would trust it
(TRUST_ENDPOINTS_FOR_REQUESTS).
"""

import json
import os
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import aiohttp
import pytest

from backend.blocks.mcp.client import MCPClient
from backend.util.request import HTTPServerError
from backend.util.request_test_helpers import trust_endpoints

SCRIPTED_MODEL_DIR = Path(__file__).resolve().parents[4] / "scripted_model"
STARTUP_DEADLINE_S = 30
# scripted_model/__main__.py names the address and port it bound.
SERVING_ON = re.compile(rb"serving on ([^ ]+):(\d+) ")

HANDSHAKES = {
    "modern": ["server/discover"],
    "legacy": ["server/discover", "initialize", "notifications/initialized"],
}
VERSIONS = {"modern": "2026-07-28", "legacy": "2025-03-26"}


@pytest.fixture(scope="module")
def fake_server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    """The fake's root URL, served on 127.0.0.1 by a free port."""
    if not SCRIPTED_MODEL_DIR.is_dir():
        pytest.skip(
            "the fake MCP server is in autogpt_platform/scripted_model, which "
            "this checkout doesn't have beside the backend"
        )
    work = tmp_path_factory.mktemp("scripted_model")
    log = work / "scripted_model.log"
    with log.open("wb") as output:
        process = subprocess.Popen(
            [sys.executable, "-m", "scripted_model"],
            cwd=SCRIPTED_MODEL_DIR,
            env={
                **os.environ,
                "PYTHONPATH": str(SCRIPTED_MODEL_DIR),
                "PYTHONUNBUFFERED": "1",
                # Not every address, as in its container: nothing else on
                # this machine has any business with it.
                "SCRIPTED_MODEL_HOST": "127.0.0.1",
                "SCRIPTED_MODEL_PORT": "0",
                "SCRIPTED_MODEL_SCRIPTS_DIR": str(work),
            },
            stdout=output,
            stderr=subprocess.STDOUT,
        )
        try:
            yield _url_once_up(process, log)
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


@pytest.fixture(autouse=True)
def _trust_the_fake(monkeypatch: pytest.MonkeyPatch):
    trust_endpoints(monkeypatch, "127.0.0.1")


def test_the_fake_listens_on_loopback_alone(fake_server: str):
    """Its services take no sign-in, and its calls list shows what it was
    sent, so nothing beyond this machine may reach it."""
    assert urllib.parse.urlparse(fake_server).hostname == "127.0.0.1"


@pytest.mark.asyncio
@pytest.mark.parametrize("era", ["modern", "legacy"])
async def test_the_client_speaks_each_era_and_runs_add(fake_server: str, era: str):
    key = f"wire-{era}"
    client = MCPClient(f"{fake_server}/mcp/{era}/{key}")
    try:
        started = await client.initialize()
        tools = await client.list_tools()
        added = await client.call_tool("add", {"a": 19, "b": 23})
    finally:
        await client.close()

    assert started["protocolVersion"] == VERSIONS[era]
    assert started["serverInfo"]["name"] == f"Journey MCP {VERSIONS[era]}"
    assert [tool.name for tool in tools] == ["add", "fail", "unavailable", "hang_up"]
    assert (added.content, added.is_error) == ([{"type": "text", "text": "42"}], False)
    calls = _calls(fake_server, key)
    assert [call["method"] for call in calls] == [
        *HANDSHAKES[era],
        "tools/list",
        "tools/call",
        *([None] if era == "legacy" else []),
    ]
    assert calls[-1]["outcome"] == ("session ended" if era == "legacy" else "result")
    assert [c["arguments"] for c in calls if c["tool"] == "add"] == [{"a": 19, "b": 23}]


@pytest.mark.asyncio
@pytest.mark.parametrize("era", ["modern", "legacy"])
async def test_each_failing_tool_reaches_the_client_as_its_kind_of_failure(
    fake_server: str, era: str
):
    key = f"failures-{era}"
    client = MCPClient(f"{fake_server}/mcp/{era}/{key}")
    try:
        await client.initialize()
        failed = await client.call_tool("fail", {})
        with pytest.raises(HTTPServerError) as unavailable:
            await client.call_tool("unavailable", {})
        with pytest.raises(aiohttp.ServerDisconnectedError):
            await client.call_tool("hang_up", {})
    finally:
        await client.close()

    assert failed.is_error is True
    assert failed.content == [
        {"type": "text", "text": "The fake MCP server refused this call on purpose."}
    ]
    assert unavailable.value.status_code == 503
    # A tool call is sent once: a server may have acted on it before failing.
    assert [
        (call["tool"], call["outcome"])
        for call in _calls(fake_server, key)
        if call["method"] == "tools/call"
    ] == [
        ("fail", "tool error"),
        ("unavailable", "unavailable"),
        ("hang_up", "hung up"),
    ]


def _calls(root: str, key: str) -> list[dict]:
    with urllib.request.urlopen(f"{root}/__mcp__/calls?key={key}", timeout=10) as r:
        return json.loads(r.read())["calls"]


def _url_once_up(process: subprocess.Popen[bytes], log: Path) -> str:
    deadline = time.monotonic() + STARTUP_DEADLINE_S
    while time.monotonic() < deadline:
        if process.poll() is not None:
            pytest.fail(
                f"the fake MCP server exited ({process.returncode}):\n"
                f"{log.read_text()[-2000:]}"
            )
        if match := SERVING_ON.search(log.read_bytes()):
            return f"http://{match[1].decode()}:{match[2].decode()}"
        time.sleep(0.05)
    pytest.fail(f"the fake MCP server never started:\n{log.read_text()[-2000:]}")
