"""TRUST_ENDPOINTS_FOR_REQUESTS: the hosts on an operator's own network that
the URL check lets through though they resolve to private addresses.

Empty by default, which refuses a private address exactly as before, and
honoured only where a caller names no trusted hosts of its own. Each request
here goes to a real server on 127.0.0.1, which the check refuses unless it is
trusted.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from aiohttp import web
from dotenv import dotenv_values

from backend.util import request as request_module
from backend.util.request import Requests, _trusted_endpoints, validate_url_host
from backend.util.request_test_helpers import serve
from backend.util.settings import Config

BACKEND_DIR = Path(__file__).resolve().parents[2]
REFUSED = r"Access to blocked or private IP address 127\.0\.0\.1"


@pytest.fixture
async def local_url():
    """A server on 127.0.0.1, which answers ``reached``."""

    async def reached(_: web.Request) -> web.Response:
        return web.Response(text="reached")

    app = web.Application()
    app.router.add_get("/", reached)
    runner, url = await serve(app)
    try:
        yield f"{url}/"
    finally:
        await runner.cleanup()


@pytest.fixture
def trust(monkeypatch: pytest.MonkeyPatch):
    """Sets the operator's list for one test, read as the setting is."""

    def set_trusted(*entries: str) -> None:
        monkeypatch.setattr(
            request_module, "TRUSTED_ENDPOINTS", _trusted_endpoints(entries)
        )

    return set_trusted


def test_the_setting_is_empty_unless_an_operator_sets_it(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.delenv("TRUST_ENDPOINTS_FOR_REQUESTS", raising=False)
    assert Config(_env_file=None).trust_endpoints_for_requests == []

    shipped = dotenv_values(BACKEND_DIR / ".env.default")
    assert shipped["TRUST_ENDPOINTS_FOR_REQUESTS"] == "[]"
    monkeypatch.setenv("TRUST_ENDPOINTS_FOR_REQUESTS", "[]")
    assert Config(_env_file=None).trust_endpoints_for_requests == []
    assert _trusted_endpoints([]) == ()


@pytest.mark.asyncio
async def test_with_nothing_trusted_a_private_host_is_refused_as_before(
    local_url: str, trust
):
    trust()

    with pytest.raises(ValueError, match=REFUSED):
        await validate_url_host(local_url)
    with pytest.raises(ValueError, match=REFUSED):
        await Requests().get(local_url)
    assert Requests().trusted_origins == []


@pytest.mark.asyncio
async def test_a_trusted_private_host_is_reached(local_url: str, trust):
    trust("127.0.0.1")

    parsed, is_trusted, addresses = await validate_url_host(local_url)
    assert (parsed.hostname, is_trusted, addresses) == ("127.0.0.1", True, [])
    response = await Requests().get(local_url)
    assert (response.status, response.text()) == (200, "reached")


@pytest.mark.asyncio
async def test_a_private_host_the_operator_did_not_list_is_still_refused(
    local_url: str, trust
):
    port = int(local_url.rsplit(":", 1)[1].rstrip("/"))
    # Another host, another port of the same host, and a name that resolves
    # to the trusted address: none of them names this URL's host and port.
    for entries in (("mcp.internal",), (f"127.0.0.1:{port + 1}",), ("localhost",)):
        trust(*entries)
        with pytest.raises(ValueError, match=REFUSED):
            await Requests().get(local_url)

    trust(f"127.0.0.1:{port}")
    assert (await Requests().get(local_url)).status == 200


@pytest.mark.asyncio
async def test_a_caller_that_names_its_own_trusted_hosts_keeps_them(
    local_url: str, trust
):
    """Push subscriptions trust only push services, and some API clients
    trust nothing: the operator's list doesn't widen theirs."""
    trust("127.0.0.1")

    with pytest.raises(ValueError, match=REFUSED):
        await validate_url_host(local_url, trusted_hostnames=[])
    with pytest.raises(ValueError, match=REFUSED):
        await Requests(trusted_origins=[]).get(local_url)
    with pytest.raises(ValueError, match=REFUSED):
        await Requests(trusted_origins=["api.example.com"]).get(local_url)


def test_entries_are_read_as_the_url_check_reads_a_host():
    assert _trusted_endpoints(
        ["MCP.Internal", "http://10.0.0.5:8080/mcp", "Bücher.example"]
    ) == ("mcp.internal", "10.0.0.5:8080", "xn--bcher-kva.example")


@pytest.mark.parametrize(
    "entry",
    ["", "http://", "my_mcp", "ftp://mcp.internal", "mcp.internal:port"],
    ids=["empty", "no-host", "underscore", "scheme", "port"],
)
def test_an_entry_no_url_can_match_is_refused(entry: str):
    with pytest.raises(ValueError, match="TRUST_ENDPOINTS_FOR_REQUESTS"):
        _trusted_endpoints([entry])


@pytest.mark.parametrize(
    "value, outcome",
    [
        ('["MCP.internal:8080"]', "('mcp.internal:8080',)"),
        ('["my_mcp"]', "TRUST_ENDPOINTS_FOR_REQUESTS: no URL can match 'my_mcp'"),
    ],
    ids=["read", "refused-at-startup"],
)
def test_the_setting_reaches_the_url_check_from_the_environment(
    value: str, outcome: str
):
    """What a backend service does at startup with the variable set."""
    environment = {**os.environ, "TRUST_ENDPOINTS_FOR_REQUESTS": value}
    started = subprocess.run(
        [
            sys.executable,
            "-c",
            "from backend.util.request import TRUSTED_ENDPOINTS; "
            "print(TRUSTED_ENDPOINTS)",
        ],
        cwd=BACKEND_DIR,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert outcome in started.stdout + started.stderr
    assert (started.returncode == 0) == outcome.startswith("(")
