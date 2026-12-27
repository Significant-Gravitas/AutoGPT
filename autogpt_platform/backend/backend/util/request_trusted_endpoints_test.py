"""TRUST_ENDPOINTS_FOR_REQUESTS: the hosts on an operator's own network that
the URL check lets through though they resolve to private addresses.

Empty by default, which refuses a private address exactly as before, and
honoured only where a caller names no trusted hosts of its own. Each request
here goes to a real server on 127.0.0.1, which the check refuses unless it is
trusted.
"""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from aiohttp import web
from dotenv import dotenv_values

from backend.util.request import Requests, parse_trusted_endpoints, validate_url_host
from backend.util.request_test_helpers import serve, trust_endpoints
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
        trust_endpoints(monkeypatch, *entries)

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
    assert parse_trusted_endpoints([]) == ()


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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "entry, url",
    [
        ("mcp.internal:443", "https://mcp.internal/mcp"),
        ("mcp.internal:443", "https://mcp.internal:443/mcp"),
        ("mcp.internal:80", "http://mcp.internal/mcp"),
        ("mcp.internal", "https://mcp.internal:8443/mcp"),
    ],
    ids=["https-unnamed", "https-named", "http-unnamed", "entry-without-port"],
)
async def test_an_entry_trusts_a_url_on_its_port(entry: str, url: str, trust):
    """A URL that names no port is on its scheme's: 443 for https, 80 for
    http. An entry that names none trusts every port."""
    trust(entry)

    _, is_trusted, addresses = await validate_url_host(url)
    assert (is_trusted, addresses) == (True, [])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "entry, url",
    [
        ("127.0.0.1:443", "http://127.0.0.1/mcp"),
        ("127.0.0.1:80", "https://127.0.0.1/mcp"),
        ("127.0.0.1:443", "https://127.0.0.1:8443/mcp"),
    ],
    ids=["http-is-on-80", "https-is-on-443", "another-port"],
)
async def test_an_entry_does_not_trust_a_url_on_another_port(
    entry: str, url: str, trust
):
    trust(entry)

    with pytest.raises(ValueError, match=REFUSED):
        await validate_url_host(url)


def test_entries_are_read_as_the_url_check_reads_a_host():
    assert parse_trusted_endpoints(
        ["MCP.Internal", "http://10.0.0.5:8080", "Bücher.example"]
    ) == ("mcp.internal", "10.0.0.5:8080", "xn--bcher-kva.example")


@pytest.mark.parametrize(
    "entry",
    ["", "http://", "my_mcp", "*.internal", "ftp://mcp.internal", "mcp.internal:port"],
    ids=["empty", "no-host", "underscore", "wildcard", "scheme", "port"],
)
def test_an_entry_no_url_can_match_is_refused(entry: str):
    with pytest.raises(ValueError, match="TRUST_ENDPOINTS_FOR_REQUESTS: no URL"):
        parse_trusted_endpoints([entry])


@pytest.mark.parametrize(
    "entry, read_as",
    [
        ("https://mcp.internal", "mcp.internal:443"),
        ("http://mcp.internal", "mcp.internal:80"),
        # The URL check reads a backslash as a slash.
        (r"https:\\mcp.internal", "mcp.internal:443"),
    ],
    ids=["https", "http", "https-with-backslashes"],
)
def test_an_entry_that_names_its_scheme_means_that_schemes_port(
    entry: str, read_as: str
):
    assert parse_trusted_endpoints([entry]) == (read_as,)


@pytest.mark.asyncio
async def test_an_https_entry_does_not_trust_a_plain_http_port(trust):
    """Read as host alone, `https://127.0.0.1` would trust every port on it."""
    trust("https://127.0.0.1")

    _, is_trusted, _ = await validate_url_host("https://127.0.0.1/mcp")
    assert is_trusted
    with pytest.raises(ValueError, match=REFUSED):
        await validate_url_host("http://127.0.0.1:8080/")


@pytest.mark.parametrize(
    "entry, held",
    [
        ("mcp.internal:", "an empty port"),
        ("https://mcp.internal:", "an empty port"),
        ("10.0.0.0/8", "a path"),
        ("mcp.internal/mcp", "a path"),
        ("mcp.internal:8080/", "a path"),
        ("mcp.internal?team=1", "a query"),
        ("mcp.internal#top", "a fragment"),
        ("admin@mcp.internal", "a user name"),
    ],
    ids=[
        "empty-port",
        "scheme-and-empty-port",
        "network",
        "path",
        "slash",
        "query",
        "fragment",
        "user",
    ],
)
def test_an_entry_that_is_not_host_or_host_port_is_refused(entry: str, held: str):
    """The check compares a URL's host and port alone, so it would read each
    of these as more than it says: every port for an empty one, a whole host
    for a path, or one address for a network."""
    with pytest.raises(ValueError, match=f"{re.escape(repr(entry))} has {held}"):
        parse_trusted_endpoints([entry])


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
