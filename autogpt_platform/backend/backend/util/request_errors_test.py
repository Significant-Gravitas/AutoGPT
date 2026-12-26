"""What ``Requests`` raises for a connection that fails, and what the log says of
a host. ``blocks/http_unreachable_host_test.py`` reads both through a block."""

import errno
import io
import os
import ssl
from unittest.mock import AsyncMock

import aiohttp
import pytest
from aiohttp.client_reqrep import ConnectionKey

from backend.util.request import Requests, resolve_and_check_blocked
from backend.util.request_test_helpers import resolve_names

SERVICE = ConnectionKey(
    host="service.example",
    port=443,
    is_ssl=True,
    ssl=True,
    proxy=None,
    proxy_auth=None,
    proxy_headers_hash=None,
)
TRIED = "Connect call failed ('10.0.0.7', 443)"


async def raised_for(
    failed: aiohttp.ClientConnectorError, monkeypatch: pytest.MonkeyPatch
) -> aiohttp.ClientConnectorError:
    """What a request raises when aiohttp raises *failed*."""
    monkeypatch.setattr(Requests, "_request", AsyncMock(side_effect=failed))
    with pytest.raises(aiohttp.ClientConnectorError) as raised:
        await Requests().get("https://service.example/")
    return raised.value


@pytest.mark.parametrize(
    "kind",
    [aiohttp.ClientConnectorError, aiohttp.ClientProxyConnectionError],
    ids=["host", "proxy"],
)
@pytest.mark.parametrize(
    "failure, why",
    [
        (OSError(errno.ECONNREFUSED, TRIED), os.strerror(errno.ECONNREFUSED)),
        (OSError(errno.EHOSTUNREACH, TRIED), os.strerror(errno.EHOSTUNREACH)),
        # Two addresses that failed in different ways have no one errno.
        (OSError(f"Multiple exceptions: {TRIED}, {TRIED}"), "Connection failed"),
    ],
    ids=["refused", "unreachable", "mixed"],
)
async def test_a_failed_connection_says_why_but_not_where(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    kind: type[aiohttp.ClientConnectorError],
    failure: OSError,
    why: str,
):
    error = await raised_for(kind(SERVICE, failure), monkeypatch)

    assert type(error) is kind
    assert (
        str(error) == f"Cannot connect to host service.example:443 ssl:default [{why}]"
    )
    assert "10.0.0.7" not in repr(error)
    assert (error.host, error.port) == ("service.example", 443)
    assert error.errno == failure.errno
    assert TRIED in caplog.text


@pytest.mark.parametrize(
    "failed",
    [
        aiohttp.ClientConnectorDNSError(SERVICE, OSError(None, "Name not found")),
        aiohttp.ClientConnectorCertificateError(
            SERVICE, ssl.SSLCertVerificationError(1, "certificate verify failed")
        ),
        aiohttp.ClientConnectorSSLError(SERVICE, ssl.SSLError(1, "wrong version")),
    ],
    ids=["name", "certificate", "tls"],
)
async def test_an_error_that_names_no_address_keeps_its_own_reason(
    monkeypatch: pytest.MonkeyPatch, failed: aiohttp.ClientConnectorError
):
    assert await raised_for(failed, monkeypatch) is failed


@pytest.mark.parametrize("address", ["10.0.0.7", None], ids=["refused", "not-found"])
async def test_a_service_logs_one_line_that_says_what_became_of_a_host(
    monkeypatch: pytest.MonkeyPatch, service_output: io.StringIO, address: str | None
):
    """The SQL and email blocks look a host up as it was typed, so a line break
    in it must not start a new line of the log."""
    host = "db.example\nanother line.example"
    resolve_names(monkeypatch, {host: address} if address else {})

    with pytest.raises(ValueError):
        await resolve_and_check_blocked(host)

    logged = service_output.getvalue().splitlines()
    (line,) = [line for line in logged if "db.example" in line]
    assert "another line" in line
    assert (f"resolves to {address}" if address else "Found no address") in line
