"""What the Send Web Request block's ``error`` says of a host it can't reach.

Whoever runs the workflow reads it, and Otto: it names the host, and never the
address the host resolved to, or whether a refused host exists. The log does.
"""

import logging
import socket

import pytest

from backend.blocks.http import SendWebRequestBlock
from backend.data.execution import ExecutionContext
from backend.util.exceptions import BlockError
from backend.util.request_test_helpers import (
    origins,
    redirect,
    resolve_names,
    trust_endpoints,
)

DIRECTLY_OR_REDIRECTED = pytest.mark.parametrize(
    "redirected", [False, True], ids=["asked-for", "redirected-to"]
)


@pytest.fixture(autouse=True)
def info_log(caplog: pytest.LogCaptureFixture) -> None:
    """The log at the level a service runs at."""
    caplog.set_level(logging.INFO, "backend.util.request")


async def error_of(
    url: str, redirected: bool, monkeypatch: pytest.MonkeyPatch, *trusted: str
) -> str:
    """The block's error for *url*, or for a page elsewhere that redirects to
    it. The executor outputs the text of the error that a block's run raises."""
    async with origins() as (elsewhere, _, _):
        elsewhere.routes["/moved"] = redirect(302, url)
        trust_endpoints(monkeypatch, elsewhere.base, *trusted)
        asked_for = f"{elsewhere.base}/moved" if redirected else url
        with pytest.raises(BlockError) as failure:
            async for _ in SendWebRequestBlock().execute(
                {"url": asked_for, "method": "GET"},
                execution_context=ExecutionContext(),
            ):
                pass
    return str(failure.value)


@DIRECTLY_OR_REDIRECTED
@pytest.mark.parametrize(
    "host, logged",
    [
        ("intranet.example", "'intranet.example': it resolves to 10.0.0.7"),
        ("typo.example", "no address for 'typo.example'"),
    ],
    ids=["refused", "not-found"],
)
async def test_a_refused_host_reads_as_one_that_does_not_exist(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    host: str,
    logged: str,
    redirected: bool,
):
    resolve_names(monkeypatch, {"intranet.example": "10.0.0.7"})

    error = await error_of(f"http://{host}/status", redirected, monkeypatch)

    assert error == (
        f"{host} could not be found, or is on a private network, "
        "which is not allowed."
    )
    assert logged in caplog.text


@DIRECTLY_OR_REDIRECTED
async def test_a_trusted_host_that_is_down_is_named_without_its_address(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, redirected: bool
):
    """The operator trusts the host, so the URL check lets a private one through."""
    resolve_names(monkeypatch, {"service.example": "127.0.0.1"})
    # Bound but not listening, so a connection to it is refused.
    with socket.socket() as down:
        down.bind(("127.0.0.1", 0))
        service = f"service.example:{down.getsockname()[1]}"
        error = await error_of(f"http://{service}/", redirected, monkeypatch, service)

    assert error == f"Cannot connect to host {service} ssl:default [Connection refused]"
    assert "Connect call failed ('127.0.0.1'" in caplog.text


async def test_the_log_names_the_setting_that_allows_a_host_of_your_own(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    """The error can't: only the person who hosts AutoGPT can change it."""
    resolve_names(monkeypatch, {"intranet.example": "10.0.0.7"})

    error = await error_of("http://intranet.example/", False, monkeypatch)

    assert "TRUST_ENDPOINTS_FOR_REQUESTS" in caplog.text
    assert "TRUST_ENDPOINTS_FOR_REQUESTS" not in error
