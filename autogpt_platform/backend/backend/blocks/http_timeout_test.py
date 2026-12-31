"""What the Send Web Request blocks say of a host that takes too long to answer.

Whoever runs the workflow reads it, and Otto: it says the request timed out and
names the host, never the path, query or user a URL can carry a secret in. It
is a ``ValueError``, as the URL is theirs, so it isn't reported as a fault of
the platform's own.
"""

import asyncio
from urllib.parse import urlsplit

import aiohttp
import pytest
from aiohttp import web

from backend.blocks import http as http_module
from backend.blocks.http import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    SendAuthenticatedWebRequestBlock,
    SendWebRequestBlock,
)
from backend.data.execution import ExecutionContext
from backend.util.exceptions import BlockError, BlockExecutionError
from backend.util.request import Requests
from backend.util.request_body import RequestBodyTimeoutError
from backend.util.request_test_helpers import serve, trust_endpoints

# Far longer than the request may take in these tests, and far shorter than
# a test may take.
ANSWERS_AFTER_SECONDS = 5
TIMES_OUT_AFTER_SECONDS = 0.2


@pytest.fixture
async def slow_server(monkeypatch: pytest.MonkeyPatch):
    """A local server that answers ``/slow`` too late, and ``/moved`` with a
    redirect to it."""

    # aiohttp doesn't cancel a handler when its client hangs up, so the
    # handler is let go at teardown instead of keeping cleanup waiting.
    released = asyncio.Event()

    async def slow(request: web.Request) -> web.Response:
        try:
            await asyncio.wait_for(released.wait(), timeout=ANSWERS_AFTER_SECONDS)
        except asyncio.TimeoutError:
            pass
        return web.Response(text="too late")

    async def moved(request: web.Request) -> web.Response:
        return web.Response(status=302, headers={"Location": "/slow"})

    app = web.Application()
    app.router.add_get("/slow", slow)
    app.router.add_get("/moved", moved)
    runner, base = await serve(app)
    trust_endpoints(monkeypatch, base)
    monkeypatch.setattr(http_module, "REQUEST_TIMEOUT_SECONDS", TIMES_OUT_AFTER_SECONDS)
    try:
        yield base
    finally:
        released.set()
        await runner.cleanup()


def run_block(authenticated: bool, url: str):
    if authenticated:
        # Scoped to the URL's host and port, so its headers are sent.
        address = urlsplit(url)
        credentials = TEST_CREDENTIALS.model_copy(
            update={"host": f"{address.hostname}:{address.port}"}
        )
        return SendAuthenticatedWebRequestBlock().execute(
            {"url": url, "method": "GET", "credentials": TEST_CREDENTIALS_INPUT},
            execution_context=ExecutionContext(),
            credentials=credentials,
        )
    return SendWebRequestBlock().execute(
        {"url": url, "method": "GET"}, execution_context=ExecutionContext()
    )


async def error_of(authenticated: bool, url: str) -> BlockError:
    with pytest.raises(BlockError) as failure:
        async for _ in run_block(authenticated, url):
            pass
    return failure.value


BOTH_BLOCKS = pytest.mark.parametrize(
    "authenticated", [False, True], ids=["plain", "authenticated"]
)


@BOTH_BLOCKS
@pytest.mark.parametrize("path", ["/slow", "/moved"], ids=["asked-for", "redirected"])
async def test_a_host_that_answers_too_late_is_named_and_the_timeout_said(
    slow_server: str, authenticated: bool, path: str
):
    error = await error_of(authenticated, f"{slow_server}{path}")

    assert isinstance(error, BlockExecutionError)
    assert str(error) == (
        f"The request timed out: {slow_server}, or a page it redirected to, "
        f"took longer than {TIMES_OUT_AFTER_SECONDS} seconds to answer."
    )


@BOTH_BLOCKS
async def test_the_error_names_no_path_query_user_or_header(
    slow_server: str, authenticated: bool
):
    host_and_port = slow_server.removeprefix("http://")
    url = f"http://someone:s3cret@{host_and_port}/slow?token=abc123"

    error = str(await error_of(authenticated, url))

    assert f"http://{host_and_port}," in error
    for secret in ("someone", "s3cret", "/slow", "token", "abc123", "test-api-key"):
        assert secret not in error


@pytest.mark.parametrize(
    "timeout",
    [
        aiohttp.ConnectionTimeoutError("Connection timeout to host"),
        RequestBodyTimeoutError(300),
    ],
    ids=["connecting", "reading-the-body-to-send"],
)
async def test_a_timeout_that_says_what_timed_out_keeps_its_words(
    monkeypatch: pytest.MonkeyPatch, timeout: TimeoutError
):
    """Neither is the host taking too long to answer."""

    async def times_out(*args, **kwargs):
        raise timeout

    monkeypatch.setattr(Requests, "request", times_out)

    error = await error_of(False, "https://api.example.com/")

    assert not isinstance(error, ValueError)
    assert str(error) == str(timeout)
