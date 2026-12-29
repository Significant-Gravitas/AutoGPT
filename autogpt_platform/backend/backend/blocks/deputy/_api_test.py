"""Deputy's transport: which host a token goes to, retries, and error wording."""

import pytest
from aiohttp import ClientError
from pydantic import BaseModel

from backend.blocks.deputy._api import (
    CHECK_BEFORE_RETRY,
    MAX_ATTEMPTS,
    DeputyAPI,
    DeputyError,
    DeputyUnavailableError,
    account_host,
)
from backend.blocks.deputy._config import TEST_CREDENTIALS
from backend.blocks.deputy._fake_deputy_test import fake_deputy, refusal, reply
from backend.copilot.tools.utils import credential_rejection_status
from backend.util.request import HTTPServerError, UnresolvableHostError

READ = "GET /v1/thing"
WRITE = "POST /v1/thing"


class Thing(BaseModel):
    name: str


@pytest.fixture
def deputy():
    with fake_deputy() as fake:
        yield fake


async def read() -> Thing:
    return await DeputyAPI(TEST_CREDENTIALS).get(Thing, "/v1/thing")


async def write() -> Thing:
    return await DeputyAPI(TEST_CREDENTIALS).write(Thing, "/v1/thing", {"a": 1})


@pytest.mark.parametrize(
    "endpoint, host",
    [
        ("simonssambos.au.deputy.com", "simonssambos.au.deputy.com"),
        ("https://Simons-Sambos.na.deputy.com/", "simons-sambos.na.deputy.com"),
        ("862e8927033251.uk.deputy.com", "862e8927033251.uk.deputy.com"),
        ("simonssambos.deputy.com", "simonssambos.deputy.com"),
    ],
)
def test_an_account_address_is_read_with_or_without_its_scheme(endpoint, host):
    assert account_host(endpoint) == host


@pytest.mark.parametrize(
    "endpoint",
    [
        "",
        "deputy.com",
        "evil.com",
        "evildeputy.com",
        "cafe.na.deputy.com.evil.com",
        "cafe.na.deputy.com@evil.com",
        "evil.com/cafe.na.deputy.com",
        "evil.com#.na.deputy.com",
        "evil.com?.deputy.com",
        "evil.com\\.na.deputy.com",
        "http://cafe.na.deputy.com",
        "cafe.na.deputy.com:8443",
        "cafe.na.deputy.com/path",
        "cafe.na.deputy.com\n.evil.com",
        "a.b.na.deputy.com",
        "once.deputy.com",
        "www.deputy.com",
        "127.0.0.1",
    ],
)
def test_an_address_that_is_not_a_deputy_account_is_refused(endpoint):
    with pytest.raises(ValueError, match="not the address"):
        account_host(endpoint)


@pytest.mark.parametrize("metadata", [{}, {"endpoint": "cafe.deputy.com.evil.com"}])
def test_a_connection_without_a_real_address_asks_for_a_reconnect(metadata):
    credentials = TEST_CREDENTIALS.model_copy(update={"metadata": metadata})

    with pytest.raises(DeputyError, match="Connect Deputy again") as raised:
        DeputyAPI(credentials)

    assert credential_rejection_status(raised.value) == 401


async def test_a_request_carries_the_token_and_never_follows_a_redirect(deputy):
    deputy.on(READ, {"name": "x"})

    assert await read() == Thing(name="x")

    (call,) = deputy.sent(READ)
    assert call["headers"]["Authorization"] == "Bearer mock-deputy-access-token"
    assert call["allow_redirects"] is False
    assert call["timeout"].total == 30


@pytest.mark.parametrize(
    "first",
    [
        ClientError(),
        TimeoutError(),
        UnresolvableHostError(),
        reply({}, 503),
        reply({}, 429),
    ],
)
async def test_a_read_is_tried_again_after_a_passing_failure(deputy, first):
    deputy.on(READ, first, {"name": "x"})

    assert await read() == Thing(name="x")

    deputy.sleep.assert_awaited_once()


async def test_a_read_gives_up_after_a_few_tries(deputy):
    deputy.on(READ, reply({}, 500))

    with pytest.raises(HTTPServerError, match="Try again in a few minutes"):
        await read()

    assert len(deputy.sent(READ)) == MAX_ATTEMPTS


@pytest.mark.parametrize(
    "answer, error",
    [
        (TimeoutError(), DeputyUnavailableError),
        (ClientError(), DeputyUnavailableError),
        (reply(b"<html>secret</html>", 502), HTTPServerError),
        (reply({}, 408), HTTPServerError),
        (reply(b"", 200), HTTPServerError),
    ],
)
async def test_a_change_of_unknown_outcome_is_sent_once(deputy, answer, error):
    deputy.on(WRITE, answer)

    with pytest.raises(error, match=CHECK_BEFORE_RETRY) as raised:
        await write()

    assert len(deputy.sent(WRITE)) == 1
    assert "secret" not in str(raised.value)


async def test_a_refused_change_says_why_and_not_to_check(deputy):
    deputy.on(WRITE, refusal("Shift  overlaps\nanother"))

    with pytest.raises(DeputyError) as raised:
        await write()

    assert str(raised.value) == ("Deputy refused the request: Shift overlaps another")


@pytest.mark.parametrize(
    "status, wording",
    [
        (401, "Connect Deputy again"),
        (403, "access level"),
        (429, "limiting requests"),
    ],
)
async def test_refusals_are_worded_for_the_owner(deputy, status, wording):
    deputy.on(READ, refusal("raw text for developers", status))

    with pytest.raises(DeputyError, match=wording) as raised:
        await read()

    assert raised.value.status_code == status
    assert "raw text" not in str(raised.value)


async def test_only_a_dead_connection_asks_for_a_reconnect(deputy):
    deputy.on(READ, refusal("Unauthorized", 401))
    with pytest.raises(DeputyError) as dead:
        await read()
    deputy.on(READ, refusal("Forbidden", 403))
    with pytest.raises(DeputyError) as forbidden:
        await read()

    assert credential_rejection_status(dead.value) == 401
    assert credential_rejection_status(forbidden.value) is None


@pytest.mark.parametrize("status", [302, 400])
async def test_an_unexpected_page_is_not_quoted(deputy, status):
    deputy.on(READ, reply(b"<html>token=secret</html>", status))

    with pytest.raises(DeputyError) as raised:
        await read()

    assert str(raised.value) == f"Deputy refused the request: HTTP {status}"


async def test_an_unreadable_reply_does_not_quote_staff_details(deputy):
    deputy.on(READ, {"name": {"email": "linda@example.com"}})

    with pytest.raises(HTTPServerError) as raised:
        await read()

    assert "linda@example.com" not in str(raised.value)
    assert raised.value.__cause__ is None
