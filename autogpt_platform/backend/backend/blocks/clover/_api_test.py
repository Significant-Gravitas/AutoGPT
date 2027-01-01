"""Clover's transport: which host a token goes to, retries, and error wording."""

import pytest
from aiohttp import ClientError
from pydantic import BaseModel

from backend.blocks.clover._api import (
    CHECK_BEFORE_RETRY,
    MAX_ATTEMPTS,
    CloverAPI,
    CloverError,
    CloverUnavailableError,
    path_id,
)
from backend.blocks.clover._config import TEST_CREDENTIALS
from backend.blocks.clover._fake_clover_test import fake_clover, reply
from backend.blocks.clover._regions import SANDBOX, account_server
from backend.copilot.tools.utils import credential_rejection_status
from backend.util.request import HTTPServerError, UnresolvableHostError

READ = "GET /things"
WRITE = "POST /things"
MERCHANT = "GET "


class Thing(BaseModel):
    name: str


@pytest.fixture
def clover():
    with fake_clover() as fake:
        fake.on(MERCHANT, {"id": "MOCKMERCHANT1"})
        yield fake


async def read() -> Thing:
    return await CloverAPI(TEST_CREDENTIALS).get(Thing, "/things", [("a", "b")])


async def write() -> Thing:
    return await CloverAPI(TEST_CREDENTIALS).write(
        Thing, "/things", {"name": "x"}, advice="Check the name."
    )


async def test_a_request_carries_the_token_and_never_follows_a_redirect(clover):
    clover.on(READ, {"name": "x"})

    assert await read() == Thing(name="x")

    (call,) = clover.sent(READ)
    assert call["headers"]["Authorization"] == "Bearer mock-clover-access-token"
    assert call["params"] == [("a", "b")]
    assert call["allow_redirects"] is False
    assert call["timeout"].total == 30


@pytest.mark.parametrize(
    "server, host",
    [
        ("www.clover.com", "api.clover.com"),
        ("www.eu.clover.com", "api.eu.clover.com"),
        ("www.la.clover.com", "api.la.clover.com"),
    ],
)
def test_a_connection_keeps_to_its_own_region(clover, server, host):
    credentials = TEST_CREDENTIALS.model_copy(
        update={"metadata": {"server": server, "merchant_id": "M1"}}
    )

    assert CloverAPI(credentials)._base == f"https://{host}/v3/merchants/M1"


@pytest.mark.parametrize(
    "flag, made_on",
    [
        ("true", "www.clover.com"),
        ("true", "www.eu.clover.com"),
        ("", SANDBOX),
        ("", "clover.example"),
        ("", None),
    ],
)
def test_a_token_is_never_sent_to_another_environment(
    clover, monkeypatch, flag, made_on
):
    monkeypatch.setenv("CLOVER_USE_SANDBOX", flag)
    credentials = TEST_CREDENTIALS.model_copy(
        update={"metadata": {"server": made_on, "merchant_id": "M1"}}
    )

    with pytest.raises(CloverError, match="different Clover environment") as error:
        CloverAPI(credentials)

    assert credential_rejection_status(error.value) == 401


@pytest.mark.parametrize(
    "typed, server",
    [
        ("", "www.clover.com"),
        ("  clover.com ", "www.clover.com"),
        ("https://www.clover.com/dashboard/m/ABC", "www.clover.com"),
        ("www.eu.clover.com", "www.eu.clover.com"),
        ("https://eu.clover.com/home", "www.eu.clover.com"),
        ("LA.clover.com", "www.la.clover.com"),
    ],
)
def test_a_business_names_its_region_by_its_dashboard_address(
    monkeypatch, typed, server
):
    monkeypatch.setenv("CLOVER_USE_SANDBOX", "false")
    assert account_server(typed) == server
    # The sign-in callback checks what the login stored by the same rule.
    assert account_server(server) == server


@pytest.mark.parametrize(
    "typed",
    [
        "example.com",
        "www.clover.com.example.com",
        "https://www.clover.com@example.com",
        "evil.clover.com",
        "https://",
        "http://[",
        SANDBOX,
    ],
)
def test_any_other_address_is_refused(monkeypatch, typed):
    monkeypatch.setenv("CLOVER_USE_SANDBOX", "false")
    with pytest.raises(ValueError, match="www.eu.clover.com"):
        account_server(typed)


def test_with_sandbox_keys_every_sign_in_goes_to_the_sandbox(monkeypatch):
    monkeypatch.setenv("CLOVER_USE_SANDBOX", "true")
    assert {account_server(typed) for typed in ("", "eu.clover.com", SANDBOX)} == {
        SANDBOX
    }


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
async def test_a_failed_read_is_tried_again(clover, first):
    clover.on(READ, first, {"name": "second time"})

    assert await read() == Thing(name="second time")

    clover.sleep.assert_awaited_once()


async def test_a_read_waits_as_long_as_clover_asks(clover):
    clover.on(READ, reply({}, 429, {"retry-after": "21"}), {"name": "x"})

    await read()

    clover.sleep.assert_awaited_once_with(21)


@pytest.mark.parametrize("header", ["9" * 5000, "soon", "-1"])
async def test_a_wait_that_makes_no_sense_becomes_a_short_one(clover, header):
    clover.on(READ, reply({}, 429, {"retry-after": header}), {"name": "x"})

    await read()

    assert 1 <= clover.sleep.await_args.args[0] <= 2


async def test_a_long_wait_is_left_to_the_next_run(clover):
    clover.on(READ, reply({}, 429, {"retry-after": "600"}))

    with pytest.raises(CloverError, match="limiting requests"):
        await read()

    assert len(clover.sent(READ)) == 1
    clover.sleep.assert_not_awaited()


async def test_a_read_that_keeps_failing_can_simply_be_run_again(clover):
    clover.on(READ, reply(b"<html>secret</html>", 502))

    with pytest.raises(HTTPServerError, match="Try again in a few minutes") as raised:
        await read()

    assert len(clover.sent(READ)) == MAX_ATTEMPTS
    assert "secret" not in str(raised.value)


@pytest.mark.parametrize(
    "answer, error",
    [
        (TimeoutError(), CloverUnavailableError),
        (reply({}, 502), HTTPServerError),
        (reply(b"not json"), HTTPServerError),
    ],
)
async def test_a_write_clover_never_confirms_goes_out_once(clover, answer, error):
    clover.on(WRITE, answer)

    with pytest.raises(error, match=CHECK_BEFORE_RETRY):
        await write()

    assert len(clover.sent(WRITE)) == 1


async def test_a_plainly_refused_write_says_what_to_correct(clover):
    clover.on(WRITE, reply({"message": "token=secret"}, 400))

    with pytest.raises(CloverError) as raised:
        await write()

    assert str(raised.value) == (
        "Clover refused the request (HTTP 400). Check the name."
    )


@pytest.mark.parametrize(
    "status, wording",
    [(403, "plan may not include"), (404, "no record with that ID"), (400, "HTTP 400")],
)
async def test_refusals_are_worded_for_the_owner(clover, status, wording):
    clover.on(READ, reply({"message": "raw text"}, status))

    with pytest.raises(CloverError, match=wording) as raised:
        await read()

    assert raised.value.status_code == status
    assert "raw text" not in str(raised.value)


async def test_a_missing_permission_does_not_ask_for_a_reconnect(clover):
    """Clover answers 401 to that as well, so the business itself is asked for."""
    clover.on(READ, reply({"message": "401 Unauthorized"}, 401))

    with pytest.raises(CloverError, match="plan may not include") as raised:
        await read()

    assert credential_rejection_status(raised.value) is None


@pytest.mark.parametrize("call, route", [(read, READ), (write, WRITE)])
async def test_a_dead_connection_asks_for_a_reconnect(clover, call, route):
    clover.on(route, reply(b"401 Unauthorized", 401))
    clover.on(MERCHANT, reply(b"401 Unauthorized", 401))

    with pytest.raises(CloverError, match="Connect Clover again") as raised:
        await call()

    assert credential_rejection_status(raised.value) == 401


@pytest.mark.parametrize("probe", [TimeoutError(), reply({}, 503), reply({}, 429)])
async def test_a_connection_is_not_called_dead_when_clover_cannot_say(clover, probe):
    clover.on(READ, reply({"message": "401 Unauthorized"}, 401))
    clover.on(MERCHANT, probe)

    with pytest.raises(HTTPServerError, match="Nothing was changed") as raised:
        await read()

    assert credential_rejection_status(raised.value) is None


async def test_an_unreadable_reply_does_not_quote_customer_details(clover):
    clover.on(READ, {"name": {"email": "sam@example.com"}})

    with pytest.raises(HTTPServerError) as raised:
        await read()

    assert "sam@example.com" not in str(raised.value)
    assert raised.value.__cause__ is None


@pytest.mark.parametrize("value", ["", " ", ".", "..", "A/B", "A?b=c"])
def test_an_id_that_would_change_the_path_is_refused(value):
    with pytest.raises(ValueError, match="not a Clover ID"):
        path_id(value)
