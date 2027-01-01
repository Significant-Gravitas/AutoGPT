"""Square's transport: which host a token goes to, retries, and error wording."""

import pytest
from aiohttp import ClientError
from pydantic import BaseModel

from backend.blocks.square._api import (
    API_VERSION,
    CHECK_BEFORE_RETRY,
    MAX_ATTEMPTS,
    SquareAPI,
    SquareError,
    SquareUnavailableError,
    path_id,
    run_key,
)
from backend.blocks.square._config import TEST_CREDENTIALS
from backend.blocks.square._fake_square_test import fake_square, refusal, reply
from backend.copilot.tools.utils import credential_rejection_status
from backend.util.request import HTTPServerError

READ = "GET /v2/things"
WRITE = "POST /v2/things"


class Thing(BaseModel):
    name: str


@pytest.fixture
def square():
    with fake_square() as fake:
        yield fake


async def read() -> Thing:
    return await SquareAPI(TEST_CREDENTIALS).get(Thing, "/v2/things", {"a": "b"})


async def write() -> Thing:
    return await SquareAPI(TEST_CREDENTIALS).write(
        Thing, "/v2/things", {"name": "x"}, "key-1"
    )


async def test_a_request_names_the_version_and_never_follows_a_redirect(square):
    square.on(READ, {"name": "x"})

    assert await read() == Thing(name="x")

    (call,) = square.sent(READ)
    assert call["headers"] == {
        "Authorization": "Bearer mock-square-access-token",
        "Content-Type": "application/json",
        "Square-Version": API_VERSION,
    }
    assert call["params"] == {"a": "b"}
    assert call["allow_redirects"] is False
    assert call["timeout"].total == 30


@pytest.mark.parametrize("flag, made_on", [("true", "production"), ("", "sandbox")])
async def test_a_token_is_never_sent_to_the_other_environment(
    square, monkeypatch, flag, made_on
):
    monkeypatch.setenv("SQUARE_USE_SANDBOX", flag)
    credentials = TEST_CREDENTIALS.model_copy(
        update={"metadata": {"environment": made_on, "merchant_id": "m"}}
    )

    with pytest.raises(SquareError, match="different Square environment") as error:
        SquareAPI(credentials)

    assert credential_rejection_status(error.value) == 401
    assert square.calls == []


@pytest.mark.parametrize(
    "first", [ClientError(), TimeoutError(), reply({}, 503), reply({}, 429)]
)
async def test_a_write_with_a_lost_reply_is_repeated_under_the_same_key(square, first):
    square.on(WRITE, first, {"name": "made once"})

    assert await write() == Thing(name="made once")

    assert [call["json"] for call in square.sent(WRITE)] == [
        {"name": "x", "idempotency_key": "key-1"}
    ] * 2
    square.sleep.assert_awaited_once()


@pytest.mark.parametrize(
    "answer, error",
    [
        (TimeoutError(), SquareUnavailableError),
        (reply(b"<html>secret</html>", 502), HTTPServerError),
    ],
)
async def test_a_write_square_never_confirms_says_to_check_first(square, answer, error):
    square.on(WRITE, answer)

    with pytest.raises(error, match=CHECK_BEFORE_RETRY) as raised:
        await write()

    assert len(square.sent(WRITE)) == MAX_ATTEMPTS
    assert "secret" not in str(raised.value)


async def test_a_refusal_after_a_lost_reply_still_says_to_check(square):
    square.on(WRITE, TimeoutError(), refusal("BAD_REQUEST", "Not a draft"))

    with pytest.raises(SquareError, match=CHECK_BEFORE_RETRY):
        await write()


async def test_a_plainly_refused_write_does_not_say_to_check(square):
    square.on(WRITE, refusal("BAD_REQUEST", "Cash App is not supported here"))

    with pytest.raises(SquareError) as raised:
        await write()

    assert str(raised.value) == (
        "Square refused the request: Cash App is not supported here"
    )
    assert len(square.sent(WRITE)) == 1


async def test_a_failed_read_can_simply_be_tried_again(square):
    square.on(READ, reply({}, 500))

    with pytest.raises(HTTPServerError, match="Try again in a few minutes"):
        await read()


@pytest.mark.parametrize(
    "status, code, wording",
    [
        (401, "ACCESS_TOKEN_REVOKED", "Connect Square again"),
        (403, "INSUFFICIENT_SCOPES", "does not have permission"),
        (403, "FORBIDDEN", "may not be allowed"),
        (404, "NOT_FOUND", "no record with that ID"),
        (429, "RATE_LIMITED", "limiting requests"),
        (400, "INVALID_CURSOR", "five minutes"),
    ],
)
async def test_refusals_are_worded_for_the_owner(square, status, code, wording):
    square.on(READ, refusal(code, "raw text for developers", status))

    with pytest.raises(SquareError, match=wording) as raised:
        await read()

    assert (raised.value.status_code, raised.value.code) == (status, code)
    assert "raw text" not in str(raised.value)


async def test_only_a_dead_connection_asks_for_a_reconnect(square):
    square.on(READ, refusal("UNAUTHORIZED", status=401))
    with pytest.raises(SquareError) as dead:
        await read()
    square.on(READ, refusal("FORBIDDEN", status=403))
    with pytest.raises(SquareError) as forbidden:
        await read()

    assert credential_rejection_status(dead.value) == 401
    assert credential_rejection_status(forbidden.value) is None


async def test_an_unreadable_refusal_is_not_quoted(square):
    square.on(READ, reply(b"<html>token=secret</html>", 400))

    with pytest.raises(SquareError) as raised:
        await read()

    assert str(raised.value) == "Square refused the request: HTTP 400"


async def test_an_unreadable_reply_does_not_quote_customer_details(square):
    square.on(READ, reply({"name": {"email": "sam@example.com"}}))

    with pytest.raises(HTTPServerError) as raised:
        await read()

    assert "sam@example.com" not in str(raised.value)
    assert raised.value.__cause__ is None


@pytest.mark.parametrize("value", ["", " ", ".", ".."])
def test_an_id_that_would_change_the_path_is_refused(value):
    with pytest.raises(ValueError, match="not a Square ID"):
        path_id(value)


def test_an_id_stays_one_path_segment():
    assert path_id(" inv:0-Ch/../x ") == "inv:0-Ch%2F..%2Fx"


def test_a_run_keeps_its_key_and_no_two_runs_or_steps_share_one():
    other = TEST_CREDENTIALS.model_copy(update={"metadata": {"merchant_id": "other"}})
    keys = [
        run_key(TEST_CREDENTIALS, "run-1", "order"),
        run_key(TEST_CREDENTIALS, "run-1", "invoice"),
        run_key(TEST_CREDENTIALS, "run-2", "order"),
        run_key(other, "run-1", "order"),
        run_key(TEST_CREDENTIALS, "", "order"),
        run_key(TEST_CREDENTIALS, "", "order"),
    ]

    assert run_key(TEST_CREDENTIALS, "run-1", "order") == keys[0]
    assert len(set(keys)) == len(keys)
    # CreateInvoice and PublishInvoice take at most 128 characters.
    assert all(len(key) <= 128 for key in keys)
