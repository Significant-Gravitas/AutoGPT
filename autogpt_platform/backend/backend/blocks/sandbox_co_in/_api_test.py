"""Signing in with a key and secret, and what each refusal tells the user."""

import pytest
from aiohttp import ClientConnectionError, ServerTimeoutError
from pydantic import SecretStr

from backend.blocks.sandbox_co_in._api import SandboxAPI
from backend.blocks.sandbox_co_in._config import TEST_CREDENTIALS
from backend.blocks.sandbox_co_in._errors import SandboxError
from backend.blocks.sandbox_co_in._fake_sandbox_test import (
    LIVE_CREDENTIALS,
    LIVE_HOST,
    SIGN_IN,
    TOKEN,
    TRANSACTION_ID,
    envelope,
    fake_sandbox,
    refusal,
    reply,
)
from backend.sdk import UserPasswordCredentials
from backend.util.request import HTTPServerError, UnresolvableHostError

SEARCH = "POST /gst/compliance/public/gstin/search"
KEY = TEST_CREDENTIALS.username.get_secret_value()
SECRET = TEST_CREDENTIALS.password.get_secret_value()
LIVE_KEY = LIVE_CREDENTIALS.username.get_secret_value()
LIVE_SECRET = LIVE_CREDENTIALS.password.get_secret_value()


async def search(api: SandboxAPI | None = None, cached: bool = False) -> object:
    return await (api or SandboxAPI(TEST_CREDENTIALS)).post(
        "/gst/compliance/public/gstin/search", {"gstin": "X"}, cached=cached
    )


async def test_the_key_and_secret_buy_a_token_that_goes_without_bearer():
    with fake_sandbox() as sandbox:
        sandbox.on(SEARCH, envelope({"status_cd": "1"}))
        assert await search() == {"status_cd": "1"}

    signed_in = sandbox.only(SIGN_IN)["headers"]
    assert (signed_in["x-api-key"], signed_in["x-api-secret"]) == (KEY, SECRET)
    called = sandbox.only(SEARCH)["headers"]
    assert called["authorization"] == TOKEN
    assert called["x-api-key"] == KEY
    # The secret only ever goes to /authenticate.
    assert "x-api-secret" not in called
    assert signed_in["x-api-version"] == called["x-api-version"] == "1.0"


async def test_a_live_key_goes_to_production_and_signs_in_once_per_run():
    with fake_sandbox(LIVE_HOST) as sandbox:
        sandbox.on(SEARCH, envelope({}))
        api = SandboxAPI(LIVE_CREDENTIALS)
        await search(api)
        await search(api)
    assert len(sandbox.sent(SIGN_IN)) == 1
    assert len(sandbox.sent(SEARCH)) == 2


@pytest.mark.parametrize("cached", [False, True])
async def test_a_cached_answer_is_asked_for_only_when_accepted(cached: bool):
    with fake_sandbox() as sandbox:
        sandbox.on(SEARCH, envelope({}))
        await search(cached=cached)
    headers = sandbox.only(SEARCH)["headers"]
    assert headers.get("x-accept-cache") == ("true" if cached else None)


@pytest.mark.parametrize("status", [401, 403])
async def test_a_refused_key_and_secret_offer_a_reconnect(status: int):
    with fake_sandbox() as sandbox:
        sandbox.on(SIGN_IN, reply(refusal(status, "Invalid API key or secret"), status))
        with pytest.raises(SandboxError) as refused:
            await search()
    assert refused.value.status_code == 401
    assert "did not accept this API key and secret" in str(refused.value)
    assert "(Sandbox said: Invalid API key or secret)" in str(refused.value)
    assert sandbox.sent(SEARCH) == []


async def test_nothing_sandbox_echoes_back_reaches_the_error():
    echoed = f"Bad key {KEY} with {SECRET}; also key_live_other9 and {TOKEN}"
    with fake_sandbox() as sandbox:
        sandbox.on(SIGN_IN, reply(refusal(401, echoed), 401))
        with pytest.raises(SandboxError) as refused:
            await search()
    message = str(refused.value)
    for secret in (KEY, SECRET, "key_live_other9", TOKEN, "eyJ"):
        assert secret not in message
    assert "Bad key [hidden] with [hidden]" in message


async def test_the_issued_token_is_hidden_when_echoed():
    # Not shaped like a JWT, so only the token itself, not a pattern, hides it.
    issued = "opaque-token-42"
    with fake_sandbox() as sandbox:
        sandbox.on(SIGN_IN, envelope({"access_token": issued}))
        sandbox.on(SEARCH, reply(refusal(403, f"token {issued} has no credits"), 403))
        with pytest.raises(SandboxError) as refused:
            await search()
    assert sandbox.only(SEARCH)["headers"]["authorization"] == issued
    assert issued not in str(refused.value)
    assert "(Sandbox said: token [hidden] has no credits)" in str(refused.value)


@pytest.mark.parametrize(
    ("key", "secret", "echoed", "shown"),
    [
        # A secret in a shape no pattern knows, which Sandbox still accepts.
        (
            "key_live_abc123",
            "s3cr3t-Value_9",
            "secret s3cr3t-Value_9 is wrong",
            "secret [hidden] is wrong",
        ),
        # A key run into the word before it, where no pattern sees it start.
        (
            "key_live_abc123",
            "secret_live_def456",
            "apikey_live_abc123 is wrong",
            "api[hidden] is wrong",
        ),
    ],
    ids=["secret", "key"],
)
async def test_the_key_and_secret_are_hidden_whatever_their_shape(
    key: str, secret: str, echoed: str, shown: str
):
    credentials = UserPasswordCredentials(
        provider="sandbox_co_in",
        username=SecretStr(key),
        password=SecretStr(secret),
        title="Sandbox",
    )
    with fake_sandbox(LIVE_HOST) as sandbox:
        sandbox.on(SIGN_IN, reply(refusal(401, echoed), 401))
        with pytest.raises(SandboxError) as refused:
            await search(SandboxAPI(credentials))
    message = str(refused.value)
    assert f"(Sandbox said: {shown})" in message
    assert key not in message and secret not in message


async def test_a_body_that_is_not_sandboxs_error_is_never_quoted():
    with fake_sandbox() as sandbox:
        sandbox.on(SIGN_IN, reply(f"<html>{SECRET}</html>".encode(), 403))
        with pytest.raises(SandboxError) as refused:
            await search()
    assert SECRET not in str(refused.value)
    assert "Sandbox said" not in str(refused.value)


@pytest.mark.parametrize(
    "answer",
    [
        envelope({}),
        envelope({"access_token": ""}),
        envelope({"access_token": "two words"}),
        reply(b"not json"),
    ],
)
async def test_a_sign_in_without_a_usable_token_is_sandboxs_fault(answer: object):
    with fake_sandbox() as sandbox:
        sandbox.on(SIGN_IN, answer)
        with pytest.raises(HTTPServerError) as failed:
            await search()
    assert failed.value.status_code == 502
    assert "sent no access token" in str(failed.value)


@pytest.mark.parametrize(
    ("failure", "status"),
    [
        (TimeoutError(), 504),
        (ServerTimeoutError("slow"), 504),
        (ClientConnectionError("refused"), 502),
        (UnresolvableHostError("x"), 502),
        (ConnectionResetError(), 502),
    ],
    ids=["timeout", "aiohttp timeout", "refused", "no address", "reset"],
)
async def test_no_answer_is_sandboxs_fault(failure: Exception, status: int):
    with fake_sandbox() as sandbox:
        sandbox.on(SIGN_IN, failure)
        with pytest.raises(HTTPServerError, match="did not answer") as failed:
            await search()
    assert failed.value.status_code == status
    assert not isinstance(failed.value, ValueError)


async def test_a_call_that_gets_no_answer_is_not_sent_again():
    with fake_sandbox() as sandbox:
        sandbox.on(SEARCH, ClientConnectionError("reset"))
        with pytest.raises(HTTPServerError, match="did not answer") as failed:
            await search()
    assert failed.value.status_code == 502
    assert len(sandbox.sent(SEARCH)) == 1


@pytest.mark.parametrize(
    ("status", "message", "error", "says"),
    [
        (403, "Insufficient credits", SandboxError, "out of wallet credits"),
        (401, "Unauthorized", SandboxError, "Connect Sandbox again"),
        (429, "Too many requests", SandboxError, "25 a minute with test keys"),
        (503, "Source Unavailable", HTTPServerError, "government system"),
        (500, "Internal Server Error", HTTPServerError, "failed (HTTP 500)"),
    ],
)
async def test_each_refusal_says_what_to_do(
    status: int, message: str, error: type[Exception], says: str
):
    with fake_sandbox() as sandbox:
        sandbox.on(SEARCH, reply(refusal(status, message), status))
        with pytest.raises(error) as refused:
            await search()
    assert says in str(refused.value)


@pytest.mark.parametrize(
    ("status", "error"),
    [
        (403, SandboxError),
        (422, SandboxError),
        (503, HTTPServerError),
        (500, HTTPServerError),
    ],
)
async def test_a_refusal_support_would_ask_about_names_the_transaction(
    status: int, error: type[Exception]
):
    with fake_sandbox() as sandbox:
        sandbox.on(SEARCH, reply(refusal(status, "x"), status))
        with pytest.raises(error) as refused:
            await search()
    assert TRANSACTION_ID in str(refused.value)


async def test_a_test_key_is_told_it_only_gets_the_documented_examples():
    with fake_sandbox() as sandbox:
        sandbox.on(SEARCH, reply(refusal(422, "Invalid GSTIN pattern"), 422))
        with pytest.raises(SandboxError) as refused:
            await search()
    assert "(Sandbox said: Invalid GSTIN pattern)" in str(refused.value)
    assert "Test keys only get answers for the example requests" in str(refused.value)
    assert refused.value.status_code == 422


async def test_a_live_key_is_not_told_about_test_keys():
    echoed = f"Invalid GSTIN pattern for {LIVE_KEY} and {LIVE_SECRET}"
    with fake_sandbox(LIVE_HOST) as sandbox:
        sandbox.on(SEARCH, reply(refusal(422, echoed), 422))
        with pytest.raises(SandboxError) as refused:
            await search(SandboxAPI(LIVE_CREDENTIALS))
    message = str(refused.value)
    assert "Test keys" not in message
    assert "(Sandbox said: Invalid GSTIN pattern for [hidden] and [hidden])" in message
    for secret in (LIVE_KEY, LIVE_SECRET):
        assert secret not in message


async def test_an_unreadable_answer_is_not_quoted():
    with fake_sandbox() as sandbox:
        sandbox.on(SEARCH, reply(b"{not json " + SECRET.encode()))
        with pytest.raises(HTTPServerError, match="could not be read") as failed:
            await search()
    assert SECRET not in str(failed.value)
