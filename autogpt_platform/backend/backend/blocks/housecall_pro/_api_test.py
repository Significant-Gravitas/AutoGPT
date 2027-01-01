from unittest.mock import Mock, patch

import pytest
from aiohttp import ClientConnectionError
from pydantic import SecretStr

from backend.blocks.housecall_pro._api import (
    HousecallProAPI,
    HousecallProError,
    HousecallProUnavailableError,
    path_id,
)
from backend.blocks.housecall_pro._config import TEST_CREDENTIALS
from backend.blocks.housecall_pro._fake_housecall_test import (
    ADD_CUSTOMER,
    COMPANY,
    CUSTOMER,
    fake_housecall_pro,
    reply,
)
from backend.blocks.housecall_pro._records import Company, CustomerRecord
from backend.sdk import APIKeyCredentials
from backend.util.request import HTTPServerError, UnresolvableHostError

KEY = TEST_CREDENTIALS.api_key.get_secret_value()
NOW = 1_774_300_000


async def read():
    return await HousecallProAPI(TEST_CREDENTIALS).get(Company, "/company")


async def add():
    return await HousecallProAPI(TEST_CREDENTIALS).write(
        CustomerRecord, "POST", "/customers", {"first_name": "Sam"}
    )


@pytest.mark.parametrize("pasted", ["abc123", " abc123\n", "Token abc123"])
async def test_the_key_goes_in_a_token_header_and_is_never_redirected(pasted: str):
    credentials = APIKeyCredentials(provider="housecall_pro", api_key=SecretStr(pasted))
    with fake_housecall_pro() as fake:
        await HousecallProAPI(credentials).get(Company, "/company")
    (call,) = fake.sent(COMPANY)
    assert call["headers"]["Authorization"] == "Token abc123"
    assert call["allow_redirects"] is False
    assert call["timeout"].total == 30


async def test_a_read_is_tried_again_after_a_failure():
    with fake_housecall_pro() as fake:
        fake.on(
            COMPANY,
            reply({}, 503),
            ClientConnectionError(),
            {"time_zone": "US/Pacific"},
        )
        assert (await read()).time_zone == "US/Pacific"
    assert len(fake.sent(COMPANY)) == 3


@pytest.mark.parametrize("reset", ["12", str(NOW + 12)])
async def test_a_throttled_read_waits_until_the_limit_resets(reset: str):
    with (
        fake_housecall_pro() as fake,
        patch("backend.blocks.housecall_pro._api.time", return_value=NOW),
    ):
        throttled = reply({}, 429, {"RateLimit-Reset": reset})
        fake.on(COMPANY, throttled, {"time_zone": "US/Pacific"})
        await read()
    (waited,) = fake.sleep.await_args.args
    assert 12 <= waited <= 13


async def test_a_read_throttled_for_long_gives_up_at_once():
    with fake_housecall_pro() as fake:
        fake.on(COMPANY, reply({}, 429, {"RateLimit-Reset": "55"}))
        with pytest.raises(HousecallProError, match="limiting requests"):
            await read()
    assert len(fake.sent(COMPANY)) == 1
    fake.sleep.assert_not_awaited()


@pytest.mark.parametrize("header", ["", "soon", "-5", "1" * 40])
async def test_an_unreadable_reset_time_falls_back_to_a_short_wait(header: str):
    with fake_housecall_pro() as fake:
        fake.on(
            COMPANY,
            reply({}, 429, {"RateLimit-Reset": header}),
            {"time_zone": "US/Pacific"},
        )
        await read()
    assert fake.sleep.await_args.args[0] < 3


@pytest.mark.parametrize(
    "answer, error",
    [
        (reply({}, 500), HTTPServerError),
        (reply({}, 503), HTTPServerError),
        (reply({}, 408), HTTPServerError),
        (ClientConnectionError(), HousecallProUnavailableError),
        (TimeoutError(), HousecallProUnavailableError),
        (reply(b"<html>"), HTTPServerError),
        (reply(b""), HTTPServerError),
        (reply({"id": None}), HTTPServerError),
    ],
    ids=["500", "503", "408", "dropped", "timeout", "html", "empty", "no id"],
)
async def test_a_change_with_an_unknown_outcome_goes_out_once(
    answer: Mock | Exception, error: type[Exception]
):
    with fake_housecall_pro() as fake:
        fake.on(ADD_CUSTOMER, answer)
        with pytest.raises(error, match="Check Housecall Pro to see whether"):
            await add()
    assert len(fake.sent(ADD_CUSTOMER)) == 1


async def test_a_lookup_goes_on_after_a_failed_name_resolution():
    with fake_housecall_pro() as fake:
        fake.on(COMPANY, UnresolvableHostError("no address"), {"id": "1"})
        await read()
        assert len(fake.sent(COMPANY)) == 2
        fake.on(COMPANY, UnresolvableHostError("no address"))
        with pytest.raises(HousecallProUnavailableError, match="did not answer"):
            await read()


async def test_a_throttled_change_is_not_repeated():
    with fake_housecall_pro() as fake:
        fake.on(ADD_CUSTOMER, reply({}, 429, {"RateLimit-Reset": "1"}), CUSTOMER)
        with pytest.raises(HousecallProError, match="Wait a minute"):
            await add()
    assert len(fake.sent(ADD_CUSTOMER)) == 1


@pytest.mark.parametrize("status", [401, 403])
async def test_a_refused_lookup_explains_the_key_and_the_plan(status: int):
    with fake_housecall_pro() as fake:
        fake.on(COMPANY, reply({"message": "Unauthorized"}, status))
        with pytest.raises(HousecallProError, match="MAX plan") as caught:
            await read()
    assert caught.value.status_code == status
    assert "Read-only" not in str(caught.value)
    assert "API Key Management" in str(caught.value)


@pytest.mark.parametrize("status", [401, 403])
async def test_a_refused_change_says_the_key_may_be_read_only(status: int):
    with fake_housecall_pro() as fake:
        fake.on(ADD_CUSTOMER, reply({"message": "Unauthorized"}, status))
        with pytest.raises(HousecallProError, match="Read-only.*Full access") as caught:
            await add()
    assert caught.value.status_code == status
    assert "MAX plan" in str(caught.value)


@pytest.mark.parametrize(
    "body, reason",
    [
        ({"error": {"message": "customer not found"}}, "customer not found"),
        ({"error": "address is\ninvalid"}, "address is invalid"),
        ({"message": "Zip is invalid"}, "Zip is invalid"),
        ({"errors": {"name": ["is missing", "is short"]}}, "name is missing, is short"),
        (b"<html>secret page</html>", "HTTP 422"),
        ([1], "HTTP 422"),
        ({}, "HTTP 422"),
    ],
)
async def test_a_refusal_gives_the_documented_reason_and_nothing_else(
    body: object, reason: str
):
    with fake_housecall_pro() as fake:
        fake.on(ADD_CUSTOMER, reply(body, 422))
        with pytest.raises(HousecallProError) as caught:
            await add()
    assert str(caught.value) == f"Housecall Pro refused the request: {reason}"


async def test_an_error_never_carries_the_key_or_the_reply():
    private = b'{"time_zone": {"customer": "Sam Patel"}}'
    with fake_housecall_pro() as fake:
        fake.on(COMPANY, reply(private))
        with pytest.raises(HTTPServerError) as caught:
            await read()
    assert "Sam Patel" not in str(caught.value)
    assert KEY not in str(caught.value)


def test_an_id_cannot_point_at_another_path():
    assert path_id(" job_1 ") == "job_1"
    assert path_id("a/../b?c") == "a%2F..%2Fb%3Fc"
    for value in ("..", ".", " "):
        with pytest.raises(ValueError, match="not a Housecall Pro ID"):
            path_id(value)


async def test_a_read_that_never_gets_an_answer_says_so():
    with fake_housecall_pro() as fake:
        fake.on(COMPANY, TimeoutError())
        with pytest.raises(HousecallProUnavailableError, match="Try again in a few"):
            await read()
    assert len(fake.sent(COMPANY)) == 3


async def test_a_reason_that_repeats_the_key_is_shown_without_it():
    key = "0123456789abcdef0123456789abcdef"
    with fake_housecall_pro() as fake:
        body = {"message": f"{key} may not use job_{key}"}
        fake.on(ADD_CUSTOMER, reply(body, 422))
        with pytest.raises(HousecallProError) as caught:
            await add()
    assert str(caught.value).endswith(f"the API key may not use job_{key}")


async def test_a_reason_that_repeats_a_key_of_any_shape_is_shown_without_it():
    with fake_housecall_pro() as fake:
        fake.on(ADD_CUSTOMER, reply({"message": f"Token {KEY} may not"}, 422))
        with pytest.raises(HousecallProError) as caught:
            await add()
    assert str(caught.value).endswith("refused the request: Token the API key may not")
