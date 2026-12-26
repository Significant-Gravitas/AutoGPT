"""Jobber's GraphQL transport and its error handling, against a mocked HTTP layer."""

import logging
from unittest.mock import AsyncMock, Mock, patch

import pytest

from backend.blocks.jobber._api import (
    API_VERSION,
    GRAPHQL_URL,
    MAX_ATTEMPTS,
    JobberAPI,
    JobberError,
    JobberUnavailableError,
)
from backend.copilot.tools.utils import credential_rejection_status
from backend.sdk import SecretStr
from backend.util import json
from backend.util.request import AUTH_STATUS_CODES, HTTPServerError

QUERY = "query { account { id name } }"
MUTATION = "mutation { appDisconnect { userErrors { message } } }"


def reply(body: object, status: int = 200) -> Mock:
    response = Mock(ok=200 <= status < 300, status=status)
    response.content = json.dumps(body).encode()
    return response


def throttled(requested: float, available: float, maximum: float = 10000) -> Mock:
    return reply(
        {
            "errors": [{"message": "Throttled", "extensions": {"code": "THROTTLED"}}],
            "extensions": {
                "cost": {
                    "requestedQueryCost": requested,
                    "actualQueryCost": 0,
                    "throttleStatus": {
                        "maximumAvailable": maximum,
                        "currentlyAvailable": available,
                        "restoreRate": 500,
                    },
                }
            },
        }
    )


def with_cost(requested: str) -> Mock:
    """A throttled reply whose cost is written this way in the JSON itself."""
    answer = throttled(requested=12345, available=0)
    answer.content = answer.content.replace(b"12345", requested.encode())
    assert requested.encode() in answer.content
    return answer


@pytest.fixture
def http():
    """Jobber as `Requests` reaches it; records how each client was built."""
    post = AsyncMock()
    built: list[dict] = []

    def requests(**kwargs):
        built.append(kwargs)
        return Mock(post=post)

    with patch("backend.blocks.jobber._api.Requests", side_effect=requests):
        yield Mock(post=post, built=built)


def api() -> JobberAPI:
    return JobberAPI(SecretStr("access-token"))


async def test_a_read_names_the_api_version_and_may_be_retried(http):
    http.post.return_value = reply({"data": {"account": {"id": "a1", "name": "A"}}})

    data = await api().read(QUERY)

    assert data == {"account": {"id": "a1", "name": "A"}}
    (call,) = http.post.await_args_list
    assert call.args == (GRAPHQL_URL,)
    assert call.kwargs["headers"] == {
        "Authorization": "Bearer access-token",
        "Content-Type": "application/json",
        "X-JOBBER-GRAPHQL-VERSION": API_VERSION,
    }
    assert call.kwargs["json"] == {"query": QUERY, "variables": {}}
    assert call.kwargs["allow_redirects"] is False
    assert http.built == [
        {"raise_for_status": False, "retry_max_attempts": MAX_ATTEMPTS}
    ]


async def test_a_write_is_sent_once_and_returns_its_payload(http):
    http.post.return_value = reply(
        {"data": {"appDisconnect": {"app": {"name": "X"}, "userErrors": []}}}
    )

    payload = await api().write(MUTATION, {}, "appDisconnect")

    assert payload == {"app": {"name": "X"}}
    assert http.built == [{"raise_for_status": False, "retry_max_attempts": 1}]


async def test_user_errors_say_what_jobber_refused(http):
    http.post.return_value = reply(
        {
            "data": {
                "clientCreate": {
                    "client": None,
                    "userErrors": [
                        {"message": "Last name is required", "path": ["lastName"]}
                    ],
                }
            }
        }
    )

    with pytest.raises(JobberError) as caught:
        await api().write(MUTATION, {}, "clientCreate")

    assert str(caught.value) == "Jobber refused the change: Last name is required"
    assert caught.value.status_code == 422


async def test_a_throttled_read_waits_for_its_points_and_tries_once_more(http):
    http.post.side_effect = [
        throttled(requested=1200, available=200),
        reply({"data": {"account": {"id": "a1"}}}),
    ]

    with patch("backend.blocks.jobber._api.sleep", AsyncMock()) as sleep:
        data = await api().read(QUERY)

    assert data == {"account": {"id": "a1"}}
    # 1000 points short at 500 a second, plus a second's margin.
    sleep.assert_awaited_once_with(3)


async def test_a_long_throttle_says_how_long_to_wait(http):
    http.post.return_value = throttled(requested=9000, available=0)

    with patch("backend.blocks.jobber._api.sleep", AsyncMock()) as sleep:
        with pytest.raises(JobberError, match="Wait about 19 seconds") as caught:
            await api().read(QUERY)

    sleep.assert_not_awaited()
    assert caught.value.status_code == 429


async def test_a_query_bigger_than_jobber_ever_allows_asks_for_a_smaller_page(http):
    http.post.return_value = throttled(requested=12000, available=10000)

    with pytest.raises(JobberError, match="smaller page size"):
        await api().read(QUERY)

    http.post.assert_awaited_once()


async def test_a_throttled_write_is_not_retried_and_says_nothing_changed(http):
    http.post.return_value = throttled(requested=10, available=0)

    with pytest.raises(JobberError, match="Nothing was changed"):
        await api().write(MUTATION, {}, "appDisconnect")

    http.post.assert_awaited_once()


async def test_a_missing_scope_names_the_permission_and_asks_for_a_reconnect(http):
    http.post.return_value = reply(
        {
            "errors": [
                {
                    "message": "The field clientCreate on an object of type "
                    "Mutation was hidden due to permissions"
                }
            ]
        }
    )

    with pytest.raises(JobberError, match="Developer Center") as caught:
        await api().write(MUTATION, {}, "clientCreate")

    assert "clientCreate" in str(caught.value)
    # A scope decision, not a rejected token: it offers the setup card but
    # never marks the credential dead.
    assert caught.value.status_code in AUTH_STATUS_CODES
    assert credential_rejection_status(caught.value) is None


@pytest.mark.parametrize(
    "response",
    [
        reply({"message": "Invalid Token Error"}, 401),
        reply(
            {
                "errors": [
                    {
                        "message": "User has disconnected this app from their "
                        "account. Please delete this token"
                    }
                ]
            }
        ),
    ],
    ids=["expired token", "app disconnected in Jobber"],
)
async def test_a_signed_out_connection_asks_for_a_reconnect(http, response):
    http.post.return_value = response

    with pytest.raises(JobberError, match="Connect Jobber again") as caught:
        await api().read(QUERY)

    assert credential_rejection_status(caught.value) == 401


async def test_other_graphql_errors_are_quoted_briefly(http):
    http.post.return_value = reply(
        {
            "errors": [
                {
                    "message": "Argument 'id' on Field 'client' has an invalid value "
                    + "x" * 400,
                    "extensions": {"code": "argumentLiteralsIncompatible"},
                }
            ]
        }
    )

    with pytest.raises(JobberError) as caught:
        await api().read(QUERY)

    assert str(caught.value).startswith("Jobber could not run the request: Argument")
    assert len(str(caught.value)) < 400


@pytest.mark.parametrize("extensions", [None, {}, {"code": None}])
async def test_a_graphql_error_without_a_code_is_still_quoted(http, extensions):
    http.post.return_value = reply(
        {"errors": [{"message": "Something is off", "extensions": extensions}]}
    )

    with pytest.raises(JobberError, match="Something is off"):
        await api().read(QUERY)


async def test_a_server_failure_on_a_write_says_to_check_jobber(http):
    http.post.return_value = reply({}, 502)

    with pytest.raises(HTTPServerError, match="Check Jobber"):
        await api().write(MUTATION, {}, "appDisconnect")


async def test_rate_limited_by_jobbers_request_cap(http):
    http.post.return_value = reply({}, 429)

    with pytest.raises(JobberError, match="limiting requests") as caught:
        await api().read(QUERY)

    assert caught.value.status_code == 429


@pytest.mark.parametrize(
    "write, message", [(False, "Try again"), (True, "may or may not")]
)
async def test_no_answer_says_whether_a_change_might_have_landed(http, write, message):
    http.post.side_effect = TimeoutError()

    with pytest.raises(JobberUnavailableError, match=message):
        if write:
            await api().write(MUTATION, {}, "appDisconnect")
        else:
            await api().read(QUERY)


async def test_an_unreadable_reply_is_a_jobber_fault(http):
    response = Mock(ok=True, status=200, content=b"<html>maintenance</html>")
    http.post.return_value = response

    with pytest.raises(HTTPServerError, match="could not be read"):
        await api().read(QUERY)


async def test_a_version_warning_is_logged(http, caplog):
    http.post.return_value = reply(
        {
            "data": {"account": {"id": "a1"}},
            "extensions": {
                "versioning": {
                    "version": API_VERSION,
                    "warning": "Support for this version is scheduled to stop",
                }
            },
        }
    )

    with caplog.at_level(logging.WARNING, logger="backend.blocks.jobber._api"):
        await api().read(QUERY)

    assert "scheduled to stop" in caplog.text


@pytest.mark.parametrize(
    "extensions",
    [
        {"cost": {"requestedQueryCost": 10}},
        {
            "cost": {
                "requestedQueryCost": 10,
                "throttleStatus": {
                    "maximumAvailable": 10000,
                    "currentlyAvailable": 9990,
                    "restoreRate": 0,
                },
            }
        },
        {"cost": "unexpected", "versioning": ["unexpected"]},
        ["unexpected"],
        None,
    ],
    ids=[
        "cost without throttle status",
        "no restore rate",
        "odd shapes",
        "a list",
        "null",
    ],
)
async def test_unexpected_cost_metadata_never_fails_a_good_reply(http, extensions):
    http.post.return_value = reply(
        {"data": {"account": {"id": "a1"}}, "extensions": extensions}
    )

    assert await api().read(QUERY) == {"account": {"id": "a1"}}


@pytest.mark.parametrize(
    "answer",
    [
        reply(["not an object"]),
        reply({"data": None}),
        reply({"errors": [{"message": "The API is temporarily unavailable"}]}),
    ],
    ids=["unreadable", "no_data", "unavailable"],
)
async def test_an_unclear_answer_to_a_write_says_to_check_jobber_first(http, answer):
    http.post.return_value = answer

    with pytest.raises(HTTPServerError, match="Check Jobber"):
        await api().write(MUTATION, {}, "appDisconnect")

    with pytest.raises(HTTPServerError) as caught:
        await api().read(QUERY)
    assert "Check Jobber" not in str(caught.value)


@pytest.mark.parametrize(
    "answer",
    [
        reply(
            {
                "errors": [
                    {"message": "Throttled", "extensions": {"code": "THROTTLED"}}
                ],
                "extensions": {"cost": {"requestedQueryCost": 10}},
            }
        ),
        with_cost("NaN"),
        with_cost("1e999"),
    ],
    ids=["no throttle status", "not a number", "infinite"],
)
async def test_a_throttle_without_readable_cost_says_to_wait_a_minute(http, answer):
    http.post.return_value = answer

    with patch("backend.blocks.jobber._api.sleep", AsyncMock()) as sleep:
        with pytest.raises(JobberError, match="Wait a minute"):
            await api().read(QUERY)

    sleep.assert_not_awaited()
