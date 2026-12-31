import logging
from unittest.mock import AsyncMock

import aiohttp
import pytest

from backend.blocks.serpapi import _api
from backend.blocks.serpapi._api import (
    _PAYLOAD_DIR,
    SerpApiClient,
    direct_answer,
    load_example_payload,
    organic_results,
)
from backend.blocks.serpapi._config import serpapi
from backend.blocks.serpapi.conftest import FakeSerpApi
from backend.util.request import Requests

CREDENTIALS = serpapi.get_test_credentials()
API_KEY = CREDENTIALS.api_key.get_secret_value()
CLOSED_PORT = "http://127.0.0.1:9"


async def test_sends_the_key_and_asks_for_json(serpapi_server: FakeSerpApi):
    await SerpApiClient(CREDENTIALS).search({"engine": "google", "q": "x"})

    assert serpapi_server.received == [
        {"engine": "google", "q": "x", "api_key": API_KEY, "output": "json"}
    ]


async def test_reads_a_real_answer_box(serpapi_server: FakeSerpApi):
    body = await SerpApiClient(CREDENTIALS).search({"q": "100 usd to eur"})

    assert direct_answer(body) == "93.37 Euro"
    assert [r.position for r in organic_results(body)] == [1, 2, 3]


async def test_no_results_is_an_empty_search(serpapi_server: FakeSerpApi):
    serpapi_server.reply(200, load_example_payload("google_no_results"))

    body = await SerpApiClient(CREDENTIALS).search({"q": "zqxj"})

    assert organic_results(body) == []
    assert direct_answer(body) == ""


@pytest.mark.parametrize(
    "status, body, expected",
    [
        (401, {"error": "Invalid API key."}, "HTTP 401: Invalid API key."),
        (429, {"error": "Your account has run out of searches."}, "run out of"),
        (400, {"error": "Unsupported `qq` interface language."}, "`qq`"),
        (503, "<html>Service Unavailable</html>", "HTTP 503"),
        (200, "<html>not json</html>", "unreadable response"),
        (200, "[]", "unreadable response"),
        (200, {"organic_results": []}, "unreadable response"),
        (200, {"search_metadata": "Success"}, "unreadable response"),
        (200, {"search_metadata": {"status": "Processing"}}, "status Processing"),
        (200, {"search_metadata": {"status": "Error"}, "error": "Bad"}, "Bad"),
    ],
)
async def test_failed_searches_raise(
    serpapi_server: FakeSerpApi, status: int, body, expected: str
):
    serpapi_server.reply(status, body)

    with pytest.raises(ValueError, match="SerpApi search failed") as error:
        await SerpApiClient(CREDENTIALS).search({"q": "x"})

    assert expected in str(error.value)


async def test_redirect_is_not_followed(serpapi_server: FakeSerpApi):
    serpapi_server.redirect_to = "https://example.com/elsewhere"

    with pytest.raises(ValueError, match="HTTP 302"):
        await SerpApiClient(CREDENTIALS).search({"q": "x"})

    assert len(serpapi_server.received) == 1


async def test_key_stays_out_of_errors_and_logs(
    serpapi_server: FakeSerpApi, caplog: pytest.LogCaptureFixture
):
    serpapi_server.reply(401, {"error": f"Invalid API key {API_KEY}"})

    with caplog.at_level(logging.DEBUG), pytest.raises(ValueError) as error:
        await SerpApiClient(CREDENTIALS).search({"q": "x"})

    assert "Invalid API key ***" in str(error.value)
    assert_no_key_in_chain(error.value)
    # aiohttp.access is the stand-in serpapi.com logging the URL it received.
    client_logs = [r for r in caplog.records if r.name != "aiohttp.access"]
    assert all(API_KEY not in r.getMessage() for r in client_logs)


async def test_unreachable_host_error_has_no_key(monkeypatch):
    class ClosedPortRequests(Requests):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **{**kwargs, "trusted_origins": [CLOSED_PORT]})

        async def get(self, url: str, *args, **kwargs):
            return await super().get(f"{CLOSED_PORT}/search.json", *args, **kwargs)

    monkeypatch.setattr(_api, "Requests", ClosedPortRequests)

    with pytest.raises(aiohttp.ClientConnectorError) as error:
        await SerpApiClient(CREDENTIALS).search({"q": "x"})

    assert_no_key_in_chain(error.value)


async def test_malformed_response_error_has_no_key(serpapi_server: FakeSerpApi):
    serpapi_server.headers = {"X-Too-Long": "x" * 20_000}

    with pytest.raises(ValueError, match="ClientResponseError") as error:
        await SerpApiClient(CREDENTIALS).search({"q": "x"})

    assert_no_key_in_chain(error.value)


async def test_connect_timeout_error_has_no_key(
    serpapi_server: FakeSerpApi, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(
        aiohttp.TCPConnector, "connect", AsyncMock(side_effect=TimeoutError)
    )

    with pytest.raises(ValueError, match="ConnectionTimeoutError") as error:
        await SerpApiClient(CREDENTIALS).search({"q": "x"})

    assert_no_key_in_chain(error.value)


def assert_no_key_in_chain(error: BaseException | None):
    if error is None:
        return
    assert API_KEY not in f"{error} {error!r}"
    assert_no_key_in_chain(error.__cause__)
    assert_no_key_in_chain(error.__context__)


def test_badly_typed_rows_are_skipped_or_left_empty():
    rows = organic_results(
        {
            "organic_results": [
                {"position": "1", "title": "A", "link": "https://a.test", "date": 5},
                {"title": 7, "link": "https://b.test"},
                {"title": "C"},
                "junk",
            ]
        }
    )

    assert [(r.position, r.title, r.link, r.date) for r in rows] == [
        (1, "A", "https://a.test", None)
    ]


def test_organic_results_that_are_not_a_list_raise():
    with pytest.raises(ValueError, match="organic_results"):
        organic_results({"organic_results": {"title": "A"}})


def test_recorded_payloads_hold_no_key():
    for path in _PAYLOAD_DIR.glob("*.json"):
        assert "api_key" not in path.read_text()


def test_answer_box_without_text_is_no_answer():
    assert direct_answer({"answer_box": {"type": "weather", "result": 21}}) == ""
    assert direct_answer({"answer_box": ["x"]}) == ""
