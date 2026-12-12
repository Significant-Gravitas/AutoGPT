"""Unit tests for the Google Maps search block on Places API (New).

The block's own test_input/test_mock case mocks the search away; these cover
the request, paging, parsing, error messages and pricing.
"""

import asyncio
import json
from typing import Any
from unittest.mock import MagicMock

import aiohttp
import pytest
from pydantic import SecretStr

from backend.blocks import google_maps
from backend.blocks.google_maps import (
    SEARCH_FIELDS,
    SEARCH_URL,
    GoogleMapsSearchBlock,
    search_error,
    to_place,
)
from backend.data.model import NodeExecutionStats
from backend.executor.billing import usage_hold
from backend.executor.utils import block_usage_cost
from backend.integrations.credentials_store import google_maps_credentials
from backend.util.request import Response

KEY = SecretStr("test-key")


def _response(status: int, body: Any = None) -> Response:
    content = b"" if body is None else body
    if not isinstance(content, bytes):
        content = json.dumps(content).encode()
    raw = MagicMock(status=status, headers={}, reason="Reason")
    return Response(response=raw, url=SEARCH_URL, body=content)


class _FakeRequests:
    """Stands in for the Requests class: records calls, replies in order."""

    def __init__(self, *responses: Response | BaseException):
        self.responses = list(responses)
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.client_kwargs: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> "_FakeRequests":
        self.client_kwargs.append(kwargs)
        return self

    async def post(self, url: str, **kwargs: Any) -> Response:
        self.calls.append((url, kwargs))
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response


def _page(count: int, token: str = "", start: int = 0) -> Response:
    places = [{"id": f"place-{start + i}"} for i in range(count)]
    body: dict[str, Any] = {"places": places}
    if token:
        body["nextPageToken"] = token
    return _response(200, body)


@pytest.mark.asyncio
async def test_search_request(monkeypatch):
    fake = _FakeRequests(_page(3))
    monkeypatch.setattr(google_maps, "Requests", fake)
    places, requests = await GoogleMapsSearchBlock().search_places(
        KEY, "pizza in Rome", 5000, 5
    )
    assert [place.place_id for place in places] == ["place-0", "place-1", "place-2"]
    assert requests == 1
    # Errors come back as responses, so search_error and the kept-pages path
    # see them, and 408, 429 and 5xx (DEADLINE_EXCEEDED is 504) are retried.
    assert fake.client_kwargs == [{"raise_for_status": False, "retry_max_attempts": 3}]
    url, kwargs = fake.calls[0]
    assert url == SEARCH_URL
    assert kwargs["json"] == {"textQuery": "pizza in Rome", "pageSize": 5}
    assert kwargs["headers"] == {
        "X-Goog-Api-Key": "test-key",
        "X-Goog-FieldMask": SEARCH_FIELDS,
    }
    assert kwargs["allow_redirects"] is False
    assert kwargs["timeout"] == google_maps.SEARCH_TIMEOUT
    for field in ("places.nationalPhoneNumber", "places.rating", "nextPageToken"):
        assert field in SEARCH_FIELDS.split(",")


@pytest.mark.asyncio
async def test_search_pages_until_it_has_max_results(monkeypatch):
    fake = _FakeRequests(
        _page(20, "page-2"), _page(20, "page-3", start=20), _page(5, start=40)
    )
    monkeypatch.setattr(google_maps, "Requests", fake)
    places, requests = await GoogleMapsSearchBlock().search_places(
        KEY, "cafes in Paris", 0, 45
    )
    assert len(places) == 45
    assert requests == 3
    bodies = [kwargs["json"] for _, kwargs in fake.calls]
    assert bodies == [
        {"textQuery": "cafes in Paris", "pageSize": 20},
        {"textQuery": "cafes in Paris", "pageSize": 20, "pageToken": "page-2"},
        {"textQuery": "cafes in Paris", "pageSize": 5, "pageToken": "page-3"},
    ]


@pytest.mark.asyncio
async def test_search_stops_when_google_has_no_more_pages(monkeypatch):
    fake = _FakeRequests(_page(7))
    monkeypatch.setattr(google_maps, "Requests", fake)
    places, requests = await GoogleMapsSearchBlock().search_places(
        KEY, "museums", 0, 60
    )
    assert len(places) == 7
    assert requests == len(fake.calls) == 1


def test_place_fields():
    place = to_place(
        {
            "id": "ChIJ123",
            "displayName": {"text": "Joe's Pizza"},
            "formattedAddress": "7 Carmine St, New York, NY 10014, USA",
            "location": {"latitude": 40.7305, "longitude": -74.0021},
            "googleMapsUri": "https://maps.google.com/?cid=42",
            "nationalPhoneNumber": "(212) 366-1182",
            "websiteUri": "https://www.joespizzanyc.com/",
            "rating": 4.5,
            "userRatingCount": 24310,
        }
    )
    assert (place.name, place.phone, place.reviews) == (
        "Joe's Pizza",
        "(212) 366-1182",
        24310,
    )
    assert (place.place_id, place.latitude, place.longitude) == (
        "ChIJ123",
        40.7305,
        -74.0021,
    )
    assert place.google_maps_url == "https://maps.google.com/?cid=42"


def test_place_fields_google_leaves_out():
    place = to_place({"id": "ChIJ123", "displayName": {"text": "New Place"}})
    assert (place.phone, place.website, place.rating, place.reviews) == ("", "", 0, 0)
    assert place.latitude is None


@pytest.mark.parametrize(
    "status, body, expected",
    [
        (
            403,
            {"error": {"message": "x", "details": [{"reason": "SERVICE_DISABLED"}]}},
            "Places API (New) isn't enabled",
        ),
        (
            400,
            {"error": {"message": "x", "details": [{"reason": "API_KEY_INVALID"}]}},
            "Google rejected the Maps API key",
        ),
        (429, {"error": {"message": "Quota exceeded"}}, "run out of"),
        (
            400,
            {"error": {"message": "Invalid pageSize."}},
            "(HTTP 400): Invalid pageSize.",
        ),
        (502, b"<html>Bad Gateway</html>", "temporary problem (HTTP 502)"),
    ],
)
def test_error_messages(status: int, body: Any, expected: str):
    assert expected in search_error(_response(status, body))


@pytest.mark.asyncio
async def test_errors_stop_the_search(monkeypatch):
    fake = _FakeRequests(
        _response(403, {"error": {"details": [{"reason": "SERVICE_DISABLED"}]}})
    )
    monkeypatch.setattr(google_maps, "Requests", fake)
    with pytest.raises(ValueError, match="isn't enabled"):
        await GoogleMapsSearchBlock().search_places(KEY, "pizza", 0, 5)


@pytest.mark.asyncio
async def test_search_stops_after_the_pages_max_results_needs(monkeypatch):
    fake = _FakeRequests(
        _page(0, "page-2"), _page(0, "page-3", start=20), _page(0, "page-4")
    )
    monkeypatch.setattr(google_maps, "Requests", fake)
    places, requests = await GoogleMapsSearchBlock().search_places(
        KEY, "empty pages", 0, 25
    )
    assert places == []
    assert requests == len(fake.calls) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error", [TimeoutError(), aiohttp.ClientConnectionError("connection reset")]
)
async def test_a_timeout_or_connection_error_is_a_handled_error(monkeypatch, error):
    fake = _FakeRequests(error)
    monkeypatch.setattr(google_maps, "Requests", fake)
    with pytest.raises(ValueError, match="didn't answer the search in time"):
        await GoogleMapsSearchBlock().search_places(KEY, "pizza", 0, 5)


@pytest.mark.asyncio
async def test_a_later_page_failing_keeps_the_earlier_places(monkeypatch):
    fake = _FakeRequests(
        _page(20, "page-2"),
        _response(504, {"error": {"status": "DEADLINE_EXCEEDED"}}),
    )
    monkeypatch.setattr(google_maps, "Requests", fake)
    places, requests = await GoogleMapsSearchBlock().search_places(
        KEY, "cafes in Paris", 0, 45
    )
    assert len(places) == 20
    assert requests == 1


@pytest.mark.asyncio
async def test_run_reports_one_item_per_request_even_with_no_places(monkeypatch):
    fake = _FakeRequests(_page(0))
    monkeypatch.setattr(google_maps, "Requests", fake)
    block = GoogleMapsSearchBlock()
    input_data = GoogleMapsSearchBlock.Input.model_validate(
        {
            "credentials": google_maps.TEST_CREDENTIALS_INPUT,
            "query": "nothing here",
        }
    )
    outputs = [
        output
        async for output in block.run(
            input_data, credentials=google_maps.TEST_CREDENTIALS
        )
    ]
    assert outputs == []
    assert block.execution_stats.provider_cost == 1
    assert block.execution_stats.provider_cost_type == "items"


@pytest.mark.parametrize("requests, credits", [(0, 0), (1, 6), (2, 12), (3, 18)])
def test_platform_key_pricing_is_per_request(requests: int, credits: int):
    platform = {
        "credentials": {
            "id": google_maps_credentials.id,
            "provider": google_maps_credentials.provider,
            "type": google_maps_credentials.type,
        }
    }
    block = GoogleMapsSearchBlock()
    stats = NodeExecutionStats(provider_cost=requests, provider_cost_type="items")
    assert block_usage_cost(block, platform, stats=stats)[0] == credits
    user_key = {"credentials": google_maps.TEST_CREDENTIALS_INPUT}
    assert block_usage_cost(block, user_key, stats=stats)[0] == 0


@pytest.mark.asyncio
async def test_an_unreadable_later_page_is_counted_and_keeps_earlier_places(
    monkeypatch,
):
    fake = _FakeRequests(_page(20, "page-2"), _response(200, b"<html>oops</html>"))
    monkeypatch.setattr(google_maps, "Requests", fake)
    places, requests = await GoogleMapsSearchBlock().search_places(
        KEY, "cafes in Paris", 0, 45
    )
    assert len(places) == 20
    assert requests == 2


@pytest.mark.asyncio
async def test_an_unreadable_first_page_fails_the_run_and_is_billed(monkeypatch):
    fake = _FakeRequests(_response(200, b"not json"))
    monkeypatch.setattr(google_maps, "Requests", fake)
    block = GoogleMapsSearchBlock()
    input_data = GoogleMapsSearchBlock.Input.model_validate(
        {
            "credentials": google_maps.TEST_CREDENTIALS_INPUT,
            "query": "pizza",
        }
    )
    with pytest.raises(ValueError, match="couldn't read"):
        async for _ in block.run(input_data, credentials=google_maps.TEST_CREDENTIALS):
            pass
    assert block.execution_stats.provider_cost == 1


@pytest.mark.asyncio
async def test_a_later_page_failing_after_an_empty_page_keeps_the_count(monkeypatch):
    fake = _FakeRequests(
        _page(0, "page-2"),
        _response(504, {"error": {"status": "DEADLINE_EXCEEDED"}}),
    )
    monkeypatch.setattr(google_maps, "Requests", fake)
    places, requests = await GoogleMapsSearchBlock().search_places(
        KEY, "cafes in Paris", 0, 45
    )
    assert (places, requests) == ([], 1)


def test_error_details_that_arent_objects_are_skipped():
    response = _response(
        403,
        {
            "error": {
                "message": "x",
                "details": ["text", {"reason": "SERVICE_DISABLED"}],
            }
        },
    )
    assert "isn't enabled" in search_error(response)


def test_a_location_without_coordinates_has_none():
    place = to_place({"id": "ChIJ123", "location": {"latitude": 40.1}})
    assert (place.latitude, place.longitude) == (40.1, None)


@pytest.mark.asyncio
async def test_a_run_stopped_on_a_later_page_is_charged_for_the_earlier_ones(
    monkeypatch,
):
    fake = _FakeRequests(_page(20, "page-2"), asyncio.CancelledError())
    monkeypatch.setattr(google_maps, "Requests", fake)
    block = GoogleMapsSearchBlock()
    input_data = GoogleMapsSearchBlock.Input.model_validate(
        {
            "credentials": google_maps.TEST_CREDENTIALS_INPUT,
            "query": "cafes in Paris",
            "max_results": 45,
        }
    )
    with pytest.raises(asyncio.CancelledError):
        async for _ in block.run(input_data, credentials=google_maps.TEST_CREDENTIALS):
            pass
    assert block.execution_stats.provider_cost == 1


@pytest.mark.parametrize("max_results, hold", [(1, 6), (20, 6), (21, 12), (60, 18)])
def test_the_hold_before_a_run_is_the_pages_max_results_can_need(
    max_results: int, hold: int
):
    platform_key = {
        "id": google_maps_credentials.id,
        "provider": google_maps_credentials.provider,
        "type": google_maps_credentials.type,
    }
    inputs = {"query": "pizza", "max_results": max_results, "credentials": platform_key}
    assert usage_hold(GoogleMapsSearchBlock(), inputs) == hold
    assert usage_hold(GoogleMapsSearchBlock(), {**inputs, "max_results": None}) == 6
