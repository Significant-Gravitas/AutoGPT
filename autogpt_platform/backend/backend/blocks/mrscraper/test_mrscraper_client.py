"""Sending a MrScraper request and reading the answer."""

import json
from typing import Any

import pytest
from aiohttp import ClientConnectionError
from pydantic import SecretStr
from yarl import URL

from backend.blocks.mrscraper import _client
from backend.blocks.mrscraper._client import MrScraperError, send
from backend.blocks.mrscraper._requests import (
    SCRAPER_API_URL,
    MrScraperRequest,
    scrape_json_request,
    scrape_markdown_request,
    status_request,
)
from backend.data.model import APIKeyCredentials

CREDENTIALS = APIKeyCredentials(
    provider="mrscraper", api_key=SecretStr("atk_test"), title="Test key"
)
MARKDOWN: dict[str, Any] = {
    "url": "https://example.com",
    "browser_rendering": None,
    "timeout": 300,
    "warm_start": False,
    "block_resources": False,
    "wait_for_selector": None,
    "geo_code": None,
    "max_age": 0,
    "max_retries": None,
    "token_cap": None,
    "cookies": None,
}


class FakeResponse:
    def __init__(self, status: int, body: str, content_type: str):
        self.status = status
        self.headers = {"content-type": content_type}
        self._body = body

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300

    def json(self) -> Any:
        return json.loads(self._body)

    def text(self) -> str:
        return self._body


class FakeRequests:
    def __init__(self, answer: FakeResponse | Exception):
        self.answer = answer
        self.init: dict[str, Any] = {}
        self.sent: list[tuple[str, str, dict[str, Any]]] = []

    def __call__(self, **kwargs: Any) -> "FakeRequests":
        self.init = kwargs
        return self

    async def request(self, method: str, url: str, **kwargs: Any) -> FakeResponse:
        self.sent.append((method, url, kwargs))
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


@pytest.fixture
def fake_requests(monkeypatch: pytest.MonkeyPatch):
    def install(answer: FakeResponse | Exception) -> FakeRequests:
        fake = FakeRequests(answer)
        monkeypatch.setattr(_client, "Requests", fake)
        return fake

    return install


def markdown_request(**overrides: Any) -> MrScraperRequest:
    return scrape_markdown_request(**{**MARKDOWN, **overrides})


async def test_send_authenticates_by_header_once_without_redirects(fake_requests):
    fake = fake_requests(FakeResponse(200, "# Example", "text/markdown"))

    assert await send(CREDENTIALS, markdown_request()) == "# Example"

    api_key = CREDENTIALS.api_key.get_secret_value()
    assert fake.init["extra_headers"] == {
        "x-api-token": api_key,
        "Authorization": f"Bearer {api_key}",
    }
    assert fake.init["retry_max_attempts"] == 1
    assert fake.init["raise_for_status"] is False
    [(method, url, kwargs)] = fake.sent
    assert (method, url) == ("GET", SCRAPER_API_URL)
    assert api_key not in str(kwargs["params"])
    assert kwargs["allow_redirects"] is False
    assert kwargs["timeout"].total == 330


async def test_cookies_go_last_and_url_encoded_on_the_wire(fake_requests):
    fake = fake_requests(FakeResponse(200, "# Example", "text/markdown"))

    await send(CREDENTIALS, markdown_request(cookies="session=abc; theme=dark"))

    [(_, url, kwargs)] = fake.sent
    # aiohttp encodes params= with yarl, as here.
    sent = str(URL(url).extend_query(kwargs["params"]))
    assert sent.endswith("&maxAge=0&cookies=session%3Dabc%3B+theme%3Ddark")


async def test_send_posts_the_json_body_for_long_prompts(fake_requests):
    fake = fake_requests(
        FakeResponse(200, '{"success": true, "data": {}}', "application/json")
    )
    request = scrape_json_request(
        **{k: v for k, v in MARKDOWN.items() if k != "cookies"},
        prompt="x" * 8000,
        html=True,
        screenshot=False,
    )

    assert await send(CREDENTIALS, request) == {"success": True, "data": {}}
    [(method, _, kwargs)] = fake.sent
    assert method == "POST"
    assert kwargs["json"] == {
        "url": "https://example.com",
        "prompt": "x" * 8000,
        "agent": "general",
    }


@pytest.mark.parametrize(
    "status, body, message",
    [
        (
            401,
            '{"message":"Unauthorized access","data":null}',
            "HTTP 401: Unauthorized access",
        ),
        (
            400,
            '{"success":false,"message":"Invalid URL","data":"url must be an '
            'encoded http or https URL","error":"bad_request"}',
            "HTTP 400: Invalid URL: url must be an encoded http or https URL: "
            "bad_request",
        ),
        (
            422,
            '{"detail":[{"type":"string_too_long","loc":["body","prompt"],'
            '"msg":"String should have at most 8000 characters"}]}',
            "HTTP 422: prompt: String should have at most 8000 characters",
        ),
    ],
)
async def test_send_reports_the_api_error_message(
    fake_requests, status: int, body: str, message: str
):
    fake_requests(FakeResponse(status, body, "application/json; charset=utf-8"))

    with pytest.raises(MrScraperError) as error:
        await send(CREDENTIALS, status_request())

    assert str(error.value) == f"MrScraper returned {message}"


@pytest.mark.parametrize(
    "failure, message",
    [
        (TimeoutError(), "did not answer within 600 seconds"),
        (ClientConnectionError(), "Could not reach MrScraper: ClientConnectionError"),
    ],
)
async def test_send_reports_a_timeout_or_unreachable_api(
    fake_requests, failure: Exception, message: str
):
    fake_requests(failure)

    with pytest.raises(MrScraperError, match=message):
        await send(CREDENTIALS, status_request())
