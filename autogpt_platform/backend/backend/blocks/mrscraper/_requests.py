"""Requests for the MrScraper APIs, built as Standard Service Reference v1.3 says.

Status calls the platform API; the six scraping and search services call the
Scraper API with query parameters. Each builder checks its inputs the way
MrScraper's reference client does, before anything is sent, and returns the
fields in the documented order: a field with a default is always sent, and an
optional field only when it is set.
"""

from collections.abc import Sequence
from typing import Literal
from urllib.parse import urlencode

from backend.sdk import BaseModel

from ._fields import MAX_AGE_LIMIT, MAX_TIMEOUT_SECONDS
from ._inputs import (
    MrScraperInputError,
    check_cookies,
    check_country,
    check_nonnegative,
    check_prompt,
    check_range,
    check_screenshot_area,
    check_selector,
    check_url,
)

SCRAPER_API_URL = "https://api.mrscraper.com/"
ACCOUNT_STATUS_URL = "https://api.app.mrscraper.com/api/v1/subscription-accounts"

MAX_GET_URL_LENGTH = 8000
MAX_QUERY_LENGTH = 1000
STATUS_DEADLINE_SECONDS = 600
FIXED_DEADLINE_SECONDS = 120
SCRAPE_DEADLINE_MARGIN_SECONDS = 30

QueryValue = str | int | bool | None


class MrScraperRequest(BaseModel):
    """One upstream request: method, URL, ordered query fields and deadline."""

    method: Literal["GET", "POST"] = "GET"
    url: str = SCRAPER_API_URL
    query: list[tuple[str, str]]
    body: dict[str, str] | None = None
    deadline_seconds: int


def status_request() -> MrScraperRequest:
    return MrScraperRequest(
        url=ACCOUNT_STATUS_URL, query=[], deadline_seconds=STATUS_DEADLINE_SECONDS
    )


def scrape_html_request(
    *,
    url: str,
    browser_rendering: bool | None,
    timeout: int,
    warm_start: bool,
    block_resources: bool,
    wait_for_selector: str | None,
    geo_code: str | None,
    max_age: int,
    max_retries: int | None,
    screenshot: bool,
    token_cap: int | None,
    cookies: str | None,
) -> MrScraperRequest:
    """A screenshot needs a browser, so screenshot=true sends browserRendering=true."""
    fields: list[tuple[str, QueryValue]] = [
        ("url", check_url(url)),
        ("html", True),
        ("markdown", False),
        *_page_fields(
            browser_rendering=True if screenshot else browser_rendering,
            timeout=timeout,
            warm_start=warm_start,
            block_resources=block_resources,
            wait_for_selector=wait_for_selector,
            geo_code=geo_code,
            max_age=max_age,
            max_retries=max_retries,
            token_cap=token_cap,
        ),
        ("screenshot", screenshot),
        ("cookies", check_cookies(cookies)),
    ]
    return MrScraperRequest(query=_query(fields), deadline_seconds=_deadline(timeout))


def scrape_markdown_request(
    *,
    url: str,
    browser_rendering: bool | None,
    timeout: int,
    warm_start: bool,
    block_resources: bool,
    wait_for_selector: str | None,
    geo_code: str | None,
    max_age: int,
    max_retries: int | None,
    token_cap: int | None,
    cookies: str | None,
) -> MrScraperRequest:
    fields: list[tuple[str, QueryValue]] = [
        ("url", check_url(url)),
        ("markdown", True),
        ("html", False),
        ("screenshot", False),
        *_page_fields(
            browser_rendering=browser_rendering,
            timeout=timeout,
            warm_start=warm_start,
            block_resources=block_resources,
            wait_for_selector=wait_for_selector,
            geo_code=geo_code,
            max_age=max_age,
            max_retries=max_retries,
            token_cap=token_cap,
        ),
        ("cookies", check_cookies(cookies)),
    ]
    return MrScraperRequest(query=_query(fields), deadline_seconds=_deadline(timeout))


def screenshot_request(
    *,
    url: str,
    screenshot: str,
    timeout: int,
    wait_for_selector: str | None,
    geo_code: str | None,
    max_age: int,
    max_retries: int | None,
    token_cap: int | None,
    cookies: str | None,
) -> MrScraperRequest:
    """Browser rendering is always on, and the page-loading options don't apply."""
    fields: list[tuple[str, QueryValue]] = [
        ("url", check_url(url)),
        ("screenshot", check_screenshot_area(screenshot)),
        ("html", False),
        ("markdown", False),
        *_page_fields(
            browser_rendering=True,
            timeout=timeout,
            warm_start=None,
            block_resources=None,
            wait_for_selector=wait_for_selector,
            geo_code=geo_code,
            max_age=max_age,
            max_retries=max_retries,
            token_cap=token_cap,
        ),
        ("cookies", check_cookies(cookies)),
    ]
    return MrScraperRequest(query=_query(fields), deadline_seconds=_deadline(timeout))


def scrape_brand_request(*, url: str) -> MrScraperRequest:
    fields: list[tuple[str, QueryValue]] = [
        ("action", "brand-scraping"),
        ("url", check_url(url)),
        ("bundle", "none"),
    ]
    return MrScraperRequest(
        query=_query(fields), deadline_seconds=FIXED_DEADLINE_SECONDS
    )


def scrape_json_request(
    *,
    url: str,
    prompt: str | None,
    html: bool,
    browser_rendering: bool | None,
    timeout: int,
    warm_start: bool,
    block_resources: bool,
    wait_for_selector: str | None,
    geo_code: str | None,
    max_age: int,
    max_retries: int | None,
    screenshot: bool,
    token_cap: int | None,
) -> MrScraperRequest:
    """A GET, or a POST with url, prompt and agent in the body when the GET URL
    would pass 8,000 characters, which the API refuses; the rest stays in the
    query. The prompt is sent as given, and the default one when unset."""
    target: list[tuple[str, QueryValue]] = [
        ("url", check_url(url)),
        ("prompt", check_prompt(prompt)),
        ("agent", "general"),
    ]
    options: list[tuple[str, QueryValue]] = [
        ("html", html),
        *_page_fields(
            browser_rendering=browser_rendering,
            timeout=timeout,
            warm_start=warm_start,
            block_resources=block_resources,
            wait_for_selector=wait_for_selector,
            geo_code=geo_code,
            max_age=max_age,
            max_retries=max_retries,
            token_cap=token_cap,
        ),
        ("screenshot", screenshot),
    ]
    query = _query([*target, *options])
    if len(f"{SCRAPER_API_URL}?{urlencode(query)}") <= MAX_GET_URL_LENGTH:
        return MrScraperRequest(query=query, deadline_seconds=_deadline(timeout))
    return MrScraperRequest(
        method="POST",
        query=_query(options),
        body=dict(_query(target)),
        deadline_seconds=_deadline(timeout),
    )


def web_search_request(
    *, query: str, country: str | None, num_results: int
) -> MrScraperRequest:
    text = query.strip()
    if not 1 <= len(text) <= MAX_QUERY_LENGTH:
        raise MrScraperInputError("query must contain 1 to 1000 characters.")
    fields: list[tuple[str, QueryValue]] = [
        ("action", "websearch"),
        ("query", text),
        ("country", check_country(country, "country")),
        ("numResults", check_range("num_results", num_results, 10, 100)),
    ]
    return MrScraperRequest(
        query=_query(fields), deadline_seconds=FIXED_DEADLINE_SECONDS
    )


def _page_fields(
    *,
    browser_rendering: bool | None,
    timeout: int,
    warm_start: bool | None,
    block_resources: bool | None,
    wait_for_selector: str | None,
    geo_code: str | None,
    max_age: int,
    max_retries: int | None,
    token_cap: int | None,
) -> list[tuple[str, QueryValue]]:
    """The settings the page services share, in the standard's order.

    browserRendering is sent as set, and as true when a selector is awaited,
    since only a rendered page has one; unset, it is left out, which is not
    the same as false. Get Screenshot has no warmStart or blockResources.
    """
    selector = check_selector(wait_for_selector)
    return [
        ("browserRendering", True if selector is not None else browser_rendering),
        ("timeout", check_range("timeout", timeout, 1, MAX_TIMEOUT_SECONDS)),
        ("warmStart", warm_start),
        ("blockResources", block_resources),
        ("waitForSelector", selector),
        ("geoCode", check_country(geo_code, "geo_code")),
        ("saveResult", True),
        ("tokenCap", check_nonnegative("token_cap", token_cap)),
        ("maxAge", check_range("max_age", max_age, 0, MAX_AGE_LIMIT)),
        ("maxRetries", check_nonnegative("max_retries", max_retries)),
    ]


def _query(fields: Sequence[tuple[str, QueryValue]]) -> list[tuple[str, str]]:
    """Drop unset fields; booleans are sent as true or false."""
    return [
        (name, str(value).lower() if isinstance(value, bool) else str(value))
        for name, value in fields
        if value is not None
    ]


def _deadline(timeout: int) -> int:
    """The HTTP deadline: the scrape timeout plus 30 seconds."""
    return timeout + SCRAPE_DEADLINE_MARGIN_SECONDS
