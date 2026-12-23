"""Thin async client for the Perplexity Search API (POST /search)."""

import asyncio
import re
from enum import Enum
from typing import Any

from aiohttp import ClientError, ClientTimeout

from backend.sdk import APIKeyCredentials, BaseModel, Requests, SchemaField

PERPLEXITY_API_URL = "https://api.perplexity.ai"

# Keep the platform User-Agent. Perplexity reads the integration name separately.
INTEGRATION_HEADER = {"X-Pplx-Integration": "autogpt"}

# Reject forbidden header control characters before aiohttp serializes the key.
_FORBIDDEN_HEADER_CHARS = re.compile(r"[\x00-\x08\x0a-\x1f\x7f]")

MAX_DOMAIN_FILTERS = 200
MAX_DOMAIN_FILTER_LENGTH = 253

# Published Search API prices per successful request, by search_type.
WEB_SEARCH_COST_USD = 0.005
FAST_SEARCH_COST_USD = 0.001

# Limit each attempt and the total time across retries/backoff to 60 seconds.
REQUEST_TIMEOUT = ClientTimeout(total=60)
REQUEST_DEADLINE_SECONDS = 60


class PerplexitySearchType(Enum):
    WEB = "web"
    FAST = "fast"


class PerplexityRecencyFilter(Enum):
    HOUR = "hour"
    DAY = "day"
    WEEK = "week"
    MONTH = "month"
    YEAR = "year"


class PerplexitySearchResult(BaseModel):
    title: str = SchemaField(description="Title of the result page")
    url: str = SchemaField(description="URL of the result page")
    snippet: str = SchemaField(
        description="Query-relevant snippet extracted from the page", default=""
    )
    date: str | None = SchemaField(
        description="Publication date of the page, when known", default=None
    )
    last_updated: str | None = SchemaField(
        description="Date the page was last updated, when known", default=None
    )


def check_domain_filter(domains: list[str]) -> None:
    """Reject blank and overlong entries. A list can include and exclude domains."""
    if any(not domain.replace("-", "").strip() for domain in domains):
        raise ValueError("search_domain_filter entries cannot be blank")
    if any(len(domain) > MAX_DOMAIN_FILTER_LENGTH for domain in domains):
        raise ValueError(
            "Each search_domain_filter entry must have at most "
            f"{MAX_DOMAIN_FILTER_LENGTH} characters"
        )


def search_cost_usd(search_type: PerplexitySearchType) -> float:
    if search_type == PerplexitySearchType.FAST:
        return FAST_SEARCH_COST_USD
    return WEB_SEARCH_COST_USD


class PerplexitySearchResponse(BaseModel):
    results: list[PerplexitySearchResult]


class PerplexitySearchResponseError(ValueError):
    """The Search API returned a 2xx status with an invalid response body."""


async def search(
    credentials: APIKeyCredentials, payload: dict[str, Any]
) -> PerplexitySearchResponse:
    """Return parsed search results. Raise ValueError for invalid keys, request
    failures, or non-2xx responses. Raise PerplexitySearchResponseError, a
    ValueError, for invalid response data after a 2xx status. Error text
    excludes credentials, transport text, and response bodies."""
    api_key = credentials.api_key.get_secret_value()
    if not api_key or _FORBIDDEN_HEADER_CHARS.search(api_key):
        raise ValueError(
            "The Perplexity API key is empty or contains characters that cannot "
            "be sent in an HTTP header. Check the credential for line breaks or "
            "other stray characters."
        )
    requests = Requests(
        trusted_origins=[PERPLEXITY_API_URL],
        raise_for_status=False,
        # Pinned rather than left to the Requests default (also 3), so a
        # lasting throttle status such as 429 or 503 reaches the error
        # message below after three attempts.
        retry_max_attempts=3,
        extra_headers={
            "Authorization": f"Bearer {api_key}",
            **INTEGRATION_HEADER,
        },
    )
    try:
        async with asyncio.timeout(REQUEST_DEADLINE_SECONDS):
            response = await requests.post(
                f"{PERPLEXITY_API_URL}/search",
                # The Search API is not expected to redirect, and Requests
                # would resend a 301 or 302 to this POST as a GET without the
                # body, so a 3xx is reported as a failed request instead.
                allow_redirects=False,
                timeout=REQUEST_TIMEOUT,
                json=payload,
            )
    except (ClientError, TimeoutError, ValueError) as e:
        # Only the exception type is reported: aiohttp and the Requests
        # wrapper may describe the request (including headers) in their text.
        raise ValueError(
            f"Could not reach Perplexity ({type(e).__name__}). "
            "Check the network connection and try again."
        ) from None
    if not response.ok:
        raise ValueError(_http_error_message(response.status))
    try:
        return PerplexitySearchResponse.model_validate(response.json())
    except ValueError:
        # Covers JSON decoding and pydantic ValidationError. Their text quotes
        # the offending input, so the body is not forwarded.
        raise PerplexitySearchResponseError(
            "Perplexity Search returned an invalid response. Retry the request. "
            "If the error persists, contact Perplexity support."
        ) from None


def _http_error_message(status: int) -> str:
    if status in (401, 403):
        return (
            f"Perplexity rejected the API key (HTTP {status}). Check the "
            "credential in your integrations settings."
        )
    if status in (400, 422):
        return (
            f"Perplexity rejected the request parameters (HTTP {status}). Check "
            "the query, max_results, and filters."
        )
    if status == 429:
        return "Perplexity rate limited this request (HTTP 429). Try again shortly."
    if 500 <= status <= 599:
        return (
            f"Perplexity Search is unavailable right now (HTTP {status}). Try "
            "again later."
        )
    return (
        f"Perplexity Search request failed with HTTP {status}. Contact "
        "Perplexity support with this status code."
    )
