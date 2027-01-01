import json
from enum import Enum
from typing import Any

from backend.sdk import APIKeyCredentials, BaseModel, Requests, SchemaField

AUTOM_API_URL = "https://api.autom.dev"

# USD cost of one successful Autom request on the Starter plan.
REQUEST_COST_USD = 0.001


class AutomEngine(Enum):
    """Search engines served by the Autom SERP API."""

    GOOGLE = "google"
    GOOGLE_NEWS = "google_news"
    BING = "bing"
    BRAVE = "brave"
    DUCKDUCKGO = "duckduckgo"
    YAHOO = "yahoo"


ENGINE_PATHS: dict[AutomEngine, str] = {
    AutomEngine.GOOGLE: "/v1/google/search",
    AutomEngine.GOOGLE_NEWS: "/v1/google/news",
    AutomEngine.BING: "/v1/bing/search",
    AutomEngine.BRAVE: "/v1/brave/search",
    AutomEngine.DUCKDUCKGO: "/v1/duckduckgo/search",
    AutomEngine.YAHOO: "/v1/yahoo/search",
}


class AutomSearchResult(BaseModel):
    """Schema for a single organic result returned by Autom."""

    title: str = SchemaField(description="Title of the result page")
    url: str = SchemaField(description="URL of the result page")
    snippet: str = SchemaField(
        description="Snippet the search engine shows for the result", default=""
    )
    date: str | None = SchemaField(
        description="Publication date, when the engine returns one (news)",
        default=None,
    )


class AutomClient:
    """Thin async REST client for api.autom.dev.

    Every engine answers {"organic_results": [...]} on success and
    {"error": "message"} on failure.
    """

    def __init__(self, credentials: APIKeyCredentials):
        self.requests = Requests(
            trusted_origins=[AUTOM_API_URL],
            raise_for_status=False,
            extra_headers={"x-api-key": credentials.api_key.get_secret_value()},
        )

    async def search(
        self, engine: AutomEngine, params: dict[str, str]
    ) -> dict[str, Any]:
        response = await self.requests.get(
            f"{AUTOM_API_URL}{ENGINE_PATHS[engine]}", params=params
        )
        if response.ok:
            return response.json()
        raise ValueError(error_message(response.text(), response.status))


def build_params(
    engine: AutomEngine, query: str, country: str, language: str, page: int
) -> dict[str, str]:
    """Query parameters for one engine; Bing takes `cc` and no `hl`."""
    params = {"query": query}
    if country:
        params["cc" if engine == AutomEngine.BING else "gl"] = country.lower()
    if language and engine != AutomEngine.BING:
        params["hl"] = language.lower()
    if page > 1:
        params["page"] = str(page)
    return params


def parse_results(response: dict[str, Any], limit: int) -> list[AutomSearchResult]:
    """Organic results with a link, capped at `limit`."""
    rows = response.get("organic_results")
    if not isinstance(rows, list):
        return []
    results = [
        AutomSearchResult(
            title=row.get("title") or "",
            url=row["link"],
            snippet=row.get("snippet") or "",
            date=row.get("date"),
        )
        for row in rows
        if isinstance(row, dict) and isinstance(row.get("link"), str)
    ]
    return results[:limit]


def error_message(body: str, status: int) -> str:
    """The API's {"error": "..."} message, or the HTTP status."""
    try:
        payload = json.loads(body)
    except ValueError:
        payload = None
    if isinstance(payload, dict) and isinstance(payload.get("error"), str):
        return f"Autom API error (HTTP {status}): {payload['error']}"
    return f"Autom API request failed with HTTP {status}"
