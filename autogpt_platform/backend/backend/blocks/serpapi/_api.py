import json
from pathlib import Path
from typing import Any

import aiohttp

from backend.sdk import APIKeyCredentials, BaseModel, Requests, SchemaField

SERPAPI_URL = "https://serpapi.com"

# USD cost of one search on SerpApi's Developer plan ($75 for 5,000 searches).
SEARCH_USD = 0.015

_PAYLOAD_DIR = Path(__file__).parent / "example_payloads"


class SerpApiOrganicResult(BaseModel):
    """Schema for a single organic Google result."""

    position: int = SchemaField(description="Rank of the result on the page")
    title: str = SchemaField(description="Title of the result page")
    link: str = SchemaField(description="URL of the result page")
    snippet: str = SchemaField(description="Snippet shown under the result", default="")
    source: str | None = SchemaField(
        description="Site name shown with the result", default=None
    )
    date: str | None = SchemaField(
        description="Date shown with the result, when there is one", default=None
    )


class SerpApiClient:
    """Thin async client for SerpApi's GET /search.json endpoint.

    SerpApi takes the key as the ``api_key`` query parameter, so redirects are
    not followed: one would carry the key to another URL.
    """

    def __init__(self, credentials: APIKeyCredentials):
        self.api_key = credentials.api_key.get_secret_value().strip()
        self.requests = Requests(
            trusted_origins=[SERPAPI_URL],
            raise_for_status=False,
            retry_max_attempts=1,
        )

    async def search(self, params: dict[str, str]) -> dict[str, Any]:
        """Runs one search and returns SerpApi's JSON.

        Raises ValueError unless SerpApi reports the search as finished. A
        search with no results is finished; an error, a search still running
        or an unreadable body is not.
        """
        response = None
        failure = ""
        try:
            response = await self.requests.get(
                f"{SERPAPI_URL}/search.json",
                params={**params, "api_key": self.api_key, "output": "json"},
                allow_redirects=False,
            )
        except aiohttp.ClientConnectorError:
            raise  # It names the host only, not the URL.
        except (aiohttp.ClientError, TimeoutError) as error:
            failure = type(error).__name__
        # Raised out here so the original, whose message can hold the URL and
        # so the key, isn't kept as this error's context.
        if response is None:
            raise ValueError(f"SerpApi request failed: {failure}")
        try:
            body = response.json()
        except ValueError:
            body = None
        if not isinstance(body, dict):
            body = {}
        if response.ok and search_status(body) == "Success":
            return body
        raise ValueError(
            f"SerpApi search failed with HTTP {response.status}: "
            f"{self._error_text(body)}"
        )

    def _error_text(self, body: dict[str, Any]) -> str:
        error = body.get("error")
        status = search_status(body)
        if isinstance(error, str) and error:
            text = error
        elif status:
            text = f"search status {status}"
        else:
            text = "unreadable response"
        return text.replace(self.api_key, "***") if self.api_key else text


def search_status(body: dict[str, Any]) -> str:
    metadata = body.get("search_metadata")
    if not isinstance(metadata, dict):
        return ""
    status = metadata.get("status")
    return status if isinstance(status, str) else ""


def organic_results(body: dict[str, Any]) -> list[SerpApiOrganicResult]:
    """Results without a title and link are skipped; badly typed optional
    fields are left empty."""
    rows = body.get("organic_results", [])
    if not isinstance(rows, list):
        raise ValueError("SerpApi returned malformed organic_results")
    return [
        SerpApiOrganicResult(
            position=_position(row, index),
            title=row["title"],
            link=row["link"],
            snippet=_text(row, "snippet") or "",
            source=_text(row, "source"),
            date=_text(row, "date"),
        )
        for index, row in enumerate(rows, start=1)
        if isinstance(row, dict) and _text(row, "title") and _text(row, "link")
    ]


def direct_answer(body: dict[str, Any]) -> str:
    """The answer Google shows above the results, when it shows one."""
    box = body.get("answer_box")
    if not isinstance(box, dict):
        return ""
    return next(
        (v for k in ("answer", "result", "snippet") if (v := _text(box, k))), ""
    )


def _text(row: dict[str, Any], key: str) -> str | None:
    value = row.get(key)
    return value if isinstance(value, str) and value else None


def _position(row: dict[str, Any], fallback: int) -> int:
    value = row.get("position")
    return value if isinstance(value, int) and not isinstance(value, bool) else fallback


def load_example_payload(name: str) -> dict[str, Any]:
    """A real SerpApi response, trimmed, for the block self-tests."""
    return json.loads((_PAYLOAD_DIR / f"{name}.json").read_text(encoding="utf-8"))
