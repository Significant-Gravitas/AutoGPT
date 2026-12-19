"""Thin async client for the TinyFish Search, Fetch and Agent APIs."""

import asyncio
from typing import Any

from aiohttp import ClientError, ClientTimeout

from backend.sdk import APIKeyCredentials, Requests
from backend.util.request import Response

TINYFISH_SEARCH_URL = "https://api.search.tinyfish.ai"
TINYFISH_FETCH_URL = "https://api.fetch.tinyfish.ai"
TINYFISH_AGENT_URL = "https://agent.tinyfish.ai"

SEARCH_TIMEOUT_SECONDS = 60
FETCH_TIMEOUT_SECONDS = 150
# Web agent runs work through a site step by step and can take minutes.
AGENT_TIMEOUT_SECONDS = 600


async def search(credentials: APIKeyCredentials, params: dict[str, str]) -> Any:
    """GET https://api.search.tinyfish.ai with the query parameters."""
    return await _call(
        credentials,
        TINYFISH_SEARCH_URL,
        "GET",
        f"{TINYFISH_SEARCH_URL}/",
        SEARCH_TIMEOUT_SECONDS,
        params=params,
    )


async def fetch(credentials: APIKeyCredentials, body: dict[str, Any]) -> Any:
    """POST https://api.fetch.tinyfish.ai with up to 10 URLs."""
    return await _call(
        credentials,
        TINYFISH_FETCH_URL,
        "POST",
        f"{TINYFISH_FETCH_URL}/",
        FETCH_TIMEOUT_SECONDS,
        json=body,
    )


async def run_agent(credentials: APIKeyCredentials, body: dict[str, Any]) -> Any:
    """POST /v1/automation/run and wait for the run to finish."""
    return await _call(
        credentials,
        TINYFISH_AGENT_URL,
        "POST",
        f"{TINYFISH_AGENT_URL}/v1/automation/run",
        AGENT_TIMEOUT_SECONDS,
        json=body,
        # A retry would start a second, separately billed run.
        retry_max_attempts=1,
    )


async def _call(
    credentials: APIKeyCredentials,
    origin: str,
    method: str,
    url: str,
    timeout_seconds: int,
    retry_max_attempts: int = 3,
    **kwargs: Any,
) -> Any:
    requests = Requests(
        trusted_origins=[origin],
        raise_for_status=False,
        retry_max_attempts=retry_max_attempts,
        extra_headers={"X-API-Key": credentials.api_key.get_secret_value()},
    )
    try:
        async with asyncio.timeout(timeout_seconds):
            response = await requests.request(
                method,
                url,
                # Requests re-sends extra_headers on every hop and only strips
                # Authorization/Cookie, so a redirect would leak X-API-Key.
                allow_redirects=False,
                timeout=ClientTimeout(total=timeout_seconds),
                **kwargs,
            )
    except (ClientError, TimeoutError) as e:
        raise ValueError(f"Could not reach TinyFish: {type(e).__name__} {e}") from e
    if not response.ok:
        raise ValueError(
            f"TinyFish request failed with HTTP {response.status}: "
            f"{_error_message(response)}"
        )
    return response.json()


def _error_message(response: Response) -> str:
    """Pull the message out of TinyFish's {"error": {"code", "message"}} body."""
    try:
        body = response.json()
    except ValueError:
        body = None
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict) and isinstance(error.get("message"), str):
            return error["message"]
        if isinstance(error, str):
            return error
    return response.text()[:500]
