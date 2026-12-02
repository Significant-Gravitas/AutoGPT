"""Sending a MrScraper request and reading its answer.

``send`` makes one attempt: a retried scrape can be billed again, and MrScraper
retries a blocked page itself (``maxRetries``).
"""

from typing import Any

from aiohttp import ClientError, ClientTimeout

from backend.data.execution import ExecutionContext
from backend.sdk import APIKeyCredentials, MediaFileType, Requests, store_media_file
from backend.util.request import Response

from ._requests import MrScraperRequest


class MrScraperError(ValueError):
    """MrScraper refused the request or did not answer."""


async def send(credentials: APIKeyCredentials, request: MrScraperRequest) -> Any:
    """Send one request and return the decoded body (JSON or text)."""
    api_key = credentials.api_key.get_secret_value()
    requests = Requests(
        trusted_origins=[request.url],
        raise_for_status=False,
        retry_max_attempts=1,
        extra_headers={"x-api-token": api_key, "Authorization": f"Bearer {api_key}"},
        sensitive_headers=["x-api-token"],
    )
    try:
        response = await requests.request(
            request.method,
            request.url,
            params=request.query or None,
            json=request.body,
            allow_redirects=False,
            timeout=ClientTimeout(total=request.deadline_seconds),
        )
    except TimeoutError as e:
        raise MrScraperError(
            f"MrScraper did not answer within {request.deadline_seconds} seconds."
        ) from e
    except ClientError as e:
        raise MrScraperError(f"Could not reach MrScraper: {type(e).__name__}") from e
    body = _decode(response)
    if not response.ok:
        raise MrScraperError(
            f"MrScraper returned HTTP {response.status}: {error_message(body)}"
        )
    return body


def error_message(body: Any) -> str:
    """The API's own explanation of a failed or unexpected answer."""
    if isinstance(body, dict):
        parts = [
            str(body[key])
            for key in ("message", "data", "error", "errors")
            if isinstance(body.get(key), str) and body[key]
        ]
        parts += _validation_errors(body.get("detail"))
        if parts:
            return ": ".join(dict.fromkeys(parts))
    text = str(body).strip()
    return text[:500] if text else "no details"


async def store_screenshot(
    screenshot: str, execution_context: ExecutionContext
) -> MediaFileType:
    return await store_media_file(
        file=MediaFileType(png_data_uri(screenshot)),
        execution_context=execution_context,
        return_format="for_block_output",
    )


def png_data_uri(screenshot: str) -> str:
    """The API returns a bare base64 PNG; make it a data URI the platform stores."""
    if screenshot.startswith("data:"):
        return screenshot
    return f"data:image/png;base64,{screenshot}"


def _decode(response: Response) -> Any:
    if "json" in response.headers.get("content-type", "").lower():
        try:
            return response.json()
        except ValueError:
            pass
    return response.text()


def _validation_errors(detail: Any) -> list[str]:
    """Field errors of a 422 answer, such as "prompt: String should have at most
    8000 characters"."""
    if isinstance(detail, str):
        return [detail]
    if not isinstance(detail, list):
        return []
    return [
        f"{_location(item)}: {item['msg']}" if _location(item) else item["msg"]
        for item in detail
        if isinstance(item, dict) and isinstance(item.get("msg"), str)
    ]


def _location(item: dict[str, Any]) -> str:
    return ".".join(str(part) for part in item.get("loc") or [] if part != "body")
