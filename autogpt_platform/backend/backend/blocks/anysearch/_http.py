from uuid import UUID

import aiohttp

from backend.util.request import HTTPClientError, HTTPServerError, Response

EXPECTED_ERRORS = (
    ValueError,
    HTTPClientError,
    HTTPServerError,
    aiohttp.ClientError,
    TimeoutError,
)


class AnySearchHTTPClientError(HTTPClientError):
    def __init__(self, status_code: int, request_id: str):
        super().__init__(_error_message(status_code, request_id), status_code)
        self.request_id = request_id


class AnySearchHTTPServerError(HTTPServerError):
    def __init__(self, status_code: int, request_id: str):
        super().__init__(_error_message(status_code, request_id), status_code)
        self.request_id = request_id


def raise_for_status(response: Response) -> None:
    if 400 <= response.status <= 499:
        raise AnySearchHTTPClientError(response.status, _request_id(response))
    if 500 <= response.status <= 599:
        raise AnySearchHTTPServerError(response.status, _request_id(response))


def response_body(response: Response, operation: str) -> dict:
    raise_for_status(response)
    if not response.ok:
        raise ValueError(
            f"AnySearch {operation} request failed with HTTP {response.status}"
        )
    try:
        body = response.json()
    except ValueError as e:
        raise ValueError(
            f"AnySearch {operation} response is not valid JSON: {type(e).__name__}"
        ) from None
    if isinstance(body, dict) and body.get("request_id") in (None, ""):
        if request_id := _header_request_id(response):
            body["request_id"] = request_id
    return body


def _error_message(status_code: int, request_id: str) -> str:
    return (
        f"AnySearch request failed with HTTP {status_code}: "
        "upstream returned an error (details withheld) "
        f"(request_id: {request_id})"
    )


def _request_id(response: Response) -> str:
    try:
        body = response.json()
    except ValueError:
        body = None
    if isinstance(body, dict):
        request_id = _validated_request_id(body.get("request_id"))
        if request_id:
            return request_id
    return _header_request_id(response)


def _header_request_id(response: Response) -> str:
    return _validated_request_id(response.headers.get("X-Request-ID"))


def _validated_request_id(value: object) -> str:
    """Only expose documented UUID v4 IDs from headers and HTTP errors."""
    if not isinstance(value, str):
        return ""
    try:
        request_id = UUID(value)
    except ValueError:
        return ""
    return str(request_id) if request_id.version == 4 else ""
