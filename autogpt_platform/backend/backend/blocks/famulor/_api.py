"""Async client for the public Famulor REST API v1.

The host is fixed at ``https://app.famulor.io``: callers never pass a URL, so
nothing here reaches a user-supplied address. Requests authenticate with a
workspace API key (``fam_...``) as a Bearer token; the workspace is implied by
the key, so no tenant header is sent.
"""

import re
from typing import Any, Optional
from uuid import UUID

from backend.sdk import APIKeyCredentials, Requests, json
from backend.util.request import Response

from ._types import (
    CallDirection,
    CallStatus,
    FamulorAssistant,
    FamulorCall,
    FamulorCallStarted,
)

API_HOST = "https://app.famulor.io"
API_ROOT = f"{API_HOST}/api/v1"
MAX_PAGE_SIZE = 200
MAX_VARIABLE_LENGTH = 2000

# ASCII digits only: ``\d`` would also accept other Unicode decimal digits.
_E164 = re.compile(r"^\+[1-9][0-9]{7,14}$")


class FamulorAPIError(ValueError):
    """A non-2xx answer from Famulor, with the API's own error code and message.

    Subclasses ``ValueError`` so the platform reports it to the user as theirs
    to fix (bad key, missing plan feature, unknown ID, rate limit).
    """

    def __init__(self, status: int, code: str, message: str):
        self.status = status
        self.code = code
        label = f"{status} ({code})" if code else str(status)
        super().__init__(f"Famulor API error {label}: {message}")


class FamulorClient:
    """Thin wrapper over the Famulor REST API v1.

    Responses are unwrapped from the ``{"data": ..., "meta": ...}`` envelope
    and validated into the models in ``_types``.
    """

    def __init__(self, credentials: APIKeyCredentials):
        headers = {
            "Authorization": f"Bearer {credentials.api_key.get_secret_value()}",
            "Accept": "application/json",
        }
        self.requests = Requests(
            trusted_origins=[API_HOST],
            raise_for_status=False,
            extra_headers=headers,
        )
        # Starting a call must never be sent twice: no throttle retries and no
        # redirects for POST /calls.
        self.single_shot = Requests(
            trusted_origins=[API_HOST],
            raise_for_status=False,
            extra_headers=headers,
            retry_max_attempts=1,
        )

    async def _get(self, path: str, params: Optional[dict[str, Any]] = None) -> Any:
        response = await self.requests.request(
            "GET", f"{API_ROOT}{path}", params=clean_params(params or {})
        )
        return unwrap(response)

    async def list_assistants(
        self, *, limit: int = 50, offset: int = 0
    ) -> tuple[list[FamulorAssistant], int]:
        """Return one page of assistants and the total number available."""
        limit, offset = clamp_page(limit, offset)
        payload = await self._get("/assistants", {"limit": limit, "offset": offset})
        items = [FamulorAssistant.model_validate(a) for a in _as_list(payload)]
        return items, page_total(payload, len(items))

    async def list_calls(
        self,
        *,
        assistant_id: str = "",
        status: Optional[CallStatus] = None,
        direction: Optional[CallDirection] = None,
        created_from: str = "",
        created_to: str = "",
        query: str = "",
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[FamulorCall], int]:
        """Return one page of calls (newest first) and the total matching."""
        limit, offset = clamp_page(limit, offset)
        params: dict[str, Any] = {
            "assistant_id": optional_uuid(assistant_id, "Assistant ID"),
            "status": status.value if status else None,
            "direction": direction.value if direction else None,
            "from": created_from.strip() or None,
            "to": created_to.strip() or None,
            "q": query.strip() or None,
            "limit": limit,
            "offset": offset,
        }
        payload = await self._get("/calls", params)
        items = [FamulorCall.model_validate(c) for c in _as_list(payload)]
        return items, page_total(payload, len(items))

    async def get_call(self, call_id: str) -> tuple[FamulorCall, str]:
        """Return a call and its transcript as ``speaker: text`` lines."""
        call_id = require_uuid(call_id, "Call ID")
        payload = await self._get(f"/calls/{call_id}")
        data = _as_dict(payload)
        return FamulorCall.model_validate(data), transcript_text(data)

    async def create_call(
        self,
        *,
        assistant_id: str,
        to_number: str,
        phone_number_id: str = "",
        variables: Optional[dict[str, Any]] = None,
        wait_for_capacity: bool = False,
    ) -> FamulorCallStarted:
        """Start one outbound call. This dials a real phone number."""
        body: dict[str, Any] = {
            "assistant_id": require_uuid(assistant_id, "Assistant ID"),
            "to_number": require_e164(to_number),
        }
        caller_id = optional_uuid(phone_number_id, "Phone number ID")
        if caller_id and wait_for_capacity:
            raise ValueError(
                "Wait for capacity uses the assistant's assigned number. "
                "Leave Phone number ID empty or turn off Wait for capacity."
            )
        if caller_id:
            body["phone_number_id"] = caller_id
        cleaned = normalize_variables(variables or {})
        if cleaned:
            body["variables"] = cleaned
        if wait_for_capacity:
            body["wait_for_capacity"] = True

        response = await self.single_shot.request(
            "POST",
            f"{API_ROOT}/calls",
            json=body,
            allow_redirects=False,
        )
        data = _as_dict(unwrap(response))
        if response.status == 202 or data.get("queued") is True:
            return FamulorCallStarted(
                queued=True,
                scheduled_callback_id=str(data.get("scheduled_callback_id") or ""),
            )
        return FamulorCallStarted(
            call_id=str(data.get("id") or ""),
            status=str(data.get("status") or ""),
        )


# ---------------------------------------------------------------------------
# Helpers (module level so they can be unit-tested without a client)
# ---------------------------------------------------------------------------


def unwrap(response: Response) -> dict[str, Any]:
    """Raise ``FamulorAPIError`` for a non-2xx answer, else return the JSON body.

    Famulor errors use ``{"error": {"code": ..., "message": ...}}``.
    """
    body_text = response.text() or ""
    payload = json.loads(body_text, fallback=None) if body_text else None

    if not response.ok:
        code, message = "", ""
        if isinstance(payload, dict):
            error = payload.get("error")
            if isinstance(error, dict):
                code = str(error.get("code") or "")
                message = str(error.get("message") or "")
            elif isinstance(payload.get("message"), str):
                message = payload["message"]
        if not message:
            message = body_text.strip()[:200] or "request failed"
        if response.status in (401, 403) and not code:
            code = "unauthorized" if response.status == 401 else "forbidden"
        raise FamulorAPIError(response.status, code, message)

    if not isinstance(payload, dict) or "data" not in payload:
        raise RuntimeError(
            f"Famulor returned a {response.status} without the expected "
            f"JSON envelope: {body_text[:200]}"
        )
    return payload


def _as_list(payload: dict[str, Any]) -> list[dict[str, Any]]:
    data = payload.get("data")
    if not isinstance(data, list):
        raise RuntimeError("Famulor returned an unexpected list response")
    return [item for item in data if isinstance(item, dict)]


def _as_dict(payload: dict[str, Any]) -> dict[str, Any]:
    data = payload.get("data")
    if not isinstance(data, dict):
        raise RuntimeError("Famulor returned an unexpected object response")
    return data


def page_total(payload: dict[str, Any], fallback: int) -> int:
    """Read ``meta.pagination.total`` when the API sent it."""
    meta = payload.get("meta")
    if isinstance(meta, dict):
        pagination = meta.get("pagination")
        if isinstance(pagination, dict) and isinstance(pagination.get("total"), int):
            return pagination["total"]
    return fallback


def clean_params(params: dict[str, Any]) -> dict[str, Any]:
    """Drop unset query values; aiohttp refuses ``None``."""
    return {k: v for k, v in params.items() if v is not None and v != ""}


def clamp_page(limit: int, offset: int) -> tuple[int, int]:
    """Clamp pagination to the API bounds (limit 1-200, offset >= 0)."""
    return max(1, min(int(limit), MAX_PAGE_SIZE)), max(0, int(offset))


def require_uuid(value: str, label: str) -> str:
    text = (value or "").strip()
    if not text:
        raise ValueError(f"{label} is required.")
    try:
        UUID(text)
    except ValueError as exc:
        raise ValueError(f"{label} must be a UUID, got {text!r}.") from exc
    return text


def optional_uuid(value: str, label: str) -> Optional[str]:
    text = (value or "").strip()
    return require_uuid(text, label) if text else None


def require_e164(value: str) -> str:
    text = (value or "").strip().replace(" ", "")
    if not _E164.fullmatch(text):
        raise ValueError(
            "Phone number must be in E.164 format, for example +4930123456."
        )
    return text


def normalize_variables(value: dict[str, Any]) -> dict[str, str | int | float | bool]:
    """Keep flat string/number/boolean values; the API rejects nested values."""
    cleaned: dict[str, str | int | float | bool] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError("Variable names must be non-empty strings.")
        if isinstance(item, (bool, int, float)):
            cleaned[key] = item
        elif isinstance(item, str):
            if len(item) > MAX_VARIABLE_LENGTH:
                raise ValueError(
                    f"Variable {key!r} is longer than {MAX_VARIABLE_LENGTH} characters."
                )
            cleaned[key] = item
        else:
            raise ValueError(f"Variable {key!r} must be a string, number or boolean.")
    return cleaned


def transcript_text(call: dict[str, Any]) -> str:
    """Flatten a call transcript into ``speaker: text`` lines.

    Prefers the API's ready-made ``structured_transcript``; otherwise walks
    ``transcript.items`` and skips tool-call entries without spoken text.
    """
    structured = call.get("structured_transcript")
    if isinstance(structured, str) and structured.strip():
        return structured.strip()

    transcript = call.get("transcript")
    items = transcript.get("items") if isinstance(transcript, dict) else transcript
    if not isinstance(items, list):
        return ""
    lines: list[str] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        text = _content_text(item.get("content", item.get("text")))
        if text:
            role = item.get("role") or item.get("sender") or "message"
            lines.append(f"{role}: {text}")
    return "\n".join(lines)


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [_content_text(part) for part in content]
        return " ".join(p for p in parts if p).strip()
    if isinstance(content, dict):
        for key in ("text", "transcript", "content"):
            value = content.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return ""
