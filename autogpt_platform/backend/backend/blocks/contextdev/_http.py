from typing import Any


class HTTPClientError(Exception):
    def __init__(self, status_code: int, message: str, request_id: str | None = None):
        self.status_code = status_code
        self.request_id = request_id
        super().__init__(message)


class HTTPServerError(Exception):
    def __init__(self, status_code: int, message: str, request_id: str | None = None):
        self.status_code = status_code
        self.request_id = request_id
        super().__init__(message)


def _request_id(response: Any) -> str | None:
    try:
        payload = response.json()
        if isinstance(payload, dict) and isinstance(payload.get("request_id"), str):
            return payload["request_id"]
    except Exception:
        pass
    return response.headers.get("x-request-id") or response.headers.get("request-id")


def _error_detail(response: Any) -> str:
    try:
        payload: Any = response.json()
        if isinstance(payload, dict):
            for key in ("error", "message", "detail"):
                val = payload.get(key)
                if isinstance(val, str) and val.strip():
                    return val.strip()
                if isinstance(val, dict) and isinstance(val.get("message"), str):
                    return val["message"].strip()
    except Exception:
        pass
    return response.text[:300].strip() if response.text else "Unknown error"


def raise_for_status(response: Any, operation: str) -> None:
    status = response.status_code
    if 200 <= status < 300:
        return
    req_id = _request_id(response)
    detail = _error_detail(response)
    msg = f"Context.dev {operation} failed ({status}): {detail}"
    if 400 <= status < 500:
        raise HTTPClientError(status, msg, request_id=req_id)
    raise HTTPServerError(status, msg, request_id=req_id)
