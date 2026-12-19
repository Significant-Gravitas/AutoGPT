"""The platform API bounds every request body by the route it reaches, the
mounted apps' routes included."""

import json
import logging
import re
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import pytest
import pytest_mock
from fastapi import Request
from fastapi.routing import APIRoute
from starlette.formparsers import FormParser
from starlette.routing import Mount

from backend.api import rest_api
from backend.api.external.v2 import global_rate_limit
from backend.api.features.integrations.router import WEBHOOK_PAYLOAD_LIMIT
from backend.api.features.oauth import TOKEN_REQUEST_BODY_LIMIT
from backend.api.middleware.body_limit import (
    MULTIPART_REQUIRED,
    NOT_MULTIPART,
    MiB,
    route_body_limit,
    settings,
    upload_body_limit,
)

MULTIPART = "multipart/form-data; boundary=x"
# A media type that only starts like the one an upload takes.
NEARLY_MULTIPART = "multipart/form-datax; boundary=x"
JSON = "application/json"
URLENCODED = "application/x-www-form-urlencoded"
CHUNKED = {"transfer-encoding": "chunked"}
VALID_TOKEN = {"authorization": "Bearer good"}

# Every uvicorn server the backend starts, and why its request bodies are bounded.
SERVERS = {
    "backend/api/rest_api.py": "RequestBodyLimitMiddleware on the app",
    "backend/api/ws_api.py": "websockets only; no route takes a body",
    "backend/util/service.py": "internal; the service key is checked first",
}


async def test_a_signed_in_body_over_the_limit_is_refused_unparsed():
    limit = _default_limit()
    with _signed_in():
        sent = await _post(
            "/api/internal/graphs",
            [b"{", b" " * limit, b"}"],
            {"content-type": JSON, **CHUNKED, **VALID_TOKEN},
        )

    assert sent.status == 413
    assert not sent.parsed
    assert sent.received <= limit + 1


async def test_the_refusal_names_the_limit_as_a_size_a_person_reads():
    """The upload toast shows this detail."""
    sent = await _post(
        "/external-api/v1/blocks/0/execute",
        [b"{}"],
        {"content-type": JSON, "content-length": str(_default_limit() + 1)},
    )

    assert sent.status == 413
    assert json.loads(sent.content) == {
        "detail": "The request is too large. The limit is "
        f"{settings.config.max_request_body_mb} MB."
    }


async def test_a_declared_length_over_the_limit_is_refused_before_any_byte_is_read():
    """On the mounted external API, as on the app's own routes."""
    sent = await _post(
        "/external-api/v1/blocks/0/execute",
        [b"{}"],
        {"content-type": JSON, "content-length": str(_default_limit() + 1)},
    )

    assert sent.status == 413
    assert sent.received == 0


async def test_an_upload_route_takes_a_multipart_body_above_the_default_limit():
    """Refused for its missing token, not its size: the whole body was let through."""
    body = [b"--x\r\n", b"A" * (_default_limit() + MiB)]

    sent = await _post("/api/internal/files/upload", body, {"content-type": MULTIPART})

    assert sent.status == 401
    assert sent.received == sum(map(len, body))


async def test_a_file_of_exactly_the_largest_allowed_size_fits_with_its_framing(
    monkeypatch: pytest.MonkeyPatch,
):
    """The allowance covers the multipart headers around the file, not only the file."""
    monkeypatch.setattr(settings.config, "upload_file_size_limit_mb", 2)
    monkeypatch.setattr(settings.config, "max_file_size_mb", 1)
    body = [
        b'--x\r\nContent-Disposition: form-data; name="file"; filename="f.bin"\r\n\r\n',
        b"A" * (2 * MiB),
        b"\r\n--x--\r\n",
    ]

    sent = await _post("/api/internal/files/upload", body, {"content-type": MULTIPART})

    assert sent.status == 401
    assert sent.received == sum(map(len, body))


@pytest.mark.parametrize("framing", [{}, CHUNKED], ids=["declared", "chunked"])
async def test_an_upload_route_refuses_a_body_that_is_not_multipart_unparsed(
    framing: dict[str, str], mocker: pytest_mock.MockFixture
):
    parsed_field = mocker.spy(FormParser, "on_field_end")
    fields = b"a&" * 1024
    with _signed_in():
        sent = await _post(
            "/api/internal/files/upload",
            [fields, fields],
            {"content-type": URLENCODED, **framing, **VALID_TOKEN},
        )

    assert sent.status == 415
    assert json.loads(sent.content) == {"detail": MULTIPART_REQUIRED}
    assert parsed_field.call_count == 0
    # Refused on its declared length, or else on the first chunk read.
    assert sent.received == (len(fields) if framing else 0)


def test_an_upload_route_gives_no_allowance_to_a_type_that_only_starts_as_multipart():
    """``multipart/form-datax`` is not the type an upload takes, so it gets the
    allowance of a body that is not multipart, not the file-sized one."""
    route = _routes()["/api/internal/files/upload"]
    assert route_body_limit(_matched(route, MULTIPART)) == upload_body_limit()
    assert route_body_limit(_matched(route, NEARLY_MULTIPART)) == NOT_MULTIPART


@pytest.mark.parametrize(
    "path,content_type,body,limit,cap",
    [
        (
            "/api/internal/oauth/token",
            URLENCODED,
            b"a&" * TOKEN_REQUEST_BODY_LIMIT,
            "body_bytes",
            TOKEN_REQUEST_BODY_LIMIT,
        ),
        (
            "/api/internal/files/upload",
            URLENCODED,
            b"a&" * 1024,
            "multipart_required",
            NOT_MULTIPART,
        ),
    ],
    ids=["token-body", "upload-not-multipart"],
)
async def test_a_limit_a_caller_hits_is_reported(
    caplog, path: str, content_type: str, body: bytes, limit: str, cap: int
):
    """A caller who hits one of these limits must not go unnoticed, and the
    report carries the size but never the body."""
    with caplog.at_level(logging.ERROR, logger="backend.api.middleware.body_limit"):
        with _signed_in():
            await _post(path, [body], {"content-type": content_type, **VALID_TOKEN})

    hits = [r for r in caplog.records if r.getMessage() == "Request body limit reached"]
    assert len(hits) == 1
    assert (hits[0].path, hits[0].method) == (path, "POST")
    assert (hits[0].limit, hits[0].cap) == (limit, cap)
    assert hits[0].measured == len(body)
    assert "aaaa" not in caplog.text


async def test_a_mounted_upload_route_refuses_a_body_that_is_not_multipart_unread(
    mocker: pytest_mock.MockFixture,
):
    parsed_field = mocker.spy(FormParser, "on_field_end")
    sent = await _post(
        "/api/v2/files/upload", [b"a&" * 1024], {"content-type": URLENCODED}
    )

    assert sent.status == 415
    assert json.loads(sent.content)["error"]["code"] == "unsupported_media_type"
    assert sent.received == 0
    assert parsed_field.call_count == 0


async def test_the_token_endpoint_refuses_a_form_larger_than_a_token_request_unparsed(
    mocker: pytest_mock.MockFixture,
):
    parsed_field = mocker.spy(FormParser, "on_field_end")
    route = _routes()["/api/internal/oauth/token"]
    assert route_body_limit(_matched(route, URLENCODED)) == TOKEN_REQUEST_BODY_LIMIT

    sent = await _post(
        "/api/internal/oauth/token",
        [b"a&" * (TOKEN_REQUEST_BODY_LIMIT // 2 + 1)],
        {"content-type": URLENCODED, **CHUNKED},
    )

    assert sent.status == 413
    assert parsed_field.call_count == 0


async def test_a_mounted_app_that_bounds_its_own_bodies_answers_in_its_own_shape():
    """v2 counts the body itself; the platform limit stands aside for it."""

    async def no_rate_limit(self, scope, receive, send):
        await self.app(scope, receive, send)

    with patch.object(
        global_rate_limit.GlobalRateLimitMiddleware, "__call__", no_rate_limit
    ):
        sent = await _post(
            "/api/v2/graphs", [b" " * MiB] * 11, {"content-type": JSON, **CHUNKED}
        )

    assert sent.status == 413
    assert json.loads(sent.content)["error"]["code"] == "payload_too_large"


@pytest.mark.parametrize(
    "path",
    [
        "/api/internal/files/upload",
        "/api/internal/workspace/files/upload",
        "/api/internal/store/submissions/media",
        "/api/internal/skills/package",
        "/api/internal/oauth/apps/{app_id}/logo/upload",
        "/api/internal/onboarding/brain-dump/parts",
    ],
)
def test_every_upload_route_gets_room_for_its_file(path: str):
    """A route whose file parameter isn't recognised would refuse its uploads."""
    route = _routes()[path]

    assert route_body_limit(_matched(route, MULTIPART)) == upload_body_limit()
    assert route_body_limit(_matched(route, JSON)) == NOT_MULTIPART
    assert route_body_limit(_matched(route, URLENCODED)) == NOT_MULTIPART


def test_webhook_ingress_takes_the_largest_provider_payload():
    route = _routes()[
        "/api/internal/integrations/{provider}/webhooks/{webhook_id}/ingress"
    ]

    assert route_body_limit(_matched(route, JSON)) == WEBHOOK_PAYLOAD_LIMIT


def test_every_uvicorn_server_the_backend_starts_is_accounted_for():
    """A new uvicorn server would take bodies without the platform API's limit."""
    backend = Path(__file__).parents[2]
    starts = {
        path.relative_to(backend.parent).as_posix()
        for path in backend.rglob("*.py")
        if not path.name.endswith("_test.py")
        and re.search(r"\buvicorn\.(run|Server)\(", path.read_text())
    }

    assert starts == set(SERVERS)


class _Sent:
    def __init__(self, status: int, content: bytes, received: int, parsed: bool):
        self.status = status
        self.content = content
        self.received = received
        self.parsed = parsed


async def _post(path: str, chunks: list[bytes], headers: dict[str, str]) -> _Sent:
    """Call the platform API as uvicorn would, the body in `chunks`. Returns
    the answer, how much body the app read and whether FastAPI parsed it."""
    if "transfer-encoding" not in headers:
        headers = {"content-length": str(sum(map(len, chunks))), **headers}
    pending = list(chunks)
    received = 0

    async def receive():
        nonlocal received
        if not pending:
            return {"type": "http.disconnect"}
        body = pending.pop(0)
        received += len(body)
        return {"type": "http.request", "body": body, "more_body": bool(pending)}

    sent: list[dict] = []

    async def send(message: dict) -> None:
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": [(k.encode(), v.encode()) for k, v in headers.items()],
        "client": ("127.0.0.1", 50000),
        "server": ("testserver", 80),
    }
    parsed: list[str] = []
    with ExitStack() as stack:
        for name in ("json", "form"):
            stack.enter_context(patch.object(Request, name, _spy(name, parsed)))
        await rest_api.app(scope, receive, send)
    start = next(m for m in sent if m["type"] == "http.response.start")
    content = b"".join(m.get("body", b"") for m in sent if "body" in m)
    return _Sent(start["status"], content, received, bool(parsed))


def _spy(name: str, parsed: list[str]):
    real = getattr(Request, name)

    def parse(self, *args, **kwargs):
        parsed.append(name)
        return real(self, *args, **kwargs)

    return parse


@contextmanager
def _signed_in():
    payload = {"sub": "user-1", "sid": "session-1", "role": "authenticated"}
    sessions = Mock(is_auth_session_active=AsyncMock(return_value=True))
    with (
        patch(
            "autogpt_libs.auth.jwt_utils.parse_jwt_token_async",
            AsyncMock(return_value=payload),
        ),
        patch("backend.api.session_auth.auth_session_db", return_value=sessions),
    ):
        yield


def _default_limit() -> int:
    return settings.config.max_request_body_mb * MiB


def _routes() -> dict[str, APIRoute]:
    return dict(_walk(rest_api.app.routes, ""))


def _walk(routes, prefix: str):
    for route in routes:
        if isinstance(route, Mount):
            yield from _walk(route.routes, prefix + route.path)
        elif isinstance(route, APIRoute):
            yield prefix + route.path, route


def _matched(route: APIRoute, content_type: str) -> dict:
    return {"route": route, "headers": [(b"content-type", content_type.encode())]}
