"""The import and keep routes, against Postgres and the app's own error handlers."""

import json
import uuid
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import patch

import fastapi
import pytest
from autogpt_libs.auth.dependencies import get_request_context
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from fastapi.routing import APIRoute
from httpx import ASGITransport, AsyncClient

from backend.api.middleware.body_limit import (
    MULTIPART_OVERHEAD,
    route_body_limit,
    upload_body_limit,
)
from backend.api.rest_api import app as rest_app
from backend.data.collections import db
from backend.data.collections.import_model import MAX_IMPORT_BYTES
from backend.data.user import get_or_create_user
from backend.util.test import SpinTestServer, acting_in

from . import import_routes

# The organization every collection and page here is made in.
ORG = "org-pages-test"

pytestmark = pytest.mark.asyncio(loop_scope="session")

FILE = b"invoice,amount\nINV-1,$40\nINV-2,$15\n"


@pytest.fixture
async def user_id(server: SpinTestServer) -> str:
    user = await get_or_create_user(
        {
            "sub": str(uuid.uuid4()),
            "email": f"import-{uuid.uuid4().hex[:8]}@example.com",
            "name": "Sam",
        }
    )
    return user.id


@pytest.fixture
async def client(user_id: str) -> AsyncIterator[AsyncClient]:
    app = fastapi.FastAPI(exception_handlers=rest_app.exception_handlers)
    app.include_router(import_routes.router, prefix="/api")
    app.dependency_overrides[get_jwt_payload] = lambda: _payload(user_id)
    app.dependency_overrides[get_request_context] = acting_in(ORG)
    with patch.object(import_routes, "is_feature_enabled", return_value=True):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as http:
            yield http


def _payload(user_id: str) -> dict[str, str]:
    return {"sub": user_id, "role": "user", "email": "sam@example.com"}


def _file(raw: bytes = FILE) -> dict[str, Any]:
    return {"file": ("invoices.csv", raw, "text/csv")}


async def test_a_file_is_previewed_then_imported(
    client: AsyncClient, user_id: str
) -> None:
    preview = await client.post("/api/collections/import/preview", files=_file())
    assert preview.status_code == 200, preview.text
    assert [c["type"] for c in preview.json()["columns"]] == ["text", "number"]

    settings = {"name": "Invoices", "key": "invoice", "columns": []}
    imported = await client.post(
        "/api/collections/import",
        files=_file(),
        data={"settings": json.dumps(settings)},
    )

    assert imported.status_code == 200, imported.text
    assert imported.json()["added"] == 2
    info = await db.get_collection(user_id, "Invoices", organization_id=ORG)
    assert info is not None and info.key_field == "invoice"


async def test_a_refused_import_answers_400_with_the_reason(
    client: AsyncClient,
) -> None:
    settings = {"name": "Invoices", "key": "nope", "columns": []}
    refused = await client.post(
        "/api/collections/import",
        files=_file(),
        data={"settings": json.dumps(settings)},
    )

    assert refused.status_code == 400
    assert "no column 'nope'" in refused.json()["detail"]

    garbled = await client.post(
        "/api/collections/import", files=_file(), data={"settings": "{"}
    )
    assert garbled.status_code == 400


async def test_a_file_over_the_size_limit_is_refused_413(client: AsyncClient) -> None:
    too_big = await client.post(
        "/api/collections/import/preview",
        files=_file(b"a\n" + b"x" * MAX_IMPORT_BYTES),
    )

    assert too_big.status_code == 413


@pytest.mark.parametrize("path", ["/collections/import/preview", "/collections/import"])
def test_an_import_reads_no_more_body_than_its_file_limit(path: str) -> None:
    (route,) = [
        r
        for r in import_routes.router.routes
        if isinstance(r, APIRoute) and r.path == path
    ]

    assert route_body_limit({"type": "http", "headers": [], "route": route}) == (
        MAX_IMPORT_BYTES + MULTIPART_OVERHEAD
    )
    assert MAX_IMPORT_BYTES + MULTIPART_OVERHEAD < upload_body_limit()


async def test_a_shown_table_is_kept(client: AsyncClient, user_id: str) -> None:
    kept = await client.post(
        "/api/collections/keep",
        json={
            "name": "Suppliers",
            "columns": ["Supplier", "Spend"],
            "rows": [["Oko", "$1,200"], ["Lumen", "$340"]],
        },
    )

    assert kept.status_code == 200, kept.text
    assert kept.json()["added"] == 2
    assert (
        await db.get_collection(user_id, "Suppliers", organization_id=ORG) is not None
    )


async def test_with_the_flag_off_every_route_answers_404(user_id: str) -> None:
    app = fastapi.FastAPI(exception_handlers=rest_app.exception_handlers)
    app.include_router(import_routes.router, prefix="/api")
    app.dependency_overrides[get_jwt_payload] = lambda: _payload(user_id)
    app.dependency_overrides[get_request_context] = acting_in(ORG)
    with patch.object(import_routes, "is_feature_enabled", return_value=False):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as http:
            preview = await http.post("/api/collections/import/preview", files=_file())
            kept = await http.post(
                "/api/collections/keep",
                json={"name": "X", "columns": ["a"], "rows": [["1"]]},
            )

    assert (preview.status_code, kept.status_code) == (404, 404)
