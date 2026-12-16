"""Graph version parameters and body fields are bounded to signed 32-bit positive integers.

An unbounded graph version reached Postgres via Prisma (`Int` / `INT4`) and
answered 500 when it was out of 32-bit signed integer range.
"""

from collections.abc import Iterator
from unittest.mock import AsyncMock

import fastapi
import fastapi.testclient
import pytest
import pytest_mock
from fastapi import FastAPI
from prisma.enums import APIKeyPermission
from starlette.routing import Mount

from backend.api.external.v2.errors import add_v2_exception_handlers
from backend.api.external.v2.graphs import graphs_router
from backend.api.external.v2.tenancy import TenantContext, require_auth
from backend.api.rest_api import app

MAX_INT32 = 2_147_483_647

_EXPECTED_PARAM_OPERATIONS = {
    ("GET /api/library/agents/by-graph/{graph_id}", "version"),
    ("GET /api/graphs/{graph_id}", "version"),
    ("GET /api/graphs/{graph_id}/versions/{version}", "version"),
    ("POST /api/graphs/{graph_id}/execute/{graph_version}", "graph_version"),
    ("GET /api/v2/graphs/{graph_id}", "version"),
    (
        "POST /external-api/v1/graphs/{graph_id}/execute/{graph_version}",
        "graph_version",
    ),
}


def test_every_graph_version_parameter_is_bounded_to_positive_int32() -> None:
    found: dict[tuple[str, str], dict] = {}
    for prefix, served in _apps():
        spec = served.openapi()
        for path, operations in spec["paths"].items():
            for method, operation in operations.items():
                for param in operation.get("parameters", []):
                    key = (f"{method.upper()} {prefix}{path}", param["name"])
                    if key in _EXPECTED_PARAM_OPERATIONS:
                        found[key] = _integer_bounds(param["schema"])

    assert set(found) == _EXPECTED_PARAM_OPERATIONS
    unbounded = {
        key: bounds
        for key, bounds in found.items()
        if bounds.get("minimum", 0) < 1
        or bounds.get("maximum", MAX_INT32 + 1) > MAX_INT32
    }
    assert not unbounded, f"Unbounded graph versions: {unbounded}"


def test_active_graph_version_schemas_are_bounded_to_positive_int32() -> None:
    v1_schemas = app.openapi()["components"]["schemas"]
    v1_field = v1_schemas["SetGraphActiveVersion"]["properties"]["active_graph_version"]
    assert v1_field.get("minimum", 0) >= 1
    assert v1_field.get("maximum", MAX_INT32 + 1) <= MAX_INT32

    v2_app = next(served for prefix, served in _apps() if prefix == "/api/v2")
    v2_schemas = v2_app.openapi()["components"]["schemas"]
    v2_field = v2_schemas["GraphSetActiveVersionRequest"]["properties"][
        "active_graph_version"
    ]
    assert v2_field.get("minimum", 0) >= 1
    assert v2_field.get("maximum", MAX_INT32 + 1) <= MAX_INT32


@pytest.mark.parametrize(
    "version,refused",
    [
        (1, False),
        (MAX_INT32, False),
        (0, True),
        (-1, True),
        (-2_147_483_649, True),
        (MAX_INT32 + 1, True),
        (2**63, True),
    ],
)
def test_v2_graph_routes_refuse_out_of_range_versions(
    version: int, refused: bool, mocker: pytest_mock.MockFixture
) -> None:
    v2_test_app = fastapi.FastAPI()
    v2_test_app.include_router(graphs_router, prefix="/graphs")
    add_v2_exception_handlers(v2_test_app)
    auth = TenantContext(
        user_id="test-user-id",
        scopes=list(APIKeyPermission),
        type="api_key",
        organization_id="test-org-id",
    )
    v2_test_app.dependency_overrides[require_auth] = lambda: auth
    mocker.patch(
        "backend.api.external.v2.tenancy.assert_resource_role",
        new_callable=AsyncMock,
    )

    get_version = mocker.patch(
        "backend.api.external.v2.graphs._get_graph_version",
        new_callable=AsyncMock,
        return_value=None,
    )
    set_active = mocker.patch(
        "backend.api.external.v2.graphs.graph_db.get_graph",
        new_callable=AsyncMock,
        return_value=None,
    )

    with fastapi.testclient.TestClient(v2_test_app) as client:
        get_res = client.get("/graphs/graph-1", params={"version": version})
        put_res = client.put(
            "/graphs/graph-1/versions/active",
            json={"active_graph_version": version},
        )

    assert get_res.status_code == (422 if refused else 404)
    assert put_res.status_code == (422 if refused else 404)
    assert get_version.await_count == (0 if refused else 1)
    assert set_active.await_count == (0 if refused else 1)


def _integer_bounds(schema: dict) -> dict:
    if "anyOf" in schema:
        for branch in schema["anyOf"]:
            if branch.get("type") == "integer":
                return branch
    return schema


def _apps(served: FastAPI = app, prefix: str = "") -> Iterator[tuple[str, FastAPI]]:
    yield prefix, served
    for route in served.routes:
        if isinstance(route, Mount) and isinstance(route.app, FastAPI):
            yield from _apps(route.app, prefix + route.path)
