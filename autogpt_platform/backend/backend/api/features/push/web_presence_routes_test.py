"""The route a web tab reports through whether it is in use."""

from unittest.mock import AsyncMock

import fastapi
import fastapi.testclient
import pytest
from autogpt_libs.auth.dependencies import get_request_context
from autogpt_libs.auth.jwt_utils import get_jwt_payload

from backend.api.features.push import routes

app = fastapi.FastAPI()
app.include_router(routes.router)
client = fastapi.testclient.TestClient(app)


@pytest.fixture
def signed_in(mock_jwt_user):
    app.dependency_overrides[get_jwt_payload] = mock_jwt_user["get_jwt_payload"]
    app.dependency_overrides[get_request_context] = mock_jwt_user["get_request_context"]
    yield
    app.dependency_overrides.clear()


def test_the_route_records_the_callers_tab(signed_in, mocker, test_user_id: str):
    report = mocker.patch.object(routes, "report_web_tab", AsyncMock())

    response = client.post("/web-presence", json={"tab_id": "tab-a", "active": True})

    assert response.status_code == 204
    report.assert_awaited_once_with(test_user_id, "tab-a", True)


@pytest.mark.parametrize("tab_id", ["", "a" * 65, "has space", "../x"])
def test_the_route_refuses_a_bad_tab_id(signed_in, mocker, tab_id: str):
    report = mocker.patch.object(routes, "report_web_tab", AsyncMock())

    response = client.post("/web-presence", json={"tab_id": tab_id, "active": True})

    assert response.status_code == 422
    report.assert_not_awaited()
