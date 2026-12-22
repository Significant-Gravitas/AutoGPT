"""The expert panel's notification switch, read and set by the expert's owner."""

from unittest.mock import AsyncMock

import fastapi
import fastapi.testclient
import pytest
from autogpt_libs.auth.dependencies import get_request_context
from autogpt_libs.auth.jwt_utils import get_jwt_payload

from backend.api.features.experts import notification_routes

app = fastapi.FastAPI()
app.include_router(notification_routes.router)
client = fastapi.testclient.TestClient(app)


@pytest.fixture(autouse=True)
def setup_app_auth(mock_jwt_user):
    app.dependency_overrides[get_jwt_payload] = mock_jwt_user["get_jwt_payload"]
    app.dependency_overrides[get_request_context] = mock_jwt_user["get_request_context"]
    yield
    app.dependency_overrides.clear()


@pytest.fixture
def owner(mocker) -> AsyncMock:
    return mocker.patch.object(
        notification_routes.experts_db,
        "owns_active_expert",
        AsyncMock(return_value=True),
    )


@pytest.mark.parametrize("muted, enabled", [(False, True), (True, False)])
def test_reading_the_switch(
    owner, mocker, test_user_id: str, muted: bool, enabled: bool
):
    read = mocker.patch.object(
        notification_routes, "is_expert_muted", AsyncMock(return_value=muted)
    )

    response = client.get("/expert-1/notifications")

    assert response.status_code == 200
    assert response.json() == {"enabled": enabled}
    owner.assert_awaited_once_with(test_user_id, "expert-1")
    read.assert_awaited_once_with(test_user_id, "expert-1")


@pytest.mark.parametrize("enabled", [True, False])
def test_setting_the_switch(owner, mocker, test_user_id: str, enabled: bool):
    write = mocker.patch.object(notification_routes, "set_expert_muted", AsyncMock())

    response = client.put("/expert-1/notifications", json={"enabled": enabled})

    assert response.status_code == 200
    assert response.json() == {"enabled": enabled}
    write.assert_awaited_once_with(test_user_id, "expert-1", muted=not enabled)


@pytest.mark.parametrize("method", ["get", "put"])
def test_someone_elses_expert_is_not_found(owner, mocker, method: str):
    owner.return_value = False
    write = mocker.patch.object(notification_routes, "set_expert_muted", AsyncMock())
    read = mocker.patch.object(notification_routes, "is_expert_muted", AsyncMock())

    response = client.request(
        method, "/expert-1/notifications", json={"enabled": False}
    )

    assert response.status_code == 404
    write.assert_not_awaited()
    read.assert_not_awaited()
