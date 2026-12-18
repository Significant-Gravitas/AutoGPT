"""Tests for the Live Activity routes of the push router."""

from unittest.mock import AsyncMock

import fastapi
import fastapi.testclient
import pytest

from backend.api.features.push.routes import router
from backend.data.mobile_live_activity import LiveActivityRegistration

app = fastapi.FastAPI()
app.include_router(router)
client = fastapi.testclient.TestClient(app)

ACTIVITY_ID = "6F1C2B0E-3D4A-4C5B-9E8F-0A1B2C3D4E5F"
PUSH_TOKEN = "80f3a1" + "ab" * 29
BODY = {
    "activity_id": ACTIVITY_ID,
    "session_id": "chat-1",
    "push_token": PUSH_TOKEN,
    "show_previews": False,
}


@pytest.fixture(autouse=True)
def live_activities_on(mocker):
    return mocker.patch(
        "backend.api.features.push.routes.live_activities_enabled",
        return_value=True,
    )


@pytest.fixture(autouse=True)
def session_jwt(test_user_id):
    from autogpt_libs.auth.jwt_utils import get_jwt_payload

    def override_get_jwt_payload() -> dict[str, str]:
        return {"sub": test_user_id, "sid": "auth-session-1", "role": "user"}

    app.dependency_overrides[get_jwt_payload] = override_get_jwt_payload
    yield
    app.dependency_overrides.clear()


def test_register_live_activity_for_the_signed_in_user(mocker, test_user_id):
    register = mocker.patch(
        "backend.api.features.push.routes.register_live_activity",
        new_callable=AsyncMock,
    )

    response = client.post("/live-activities", json=BODY)

    assert response.status_code == 204
    register.assert_awaited_once_with(
        LiveActivityRegistration(
            user_id=test_user_id,
            auth_session_id="auth-session-1",
            chat_session_id="chat-1",
            activity_id=ACTIVITY_ID,
            push_token=PUSH_TOKEN,
            show_previews=False,
        )
    )


def test_register_live_activity_refusal_is_400(mocker):
    mocker.patch(
        "backend.api.features.push.routes.register_live_activity",
        new_callable=AsyncMock,
        side_effect=ValueError("Chat not found"),
    )

    response = client.post("/live-activities", json=BODY)

    assert response.status_code == 400
    assert response.json()["detail"] == "Chat not found"


def test_register_live_activity_checks_a_turn_that_may_be_over(mocker, test_user_id):
    mocker.patch(
        "backend.api.features.push.routes.register_live_activity",
        new_callable=AsyncMock,
    )
    catch_up = mocker.patch("backend.api.features.push.routes.catch_up_later")
    mocker.patch("backend.api.features.push.routes.time.time", return_value=1705.0)

    response = client.post(
        "/live-activities", json={**BODY, "started_seconds_ago": 4.5}
    )

    assert response.status_code == 204
    # The phone sends an age, so its own clock never matters.
    catch_up.assert_called_once_with(test_user_id, "chat-1", 1700.5)


@pytest.mark.parametrize("refused", [False, True])
def test_register_live_activity_skips_the_check(mocker, refused):
    mocker.patch(
        "backend.api.features.push.routes.register_live_activity",
        new_callable=AsyncMock,
        side_effect=ValueError("Chat not found") if refused else None,
    )
    catch_up = mocker.patch("backend.api.features.push.routes.catch_up_later")
    body = {**BODY, "started_seconds_ago": 4.5} if refused else BODY

    client.post("/live-activities", json=body)

    catch_up.assert_not_called()


def test_register_live_activity_is_refused_while_apns_is_off(
    mocker, live_activities_on
):
    live_activities_on.return_value = False
    register = mocker.patch(
        "backend.api.features.push.routes.register_live_activity",
        new_callable=AsyncMock,
    )
    catch_up = mocker.patch("backend.api.features.push.routes.catch_up_later")

    response = client.post(
        "/live-activities", json={**BODY, "started_seconds_ago": 4.5}
    )

    assert response.status_code == 409
    assert response.json()["detail"] == "Live Activities are off on this server"
    register.assert_not_awaited()
    catch_up.assert_not_called()


def test_register_live_activity_without_session_claim_is_401(mocker, test_user_id):
    from autogpt_libs.auth.jwt_utils import get_jwt_payload

    app.dependency_overrides[get_jwt_payload] = lambda: {"sub": test_user_id}
    register = mocker.patch(
        "backend.api.features.push.routes.register_live_activity",
        new_callable=AsyncMock,
    )

    response = client.post("/live-activities", json=BODY)

    assert response.status_code == 401
    register.assert_not_awaited()


@pytest.mark.parametrize(
    "change",
    [
        {"push_token": "not-hex-at-all-" * 4},
        {"push_token": "ab"},
        {"push_token": "ab/../../3/device/" + "ab" * 20},
        {"activity_id": "../other"},
        {"session_id": ""},
    ],
)
def test_register_live_activity_rejects_bad_body(mocker, change):
    register = mocker.patch(
        "backend.api.features.push.routes.register_live_activity",
        new_callable=AsyncMock,
    )

    response = client.post("/live-activities", json={**BODY, **change})

    assert response.status_code == 422
    register.assert_not_awaited()


def test_remove_live_activity_is_scoped_to_the_user(mocker, test_user_id):
    delete = mocker.patch(
        "backend.api.features.push.routes.delete_live_activities",
        new_callable=AsyncMock,
    )

    response = client.request(
        "DELETE", "/live-activities", json={"activity_id": ACTIVITY_ID}
    )

    assert response.status_code == 204
    delete.assert_awaited_once_with(test_user_id, [ACTIVITY_ID])


@pytest.mark.parametrize("method", ["POST", "DELETE"])
def test_live_activity_routes_require_auth(mocker, method):
    register = mocker.patch(
        "backend.api.features.push.routes.register_live_activity",
        new_callable=AsyncMock,
    )
    delete = mocker.patch(
        "backend.api.features.push.routes.delete_live_activities",
        new_callable=AsyncMock,
    )
    app.dependency_overrides.clear()

    response = client.request(method, "/live-activities", json=BODY)

    assert response.status_code == 401
    register.assert_not_awaited()
    delete.assert_not_awaited()
