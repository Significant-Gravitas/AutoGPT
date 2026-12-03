"""Tests for push notification routes."""

from unittest.mock import AsyncMock, MagicMock

import fastapi
import fastapi.testclient
import pytest

from backend.api.features.push.routes import router
from backend.data.mobile_push_device import PushTokenInUseError

app = fastapi.FastAPI()
app.include_router(router)
client = fastapi.testclient.TestClient(app)


@pytest.fixture(autouse=True)
def setup_app_auth(mock_jwt_user):
    from autogpt_libs.auth.jwt_utils import get_jwt_payload

    app.dependency_overrides[get_jwt_payload] = mock_jwt_user["get_jwt_payload"]
    yield
    app.dependency_overrides.clear()


def test_get_vapid_public_key(mocker):
    mock_settings = MagicMock()
    mock_settings.secrets.vapid_public_key = "test-vapid-public-key-base64url"
    mocker.patch(
        "backend.api.features.push.routes._settings",
        mock_settings,
    )

    response = client.get("/vapid-key")

    assert response.status_code == 200
    data = response.json()
    assert data["public_key"] == "test-vapid-public-key-base64url"


def test_get_vapid_public_key_empty(mocker):
    mock_settings = MagicMock()
    mock_settings.secrets.vapid_public_key = ""
    mocker.patch(
        "backend.api.features.push.routes._settings",
        mock_settings,
    )

    response = client.get("/vapid-key")

    assert response.status_code == 200
    data = response.json()
    assert data["public_key"] == ""


@pytest.mark.parametrize(
    "endpoint",
    [
        "https://fcm.googleapis.com/fcm/send/abc123",
        "https://jmt17.google.com/fcm/send/abc123",
        "https://wns2-par02p.notify.windows.com/w/?token=abc123",
    ],
)
def test_subscribe_push(mocker, test_user_id, endpoint):
    mock_upsert = mocker.patch(
        "backend.api.features.push.routes.upsert_push_subscription",
        new_callable=AsyncMock,
    )

    response = client.post(
        "/subscribe",
        json={
            "endpoint": endpoint,
            "keys": {
                "p256dh": "test-p256dh-key",
                "auth": "test-auth-key",
            },
            "user_agent": "Mozilla/5.0 Test",
        },
    )

    assert response.status_code == 204
    mock_upsert.assert_awaited_once_with(
        user_id=test_user_id,
        endpoint=endpoint,
        p256dh="test-p256dh-key",
        auth="test-auth-key",
        user_agent="Mozilla/5.0 Test",
    )


def test_subscribe_push_without_user_agent(mocker, test_user_id):
    mock_upsert = mocker.patch(
        "backend.api.features.push.routes.upsert_push_subscription",
        new_callable=AsyncMock,
    )

    response = client.post(
        "/subscribe",
        json={
            "endpoint": "https://fcm.googleapis.com/fcm/send/abc123",
            "keys": {
                "p256dh": "test-p256dh-key",
                "auth": "test-auth-key",
            },
        },
    )

    assert response.status_code == 204
    mock_upsert.assert_awaited_once_with(
        user_id=test_user_id,
        endpoint="https://fcm.googleapis.com/fcm/send/abc123",
        p256dh="test-p256dh-key",
        auth="test-auth-key",
        user_agent=None,
    )


def test_subscribe_push_missing_keys():
    response = client.post(
        "/subscribe",
        json={
            "endpoint": "https://fcm.googleapis.com/fcm/send/abc123",
        },
    )

    assert response.status_code == 422


def test_subscribe_push_missing_endpoint():
    response = client.post(
        "/subscribe",
        json={
            "keys": {
                "p256dh": "test-p256dh-key",
                "auth": "test-auth-key",
            },
        },
    )

    assert response.status_code == 422


def test_subscribe_push_rejects_empty_crypto_keys():
    response = client.post(
        "/subscribe",
        json={
            "endpoint": "https://fcm.googleapis.com/fcm/send/abc123",
            "keys": {"p256dh": "", "auth": ""},
        },
    )

    assert response.status_code == 422


def test_subscribe_push_rejects_oversized_endpoint():
    response = client.post(
        "/subscribe",
        json={
            "endpoint": "https://fcm.googleapis.com/fcm/send/" + "x" * 3000,
            "keys": {"p256dh": "k", "auth": "a"},
        },
    )

    assert response.status_code == 422


def test_unsubscribe_push(mocker, test_user_id):
    mock_delete = mocker.patch(
        "backend.api.features.push.routes.delete_push_subscription",
        new_callable=AsyncMock,
    )

    response = client.post(
        "/unsubscribe",
        json={
            "endpoint": "https://fcm.googleapis.com/fcm/send/abc123",
        },
    )

    assert response.status_code == 204
    mock_delete.assert_awaited_once_with(
        test_user_id,
        "https://fcm.googleapis.com/fcm/send/abc123",
    )


def test_unsubscribe_push_missing_endpoint():
    response = client.post(
        "/unsubscribe",
        json={},
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "untrusted_endpoint",
    [
        "https://localhost/evil",
        "https://127.0.0.1/evil",
        "https://169.254.169.254/latest/meta-data/",
        "https://internal-service.local/api",
        "https://attacker.example.com/push",
        "http://fcm.googleapis.com/fcm/send/abc",
        "file:///etc/passwd",
    ],
)
def test_subscribe_push_rejects_untrusted_endpoints(mocker, untrusted_endpoint):
    mock_upsert = mocker.patch(
        "backend.api.features.push.routes.upsert_push_subscription",
        new_callable=AsyncMock,
    )

    response = client.post(
        "/subscribe",
        json={
            "endpoint": untrusted_endpoint,
            "keys": {
                "p256dh": "test-p256dh-key",
                "auth": "test-auth-key",
            },
        },
    )

    assert response.status_code == 400
    mock_upsert.assert_not_awaited()


def test_subscribe_push_surfaces_cap_as_400(mocker):
    mocker.patch(
        "backend.api.features.push.routes.upsert_push_subscription",
        new_callable=AsyncMock,
        side_effect=ValueError("Subscription limit of 20 per user reached"),
    )

    response = client.post(
        "/subscribe",
        json={
            "endpoint": "https://fcm.googleapis.com/fcm/send/abc123",
            "keys": {
                "p256dh": "test-p256dh-key",
                "auth": "test-auth-key",
            },
        },
    )

    assert response.status_code == 400
    assert "Subscription limit" in response.json()["detail"]


EXPO_TOKEN = "ExponentPushToken[xxxxxxxxxxxxxxxxxxxxxx]"
INSTALL_ID = "0123456789abcdef0123456789abcdef_-AZ"


@pytest.fixture
def session_jwt(test_user_id):
    from autogpt_libs.auth.jwt_utils import get_jwt_payload

    def override_get_jwt_payload() -> dict[str, str]:
        return {
            "sub": test_user_id,
            "sid": "test-session-id",
            "role": "user",
            "email": "test@example.com",
        }

    app.dependency_overrides[get_jwt_payload] = override_get_jwt_payload


@pytest.mark.parametrize("token", [EXPO_TOKEN, "ExpoPushToken[abcdefghij_-0123456789]"])
def test_register_mobile_device(mocker, test_user_id, session_jwt, token):
    mock_register = mocker.patch(
        "backend.api.features.push.routes.register_mobile_push_device",
        new_callable=AsyncMock,
    )

    response = client.post(
        "/devices",
        json={
            "expo_push_token": token,
            "install_id": INSTALL_ID,
            "platform": "ios",
            "app_version": "0.3.0",
            "show_previews": False,
        },
    )

    assert response.status_code == 204
    mock_register.assert_awaited_once_with(
        user_id=test_user_id,
        auth_session_id="test-session-id",
        expo_push_token=token,
        install_id=INSTALL_ID,
        platform="ios",
        app_version="0.3.0",
        show_previews=False,
    )


def test_register_mobile_device_defaults(mocker, test_user_id, session_jwt):
    mock_register = mocker.patch(
        "backend.api.features.push.routes.register_mobile_push_device",
        new_callable=AsyncMock,
    )

    response = client.post(
        "/devices",
        json={
            "expo_push_token": EXPO_TOKEN,
            "platform": "android",
            "install_id": INSTALL_ID,
        },
    )

    assert response.status_code == 204
    mock_register.assert_awaited_once_with(
        user_id=test_user_id,
        auth_session_id="test-session-id",
        expo_push_token=EXPO_TOKEN,
        install_id=INSTALL_ID,
        platform="android",
        app_version=None,
        show_previews=True,
    )


@pytest.mark.parametrize(
    "body",
    [
        {"expo_push_token": "not-a-token", "platform": "ios", "install_id": INSTALL_ID},
        {
            "expo_push_token": "ExponentPushToken[short]",
            "platform": "ios",
            "install_id": INSTALL_ID,
        },
        {
            "expo_push_token": "ExponentPushToken[has space here]",
            "platform": "ios",
            "install_id": INSTALL_ID,
        },
        {
            "expo_push_token": "https://fcm.googleapis.com/fcm/send/x",
            "platform": "ios",
            "install_id": INSTALL_ID,
        },
        {"expo_push_token": EXPO_TOKEN, "platform": "web"},
        {"platform": "ios", "install_id": INSTALL_ID},
        {"expo_push_token": EXPO_TOKEN, "platform": "ios"},
        {"expo_push_token": EXPO_TOKEN, "platform": "ios", "install_id": "short"},
        {"expo_push_token": EXPO_TOKEN, "platform": "ios", "install_id": "x" * 129},
        {
            "expo_push_token": EXPO_TOKEN,
            "platform": "ios",
            "install_id": "has a space in it 0123456789abcdef",
        },
    ],
)
def test_register_mobile_device_rejects_bad_body(mocker, session_jwt, body):
    mock_register = mocker.patch(
        "backend.api.features.push.routes.register_mobile_push_device",
        new_callable=AsyncMock,
    )

    response = client.post("/devices", json=body)

    assert response.status_code == 422
    mock_register.assert_not_awaited()


def test_register_mobile_device_surfaces_value_error_as_400(mocker, session_jwt):
    mocker.patch(
        "backend.api.features.push.routes.register_mobile_push_device",
        new_callable=AsyncMock,
        side_effect=ValueError("Device limit of 10 per user reached"),
    )

    response = client.post(
        "/devices",
        json={
            "expo_push_token": EXPO_TOKEN,
            "platform": "ios",
            "install_id": INSTALL_ID,
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Device limit of 10 per user reached"


def test_register_mobile_device_answers_409_when_the_token_is_taken(
    mocker, session_jwt
):
    mocker.patch(
        "backend.api.features.push.routes.register_mobile_push_device",
        new_callable=AsyncMock,
        side_effect=PushTokenInUseError("taken"),
    )

    response = client.post(
        "/devices",
        json={
            "expo_push_token": EXPO_TOKEN,
            "platform": "ios",
            "install_id": INSTALL_ID,
        },
    )

    assert response.status_code == 409
    assert response.json()["detail"] == "This phone is registered to another account."


def test_register_mobile_device_without_session_claim_is_401(mocker):
    mock_register = mocker.patch(
        "backend.api.features.push.routes.register_mobile_push_device",
        new_callable=AsyncMock,
    )

    response = client.post(
        "/devices",
        json={
            "expo_push_token": EXPO_TOKEN,
            "platform": "ios",
            "install_id": INSTALL_ID,
        },
    )

    assert response.status_code == 401
    mock_register.assert_not_awaited()


def test_unregister_mobile_device(mocker, test_user_id):
    mock_delete = mocker.patch(
        "backend.api.features.push.routes.delete_mobile_push_device",
        new_callable=AsyncMock,
    )

    response = client.request(
        "DELETE", "/devices", json={"expo_push_token": EXPO_TOKEN}
    )

    assert response.status_code == 204
    mock_delete.assert_awaited_once_with(test_user_id, EXPO_TOKEN)


def test_unregister_mobile_device_rejects_bad_token(mocker):
    mock_delete = mocker.patch(
        "backend.api.features.push.routes.delete_mobile_push_device",
        new_callable=AsyncMock,
    )

    response = client.request("DELETE", "/devices", json={"expo_push_token": "x"})

    assert response.status_code == 422
    mock_delete.assert_not_awaited()


@pytest.mark.parametrize(
    "method,body",
    [
        (
            "POST",
            {
                "expo_push_token": EXPO_TOKEN,
                "platform": "ios",
                "install_id": INSTALL_ID,
            },
        ),
        ("DELETE", {"expo_push_token": EXPO_TOKEN}),
    ],
)
def test_mobile_device_routes_require_auth(mocker, method, body):
    mock_register = mocker.patch(
        "backend.api.features.push.routes.register_mobile_push_device",
        new_callable=AsyncMock,
    )
    mock_delete = mocker.patch(
        "backend.api.features.push.routes.delete_mobile_push_device",
        new_callable=AsyncMock,
    )
    app.dependency_overrides.clear()

    response = client.request(method, "/devices", json=body)

    assert response.status_code == 401
    mock_register.assert_not_awaited()
    mock_delete.assert_not_awaited()
