"""The token endpoint refuses a malformed request without writing the client
secret it carried to the logs, which go to Sentry."""

import base64
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock
from urllib.parse import quote_plus

import httpx
import pytest
import pytest_mock

from backend.api.features import (
    oauth_client_metadata,
    oauth_client_policy,
    oauth_registration,
)
from backend.api.rest_api import app
from backend.data.auth.oauth import InvalidClientError, InvalidGrantError

SECRET = "agpt_secret_must-not-reach-the-logs"


@pytest.mark.parametrize("encoding", ["data", "json"])
async def test_a_malformed_token_request_does_not_log_its_client_secret(
    caplog: pytest.LogCaptureFixture, encoding: str
):
    body = {
        "grant_type": "authorization_code",
        "client_id": "some-client",
        "client_secret": SECRET,
    }
    with caplog.at_level(logging.INFO):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.post("/api/oauth/token", **{encoding: body})

    assert response.status_code == 422, response.text
    assert "code_verifier" in response.text
    assert SECRET not in caplog.text
    assert SECRET not in response.text


@pytest.mark.parametrize(
    "authorization",
    [
        b"Basic not-base64!",
        b"Basic " + base64.b64encode(b"\xff:secret"),
        "Basic Y2xpZW50OnNlY3JldA==\u00e9".encode("latin-1"),
    ],
)
async def test_malformed_basic_client_credentials_get_a_401(authorization: bytes):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/api/oauth/token",
            data={"grant_type": "authorization_code", "code": "code"},
            headers={"Authorization": authorization},
        )

    assert response.status_code == 401, response.text
    assert response.headers["WWW-Authenticate"] == 'Basic realm="oauth"'
    assert response.json()["error"] == "invalid_client"


def test_the_published_token_request_lets_http_basic_carry_the_client_id():
    operation = app.openapi()["paths"]["/api/internal/oauth/token"]["post"]
    schemas = [
        grant
        for content in operation["requestBody"]["content"].values()
        for grant in content["schema"]["oneOf"]
    ]

    assert len(schemas) == 4
    assert all("client_id" in s["properties"] for s in schemas)
    assert not [s["title"] for s in schemas if "client_id" in s["required"]]


BASIC = "Basic " + base64.b64encode(b"some-client:the-secret").decode()
CODE_GRANT = {
    "grant_type": "authorization_code",
    "code": "the-code",
    "redirect_uri": "http://localhost:9876/callback",
    "code_verifier": "v" * 43,
}


@pytest.mark.parametrize(
    "body",
    [
        pytest.param({"client_secret": "another-secret"}, id="a body secret"),
        pytest.param({"client_id": "another-client"}, id="another client id"),
    ],
)
async def test_a_client_authenticating_both_ways_is_refused(
    mocker: pytest_mock.MockerFixture, body: dict[str, str]
):
    """RFC 6749 §2.3: a request authenticates the client one way."""
    validate = mocker.patch(
        "backend.api.features.oauth.validate_client_credentials",
        new_callable=AsyncMock,
    )

    response = await _post_token({**CODE_GRANT, **body}, authorization=BASIC)

    assert response.status_code == 400, response.text
    assert response.json()["error"] == "invalid_request"
    validate.assert_not_awaited()


async def test_a_basic_client_id_repeated_in_the_body_is_one_way(
    mocker: pytest_mock.MockerFixture,
):
    validate = mocker.patch(
        "backend.api.features.oauth.validate_client_credentials",
        new_callable=AsyncMock,
        side_effect=InvalidClientError("Invalid client_secret"),
    )

    await _post_token({**CODE_GRANT, "client_id": "some-client"}, authorization=BASIC)

    validate.assert_awaited_once()
    assert validate.await_args.args[:2] == ("some-client", "the-secret")


async def test_basic_credentials_are_form_decoded(
    mocker: pytest_mock.MockerFixture,
):
    """RFC 6749 §2.3.1: a client form-encodes its id and secret before joining
    them, so a colon or a plus inside one reaches the check as the client
    registered it."""
    validate = mocker.patch(
        "backend.api.features.oauth.validate_client_credentials",
        new_callable=AsyncMock,
        side_effect=InvalidClientError("Invalid client_secret"),
    )
    client_id, client_secret = "client:1+%", "s3cret:+ /%"
    pair = f"{quote_plus(client_id)}:{quote_plus(client_secret)}"

    await _post_token(
        CODE_GRANT, authorization="Basic " + base64.b64encode(pair.encode()).decode()
    )

    validate.assert_awaited_once()
    assert validate.await_args.args[:2] == (client_id, client_secret)


@pytest.mark.parametrize(
    "authorization, challenged",
    [
        pytest.param(BASIC, True, id="HTTP Basic"),
        pytest.param(None, False, id="credentials in the body"),
    ],
)
async def test_a_refused_client_is_an_invalid_client(
    mocker: pytest_mock.MockerFixture, authorization: str | None, challenged: bool
):
    """RFC 6749 §5.2: a client that used HTTP Basic is told the scheme it
    failed; one that sent its credentials in the body isn't challenged."""
    mocker.patch(
        "backend.api.features.oauth.validate_client_credentials",
        new_callable=AsyncMock,
        side_effect=InvalidClientError("Invalid client_secret"),
    )
    body = (
        CODE_GRANT
        if authorization
        else {**CODE_GRANT, "client_id": "some-client", "client_secret": "nope"}
    )

    response = await _post_token(body, authorization=authorization)

    assert response.status_code == 401, response.text
    assert response.json() == {
        "error": "invalid_client",
        "error_description": "Invalid client_secret",
        "detail": "Invalid client_secret",
    }
    assert ("WWW-Authenticate" in response.headers) is challenged


async def test_a_refused_refresh_is_an_invalid_grant(
    mocker: pytest_mock.MockerFixture,
):
    """OAuth clients, Claude's among them, read `invalid_grant` as "sign in
    again"; any other answer reads as a fault."""
    mocker.patch(
        "backend.api.features.oauth.validate_client_credentials",
        new_callable=AsyncMock,
        return_value=SimpleNamespace(
            id="app-1",
            client_id="some-client",
            name="Some client",
            owner_id="the-owner",
            grant_types=["authorization_code", "refresh_token"],
            redirect_uris=[CODE_GRANT["redirect_uri"]],
        ),
    )
    mocker.patch(
        "backend.api.features.oauth.refresh_tokens",
        new_callable=AsyncMock,
        side_effect=InvalidGrantError("Refresh token has expired"),
    )

    response = await _post_token(
        {
            "grant_type": "refresh_token",
            "refresh_token": "the-refresh-token",
            "client_id": "some-client",
        }
    )

    assert response.status_code == 400, response.text
    assert response.json() == {
        "error": "invalid_grant",
        "error_description": "Invalid grant: Refresh token has expired",
        "detail": "Invalid grant: Refresh token has expired",
    }


@pytest.mark.parametrize(
    "registration_on, error, detail",
    [
        pytest.param(
            False,
            "unauthorized_client",
            "unauthorized_client: this server no longer accepts",
            id="registration off",
        ),
        pytest.param(True, "invalid_grant", "Invalid grant:", id="registration on"),
    ],
)
async def test_a_self_registered_client_stops_when_registration_is_off(
    mocker: pytest_mock.MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
    registration_on: bool,
    error: str,
    detail: str,
):
    """Turning registration off stops the clients that registered while it
    was on, with the code that says this client may not use the grant."""
    monkeypatch.setattr(
        oauth_registration.settings.config,
        "oauth_dynamic_client_registration",
        registration_on,
    )
    mocker.patch(
        "backend.api.features.oauth.validate_client_credentials",
        new_callable=AsyncMock,
        return_value=SimpleNamespace(
            id="app-2",
            client_id="self-registered",
            name="MCP client",
            owner_id=None,
            grant_types=["authorization_code", "refresh_token"],
            redirect_uris=[CODE_GRANT["redirect_uri"]],
        ),
    )
    mocker.patch(
        "backend.api.features.oauth.refresh_tokens",
        new_callable=AsyncMock,
        side_effect=InvalidGrantError("Refresh token has expired"),
    )

    response = await _post_token(
        {
            "grant_type": "refresh_token",
            "refresh_token": "the-refresh-token",
            "client_id": "self-registered",
        }
    )

    assert response.status_code == 400, response.text
    assert response.json()["error"] == error
    # The text `detail` had before `error` existed, which callers match on.
    assert response.json()["detail"].startswith(detail)


async def test_an_app_that_sends_users_to_a_blocked_host_gets_no_token(
    mocker: pytest_mock.MockerFixture, monkeypatch: pytest.MonkeyPatch
):
    """Blocking a host cuts off the apps registered with it: no new access
    token, so the ones they hold run out within the hour."""
    monkeypatch.setattr(
        oauth_client_policy.settings.config,
        "oauth_blocked_client_hosts",
        ["evil.example"],
    )
    mocker.patch(
        "backend.api.features.oauth.validate_client_credentials",
        new_callable=AsyncMock,
        return_value=SimpleNamespace(
            id="app-3",
            client_id="some-client",
            name="Some client",
            owner_id="the-owner",
            grant_types=["authorization_code", "refresh_token"],
            redirect_uris=["https://app.evil.example/callback"],
        ),
    )
    refresh = mocker.patch(
        "backend.api.features.oauth.refresh_tokens", new_callable=AsyncMock
    )

    response = await _post_token(
        {
            "grant_type": "refresh_token",
            "refresh_token": "the-refresh-token",
            "client_id": "some-client",
        }
    )

    assert response.status_code == 400, response.text
    assert response.json()["error"] == "unauthorized_client"
    refresh.assert_not_awaited()


@pytest.mark.parametrize(
    "documents_on, blocked, error",
    [
        pytest.param(False, [], "unauthorized_client", id="metadata documents off"),
        pytest.param(
            True, ["agents.example"], "unauthorized_client", id="host blocked"
        ),
        pytest.param(True, [], "invalid_grant", id="allowed"),
    ],
)
async def test_a_client_identified_by_a_metadata_document_gets_tokens_while_allowed(
    mocker: pytest_mock.MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
    documents_on: bool,
    blocked: list[str],
    error: str,
):
    """It stops with its own setting, and blocking the host its document is
    on cuts it off, whatever its redirect URIs."""
    monkeypatch.setattr(
        oauth_client_metadata.settings.config,
        "oauth_client_id_metadata_documents",
        documents_on,
    )
    monkeypatch.setattr(
        oauth_client_policy.settings.config, "oauth_blocked_client_hosts", blocked
    )
    mocker.patch(
        "backend.api.features.oauth.validate_client_credentials",
        new_callable=AsyncMock,
        return_value=SimpleNamespace(
            id="app-4",
            client_id="https://agents.example/oauth/client.json",
            name="Agents",
            owner_id=None,
            grant_types=["authorization_code", "refresh_token"],
            redirect_uris=["http://localhost/callback"],
        ),
    )
    mocker.patch(
        "backend.api.features.oauth.refresh_tokens",
        new_callable=AsyncMock,
        side_effect=InvalidGrantError("Refresh token has expired"),
    )

    response = await _post_token(
        {
            "grant_type": "refresh_token",
            "refresh_token": "the-refresh-token",
            "client_id": "https://agents.example/oauth/client.json",
        }
    )

    assert response.status_code == 400, response.text
    assert response.json()["error"] == error


async def _post_token(
    data: dict[str, str], authorization: str | None = None
) -> httpx.Response:
    headers = {"Authorization": authorization} if authorization else {}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        return await client.post("/api/oauth/token", data=data, headers=headers)
