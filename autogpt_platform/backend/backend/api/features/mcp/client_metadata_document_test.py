import logging
from unittest.mock import patch

import fastapi
import httpx
import pytest
import pytest_asyncio

from backend.api.features.mcp.client_metadata_document import (
    CLIENT_METADATA_PATH,
    _warn_no_document,
    accepts_metadata_document_client,
    client_metadata_document,
    mcp_redirect_uri,
    metadata_document_client_id,
    not_approved_message,
    refuses_client,
    router,
)
from backend.util.request import HTTPClientError, HTTPServerError

app = fastapi.FastAPI()
app.include_router(router)


@pytest_asyncio.fixture(scope="module")
async def client():
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        yield client


def test_the_document_is_served_where_the_frontend_route_is():
    # frontend/src/app/oauth/client-metadata.json/route.ts serves it here.
    assert CLIENT_METADATA_PATH == "/oauth/client-metadata.json"


@pytest.mark.parametrize(
    "frontend_base_url",
    [
        pytest.param("https://platform.agpt.co", id="production"),
        pytest.param("https://dev-builder.agpt.co", id="dev"),
        pytest.param("https://autogpt-pr-19170.vercel.app", id="preview"),
        pytest.param("https://autogpt.example.com:8443", id="self-hosted-port"),
    ],
)
def test_each_environment_is_its_own_client(frontend_base_url):
    assert (
        metadata_document_client_id(frontend_base_url)
        == f"{frontend_base_url}/oauth/client-metadata.json"
    )


@pytest.mark.parametrize(
    "frontend_base_url",
    [
        pytest.param("https://platform.agpt.co/", id="trailing-slash"),
        pytest.param("https://platform.agpt.co:443", id="default-port"),
        pytest.param("https://platform.agpt.co:443/", id="both"),
    ],
)
def test_a_browser_s_own_spellings_of_the_origin_name_the_same_client(
    frontend_base_url,
):
    # A browser drops both, so they name the one origin.
    assert metadata_document_client_id(frontend_base_url) == (
        "https://platform.agpt.co/oauth/client-metadata.json"
    )
    assert mcp_redirect_uri(frontend_base_url) == (
        "https://platform.agpt.co/auth/integrations/mcp_callback"
    )
    document = client_metadata_document(frontend_base_url)
    assert document is not None
    assert document.logo_uri == "https://platform.agpt.co/apple-touch-icon.png"
    assert document.redirect_uris == [mcp_redirect_uri(frontend_base_url)]


@pytest.mark.parametrize(
    "frontend_base_url",
    [
        # A client ID is compared as a string, so any other spelling of the
        # origin would be another client.
        pytest.param("https://autogpt.example.com:08443", id="padded-port"),
        pytest.param("https://Platform.agpt.co", id="uppercase-host"),
        pytest.param("https://example.com/autogpt", id="path"),
        pytest.param("https://user@example.com", id="userinfo"),
        pytest.param("https://example.com.", id="trailing-dot"),
        pytest.param("https://example.com:99999", id="port-out-of-range"),
    ],
)
def test_another_https_spelling_gives_no_client_and_says_so_once(
    frontend_base_url, caplog
):
    _warn_no_document.cache_clear()

    with caplog.at_level(logging.WARNING):
        assert metadata_document_client_id(frontend_base_url) is None
        assert client_metadata_document(frontend_base_url) is None

    warnings = [r for r in caplog.records if frontend_base_url in r.getMessage()]
    assert len(warnings) == 1
    assert "client metadata document" in warnings[0].getMessage()


def test_a_plain_http_deployment_gives_no_client_quietly(caplog):
    # A client ID must be an https URL (the draft's section 3); local
    # development runs on plain http, so that says nothing.
    with caplog.at_level(logging.WARNING):
        assert metadata_document_client_id("http://localhost:3000") is None

    assert caplog.records == []


@pytest.mark.parametrize(
    "origin", ["https://platform.agpt.co", "https://dev-builder.agpt.co"]
)
def test_each_environment_publishes_its_own_document(origin):
    document = client_metadata_document(origin)

    assert document is not None
    assert document.model_dump() == {
        "client_id": f"{origin}/oauth/client-metadata.json",
        "client_name": "AutoGPT",
        "client_uri": "https://agpt.co",
        "logo_uri": f"{origin}/apple-touch-icon.png",
        # The one sign-in sends, and the only one the document allows.
        "redirect_uris": [mcp_redirect_uri(origin)],
        "grant_types": ["authorization_code", "refresh_token"],
        "response_types": ["code"],
        "token_endpoint_auth_method": "none",
        "token_endpoint_auth_methods_supported": ["none"],
        "application_type": "web",
    }
    assert mcp_redirect_uri(origin) == f"{origin}/auth/integrations/mcp_callback"


@pytest.mark.asyncio(loop_scope="session")
async def test_the_route_answers_with_the_deployment_document_whoever_asks(client):
    with patch(
        "backend.api.features.mcp.client_metadata_document.settings"
    ) as settings:
        settings.config.frontend_base_url = "https://platform.agpt.co"
        response = await client.get(
            "/oauth/client-metadata",
            headers={"Host": "attacker.example", "X-Forwarded-Host": "x.example"},
        )

    document = client_metadata_document("https://platform.agpt.co")
    assert document is not None
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    assert response.json() == document.model_dump()


@pytest.mark.asyncio(loop_scope="session")
async def test_a_plain_http_deployment_has_no_document(client):
    with patch(
        "backend.api.features.mcp.client_metadata_document.settings"
    ) as settings:
        settings.config.frontend_base_url = "http://localhost:3000"
        response = await client.get("/oauth/client-metadata")

    assert response.status_code == 404


@pytest.mark.parametrize(
    "metadata,accepted",
    [
        pytest.param(
            {
                "client_id_metadata_document_supported": True,
                "token_endpoint_auth_methods_supported": ["none"],
            },
            True,
            id="public-clients",
        ),
        pytest.param(
            {
                "client_id_metadata_document_supported": True,
                "token_endpoint_auth_methods_supported": [
                    "client_secret_basic",
                    "none",
                ],
            },
            True,
            id="public-among-others",
        ),
        # The draft's default for a document's client is `none`.
        pytest.param(
            {"client_id_metadata_document_supported": True},
            True,
            id="methods-unlisted",
        ),
        pytest.param(
            {
                "client_id_metadata_document_supported": True,
                "token_endpoint_auth_methods_supported": ["private_key_jwt"],
            },
            False,
            id="keys-only",
        ),
        pytest.param(
            {"client_id_metadata_document_supported": False},
            False,
            id="not-supported",
        ),
        pytest.param(
            {"client_id_metadata_document_supported": "true"},
            False,
            id="not-a-boolean",
        ),
        pytest.param({}, False, id="unadvertised"),
    ],
)
def test_the_document_is_used_only_where_advertised_for_public_clients(
    metadata, accepted
):
    assert accepts_metadata_document_client(metadata) is accepted


@pytest.mark.parametrize(
    "error,refused",
    [
        pytest.param(
            HTTPClientError("HTTP 401", 401, b'{"error": "invalid_client"}'),
            True,
            id="invalid-client",
        ),
        pytest.param(
            HTTPClientError("HTTP 400", 400, b'{"error": "unauthorized_client"}'),
            True,
            id="unauthorized-client",
        ),
        pytest.param(
            HTTPClientError("HTTP 400", 400, b'{"error": "invalid_grant"}'),
            False,
            id="expired-code",
        ),
        pytest.param(
            HTTPClientError("HTTP 400", 400, b'{"error": ["invalid_client"]}'),
            False,
            id="error-not-a-string",
        ),
        pytest.param(
            HTTPClientError("HTTP 403", 403, b"<html>Forbidden</html>"),
            False,
            id="html-page",
        ),
        pytest.param(HTTPClientError("HTTP 401", 401), False, id="no-body"),
        pytest.param(
            HTTPServerError("HTTP 503", 503, b'{"error": "invalid_client"}'),
            False,
            id="server-failure",
        ),
        pytest.param(RuntimeError("connection reset"), False, id="network"),
    ],
)
def test_only_an_answer_about_the_client_counts_as_refusing_it(error, refused):
    assert refuses_client(error) is refused


def test_the_refusal_names_the_server_and_what_it_has_not_done():
    message = not_approved_message("mcp.vendor.example")

    assert message.startswith("mcp.vendor.example hasn't approved AutoGPT yet")
    assert "nothing changed" in message
