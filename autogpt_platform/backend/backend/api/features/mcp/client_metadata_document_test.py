import pytest

from backend.api.features.mcp.client_metadata_document import (
    CLIENT_METADATA_PATH,
    accepts_metadata_document_client,
    metadata_document_client_id,
    not_approved_message,
    refuses_client,
)
from backend.util.request import HTTPClientError, HTTPServerError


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
        # A client ID must be an https URL (the draft's section 3).
        pytest.param("http://localhost:3000", id="plain-http"),
        # The frontend names itself by its origin as a browser writes it, so
        # any other spelling would make the two IDs differ.
        pytest.param("https://platform.agpt.co:443", id="default-port"),
        pytest.param("https://Platform.agpt.co", id="uppercase-host"),
        pytest.param("https://example.com/autogpt", id="path"),
        pytest.param("https://user@example.com", id="userinfo"),
        pytest.param("https://example.com.", id="trailing-dot"),
    ],
)
def test_an_address_that_cannot_name_the_document_gives_no_client(
    frontend_base_url,
):
    assert metadata_document_client_id(frontend_base_url) is None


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
