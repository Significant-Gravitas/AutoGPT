"""The external API's own addresses, as the host app mounts it."""

import re
from urllib.parse import urljoin

import fastapi
import fastapi.testclient
import pytest

from backend.api.external.fastapi_app import external_api
from backend.api.external.v1.app import DESCRIPTION as V1_DESCRIPTION
from backend.api.external.v2.app import v2_app


@pytest.fixture
def client() -> fastapi.testclient.TestClient:
    host = fastapi.FastAPI()
    host.mount("/external-api", external_api)
    host.mount("/api/v2", v2_app)
    return fastapi.testclient.TestClient(host, follow_redirects=False)


@pytest.mark.parametrize("prefix", ["", "/_agpt"])
def test_the_root_redirects_to_v2s_docs_behind_any_proxy_prefix(
    client: fastapi.testclient.TestClient, prefix: str
) -> None:
    response = client.get("/external-api/")

    page = f"https://example.com{prefix}/external-api/"
    assert urljoin(page, response.headers["location"]) == (
        f"https://example.com{prefix}/api/v2/docs"
    )


@pytest.mark.parametrize("prefix", ["", "/_agpt"])
def test_v1s_docs_link_to_v2s_docs_behind_any_proxy_prefix(prefix: str) -> None:
    link = re.search(r"\[v2\]\(([^)]+)\)", V1_DESCRIPTION)

    assert link
    page = f"https://example.com{prefix}/external-api/v1/docs"
    assert urljoin(page, link.group(1)) == f"https://example.com{prefix}/api/v2/docs"


@pytest.mark.parametrize("path", ["/versions.json"])
def test_only_the_versions_publish_a_spec_and_docs(
    client: fastapi.testclient.TestClient, path: str
) -> None:
    """A spec of the wrapper app documents nothing a client can call."""
    assert client.get(f"/external-api{path}").status_code == 404


@pytest.mark.parametrize("prefix", ["", "/_agpt"])
@pytest.mark.parametrize("path", ["/docs", "/redoc"])
def test_v1s_docs_are_still_found_at_their_old_addresses_behind_any_proxy_prefix(
    client: fastapi.testclient.TestClient, path: str, prefix: str
) -> None:
    """Other sites still link to them there."""
    response = client.get(f"/external-api{path}")

    assert response.status_code == 308
    page = f"https://example.com{prefix}/external-api{path}"
    assert urljoin(page, response.headers["location"]) == (
        f"https://example.com{prefix}/external-api/v1{path}"
    )
    assert client.get(f"/external-api{path}", follow_redirects=True).status_code == 200


def test_v1s_spec_is_still_found_at_its_old_address(
    client: fastapi.testclient.TestClient,
) -> None:
    """Published docs and generated clients fetch it from there."""
    response = client.get("/external-api/openapi.json")

    assert response.status_code == 308
    assert response.headers["location"] == "/external-api/v1/openapi.json"


@pytest.mark.parametrize("prefix", ["", "/_agpt"])
@pytest.mark.parametrize("version", ["/external-api/v1", "/api/v2"])
@pytest.mark.parametrize(
    "path, spec_url",
    [("/docs", r"url: '([^']+)'"), ("/redoc", r'spec-url="([^"]+)"')],
)
def test_the_docs_load_their_spec_behind_any_proxy_prefix(
    client: fastapi.testclient.TestClient,
    version: str,
    path: str,
    spec_url: str,
    prefix: str,
) -> None:
    response = client.get(f"{version}{path}")

    assert response.status_code == 200
    spec = re.search(spec_url, response.text)
    assert spec
    page = f"https://example.com{prefix}{version}{path}"
    assert urljoin(page, spec.group(1)) == (
        f"https://example.com{prefix}{version}/openapi.json"
    )
    assert client.get(f"{version}/openapi.json").status_code == 200
