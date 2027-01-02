import pytest

from backend.blocks.mcp.resource_metadata import (
    describes_server,
    first_authorization_server,
    is_as_secure_as,
    resource_metadata_url,
)

SERVER = "https://mcp.example.com/v1/mcp"
LINK = "https://mcp.example.com/meta?resource=https://mcp.example.com/v1/mcp"


@pytest.mark.parametrize(
    "headers",
    [
        pytest.param([f'Bearer resource_metadata="{LINK}"'], id="quoted"),
        pytest.param([f"Bearer resource_metadata={LINK}"], id="unquoted"),
        pytest.param(
            [f"Bearer resource_metadata={LINK}, scope=read"],
            id="unquoted-before-another-parameter",
        ),
        pytest.param([f'bEaReR Resource_Metadata="{LINK}"'], id="mixed-case"),
        pytest.param(
            [
                f'Bearer realm="a, b", error="x", resource_metadata = "{LINK}", scope="r"'
            ],
            id="among-other-parameters",
        ),
        pytest.param(
            [f'Bearer error="invalid_token" resource_metadata="{LINK}"'],
            id="parameters-without-commas",
        ),
        pytest.param(
            [f'Basic realm="x", Bearer resource_metadata="{LINK}"'],
            id="after-another-challenge",
        ),
        pytest.param(
            [f'Negotiate dG9rZW4/+a==, Bearer resource_metadata="{LINK}"'],
            id="after-a-token68-challenge",
        ),
        pytest.param(
            [f'Bearer realm="x", Bearer resource_metadata="{LINK}"'],
            id="in-the-second-bearer-challenge",
        ),
        pytest.param(
            ['Basic realm="x"', f'Bearer resource_metadata="{LINK}"'],
            id="in-the-second-header",
        ),
        pytest.param(
            ['Bearer realm="never closed', f'Bearer resource_metadata="{LINK}"'],
            id="after-a-malformed-header",
        ),
        pytest.param(
            [f'Bearer realm="say \\"hi\\"", resource_metadata="{LINK}"'],
            id="after-escaped-quotes",
        ),
        pytest.param(
            ['Bearer resource_metadata="' + LINK.replace("m", "\\m") + '"'],
            id="with-escaped-characters",
        ),
    ],
)
def test_reads_the_link_from_a_bearer_challenge(headers: list[str]):
    assert resource_metadata_url(headers) == LINK


@pytest.mark.parametrize(
    "header",
    [
        pytest.param("", id="empty"),
        pytest.param("Bearer", id="scheme-alone"),
        pytest.param('Bearer realm="x"', id="no-link"),
        pytest.param("Bearer resource_metadata", id="name-without-a-value"),
        pytest.param("Bearer resource_metadata=", id="nothing-after-the-equals"),
        pytest.param('Bearer resource_metadata=""', id="empty-quotes"),
        pytest.param(f'Bearer resource_metadata="{LINK}', id="quote-never-closed"),
        pytest.param(f'resource_metadata="{LINK}"', id="no-scheme"),
        pytest.param(f'Basic resource_metadata="{LINK}"', id="another-scheme"),
        pytest.param(
            f'Bearer realm="resource_metadata={LINK}"', id="inside-a-quoted-value"
        ),
        pytest.param(
            f'Bearer realm="never closed, resource_metadata={LINK}',
            id="inside-a-quote-never-closed",
        ),
        pytest.param(
            f'Bearer realm="a\\", resource_metadata={LINK}"',
            id="after-an-escaped-quote",
        ),
    ],
)
def test_finds_no_link_in_a_header_that_names_none(header: str):
    assert not resource_metadata_url([header])


@pytest.mark.parametrize(
    ("url", "server_url", "safe"),
    [
        ("https://meta.example.net/prm", SERVER, True),
        ("http://mcp.example.com/prm", SERVER, False),
        ("http://10.0.0.5/prm", "http://10.0.0.5/mcp", True),
        ("file:///etc/passwd", SERVER, False),
        ("/.well-known/oauth-protected-resource", SERVER, False),
        ("mcp.example.com/prm", SERVER, False),
        ("https://", SERVER, False),
        ("https://[::1/prm", SERVER, False),
        (None, SERVER, False),
    ],
)
def test_only_an_absolute_url_as_secure_as_the_server_is_used(
    url: str | None, server_url: str, safe: bool
):
    assert is_as_secure_as(url, server_url) is safe


@pytest.mark.parametrize(
    "resource",
    [
        SERVER,
        f"{SERVER}/",
        "HTTPS://MCP.Example.com/v1/mcp",
        "https://mcp.example.com:443/v1/mcp",
    ],
)
def test_metadata_naming_the_server_describes_it(resource: str):
    metadata = {"resource": resource, "authorization_servers": ["https://a.example"]}
    assert describes_server(metadata, SERVER)


@pytest.mark.parametrize(
    "metadata",
    [
        pytest.param({"resource": "https://evil.example.net/v1/mcp"}, id="other-host"),
        pytest.param({"resource": "https://mcp.example.com"}, id="bare-origin"),
        pytest.param({"resource": "https://mcp.example.com/V1/mcp"}, id="other-path"),
        pytest.param({"resource": f"{SERVER}?tenant=b"}, id="other-query"),
        pytest.param({"resource": f"{SERVER};tenant=b"}, id="other-path-params"),
        pytest.param({"resource": "http://mcp.example.com/v1/mcp"}, id="other-scheme"),
        pytest.param({"resource": "https://[::1/mcp"}, id="unparseable"),
        pytest.param({"resource": [SERVER]}, id="not-a-string"),
        pytest.param({}, id="missing"),
        pytest.param(
            {"resource": SERVER, "authorization_servers": []},
            id="no-authorization-server",
        ),
        pytest.param(
            {"resource": SERVER, "authorization_servers": [{"issuer": SERVER}]},
            id="authorization-server-not-a-url",
        ),
    ],
)
def test_metadata_naming_anything_else_does_not(metadata: dict):
    metadata = {"authorization_servers": ["https://a.example"], **metadata}
    assert not describes_server(metadata, SERVER)


@pytest.mark.parametrize(
    "url",
    [
        "https://[",
        "https://auth.example.com:99999",
        "https://",
        "auth.example.com",
        "ftp://auth.example.com",
        "",
        None,
    ],
)
def test_an_authorization_server_that_is_not_an_http_url_counts_as_none(url):
    metadata = {"resource": SERVER, "authorization_servers": [url]}

    assert first_authorization_server(metadata) is None
    assert not describes_server(metadata, SERVER)


def test_a_path_parameter_is_part_of_the_resource():
    metadata = {
        "resource": f"{SERVER};tenant=a",
        "authorization_servers": ["https://a.example"],
    }

    assert describes_server(metadata, f"{SERVER};tenant=a")
    assert not describes_server(metadata, f"{SERVER};tenant=b")
