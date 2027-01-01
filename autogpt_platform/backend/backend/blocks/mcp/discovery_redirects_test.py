"""Discovery that starts on https is never redirected off it. Each request goes
through the real client to a server on 127.0.0.1, over TLS."""

import datetime
import ipaddress
import ssl
from collections.abc import AsyncIterator
from pathlib import Path

import aiohttp.connector
import pytest
import pytest_asyncio
from aiohttp import web
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from backend.blocks.mcp.client import MCPClient
from backend.util.request_test_helpers import serve, trust_endpoints


class Site:
    """A server whose answers a test sets by method and path. ``default``
    answers the rest; without one they are a 404."""

    def __init__(self) -> None:
        self.url = ""
        self.answers: dict[tuple[str, str], web.Response] = {}
        self.default: dict | None = None
        self.received: list[tuple[str, str]] = []

    def app(self) -> web.Application:
        async def answer(request: web.Request) -> web.Response:
            self.received.append((request.method, request.path))
            known = self.answers.get((request.method, request.path))
            if known is not None:
                return known
            if self.default is not None:
                return web.json_response(self.default)
            return web.Response(status=404)

        app = web.Application()
        app.router.add_route("*", "/{path:.*}", answer)
        return app


@pytest_asyncio.fixture
async def sites(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[tuple[Site, Site]]:
    """An https site, and a cleartext one that answers every request with
    documents discovery would accept."""
    secure, cleartext = Site(), Site()
    secure_runner = web.AppRunner(secure.app())
    await secure_runner.setup()
    await web.TCPSite(
        secure_runner, "127.0.0.1", 0, ssl_context=_server_tls(tmp_path)
    ).start()
    secure.url = f"https://127.0.0.1:{secure_runner.addresses[0][1]}"
    cleartext_runner, cleartext.url = await serve(cleartext.app())
    cleartext.default = _metadata(f"{secure.url}/mcp") | {
        "authorization_endpoint": f"{secure.url}/authorize"
    }
    trust_endpoints(monkeypatch, secure.url, cleartext.url)
    client_tls = ssl.create_default_context()
    client_tls.check_hostname = False
    client_tls.verify_mode = ssl.CERT_NONE
    monkeypatch.setattr(aiohttp.connector, "_SSL_CONTEXT_VERIFIED", client_tls)
    try:
        yield secure, cleartext
    finally:
        await secure_runner.cleanup()
        await cleartext_runner.cleanup()


def _metadata(resource: str) -> dict:
    return {"resource": resource, "authorization_servers": ["https://a.example"]}


def _moved(url: str, status: int = 307) -> web.Response:
    return web.Response(status=status, headers={"Location": url})


def _challenge(link: str) -> web.Response:
    return web.Response(
        status=401, headers={"WWW-Authenticate": f'Bearer resource_metadata="{link}"'}
    )


@pytest.mark.asyncio
async def test_a_challenge_is_not_taken_from_a_cleartext_redirect(sites):
    secure, cleartext = sites
    secure.answers["POST", "/mcp"] = _moved(f"{cleartext.url}/mcp")
    secure.answers["GET", "/meta"] = web.json_response(_metadata(f"{secure.url}/mcp"))
    cleartext.answers["POST", "/mcp"] = _challenge(f"{secure.url}/meta")

    assert await MCPClient(f"{secure.url}/mcp").discover_auth() == (None, False)
    assert cleartext.received == []


@pytest.mark.parametrize(
    "path",
    [
        "/meta",
        "/.well-known/oauth-protected-resource/mcp",
        "/.well-known/oauth-protected-resource",
    ],
)
@pytest.mark.asyncio
async def test_resource_metadata_is_not_read_from_a_cleartext_redirect(sites, path):
    secure, cleartext = sites
    secure.answers["POST", "/mcp"] = _challenge(f"{secure.url}/meta")
    secure.answers["GET", path] = _moved(f"{cleartext.url}{path}")

    assert await MCPClient(f"{secure.url}/mcp").discover_auth() == (None, False)
    assert ("GET", path) in secure.received
    assert cleartext.received == []


@pytest.mark.parametrize(
    "path",
    [
        "/.well-known/oauth-authorization-server/tenant",
        "/.well-known/openid-configuration/tenant",
        "/tenant/.well-known/openid-configuration",
        "/.well-known/oauth-authorization-server",
        "/.well-known/openid-configuration",
    ],
)
@pytest.mark.asyncio
async def test_issuer_metadata_is_not_read_from_a_cleartext_redirect(sites, path):
    secure, cleartext = sites
    secure.answers["GET", path] = _moved(f"{cleartext.url}{path}")
    client = MCPClient(f"{secure.url}/mcp")

    found = await client.discover_auth_server_metadata(f"{secure.url}/tenant")

    assert found is None
    assert ("GET", path) in secure.received
    assert cleartext.received == []


@pytest.mark.asyncio
async def test_a_session_is_not_closed_through_a_cleartext_redirect(sites):
    secure, cleartext = sites
    secure.answers["POST", "/mcp"] = web.json_response(
        {}, headers={"Mcp-Session-Id": "session-1"}
    )
    secure.answers["DELETE", "/mcp"] = _moved(f"{cleartext.url}/mcp")

    assert await MCPClient(f"{secure.url}/mcp").discover_auth() == (None, False)
    assert ("DELETE", "/mcp") in secure.received
    assert cleartext.received == []


@pytest.mark.parametrize("status", [301, 302, 307, 308])
@pytest.mark.asyncio
async def test_a_trailing_slash_redirect_within_the_server_is_followed(sites, status):
    secure, _ = sites
    metadata = _metadata(f"{secure.url}/mcp")
    secure.answers["POST", "/mcp"] = _moved(f"{secure.url}/mcp/", status)
    secure.answers["POST", "/mcp/"] = _challenge(f"{secure.url}/meta")
    secure.answers["GET", "/meta"] = _moved(f"{secure.url}/meta/", status)
    secure.answers["GET", "/meta/"] = web.json_response(metadata)

    assert await MCPClient(f"{secure.url}/mcp").discover_auth() == (metadata, True)


@pytest.mark.asyncio
async def test_a_server_reached_over_http_may_redirect_within_http(sites):
    _, cleartext = sites
    metadata = _metadata(f"{cleartext.url}/mcp")
    cleartext.answers["POST", "/mcp"] = _challenge(f"{cleartext.url}/meta")
    cleartext.answers["GET", "/meta"] = _moved(f"{cleartext.url}/moved")
    cleartext.answers["GET", "/moved"] = web.json_response(metadata)

    assert await MCPClient(f"{cleartext.url}/mcp").discover_auth() == (metadata, True)


def _server_tls(directory: Path) -> ssl.SSLContext:
    """A self-signed certificate for 127.0.0.1, which the client doesn't verify."""
    now = datetime.datetime.now(datetime.UTC)
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "127.0.0.1")])
    address = x509.IPAddress(ipaddress.ip_address("127.0.0.1"))
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(hours=1))
        .not_valid_after(now + datetime.timedelta(days=1))
        .add_extension(x509.SubjectAlternativeName([address]), critical=False)
        .sign(key, hashes.SHA256())
    )
    cert_file, key_file = directory / "cert.pem", directory / "key.pem"
    cert_file.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    key_file.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert_file, key_file)
    return context
