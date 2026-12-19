import datetime
import ipaddress
import ssl
import tempfile
import uuid
from collections.abc import AsyncIterator, Iterable
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import aiohttp.connector
import fastapi
import httpx
import prisma.models
import pytest
from aiohttp import web
from autogpt_libs.auth import get_user_id
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID
from prisma.enums import ReviewStatus
from pydantic import BaseModel, ConfigDict

from backend.api.features.mcp.routes import router as mcp_routes
from backend.blocks.mcp.test_server import create_test_mcp_app
from backend.copilot.model import ChatSession
from backend.copilot.rate_limit import enforce_payment_paywall
from backend.data.human_review import process_all_reviews_for_execution
from backend.data.user import get_or_create_user
from backend.util.request_test_helpers import trust_endpoints

from ._test_data import _ensure_db_connected
from .describe_capability import DescribeCapabilityTool
from .models import ReviewRequiredResponse, ToolResponseBase
from .resume_capability import ResumeCapabilityTool
from .run_capability import RunCapabilityTool

Era = Literal["modern", "legacy"]
ERAS: tuple[Era, ...] = ("modern", "legacy")
TOKEN = "tool-search-sweep-token"
# Each way to look at a server's tools; "run" is run_capability with {}.
LOOKUPS: dict[str, dict[str, Any]] = {
    "names": {},
    "search": {"query": "list projects"},
    "tool": {"tool": "list_projects"},
    "run": {},
}
# Higgsfield's largest name families, measured on 2026-12-18.
FAMILIES = ("scene", "get", "gpu", "ads", "show", "list", "editing", "tiktok")
FAMILIES += ("canvas", "generate", "elements", "create", "marketing", "workspace")
FAMILIES += ("ai", "update", "publish", "media", "website", "meta")
NOUNS = ("assets", "folders", "presets", "jobs", "styles", "templates", "comments")
NOUNS += ("campaigns", "voices", "clips", "frames", "rooms", "models", "credits")
# Higgsfield's largest schema is 42 KB and its longest description 7 KB.
LARGE_SCHEMA_TOOL = "scene_frames"
LONG_DESCRIPTION_TOOL = "get_presets"

_token_routes = fastapi.FastAPI()
_token_routes.include_router(mcp_routes)
# The paywall has its own tests, in backend/api/paywall_routes_test.py.
_token_routes.dependency_overrides[enforce_payment_paywall] = lambda: None


class Server:
    def __init__(self, app: web.Application, url: str):
        self.app = app
        self.url = url

    def serve(self, tools: list[dict[str, Any]]) -> None:
        self.app["tools"][:] = tools
        self.app["requests"].clear()

    @property
    def methods(self) -> list[str]:
        return [request["method"] for request in self.app["requests"]]

    @property
    def calls(self) -> list[str]:
        return [
            request["params"].get("name")
            for request in self.app["requests"]
            if request["method"] == "tools/call"
        ]


class Account(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    user_id: str
    servers: dict[str, Server]


@asynccontextmanager
async def connected_account() -> AsyncIterator[Account]:
    await _ensure_db_connected()
    with (
        tempfile.TemporaryDirectory() as directory,
        pytest.MonkeyPatch.context() as patch,
    ):
        server_tls, client_tls = _tls(Path(directory))
        # As an operator trusts a server on their own network.
        trust_endpoints(patch, "127.0.0.1")
        # aiohttp reads the system's authorities into its verifying context
        # once, at import, so the test's authority is added there, as the
        # journeys stack adds its fake's through SSL_CERT_DIR.
        patch.setattr(aiohttp.connector, "_SSL_CONTEXT_VERIFIED", client_tls)
        user = await get_or_create_user(
            {"sub": str(uuid.uuid4()), "email": f"{uuid.uuid4().hex}@example.com"}
        )
        try:
            async with AsyncExitStack() as stack:
                servers = {
                    era: await stack.enter_async_context(_server(era, server_tls))
                    for era in ERAS
                }
                for server in servers.values():
                    await _store_token(user.id, server.url)
                yield Account(user_id=user.id, servers=servers)
        finally:
            await prisma.models.User.prisma().delete_many(where={"id": user.id})


def catalog() -> list[dict[str, Any]]:
    names = [f"{family}_{noun}" for family in FAMILIES for noun in NOUNS][:274]
    names.insert(110, "list_projects")
    return [_catalog_tool(name, index) for index, name in enumerate(names)]


# Words only the description, and only the argument names, of the catalog's
# tool at an index hold.
def description_word(index: int) -> str:
    return f"dw{index:03d}"


def argument_word(index: int) -> str:
    return f"aw{index:03d}"


def numbered_tools(count: int) -> list[dict[str, Any]]:
    description = "Does one numbered thing. " * 16
    return [tool(f"tool_{index:04d}", description) for index in range(count)]


def tool(name: str, description: str, schema: dict | None = None) -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "inputSchema": schema
        or {
            "type": "object",
            "properties": {
                "workspace_id": {"type": "string"},
                "limit": {"type": "integer"},
            },
            "required": ["workspace_id"],
        },
    }


async def look_up(
    account: Account, era: str, how: str, session: ChatSession
) -> ToolResponseBase:
    url = account.servers[era].url
    if how == "run":
        return await RunCapabilityTool()._execute(
            account.user_id, session, id=url, input={}
        )
    return await DescribeCapabilityTool()._execute(
        account.user_id, session, id=url, **LOOKUPS[how]
    )


async def run_tool(
    account: Account, server: Server, session: ChatSession, name: str
) -> ToolResponseBase:
    ran = await RunCapabilityTool()._execute(
        account.user_id, session, id=server.url, input={"tool": name, "arguments": {}}
    )
    if not isinstance(ran, ReviewRequiredResponse):
        return ran
    # Outside the catalog a name that reads as a change waits for the person;
    # this is what their Approve stores.
    assert server.calls == [], "a call waiting for review reached the server"
    await process_all_reviews_for_execution(
        account.user_id, {ran.review_id: (ReviewStatus.APPROVED, None, None)}
    )
    return await ResumeCapabilityTool()._execute(
        account.user_id, session, review_id=ran.review_id
    )


def strings(value: Any) -> Iterable[str]:
    if isinstance(value, BaseModel):
        yield from strings(value.model_dump())
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from strings(key)
            yield from strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from strings(item)
    elif isinstance(value, str):
        yield value


@asynccontextmanager
async def _server(era: Era, tls: ssl.SSLContext) -> AsyncIterator[Server]:
    app = create_test_mcp_app(TOKEN, era, sessions=era == "legacy", tools=[])
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", 0, ssl_context=tls).start()
        yield Server(app, f"https://127.0.0.1:{runner.addresses[0][1]}/mcp")
    finally:
        await runner.cleanup()


async def _store_token(user_id: str, server_url: str) -> None:
    _token_routes.dependency_overrides[get_user_id] = lambda: user_id
    transport = httpx.ASGITransport(app=_token_routes)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/token", json={"server_url": server_url, "token": TOKEN}
        )
    assert response.status_code == 200, response.text


def _catalog_tool(name: str, index: int) -> dict[str, Any]:
    description = (
        f"{name.replace('_', ' ').capitalize()} for the account, filed under "
        f"{description_word(index)}. "
    )
    description += "Each comes back with its id, name and status. " * (
        160 if name == LONG_DESCRIPTION_TOOL else 4
    )
    properties: dict[str, Any] = {
        "workspace_id": {"type": "string"},
        f"filter_{argument_word(index)}": {"type": "string"},
    }
    if name == LARGE_SCHEMA_TOOL:
        setting = {"type": "string", "description": "One setting. " * 9}
        properties["operations"] = {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {f"setting_{n}": setting for n in range(270)},
            },
        }
    return tool(
        name,
        description,
        {"type": "object", "properties": properties, "required": ["workspace_id"]},
    )


def _tls(directory: Path) -> tuple[ssl.SSLContext, ssl.SSLContext]:
    # Each extension as RFC 5280 asks: Python 3.13 verifies strictly.
    now = datetime.datetime.now(datetime.UTC)
    ca_key = ec.generate_private_key(ec.SECP256R1())
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Tool search CA")])
    authority = (
        _certificate(ca_name, ca_name, ca_key, ca_key, now)
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(_key_usage(signs_certificates=True), critical=True)
        .sign(ca_key, hashes.SHA256())
    )
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "127.0.0.1")])
    address = x509.IPAddress(ipaddress.ip_address("127.0.0.1"))
    certificate = (
        _certificate(name, ca_name, key, ca_key, now)
        .add_extension(x509.SubjectAlternativeName([address]), critical=False)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(_key_usage(signs_certificates=False), critical=True)
        .add_extension(
            x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False
        )
        .sign(ca_key, hashes.SHA256())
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
    server = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server.load_cert_chain(cert_file, key_file)
    client = ssl.create_default_context()
    client.load_verify_locations(
        cadata=authority.public_bytes(serialization.Encoding.PEM).decode()
    )
    client.set_alpn_protocols(["http/1.1"])
    return server, client


def _certificate(
    subject: x509.Name,
    issuer: x509.Name,
    key: ec.EllipticCurvePrivateKey,
    issuer_key: ec.EllipticCurvePrivateKey,
    now: datetime.datetime,
) -> x509.CertificateBuilder:
    return (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(hours=1))
        .not_valid_after(now + datetime.timedelta(days=1))
        .add_extension(
            x509.SubjectKeyIdentifier.from_public_key(key.public_key()),
            critical=False,
        )
        .add_extension(
            x509.AuthorityKeyIdentifier.from_issuer_public_key(issuer_key.public_key()),
            critical=False,
        )
    )


def _key_usage(*, signs_certificates: bool) -> x509.KeyUsage:
    return x509.KeyUsage(
        digital_signature=not signs_certificates,
        content_commitment=False,
        key_encipherment=False,
        data_encipherment=False,
        key_agreement=False,
        key_cert_sign=signs_certificates,
        crl_sign=signs_certificates,
        encipher_only=False,
        decipher_only=False,
    )
