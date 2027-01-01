"""Where ``MCPClient`` looks for a server's sign-in details, and in what order."""

import asyncio
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from aiohttp import web
from multidict import CIMultiDict

from backend.blocks.mcp import client as client_module
from backend.blocks.mcp.client import MCPClient
from backend.util.request_test_helpers import serve, trust_endpoints

SERVER = "https://mcp.example.com/v1/mcp"
LINK = "https://mcp.example.com/meta/v1/mcp"
PATH_FORM = "https://mcp.example.com/.well-known/oauth-protected-resource/v1/mcp"
ROOT_FORM = "https://mcp.example.com/.well-known/oauth-protected-resource"


def _metadata(name: str, resource: Any = SERVER) -> dict[str, Any]:
    return {
        "resource": resource,
        "authorization_servers": [f"https://{name}.example.com"],
    }


def _reply(status: int, body: Any = None, *challenges: str) -> MagicMock:
    headers = CIMultiDict([("WWW-Authenticate", value) for value in challenges])
    reply = MagicMock(status=status, headers=headers)
    reply.json.return_value = body
    return reply


class FakeHTTP:
    """Stands in for ``Requests``: the server's answer to a call, and the
    documents it and other hosts publish. A call *fails* instead of answering
    when given an exception or a function to do so."""

    def __init__(self, answer: Any, documents: dict[str, Any], fails: Any = None):
        self.fetched: list[str] = []
        self.documents = documents
        self.made: list[dict[str, Any]] = []
        self.post = AsyncMock(return_value=answer, side_effect=fails)
        self.delete = AsyncMock()

    def __call__(self, **kwargs: Any) -> "FakeHTTP":
        self.made.append(kwargs)
        return self

    async def get(self, url: str) -> MagicMock:
        self.fetched.append(url)
        document = self.documents.get(url)
        return _reply(404) if document is None else _reply(200, document)


class StalledLink(FakeHTTP):
    """The document at ``LINK`` is asked for and never arrives."""

    async def get(self, url: str) -> MagicMock:
        reply = await super().get(url)
        if url == LINK:
            await asyncio.Event().wait()
        return reply


def _challenge(url: str = LINK) -> MagicMock:
    return _reply(401, None, f'Bearer resource_metadata="{url}"')


async def _discover(http: FakeHTTP, **client_args: Any) -> dict[str, Any] | None:
    with patch.object(client_module, "Requests", http):
        metadata, _ = await MCPClient(SERVER, **client_args).discover_auth()
    return metadata


@pytest.mark.asyncio
async def test_the_servers_own_link_is_used_before_the_well_known_urls():
    http = FakeHTTP(
        _challenge(), {LINK: _metadata("linked"), PATH_FORM: _metadata("guessed")}
    )

    assert await _discover(http) == _metadata("linked")
    assert http.fetched == [LINK]


@pytest.mark.asyncio
async def test_the_client_says_whether_the_link_led_to_the_metadata():
    documents = {LINK: _metadata("linked"), PATH_FORM: _metadata("path")}
    http = FakeHTTP(_challenge(), documents)
    client = MCPClient(SERVER)

    with patch.object(client_module, "Requests", http):
        assert await client.discover_auth() == (documents[LINK], True)
        assert await client.discover_auth(follow_link=False) == (
            documents[PATH_FORM],
            False,
        )

    assert http.post.await_count == 1
    assert http.fetched == [LINK, PATH_FORM]


@pytest.mark.asyncio
async def test_the_well_known_urls_follow_a_link_that_leads_nowhere():
    http = FakeHTTP(_challenge(), {ROOT_FORM: _metadata("root")})

    assert await _discover(http) == _metadata("root")
    assert http.fetched == [LINK, PATH_FORM, ROOT_FORM]


@pytest.mark.parametrize(
    "resource", ["https://evil.example.net/v1/mcp", "https://mcp.example.com", None]
)
@pytest.mark.asyncio
async def test_linked_metadata_for_another_resource_is_refused(resource: str | None):
    http = FakeHTTP(_challenge(), {LINK: _metadata("linked", resource)})

    assert await _discover(http) is None
    assert http.fetched == [LINK, PATH_FORM, ROOT_FORM]


@pytest.mark.asyncio
async def test_a_link_to_the_root_url_does_not_displace_the_servers_own_document():
    documents = {
        ROOT_FORM: _metadata("root", "https://mcp.example.com"),
        PATH_FORM: _metadata("path"),
    }

    assert await _discover(FakeHTTP(_challenge(ROOT_FORM), documents)) == (
        _metadata("path")
    )


@pytest.mark.asyncio
async def test_a_refused_link_to_the_root_url_is_still_tried_as_a_well_known_url():
    metadata = _metadata("root", "https://mcp.example.com")
    http = FakeHTTP(_challenge(ROOT_FORM), {ROOT_FORM: metadata})

    assert await _discover(http) == metadata
    assert http.fetched == [ROOT_FORM, PATH_FORM, ROOT_FORM]


@pytest.mark.asyncio
async def test_a_link_to_the_first_well_known_url_is_fetched_once():
    http = FakeHTTP(_challenge(PATH_FORM), {ROOT_FORM: _metadata("root")})

    assert await _discover(http) == _metadata("root")
    assert http.fetched == [PATH_FORM, ROOT_FORM]


@pytest.mark.asyncio
async def test_a_cleartext_link_from_an_https_server_is_never_fetched():
    link = LINK.replace("https://", "http://")
    http = FakeHTTP(_challenge(link), {link: _metadata("linked")})

    assert await _discover(http) is None
    assert http.fetched == [PATH_FORM, ROOT_FORM]


@pytest.mark.parametrize(
    ("answer", "fails"),
    [
        pytest.param(_reply(401), None, id="no-header"),
        pytest.param(
            _reply(401, None, f'Bearer resource_metadata="{LINK}'),
            None,
            id="malformed-header",
        ),
        pytest.param(
            _reply(403, None, f'Bearer resource_metadata="{LINK}"'),
            None,
            id="not-a-401",
        ),
        pytest.param(None, ConnectionError, id="call-failed"),
    ],
)
@pytest.mark.asyncio
async def test_without_a_challenge_only_the_well_known_urls_are_tried(
    answer: Any, fails: Any
):
    documents = {LINK: _metadata("linked"), PATH_FORM: _metadata("path")}
    http = FakeHTTP(answer, documents, fails)

    assert await _discover(http) == _metadata("path")
    assert http.fetched == [PATH_FORM]


@pytest.mark.asyncio
async def test_a_server_too_slow_to_answer_does_not_hold_up_the_well_known_urls(
    monkeypatch: pytest.MonkeyPatch,
):
    async def never_answers(*args: Any, **kwargs: Any) -> None:
        await asyncio.Event().wait()

    monkeypatch.setattr(client_module, "_LINKED_METADATA_TIMEOUT_SECONDS", 0.01)
    http = FakeHTTP(None, {PATH_FORM: _metadata("path")}, never_answers)

    assert await _discover(http) == _metadata("path")


@pytest.mark.asyncio
async def test_a_link_that_never_answers_does_not_hold_up_the_well_known_urls(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(client_module, "_LINKED_METADATA_TIMEOUT_SECONDS", 0.01)
    http = StalledLink(_challenge(), {PATH_FORM: _metadata("path")})

    assert await _discover(http) == _metadata("path")
    assert http.fetched == [LINK, PATH_FORM]


@pytest.mark.asyncio
async def test_the_challenge_is_asked_for_without_the_clients_credential():
    http = FakeHTTP(_challenge(), {LINK: _metadata("linked")})

    await _discover(http, authorization="Bearer secret")

    assert http.post.await_count == 1
    assert "secret" not in str(http.made)


@pytest.mark.asyncio
async def test_a_session_opened_by_a_server_that_needs_no_sign_in_is_closed():
    answer = _reply(200)
    answer.headers["Mcp-Session-Id"] = "session-1"
    http = FakeHTTP(answer, {})

    assert await _discover(http) is None
    http.delete.assert_awaited_once()


@pytest.mark.parametrize("status", [429, 503])
@pytest.mark.asyncio
async def test_the_challenge_is_asked_for_once(
    monkeypatch: pytest.MonkeyPatch, status: int
):
    asked: list[str] = []

    async def busy(request: web.Request) -> web.Response:
        asked.append(request.method)
        return web.Response(status=status)

    app = web.Application()
    app.router.add_post("/mcp", busy)
    runner, url = await serve(app)
    trust_endpoints(monkeypatch, url)
    try:
        assert await MCPClient(f"{url}/mcp").discover_auth() == (None, False)
    finally:
        await runner.cleanup()

    assert asked == ["POST"]


@pytest.mark.asyncio
async def test_a_session_slow_to_close_does_not_cost_the_link(
    monkeypatch: pytest.MonkeyPatch,
):
    async def never_answers(*args: Any, **kwargs: Any) -> None:
        await asyncio.Event().wait()

    monkeypatch.setattr(client_module, "_PROBE_CLOSE_TIMEOUT_SECONDS", 0.01)
    challenge = _challenge()
    challenge.headers["Mcp-Session-Id"] = "session-1"
    http = FakeHTTP(challenge, {LINK: _metadata("linked")})
    http.delete.side_effect = never_answers

    assert await _discover(http) == _metadata("linked")
    http.delete.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_session_is_closed_when_the_link_never_answers(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(client_module, "_LINKED_METADATA_TIMEOUT_SECONDS", 0.01)
    challenge = _challenge()
    challenge.headers["Mcp-Session-Id"] = "session-1"
    http = StalledLink(challenge, {PATH_FORM: _metadata("path")})

    assert await _discover(http) == _metadata("path")
    http.delete.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_session_on_a_stream_held_open_is_closed(
    monkeypatch: pytest.MonkeyPatch,
):
    """The stream ends only when the session is deleted, so waiting for the
    whole body would wait until the watchdog gives up."""
    monkeypatch.setattr(client_module, "_LINKED_METADATA_TIMEOUT_SECONDS", 60)
    closed = asyncio.Event()

    async def hold_open(request: web.Request) -> web.StreamResponse:
        stream = web.StreamResponse(
            headers={"Content-Type": "text/event-stream", "Mcp-Session-Id": "s-1"}
        )
        await stream.prepare(request)
        await stream.write(b'data: {"jsonrpc": "2.0", "id": 1, "result": {}}\n\n')
        await closed.wait()
        return stream

    async def delete(request: web.Request) -> web.Response:
        assert request.headers["Mcp-Session-Id"] == "s-1"
        closed.set()
        return web.Response(status=204)

    app = web.Application()
    app.router.add_post("/mcp", hold_open)
    app.router.add_delete("/mcp", delete)
    runner, url = await serve(app)
    trust_endpoints(monkeypatch, url)
    try:
        found = await asyncio.wait_for(MCPClient(f"{url}/mcp").discover_auth(), 15)
        assert found == (None, False)
        assert closed.is_set()
    finally:
        closed.set()
        await runner.cleanup()


@pytest.mark.asyncio
async def test_a_link_to_a_private_address_is_never_reached(
    monkeypatch: pytest.MonkeyPatch,
):
    """Nothing is stubbed here: the server is trusted by host and port, and its
    link goes through the URL check to a neighbour that is not."""
    reached: list[str] = []
    server_url = ""

    async def internal(request: web.Request) -> web.Response:
        reached.append(request.path)
        return web.json_response(_metadata("internal", server_url))

    async def refuse(request: web.Request) -> web.Response:
        challenge = f'Bearer resource_metadata="{internal_url}/prm"'
        return web.Response(status=401, headers={"WWW-Authenticate": challenge})

    async def well_known(request: web.Request) -> web.Response:
        return web.json_response(_metadata("public", server_url))

    internal_app, server_app = web.Application(), web.Application()
    internal_app.router.add_get("/prm", internal)
    server_app.router.add_post("/mcp", refuse)
    server_app.router.add_get("/.well-known/oauth-protected-resource/mcp", well_known)
    internal_runner, internal_url = await serve(internal_app)
    server_runner, server_origin = await serve(server_app)
    server_url = f"{server_origin}/mcp"
    try:
        trust_endpoints(monkeypatch, server_origin)
        found, _ = await MCPClient(server_url).discover_auth()
        assert found == _metadata("public", server_url)
        assert reached == []

        # The same link is followed once the operator trusts its host.
        trust_endpoints(monkeypatch, server_origin, internal_url)
        found, _ = await MCPClient(server_url).discover_auth()
        assert found == _metadata("internal", server_url)
        assert reached == ["/prm"]
    finally:
        await server_runner.cleanup()
        await internal_runner.cleanup()


ISSUER = "https://auth.example.com/tenant"
ISSUER_METADATA_URLS = [
    "https://auth.example.com/.well-known/oauth-authorization-server/tenant",
    "https://auth.example.com/.well-known/openid-configuration/tenant",
    "https://auth.example.com/tenant/.well-known/openid-configuration",
]


@pytest.mark.parametrize("position", range(len(ISSUER_METADATA_URLS)))
@pytest.mark.asyncio
async def test_issuer_metadata_is_looked_up_in_the_order_the_mcp_spec_lists(
    position: int,
):
    document = {"issuer": ISSUER, "authorization_endpoint": f"{ISSUER}/authorize"}
    http = FakeHTTP(None, {url: document for url in ISSUER_METADATA_URLS[position:]})

    with patch.object(client_module, "Requests", http):
        found = await MCPClient(SERVER).discover_auth_server_metadata(ISSUER)

    assert found == (document, ISSUER)
    assert http.fetched == ISSUER_METADATA_URLS[: position + 1]
