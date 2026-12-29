"""The whole proxy, over real sockets: a SOCKS5 client on one side, an HTTP
server on the other, mitmproxy with the addon in between.

This is where the tenant boundary is tested adversarially: what a box can and
cannot get by presenting credentials that are wrong, stale, or another's.
"""

import asyncio
import base64
import hashlib
import json
import logging
from typing import Optional

import fakeredis
import httpx
import pytest

from swap_proxy import source as source_module
from swap_proxy.__main__ import build_master
from swap_proxy.addon import MAX_BODY_BYTES, SwapProxyAddon
from swap_proxy.egress import EgressGuard
from swap_proxy.owners import CREDENTIAL_KEY_PREFIX, OwnerDirectory
from swap_proxy.quota import RequestQuota
from swap_proxy.source import BackendCredentialSource, SourceUnavailable
from swap_proxy.swap import Credential, host_in_list

TOKEN_A = "ghp_userAsecretvalue0001"
TOKEN_B = "ghp_userBsecretvalue0002"
UPSTREAM_HOST = "localhost"


class FakeRedis:
    def __init__(self):
        self.store: dict[str, str] = {}
        self.lua = fakeredis.FakeAsyncRedis()

    async def get(self, name):
        return self.store.get(name)

    async def eval(self, script, numkeys, *keys_and_args):
        # The quota's script, run as Lua.
        return await self.lua.eval(script, numkeys, *keys_and_args)

    def add_box(
        self,
        username: str,
        secret: str,
        user_id: Optional[str],
        owner: str,
        swaps: Optional[bool] = None,
    ):
        self.store[CREDENTIAL_KEY_PREFIX + username] = json.dumps(
            {
                "owner": owner,
                "user_id": user_id,
                "swaps": user_id is not None if swaps is None else swaps,
                "sandbox_id": "sb-" + username[-4:],
                "secret_sha256": hashlib.sha256(secret.encode()).hexdigest(),
            }
        )


class FakeSource:
    """github is bound to the upstream's name; each user has their own token."""

    def __init__(self):
        self.tokens = {"user-a": TOKEN_A, "user-b": TOKEN_B}
        self.hosts: tuple[str, ...] = (UPSTREAM_HOST,)
        self.down = False
        self.anywhere = False  # the credential's ``swap_anywhere``
        self.asked: list[tuple[str, str, str]] = []
        self.boxes: set[str] = set()

    async def bound_names(self, host):
        if self.down:
            raise SourceUnavailable("down")
        return {"github"} if host_in_list(host, self.hosts) else set()

    async def resolve(self, user_id, name, host, box):
        self.asked.append((user_id, name, host))
        self.boxes.add(box)
        if self.down:
            raise SourceUnavailable("down")
        token = self.tokens.get(user_id)
        if name != "github" or token is None or not host_in_list(host, self.hosts):
            return None
        return Credential(
            "github", {"access_token": token}, self.hosts, swap_anywhere=self.anywhere
        )


class Upstream:
    """Answers every request with what it received, as JSON.

    *pad* grows the answer by that many bytes; *chunked* sends it without a
    length, cut in the middle of *split_at* so a value straddles two chunks.
    *unending* sends the head of a chunked answer and then "chunks" for as long
    as somebody reads them, or nothing ("silence").
    """

    def __init__(self):
        self.seen: list[dict] = []
        self.port = 0
        self.pad = 0
        self.chunked = False
        self.split_at = b""
        self.unending = ""
        self.hung_up = asyncio.Event()  # an unending answer's reader has gone
        # Something the provider holds and answers every request with, as a
        # gist the box once wrote a swapped value into would.
        self.stored = ""

    async def start(self):
        self._server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        self.port = self._server.sockets[0].getsockname()[1]

    async def stop(self):
        self._server.close()
        await self._server.wait_closed()

    async def _handle(self, reader, writer):
        try:
            head = (await reader.readuntil(b"\r\n\r\n")).decode()
            lines = head.split("\r\n")
            method, path, _ = lines[0].split(" ")
            headers = dict(line.split(": ", 1) for line in lines[1:] if ": " in line)
            headers = {k.lower(): v for k, v in headers.items()}
            if "chunked" in headers.get("transfer-encoding", ""):
                body = await self._read_chunked(reader)
            else:
                body = await reader.readexactly(int(headers.get("content-length", 0)))
            received = {
                "method": method,
                "path": path,
                "headers": headers,
                "body": body.decode("utf-8", "replace"),
            }
            self.seen.append(received)
            # A large body is kept for the test to look at, not echoed back.
            echoed = received if len(body) < 65536 else {**received, "body": ""}
            stored = {"stored": self.stored} if self.stored else {}
            payload = json.dumps({**echoed, **stored, "pad": "x" * self.pad}).encode()
            head = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
            if self.unending:
                writer.write(head + b"Transfer-Encoding: chunked\r\n\r\n")
                await self._never_end(reader, writer)
            elif self.chunked:
                cut = payload.find(self.split_at) + len(self.split_at) // 2
                writer.write(
                    head + b"Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
                )
                for part in (payload[:cut], payload[cut:]):
                    writer.write(f"{len(part):x}\r\n".encode() + part + b"\r\n")
                    await writer.drain()
                writer.write(b"0\r\n\r\n")
            else:
                writer.write(
                    head
                    + f"Content-Length: {len(payload)}\r\n".encode()
                    + b"Connection: close\r\n\r\n"
                    + payload
                )
            await writer.drain()
        except (ConnectionError, asyncio.IncompleteReadError):
            pass  # the proxy refused the exchange and hung up
        finally:
            writer.close()

    async def _never_end(self, reader, writer) -> None:
        try:
            while self.unending == "chunks" and not reader.at_eof():
                writer.write(b"400\r\n" + b"x" * 1024 + b"\r\n")
                await writer.drain()
                await asyncio.sleep(0.001)
            await reader.read()
        finally:
            self.hung_up.set()

    @staticmethod
    async def _read_chunked(reader) -> bytes:
        body = b""
        while size := int((await reader.readline()).strip(), 16):
            body += (await reader.readexactly(size + 2))[:-2]
        await reader.readline()
        return body


class Proxy:
    def __init__(self, redis, source, allow, allow_insecure_swap=True, quota=None):
        self.redis, self.source = redis, source
        self._addon = SwapProxyAddon(
            OwnerDirectory(redis),
            source,
            EgressGuard(allow),
            quota=quota,
            allow_insecure_swap=allow_insecure_swap,
        )

    async def start(self, tmp_path):
        self.master = build_master(self._addon, "127.0.0.1", 0, str(tmp_path))
        self._task = asyncio.create_task(self.master.run())
        server = self.master.addons.get("proxyserver")
        assert server is not None
        for _ in range(200):
            addrs = server.listen_addrs()
            if addrs and addrs[0][1]:
                self.port = addrs[0][1]
                return
            await asyncio.sleep(0.05)
        raise RuntimeError("proxy did not start")

    async def stop(self):
        self.master.shutdown()
        await self._task


async def socks5_request(
    proxy_port: int,
    username: str,
    secret: str,
    dest_host: str,
    dest_port: int,
    request: bytes,
) -> Optional[bytes]:
    """Speak SOCKS5 by hand; ``None`` means the proxy refused the connection."""
    reader, writer = await asyncio.open_connection("127.0.0.1", proxy_port)
    try:
        writer.write(b"\x05\x01\x02")  # one method offered: username/password
        if await reader.readexactly(2) != b"\x05\x02":
            return None
        u, p = username.encode(), secret.encode()
        writer.write(b"\x01" + bytes([len(u)]) + u + bytes([len(p)]) + p)
        if await reader.readexactly(2) != b"\x01\x00":
            return None
        h = dest_host.encode()
        writer.write(
            b"\x05\x01\x00\x03" + bytes([len(h)]) + h + dest_port.to_bytes(2, "big")
        )
        reply = await reader.readexactly(10)
        if reply[1] != 0:
            return None
        writer.write(request)
        await writer.drain()
        return await asyncio.wait_for(reader.read(), timeout=10)
    except (asyncio.IncompleteReadError, ConnectionError):
        return None
    finally:
        writer.close()


def http_get(path="/user", headers=None, host=UPSTREAM_HOST) -> bytes:
    lines = [f"GET {path} HTTP/1.1", f"Host: {host}", "Connection: close"]
    lines += [f"{k}: {v}" for k, v in (headers or {}).items()]
    return ("\r\n".join(lines) + "\r\n\r\n").encode()


def http_post(
    body: bytes,
    content_type: str,
    *,
    chunks: Optional[list[bytes]] = None,
    authorization: str = "Bearer hsurr:github",
) -> bytes:
    """With a length, or (given *chunks*) chunked and without one."""
    lines = [
        "POST /repo.git/git-receive-pack HTTP/1.1",
        f"Host: {UPSTREAM_HOST}",
        "Connection: close",
        f"Authorization: {authorization}",
        f"Content-Type: {content_type}",
    ]
    if chunks is None:
        lines.append(f"Content-Length: {len(body)}")
        return ("\r\n".join(lines) + "\r\n\r\n").encode() + body
    lines.append("Transfer-Encoding: chunked")
    framed = b"".join(f"{len(c):x}\r\n".encode() + c + b"\r\n" for c in chunks)
    return ("\r\n".join(lines) + "\r\n\r\n").encode() + framed + b"0\r\n\r\n"


def body_of(raw: Optional[bytes]) -> dict:
    assert raw, "no response through the proxy"
    head, _, body = raw.partition(b"\r\n\r\n")
    if b"chunked" in head.lower():
        decoded = b""
        while body:
            size, _, body = body.partition(b"\r\n")
            decoded += body[: int(size, 16)]
            body = body[int(size, 16) + 2 :]
        body = decoded
    return json.loads(body)


def audit_lines(caplog) -> list[dict]:
    return [
        json.loads(r.message) for r in caplog.records if r.name == "swap_proxy.audit"
    ]


@pytest.fixture
async def stack(tmp_path):
    redis, source, upstream = FakeRedis(), FakeSource(), Upstream()
    await upstream.start()
    proxy = Proxy(redis, source, allow=["127.0.0.0/8", "::1"])
    await proxy.start(tmp_path)
    redis.add_box("box-" + "a" * 16, "secret-a", "user-a", "session:s-a")
    redis.add_box("box-" + "b" * 16, "secret-b", "user-b", "expert:e-b")
    redis.add_box("box-" + "c" * 16, "secret-c", None, "session:anonymous")
    redis.add_box("box-" + "d" * 16, "secret-d", "user-a", "block:user-a", swaps=False)
    yield proxy, upstream, source
    await proxy.stop()
    await upstream.stop()


BOX_A = ("box-" + "a" * 16, "secret-a")
BOX_B = ("box-" + "b" * 16, "secret-b")
BOX_C = ("box-" + "c" * 16, "secret-c")
BOX_D = ("box-" + "d" * 16, "secret-d")
BEARER = {"Authorization": "Bearer hsurr:github"}


async def test_a_placeholder_becomes_the_owners_token_and_the_echo_is_scrubbed(stack):
    proxy, upstream, _ = stack
    raw = await socks5_request(
        proxy.port, *BOX_A, UPSTREAM_HOST, upstream.port, http_get(headers=BEARER)
    )
    # The provider received the real token...
    assert upstream.seen[0]["headers"]["authorization"] == f"Bearer {TOKEN_A}"
    # ...and the box, which got its own request echoed back, did not.
    assert TOKEN_A.encode() not in (raw or b"")
    assert body_of(raw)["headers"]["authorization"] == "Bearer hsurr:github"


class Backend:
    """The backend's own answers over HTTP, as its swap service sends them
    (``backend/backend/copilot/swap_service_test.py`` has the format)."""

    def __init__(self, values: dict[str, str], scrub_only: dict[str, str]):
        self.values, self.scrub_only = values, scrub_only
        self.incomplete = False
        self.sources: list[BackendCredentialSource] = []

    def take_away(self, name: str) -> None:
        self.scrub_only[name] = self.values.pop(name)

    def source(self) -> BackendCredentialSource:
        """What a proxy that has just started knows: nothing yet."""

        def answer(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/get_swap_bindings":
                return httpx.Response(200, json={"github": [UPSTREAM_HOST]})
            return httpx.Response(
                200,
                json={
                    "name": "github",
                    "values": self.values,
                    "allowed_hosts": [UPSTREAM_HOST],
                    "scrub_only": self.scrub_only,
                    "incomplete": self.incomplete,
                },
            )

        client = httpx.AsyncClient(transport=httpx.MockTransport(answer))
        source = BackendCredentialSource("http://backend", client)
        self.sources.append(source)
        return source

    async def close(self) -> None:
        for source in self.sources:
            await source.aclose()


@pytest.mark.parametrize("since", ["the same proxy", "another proxy"])
@pytest.mark.parametrize("other", [{}, {"b": TOKEN_B}], ids=["alone", "with another"])
async def test_a_login_taken_away_between_two_requests_is_removed_and_not_sent(
    tmp_path, monkeypatch, since, other
):
    """The provider answers the second request with the login's key, whatever the
    proxy still knows of the first."""
    monkeypatch.setattr(source_module, "_CREDENTIAL_TTL", 0.0)
    redis, upstream = FakeRedis(), Upstream()
    redis.add_box(*BOX_A, "user-a", "session:s-a")
    await upstream.start()
    backend = Backend({"a": TOKEN_A, **other}, {})

    async def ask(proxy: Proxy, name: str) -> dict:
        raw = await socks5_request(
            proxy.port,
            *BOX_A,
            UPSTREAM_HOST,
            upstream.port,
            http_get(headers={"Authorization": f"Bearer hsurr:github:{name}"}),
        )
        assert TOKEN_A.encode() not in (raw or b"")
        assert TOKEN_B.encode() not in (raw or b"")
        return body_of(raw)

    proxies = [
        Proxy(redis, backend.source(), allow=["127.0.0.0/8", "::1"]) for _ in range(2)
    ]
    for number, proxy in enumerate(proxies):
        (tmp_path / str(number)).mkdir()
        await proxy.start(tmp_path / str(number))
    try:
        await ask(proxies[0], "a")
        assert upstream.seen[-1]["headers"]["authorization"] == f"Bearer {TOKEN_A}"

        backend.take_away("a")
        upstream.stored = f"{TOKEN_A} {TOKEN_B}" if other else TOKEN_A
        proxy = proxies[0 if since == "the same proxy" else 1]
        answered = await ask(proxy, "a")
        # It leaves as the box wrote it, and what comes back is cleaned.
        sent = upstream.seen[-1]["headers"]["authorization"]
        assert sent == "Bearer hsurr:github:a"
        assert answered["stored"].split()[0] == "hsurr:github:a"

        if other:
            answered = await ask(proxy, "b")
            sent = upstream.seen[-1]["headers"]["authorization"]
            assert sent == f"Bearer {TOKEN_B}"
            assert answered["stored"] == "hsurr:github:a hsurr:github:b"
    finally:
        for proxy in proxies:
            await proxy.stop()
        await backend.close()
        await upstream.stop()


async def test_a_write_whose_answer_is_withheld_says_it_may_have_gone_through(tmp_path):
    redis, upstream = FakeRedis(), Upstream()
    redis.add_box(*BOX_A, "user-a", "session:s-a")
    await upstream.start()
    upstream.stored = TOKEN_B
    backend = Backend({"a": TOKEN_A}, {})
    backend.incomplete = True
    proxy = Proxy(redis, backend.source(), allow=["127.0.0.0/8", "::1"])
    await proxy.start(tmp_path)
    try:
        raw = await socks5_request(
            proxy.port,
            *BOX_A,
            UPSTREAM_HOST,
            upstream.port,
            http_post(
                b'{"title": "Once"}',
                "application/json",
                authorization="Bearer hsurr:github:a",
            ),
        )
    finally:
        await proxy.stop()
        await backend.close()
        await upstream.stop()
    # It was sent, once, with the login that works.
    [sent] = upstream.seen
    assert sent["headers"]["authorization"] == f"Bearer {TOKEN_A}"
    assert raw is not None and raw.startswith(b"HTTP/1.1 424 ")
    head, _, said = raw.partition(b"\r\n\r\n")
    assert b"may have gone through (the service answered 200)" in said
    assert f"content-length: {len(said)}".encode() in head.lower()
    assert TOKEN_A.encode() not in raw and TOKEN_B.encode() not in raw


@pytest.mark.parametrize("unending", ["chunks", "silence"])
async def test_a_withheld_answer_that_never_ends_is_hung_up_on(tmp_path, unending):
    """On both sides: the box waits for nothing, and nobody reads on for it."""
    redis, upstream = FakeRedis(), Upstream()
    redis.add_box(*BOX_A, "user-a", "session:s-a")
    await upstream.start()
    upstream.unending = unending
    backend = Backend({"a": TOKEN_A}, {})
    backend.incomplete = True
    proxy = Proxy(redis, backend.source(), allow=["127.0.0.0/8", "::1"])
    await proxy.start(tmp_path)
    try:
        raw = await socks5_request(
            proxy.port,
            *BOX_A,
            UPSTREAM_HOST,
            upstream.port,
            http_get(headers={"Authorization": "Bearer hsurr:github:a"}),
        )
        await asyncio.wait_for(upstream.hung_up.wait(), timeout=5)
    finally:
        await proxy.stop()
        await backend.close()
        await upstream.stop()
    assert len(upstream.seen) == 1
    assert raw == b""


async def test_each_box_gets_its_own_users_token(stack):
    proxy, upstream, source = stack
    for box in (BOX_A, BOX_B):
        await socks5_request(
            proxy.port, *box, UPSTREAM_HOST, upstream.port, http_get(headers=BEARER)
        )
    sent = [seen["headers"]["authorization"] for seen in upstream.seen]
    assert sent == [f"Bearer {TOKEN_A}", f"Bearer {TOKEN_B}"]
    # The backend is told which box asks: its record of that box decides.
    assert source.boxes == {BOX_A[0], BOX_B[0]}


@pytest.mark.parametrize(
    "username, secret",
    [
        (BOX_A[0], "wrong-secret"),
        (BOX_A[0], BOX_B[1]),  # another box's secret
        ("box-" + "f" * 16, "secret-a"),  # a username nobody minted
        ("e2b:egress:cred:" + BOX_A[0], "secret-a"),  # not a username at all
        (BOX_A[0], ""),
    ],
)
async def test_a_connection_nobody_vouches_for_is_refused_at_the_door(
    stack, username, secret
):
    proxy, upstream, _ = stack
    raw = await socks5_request(
        proxy.port, username, secret, UPSTREAM_HOST, upstream.port, http_get()
    )
    assert raw is None and upstream.seen == []


async def test_no_authentication_is_not_an_offer_the_proxy_accepts(stack):
    proxy, _, _ = stack
    reader, writer = await asyncio.open_connection("127.0.0.1", proxy.port)
    writer.write(b"\x05\x01\x00")  # "no authentication" only
    assert (await reader.readexactly(2))[1] == 0xFF
    writer.close()


async def test_a_rotated_credential_stops_opening_the_door(stack):
    proxy, upstream, _ = stack
    del proxy.redis.store[CREDENTIAL_KEY_PREFIX + BOX_A[0]]
    raw = await socks5_request(
        proxy.port, *BOX_A, UPSTREAM_HOST, upstream.port, http_get()
    )
    assert raw is None


@pytest.mark.parametrize("box", [BOX_C, BOX_D], ids=["no user", "a block's box"])
async def test_a_box_that_does_not_swap_egresses_with_its_placeholder_intact(
    stack, box
):
    """A block runs a graph someone else may have written: it has a user, and
    still must not get to act with that user's accounts."""
    proxy, upstream, source = stack
    username, secret = box
    request = http_get(headers=BEARER)
    await socks5_request(
        proxy.port, username, secret, UPSTREAM_HOST, upstream.port, request
    )
    assert upstream.seen[0]["headers"]["authorization"] == "Bearer hsurr:github"
    assert source.asked == []


async def test_a_placeholder_for_an_unbound_host_goes_out_literally(stack, caplog):
    proxy, upstream, source = stack
    source.hosts = ("api.github.com",)
    with caplog.at_level(logging.INFO, logger="swap_proxy.audit"):
        await socks5_request(
            proxy.port, *BOX_A, UPSTREAM_HOST, upstream.port, http_get(headers=BEARER)
        )
    assert upstream.seen[0]["headers"]["authorization"] == "Bearer hsurr:github"
    assert source.asked == []
    (line,) = audit_lines(caplog)
    assert (line["event"], line["reason"]) == ("refused", "unbound-host")
    assert line["owner"] == "session:s-a" and line["placeholder"] == "hsurr:github"


async def test_a_backend_that_cannot_be_asked_means_no_swap_and_no_answer(
    stack, caplog
):
    """Nothing is swapped in, and what comes back is not passed on: without the
    backend the proxy cannot tell which of the user's values it might hold."""
    proxy, upstream, source = stack
    source.down = True
    with caplog.at_level(logging.INFO, logger="swap_proxy.audit"):
        raw = await socks5_request(
            proxy.port, *BOX_A, UPSTREAM_HOST, upstream.port, http_get(headers=BEARER)
        )
    assert upstream.seen[0]["headers"]["authorization"] == "Bearer hsurr:github"
    assert b"200 OK" not in (raw or b"")
    events = [(line["event"], line.get("reason")) for line in audit_lines(caplog)]
    assert events == [
        ("refused", "resolver-unavailable"),
        ("refused-response", "resolver-unavailable"),
    ]


async def test_the_audit_names_the_swap_and_never_the_value(stack, caplog):
    proxy, upstream, _ = stack
    with caplog.at_level(logging.INFO):
        await socks5_request(
            proxy.port, *BOX_A, UPSTREAM_HOST, upstream.port, http_get(headers=BEARER)
        )
    audit = audit_lines(caplog)
    who = {
        "owner": "session:s-a",
        "user_id": "user-a",
        "sandbox_id": "sb-aaaa",
        "host": UPSTREAM_HOST,
    }
    assert audit == [
        {"ts": audit[0]["ts"], "event": "swapped", "placeholder": "hsurr:github"} | who,
        # The upstream echoed the token back; the box got the placeholder.
        {"ts": audit[1]["ts"], "event": "scrubbed"} | who,
    ]
    assert TOKEN_A not in caplog.text


# ------------------------------------------------- bodies too large to hold
#
# mitmproxy streams a body over MAX_BODY_BYTES, and a box chooses the size of
# what it sends and, by what it asks for, of what comes back.

OVER = MAX_BODY_BYTES + 1024 * 1024


async def test_a_padded_response_that_echoes_the_token_is_refused_not_passed_on(
    stack, caplog
):
    proxy, upstream, _ = stack
    upstream.pad = OVER
    with caplog.at_level(logging.INFO, logger="swap_proxy.audit"):
        raw = await socks5_request(
            proxy.port, *BOX_A, UPSTREAM_HOST, upstream.port, http_get(headers=BEARER)
        )
    assert upstream.seen[0]["headers"]["authorization"] == f"Bearer {TOKEN_A}"
    assert TOKEN_A.encode() not in (raw or b"") and b"xxxx" not in (raw or b"")
    events = [(line["event"], line.get("reason")) for line in audit_lines(caplog)]
    assert events == [("swapped", None), ("refused-response", "too-large-to-scrub")]


async def test_a_padded_response_without_a_length_is_refused_too(stack, caplog):
    proxy, upstream, _ = stack
    upstream.pad, upstream.chunked, upstream.split_at = OVER, True, TOKEN_A.encode()
    with caplog.at_level(logging.INFO, logger="swap_proxy.audit"):
        raw = await socks5_request(
            proxy.port, *BOX_A, UPSTREAM_HOST, upstream.port, http_get(headers=BEARER)
        )
    assert TOKEN_A.encode() not in (raw or b"") and b"xxxx" not in (raw or b"")
    events = [(line["event"], line.get("reason")) for line in audit_lines(caplog)]
    assert events == [("swapped", None), ("refused-response", "too-large-to-scrub")]


async def test_a_token_split_across_two_chunks_of_a_response_is_scrubbed(stack, caplog):
    proxy, upstream, _ = stack
    upstream.pad, upstream.chunked, upstream.split_at = 1024, True, TOKEN_A.encode()
    with caplog.at_level(logging.INFO, logger="swap_proxy.audit"):
        raw = await socks5_request(
            proxy.port, *BOX_A, UPSTREAM_HOST, upstream.port, http_get(headers=BEARER)
        )
    assert TOKEN_A.encode() not in (raw or b"")
    assert body_of(raw)["headers"]["authorization"] == "Bearer hsurr:github"
    assert [line["event"] for line in audit_lines(caplog)] == ["swapped", "scrubbed"]


GIT_BASIC = "Basic " + base64.b64encode(b"x-access-token:hsurr:github").decode()


@pytest.mark.parametrize("chunked", [False, True], ids=["with a length", "chunked"])
async def test_a_large_push_authenticates_while_its_pack_streams(
    stack, caplog, chunked
):
    """As git sends it: HTTP Basic (also for a token in the remote URL, which
    git turns into this header).  The body is binary and is not touched; the
    header must still be swapped before it leaves, and the audit must be about
    what reached the wire."""
    proxy, upstream, _ = stack
    pack = b"PACK\x00\xff" + b"\x00" * OVER
    chunks = [pack[: len(pack) // 2], pack[len(pack) // 2 :]] if chunked else None
    request = http_post(
        pack,
        "application/x-git-receive-pack-request",
        chunks=chunks,
        authorization=GIT_BASIC,
    )
    with caplog.at_level(logging.INFO, logger="swap_proxy.audit"):
        await socks5_request(proxy.port, *BOX_A, UPSTREAM_HOST, upstream.port, request)
    sent = upstream.seen[0]["headers"]["authorization"]
    assert base64.b64decode(sent.split()[1]) == f"x-access-token:{TOKEN_A}".encode()
    assert len(upstream.seen[0]["body"]) == len(pack)
    # One swap, then the scrub of the header the upstream echoed back.
    assert [line["event"] for line in audit_lines(caplog)] == ["swapped", "scrubbed"]


@pytest.mark.parametrize("chunked", [False, True], ids=["with a length", "chunked"])
async def test_a_text_body_too_large_to_hold_goes_out_literally_and_the_audit_says_so(
    stack, caplog, chunked
):
    """For a credential that may go into a body at all (``swap_anywhere``)."""
    proxy, upstream, source = stack
    source.anywhere = True
    body = b'{"token": "hsurr:github", "pad": "' + b"x" * OVER + b'"}'
    chunks = [body[:20], body[20:]] if chunked else None
    request = http_post(body, "application/json", chunks=chunks)
    with caplog.at_level(logging.INFO, logger="swap_proxy.audit"):
        await socks5_request(proxy.port, *BOX_A, UPSTREAM_HOST, upstream.port, request)
    seen = upstream.seen[0]
    assert seen["headers"]["authorization"] == f"Bearer {TOKEN_A}"
    assert seen["body"] == body.decode()  # intact, placeholder and all
    events = [(line["event"], line.get("reason")) for line in audit_lines(caplog)]
    # One swap, the header's; the body's placeholder is not claimed.
    assert events == [
        ("swapped", None),
        ("body-not-swapped", "body-too-large"),
        ("scrubbed", None),  # the echoed header
    ]


async def test_a_placeholder_split_across_two_chunks_of_a_request_is_swapped(
    stack, caplog
):
    """For a credential that may go into a body at all (``swap_anywhere``)."""
    proxy, upstream, source = stack
    source.anywhere = True
    body = b'{"token": "hsurr:github"}'
    request = http_post(body, "application/json", chunks=[body[:15], body[15:]])
    with caplog.at_level(logging.INFO, logger="swap_proxy.audit"):
        raw = await socks5_request(
            proxy.port, *BOX_A, UPSTREAM_HOST, upstream.port, request
        )
    assert json.loads(upstream.seen[0]["body"]) == {"token": TOKEN_A}
    assert TOKEN_A.encode() not in (raw or b"")
    events = [line["event"] for line in audit_lines(caplog)]
    assert events == ["swapped", "swapped", "scrubbed"]


async def test_private_address_space_is_out_of_reach(tmp_path):
    """The same stack with nothing allowed: the upstream on loopback stands in
    for a metadata server or a neighbouring service."""
    redis, upstream = FakeRedis(), Upstream()
    await upstream.start()
    proxy = Proxy(redis, FakeSource(), allow=[])
    await proxy.start(tmp_path)
    redis.add_box(*BOX_A, "user-a", "session:s-a")
    try:
        for dest in ("localhost", "127.0.0.1", "::ffff:127.0.0.1"):
            raw = await socks5_request(
                proxy.port, *BOX_A, dest, upstream.port, http_get()
            )
            assert not raw or b"200 OK" not in raw
        assert upstream.seen == []
    finally:
        await proxy.stop()
        await upstream.stop()


@pytest.mark.parametrize("chunked", [False, True], ids=["with a length", "chunked"])
async def test_by_default_a_body_goes_out_literally_and_only_the_header_is_swapped(
    stack, caplog, chunked
):
    """A value swapped into a body could be stored at the provider and read
    back in any encoding it offers; so by default it is not."""
    proxy, upstream, _ = stack
    body = b'{"files": {"a.txt": {"content": "hsurr:github"}}}'
    chunks = [body[:15], body[15:]] if chunked else None
    request = http_post(body, "application/json", chunks=chunks)
    with caplog.at_level(logging.INFO, logger="swap_proxy.audit"):
        await socks5_request(proxy.port, *BOX_A, UPSTREAM_HOST, upstream.port, request)
    seen = upstream.seen[0]
    assert seen["headers"]["authorization"] == f"Bearer {TOKEN_A}"
    assert seen["body"] == body.decode()
    events = [(line["event"], line.get("reason")) for line in audit_lines(caplog)]
    # Under the streaming limit mitmproxy holds even a chunked body, so the
    # literal placeholder is seen and audited either way.
    assert events == [
        ("swapped", None),
        ("refused", "outside-authorization"),
        ("scrubbed", None),
    ]


async def test_gh_style_token_authorization_is_swapped(stack):
    """``gh`` sends ``Authorization: token ...``."""
    proxy, upstream, _ = stack
    request = http_get(headers={"Authorization": "token hsurr:github"})
    raw = await socks5_request(
        proxy.port, *BOX_A, UPSTREAM_HOST, upstream.port, request
    )
    assert upstream.seen[0]["headers"]["authorization"] == f"token {TOKEN_A}"
    assert body_of(raw)["headers"]["authorization"] == "token hsurr:github"


async def test_past_its_quota_a_box_reads_why_and_the_provider_sees_nothing(tmp_path):
    redis, source, upstream = FakeRedis(), FakeSource(), Upstream()
    await upstream.start()
    quota = RequestQuota(redis, per_box=1, per_user=0, window=3600)
    proxy = Proxy(redis, source, allow=["127.0.0.0/8", "::1"], quota=quota)
    await proxy.start(tmp_path)
    redis.add_box(*BOX_A, "user-a", "session:s-a")
    try:
        replies = [
            await socks5_request(
                proxy.port,
                *BOX_A,
                UPSTREAM_HOST,
                upstream.port,
                http_get(headers=BEARER),
            )
            for _ in range(2)
        ]
    finally:
        await proxy.stop()
        await upstream.stop()
    assert len(upstream.seen) == 1  # the second never left
    assert replies[1] is not None
    assert replies[1].startswith(b"HTTP/1.1 429")
    assert b"request not sent" in replies[1]
    assert TOKEN_A.encode() not in replies[1]
