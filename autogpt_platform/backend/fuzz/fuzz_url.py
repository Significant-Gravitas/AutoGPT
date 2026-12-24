"""The SSRF guard on outgoing requests, from backend.util.request, driven
through Requests and aiohttp with the network replaced by recorders.

Validation's DNS lookup is stubbed: a numeric host maps to the address
getaddrinfo would give, any name to one public address. aiohttp's connect
step and its own resolvers record what they are asked, then fail.

Properties:
- on an untrusted request, aiohttp never looks a host up itself, past the
  addresses validation pinned; that lookup would skip the blocklist;
- every address aiohttp connects to was given by validation and isn't blocked;
- mode 1: a redirect whose next hop keeps the request's credentials
  (Authorization and Cookie) goes to the same scheme, host and port;
- mode 2: a request to a trusted host looks up only that host.

Input: byte 0 picks the mode. In modes 0 and 2 the rest is the URL; in mode 1,
byte 1 picks the URL redirected from and the rest is the Location header.
"""

import asyncio
import ipaddress
import socket
import ssl
from contextlib import ExitStack
from typing import Any
from unittest.mock import patch
from urllib.parse import ParseResult

from fuzz.harness import fuzz, target_imports, text

with target_imports(__name__, "backend.util.request", "idna", "yarl"):
    import aiohttp
    from aiohttp.abc import AbstractResolver, ResolveResult

    from backend.util.request import (
        Requests,
        _is_ip_blocked,
        _next_hop,
        validate_url_host,
    )

PUBLIC_ADDRESS = "93.184.216.34"
ORIGINS = (
    "https://api.example.com/v1/items?page=2",
    "http://example.com",
    "https://user:pw@example.com:8443/a/b;p?q#f",  # pragma: allowlist secret
    "https://xn--bcher-kva.example/x/",
)
TRUSTED = ["api.example.com", "https://internal.example:8080"]
TRUSTED_HOSTS = {"api.example.com", "internal.example"}
CREDENTIALS = {"Authorization": "Bearer fuzz", "Cookie": "session=fuzz"}
# One CA load for every request, rather than one each.
TLS = ssl.create_default_context()


class _Seen:
    """What a request asked of the stubbed network: the hosts validation looked
    up and the addresses it got, the URLs it checked and whether each was
    trusted, the hosts aiohttp looked up, and the addresses it connected to."""

    def __init__(self) -> None:
        self.validated: list[tuple[str, list[str]]] = []
        self.checked: list[tuple[ParseResult, bool]] = []
        self.lookups: list[str] = []
        self.connects: list[list[str]] = []

    def reset(self) -> None:
        self.validated.clear()
        self.checked.clear()
        self.lookups.clear()
        self.connects.clear()


SEEN = _Seen()


def test_one_input(data: bytes) -> None:
    if len(data) < 2:
        return
    SEEN.reset()
    loop = asyncio.new_event_loop()
    try:
        with _stubbed_network():
            match data[0] % 3:
                case 0:
                    url = text(data[1:])
                    loop.run_until_complete(_attempt(url, []))
                    _check(f"url={url!r}")
                case 1:
                    _check_redirect(loop, ORIGINS[data[1] % len(ORIGINS)], data[2:])
                case _:
                    url = text(data[1:])
                    loop.run_until_complete(_attempt(url, TRUSTED))
                    _check(f"trusted url={url!r}")
    finally:
        loop.close()


def _check_redirect(loop: asyncio.AbstractEventLoop, origin: str, data: bytes) -> None:
    location = text(data)
    origin_url, _, _ = loop.run_until_complete(validate_url_host(origin, []))
    try:
        # As Requests sends a 302's Location on.
        hop = _next_hop(
            "GET",
            302,
            origin_url,
            location,
            headers=dict(CREDENTIALS),
            drop_headers=frozenset(),
            sensitive_headers=(),
            kwargs={},
            keep_post_on_same_origin=False,
        )
    except ValueError:
        return
    SEEN.reset()
    loop.run_until_complete(_attempt(hop.url, []))
    description = f"origin={origin!r} location={location!r} next={hop.url!r}"
    _check(description)
    if SEEN.checked and CREDENTIALS.keys() & hop.headers.keys():
        target = SEEN.checked[0][0]
        if (target.scheme, target.hostname, target.port) != (
            origin_url.scheme,
            origin_url.hostname,
            origin_url.port,
        ):
            raise AssertionError(
                f"{description}: kept the credentials on a hop to {target.geturl()!r}"
            )


async def _attempt(url: str, trusted: list[str]) -> None:
    try:
        await Requests(
            trusted_origins=trusted, raise_for_status=False, retry_max_attempts=1
        ).request("GET", url)
    except (ValueError, OSError, aiohttp.ClientError):
        pass


def _check(description: str) -> None:
    trusted = bool(SEEN.checked) and SEEN.checked[-1][1]
    if SEEN.lookups and not trusted:
        raise AssertionError(
            f"{description}: aiohttp looked up {SEEN.lookups!r} past the "
            f"pinned addresses {SEEN.validated!r}"
        )
    if stray := [h for h in SEEN.lookups if h.rstrip(".") not in TRUSTED_HOSTS]:
        raise AssertionError(
            f"{description}: trusted {SEEN.checked[-1][0].hostname!r}, but "
            f"aiohttp looked up {stray!r}"
        )
    if SEEN.connects and not SEEN.checked:
        raise AssertionError(f"{description}: connected without validating")
    if trusted:
        return
    validated = {address for _, addresses in SEEN.validated for address in addresses}
    for address in (a for addresses in SEEN.connects for a in addresses):
        if address not in validated:
            raise AssertionError(
                f"{description}: connected to {address}, not one of the "
                f"validated {SEEN.validated!r}"
            )
        if _is_ip_blocked(address):
            raise AssertionError(f"{description}: connected to blocked {address}")


def _stubbed_network() -> ExitStack:
    stack = ExitStack()
    for target, stub in (
        ("backend.util.request._resolve_host", _resolve),
        ("backend.util.request.validate_url_host", _validate),
        ("aiohttp.TCPConnector._wrap_create_connection", _connect),
        # HostResolver's fallback, and a trusted request's resolver.
        ("aiohttp.ThreadedResolver", _Lookup),
        ("aiohttp.connector.DefaultResolver", _Lookup),
        ("ssl.create_default_context", lambda *_, **__: TLS),
    ):
        stack.enter_context(patch(target, stub))
    return stack


async def _resolve(hostname: str) -> list[str]:
    try:
        addresses = [socket.inet_ntoa(socket.inet_aton(hostname))]
    except OSError:
        try:
            addresses = [str(ipaddress.IPv6Address(hostname.split("%")[0]))]
        except ValueError:
            addresses = [PUBLIC_ADDRESS]
    SEEN.validated.append((hostname, addresses))
    return addresses


async def _validate(
    url: str, trusted_hostnames: list[str] | None = None
) -> tuple[ParseResult, bool, list[str]]:
    parsed, trusted, addresses = await validate_url_host(url, trusted_hostnames)
    SEEN.checked.append((parsed, trusted))
    return parsed, trusted, addresses


async def _connect(
    self: aiohttp.TCPConnector,
    *args: Any,
    addr_infos: list[Any],
    req: Any,
    timeout: Any,
    client_error: type[Exception] = aiohttp.ClientConnectorError,
    **kwargs: Any,
) -> Any:
    SEEN.connects.append([info[4][0] for info in addr_infos])
    raise client_error(req.connection_key, OSError("fuzz: connecting is stubbed"))


class _Lookup(AbstractResolver):
    """A resolver that records each host it's asked for, then fails."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    async def resolve(
        self, host: str, port: int = 0, family: socket.AddressFamily = socket.AF_INET
    ) -> list[ResolveResult]:
        SEEN.lookups.append(host)
        raise OSError("fuzz: looking up is stubbed")

    async def close(self) -> None:
        pass


if __name__ == "__main__":
    fuzz(test_one_input)
