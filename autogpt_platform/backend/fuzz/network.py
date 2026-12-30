"""Keeps the harnesses offline: target code that tries the network fails."""

import socket
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from unittest.mock import patch


def _deny_network(*args: object, **kwargs: object) -> None:
    raise AssertionError("Attempted network access in an offline harness")


@contextmanager
def offline() -> Iterator[None]:
    with ExitStack() as stack:
        for name in (
            "getaddrinfo",
            "gethostbyname",
            "gethostbyname_ex",
            "create_connection",
        ):
            stack.enter_context(patch.object(socket, name, _deny_network))
        for name in ("connect", "connect_ex", "sendto"):
            stack.enter_context(patch.object(socket.socket, name, _deny_network))
        yield
