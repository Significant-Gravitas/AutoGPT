"""`removal_during` says whether a removal waited only when it saw it: a
timeout or a lock lookup that fails is an error, and the held request is let
go all the same."""

import asyncio

import httpx
import pytest

from backend.api.request_path import removal_waits
from backend.api.request_path.removal_waits import Hold, removal_during


class _Request:
    """A request whose write is held, and whether it got to its end."""

    def __init__(self) -> None:
        self.hold = Hold()
        self.finished = False

    async def send(self) -> httpx.Response:
        await self.hold.before(self._write)()
        return httpx.Response(204)

    async def _write(self) -> None:
        self.finished = True

    async def removal(self) -> None:
        """Goes through once the request has been let go."""
        while not self.finished:
            await asyncio.sleep(0.01)


async def _never() -> None:
    await asyncio.Event().wait()


async def _at_once() -> None:
    return None


async def test_neither_a_wait_nor_a_finished_removal_in_time_fails(
    monkeypatch: pytest.MonkeyPatch,
):
    async def sees_nothing(_keys: list[str]) -> str:
        await _never()
        return ""

    monkeypatch.setattr(removal_waits, "waiting_on", sees_nothing)
    monkeypatch.setattr(removal_waits, "REMOVAL_WAIT", 0.2)
    request = _Request()

    with pytest.raises(TimeoutError, match="neither finished nor waited"):
        await removal_during(request.send(), request.hold, request.removal, "a-lock")

    assert request.finished


async def test_a_failed_lock_lookup_is_raised_not_read_as_a_wait(
    monkeypatch: pytest.MonkeyPatch,
):
    request = _Request()

    async def fails(_keys: list[str]) -> str:
        raise RuntimeError("pg_locks can't be read")

    monkeypatch.setattr(removal_waits, "waiting_on", fails)

    with pytest.raises(RuntimeError, match="pg_locks can't be read"):
        await removal_during(request.send(), request.hold, request.removal, "a-lock")

    assert request.finished


async def test_a_removal_that_goes_through_didnt_wait(monkeypatch: pytest.MonkeyPatch):
    async def sees_nothing(_keys: list[str]) -> str:
        await _never()
        return ""

    monkeypatch.setattr(removal_waits, "waiting_on", sees_nothing)
    request = _Request()

    waited, response = await removal_during(
        request.send(), request.hold, _at_once, "a-lock"
    )

    assert (waited, response.status_code) == (False, 204)
