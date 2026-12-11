import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

import pytest
from prometheus_client import REGISTRY

from backend.data import request_slots, tenancy
from backend.util.exceptions import RequestSlotUnavailableError

IN_USE = "autogpt_live_request_slots_in_use"
WAITS = "autogpt_live_request_slot_wait_seconds_count"
WAIT_BUCKETS = "autogpt_live_request_slot_wait_seconds_bucket"
GRANTED = {"outcome": "granted"}
REFUSED = {"outcome": "refused"}


def _sample(name: str, labels: dict[str, str] | None = None) -> float:
    return REGISTRY.get_sample_value(name, labels or {}) or 0.0


@pytest.fixture
def short_bound(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(request_slots, "LIVE_REQUEST_SLOT_WAIT_SECONDS", 0.05)


@asynccontextmanager
async def _every_slot_taken() -> AsyncIterator[Callable[[], None]]:
    """Take every slot; the yielded call gives one back early."""
    slots = request_slots.loop_request_slots()
    held = 0

    def give_one_back() -> None:
        nonlocal held
        slots.release()
        held -= 1

    try:
        for _ in range(request_slots.LIVE_REQUEST_TRANSACTION_LIMIT):
            await slots.acquire()
            held += 1
        yield give_one_back
    finally:
        for _ in range(held):
            slots.release()


async def _hold_a_slot() -> bool:
    async with request_slots.request_slot():
        return True


@pytest.mark.asyncio
async def test_a_held_slot_is_counted_in_use_and_its_wait_is_recorded():
    in_use, waits = _sample(IN_USE), _sample(WAITS, GRANTED)

    async with request_slots.request_slot():
        assert _sample(IN_USE) == in_use + 1
        assert _sample(WAITS, GRANTED) == waits + 1

    assert _sample(IN_USE) == in_use


@pytest.mark.asyncio
async def test_inside_an_api_request_a_wait_past_the_bound_is_refused(short_bound):
    in_use = _sample(IN_USE)
    granted, refused = _sample(WAITS, GRANTED), _sample(WAITS, REFUSED)
    quick = _sample(WAIT_BUCKETS, {**REFUSED, "le": "0.025"})

    async with _every_slot_taken():
        with request_slots.bounded_slot_waits():
            with pytest.raises(RequestSlotUnavailableError):
                # Bounded far above the slot wait, so a wait without a bound
                # fails here instead of hanging the run.
                await asyncio.wait_for(_hold_a_slot(), timeout=10)

    assert _sample(IN_USE) == in_use
    assert _sample(WAITS, GRANTED) == granted
    assert _sample(WAITS, REFUSED) == refused + 1
    # The refused wait lasted the whole bound, so it isn't among the quick ones.
    assert _sample(WAIT_BUCKETS, {**REFUSED, "le": "0.025"}) == quick
    with request_slots.bounded_slot_waits():
        assert await _hold_a_slot()


@pytest.mark.parametrize(
    "where",
    ["outside an API request", "in a completion check", "in work that outlives it"],
)
@pytest.mark.asyncio
async def test_other_waits_last_until_a_slot_comes_free(short_bound, where: str):
    """Work outside a request, the check after a route has acted, and work a
    request started that outlives it: none has anyone to retry it, so each
    waits past the bound and gets the slot when one comes free."""

    async def wait() -> bool:
        if where == "outside an API request":
            return await _hold_a_slot()
        with request_slots.bounded_slot_waits():
            if where == "in a completion check":
                with request_slots.completion_check():
                    return await _hold_a_slot()
            outliving = asyncio.create_task(
                _hold_a_slot(), context=tenancy.context_without_live_tenancy_scopes()
            )
            return await outliving

    async with _every_slot_taken() as give_one_back:
        waiting = asyncio.create_task(wait())
        # Past the bound: a bounded wait would have been refused by now.
        await asyncio.sleep(0.25)
        assert not waiting.done()
        give_one_back()
        assert await asyncio.wait_for(waiting, timeout=10)
