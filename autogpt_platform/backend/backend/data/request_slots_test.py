import asyncio

import pytest
from prometheus_client import REGISTRY

from backend.data import request_slots
from backend.util.exceptions import RequestSlotUnavailableError

IN_USE = "autogpt_live_request_slots_in_use"
WAITS = "autogpt_live_request_slot_wait_seconds_count"
WAIT_BUCKETS = "autogpt_live_request_slot_wait_seconds_bucket"


def _sample(name: str, labels: dict[str, str] | None = None) -> float:
    return REGISTRY.get_sample_value(name, labels or {}) or 0.0


@pytest.mark.asyncio
async def test_a_held_slot_is_counted_in_use_and_its_wait_is_recorded():
    in_use, waits = _sample(IN_USE), _sample(WAITS)

    async with request_slots.request_slot():
        assert _sample(IN_USE) == in_use + 1
        assert _sample(WAITS) == waits + 1

    assert _sample(IN_USE) == in_use


@pytest.mark.asyncio
async def test_a_wait_past_the_bound_is_refused_and_recorded(monkeypatch):
    monkeypatch.setattr(request_slots, "LIVE_REQUEST_SLOT_WAIT_SECONDS", 0.05)
    slots = request_slots.loop_request_slots()
    in_use, waits = _sample(IN_USE), _sample(WAITS)
    quick = _sample(WAIT_BUCKETS, {"le": "0.025"})
    held = 0
    try:
        for _ in range(request_slots.LIVE_REQUEST_TRANSACTION_LIMIT):
            await slots.acquire()
            held += 1

        async def ask_for_a_slot() -> None:
            async with request_slots.request_slot():
                pass

        with pytest.raises(RequestSlotUnavailableError):
            # Bounded far above the slot wait, so a wait without a bound fails
            # here instead of hanging the run.
            await asyncio.wait_for(ask_for_a_slot(), timeout=10)
    finally:
        for _ in range(held):
            slots.release()

    assert _sample(IN_USE) == in_use
    assert _sample(WAITS) == waits + 1
    # The refused wait lasted the whole bound, so it isn't among the quick ones.
    assert _sample(WAIT_BUCKETS, {"le": "0.025"}) == quick
    async with request_slots.request_slot():
        assert _sample(IN_USE) == in_use + 1
