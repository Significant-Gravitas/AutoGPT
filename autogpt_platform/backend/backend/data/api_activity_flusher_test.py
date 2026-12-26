"""The API-activity flusher ends once it has nothing left to write, so a sleep
that returns at once costs it a pass or two, never a frozen event loop; and
counting a request reads nothing, while a flush reads each account's plan once."""

import asyncio
from datetime import UTC, date, datetime, time
from unittest.mock import AsyncMock

import pytest

from backend.data import api_activity

KEY = "api_requests:internal:2026-11-28"
# A flusher still going after this many passes would never have stopped.
MAX_PASSES = 20
DAY = date(2026, 11, 28)


@pytest.fixture(autouse=True)
def plans(mocker) -> AsyncMock:
    """Every account has a plan but `no-plan`; no plan read is reused across tests."""
    api_activity._is_paywalled.cache_clear()
    yield mocker.patch.object(
        api_activity,
        "is_user_paywalled",
        AsyncMock(side_effect=lambda user_id: user_id == "no-plan"),
    )
    api_activity._is_paywalled.cache_clear()


async def test_the_flusher_writes_what_it_holds_and_ends_when_idle(mocker):
    passes = 0

    async def instant_sleep(_seconds: float) -> None:
        nonlocal passes
        passes += 1
        if passes > MAX_PASSES:
            raise AssertionError("the flusher kept going with nothing to write")

    # The module's own name: a new patch of the shared one is refused by
    # architecture_test, and it is what froze the loop.
    mocker.patch.object(api_activity, "sleep", AsyncMock(side_effect=instant_sleep))
    write = mocker.patch.object(api_activity, "_write", AsyncMock())
    tally = api_activity._Tally()

    tally.add(KEY, "user-1")
    tally.add(KEY, "user-1")
    first = tally._flusher
    assert first is not None
    await asyncio.wait_for(first, timeout=10)

    write.assert_awaited_once_with({(KEY, "user-1"): 2}, set())
    assert passes == 2
    tally.add(KEY, "user-2")
    second = tally._flusher
    assert second is not None and second is not first
    await asyncio.wait_for(second, timeout=10)
    assert write.await_args_list[-1].args == ({(KEY, "user-2"): 1}, set())


async def test_a_request_reads_no_plan_and_a_flush_reads_each_accounts_once(
    mocker, set_platform_payment, plans
):
    set_platform_payment(True)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.combine(DAY, time(12), tzinfo=UTC)

    mocker.patch.object(api_activity, "datetime", Clock)
    write = mocker.patch.object(api_activity, "_write", AsyncMock())
    tally = api_activity._Tally()
    mocker.patch.object(api_activity, "_tally", tally)

    for user_id in ["paying", "paying", "no-plan"]:
        api_activity.record_api_request(user_id, "internal")
    assert plans.await_count == 0
    await api_activity.flush()
    api_activity.record_api_request("no-plan", "external")
    await api_activity.flush()

    # One read per account, reused by the second flush.
    assert sorted(call.args[0] for call in plans.await_args_list) == [
        "no-plan",
        "paying",
    ]
    assert [call.args for call in write.await_args_list] == [
        (
            {(_key("internal"), "paying"): 2, (_key("internal"), "no-plan"): 1},
            {"no-plan"},
        ),
        ({(_key("external"), "no-plan"): 1}, {"no-plan"}),
    ]
    assert tally._flusher is not None
    tally._flusher.cancel()
    await asyncio.gather(tally._flusher, return_exceptions=True)


def _key(surface: api_activity.APISurface) -> str:
    return api_activity._day_key(surface, DAY)
