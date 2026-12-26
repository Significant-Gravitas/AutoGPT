"""What a checked write's call keeps while it runs (`backend.data.checked_calls`)."""

import asyncio
import logging

import pytest

from backend.data.checked_calls import (
    after_the_check,
    checking_in_call,
    transaction_overran,
)


@pytest.mark.asyncio
async def test_an_overrun_recorded_once_its_call_has_closed_is_logged(
    caplog: pytest.LogCaptureFixture,
):
    """A task the write started outlives the write's call, then fails ending a
    transaction it opened, after the call has read its overruns and answered.
    Recorded on the call it would be read by nothing, so it is logged at error
    level at once, which Sentry files."""
    let_go = asyncio.Event()
    late = RuntimeError("Transaction already closed")

    async def outlive_the_call() -> None:
        await let_go.wait()
        transaction_overran(late)

    with checking_in_call() as call:
        left_running = asyncio.create_task(outlive_the_call())
    with caplog.at_level(logging.ERROR, logger="backend.data.checked_calls"):
        let_go.set()
        async with asyncio.timeout(10):
            await left_running

    assert {
        "recorded on the call": call.overruns,
        "logged": [
            (record.levelno, record.exc_info[1] if record.exc_info else None)
            for record in caplog.records
        ],
    } == {"recorded on the call": [], "logged": [(logging.ERROR, late)]}


@pytest.mark.asyncio
async def test_an_overrun_recorded_while_its_call_runs_is_the_calls(
    caplog: pytest.LogCaptureFixture,
):
    """While the call runs, an overrun is recorded on it for the call to log
    and count (`backend.data.scoped_writes`), not logged here as well."""
    late = RuntimeError("Transaction already closed")

    with caplog.at_level(logging.ERROR, logger="backend.data.checked_calls"):
        with checking_in_call() as call:
            transaction_overran(late)

    assert (call.overruns, caplog.records) == ([late], [])


@pytest.mark.asyncio
async def test_work_put_off_by_a_task_that_outlived_its_call_runs_at_once():
    """A task the write started outlives the write's call, then puts slow work
    off until the check has let go. It has: the work runs at once, rather
    than waiting on a list the answered call never reads."""
    let_go = asyncio.Event()
    ran: list[str] = []

    async def follow_up() -> None:
        ran.append("follow-up")

    async def outlive_the_call() -> None:
        await let_go.wait()
        await after_the_check(follow_up)

    with checking_in_call() as call:
        left_running = asyncio.create_task(outlive_the_call())
    let_go.set()
    async with asyncio.timeout(10):
        await left_running

    assert {"ran": ran, "left on the call": call.after} == {
        "ran": ["follow-up"],
        "left on the call": [],
    }
