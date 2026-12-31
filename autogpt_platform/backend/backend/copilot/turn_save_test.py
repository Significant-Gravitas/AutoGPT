"""A stopped turn can finish saving after its stream has already closed."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.copilot import model as chat_model
from backend.copilot.model import ChatMessage, ChatSession
from backend.copilot.turn_save import (
    StoppedTurnRefresh,
    TurnSaveTracker,
    write_then_notify,
)
from backend.util.exceptions import RedisError


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [RuntimeError, RedisError])
async def test_failed_final_write_never_announces_saved_rows(failure) -> None:
    saved = AsyncMock()
    write = AsyncMock(side_effect=failure("write failed"))
    with pytest.raises(failure, match="write failed"):
        await write_then_notify(write(), TurnSaveTracker(saved))
    await asyncio.sleep(0)
    saved.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [True, False])
async def test_saved_rows_refresh_after_backfills_even_on_cancellation(cancel):
    repairing = asyncio.Event()
    release = asyncio.Event()
    saved = asyncio.Event()

    async def backfill():
        repairing.set()
        await release.wait()

    async def notify():
        saved.set()

    driver = asyncio.create_task(
        write_then_notify(AsyncMock()(), TurnSaveTracker(notify), backfill=backfill)
    )
    try:
        await asyncio.wait_for(repairing.wait(), timeout=5)
        await asyncio.sleep(0)
        assert not saved.is_set()
        if cancel:
            driver.cancel()
            with pytest.raises(asyncio.CancelledError):
                await driver
        else:
            release.set()
            await driver
        await asyncio.wait_for(saved.wait(), timeout=5)
    finally:
        if not driver.done():
            driver.cancel()
            await asyncio.gather(driver, return_exceptions=True)


@pytest.mark.asyncio
async def test_notification_failure_does_not_turn_a_save_into_a_failure() -> None:
    saved = AsyncMock(side_effect=RuntimeError("notification failed"))
    write = AsyncMock()
    await write_then_notify(write(), TurnSaveTracker(saved))
    write.assert_awaited_once()
    await asyncio.sleep(0)
    saved.assert_awaited_once()


@pytest.mark.asyncio
async def test_cancelled_baseline_write_cannot_replace_a_newer_turn() -> None:
    """Through the save itself: a write shielded or detached anywhere on the
    way would still land after the caller was cancelled."""
    started = asyncio.Event()
    release = asyncio.Event()
    rows = ["original"]
    saved = AsyncMock()

    async def add_rows(**_kwargs) -> int:
        started.set()
        await release.wait()
        rows.append("stopped")
        return 1

    session = ChatSession.new("user-1", dry_run=False)
    session.messages = [
        ChatMessage(role="user", content="hello", sequence=0),
        ChatMessage(role="assistant", content="stopped"),
    ]
    db = MagicMock(add_chat_messages_batch=add_rows)
    with patch.object(chat_model, "chat_db", return_value=db):
        driver = asyncio.create_task(
            chat_model._save_session_to_db(
                session,
                1,
                skip_existence_check=True,
                on_db_saved=TurnSaveTracker(saved),
            )
        )
        await asyncio.wait_for(started.wait(), timeout=5)
        driver.cancel()
        with pytest.raises(asyncio.CancelledError):
            await driver
        rows.append("successor")
        release.set()
        for _ in range(5):
            await asyncio.sleep(0)
    assert rows == ["original", "successor"]
    assert session.messages[-1].sequence is None
    saved.assert_not_awaited()


@pytest.mark.asyncio
async def test_refresh_can_finish_after_cancel_once_rows_are_saved() -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    refreshed = asyncio.Event()
    order: list[str] = []

    async def write() -> None:
        order.append("saved")

    async def refresh() -> None:
        started.set()
        await release.wait()
        order.append("refresh")
        refreshed.set()

    cached = asyncio.Event()
    hold = asyncio.Event()

    async def persist() -> None:
        await write_then_notify(write(), TurnSaveTracker(refresh))
        order.append("cached")
        cached.set()
        await hold.wait()

    driver = asyncio.create_task(persist())
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        await asyncio.wait_for(cached.wait(), timeout=5)
        assert order == ["saved", "cached"]
    finally:
        driver.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await driver
    await asyncio.wait_for(refreshed.wait(), timeout=5)
    assert order == ["saved", "cached", "refresh"]


@pytest.mark.asyncio
async def test_only_the_latest_continuation_can_confirm_a_stopped_turn():
    notify = AsyncMock()
    first = TurnSaveTracker(notify)
    await first()
    assert first.saved
    second = first.continuation()
    assert not first.saved
    # A delayed callback belonging to the first write cannot confirm the next.
    await first()
    assert not first.saved
    notify.assert_awaited_once()
    await second()
    assert first.saved
    assert notify.await_count == 2


@pytest.mark.asyncio
async def test_commit_is_visible_before_the_notification_task_runs():
    delivered = asyncio.Event()

    async def notify():
        delivered.set()

    saved = TurnSaveTracker(notify)
    await write_then_notify(AsyncMock()(), saved)
    assert saved.saved
    await asyncio.wait_for(delivered.wait(), timeout=5)


@pytest.mark.asyncio
async def test_a_completion_that_reports_the_save_needs_no_refresh():
    publish = AsyncMock(return_value=True)
    refresh = StoppedTurnRefresh(publish)
    assert refresh.report(True) is True
    # The save's notifier can still run after the completion went out.
    await refresh.on_saved()
    await refresh.after_completion(True)
    publish.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_save_that_finds_the_turn_running_refreshes_after_completion():
    # Still marked running: the registry declines to publish.
    publish = AsyncMock(side_effect=[False, True])
    refresh = StoppedTurnRefresh(publish)
    refresh.report(False)
    await refresh.on_saved()
    await refresh.after_completion(True)
    assert publish.await_count == 2
    # Sent once; nothing asks again.
    await refresh.on_saved()
    await refresh.after_completion(True)
    assert publish.await_count == 2


@pytest.mark.asyncio
async def test_a_refresh_already_sent_is_not_repeated_after_completion():
    publish = AsyncMock(return_value=True)
    refresh = StoppedTurnRefresh(publish)
    await refresh.on_saved()
    refresh.report(False)
    await refresh.after_completion(True)
    publish.assert_awaited_once()


@pytest.mark.asyncio
async def test_an_unsaved_stopped_turn_sends_no_refresh_after_completion():
    publish = AsyncMock(return_value=True)
    refresh = StoppedTurnRefresh(publish)
    refresh.report(False)
    await refresh.after_completion(False)
    publish.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_save_while_held_refreshes_only_on_release():
    # The executor still owes the stopped marker when the engine saves.
    publish = AsyncMock(return_value=True)
    refresh = StoppedTurnRefresh(publish)
    refresh.hold()
    await refresh.on_saved()
    publish.assert_not_awaited()
    await refresh.release()
    publish.assert_awaited_once()
    # Sent once; nothing asks again.
    await refresh.on_saved()
    refresh.report(False)
    await refresh.after_completion(True)
    publish.assert_awaited_once()


@pytest.mark.asyncio
async def test_release_without_a_save_sends_nothing():
    publish = AsyncMock(return_value=True)
    refresh = StoppedTurnRefresh(publish)
    refresh.hold()
    await refresh.release()
    publish.assert_not_awaited()
    # A save after the marker step refreshes at once.
    await refresh.on_saved()
    publish.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_save_held_past_a_completion_that_reports_it_sends_nothing():
    publish = AsyncMock(return_value=True)
    refresh = StoppedTurnRefresh(publish)
    refresh.hold()
    await refresh.on_saved()
    refresh.report(True)
    await refresh.release()
    publish.assert_not_awaited()
