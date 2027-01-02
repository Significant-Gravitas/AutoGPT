import asyncio
import logging
import threading
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.copilot import stream_registry
from backend.copilot.executor import processor
from backend.copilot.executor.utils import CoPilotExecutionEntry, CoPilotLogMetadata
from backend.copilot.model import ChatSession
from backend.copilot.response_model import StreamError, StreamStatus


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode",
    [
        "cooperative",
        "task_cancel",
        "shutdown_cancel",
        "provider_error",
        "failure_then_stop",
    ],
)
async def test_user_stop_suppresses_cancellation_without_hiding_failures(mocker, mode):
    cancel = threading.Event()
    closed = []
    entry = CoPilotExecutionEntry(
        session_id="session-stop",
        turn_id="turn-stop",
        user_id="user-stop",
        message="hi",
        is_user_message=True,
        request_arrival_at=0.0,
    )

    async def published_stream(**kwargs):
        try:
            if mode in ("task_cancel", "shutdown_cancel"):
                if mode == "task_cancel":
                    cancel.set()
                raise asyncio.CancelledError()
            if mode == "cooperative":
                cancel.set()
                yield StreamStatus(message="Working")
            else:
                yield StreamError(
                    errorText="provider unavailable", code="provider_down"
                )
        finally:
            if mode == "failure_then_stop":
                cancel.set()
            closed.append(True)

    @asynccontextmanager
    async def no_trial_cost(*args):
        yield

    mocker.patch.object(processor, "account_refusal", AsyncMock(return_value=None))
    mocker.patch.object(processor, "refusal_for", AsyncMock(return_value=None))
    mocker.patch.object(
        processor, "close_browser_daemon", AsyncMock(return_value=False)
    )
    mocker.patch.object(processor, "finish_background_execution", AsyncMock())
    mocker.patch.object(processor, "trial_cost_context", no_trial_cost)
    mocker.patch.object(processor, "ChatConfig", return_value=MagicMock(test_mode=True))
    mocker.patch.object(processor, "stream_chat_completion_dummy", return_value=None)
    mocker.patch(
        "backend.copilot.model.get_chat_session",
        AsyncMock(return_value=ChatSession.new("user-stop", dry_run=False)),
    )
    mocker.patch.object(stream_registry, "publish_chunk", AsyncMock())
    mocker.patch.object(stream_registry, "stream_and_publish", published_stream)
    completed = mocker.patch.object(
        stream_registry, "mark_session_completed", AsyncMock()
    )
    run = processor.CoPilotProcessor()._execute_async(
        entry, cancel, MagicMock(), CoPilotLogMetadata(logging.getLogger(__name__))
    )
    if mode in ("task_cancel", "shutdown_cancel"):
        with pytest.raises(asyncio.CancelledError):
            await run
    else:
        await run

    assert closed == [True]
    completed.assert_awaited_once_with(
        entry.session_id,
        turn_id=entry.turn_id,
        error_message=(
            "provider unavailable"
            if mode in ("provider_error", "failure_then_stop")
            else stream_registry.CANCELLED_MESSAGE
        ),
        error_code=(
            "provider_down" if mode in ("provider_error", "failure_then_stop") else None
        ),
        skip_error_publish=mode in ("cooperative", "task_cancel"),
        turn_origin="chat",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "save, expected",
    [
        ("awaited", ["completed", "saved", "notified"]),
        ("ends_after_give_up", ["completed", "saved", "notified"]),
        ("outlives_the_wait", ["completed", "saved", "notified"]),
    ],
)
async def test_a_stop_confirmed_before_the_save_tells_other_tabs_after_it(
    mocker, save, expected
):
    """A Stop the worker doesn't confirm in time is completed by the cancel
    endpoint, while the engine is still saving the stopped reply. The other
    tabs read the chat on that completion, before the reply is in it, so they
    are told again once the save has run (#17373). When the engine's cleanup
    was given up, its shielded save can still be running: the notice waits
    for it, in the background when it outlasts the wait."""
    cancel = threading.Event()
    events: list[str] = []
    entry = CoPilotExecutionEntry(
        session_id="session-late-save",
        turn_id="turn-late-save",
        user_id="user-late-save",
        message="hi",
        is_user_message=True,
        request_arrival_at=0.0,
    )
    status = {"value": "running"}
    pending: list[asyncio.Future[ChatSession]] = []
    wait_for_final_save = processor.sdk_service.wait_for_final_save
    release = asyncio.Event()

    async def mark_session_completed(session_id, **kwargs):
        if status["value"] != "running":
            return False
        status["value"] = "failed"
        events.append("completed")
        return True

    async def published_stream(**kwargs):
        try:
            cancel.set()
            yield StreamStatus(message="Working")
        finally:
            # The cancel endpoint gives up waiting and completes the turn
            # while the engine's save of the stopped reply is still running.
            await mark_session_completed(entry.session_id)
            if save == "awaited":
                await asyncio.sleep(0.01)
                events.append("saved")
            else:
                # The heartbeat gave up on the cleanup with the save in flight.
                pending.append(asyncio.ensure_future(late_save()))
                processor.sdk_service._track_final_save(entry.session_id, pending[0])

    async def late_save():
        if save == "outlives_the_wait":
            await release.wait()
        await asyncio.sleep(0.01)
        events.append("saved")
        return ChatSession.new("user-late-save", dry_run=False)

    async def notify(session_id, turn_id):
        assert (session_id, turn_id) == (entry.session_id, entry.turn_id)
        events.append("notified")

    @asynccontextmanager
    async def no_trial_cost(*args):
        yield

    mocker.patch.object(processor, "account_refusal", AsyncMock(return_value=None))
    mocker.patch.object(processor, "refusal_for", AsyncMock(return_value=None))
    mocker.patch.object(
        processor, "close_browser_daemon", AsyncMock(return_value=False)
    )
    mocker.patch.object(processor, "finish_background_execution", AsyncMock())
    mocker.patch.object(processor, "trial_cost_context", no_trial_cost)
    mocker.patch.object(processor, "ChatConfig", return_value=MagicMock(test_mode=True))
    mocker.patch.object(processor, "stream_chat_completion_dummy", return_value=None)
    mocker.patch(
        "backend.copilot.model.get_chat_session",
        AsyncMock(return_value=ChatSession.new("user-late-save", dry_run=False)),
    )
    mocker.patch.object(stream_registry, "publish_chunk", AsyncMock())
    mocker.patch.object(stream_registry, "stream_and_publish", published_stream)
    mocker.patch.object(
        stream_registry, "mark_session_completed", side_effect=mark_session_completed
    )
    mocker.patch.object(stream_registry, "notify_stopped_turn_saved", notify)
    mocker.patch.object(
        processor.sdk_service,
        "wait_for_final_save",
        lambda session_id: wait_for_final_save(session_id, timeout=0.1),
    )

    try:
        await processor.CoPilotProcessor()._execute_async(
            entry, cancel, MagicMock(), CoPilotLogMetadata(logging.getLogger(__name__))
        )
        if save == "outlives_the_wait":
            # Nothing is sent while the save runs past the wait; once it
            # ends, the notice follows it.
            assert events == ["completed"]
            release.set()
            await asyncio.gather(*processor.sdk_service._background_tasks)
    finally:
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)

    assert events == expected
