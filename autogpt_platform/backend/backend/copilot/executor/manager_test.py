"""Tests for the copilot manager: what runs after a turn, and the cancel consumer.

The engine-switch dispatch is the handoff between a finished baseline turn and
the server-initiated SDK continuation turn — the highest-risk link in the
engine-switch flow (see ``backend.copilot.engine_switch``). These tests pin its
retry/give-up contract, and the order it keeps with a turn's deferred work.
"""

import contextlib
import threading
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest
from pika.exceptions import UnroutableError
from pika.spec import BasicProperties

from backend.copilot import after_turn
from backend.copilot.active_turns import SessionNotIdle
from backend.copilot.config import ChatConfig
from backend.copilot.constants import STREAM_LOCK_PREFIX
from backend.copilot.engine_switch import CONTINUATION_MESSAGE, SwitchRequest
from backend.copilot.executor.lock_wait import LONGEST_WAIT_SECONDS
from backend.copilot.executor.utils import (
    COPILOT_CANCEL_EXCHANGE,
    LEGACY_COPILOT_CANCEL_QUEUE_NAME,
    CancelCoPilotEvent,
    CoPilotExecutionEntry,
)
from backend.copilot.stream_registry import get_turn_terminal_key

from . import cli_warmup, manager
from .manager import (
    _SWITCH_DISPATCH_ATTEMPTS,
    CoPilotExecutor,
    _dispatch_after_turn,
    _dispatch_engine_switch_continuation,
    _persist_switch_failure_marker,
)

_SWITCH = SwitchRequest(user_id="user-1", organization_id="org-1", team_id=None)


@pytest.fixture(autouse=True)
def mock_chat_session():
    session = SimpleNamespace(
        metadata=SimpleNamespace(
            llm_auth_provider=None,
            llm_credential_id=None,
        )
    )
    with patch(
        "backend.copilot.model.get_chat_session",
        new_callable=AsyncMock,
        return_value=session,
    ) as mock_get_session:
        yield mock_get_session


async def test_dispatch_succeeds_first_try():
    with (
        patch(
            "backend.copilot.executor.manager.schedule_turn", new_callable=AsyncMock
        ) as mock_schedule,
    ):
        await _dispatch_engine_switch_continuation("sess-1", _SWITCH)

    assert mock_schedule.await_count == 1
    kwargs = mock_schedule.call_args.kwargs
    assert kwargs["session_id"] == "sess-1"
    assert kwargs["user_id"] == "user-1"
    assert kwargs["organization_id"] == "org-1"
    assert kwargs["message"] == CONTINUATION_MESSAGE
    assert kwargs["is_user_message"] is False
    assert "mode" not in kwargs


async def test_dispatch_preserves_codex_transport_for_engine_switch(
    mock_chat_session,
):
    mock_chat_session.return_value.metadata.llm_auth_provider = "codex"
    mock_chat_session.return_value.metadata.llm_credential_id = "cred-codex"
    with patch(
        "backend.copilot.executor.manager.schedule_turn",
        new_callable=AsyncMock,
    ) as mock_schedule:
        await _dispatch_engine_switch_continuation("sess-1", _SWITCH)

    kwargs = mock_schedule.call_args.kwargs
    assert "mode" not in kwargs
    assert kwargs["llm_auth_provider"] == "codex"
    assert kwargs["llm_credential_id"] == "cred-codex"


@pytest.fixture
def mock_dispatch_sleep():
    mock_sleep = AsyncMock()
    with patch(
        "backend.copilot.executor.manager.asyncio", SimpleNamespace(sleep=mock_sleep)
    ):
        yield mock_sleep


async def test_dispatch_retries_until_success(mock_dispatch_sleep):
    with (
        patch(
            "backend.copilot.executor.manager.schedule_turn",
            new_callable=AsyncMock,
            side_effect=[RuntimeError("rmq down"), RuntimeError("rmq down"), None],
        ) as mock_schedule,
    ):
        await _dispatch_engine_switch_continuation("sess-1", _SWITCH)

    assert mock_schedule.await_count == 3
    assert mock_dispatch_sleep.await_args_list == [call(1), call(2)]


@pytest.mark.parametrize("error", [RuntimeError("rmq down"), SessionNotIdle("sess-1")])
async def test_dispatch_gives_up_after_bounded_attempts_with_user_visible_marker(
    mock_dispatch_sleep,
    error: Exception,
):
    with (
        patch(
            "backend.copilot.executor.manager.schedule_turn",
            new_callable=AsyncMock,
            side_effect=error,
        ) as mock_schedule,
        patch(
            "backend.copilot.executor.manager._persist_switch_failure_marker",
            new_callable=AsyncMock,
        ) as mock_marker,
    ):
        await _dispatch_engine_switch_continuation("sess-1", _SWITCH)

    assert mock_schedule.await_count == _SWITCH_DISPATCH_ATTEMPTS
    assert mock_dispatch_sleep.await_args_list == [call(1), call(2)]
    mock_marker.assert_awaited_once_with("sess-1")


async def test_no_failure_marker_on_success():
    with (
        patch("backend.copilot.executor.manager.schedule_turn", new_callable=AsyncMock),
        patch(
            "backend.copilot.executor.manager._persist_switch_failure_marker",
            new_callable=AsyncMock,
        ) as mock_marker,
    ):
        await _dispatch_engine_switch_continuation("sess-1", _SWITCH)

    mock_marker.assert_not_awaited()


async def test_failure_marker_persists_error_row():
    with patch(
        "backend.copilot.model.append_and_save_message", new_callable=AsyncMock
    ) as mock_append:
        await _persist_switch_failure_marker("sess-1")

    assert mock_append.await_count == 1
    session_id, message = mock_append.call_args.args
    assert session_id == "sess-1"
    assert message.role == "assistant"
    assert "Could not start the agent-building engine" in message.content


async def test_a_finished_turn_starts_its_continuation_before_its_deferred_work():
    """The wake must find the continuation's turn running and leave its cards to
    it; the other order starts two turns for one chat."""
    order: list[str] = []
    after_turn.turn_started("turn-1")
    await after_turn.run_after_turn("turn-1", _recording(order, "wake"))
    threads = _RecordedThreads()

    with (
        patch(
            "backend.copilot.executor.manager.engine_switch.pop_switch",
            return_value=_SWITCH,
        ),
        patch(
            "backend.copilot.executor.manager._dispatch_engine_switch_continuation",
            new=AsyncMock(side_effect=lambda *_: order.append("continuation")),
        ),
        patch("backend.copilot.executor.manager.threading.Thread", new=threads),
    ):
        assert order == []
        _dispatch_after_turn("sess-1", "turn-1", error_msg=None)
        threads.join()

    assert order == ["continuation", "wake"]
    assert after_turn.turn_finished("turn-1") == []


def test_turn_done_with_error_skips_dispatch_but_consumes_switch():
    with (
        patch(
            "backend.copilot.executor.manager.engine_switch.pop_switch",
            return_value=_SWITCH,
        ) as mock_pop,
        patch("backend.copilot.executor.manager.threading.Thread") as mock_thread,
    ):
        _dispatch_after_turn("sess-1", "turn-2", error_msg="boom")

    mock_pop.assert_called_once_with("sess-1")
    mock_thread.assert_not_called()


def test_turn_done_without_switch_or_deferred_work_is_noop():
    with (
        patch(
            "backend.copilot.executor.manager.engine_switch.pop_switch",
            return_value=None,
        ),
        patch("backend.copilot.executor.manager.threading.Thread") as mock_thread,
    ):
        _dispatch_after_turn("sess-1", "turn-3", error_msg=None)

    mock_thread.assert_not_called()


@pytest.mark.parametrize("error", [None, RuntimeError("boom")])
def test_a_finished_turn_gives_its_heap_back_last(monkeypatch, error):
    """The trim can take a while, so the chat is free for its next turn first."""
    order: list[str] = []
    executor = CoPilotExecutor()
    turn: Future = Future()
    executor._executor = MagicMock(submit=MagicMock(return_value=turn))
    lock = MagicMock()
    lock.try_acquire.return_value = executor.executor_id
    lock.release.side_effect = lambda: order.append("lock released")
    monkeypatch.setattr(manager, "ClusterLock", lambda **_: lock)
    no_records = MagicMock(exists=MagicMock(return_value=0))
    monkeypatch.setattr(manager.redis, "get_redis", lambda: no_records)
    monkeypatch.setattr(
        manager,
        "_dispatch_after_turn",
        lambda _s, turn_id, _e: (
            order.append("follow-up started"),
            after_turn.turn_finished(turn_id),
        ),
    )
    monkeypatch.setattr(
        manager,
        "trim_glibc_heap",
        lambda: order.append(f"trimmed with {len(executor.active_tasks)} active"),
    )
    entry = CoPilotExecutionEntry(
        session_id="sess-1", turn_id="turn-1", user_id="user-1", message="hi"
    )

    executor._handle_run_message(
        MagicMock(), MagicMock(), MagicMock(), entry.model_dump_json().encode()
    )
    assert order == []
    assert after_turn.running_here("turn-1")
    if error:
        turn.set_exception(error)
    else:
        turn.set_result(None)

    assert order == ["lock released", "follow-up started", "trimmed with 0 active"]
    assert not after_turn.running_here("turn-1")


@pytest.mark.parametrize(
    "latest_turn, signals", [("turn-1", {"turn-1"}), ("turn-2", set())]
)
def test_an_entry_whose_turn_ended_is_acked_and_not_run(
    monkeypatch, latest_turn: str, signals: set[str]
):
    """It also tells a message waiting out the turn's Stop that the chat is
    free, unless a later turn has the chat, whose signal it would replace."""
    order: list[str] = []
    executor = CoPilotExecutor()
    executor._executor = MagicMock()
    lock = MagicMock()
    lock.try_acquire.return_value = executor.executor_id
    lock.release.side_effect = lambda: order.append("lock released")
    monkeypatch.setattr(manager, "ClusterLock", lambda **_: lock)
    client = MagicMock()
    client.exists.side_effect = lambda key: key == get_turn_terminal_key(
        "sess-1", "turn-1"
    )
    client.hget.return_value = latest_turn
    client.set.side_effect = lambda *_, **__: order.append("signalled")
    monkeypatch.setattr(manager.redis, "get_redis", lambda: client)
    channel = MagicMock()
    channel.connection.add_callback_threadsafe.side_effect = lambda ack: ack()
    entry = CoPilotExecutionEntry(
        session_id="sess-1", turn_id="turn-1", user_id="user-1", message="hi"
    )

    executor._handle_run_message(
        channel,
        MagicMock(delivery_tag=7),
        MagicMock(),
        entry.model_dump_json().encode(),
    )

    channel.basic_ack.assert_called_once_with(7)
    channel.basic_nack.assert_not_called()
    executor._executor.submit.assert_not_called()
    assert executor.active_tasks == {} and executor._task_locks == {}
    assert {call.args[1] for call in client.set.call_args_list} == signals
    assert order == ["lock released"] + ["signalled"] * len(signals)


@pytest.mark.parametrize(
    "holder, turn_id, ended, publish_fails, settled",
    [
        ("another-pod", "turn-1", False, False, ["published", "acked"]),
        # Redis is away: the turn waits on the broker all the same.
        (None, "turn-1", False, False, ["published", "acked"]),
        ("another-pod", "turn-1", True, False, ["acked"]),
        ("another-pod", "", False, False, ["acked"]),
        ("another-pod", "turn-1", False, True, ["requeued"]),
    ],
)
def test_an_entry_that_cannot_lock_its_chat_waits_unless_its_turn_ended(
    monkeypatch,
    holder: str | None,
    turn_id: str,
    ended: bool,
    publish_fails: bool,
    settled: list[str],
):
    order: list[str] = []
    executor = CoPilotExecutor()
    executor._executor = MagicMock()
    lock = MagicMock(try_acquire=MagicMock(return_value=holder))
    monkeypatch.setattr(manager, "ClusterLock", lambda **_: lock)
    client = MagicMock(exists=MagicMock(return_value=int(ended)))
    if holder is None:
        client.exists.side_effect = ConnectionError
    monkeypatch.setattr(manager.redis, "get_redis", lambda: client)

    def publish(**_message) -> None:
        if publish_fails:
            raise UnroutableError([])
        order.append("published")

    channel = MagicMock()
    channel.connection.add_callback_threadsafe.side_effect = lambda ack: ack()
    channel.basic_publish.side_effect = publish
    channel.basic_ack.side_effect = lambda _tag: order.append("acked")
    channel.basic_nack.side_effect = lambda _tag, requeue: order.append(
        "requeued" if requeue else "dropped"
    )
    entry = CoPilotExecutionEntry(
        session_id="sess-1", turn_id=turn_id, user_id="user-1", message="hi"
    )

    executor._handle_run_message(
        channel, MagicMock(), BasicProperties(), entry.model_dump_json().encode()
    )

    assert order == settled
    executor._executor.submit.assert_not_called()


def test_the_last_turns_ack_is_sent_when_the_turn_ends_between_two_passes():
    executor = CoPilotExecutor()
    executor._task_locks = {"sess-1": MagicMock()}
    queued: list[str] = []
    sent: list[str] = []

    def process_data_events(time_limit: float) -> None:
        sent.extend(queued)
        queued.clear()
        # The turn's done-callback runs as this pass returns.
        if executor._task_locks:
            queued.append("ack")
            executor._task_locks.clear()

    executor._serve_until_turns_end(MagicMock(process_data_events=process_data_events))

    assert sent == ["ack"]


def test_codex_runtime_pool_shutdown_runs_once():
    executor = object.__new__(CoPilotExecutor)
    executor._active_tasks_lock_obj = threading.Lock()
    executor._codex_runtime_pool_closed = False
    transport = MagicMock()
    transport.close_runtime_pool = AsyncMock()

    with patch(
        "backend.copilot.executor.manager.get_codex_transport",
        return_value=transport,
    ) as mock_get_transport:
        executor._close_codex_runtime_pool("[test]")
        executor._close_codex_runtime_pool("[test]")

    mock_get_transport.assert_called_once_with()
    transport.close_runtime_pool.assert_awaited_once_with()


def test_cleanup_closes_codex_pool_between_consumers_and_workers():
    executor = object.__new__(CoPilotExecutor)
    executor.active_tasks = {}
    executor._task_locks = {}
    executor._stop_consuming = threading.Event()
    executor._run_client = MagicMock()
    executor._run_thread = MagicMock()
    executor._cancel_thread = None
    executor._executor = MagicMock()
    executor._executor._max_workers = 1
    executor._active_tasks_lock_obj = threading.Lock()
    executor._codex_runtime_pool_closed = False
    worker_future = MagicMock()
    lifecycle = []

    def record_worker_cleanup(_cleanup_worker):
        lifecycle.append("worker_cleanup")
        return worker_future

    executor._executor.submit.side_effect = record_worker_cleanup

    with (
        patch.object(
            executor,
            "_stop_message_consumers",
            side_effect=lambda *_args: lifecycle.append("consumer_stop"),
        ),
        patch.object(
            executor,
            "_close_codex_runtime_pool",
            side_effect=lambda _prefix: lifecycle.append("codex_pool_close"),
        ),
    ):
        executor.cleanup()

    assert lifecycle == ["consumer_stop", "codex_pool_close", "worker_cleanup"]


def test_cancel_consumer_consumes_the_queue_it_just_declared():
    """Pins the consumer to the per-pod queue the declare helper returned.

    Re-pinning ``basic_consume`` to a fixed name restores the original defect —
    one shared queue, so the broker hands each cancel to one arbitrary pod —
    and no other test in the suite would notice. The reaper must look for the
    copilot's own retired queue, or that queue outlives the rollout for good.
    """
    executor = CoPilotExecutor()
    channel = MagicMock()
    executor._cancel_client = MagicMock(is_ready=True)
    executor._cancel_client.get_channel.return_value = channel
    channel.start_consuming.side_effect = lambda: executor.stop_consuming.set()

    CoPilotExecutor._consume_cancel.__wrapped__(executor)

    declared = channel.queue_declare.call_args.kwargs["queue"]
    assert declared.startswith(f"{COPILOT_CANCEL_EXCHANGE.name}.instance.")
    assert channel.basic_consume.call_args.kwargs["queue"] == declared
    channel.connection.channel.return_value.queue_declare.assert_called_once_with(
        queue=LEGACY_COPILOT_CANCEL_QUEUE_NAME, passive=True
    )


def test_a_killed_pods_stream_lock_expires_before_its_chat_lock():
    """A turn runs again once the chat lock is gone. With the SDK engine's
    stream lock still there, it would end at once as already active."""
    chat_lock = manager.settings.config.cluster_lock_timeout
    refreshed_every = chat_lock / 10

    assert ChatConfig().stream_lock_ttl < chat_lock - refreshed_every


def test_a_turn_waits_past_a_killed_pods_lock_but_not_past_its_registration():
    chat_lock = manager.settings.config.cluster_lock_timeout

    assert chat_lock < LONGEST_WAIT_SECONDS < ChatConfig().stream_ttl


@pytest.mark.parametrize("still_ours", [True, False])
def test_shutdown_frees_a_stream_lock_only_while_it_holds_the_chat(
    monkeypatch, still_ours: bool
):
    """And the chat's lock whatever happens to the stream lock."""
    executor = CoPilotExecutor()
    executor._run_client = MagicMock()
    lock = MagicMock(refresh=MagicMock(return_value=still_ours))
    executor._task_locks = {"sess-1": lock}
    client = MagicMock(delete=MagicMock(side_effect=ConnectionError))
    monkeypatch.setattr(manager.redis, "get_redis", lambda: client)
    monkeypatch.setattr(executor, "_close_codex_runtime_pool", lambda _prefix: None)

    executor.cleanup()

    freed = [call(f"{STREAM_LOCK_PREFIX}sess-1")] if still_ours else []
    assert client.delete.call_args_list == freed
    lock.release.assert_called_once_with()


def test_run_consumer_asks_the_broker_to_confirm_what_it_publishes():
    """Else a turn left to wait is acked before the broker is known to have it."""
    executor = CoPilotExecutor()
    channel = MagicMock()
    executor._run_client = MagicMock(is_ready=True)
    executor._run_client.get_channel.return_value = channel
    channel.start_consuming.side_effect = lambda: executor.stop_consuming.set()

    CoPilotExecutor._consume_run.__wrapped__(executor)

    called = [name for name, _args, _kwargs in channel.method_calls]
    assert called.index("confirm_delivery") < called.index("start_consuming")


@pytest.mark.parametrize(
    "named_turn, stops",
    [(None, True), ("turn-1", True), ("turn-2", False)],
)
def test_a_cancel_that_names_a_turn_stops_only_that_turn(
    named_turn: str | None, stops: bool
):
    """A scheduler stopping expired background work names its turn, so the
    newer turn a user started in the same chat meanwhile keeps running."""
    executor = CoPilotExecutor()
    cancel_event = threading.Event()
    executor.active_tasks["sess-1"] = (MagicMock(), cancel_event)
    executor._active_turn_ids["sess-1"] = "turn-1"

    executor._handle_cancel_message(
        MagicMock(),
        MagicMock(),
        MagicMock(),
        CancelCoPilotEvent(session_id="sess-1", turn_id=named_turn)
        .model_dump_json()
        .encode(),
    )

    assert cancel_event.is_set() is stops


class _Started(Exception):
    """Ends ``run()`` at the first step after the CLI warm-up is launched."""


def test_executor_start_does_not_wait_for_the_cli_warm_up(monkeypatch, tmp_path):
    """The executor goes on to set up its workers while the warm-up is still
    reading the CLI binary."""
    reading = threading.Event()
    release = threading.Event()

    def stuck_read(_path: str) -> int:
        reading.set()
        release.wait(30)
        return 0

    # Nothing there to run once the read is released.
    missing = str(tmp_path / "claude")
    monkeypatch.setattr(cli_warmup, "_resolve_cli_path", lambda: missing)
    monkeypatch.setattr(cli_warmup, "_read_through", stuck_read)
    monkeypatch.setattr(manager, "start_http_server", lambda *args, **kwargs: None)
    monkeypatch.setattr(manager, "_load_catalog", lambda: None)
    monkeypatch.setattr(manager, "get_blocks", dict)
    monkeypatch.setattr(manager, "freeze_startup_heap", lambda: None)
    started = threading.Event()

    def worker_setup(_size: int) -> None:
        started.set()
        raise _Started

    monkeypatch.setattr(manager, "pool_size_gauge", MagicMock(set=worker_setup))
    executor = object.__new__(CoPilotExecutor)
    executor.executor_id = "executor-1"
    executor.pool_size = 1
    executor._active_tasks_lock_obj = threading.Lock()

    def run() -> None:
        with contextlib.suppress(_Started):
            executor.run()

    starting = threading.Thread(target=run, daemon=True)
    starting.start()
    try:
        # The warm-up is held until ``release``, so a start that waited for
        # it would not reach the workers' setup in time.
        assert started.wait(5)
        assert reading.wait(5)
    finally:
        release.set()
        starting.join(5)
        for thread in threading.enumerate():
            if thread.name == "copilot-cli-warmup":
                thread.join(5)


def _recording(order: list[str], name: str) -> after_turn.Work:
    async def work() -> None:
        order.append(name)

    return work


class _RecordedThreads:
    """Starts real threads, so ``asyncio.run`` never touches the test's loop,
    and joins them."""

    def __init__(self) -> None:
        self.started: list[threading.Thread] = []
        self._thread = threading.Thread

    def __call__(self, *args, **kwargs) -> threading.Thread:
        thread = self._thread(*args, **kwargs)
        self.started.append(thread)
        return thread

    def join(self) -> None:
        for thread in self.started:
            thread.join(timeout=10)
            assert not thread.is_alive()
