"""A reply the user stops is saved the same way wherever the Stop lands.

Runs the executor's turn with the real SDK engine behind it. A Stop during one
of the engine's waits cancels it there. One between two events finds the engine
paused on the event it just gave: the reloaded chat still draws its "Task
stopped" card from the marker. ``billing_e2e/baseline_stop_test.py`` does the
same for the baseline engine.
"""

import asyncio
import contextlib
import json
import threading
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from claude_agent_sdk import AssistantMessage, ResultMessage, TextBlock, ToolUseBlock
from redis.exceptions import RedisError

from backend.copilot import model, stream_registry
from backend.copilot.executor import processor, stopped_reply
from backend.copilot.markers import (
    append_error_marker,
    is_error_marker,
    is_stopped_marker,
)
from backend.copilot.model import ChatMessage, ChatSession
from backend.copilot.response_model import (
    StreamBaseResponse,
    StreamError,
    StreamFinish,
    StreamTextDelta,
    StreamToolInputAvailable,
    StreamToolInputStart,
)
from backend.copilot.sdk import service as sdk_service
from backend.copilot.sdk.turn_cost_incomplete_test import (
    _patched_turn,
    _resumed_cli_session,
)
from backend.data.acting_for import ACTING_FOR_HEADER, acting_for_headers
from backend.data.db_accessors import LiveResourceAccessGuard, LiveResourceAccessRevoked
from backend.util.testing import cancel_left_running

from .processor_test import _make_entry, _make_log

_MODEL = "claude-sonnet-4-6"
# The executor's turns get a stand-in for it below.
_get_chat_session = model.get_chat_session
_PARTIAL = AssistantMessage(content=[TextBlock(text="partial")], model=_MODEL)

pytestmark = pytest.mark.asyncio


@pytest.fixture(autouse=True)
def _a_turn_without_its_services(mocker, monkeypatch, tmp_path) -> None:
    _resumed_cli_session(tmp_path, monkeypatch)
    mocker.patch.object(
        processor,
        "credit_db",
        return_value=MagicMock(has_live_resource_access=AsyncMock(return_value=True)),
    )
    config = MagicMock(test_mode=False, thinking_available=False)
    mocker.patch.object(processor, "ChatConfig", return_value=config)
    mocker.patch.object(processor, "load_test_engine", AsyncMock(return_value=None))
    mocker.patch.object(processor, "resolve_use_sdk", return_value=True)
    mocker.patch.object(processor, "refusal_for", AsyncMock(return_value=None))
    mocker.patch.object(stream_registry, "publish_chunk", AsyncMock())
    mocker.patch.object(stream_registry, "mark_session_completed", AsyncMock())
    # Not through mocker: _ChatStore sets it again with monkeypatch, and two
    # tools undone out of order would leave this one in place for later tests.
    chat = ChatSession.new("user-1", dry_run=False)
    chat.messages = [ChatMessage(role="user", content="hello")]
    monkeypatch.setattr(model, "get_chat_session", AsyncMock(return_value=chat))
    mocker.patch(
        "backend.copilot.background_execution.background_task_db",
        return_value=MagicMock(cancel_background_tasks=AsyncMock(return_value=[])),
    )
    activation = SimpleNamespace(
        user_id="user-1", generation=None, trial_id=None, ready=True
    )
    mocker.patch(
        "backend.copilot.usage_activation.pro_activation_db",
        return_value=MagicMock(
            get_usage_activation_state=AsyncMock(return_value=activation)
        ),
    )


@pytest.mark.parametrize("between_events", [False, True])
async def test_a_stopped_reply_is_saved_with_its_marker(between_events, monkeypatch):
    rows = await _rows_of_a_turn_stopped_at(
        StreamTextDelta, monkeypatch, _PARTIAL, between_events=between_events
    )

    assert rows[-2].content == "partial"
    assert is_stopped_marker(rows[-1])
    assert len([row for row in rows if is_error_marker(row)]) == 1


@pytest.mark.parametrize(
    "event_type, between_events, saved_calls, results",
    [
        (StreamToolInputStart, False, ["call-1", "call-2"], ["call-1", "call-2"]),
        (StreamToolInputStart, True, [], []),
        (StreamToolInputAvailable, True, ["call-1"], []),
    ],
)
async def test_a_stopped_reply_makes_up_no_result_the_engine_did_not_save(
    event_type, between_events, saved_calls, results, monkeypatch
):
    """The first of two calls is announced before it has its row, and again
    once it has. An empty result would read as one the tool gave."""
    calls = [
        ToolUseBlock(id=call_id, name="Read", input={"file_path": call_id})
        for call_id in ("call-1", "call-2")
    ]
    rows = await _rows_of_a_turn_stopped_at(
        event_type,
        monkeypatch,
        AssistantMessage(content=calls, model=_MODEL),
        between_events=between_events,
    )

    called = [call["id"] for row in rows for call in row.tool_calls or []]
    answered = [row.tool_call_id for row in rows if row.role == "tool"]
    assert (called, answered) == (saved_calls, results)
    assert is_stopped_marker(rows[-1])


async def test_the_marker_is_saved_before_the_turn_reads_as_ended(monkeypatch):
    """What waits for the turn, such as a parent chat, reads it right after."""
    steps: list[str] = []
    save_marker = stopped_reply.StoppedReply.save_marker

    async def saved(self) -> None:
        await save_marker(self)
        steps.append("marker")

    monkeypatch.setattr(stopped_reply.StoppedReply, "save_marker", saved)
    completed = stream_registry.mark_session_completed
    assert isinstance(completed, AsyncMock)
    completed.side_effect = lambda *_, **__: steps.append("ended")

    rows = await _rows_of_a_turn_stopped_at(
        StreamTextDelta, monkeypatch, _PARTIAL, between_events=True
    )

    assert steps == ["marker", "ended"]
    assert is_stopped_marker(rows[-1])


async def test_a_finished_reply_is_saved_whole_and_not_as_stopped(monkeypatch):
    """The Stop lands after the reply's last event, before its final save."""
    rows = await _rows_of_a_turn_stopped_at(
        StreamFinish, monkeypatch, _PARTIAL, _result(), between_events=True
    )

    assert rows[-1].content == "partial"


async def test_a_reply_that_ends_on_its_own_error_keeps_only_that_marker(monkeypatch):
    monkeypatch.setattr(sdk_service, "_HEARTBEAT_INTERVAL", 0.01)
    monkeypatch.setattr(sdk_service, "_idle_timeout_threshold", lambda _adapter: 0)
    rows = await _rows_of_a_turn_stopped_at(
        StreamError, monkeypatch, _PARTIAL, between_events=True
    )

    markers = [row for row in rows if is_error_marker(row)]
    assert len(markers) == 1
    assert not is_stopped_marker(markers[0])


async def test_a_reply_whose_user_lost_access_is_not_marked(monkeypatch):
    """The Stop and the loss of access arrive together: nothing more is run or
    saved for the user, and the turn still ends."""
    rows = await _rows_of_a_turn_stopped_at(
        StreamTextDelta,
        monkeypatch,
        _PARTIAL,
        between_events=True,
        loses_access=True,
    )

    assert not any(is_error_marker(row) for row in rows)
    completed = stream_registry.mark_session_completed
    assert isinstance(completed, AsyncMock)
    completed.assert_awaited_once()


@pytest.mark.parametrize("registered", ["the next turn", "no turn"])
async def test_a_reply_the_next_turn_followed_is_left_alone(registered, monkeypatch):
    """Clean-up can outlast the worker's grace, and the next turn then start. With
    no turn registered, nothing says the last rows are still the stopped one's."""
    chat = ChatSession.new("user-1", dry_run=False)
    reply = stopped_reply.StoppedReply(chat, "turn-1")
    chat.messages = _rows(_user("hello"), _user("never mind"), _calling("next"))
    store = _ChatStore(chat, monkeypatch, turn_id="turn-2")
    store.may_save.set()
    if registered == "no turn":
        monkeypatch.setattr(stopped_reply, "get_session", AsyncMock(return_value=None))

    await reply.save_marker()

    assert store.rows == chat.messages


@pytest.mark.parametrize(
    "chat_status, marked", [("idle", True), ("running", False), ("queued", False)]
)
async def test_a_reply_already_reported_as_ended_is_marked_until_the_next_send(
    chat_status, marked, monkeypatch
):
    """A send takes the chat's slot, then saves its message, and only then
    registers its turn: the registry still names the stopped one meanwhile."""
    chat = ChatSession.new("user-1", dry_run=False)
    reply = stopped_reply.StoppedReply(chat, "turn-1")
    chat.messages = _rows(_user("hello"), _user("and Friday"))
    store = _ChatStore(chat, monkeypatch, turn_status="failed", chat_status=chat_status)
    store.may_save.set()

    await reply.save_marker()

    assert is_stopped_marker(store.rows[-1]) is marked


@pytest.mark.parametrize("registry", ["emptied by the rollback", "not reached"])
async def test_a_reply_is_not_marked_below_a_message_whose_send_failed(
    registry, monkeypatch
):
    """The message is saved before its turn is registered and queued. When that
    fails the chat is idle again, and the message is its last row."""
    chat = ChatSession.new("user-1", dry_run=False)
    chat.messages = _rows(_user("hello"), _calling("call-1"))
    reply = stopped_reply.StoppedReply(chat, "turn-1")
    after = chat.model_copy(deep=True)
    after.messages = _rows(*chat.messages, _user("never mind"))
    store = _ChatStore(after, monkeypatch, turn_status="failed", chat_status="idle")
    store.may_save.set()
    if registry == "emptied by the rollback":
        monkeypatch.setattr(stopped_reply, "get_session", AsyncMock(return_value=None))

    await reply.save_marker()

    assert store.rows == after.messages


@pytest.mark.parametrize("read_it", [True, False])
async def test_a_reply_stopped_at_a_follow_up_is_marked_if_it_read_it(
    read_it, monkeypatch
):
    """The turn adds the follow-ups it reads to the list it shares with the
    executor, and their save gives them their sequence there. The saved chat is
    another copy."""
    chat = ChatSession.new("user-1", dry_run=False)
    chat.messages = _rows(_user("hello"))
    reply = stopped_reply.StoppedReply(chat, "turn-1")
    saved = chat.model_copy(deep=True)
    saved.messages = _rows(_user("hello"), _user("and Friday"))
    if read_it:
        engines = chat.model_copy()
        engines.messages.append(saved.messages[-1].model_copy())
    store = _ChatStore(saved, monkeypatch)
    store.may_save.set()

    await reply.save_marker()

    assert is_stopped_marker(store.rows[-1]) is read_it


async def test_the_marker_is_saved_as_the_person_the_reply_acts_for(monkeypatch):
    """In the chat's own organization and team, so it is refused with their
    access. The database manager reads the scope off the call."""
    chat = ChatSession.new(
        "user-1", dry_run=False, organization_id="org-1", team_id="team-1"
    )
    chat.messages = _rows(_user("hello"))
    store = _ChatStore(chat, monkeypatch)
    store.may_save.set()

    await stopped_reply.StoppedReply(chat, "turn-1").save_marker()

    assert is_stopped_marker(store.rows[-1])
    assert store.saved_as == [
        {
            "user_id": "user-1",
            "organization_id": "org-1",
            "team_id": "team-1",
            "access": "execute",
        }
    ]


@pytest.mark.parametrize("fails", ["lock", "registry"])
async def test_nothing_is_saved_without_the_lock_or_the_registry(fails, monkeypatch):
    chat = ChatSession.new("user-1", dry_run=False)
    chat.messages = _rows(_user("hello"), _calling("call-1"))
    store = _ChatStore(chat, monkeypatch, lock_times_out=fails == "lock")
    store.may_save.set()
    if fails == "registry":
        monkeypatch.setattr(
            stopped_reply, "get_session", AsyncMock(side_effect=RedisError("down"))
        )

    await stopped_reply.StoppedReply(chat, "turn-1").save_marker()

    assert not store.saving.is_set()
    assert store.rows == store.cached.messages == chat.messages


async def test_a_marker_that_missed_the_lock_is_tried_again(monkeypatch):
    """The engine's save can hold the lock through the marker step. Once it
    commits, the retry adds the marker the first attempt could not."""
    chat = ChatSession.new("user-1", dry_run=False)
    chat.messages = _rows(_user("hello"), _calling("call-1"))
    store = _ChatStore(chat, monkeypatch, lock_times_out=True)
    store.may_save.set()
    reply = stopped_reply.StoppedReply(chat, "turn-1")

    await reply.save_marker()
    assert not store.saving.is_set()

    store._lock_times_out = False
    await reply.retry_missed_marker()
    assert is_stopped_marker(store.rows[-1])
    assert is_stopped_marker(store.cached.messages[-1])


async def test_a_marker_step_that_saw_the_reply_is_not_tried_again(monkeypatch):
    chat = ChatSession.new("user-1", dry_run=False)
    chat.messages = _rows(_user("hello"), _calling("call-1"))
    store = _ChatStore(chat, monkeypatch)
    store.may_save.set()
    reply = stopped_reply.StoppedReply(chat, "turn-1")
    await reply.save_marker()
    saves = len(store.saved_as)

    await reply.retry_missed_marker()
    assert len(store.saved_as) == saves


async def test_a_marker_one_retry_saved_is_not_owed_after_another_misses(
    monkeypatch,
):
    """The engine's save and the completion each retry a missed marker, and
    the two can overlap. One that misses the lock after the other saved the
    marker must not report it owed again."""
    chat = ChatSession.new("user-1", dry_run=False)
    reply = stopped_reply.StoppedReply(chat, "turn-1")
    waiting = asyncio.Event()
    saved = asyncio.Event()
    calls = 0

    async def extend_saved(_session_id, _extend) -> bool:
        nonlocal calls
        calls += 1
        if calls == 1:
            # The engine's save holds the chat's lock.
            return False
        if calls == 2:
            # This retry waits for the lock until the other has saved.
            waiting.set()
            await saved.wait()
            return False
        saved.set()
        return True

    monkeypatch.setattr(stopped_reply, "extend_saved_session", extend_saved)
    await reply.save_marker()
    assert reply.marker_missed

    missing = asyncio.create_task(reply.retry_missed_marker())
    try:
        await asyncio.wait_for(waiting.wait(), timeout=10)
        await reply.retry_missed_marker()
        await asyncio.wait_for(missing, timeout=10)
    finally:
        await cancel_left_running(missing)

    assert calls == 3
    assert not reply.marker_missed


async def test_a_final_save_still_running_is_waited_for(monkeypatch):
    """The engine's final save outlives a second cancel. The marker step sees
    what it saved, so it adds no second marker and drops nothing."""
    chat = ChatSession.new("user-1", dry_run=False)
    chat.messages = _rows(_user("hello"))
    store = _ChatStore(chat, monkeypatch)
    reply = stopped_reply.StoppedReply(chat, "turn-1")
    final = chat.model_copy(deep=True)
    final.messages.append(ChatMessage(role="assistant", content="partial"))
    append_error_marker(final, stream_registry.CANCELLED_MESSAGE, retryable=False)

    saves = [asyncio.create_task(model.upsert_chat_session(final))]
    try:
        await asyncio.wait_for(store.saving.wait(), timeout=10)
        saves.append(asyncio.create_task(reply.save_marker()))
        await asyncio.wait_for(store.lock_wanted.wait(), timeout=10)
        store.may_save.set()
        await asyncio.wait_for(asyncio.gather(*saves), timeout=10)
    finally:
        await cancel_left_running(*saves)

    for rows in (store.rows, store.cached.messages):
        assert [row.role for row in rows] == ["user", "assistant", "assistant"]
        assert is_stopped_marker(rows[-1])


@pytest.mark.parametrize(
    "saved_before", ["only the cache holds the reply", "an unanswered save kept it"]
)
async def test_a_reply_only_the_cache_holds_is_saved_once_with_its_marker(
    saved_before, monkeypatch
):
    """The engine's final save cached the reply without a sequence: its
    database write failed, or committed with its answer lost. The marker step
    saves the reply once, ends it on one marker, and does so only once."""
    chat = ChatSession.new("user-1", dry_run=False)
    chat.messages = _rows(_user("hello"))
    reply = stopped_reply.StoppedReply(chat, "turn-1")
    store = _ChatStore(chat, monkeypatch)
    store.may_save.set()
    store.cached.messages.append(ChatMessage(role="assistant", content="partial"))
    if saved_before == "an unanswered save kept it":
        store.rows = _rows(
            _user("hello"), ChatMessage(role="assistant", content="partial")
        )

    await reply.save_marker()
    await stopped_reply.StoppedReply(chat, "turn-1").save_marker()

    cached = await model.get_chat_session(chat.session_id)
    assert cached is not None
    for rows in (store.rows, store.cached.messages, cached.messages):
        assert [row.content for row in rows[:-1]] == ["hello", "partial"]
        assert is_stopped_marker(rows[-1])
        assert [row.sequence for row in rows] == [0, 1, 2]


async def test_a_reply_only_the_cache_holds_is_left_to_a_newer_turn(monkeypatch):
    chat = ChatSession.new("user-1", dry_run=False)
    chat.messages = _rows(_user("hello"))
    store = _ChatStore(chat, monkeypatch, turn_id="turn-2")
    store.may_save.set()
    store.cached.messages.append(ChatMessage(role="assistant", content="next"))
    cached = store.cached.model_copy(deep=True)

    await stopped_reply.StoppedReply(chat, "turn-1").save_marker()

    assert store.rows == chat.messages
    assert store.cached == cached


async def _rows_of_a_turn_stopped_at(
    event_type: type[StreamBaseResponse],
    monkeypatch: pytest.MonkeyPatch,
    *messages: AssistantMessage | ResultMessage,
    between_events: bool,
    loses_access: bool = False,
) -> list[ChatMessage]:
    """The chat's saved rows once a Stop ended the turn after an *event_type*:
    before the guard asks for the next event, or while the engine waits."""
    reached = asyncio.Event()
    waits = asyncio.Event()
    steps = _watch_the_guard(event_type, monkeypatch, reached, holds=between_events)
    saved = [ChatSession.new("user-1", dry_run=False)]

    async def save(session: ChatSession, **_: object) -> ChatSession:
        # The database manager refuses a write by its scope, for a lost access.
        if loses_access and reached.is_set() and acting_for_headers():
            raise LiveResourceAccessRevoked("access is gone")
        saved.append(session.model_copy(deep=True))
        return session

    async def extend_saved(
        _session_id: str, extend: Callable[[ChatSession], Awaitable[None]]
    ) -> None:
        chat = saved[-1].model_copy(deep=True)
        await extend(chat)
        await save(chat)

    monkeypatch.setattr(stopped_reply, "extend_saved_session", extend_saved)
    entry = _make_entry()
    registered = MagicMock(turn_id=entry.turn_id, status="running")
    monkeypatch.setattr(
        stopped_reply, "get_session", AsyncMock(return_value=registered)
    )
    with (
        _patched_turn(_MODEL, _a_reply_of(messages, waits)) as (_, run_turn),
        patch.object(sdk_service, "upsert_chat_session", save),
        patch.object(sdk_service, "stream_chat_completion_sdk", lambda **_: run_turn()),
    ):
        cancel = threading.Event()
        turn = asyncio.create_task(
            processor.CoPilotProcessor()._execute_async(
                entry, cancel, MagicMock(), _make_log()
            )
        )
        try:
            await asyncio.wait_for(reached.wait(), timeout=10)
            if not between_events:
                await asyncio.wait_for(waits.wait(), timeout=10)
            steps_before_the_stop = len(steps)
            cancel.set()
            turn.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.wait_for(turn, timeout=10)
        finally:
            await cancel_left_running(turn)
    assert len(steps) == steps_before_the_stop
    return saved[-1].messages


def _watch_the_guard(
    event_type: type[StreamBaseResponse],
    monkeypatch: pytest.MonkeyPatch,
    reached: asyncio.Event,
    *,
    holds: bool,
) -> list[object]:
    """Lists the engine's steps, and sets *reached* once one gave an
    *event_type*. With *holds* the guard then stays where a busy runner can
    leave it: past that event, with the step for the next not started."""
    run_step = LiveResourceAccessGuard.run_step
    steps: list[object] = []

    async def watched_step(self, action, *, context=None):
        if steps and isinstance(steps[-1], event_type):
            reached.set()
            if holds:
                await asyncio.Event().wait()
        event = await run_step(self, action, context=context)
        steps.append(event)
        return event

    monkeypatch.setattr(LiveResourceAccessGuard, "run_step", watched_step)
    return steps


def _a_reply_of(
    messages: tuple[AssistantMessage | ResultMessage, ...], waits: asyncio.Event
) -> Callable[..., AsyncMock]:
    """A model connection that gives *messages*, then nothing more: it sets
    *waits* when the engine waits for the next one."""

    async def receive() -> AsyncIterator[AssistantMessage | ResultMessage]:
        for message in messages:
            yield message
        waits.set()
        await asyncio.Event().wait()

    client = MagicMock()
    client.query = AsyncMock()
    client.receive_response = receive
    context = AsyncMock()
    context.__aenter__.return_value = client
    context.__aexit__.return_value = None
    return lambda *_, **__: context


def _result() -> ResultMessage:
    return ResultMessage(
        subtype="success",
        duration_ms=1,
        duration_api_ms=1,
        is_error=False,
        num_turns=1,
        session_id="cli-session",
    )


class _ChatStore:
    """The chat's rows and its cached copy, with the real lock's exclusion, or
    its answer to a writer that waited too long. A save waits until *may_save*
    is set."""

    def __init__(
        self,
        chat: ChatSession,
        monkeypatch: pytest.MonkeyPatch,
        *,
        lock_times_out: bool = False,
        turn_id: str = "turn-1",
        turn_status: str = "running",
        chat_status: str = "running",
    ) -> None:
        self.rows = [row.model_copy() for row in chat.messages]
        self.cached = chat.model_copy(deep=True)
        self._lock_times_out = lock_times_out
        self.saving = asyncio.Event()
        self.may_save = asyncio.Event()
        # Set by a writer that finds the lock taken, before it waits.
        self.lock_wanted = asyncio.Event()
        # Whose access each save names.
        self.saved_as: list[dict] = []
        self._lock = asyncio.Lock()
        database = MagicMock(
            get_next_sequence=self._next_sequence,
            add_chat_messages_batch=self._add_rows,
            get_chat_session_status=AsyncMock(return_value=chat_status),
        )
        for module in (model, stopped_reply):
            monkeypatch.setattr(module, "chat_db", lambda: database)
        monkeypatch.setattr(model, "get_chat_session", _get_chat_session)
        monkeypatch.setattr(model, "_get_session_lock", self._locked)
        monkeypatch.setattr(model, "_get_session_from_cache", self._read_cache)
        monkeypatch.setattr(model, "_get_session_from_db", self._read_saved)
        monkeypatch.setattr(model, "cache_chat_session", self._cache)
        monkeypatch.setattr(
            stopped_reply,
            "get_session",
            AsyncMock(return_value=MagicMock(turn_id=turn_id, status=turn_status)),
        )

    @asynccontextmanager
    async def _locked(self, _session_id: str) -> AsyncIterator[bool]:
        if self._lock_times_out:
            yield False
            return
        if self._lock.locked():
            self.lock_wanted.set()
        async with self._lock:
            yield True

    async def _next_sequence(self, _session_id: str) -> int:
        return len(self.rows)

    async def _add_rows(
        self, *, messages: list[dict], start_sequence: int, **_: object
    ) -> int:
        self.saving.set()
        scope = acting_for_headers().get(ACTING_FOR_HEADER)
        self.saved_as.append(json.loads(scope) if scope else {})
        await self.may_save.wait()
        self.rows.extend(
            ChatMessage.model_validate({**row, "sequence": start_sequence + offset})
            for offset, row in enumerate(messages)
        )
        return start_sequence

    async def _read_cache(self, _session_id: str) -> ChatSession:
        return self.cached.model_copy(deep=True)

    async def _read_saved(self, _session_id: str) -> ChatSession:
        saved = self.cached.model_copy(deep=True)
        saved.messages = [row.model_copy() for row in self.rows]
        return saved

    async def _cache(self, chat: ChatSession) -> None:
        self.cached = chat.model_copy(deep=True)


def _rows(*messages: ChatMessage) -> list[ChatMessage]:
    return [
        row.model_copy(update={"sequence": sequence})
        for sequence, row in enumerate(messages)
    ]


def _user(content: str) -> ChatMessage:
    return ChatMessage(role="user", content=content)


def _calling(*call_ids: str) -> ChatMessage:
    return ChatMessage(
        role="assistant",
        content="",
        tool_calls=[
            {"id": call_id, "type": "function", "function": {"name": "Read"}}
            for call_id in call_ids
        ],
    )
