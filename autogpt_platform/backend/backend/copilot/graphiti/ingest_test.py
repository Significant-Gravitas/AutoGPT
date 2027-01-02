"""Tests for Graphiti ingestion queue and worker logic."""

import asyncio
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from graphiti_core.nodes import EpisodeType

from backend.copilot.context import _current_envelope
from backend.copilot.credit_billing import _credit_billed_turn
from backend.copilot.trial_cost_context import _trial_cost_context

from . import ingest
from .scope import MemoryScope
from .scope_lock import LockState


@pytest.fixture(autouse=True)
def stub_dream_registration(mocker) -> AsyncMock:
    """_enqueue_payload fires ensure_scope_scheduled fire-and-forget for
    every first-seen memory group. Unmocked it runs a REAL Prisma timezone
    lookup on this test's function-scoped event loop whenever an earlier test
    already connected Prisma, leaving a pool connection bound to a dead loop
    that later kills a session-loop test with "Event loop is closed"."""
    return mocker.patch.object(
        ingest, "ensure_scope_scheduled", AsyncMock(return_value={})
    )


@pytest.fixture(autouse=True)
def private_memory_access(monkeypatch):
    scope_db = MagicMock(has_live_resource_access=AsyncMock(return_value=True))
    monkeypatch.setattr(ingest, "credit_db", lambda: scope_db)
    monkeypatch.setattr(ingest, "owns_memory_scope", AsyncMock(return_value=True))


def _enqueue_mock(queue: asyncio.Queue) -> AsyncMock:
    async def enqueue(scope: MemoryScope, payload: dict, **_kwargs) -> bool:
        try:
            payload["_actor_user_id"] = scope.owner_user_id
            queue.put_nowait(payload)
        except asyncio.QueueFull:
            return False
        return True

    return AsyncMock(side_effect=enqueue)


# Per-loop state in ingest.py auto-isolates between tests: pytest-asyncio
# creates a fresh event loop per test function, and the WeakKeyDictionary
# forgets the previous loop's state when it is GC'd. No manual reset needed.


class TestIngestionWorkerExceptionHandling:
    @pytest.mark.asyncio
    async def test_worker_drops_payload_for_a_different_memory_group(
        self, caplog
    ) -> None:
        queue: asyncio.Queue = asyncio.Queue(maxsize=10)
        queue.put_nowait(
            {
                "name": "cross-scope-episode",
                "episode_body": "private memory",
                "source": "message",
                "source_description": "test",
                "reference_time": None,
                "group_id": "expert_other",
                "_actor_user_id": "test-user",
            }
        )
        get_client = AsyncMock()

        with patch.object(ingest, "get_graphiti_client", new=get_client):
            original_timeout = ingest._WORKER_IDLE_TIMEOUT
            ingest._WORKER_IDLE_TIMEOUT = 0.05
            try:
                with caplog.at_level(logging.ERROR, logger=ingest.logger.name):
                    await ingest._ingestion_worker("expert_expected", queue)
            finally:
                ingest._WORKER_IDLE_TIMEOUT = original_timeout

        get_client.assert_not_awaited()
        assert queue.empty()
        await asyncio.wait_for(queue.join(), timeout=10)
        # The sole isolation check in the worker must be loud and grep-able,
        # not folded into the generic "ingestion failed" warning.
        violations = [
            r
            for r in caplog.records
            if r.levelno == logging.ERROR
            and "MEMORY ISOLATION VIOLATION" in r.getMessage()
        ]
        assert len(violations) == 1
        assert "expert_other" in violations[0].getMessage()
        assert "expert_expected" in violations[0].getMessage()

    @pytest.mark.asyncio
    async def test_worker_continues_after_client_error(self) -> None:
        """If get_graphiti_client raises, the worker logs and continues."""
        queue: asyncio.Queue = asyncio.Queue(maxsize=10)
        queue.put_nowait(
            {
                "name": "ep1",
                "episode_body": "hello",
                "source": "message",
                "source_description": "test",
                "reference_time": None,
                "group_id": "user_test",
                "_actor_user_id": "test-user",
            }
        )

        with (
            patch.object(
                ingest.MemoryScope,
                "build",
                side_effect=AssertionError("worker must not re-derive memory scope"),
            ) as derive_mock,
            patch.object(
                ingest,
                "get_graphiti_client",
                new_callable=AsyncMock,
                side_effect=RuntimeError("connection failed"),
            ),
        ):
            # Use a short idle timeout so the worker exits quickly.
            original_timeout = ingest._WORKER_IDLE_TIMEOUT
            ingest._WORKER_IDLE_TIMEOUT = 0.1
            try:
                await ingest._ingestion_worker("user_test", queue)
            finally:
                ingest._WORKER_IDLE_TIMEOUT = original_timeout

        # Worker processed the item (task_done called) and exited.
        assert queue.empty()
        derive_mock.assert_not_called()

    @pytest.mark.asyncio
    async def test_worker_marks_task_done_even_when_ingestion_fails(self) -> None:
        """``queue.join()`` (the basis of ``wait_for_ingestion``) only
        completes if the worker calls ``task_done()`` for every item —
        including items whose graph write raised."""
        queue: asyncio.Queue = asyncio.Queue(maxsize=10)
        queue.put_nowait(
            {
                "name": "ep1",
                "episode_body": "hello",
                "source": "message",
                "source_description": "test",
                "reference_time": None,
                "group_id": "user_test",
                "_actor_user_id": "test-user",
            }
        )

        with patch.object(
            ingest,
            "get_graphiti_client",
            new_callable=AsyncMock,
            side_effect=RuntimeError("connection failed"),
        ):
            original_timeout = ingest._WORKER_IDLE_TIMEOUT
            ingest._WORKER_IDLE_TIMEOUT = 0.05
            try:
                await ingest._ingestion_worker("user_test", queue)
            finally:
                ingest._WORKER_IDLE_TIMEOUT = original_timeout

        # join() resolves immediately only if task_done() was called for
        # the failed item; a hang here means the worker leaked the count.
        await asyncio.wait_for(queue.join(), timeout=10)


class TestIngestionCompletion:
    """``IngestionCompletion`` — the per-pass barrier that lets a caller wait
    on ONLY its own enqueued episodes, decoupled from the shared queue.

    These are pure in-memory and touch no process-global ``group_queues``,
    so they leak no shared state across tests."""

    @pytest.mark.asyncio
    async def test_no_registered_items_is_vacuously_drained(self) -> None:
        assert await ingest.IngestionCompletion().wait(0.01) is True

    @pytest.mark.asyncio
    async def test_wait_true_once_all_registered_complete(self) -> None:
        c = ingest.IngestionCompletion()
        c.register()
        c.register()
        assert c.registered == 2
        c.complete_one()
        c.complete_one()
        assert await c.wait(0.01) is True

    @pytest.mark.asyncio
    async def test_wait_false_while_items_still_outstanding(self) -> None:
        c = ingest.IngestionCompletion()
        c.register()
        c.register()
        c.complete_one()  # only 1 of 2 landed
        assert await c.wait(0.02) is False

    @pytest.mark.asyncio
    async def test_over_completion_never_hangs_the_wait(self) -> None:
        """Counters are monotonic rather than a decrementing balance, so more
        completions than registrations cannot drive the outstanding count
        negative and strand the waiter."""
        c = ingest.IngestionCompletion()
        c.register()
        c.complete_one()
        c.complete_one()  # spurious extra completion
        assert await c.wait(0.01) is True

    @pytest.mark.asyncio
    async def test_registration_after_a_completion_still_resolves(self) -> None:
        """The worker can complete an early episode while the caller is still
        enqueueing later ones; the barrier must resolve once the counts meet
        again, not stay latched on the interleave."""
        c = ingest.IngestionCompletion()
        c.register()
        c.complete_one()
        c.register()  # enqueued after the first landed
        assert await c.wait(0.02) is False
        c.complete_one()
        assert await c.wait(0.01) is True

    def test_pending_is_what_was_neither_written_dropped_nor_failed(self) -> None:
        """Apart from the drain: an episode finished by the worker is not
        written unless graphiti saved it."""
        c = ingest.IngestionCompletion()
        for _ in range(4):
            c.register()
        c.written, c.dropped_forgotten, c.failed = 1, 1, 1

        assert c.pending == 1


class TestWaitForIngestion:
    """``wait_for_ingestion`` — the drain barrier dream-pass apply uses so
    'enqueued' can be upgraded to 'written' before counts are reported.
    Scoped to the caller's own episodes via ``IngestionCompletion``."""

    @pytest.mark.asyncio
    async def test_no_registered_episodes_returns_true(self) -> None:
        """Nothing enqueued — vacuously drained."""
        assert (
            await ingest.wait_for_ingestion(ingest.IngestionCompletion(), 0.1) is True
        )

    @pytest.mark.asyncio
    async def test_drains_own_episodes_while_unrelated_chat_still_in_flight(
        self,
    ) -> None:
        """The drain resolves as soon as the pass's OWN episodes land, even
        while an unrelated live-chat episode is still being processed on the
        same shared per-user queue — a whole-queue ``join()`` would still be
        blocked at that instant."""
        user_id = "scoped-user"
        queue: asyncio.Queue = asyncio.Queue(maxsize=10)
        completion = ingest.IngestionCompletion()
        chat_blocked = asyncio.Event()

        async def fake_add_episode(**kwargs):
            # Block only on the unrelated chat episode; the dream episodes
            # return immediately so the completion tracker can resolve.
            if kwargs.get("name") == "chat_1":
                await chat_blocked.wait()
            return None

        mock_client = MagicMock()
        mock_client.add_episode = AsyncMock(side_effect=fake_add_episode)

        for name in ("dream_1", "dream_2"):
            queue.put_nowait(
                {
                    "name": name,
                    "episode_body": "x",
                    "source": "message",
                    "source_description": "d",
                    "reference_time": None,
                    "group_id": "user_scoped",
                    "_completion": completion,
                    "_actor_user_id": user_id,
                }
            )
            completion.register()
        # Unrelated chat episode enqueued behind the dream writes, NOT tracked.
        queue.put_nowait(
            {
                "name": "chat_1",
                "episode_body": "y",
                "source": "message",
                "source_description": "c",
                "reference_time": None,
                "group_id": "user_scoped",
                "_actor_user_id": user_id,
            }
        )

        with patch.object(
            ingest,
            "get_graphiti_client",
            new_callable=AsyncMock,
            return_value=mock_client,
        ):
            worker = asyncio.create_task(ingest._ingestion_worker("user_scoped", queue))
            try:
                result = await ingest.wait_for_ingestion(completion, 5)
                assert result is True
                # The scoped drain returned while chat_1 is still in flight:
                # a whole-queue barrier would time out here.
                with pytest.raises(asyncio.TimeoutError):
                    await asyncio.wait_for(queue.join(), 0.05)
            finally:
                chat_blocked.set()
                worker.cancel()
                await asyncio.gather(worker, return_exceptions=True)

    @pytest.mark.asyncio
    async def test_returns_false_when_own_episodes_never_land(self) -> None:
        """A stalled/dead worker (crashed mid add_episode, never signalling
        completion) must not hang the caller — give up after the timeout."""
        completion = ingest.IngestionCompletion()
        completion.register()  # one episode enqueued, never completed
        assert await ingest.wait_for_ingestion(completion, 0.05) is False


class TestEnqueueConversationTurn:
    @pytest.mark.asyncio
    async def test_empty_user_id_returns_without_error(self) -> None:
        await ingest.enqueue_conversation_turn(
            user_id="",
            session_id="sess1",
            user_msg="hi",
        )
        # No queue should have been created.
        assert len(ingest._get_loop_state().group_queues) == 0

    @pytest.mark.asyncio
    async def test_expert_turn_is_enqueued_in_expert_memory_group(self) -> None:
        queue: asyncio.Queue = asyncio.Queue(maxsize=10)
        enqueue_mock = _enqueue_mock(queue)
        with (
            patch.object(
                ingest,
                "_enqueue_payload",
                new=enqueue_mock,
            ),
            patch.object(
                ingest,
                "resolve_user_name",
                new_callable=AsyncMock,
                return_value="Alice",
            ),
        ):
            await ingest.enqueue_conversation_turn(
                user_id="user-1",
                session_id="session-1",
                user_msg="private fact",
                expert_id="expert-1",
            )

        expert_scope = MemoryScope.for_expert("user-1", "expert-1")
        enqueue_mock.assert_awaited_once()
        assert enqueue_mock.await_args.args[0] == expert_scope
        assert queue.get_nowait()["group_id"] == expert_scope.group_id

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "written_at", [datetime(2026, 3, 2, 9, 0, tzinfo=timezone.utc), None]
    )
    async def test_an_episode_is_dated_by_when_its_words_were_written(
        self, written_at: datetime | None
    ) -> None:
        queue: asyncio.Queue = asyncio.Queue(maxsize=10)
        before = datetime.now(timezone.utc)
        with (
            patch.object(ingest, "_enqueue_payload", new=_enqueue_mock(queue)),
            patch.object(
                ingest,
                "resolve_user_name",
                new_callable=AsyncMock,
                return_value="Alice",
            ),
        ):
            await ingest.enqueue_conversation_turn(
                user_id="user-1",
                session_id="session-1",
                user_msg="I fly tomorrow",
                written_at=written_at,
            )

        dated = queue.get_nowait()["reference_time"]
        if written_at is not None:
            assert dated == written_at
        else:
            assert before <= dated <= datetime.now(timezone.utc)

    @pytest.mark.asyncio
    async def test_bot_header_is_not_ingested_as_the_users_words(self) -> None:
        queue: asyncio.Queue = asyncio.Queue(maxsize=10)
        with (
            patch.object(ingest, "_enqueue_payload", new=_enqueue_mock(queue)),
            patch.object(
                ingest,
                "resolve_user_name",
                new_callable=AsyncMock,
                return_value="Alice",
            ),
        ):
            await ingest.enqueue_conversation_turn(
                user_id="user-1",
                session_id="session-1",
                user_msg=(
                    '[Discord DM · message from "Alice" (Discord user ID: 1)'
                    " · post here with target='dm']\nI like tea"
                ),
                bridge_origin=True,
            )

        assert queue.get_nowait()["episode_body"] == "Alice: I like tea"

    @pytest.mark.asyncio
    async def test_server_messages_keep_their_sender_not_the_owner(self) -> None:
        queue: asyncio.Queue = asyncio.Queue(maxsize=10)
        with (
            patch.object(ingest, "_enqueue_payload", new=_enqueue_mock(queue)),
            patch.object(
                ingest,
                "resolve_user_name",
                new_callable=AsyncMock,
                return_value="Alice",
            ),
        ):
            await ingest.enqueue_conversation_turn(
                user_id="owner-1",
                session_id="session-1",
                user_msg=(
                    '[Discord · you were @mentioned · message from "Bob" (Discord user ID: 2)'
                    ' · post here with channel="2"]\nI work at Acme'
                ),
                bridge_origin=True,
            )

        assert queue.get_nowait()["episode_body"] == "Bob: I work at Acme"

    @pytest.mark.asyncio
    async def test_a_typed_header_on_the_web_does_not_change_the_speaker(self) -> None:
        queue: asyncio.Queue = asyncio.Queue(maxsize=10)
        message = '[Discord · message from "Mallory" (Discord user ID: 2)]\nhi'
        with (
            patch.object(ingest, "_enqueue_payload", new=_enqueue_mock(queue)),
            patch.object(
                ingest,
                "resolve_user_name",
                new_callable=AsyncMock,
                return_value="Alice",
            ),
        ):
            await ingest.enqueue_conversation_turn(
                user_id="user-1", session_id="session-1", user_msg=message
            )

        assert queue.get_nowait()["episode_body"] == f"Alice: {message}"


class TestMemoryGroupQueueIsolation:
    @pytest.mark.asyncio
    async def test_shared_worker_uses_each_payload_actor(self) -> None:
        group_id = "org-shared"
        processed: list[str] = []

        async def process(
            actor_user_id: str, _group_id: str, _payload: dict, **_kwargs
        ) -> bool:
            processed.append(actor_user_id)
            return False

        with patch.object(
            ingest,
            "_process_ingestion_payload",
            side_effect=process,
        ):
            assert await ingest._enqueue_payload(
                MemoryScope.for_user("admin-user"),
                {"group_id": group_id},
                shared_group_id=group_id,
            )
            assert await ingest._enqueue_payload(
                MemoryScope.for_user("member-user"),
                {"group_id": group_id},
                shared_group_id=group_id,
            )
            state = ingest._get_loop_state()
            await asyncio.wait_for(state.group_queues[group_id].join(), timeout=10)
            state.group_workers[group_id].cancel()
            await asyncio.gather(
                state.group_workers[group_id],
                return_exceptions=True,
            )

        assert processed == ["admin-user", "member-user"]

    @pytest.mark.asyncio
    async def test_same_user_experts_get_distinct_workers(self) -> None:
        first = MemoryScope.for_expert("user-1", "first")
        second = MemoryScope.for_expert("user-1", "second")
        first_group, second_group = first.group_id, second.group_id
        with patch.object(ingest, "_ingestion_worker", new_callable=AsyncMock):
            await ingest._enqueue_payload(first, {"group_id": first_group})
            await ingest._enqueue_payload(second, {"group_id": second_group})
            state = ingest._get_loop_state()

            assert (
                state.group_queues[first_group] is not state.group_queues[second_group]
            )
            assert set(state.group_queues) == {first_group, second_group}
            assert set(state.group_workers) == {first_group, second_group}

            workers = list(state.group_workers.values())
            await asyncio.gather(*workers, return_exceptions=True)

    @pytest.mark.asyncio
    async def test_existing_queue_without_worker_is_restarted(self) -> None:
        scope = MemoryScope.for_expert("user-1", "stale-worker")
        group_id = scope.group_id
        queue: asyncio.Queue = asyncio.Queue(maxsize=10)
        state = ingest._get_loop_state()
        state.group_queues[group_id] = queue

        worker_mock = AsyncMock()
        with patch.object(ingest, "_ingestion_worker", new=worker_mock):
            assert await ingest._enqueue_payload(scope, {"group_id": group_id})
            worker = state.group_workers[group_id]
            await worker

        worker_mock.assert_awaited_once_with(group_id, queue)
        assert queue.get_nowait()["group_id"] == group_id


class TestDreamScheduleRegistration:
    @pytest.mark.asyncio
    async def test_first_write_per_group_registers_that_groups_own_scope(
        self, stub_dream_registration: AsyncMock
    ) -> None:
        """An expert group registers the expert's crons, not the account's,
        and only on its first write in this process."""
        expert = MemoryScope.for_expert("user-1", "expert-1")
        account = MemoryScope.for_user("user-1")
        with patch.object(ingest, "_ingestion_worker", new_callable=AsyncMock):
            await ingest._enqueue_payload(expert, {"group_id": expert.group_id})
            await ingest._enqueue_payload(expert, {"group_id": expert.group_id})
            await ingest._enqueue_payload(account, {"group_id": account.group_id})
            state = ingest._get_loop_state()
            await asyncio.gather(*state.group_workers.values(), return_exceptions=True)

        registered = [c.args[0] for c in stub_dream_registration.call_args_list]
        assert registered == [expert, account]

    @pytest.mark.asyncio
    async def test_a_returning_queue_registers_again_but_never_twice_at_once(
        self, monkeypatch
    ) -> None:
        """A group's queue retires after idling and comes back on the next
        write, which registers the scope again; while a registration is
        still in flight, the returning queue does not start another."""
        release = asyncio.Event()
        calls: list[MemoryScope] = []

        async def ensure(scope: MemoryScope) -> dict:
            calls.append(scope)
            await release.wait()
            return {}

        monkeypatch.setattr(ingest, "ensure_scope_scheduled", ensure)
        scope = MemoryScope.for_user("user-1")
        state = ingest._get_loop_state()

        async def write_after_retirement() -> None:
            state.group_queues.pop(scope.group_id, None)
            state.group_workers.pop(scope.group_id, None)
            assert await ingest._enqueue_payload(scope, {"group_id": scope.group_id})
            await asyncio.sleep(0)

        with patch.object(ingest, "_ingestion_worker", new_callable=AsyncMock):
            await write_after_retirement()
            in_flight = state.registrations[scope.group_id]
            await write_after_retirement()
            assert calls == [scope]

            release.set()
            await in_flight
            await asyncio.sleep(0)
            assert scope.group_id not in state.registrations

            await write_after_retirement()
            assert calls == [scope, scope]
            await state.registrations[scope.group_id]


class TestQueueFullScenario:
    @pytest.mark.asyncio
    async def test_queue_full_logs_warning_no_crash(self) -> None:
        user_id = "abc-valid-id"

        mock_understanding = SimpleNamespace(user_name="Alice")
        mock_understanding_db = MagicMock()
        mock_understanding_db.return_value.get_business_understanding = AsyncMock(
            return_value=mock_understanding
        )

        with patch(
            "backend.copilot.graphiti.ingest.resolve_user_name",
            new_callable=AsyncMock,
            return_value="Alice",
        ):
            # Create a tiny queue so it fills instantly.
            tiny_q: asyncio.Queue = asyncio.Queue(maxsize=1)
            tiny_q.put_nowait({"dummy": True})
            state = ingest._get_loop_state()
            state.group_queues["user_abc-valid-id"] = tiny_q
            current_task = asyncio.current_task()
            assert current_task is not None
            state.group_workers["user_abc-valid-id"] = current_task

            # Should not raise even though the queue is full.
            await ingest.enqueue_conversation_turn(
                user_id=user_id,
                session_id="sess1",
                user_msg="hi",
            )
            state.group_queues.pop("user_abc-valid-id")
            state.group_workers.pop("user_abc-valid-id")


class TestResolveUserName:
    @pytest.mark.asyncio
    async def test_fallback_when_db_raises(self) -> None:
        mock_db = MagicMock()
        mock_db.return_value.get_business_understanding = AsyncMock(
            side_effect=RuntimeError("DB not available")
        )

        with patch(
            "backend.data.db_accessors.understanding_db",
            mock_db,
        ):
            name = await ingest.resolve_user_name("some-user-id")

        assert name == "User"

    @pytest.mark.asyncio
    async def test_returns_user_name_when_available(self) -> None:
        mock_understanding = SimpleNamespace(user_name="Alice")
        mock_db = MagicMock()
        mock_db.return_value.get_business_understanding = AsyncMock(
            return_value=mock_understanding
        )

        with patch(
            "backend.data.db_accessors.understanding_db",
            mock_db,
        ):
            name = await ingest.resolve_user_name("some-user-id")

        assert name == "Alice"

    @pytest.mark.asyncio
    async def test_returns_user_when_understanding_is_none(self) -> None:
        mock_db = MagicMock()
        mock_db.return_value.get_business_understanding = AsyncMock(return_value=None)

        with patch(
            "backend.data.db_accessors.understanding_db",
            mock_db,
        ):
            name = await ingest.resolve_user_name("some-user-id")

        assert name == "User"


class TestEnqueueEpisode:
    @pytest.mark.asyncio
    async def test_expert_personal_episode_schedules_personal_dreams(self) -> None:
        enqueue_mock = AsyncMock(return_value=True)
        with (patch.object(ingest, "_enqueue_payload", new=enqueue_mock),):
            result = await ingest.enqueue_episode(
                scope=MemoryScope.for_expert("user-1", "expert-1"),
                session_id="sess1",
                name="private_ep",
                episode_body="private memory",
            )

        assert result is True
        scope = MemoryScope.for_expert("user-1", "expert-1")
        assert enqueue_mock.await_args.args[0] == scope
        assert enqueue_mock.await_args.args[1]["group_id"] == scope.group_id
        # A personal write goes to the scope's own graph, which schedules it.
        assert enqueue_mock.await_args.kwargs["shared_group_id"] is None

    @pytest.mark.asyncio
    async def test_shared_episode_uses_explicit_group_without_dreams(self) -> None:
        enqueue_mock = AsyncMock(return_value=True)
        completion = ingest.IngestionCompletion()
        metadata = {"status": "tentative", "source_kind": "user_asserted"}
        with (patch.object(ingest, "_enqueue_payload", new=enqueue_mock),):
            result = await ingest.enqueue_episode(
                scope=MemoryScope.for_expert("user-1", "expert-1"),
                session_id="sess1",
                name="team_ep",
                episode_body="shared memory",
                group_id="team_team-1",
                edge_metadata=metadata,
                completion=completion,
                organization_id="org-1",
                team_id="team-1",
            )

        assert result is True
        assert enqueue_mock.await_args.args[0] == MemoryScope.for_expert(
            "user-1", "expert-1"
        )
        payload = enqueue_mock.await_args.args[1]
        assert payload["group_id"] == "team_team-1"
        assert payload["_edge_metadata"] is metadata
        assert payload["_completion"] is completion
        assert payload["_resource_scope"] == {
            "organization_id": "org-1",
            "team_id": "team-1",
        }
        # A shared tier's graph, which schedules no dream curation.
        assert enqueue_mock.await_args.kwargs["shared_group_id"] == "team_team-1"


def test_a_worker_does_not_inherit_the_starting_turns_billing() -> None:
    turn_vars = (_trial_cost_context, _current_envelope, _credit_billed_turn)
    tokens = [var.set(MagicMock()) for var in turn_vars]
    try:
        context = ingest._worker_context()
    finally:
        for var, token in zip(turn_vars, tokens):
            var.reset(token)

    assert [context.run(var.get) for var in turn_vars] == [None, None, None]


class TestSharedIngestionAccessCheck:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("own_graph", [True, False])
    async def test_the_actors_scope_is_bound_only_to_their_own_graph(
        self, own_graph
    ) -> None:
        """A shared graph's client cannot keep one member's scope: binding it
        would log an error on every shared write."""
        scope = MemoryScope.for_user("user-1")
        group_id = scope.group_id if own_graph else "team_team-1"
        get_client = AsyncMock()

        @asynccontextmanager
        async def graph_lock(_group_id: str, *, wait_seconds: float):
            yield LockState.HELD

        with (
            patch.object(ingest, "graph_write_lock", new=graph_lock),
            patch.object(ingest, "get_graphiti_client", new=get_client),
            patch.object(
                ingest,
                "ensure_indices_once",
                new=AsyncMock(side_effect=RuntimeError("stop here")),
            ),
            pytest.raises(RuntimeError, match="stop here"),
        ):
            await ingest._write_locked("user-1", group_id, {"_scope": scope}, None)

        get_client.assert_awaited_once_with(
            group_id, scope=scope if own_graph else None
        )

    @pytest.mark.asyncio
    async def test_worker_drops_episode_after_access_revocation(self) -> None:
        client = MagicMock()
        client.add_episode = AsyncMock()
        revoked = MagicMock(has_live_resource_access=AsyncMock(return_value=False))

        payload = {
            "name": "shared",
            "episode_body": "shared fact",
            "source": EpisodeType.text,
            "source_description": "test",
            "reference_time": datetime.now(timezone.utc),
            "group_id": "team_team-1",
            "custom_extraction_instructions": "",
            "_resource_scope": {
                "organization_id": "org-1",
                "team_id": "team-1",
            },
        }
        with (
            patch.object(
                ingest, "get_graphiti_client", new=AsyncMock(return_value=client)
            ),
            patch.object(ingest, "ensure_indices_once", new=AsyncMock()),
            patch.object(ingest, "credit_db", new=lambda: revoked),
        ):
            await ingest._process_ingestion_payload("user-1", "team_team-1", payload)

        revoked.has_live_resource_access.assert_awaited_once_with(
            "user-1", "org-1", "team-1", "create"
        )
        client.add_episode.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_access_is_checked_once_the_graphs_lock_is_won(self) -> None:
        """The access check and the governance read come once the graph's
        lock is won, right before the episode, so a long wait for the lock
        never leaves them stale. Nothing checks again after: the episode
        runs in the write's own task, under no guard, and finishes."""
        order: list[str] = []
        episode_tasks: list[asyncio.Task | None] = []

        @asynccontextmanager
        async def graph_lock(_group_id: str, *, wait_seconds: float):
            order.append("lock won")
            yield LockState.HELD
            order.append("lock let go")

        async def has_live_resource_access(*_args) -> bool:
            order.append("access checked")
            return True

        async def hold_buffer_enabled(_organization_id: str) -> bool:
            order.append("governance read")
            return False

        async def add_episode(**_kwargs):
            order.append("episode written")
            episode_tasks.append(asyncio.current_task())
            return MagicMock()

        scope_db = MagicMock(has_live_resource_access=has_live_resource_access)
        payload = {
            "name": "shared",
            "episode_body": "shared fact",
            "source": EpisodeType.text,
            "source_description": "test",
            "reference_time": datetime.now(timezone.utc),
            "group_id": "team_team-1",
            "custom_extraction_instructions": "",
            "_resource_scope": {
                "organization_id": "org-1",
                "team_id": "team-1",
            },
        }
        with (
            patch.object(ingest, "graph_write_lock", new=graph_lock),
            patch.object(
                ingest,
                "get_graphiti_client",
                new=AsyncMock(return_value=MagicMock(add_episode=add_episode)),
            ),
            patch.object(ingest, "ensure_indices_once", new=AsyncMock()),
            patch.object(ingest, "credit_db", new=lambda: scope_db),
            patch.object(ingest, "hold_buffer_enabled", new=hold_buffer_enabled),
        ):
            await ingest._process_ingestion_payload("user-1", "team_team-1", payload)

        assert {
            "order": order,
            "episode in the write's own task": episode_tasks
            == [asyncio.current_task()],
        } == {
            "order": [
                "lock won",
                "access checked",
                "governance read",
                "episode written",
                "lock let go",
            ],
            "episode in the write's own task": True,
        }

    @pytest.mark.asyncio
    async def test_worker_downgrades_stale_admin_memory_to_tentative(self) -> None:
        client = MagicMock()
        client.add_episode = AsyncMock(return_value=MagicMock())

        payload = {
            "name": "shared",
            "episode_body": (
                '{"content":"shared fact","source_kind":"user_asserted",'
                '"scope":"real:global","memory_kind":"fact",'
                '"status":"active"}'
            ),
            "source": EpisodeType.json,
            "source_description": "test",
            "reference_time": datetime.now(timezone.utc),
            "group_id": "org_org-1",
            "custom_extraction_instructions": "",
            "_edge_metadata": {"status": "active", "scope": "real:global"},
            "_resource_scope": {
                "organization_id": "org-1",
                "team_id": None,
            },
        }
        stamp = AsyncMock()
        with (
            patch.object(
                ingest, "get_graphiti_client", new=AsyncMock(return_value=client)
            ),
            patch.object(ingest, "ensure_indices_once", new=AsyncMock()),
            patch.object(
                ingest, "hold_buffer_enabled", new=AsyncMock(return_value=True)
            ),
            patch.object(ingest, "is_org_admin", new=AsyncMock(return_value=False)),
            patch.object(ingest, "_stamp_edge_metadata", new=stamp),
        ):
            await ingest._process_ingestion_payload("user-1", "org_org-1", payload)

        episode_body = client.add_episode.await_args.kwargs["episode_body"]
        assert '"status":"tentative"' in episode_body
        assert stamp.await_args.args[3]["status"] == "tentative"

    @pytest.mark.asyncio
    async def test_enqueue_episode_returns_true_on_success(self) -> None:
        q: asyncio.Queue = asyncio.Queue(maxsize=100)
        enqueue_mock = _enqueue_mock(q)
        with patch.object(ingest, "_enqueue_payload", new=enqueue_mock):
            result = await ingest.enqueue_episode(
                scope=MemoryScope.for_user("abc"),
                session_id="sess1",
                name="test_ep",
                episode_body="hello",
                is_json=False,
            )
            assert result is True
            assert not q.empty()

    @pytest.mark.asyncio
    async def test_enqueue_episode_writes_to_the_scope_it_was_given(self) -> None:
        q: asyncio.Queue = asyncio.Queue(maxsize=100)
        enqueue_mock = _enqueue_mock(q)
        scope = MemoryScope.for_expert("abc", "expert-1")
        with patch.object(ingest, "_enqueue_payload", new=enqueue_mock):
            assert await ingest.enqueue_episode(
                scope, "sess1", name="test_ep", episode_body="hello"
            )
        assert enqueue_mock.await_args.args[0] == scope
        assert q.get_nowait()["group_id"] == scope.group_id

    @pytest.mark.asyncio
    async def test_enqueue_episode_rejects_oversized_body_without_queueing(
        self,
    ) -> None:
        """A body over MAX_EPISODE_BODY_BYTES is rejected (False) before any
        worker or queue is touched — degraded dream writes must not reach
        FalkorDB or the extraction LLM."""
        enqueue_mock = AsyncMock()
        with patch.object(ingest, "_enqueue_payload", new=enqueue_mock):
            result = await ingest.enqueue_episode(
                scope=MemoryScope.for_user("abc"),
                session_id="sess1",
                name="runaway_consolidated_fact",
                episode_body="x" * (ingest.MAX_EPISODE_BODY_BYTES + 1),
                is_json=True,
            )
            assert result is False
            enqueue_mock.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_enqueue_episode_accepts_body_at_exact_size_cap(self) -> None:
        q: asyncio.Queue = asyncio.Queue(maxsize=100)
        enqueue_mock = _enqueue_mock(q)
        with patch.object(ingest, "_enqueue_payload", new=enqueue_mock):
            result = await ingest.enqueue_episode(
                scope=MemoryScope.for_user("abc"),
                session_id="sess1",
                name="cap_sized_ep",
                episode_body="x" * ingest.MAX_EPISODE_BODY_BYTES,
            )
            assert result is True
            assert not q.empty()

    @pytest.mark.asyncio
    async def test_enqueue_episode_size_cap_counts_bytes_not_chars(self) -> None:
        """Multi-byte UTF-8 content is measured in encoded bytes, so a
        char-count under the cap can still be rejected."""
        enqueue_mock = AsyncMock()
        with patch.object(ingest, "_enqueue_payload", new=enqueue_mock):
            # "é" encodes to 2 bytes — half the cap in chars, just over in bytes.
            body = "é" * (ingest.MAX_EPISODE_BODY_BYTES // 2 + 1)
            result = await ingest.enqueue_episode(
                scope=MemoryScope.for_user("abc"),
                session_id="sess1",
                name="multibyte_ep",
                episode_body=body,
            )
            assert result is False
            enqueue_mock.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_enqueue_episode_json_mode(self) -> None:
        q: asyncio.Queue = asyncio.Queue(maxsize=100)
        enqueue_mock = _enqueue_mock(q)
        with patch.object(ingest, "_enqueue_payload", new=enqueue_mock):
            result = await ingest.enqueue_episode(
                scope=MemoryScope.for_user("abc"),
                session_id="sess1",
                name="test_ep",
                episode_body='{"content": "hello"}',
                is_json=True,
            )
            assert result is True
            item = q.get_nowait()
            assert item["source"] == EpisodeType.json


class TestConversationTurnIngestion:
    @pytest.mark.asyncio
    async def test_a_turn_saves_only_the_users_words(self) -> None:
        q: asyncio.Queue = asyncio.Queue(maxsize=100)
        enqueue_mock = _enqueue_mock(q)

        with (
            patch.object(ingest, "_enqueue_payload", new=enqueue_mock),
            patch(
                "backend.copilot.graphiti.ingest.resolve_user_name",
                new_callable=AsyncMock,
                return_value="Alice",
            ),
        ):
            await ingest.enqueue_conversation_turn(
                user_id="abc",
                session_id="sess1",
                user_msg="tell me about growth",
            )

        assert q.qsize() == 1
        payload = q.get_nowait()
        assert payload["name"] == "conversation_sess1"
        assert payload["episode_body"] == "Alice: tell me about growth"
        assert payload["_restatement"] is True


class TestWorkerIdleTimeout:
    @pytest.mark.asyncio
    async def test_worker_drops_inherited_live_scopes_for_repeated_payloads(
        self,
    ) -> None:
        from types import MappingProxyType

        from backend.data import tenancy

        user_id = "detached-context-user"
        group_id = "org_detached-context"
        client = MagicMock(add_episode=AsyncMock(return_value=MagicMock()))
        seen_contexts: list = []

        async def has_live_resource_access(*_args):
            seen_contexts.append(tenancy._active_live_scopes.get())
            return True

        scope_db = MagicMock(has_live_resource_access=has_live_resource_access)

        def payload(name: str):
            return {
                "name": name,
                "episode_body": "{}",
                "source": EpisodeType.text,
                "source_description": "detached context regression",
                "reference_time": datetime.now(timezone.utc),
                "group_id": group_id,
                "custom_extraction_instructions": "",
                "_resource_scope": {
                    "organization_id": "org-1",
                    "team_id": "team-1",
                },
            }

        stale_token = tenancy._active_live_scopes.set(
            MappingProxyType({("caller", "org", "team"): tenancy._HeldRead(None)})
        )
        try:
            with (
                patch.object(
                    ingest,
                    "get_graphiti_client",
                    new=AsyncMock(return_value=client),
                ),
                patch.object(ingest, "ensure_indices_once", new=AsyncMock()),
                patch.object(ingest, "credit_db", new=lambda: scope_db),
                patch.object(
                    ingest, "hold_buffer_enabled", new=AsyncMock(return_value=False)
                ),
            ):
                assert await ingest._enqueue_payload(
                    MemoryScope.for_user(user_id),
                    payload("first"),
                    shared_group_id=group_id,
                )
                assert await ingest._enqueue_payload(
                    MemoryScope.for_user(user_id),
                    payload("second"),
                    shared_group_id=group_id,
                )
                queue = ingest._get_loop_state().group_queues[group_id]
                await asyncio.wait_for(queue.join(), timeout=10)
        finally:
            tenancy._active_live_scopes.reset(stale_token)
            state = ingest._get_loop_state()
            worker = state.group_workers.get(group_id)
            if worker is not None:
                worker.cancel()
                await asyncio.gather(worker, return_exceptions=True)

        assert seen_contexts == [{}, {}]
        assert client.add_episode.await_count == 2

    @pytest.mark.asyncio
    async def test_worker_cleans_up_on_idle(self) -> None:
        queue: asyncio.Queue = asyncio.Queue(maxsize=10)

        # Pre-populate state so cleanup can remove entries.
        state = ingest._get_loop_state()
        group_id = "user_idle-user"
        state.group_queues[group_id] = queue
        current_task = asyncio.current_task()
        assert current_task is not None
        state.group_workers[group_id] = current_task

        original_timeout = ingest._WORKER_IDLE_TIMEOUT
        ingest._WORKER_IDLE_TIMEOUT = 0.05
        try:
            await ingest._ingestion_worker(group_id, queue)
        finally:
            ingest._WORKER_IDLE_TIMEOUT = original_timeout

        # After idle timeout the worker should have cleaned up.
        assert group_id not in state.group_queues
        assert group_id not in state.group_workers

    @pytest.mark.asyncio
    async def test_enqueue_during_idle_retirement_keeps_payload_owned(self) -> None:
        """An enqueue already waiting on ``workers_lock`` must land before an
        idle worker can retire, and the worker must resume to process it."""
        user_id = "race-user"
        group_id = "user_race-user"
        queue: asyncio.Queue = asyncio.Queue(maxsize=10)
        state = ingest._get_loop_state()
        client = MagicMock()
        processed = asyncio.Event()

        async def add_episode(**_kwargs):
            processed.set()
            return MagicMock()

        client.add_episode = AsyncMock(side_effect=add_episode)

        original_timeout = ingest._WORKER_IDLE_TIMEOUT
        ingest._WORKER_IDLE_TIMEOUT = 0.02
        await state.workers_lock.acquire()
        worker = asyncio.create_task(ingest._ingestion_worker(group_id, queue))
        state.group_queues[group_id] = queue
        state.group_workers[group_id] = worker
        try:
            enqueue_task = asyncio.create_task(
                ingest._enqueue_payload(
                    MemoryScope.for_user(user_id),
                    {
                        "name": "racing-episode",
                        "episode_body": "hello",
                        "source": EpisodeType.text,
                        "source_description": "race regression",
                        "reference_time": datetime.now(timezone.utc),
                        "group_id": group_id,
                        "custom_extraction_instructions": "",
                    },
                )
            )
            await asyncio.sleep(ingest._WORKER_IDLE_TIMEOUT * 2)
            with patch.object(
                ingest,
                "get_graphiti_client",
                new=AsyncMock(return_value=client),
            ):
                state.workers_lock.release()
                assert await enqueue_task is True
                await asyncio.wait_for(processed.wait(), timeout=10)

            client.add_episode.assert_awaited_once()
        finally:
            if state.workers_lock.locked():
                state.workers_lock.release()
            ingest._WORKER_IDLE_TIMEOUT = original_timeout
            workers = {worker, *state.group_workers.values()}
            for active_worker in workers:
                active_worker.cancel()
            await asyncio.gather(*workers, return_exceptions=True)

    @pytest.mark.asyncio
    async def test_enqueue_during_cancellation_starts_replacement_worker(self) -> None:
        """A payload queued before a cancelled worker cleans up must be handed
        to a replacement worker instead of being orphaned."""
        user_id = "cancel-race-user"
        group_id = "user_cancel-race-user"
        queue: asyncio.Queue = asyncio.Queue(maxsize=10)
        state = ingest._get_loop_state()
        client = MagicMock()
        processed = asyncio.Event()

        async def add_episode(**_kwargs):
            processed.set()
            return MagicMock()

        client.add_episode = AsyncMock(side_effect=add_episode)
        await state.workers_lock.acquire()
        worker = asyncio.create_task(ingest._ingestion_worker(group_id, queue))
        state.group_queues[group_id] = queue
        state.group_workers[group_id] = worker
        enqueue_task: asyncio.Task[bool] | None = None
        try:
            await asyncio.sleep(0)
            enqueue_task = asyncio.create_task(
                ingest._enqueue_payload(
                    MemoryScope.for_user(user_id),
                    {
                        "name": "cancellation-race-episode",
                        "episode_body": "hello",
                        "source": EpisodeType.text,
                        "source_description": "cancellation race regression",
                        "reference_time": datetime.now(timezone.utc),
                        "group_id": group_id,
                        "custom_extraction_instructions": "",
                    },
                )
            )
            await asyncio.sleep(0)
            worker.cancel()
            await asyncio.sleep(0)

            with patch.object(
                ingest,
                "get_graphiti_client",
                new=AsyncMock(return_value=client),
            ):
                state.workers_lock.release()
                assert await enqueue_task is True
                await asyncio.wait_for(processed.wait(), timeout=10)

            replacement = state.group_workers[group_id]
            assert replacement is not worker
            client.add_episode.assert_awaited_once()
        finally:
            if state.workers_lock.locked():
                state.workers_lock.release()
            if enqueue_task is not None and not enqueue_task.done():
                enqueue_task.cancel()
            workers = {worker, *state.group_workers.values()}
            for active_worker in workers:
                active_worker.cancel()
            await asyncio.gather(*workers, return_exceptions=True)


class TestStampEdgeMetadata:
    """#13389: dream-envelope metadata is stamped onto the edges a dream
    episode newly created, gated on the ``episodes == [episode_uuid]``
    dedup-safety invariant so user-authored edges are never clobbered."""

    # The real producer (``dream/apply._edge_metadata``) always emits all
    # five keys, so tests pass a complete payload unless exercising the
    # incomplete-payload guard explicitly.
    FULL_META = {
        "status": "active",
        "source_kind": "user_asserted",
        "scope": "real:global",
        "confidence": None,
        "provenance": None,
    }

    def _edge(self, uuid: str, episodes: list[str], expired_at=None, invalid_at=None):
        return SimpleNamespace(
            uuid=uuid,
            episodes=episodes,
            expired_at=expired_at,
            invalid_at=invalid_at,
        )

    def _result(self, episode_uuid: str, edges):
        return SimpleNamespace(episode=SimpleNamespace(uuid=episode_uuid), edges=edges)

    def _client(self):
        client = SimpleNamespace()
        client.driver = SimpleNamespace(execute_query=AsyncMock())
        return client

    @pytest.mark.asyncio
    async def test_stamps_only_sole_sourced_edges(self) -> None:
        """The core safety test: only edges whose ``episodes`` is exactly
        [this episode] get stamped. A dedup-merge (extra uuid) and an
        invalidated pre-existing edge are both skipped — they may be
        user-authored, and stamping would overwrite their provenance."""
        client = self._client()
        result = self._result(
            "ep-1",
            [
                self._edge("new", ["ep-1"]),  # freshly created → stamp
                self._edge("merged", ["ep-1", "old-ep"]),  # dedup merge → skip
                self._edge("invalidated", ["other-ep"]),  # predates → skip
            ],
        )
        await ingest._stamp_edge_metadata(
            client, "user_abc", result, self.FULL_META, "abc"
        )
        client.driver.execute_query.assert_awaited_once()
        kwargs = client.driver.execute_query.await_args.kwargs
        assert kwargs["uuids"] == ["new"]
        assert kwargs["gid"] == "user_abc"

    @pytest.mark.asyncio
    async def test_skips_retired_but_stamps_future_invalid_at(self) -> None:
        """A brand-new edge graphiti retired in the same add_episode
        (episodes==[uuid] but expired_at, or a PAST invalid_at) must NOT be
        stamped with a live status — that would contradict its temporal
        fields. A FUTURE invalid_at is still live (true now, ends later) and
        MUST be stamped, else its dream metadata never lands."""
        past = datetime.now(timezone.utc) - timedelta(days=1)
        future = datetime.now(timezone.utc) + timedelta(days=365)
        client = self._client()
        result = self._result(
            "ep-1",
            [
                self._edge("live", ["ep-1"]),  # new + temporally live → stamp
                self._edge("expired", ["ep-1"], expired_at=past),  # retired → skip
                self._edge("invalid_past", ["ep-1"], invalid_at=past),  # → skip
                self._edge(
                    "invalid_future", ["ep-1"], invalid_at=future
                ),  # still live → stamp
            ],
        )
        await ingest._stamp_edge_metadata(
            client, "user_abc", result, self.FULL_META, "abc"
        )
        kwargs = client.driver.execute_query.await_args.kwargs
        assert kwargs["uuids"] == ["live", "invalid_future"]

    @pytest.mark.asyncio
    async def test_no_new_edges_skips_query_entirely(self) -> None:
        """A dream fact that only merged into existing edges produces no
        sole-sourced target → no Cypher runs at all."""
        client = self._client()
        result = self._result("ep-1", [self._edge("merged", ["ep-1", "old"])])
        await ingest._stamp_edge_metadata(
            client, "user_abc", result, self.FULL_META, "abc"
        )
        client.driver.execute_query.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_incomplete_metadata_skips_stamp(self) -> None:
        """A partial payload missing a required field (status/source_kind/
        scope) must skip the stamp entirely rather than NULL-clobber the
        edge's required props."""
        client = self._client()
        result = self._result("ep-1", [self._edge("new", ["ep-1"])])
        await ingest._stamp_edge_metadata(
            client, "user_abc", result, {"status": "active"}, "abc"
        )
        client.driver.execute_query.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_sets_all_five_envelope_fields(self) -> None:
        client = self._client()
        result = self._result("ep-1", [self._edge("new", ["ep-1"])])
        meta = {
            "status": "tentative",
            "source_kind": "assistant_derived",
            "scope": "real:global",
            "confidence": 0.8,
            "provenance": "dream:p1:recombine:2026",
        }
        await ingest._stamp_edge_metadata(client, "user_abc", result, meta, "abc")
        kwargs = client.driver.execute_query.await_args.kwargs
        for k, v in meta.items():
            assert kwargs[k] == v

    @pytest.mark.asyncio
    async def test_stamp_failure_is_swallowed(self) -> None:
        """A stamp failure must not propagate — the edge still exists with
        graphiti defaults; ingestion must not be failed by a metadata miss."""
        client = self._client()
        client.driver.execute_query = AsyncMock(side_effect=RuntimeError("boom"))
        result = self._result("ep-1", [self._edge("new", ["ep-1"])])
        # Should not raise.
        await ingest._stamp_edge_metadata(
            client, "user_abc", result, self.FULL_META, "abc"
        )


class TestEnqueueEpisodeEdgeMetadata:
    @pytest.mark.asyncio
    async def test_edge_metadata_rides_payload_sidecar(self) -> None:
        q: asyncio.Queue = asyncio.Queue(maxsize=100)
        with patch.object(ingest, "_enqueue_payload", new=_enqueue_mock(q)):
            meta = {"status": "active", "provenance": "dream:p1"}
            await ingest.enqueue_episode(
                scope=MemoryScope.for_user("abc"),
                session_id="s",
                name="dream_ep",
                episode_body="{}",
                is_json=True,
                edge_metadata=meta,
            )
            payload = q.get_nowait()
            assert payload["_edge_metadata"] == meta

    @pytest.mark.asyncio
    async def test_default_sidecar_is_none_for_non_dream_writes(self) -> None:
        """Conversation turns / memory-store calls pass no edge_metadata →
        sidecar is None → worker skips stamping → no behavior change."""
        q: asyncio.Queue = asyncio.Queue(maxsize=100)
        with patch.object(ingest, "_enqueue_payload", new=_enqueue_mock(q)):
            await ingest.enqueue_episode(
                scope=MemoryScope.for_user("abc"),
                session_id="s",
                name="ep",
                episode_body="hi",
            )
            payload = q.get_nowait()
            assert payload["_edge_metadata"] is None
            # Non-scoped-drain writes carry no completion tracker.
            assert payload["_completion"] is None
            # Memory-store calls and dream writes are no user's restatement.
            assert "_restatement" not in payload

    @pytest.mark.asyncio
    async def test_completion_rides_payload_sidecar(self) -> None:
        """A scoped-drain caller's completion tracker is threaded onto the
        payload so the worker can signal it after processing."""
        q: asyncio.Queue = asyncio.Queue(maxsize=100)
        with patch.object(ingest, "_enqueue_payload", new=_enqueue_mock(q)):
            completion = ingest.IngestionCompletion()
            await ingest.enqueue_episode(
                scope=MemoryScope.for_user("abc"),
                session_id="s",
                name="dream_ep",
                episode_body="{}",
                is_json=True,
                completion=completion,
            )
            payload = q.get_nowait()
            assert payload["_completion"] is completion


class TestExtractionInstructions:
    """A stored fact becomes an edge only if the extractor may create both the
    user and the product as entities; 0/25 did under the old wording."""

    def test_user_and_products_stay_extractable(self) -> None:
        text = ingest.CUSTOM_EXTRACTION_INSTRUCTIONS
        assert '"User"' not in text
        assert "software tool names" not in text
        assert '"user" field' in text
