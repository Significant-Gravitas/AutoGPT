"""A reset's generation keeps an episode queued before it out of the graph
it erased (``reset_generation.py``), against the in-memory Redis
(``conftest.lock_redis``)."""

import asyncio
import logging
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pytest_mock import MockerFixture

from . import erase, ingest, reset_generation, scope_lock
from .erase_fake_graph import FakeGraph
from .recall_fake_redis import FakeRedis
from .scope import MemoryScope, reset_generation_key, write_lock_key

_SCOPE = MemoryScope.for_expert("user-1", "expert-1")
_GROUP = _SCOPE.group_id


@pytest.fixture
def graph(mocker: MockerFixture) -> FakeGraph:
    """The expert's graph, already holding what it learned, with the worker
    writing into it and the erase deleting from it."""
    graph = FakeGraph(["learned before the reset"])
    mocker.patch.object(erase, "open_driver", new=graph.driver)
    mocker.patch.object(
        ingest, "get_graphiti_client", AsyncMock(return_value=MagicMock())
    )
    mocker.patch.object(ingest, "ensure_indices_once", AsyncMock())
    mocker.patch.object(ingest, "_add_episode", new=graph.add_episode)
    mocker.patch.object(ingest, "ensure_scope_scheduled", AsyncMock(return_value={}))
    mocker.patch.object(ingest, "_WORKER_IDLE_TIMEOUT", 0.05)
    return graph


async def _queue(name: str, completion: ingest.IngestionCompletion | None = None):
    """Queue an episode the way the chat tools do, its worker held back; the
    queue it went on."""
    state = ingest._get_loop_state()
    if completion is not None:
        completion.register()
    with patch.object(ingest, "_ingestion_worker", AsyncMock()):
        assert await ingest.enqueue_episode(
            _SCOPE,
            "session-1",
            name=name,
            episode_body=f"{name}.",
            completion=completion,
        )
    state.group_workers.pop(_GROUP)
    return state.group_queues.pop(_GROUP)


async def _run_worker(queue: asyncio.Queue) -> None:
    await asyncio.wait_for(
        ingest._ingestion_worker(_SCOPE.owner_user_id, _GROUP, queue), timeout=10
    )


@pytest.mark.asyncio
async def test_an_episode_queued_before_a_reset_is_dropped(
    graph: FakeGraph, caplog: pytest.LogCaptureFixture
):
    completion = ingest.IngestionCompletion()
    queue = await _queue("queued before the reset", completion)

    assert await reset_generation.erase_scope_for_reset(_SCOPE) == 1
    with caplog.at_level(logging.INFO, logger=ingest.logger.name):
        await _run_worker(queue)

    assert graph.nodes == []
    assert completion.failed == 1 and completion.pending == 0
    assert any(
        "queued before graph" in r.getMessage() and r.levelno == logging.INFO
        for r in caplog.records
    )


@pytest.mark.asyncio
async def test_an_episode_queued_after_the_reset_is_written(graph: FakeGraph):
    await reset_generation.erase_scope_for_reset(_SCOPE)
    queue = await _queue("queued after the reset")

    await _run_worker(queue)

    assert graph.nodes == ["queued after the reset"]


@pytest.mark.asyncio
async def test_a_graph_never_reset_writes_what_it_queued(graph: FakeGraph):
    queue = await _queue("an ordinary episode")

    await _run_worker(queue)

    assert graph.nodes == ["learned before the reset", "an ordinary episode"]


@pytest.mark.parametrize("reset_before", [False, True])
@pytest.mark.asyncio
async def test_a_payload_without_a_generation_counts_as_never_reset(
    graph: FakeGraph, reset_before: bool
):
    """A payload queued without the field is taken as queued before any
    reset: written into a graph never reset, dropped from one that was."""
    payload = (await _queue("no generation")).get_nowait()
    del payload["_reset_generation"]
    queue: asyncio.Queue = asyncio.Queue()
    queue.put_nowait(payload)
    if reset_before:
        await reset_generation.erase_scope_for_reset(_SCOPE)

    await _run_worker(queue)

    assert ("no generation" in graph.nodes) is not reset_before


@pytest.mark.asyncio
async def test_the_reset_waits_for_an_episode_being_written_then_erases_it(
    graph: FakeGraph, mocker: MockerFixture
):
    """The episode holds the graph's write lock from its check to its write;
    a reset arriving meanwhile waits for it, so the erase comes after the
    write and takes it too."""
    writing, release = asyncio.Event(), asyncio.Event()

    async def slow_write(*args, **kwargs):
        writing.set()
        await release.wait()
        return await graph.add_episode(*args, **kwargs)

    mocker.patch.object(ingest, "_add_episode", new=slow_write)
    mocker.patch.object(scope_lock, "_POLL_SECONDS", 0.01)
    queue = await _queue("being written")
    worker = asyncio.create_task(_run_worker(queue))
    reset: asyncio.Task | None = None
    try:
        await asyncio.wait_for(writing.wait(), timeout=10)

        reset = asyncio.create_task(reset_generation.erase_scope_for_reset(_SCOPE))
        await asyncio.sleep(0.05)
        assert not reset.done()
        release.set()

        assert await asyncio.wait_for(reset, timeout=10) == 2
        await worker
        assert graph.nodes == []
    finally:
        # An early exit leaves neither task running into the next test.
        release.set()
        for task in (reset, worker):
            if task is not None and not task.done():
                task.cancel()
        await asyncio.gather(
            *(t for t in (reset, worker) if t is not None), return_exceptions=True
        )


@pytest.mark.asyncio
async def test_a_reset_that_cannot_take_the_lock_erases_nothing(
    graph: FakeGraph, lock_redis: FakeRedis, mocker: MockerFixture
):
    mocker.patch.object(reset_generation, "RESET_LOCK_WAIT_SECONDS", 0.01)
    lock_redis.values[write_lock_key(_GROUP)] = "another writer"

    with pytest.raises(reset_generation.GraphBusyError):
        await reset_generation.erase_scope_for_reset(_SCOPE)

    assert graph.nodes == ["learned before the reset"]
    assert reset_generation_key(_GROUP) not in lock_redis.values


@pytest.mark.asyncio
async def test_a_reset_without_redis_for_the_lock_erases_nothing(
    graph: FakeGraph, lock_redis: FakeRedis, mocker: MockerFixture
):
    """Redis cannot be reached to take the write lock, though the
    generation could still be moved on: the reset fails before either."""
    mocker.patch.object(
        scope_lock,
        "_take_or_wait_turn",
        AsyncMock(side_effect=ConnectionError("down")),
    )

    with pytest.raises(reset_generation.GraphLockUnavailableError):
        await reset_generation.erase_scope_for_reset(_SCOPE)

    assert graph.nodes == ["learned before the reset"]
    assert reset_generation_key(_GROUP) not in lock_redis.values


@pytest.mark.asyncio
async def test_a_reset_that_cannot_move_the_generation_on_erases_nothing(
    graph: FakeGraph, mocker: MockerFixture
):
    mocker.patch.object(
        reset_generation, "_move_on", AsyncMock(side_effect=ConnectionError("down"))
    )

    with pytest.raises(ConnectionError):
        await reset_generation.erase_scope_for_reset(_SCOPE)

    assert graph.nodes == ["learned before the reset"]


@pytest.mark.asyncio
async def test_without_redis_an_episode_is_stamped_never_reset_and_written_unchecked(
    mocker: MockerFixture,
):
    mocker.patch.object(
        reset_generation,
        "get_redis_async",
        AsyncMock(side_effect=ConnectionError("down")),
    )

    assert await reset_generation.generation_to_stamp(_GROUP) == ""
    assert await reset_generation.queued_before_a_reset(_GROUP, "old") is False


@pytest.mark.asyncio
async def test_each_reset_moves_the_generation_on(graph: FakeGraph):
    seen = set()
    for _ in range(3):
        await reset_generation.erase_scope_for_reset(_SCOPE)
        seen.add(await reset_generation.generation_to_stamp(_GROUP))

    assert len(seen) == 3 and "" not in seen
