"""Save refuses a missing or rejected memory key, and still queues on a timeout."""

import asyncio
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.copilot.graphiti.health import USER_KEY_REJECTED, USER_NOT_SET_UP
from backend.copilot.model import ChatSession
from backend.copilot.tools.graphiti_store import MemoryStoreTool
from backend.copilot.tools.models import ErrorResponse, MemoryStoreResponse


def _session() -> ChatSession:
    return ChatSession(
        session_id="test-session",
        user_id="test-user",
        title=None,
        messages=[],
        usage=[],
        credentials={},
        started_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
    )


@pytest.fixture(autouse=True)
def _memory_is_set_up():
    ok = MagicMock(status="ok", message=None)
    with (
        patch(
            "backend.copilot.tools.graphiti_store.user_setup_problem",
            return_value=None,
        ),
        patch(
            "backend.copilot.tools.graphiti_store.probe_embedder",
            new=AsyncMock(return_value=ok),
        ),
        patch(
            "backend.copilot.tools.graphiti_store.probe_llm",
            new=AsyncMock(return_value=ok),
        ),
        patch(
            "backend.copilot.tools.graphiti_store.resolve_user_name",
            new_callable=AsyncMock,
            return_value="Alice",
        ),
    ):
        yield


async def _store():
    return await MemoryStoreTool()._execute(
        user_id="user-1",
        session=_session(),
        name="pref",
        content="likes python",
    )


@pytest.mark.asyncio
async def test_store_with_a_rejected_key_says_so_and_queues_nothing():
    mock_enqueue = AsyncMock(return_value=True)
    rejected = MagicMock(status="rejected", message="Memory: key rejected.")
    with (
        patch(
            "backend.copilot.tools.graphiti_store.probe_embedder",
            new=AsyncMock(return_value=rejected),
        ),
        patch("backend.copilot.tools.graphiti_store.enqueue_episode", mock_enqueue),
    ):
        result = await _store()

    assert isinstance(result, ErrorResponse)
    assert result.message == USER_KEY_REJECTED
    mock_enqueue.assert_not_awaited()


@pytest.mark.asyncio
async def test_store_with_a_rejected_extraction_key_says_so_and_queues_nothing():
    mock_enqueue = AsyncMock(return_value=True)
    rejected = MagicMock(status="rejected", message="Memory: key rejected.")
    with (
        patch(
            "backend.copilot.tools.graphiti_store.probe_llm",
            new=AsyncMock(return_value=rejected),
        ),
        patch("backend.copilot.tools.graphiti_store.enqueue_episode", mock_enqueue),
    ):
        result = await _store()

    assert isinstance(result, ErrorResponse)
    assert result.message == USER_KEY_REJECTED
    mock_enqueue.assert_not_awaited()


@pytest.mark.asyncio
async def test_store_still_queues_when_a_probe_cannot_reach_the_provider():
    mock_enqueue = AsyncMock(return_value=True)
    unreachable = MagicMock(status="unreachable", message="did not answer")
    with (
        patch(
            "backend.copilot.tools.graphiti_store.probe_embedder",
            new=AsyncMock(return_value=unreachable),
        ),
        patch(
            "backend.copilot.tools.graphiti_store.probe_llm",
            new=AsyncMock(return_value=unreachable),
        ),
        patch("backend.copilot.tools.graphiti_store.enqueue_episode", mock_enqueue),
    ):
        result = await _store()

    assert isinstance(result, MemoryStoreResponse)
    mock_enqueue.assert_awaited_once()


@pytest.mark.asyncio
async def test_store_without_a_key_says_so_and_queues_nothing():
    mock_enqueue = AsyncMock(return_value=True)
    with (
        patch(
            "backend.copilot.tools.graphiti_store.user_setup_problem",
            return_value=USER_NOT_SET_UP,
        ),
        patch("backend.copilot.tools.graphiti_store.enqueue_episode", mock_enqueue),
    ):
        result = await _store()

    assert isinstance(result, ErrorResponse)
    assert result.message == USER_NOT_SET_UP
    mock_enqueue.assert_not_awaited()


@pytest.mark.asyncio
async def test_store_asks_both_providers_at_once():
    asked: list[str] = []
    both_asked = asyncio.Event()

    def probe(name: str):
        async def ask():
            asked.append(name)
            if len(asked) == 2:
                both_asked.set()
            # One after the other, the first would wait here for the second.
            await both_asked.wait()
            return MagicMock(status="rejected" if name == "llm" else "ok")

        return ask

    mock_enqueue = AsyncMock(return_value=True)
    with (
        patch("backend.copilot.tools.graphiti_store.probe_embedder", probe("embedder")),
        patch("backend.copilot.tools.graphiti_store.probe_llm", probe("llm")),
        patch("backend.copilot.tools.graphiti_store._KEY_CHECK_WAIT_SECONDS", 10),
        patch("backend.copilot.tools.graphiti_store.enqueue_episode", mock_enqueue),
    ):
        result = await _store()

    assert isinstance(result, ErrorResponse)
    assert result.message == USER_KEY_REJECTED
    mock_enqueue.assert_not_awaited()


@pytest.mark.asyncio
async def test_store_does_not_wait_for_a_provider_that_hangs():
    """The save goes ahead; the check runs on and leaves its answer behind."""
    release = asyncio.Event()
    finished = asyncio.Event()

    async def hangs():
        await release.wait()
        finished.set()
        return MagicMock(status="ok")

    mock_enqueue = AsyncMock(return_value=True)
    with (
        patch("backend.copilot.tools.graphiti_store.probe_embedder", hangs),
        patch("backend.copilot.tools.graphiti_store._KEY_CHECK_WAIT_SECONDS", 0.05),
        patch("backend.copilot.tools.graphiti_store.enqueue_episode", mock_enqueue),
    ):
        result = await asyncio.wait_for(_store(), 10)

    assert isinstance(result, MemoryStoreResponse)
    mock_enqueue.assert_awaited_once()
    assert not finished.is_set()
    release.set()
    await asyncio.wait_for(finished.wait(), 10)


@pytest.mark.asyncio
@pytest.mark.parametrize("probe", ["probe_embedder", "probe_llm"])
@pytest.mark.parametrize("failure", [RuntimeError("no loop"), asyncio.CancelledError()])
async def test_store_still_queues_when_a_check_itself_fails(probe, failure):
    """A check that breaks says nothing about the key."""
    mock_enqueue = AsyncMock(return_value=True)
    with (
        patch(
            f"backend.copilot.tools.graphiti_store.{probe}",
            new=AsyncMock(side_effect=failure),
        ),
        patch("backend.copilot.tools.graphiti_store.enqueue_episode", mock_enqueue),
    ):
        result = await _store()

    assert isinstance(result, MemoryStoreResponse)
    mock_enqueue.assert_awaited_once()
