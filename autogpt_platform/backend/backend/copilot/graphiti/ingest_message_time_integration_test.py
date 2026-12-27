"""The date a chat turn's words get in a live FalkorDB, through the production
worker: when they were written, however late the turn reaches the graph.

Run with FalkorDB reachable (see ``conftest.py``)::

    poetry run pytest -m integration backend/copilot/graphiti/ingest_message_time_integration_test.py
"""

from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio
from pytest_mock import MockerFixture

from . import ingest, recall
from .falkordb_driver import AutoGPTFalkorDriver
from .recall_integration_fixtures import (
    BuildClient,
    patch_recall_boundaries,
    scripted_responses,
    stop_ingestion_workers,
)
from .scope import MemoryScope

_WAIT_SECONDS = 25.0
WRITTEN = datetime(2026, 3, 2, 9, 0, tzinfo=timezone.utc)


@pytest_asyncio.fixture(autouse=True, loop_scope="function")
async def boundaries(
    mocker: MockerFixture, scope_graph, stub_graphiti_client
) -> AsyncIterator[None]:
    patch_recall_boundaries(mocker, scope_graph[0], stub_graphiti_client)
    mocker.patch.object(ingest, "resolve_user_name", AsyncMock(return_value="Alice"))
    mocker.patch(
        "backend.copilot.dream.registry.ensure_dream_system_scheduled",
        AsyncMock(return_value=None),
    )
    yield
    await stop_ingestion_workers()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_a_message_answered_last_keeps_its_place_in_time(
    scope_graph, stub_graphiti_client
) -> None:
    """The first message's reply took so long that a later one, sent in
    another chat, reached the graph before it."""
    driver, scope = scope_graph
    later = WRITTEN + timedelta(minutes=5)
    stored_from = datetime.now(timezone.utc) - timedelta(seconds=5)
    for session_id, words, written_at in (
        ("quick", "I've moved to Rome", later),
        ("slow", "I live in Paris", WRITTEN),
    ):
        await _remember(
            driver, scope, stub_graphiti_client, session_id, words, written_at
        )

    episodes = await recall.recent_episodes(scope, 5)

    assert [(e.content, e.valid_at) for e in episodes] == [
        ("Alice: I live in Paris", WRITTEN),
        ("Alice: I've moved to Rome", later),
    ]
    assert all(e.created_at >= stored_from for e in episodes), "stored just now"


async def _remember(
    driver: AutoGPTFalkorDriver,
    scope: MemoryScope,
    build: BuildClient,
    session_id: str,
    words: str,
    written_at: datetime,
) -> None:
    """One chat turn through ``enqueue_conversation_turn`` and the worker."""
    completion = ingest.IngestionCompletion()
    enqueue = ingest._enqueue_payload

    async def tracked(target: MemoryScope, payload: dict) -> bool:
        return await enqueue(target, {**payload, "_completion": completion})

    client = build(driver, scripted_responses([("Alice", "Home", words)]))
    with (
        patch.object(ingest, "_enqueue_payload", side_effect=tracked),
        patch.object(ingest, "get_graphiti_client", AsyncMock(return_value=client)),
    ):
        await ingest.enqueue_conversation_turn(
            scope.owner_user_id, session_id, words, written_at=written_at
        )
        completion.register()
        assert await ingest.wait_for_ingestion(completion, _WAIT_SECONDS)
