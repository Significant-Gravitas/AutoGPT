"""A shared-memory episode checks its writer's access with a plain read once
the graph's lock is won, and holds nothing while graphiti writes it
(`ingest._authorized_write`), against Postgres: a member's removal while
their episode is being written commits at once, and the episode, already
under way, finishes."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio
from graphiti_core.nodes import EpisodeType

from backend.api.features.orgs.db import start_org_member_removal
from backend.api.request_path.conftest import Accounts
from backend.data.db import prisma

from . import ingest
from .scope_lock import LockState

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest_asyncio.fixture(loop_scope="session")
async def accounts() -> AsyncIterator[Accounts]:
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
    made = Accounts()
    try:
        yield made
    finally:
        try:
            await made.clean_up()
        finally:
            if connected_here:
                await prisma.disconnect()


@asynccontextmanager
async def _graph_lock(_group_id: str, *, wait_seconds: float):
    yield LockState.HELD


async def test_a_removal_during_an_episode_commits_at_once_and_the_episode_finishes(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """Every lease held, as tests run: a member's episode for their team's
    shared memory is being written when an admin starts removing them. The
    removal takes the scope's locks and commits while the episode is still
    being written; the episode then finishes and is written."""
    owner, member = await accounts.personal(), await accounts.personal()
    org_id, team_id = await accounts.team_org(owner)
    await accounts.join(member, org_id, team_id)
    writing, finish = asyncio.Event(), asyncio.Event()
    written: list[bool] = []

    async def add_episode(**_kwargs: Any) -> MagicMock:
        writing.set()
        await finish.wait()
        written.append(True)
        return MagicMock()

    client = MagicMock(add_episode=add_episode)
    monkeypatch.setattr(ingest, "graph_write_lock", _graph_lock)
    monkeypatch.setattr(ingest, "get_graphiti_client", AsyncMock(return_value=client))
    monkeypatch.setattr(ingest, "ensure_indices_once", AsyncMock())
    monkeypatch.setattr(ingest, "previous_episode_uuids", AsyncMock(return_value=[]))
    monkeypatch.setattr(ingest, "_undo_extracted_retractions", AsyncMock())
    monkeypatch.setattr(ingest, "shared_memory_enabled", AsyncMock(return_value=True))
    monkeypatch.setattr(ingest, "hold_buffer_enabled", AsyncMock(return_value=False))
    group_id = f"team_{team_id}"
    payload = {
        "name": "shared",
        "episode_body": "shared fact",
        "source": EpisodeType.text,
        "source_description": "test",
        "reference_time": datetime.now(timezone.utc),
        "group_id": group_id,
        "custom_extraction_instructions": "",
        "_resource_scope": {"organization_id": org_id, "team_id": team_id},
    }

    episode = asyncio.create_task(
        ingest._process_ingestion_payload(member.user_id, group_id, payload)
    )
    removal: asyncio.Task[None] | None = None
    try:
        async with asyncio.timeout(10):
            await writing.wait()
        removal = asyncio.create_task(
            start_org_member_removal(org_id, member.user_id, owner.user_id)
        )
        # Bounded, and the episode let go before anything waits on it: a
        # removal held up by the episode then fails the test, not hangs it.
        done, _ = await asyncio.wait({removal}, timeout=10)
        removed_while_writing = removal in done and not episode.done()
        finish.set()
        async with asyncio.timeout(10):
            await episode
            await removal
    finally:
        finish.set()
        started = [task for task in (episode, removal) if task is not None]
        for task in started:
            task.cancel()
        await asyncio.gather(*started, return_exceptions=True)
    membership = await prisma.orgmember.find_unique_or_raise(
        where={"orgId_userId": {"orgId": org_id, "userId": member.user_id}}
    )

    assert {
        "removed while the episode was written": removed_while_writing,
        "membership": membership.status,
        "episode written": written,
    } == {
        "removed while the episode was written": True,
        "membership": "SUSPENDED",
        "episode written": [True],
    }
