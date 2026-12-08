"""A node's dispatch lease reaches a release whether or not its run began
(`backend.executor.dispatch_lease`)."""

import asyncio
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.data.execution import ExecutionContext, NodeExecutionEntry
from backend.data.model import GraphExecutionStats
from backend.executor import dispatch_lease, manager
from backend.executor.dispatch_lease import DispatchLease
from backend.executor.manager import ExecutionProcessor


class _NodeReadStopped(Exception):
    pass


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "steps_before_stop",
    [0, 1],
    ids=["stopped before its task began", "stopped before its run began"],
)
async def test_a_node_stopped_before_its_run_began_releases_its_dispatch_lease(
    steps_before_stop: int,
):
    """A stop that cancels a node before its run begins skips the run's whole
    body, the release in its `finally` included, so the end of the node's
    future releases the lease instead."""
    client = _client()
    lease = DispatchLease("lease-1", asyncio.get_running_loop())

    with _patched(client):
        node = asyncio.ensure_future(_on_node_execution(lease))
        node.add_done_callback(lease.release_unclaimed)
        for _ in range(steps_before_stop):
            await asyncio.sleep(0)
        node.cancel()
        await asyncio.gather(node, return_exceptions=True)
        await _until(lambda: client.release_live_resource_lease.await_count > 0)

    client.release_live_resource_lease.assert_awaited_once_with("lease-1")
    client.has_live_resource_access.assert_not_awaited()
    assert lease.claim() is None


@pytest.mark.asyncio
async def test_a_run_that_began_releases_its_dispatch_lease_itself_and_only_once():
    """A run that began claims the lease and releases it once it has checked
    the user's access, before it reads its node; the end of its future then
    releases nothing more."""
    client = _client()
    released_before_read: list[int] = []

    async def read_node(*_args):
        released_before_read.append(client.release_live_resource_lease.await_count)
        raise _NodeReadStopped

    client.get_node = AsyncMock(side_effect=read_node)
    lease = DispatchLease("lease-1", asyncio.get_running_loop())

    with _patched(client):
        node = asyncio.ensure_future(_on_node_execution(lease))
        node.add_done_callback(lease.release_unclaimed)
        await asyncio.wait_for(node, 5)
        for _ in range(10):
            await asyncio.sleep(0)

    assert released_before_read == [1]
    client.release_live_resource_lease.assert_awaited_once_with("lease-1")


def _client() -> MagicMock:
    client = MagicMock()
    client.has_live_resource_access = AsyncMock(return_value=True)
    client.release_live_resource_lease = AsyncMock(return_value=True)
    return client


@contextmanager
def _patched(client: MagicMock) -> Iterator[None]:
    with (
        patch.object(manager, "get_block", return_value=None),
        patch.object(manager, "get_db_async_client", return_value=client),
        patch.object(
            dispatch_lease, "get_database_manager_async_client", return_value=client
        ),
    ):
        yield


def _on_node_execution(lease: DispatchLease):
    return ExecutionProcessor().on_node_execution(
        node_exec=NodeExecutionEntry(
            user_id="user-1",
            graph_exec_id="exec-1",
            graph_id="graph-1",
            graph_version=1,
            node_exec_id="node-exec-1",
            node_id="node-1",
            block_id="block-1",
            inputs={},
            execution_context=ExecutionContext(
                organization_id="org-1", team_id="team-1"
            ),
        ),
        node_exec_progress=MagicMock(),
        nodes_input_masks=None,
        graph_stats_pair=(GraphExecutionStats(), threading.Lock()),
        dispatch_lease=lease,
    )


async def _until(condition) -> None:
    for _ in range(200):
        if condition():
            return
        await asyncio.sleep(0)
    raise AssertionError("condition never held")
