"""A personal workflow run, end to end, on an executor pod in Kubernetes whose
database manager has no pod address to route leases by: how a deployment
stands the day this code reaches it, until its chart sets the address.

The run goes the way a user's does: the workflow is saved and started through
the handlers the API uses, and an executor pod runs it. The pod is a fresh
process, configured from its environment like a deployed one, running the
executor and the database manager it takes its leases from. With
``LIVE_LEASES=off``, or ``team_orgs`` (the run is in the user's personal org),
the run completes. With ``LIVE_LEASES=all``, which holds every lease, the
database manager refuses the run's first lease, and the run never completes.
The test reads what a user sees afterwards: the run's status and the value its
last step stored.
"""

import asyncio
import os
import socket
import sys
import textwrap
from uuid import uuid4

import psutil
import pytest

from backend.api.model import CreateGraph
from backend.blocks.basic import StoreValueBlock
from backend.data.execution import (
    ExecutionStatus,
    GraphExecutionEntry,
    get_graph_execution,
)
from backend.data.lease_holder import LEASE_HOST_ENV
from backend.data.user import get_or_create_user
from backend.executor import utils as executor_utils
from backend.usecases.sample import create_test_graph
from backend.util.test import SpinTestServer

INPUTS = {"input_1": "Hello", "input_2": "World"}
STORED = "Hello, World!!!"
# The pod's first call to its own database manager is refused until that
# service has started; at most 1 s between tries stops waiting soon after.
POD_RPC_RETRY_ENV = {"PYRO_CLIENT_MAX_WAIT": "1", "PYRO_CLIENT_COMM_RETRY": "600"}

EXECUTOR_POD = textwrap.dedent(
    """
    import sys, threading, uuid

    from backend.data import redis_client
    from backend.data.db_manager import DatabaseManager
    from backend.data.execution import GraphExecutionEntry
    from backend.executor.cluster_lock import ClusterLock
    from backend.executor.manager import execute_graph, init_worker

    entry = GraphExecutionEntry.model_validate_json(sys.stdin.read())
    with DatabaseManager():
        init_worker()
        lock = ClusterLock(
            redis=redis_client.get_redis(),
            key=f"exec_lock:{entry.graph_exec_id}",
            owner_id=f"lease-switch-e2e-{uuid.uuid4()}",
        )
        assert lock.try_acquire() == lock.owner_id
        execute_graph(entry, threading.Event(), lock)
        lock.release()
    """
)


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    ("live_leases", "completes"),
    [("off", True), ("team_orgs", True), ("all", False)],
    ids=["leases-off", "team-org-leases-only", "every-lease-held"],
)
async def test_a_personal_workflow_run_on_a_pod_without_an_address(
    server: SpinTestServer,
    monkeypatch: pytest.MonkeyPatch,
    live_leases: str,
    completes: bool,
):
    user = await get_or_create_user(
        {
            "sub": str(uuid4()),
            "email": f"lease-switch-e2e-{uuid4()}@example.com",
            "name": "Lease Switch E2E",
        }
    )
    graph = await server.agent_server.test_create_graph(
        CreateGraph(graph=create_test_graph()), user.id
    )
    run_entry = await _start_run(graph.id, graph.version, user.id, monkeypatch)
    entry = GraphExecutionEntry.model_validate_json(run_entry)
    # A personal run is in the user's own org, so it takes leases there.
    assert entry.execution_context.organization_id is not None

    returncode, output = await _run_on_an_executor_pod(run_entry, live_leases)

    run = await get_graph_execution(
        user.id, entry.graph_exec_id, include_node_executions=True
    )
    assert run is not None
    stored = [
        node.output_data.get("output")
        for node in run.node_executions
        if node.block_id == StoreValueBlock().id
    ]
    if completes:
        assert returncode == 0, output[-6000:]
        assert run.status == ExecutionStatus.COMPLETED, output[-6000:]
        assert stored == [[STORED]]
    else:
        assert run.status != ExecutionStatus.COMPLETED
        assert stored != [[STORED]]
        # Stopped by the refusal, not by anything else.
        assert "refusing leases" in output, output[-6000:]


async def _start_run(
    graph_id: str, graph_version: int, user_id: str, monkeypatch: pytest.MonkeyPatch
) -> str:
    """Start the run and return the queued message the executor would get.

    The shared test server's executor would take the run off the queue, so it
    is taken here and handed to this test's pod instead."""
    queued: list[str] = []

    class _Queue:
        async def publish_message(self, *, message: str, **_: object) -> None:
            queued.append(message)

    async def _execution_queue() -> _Queue:
        return _Queue()

    monkeypatch.setattr(executor_utils, "get_async_execution_queue", _execution_queue)
    await executor_utils.add_graph_execution(
        graph_id=graph_id, user_id=user_id, graph_version=graph_version, inputs=INPUTS
    )
    (message,) = queued
    return message


async def _run_on_an_executor_pod(run_entry: str, live_leases: str) -> tuple[int, str]:
    """Run the queued run on a pod in Kubernetes whose deployment sets no pod
    address; its executor and database manager both read ``live_leases``."""
    env = {
        **os.environ,
        **POD_RPC_RETRY_ENV,
        "DATABASE_API_PORT": str(_free_port()),
        "KUBERNETES_SERVICE_HOST": "10.0.0.1",
        "LIVE_LEASES": live_leases,
    }
    env.pop(LEASE_HOST_ENV, None)
    pod = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        EXECUTOR_POD,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        env=env,
    )
    try:
        output, _ = await asyncio.wait_for(pod.communicate(run_entry.encode()), 600)
    except BaseException:
        # A run that hangs or is cancelled must not outlive the test, and
        # neither must the database manager the pod started, a grandchild
        # through multiprocessing.
        if pod.returncode is None:
            _kill_process_tree(pod.pid)
            await pod.wait()
        raise
    assert pod.returncode is not None
    return pod.returncode, output.decode(errors="replace")


def _kill_process_tree(pid: int) -> None:
    try:
        root = psutil.Process(pid)
        # Collected before any kill: a killed parent's children are reparented
        # and no longer found under it.
        processes = [root, *root.children(recursive=True)]
    except psutil.NoSuchProcess:
        return
    for process in processes:
        try:
            process.kill()
        except psutil.NoSuchProcess:
            pass


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]
