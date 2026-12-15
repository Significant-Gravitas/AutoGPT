"""A workflow run, end to end, on an executor pod, now that the executor
takes no lease and each of its writes is checked in the call that makes it
(`backend.data.scoped_writes`).

The run is queued the way a user's is, and an executor pod runs it: a fresh
process running the executor and the database manager it calls. The test then
reads what a user would see: the run's status, the values its steps stored,
what it was billed, and, for a team-org run whose member is removed while it
runs, that nothing it wrote came after the removal. A team-org run whose org
is switched off while it runs finishes, billed for every step: a switch-off
stops what starts next (`backend.api.org_rollout.background_start_allowed`).
A run whose charge is answered and the answer lost on its way back is billed
once for that step all the same: the executor's client sends the charge
again, with the key the charge was minted with, and the ledger has it. So is
one whose output's answer is lost: each value is stored once, keyed by the
id its output was minted with.
"""

import asyncio
import os
import socket
import sys
import textwrap
from collections.abc import AsyncIterator
from typing import Any

import psutil
import pytest
import pytest_asyncio
from prisma.enums import CreditTransactionType
from prisma.models import (
    AgentGraphExecution,
    CreditTransaction,
    OrgBalance,
    OrgCreditTransaction,
)

from backend.api.request_path.conftest import Account, Accounts
from backend.blocks.basic import StoreValueBlock
from backend.blocks.time_blocks import CountdownTimerBlock
from backend.data import graph as graph_db
from backend.data.db import prisma
from backend.data.execution import (
    ExecutionStatus,
    GraphExecutionEntry,
    get_graph_execution,
)
from backend.data.org_access import forget_org_access
from backend.executor import utils as executor_utils
from backend.util.test import SpinTestServer

pytestmark = pytest.mark.asyncio(loop_scope="session")

# The pod's first call to its own database manager is refused until that
# service has started; at most 1 s between tries stops waiting soon after.
POD_RPC_RETRY_ENV = {"PYRO_CLIENT_MAX_WAIT": "1", "PYRO_CLIENT_COMM_RETRY": "600"}
STEP_COST = 7
# The node's guard checks its access every second
# (`LiveResourceAccessGuard.check_interval`), so twenty seconds gives a slow
# runner time to see the removal while the step still waits. A step the
# guard stops ends at once, so a passing run never waits this long; a run
# that nothing stops ends after it, and the test fails.
WAITING_STEP_SECONDS = 20
# The switch-off test's steps, priced at $1.20 each, and how long its second
# step waits: nothing stops it, and the switch-off, made as soon as it starts
# waiting, lands in well under a second, far inside the wait.
SWITCHED_OFF_STEP_COST = 120
SWITCH_OFF_WAIT_SECONDS = WAITING_STEP_SECONDS
# The lost-answer test's steps, priced at $1.20 each too.
KEYED_STEP_COST = 120
POD_DEADLINE = 600

EXECUTOR_POD = textwrap.dedent(
    """
    import os, sys, threading, uuid

    import httpx

    from backend.blocks._base import BlockCost, BlockCostType
    from backend.blocks.basic import StoreValueBlock
    from backend.blocks.time_blocks import CountdownTimerBlock
    from backend.data import redis_client
    from backend.data.block_cost_config import BLOCK_COSTS
    from backend.data.db_manager import DatabaseManager
    from backend.data.execution import GraphExecutionEntry
    from backend.executor.cluster_lock import ClusterLock
    from backend.executor.manager import execute_graph, init_worker

    # Each store and wait step is priced as the test says.
    if cost := os.environ.get("E2E_STEP_COST"):
        for block in (StoreValueBlock, CountdownTimerBlock):
            BLOCK_COSTS[block] = [
                BlockCost(cost_amount=int(cost), cost_type=BlockCostType.RUN)
            ]
    # The answer to the first call the test names is lost on its way back,
    # once the database manager has made the call, as a dropped connection
    # loses it: the executor's client sends the call again. Its sync client
    # makes some calls (a step's charge) and its async client others (a
    # step's outputs).
    if lose := os.environ.get("E2E_LOSE_ANSWER_TO"):
        send, lost = httpx.HTTPTransport.handle_request, []
        send_async = httpx.AsyncHTTPTransport.handle_async_request

        def losing(transport, request):
            response = send(transport, request)
            if request.url.path.endswith("/" + lose) and not lost:
                lost.append(lose)
                response.close()
                print(f"E2E lost the answer to {lose}", flush=True)
                raise httpx.ReadError("the answer was lost", request=request)
            return response

        async def losing_async(transport, request):
            response = await send_async(transport, request)
            if request.url.path.endswith("/" + lose) and not lost:
                lost.append(lose)
                await response.aclose()
                print(f"E2E lost the answer to {lose}", flush=True)
                raise httpx.ReadError("the answer was lost", request=request)
            return response

        httpx.HTTPTransport.handle_request = losing
        httpx.AsyncHTTPTransport.handle_async_request = losing_async
    entry = GraphExecutionEntry.model_validate_json(sys.stdin.read())
    with DatabaseManager():
        init_worker()
        lock = ClusterLock(
            redis=redis_client.get_redis(),
            key=f"exec_lock:{entry.graph_exec_id}",
            owner_id=f"checked-writes-e2e-{uuid.uuid4()}",
        )
        assert lock.try_acquire() == lock.owner_id
        execute_graph(entry, threading.Event(), lock)
        lock.release()
    """
)


class _Runs(Accounts):
    """Accounts, and the workflows and runs made for them; the runs, their
    charges and balances go first when the test ends."""

    def __init__(self) -> None:
        super().__init__()
        self.run_ids: list[str] = []

    async def workflow_in(
        self, account: Account, org_id: str, team_id: str, steps: list[Any]
    ) -> tuple[str, int]:
        """A workflow *account* made in the team, its *steps* (block, input)
        chained output to input, in their library."""
        nodes = [
            graph_db.Node(block_id=block.id, input_default=dict(inputs))
            for block, inputs in steps
        ]
        links = [
            graph_db.Link(
                source_id=source.id,
                sink_id=sink.id,
                source_name=_output_name(source),
                sink_name=_input_name(sink),
            )
            for source, sink in zip(nodes, nodes[1:])
        ]
        graph = await graph_db.create_graph(
            graph_db.make_graph_model(
                graph_db.Graph(
                    name="Checked writes", description="", nodes=nodes, links=links
                ),
                account.user_id,
            ),
            account.user_id,
            organization_id=org_id,
            team_id=team_id,
        )
        await prisma.libraryagent.create(
            data={
                "userId": account.user_id,
                "agentGraphId": graph.id,
                "agentGraphVersion": graph.version,
                "organizationId": org_id,
                "teamId": team_id,
            }
        )
        return graph.id, graph.version

    async def clean_up(self) -> None:
        await AgentGraphExecution.prisma().delete_many(
            where={"id": {"in": self.run_ids}}
        )
        await CreditTransaction.prisma().delete_many(
            where={"userId": {"in": self._user_ids}}
        )
        await prisma.userbalance.delete_many(where={"userId": {"in": self._user_ids}})
        # An org's ledger rows keep it from being deleted.
        await OrgCreditTransaction.prisma().delete_many(
            where={"orgId": {"in": self._org_ids}}
        )
        await OrgBalance.prisma().delete_many(where={"orgId": {"in": self._org_ids}})
        await super().clean_up()


def _output_name(node: graph_db.Node) -> str:
    return "output_message" if node.block_id == CountdownTimerBlock().id else "output"


def _input_name(node: graph_db.Node) -> str:
    return "input_message" if node.block_id == CountdownTimerBlock().id else "input"


@pytest_asyncio.fixture(loop_scope="session")
async def runs(server: SpinTestServer) -> AsyncIterator[_Runs]:
    made = _Runs()
    try:
        yield made
    finally:
        await made.clean_up()


async def test_a_personal_run_bills_each_step_and_stores_every_value(
    runs: _Runs, monkeypatch: pytest.MonkeyPatch
):
    """Three priced steps in the user's own personal org: each is charged as
    it starts, in a call that checks it, and every value is stored."""
    me = await runs.personal()
    await prisma.userbalance.upsert(
        where={"userId": me.user_id},
        data={
            "create": {"userId": me.user_id, "balance": 100},
            "update": {"balance": 100},
        },
    )
    graph_id, version = await runs.workflow_in(
        me,
        me.org_id,
        me.team_id,
        [
            (StoreValueBlock(), {"input": "a"}),
            (StoreValueBlock(), {}),
            (StoreValueBlock(), {}),
        ],
    )
    entry = await _queue(
        runs, me, me.org_id, me.team_id, graph_id, version, monkeypatch
    )

    returncode, output = await _run_on_an_executor_pod(entry, credits=True)

    run = await get_graph_execution(
        me.user_id, entry.graph_exec_id, include_node_executions=True
    )
    assert run is not None
    usage = await CreditTransaction.prisma().find_many(
        where={"userId": me.user_id, "type": CreditTransactionType.USAGE}
    )
    assert {
        "exit": returncode,
        "status": run.status,
        "stored": [node.output_data.get("output") for node in run.node_executions],
        "charges": sorted(row.amount for row in usage),
    } == {
        "exit": 0,
        "status": ExecutionStatus.COMPLETED,
        "stored": [["a"], ["a"], ["a"]],
        "charges": [-STEP_COST] * 3,
    }, output[
        -6000:
    ]


async def test_a_member_removed_mid_run_stops_it_and_nothing_it_writes_comes_after(
    runs: _Runs, monkeypatch: pytest.MonkeyPatch
):
    """A team-org member's three-step run; the member is removed while the
    second step waits. That step is stopped, ending TERMINATED, a close-out
    written after the removal, and the third never runs. No output of the run
    is newer than the removal, and the run ends TERMINATED: it reads its
    access once more after its last step, with AutoMod off, as here, too."""
    owner, member = await runs.personal(), await runs.personal()
    org_id, team_id = await runs.team_org(owner)
    await runs.join(member, org_id, team_id)
    graph_id, version = await runs.workflow_in(
        member,
        org_id,
        team_id,
        [
            (StoreValueBlock(), {"input": "before"}),
            (CountdownTimerBlock(), {"seconds": WAITING_STEP_SECONDS}),
            (StoreValueBlock(), {}),
        ],
    )
    entry = await _queue(runs, member, org_id, team_id, graph_id, version, monkeypatch)

    pod = asyncio.create_task(_run_on_an_executor_pod(entry, credits=False))
    try:
        await _step_running(entry.graph_exec_id, CountdownTimerBlock().id)
        # Both sides of the comparison below are the database's clock: the
        # removal's time is read in the statement that removes, and an
        # output's `time` is its column's default (`CURRENT_TIMESTAMP`), the
        # start of the statement that inserts it, not a time the pod sends.
        (removal,) = await prisma.query_raw(
            """
            UPDATE "OrgMember"
            SET "status" = 'SUSPENDED', "updatedAt" = now()
            WHERE "orgId" = $1 AND "userId" = $2
            RETURNING now()::text AS at
            """,
            org_id,
            member.user_id,
        )
        returncode, output = await asyncio.wait_for(pod, POD_DEADLINE)
    finally:
        if not pod.done():
            pod.cancel()
            await asyncio.gather(pod, return_exceptions=True)

    run = await get_graph_execution(
        member.user_id, entry.graph_exec_id, include_node_executions=True
    )
    assert run is not None
    late = await prisma.query_raw(
        """
        SELECT o."name"
        FROM "AgentNodeExecutionInputOutput" o
        JOIN "AgentNodeExecution" n ON n."id" = o."referencedByOutputExecId"
        WHERE n."agentGraphExecutionId" = $1
          AND o."time" > ($2::timestamptz AT TIME ZONE 'UTC')
        """,
        entry.graph_exec_id,
        removal["at"],
    )
    assert {
        "exit": returncode,
        "status": run.status,
        "steps": sorted(
            (_step_name(node.block_id), node.status) for node in run.node_executions
        ),
        "stored": [
            node.output_data.get("output")
            for node in run.node_executions
            if node.block_id == StoreValueBlock().id
        ],
        "outputs after the removal": late,
    } == {
        "exit": 0,
        "status": ExecutionStatus.TERMINATED,
        "steps": [
            ("store", ExecutionStatus.COMPLETED),
            ("wait", ExecutionStatus.TERMINATED),
        ],
        "stored": [["before"]],
        "outputs after the removal": [],
    }, output[
        -6000:
    ]


async def test_an_org_switched_off_mid_run_lets_the_run_finish_and_bills_each_step(
    runs: _Runs, monkeypatch: pytest.MonkeyPatch
):
    """A team-org member's three-step run, each step priced at $1.20 (120
    credits), in an org switched on, and the member has organizations no
    other way. The org is switched off while the second step waits. A
    switch-off stops what starts next, not what is running: the run
    finishes, every step is billed, $3.60 in all, every value is stored, and
    none of its writes is refused."""
    owner, member = await runs.personal(), await runs.personal()
    org_id, team_id = await runs.team_org(owner)
    await runs.join(member, org_id, team_id)
    await prisma.organizationaccess.create(
        data={"organizationId": org_id, "grantedByUserId": owner.user_id}
    )
    await OrgBalance.prisma().upsert(
        where={"orgId": org_id},
        data={
            "create": {"orgId": org_id, "balance": 1000},
            "update": {"balance": 1000},
        },
    )
    graph_id, version = await runs.workflow_in(
        member,
        org_id,
        team_id,
        [
            (StoreValueBlock(), {"input": "a"}),
            (CountdownTimerBlock(), {"seconds": SWITCH_OFF_WAIT_SECONDS}),
            (StoreValueBlock(), {}),
        ],
    )
    entry = await _queue(runs, member, org_id, team_id, graph_id, version, monkeypatch)

    pod = asyncio.create_task(
        _run_on_an_executor_pod(entry, credits=True, step_cost=SWITCHED_OFF_STEP_COST)
    )
    try:
        await _step_running(entry.graph_exec_id, CountdownTimerBlock().id)
        await prisma.organizationaccess.delete_many(where={"organizationId": org_id})
        forget_org_access(member.user_id)
        still_waiting = await _step_is_running(
            entry.graph_exec_id, CountdownTimerBlock().id
        )
        returncode, output = await asyncio.wait_for(pod, POD_DEADLINE)
    finally:
        if not pod.done():
            pod.cancel()
            await asyncio.gather(pod, return_exceptions=True)

    run = await get_graph_execution(
        member.user_id, entry.graph_exec_id, include_node_executions=True
    )
    assert run is not None
    charges = await OrgCreditTransaction.prisma().find_many(
        where={"orgId": org_id, "type": CreditTransactionType.USAGE}
    )
    assert {
        "switched off while the step waited": still_waiting,
        "exit": returncode,
        "status": run.status,
        "steps": sorted(
            (_step_name(node.block_id), node.status) for node in run.node_executions
        ),
        "stored": [
            node.output_data.get("output")
            for node in run.node_executions
            if node.block_id == StoreValueBlock().id
        ],
        "charges": sorted(row.amount for row in charges),
    } == {
        "switched off while the step waited": True,
        "exit": 0,
        "status": ExecutionStatus.COMPLETED,
        "steps": [
            ("store", ExecutionStatus.COMPLETED),
            ("store", ExecutionStatus.COMPLETED),
            ("wait", ExecutionStatus.COMPLETED),
        ],
        "stored": [["a"], ["a"]],
        "charges": [-SWITCHED_OFF_STEP_COST] * 3,
    }, output[
        -6000:
    ]


async def test_a_run_whose_charge_answer_is_lost_bills_each_step_once(
    runs: _Runs, monkeypatch: pytest.MonkeyPatch
):
    """A team-org member's three-step run, each step priced at $1.20 (120
    credits). The answer to the first step's charge is lost on its way back
    to the executor, once the database manager has debited it, so the
    executor's client sends the charge again. The resend carries the key the
    charge was minted with, and the org's ledger has it: the run completes,
    billed $3.60 in all, one charge per step."""
    owner, member = await runs.personal(), await runs.personal()
    org_id, team_id = await runs.team_org(owner)
    await runs.join(member, org_id, team_id)
    await OrgBalance.prisma().upsert(
        where={"orgId": org_id},
        data={
            "create": {"orgId": org_id, "balance": 1000},
            "update": {"balance": 1000},
        },
    )
    graph_id, version = await runs.workflow_in(
        member,
        org_id,
        team_id,
        [
            (StoreValueBlock(), {"input": "a"}),
            (StoreValueBlock(), {}),
            (StoreValueBlock(), {}),
        ],
    )
    entry = await _queue(runs, member, org_id, team_id, graph_id, version, monkeypatch)

    returncode, output = await _run_on_an_executor_pod(
        entry,
        credits=True,
        step_cost=KEYED_STEP_COST,
        lose_the_answer_to="spend_org_credits",
    )

    run = await get_graph_execution(
        member.user_id, entry.graph_exec_id, include_node_executions=True
    )
    assert run is not None
    charges = await OrgCreditTransaction.prisma().find_many(
        where={"orgId": org_id, "type": CreditTransactionType.USAGE}
    )
    balance = await OrgBalance.prisma().find_unique_or_raise(where={"orgId": org_id})
    assert {
        "an answer was lost": "E2E lost the answer to spend_org_credits" in output,
        "exit": returncode,
        "status": run.status,
        "charges": sorted(row.amount for row in charges),
        "balance": balance.balance,
    } == {
        "an answer was lost": True,
        "exit": 0,
        "status": ExecutionStatus.COMPLETED,
        "charges": [-KEYED_STEP_COST] * 3,
        "balance": 1000 - 3 * KEYED_STEP_COST,
    }, output[
        -6000:
    ]


async def test_a_run_whose_output_answer_is_lost_stores_each_value_once(
    runs: _Runs, monkeypatch: pytest.MonkeyPatch
):
    """A three-step run in the user's own personal org. The answer to the
    first step's output is lost on its way back to the executor, once the
    database manager has stored it, so the executor's client sends the
    output again. The resend carries the id the output was minted with: the
    run completes with each step's value stored once."""
    me = await runs.personal()
    graph_id, version = await runs.workflow_in(
        me,
        me.org_id,
        me.team_id,
        [
            (StoreValueBlock(), {"input": "a"}),
            (StoreValueBlock(), {}),
            (StoreValueBlock(), {}),
        ],
    )
    entry = await _queue(
        runs, me, me.org_id, me.team_id, graph_id, version, monkeypatch
    )

    returncode, output = await _run_on_an_executor_pod(
        entry, credits=False, lose_the_answer_to="upsert_execution_output"
    )

    run = await get_graph_execution(
        me.user_id, entry.graph_exec_id, include_node_executions=True
    )
    assert run is not None
    assert {
        "an answer was lost": "E2E lost the answer to upsert_execution_output"
        in output,
        "exit": returncode,
        "status": run.status,
        "stored": [node.output_data.get("output") for node in run.node_executions],
    } == {
        "an answer was lost": True,
        "exit": 0,
        "status": ExecutionStatus.COMPLETED,
        "stored": [["a"], ["a"], ["a"]],
    }, output[
        -6000:
    ]


def _step_name(block_id: str) -> str:
    return "wait" if block_id == CountdownTimerBlock().id else "store"


async def _queue(
    runs: _Runs,
    account: Account,
    org_id: str,
    team_id: str,
    graph_id: str,
    version: int,
    monkeypatch: pytest.MonkeyPatch,
) -> GraphExecutionEntry:
    """Queue the run the way the API does and return the message the
    executor would get. The shared test server's executor would take it off
    the queue, so it is taken here and handed to this test's pod instead."""
    queued: list[str] = []

    class _Queue:
        async def publish_message(self, *, message: str, **_: object) -> None:
            queued.append(message)

    async def _execution_queue() -> _Queue:
        return _Queue()

    monkeypatch.setattr(executor_utils, "get_async_execution_queue", _execution_queue)
    await executor_utils.add_graph_execution(
        graph_id=graph_id,
        user_id=account.user_id,
        graph_version=version,
        inputs={},
        organization_id=org_id,
        team_id=team_id,
    )
    (message,) = queued
    entry = GraphExecutionEntry.model_validate_json(message)
    runs.run_ids.append(entry.graph_exec_id)
    return entry


async def _step_running(graph_exec_id: str, block_id: str) -> None:
    """Return once the run's step of *block_id* is running."""
    async with asyncio.timeout(POD_DEADLINE):
        while not await _step_is_running(graph_exec_id, block_id):
            await asyncio.sleep(0.2)


async def _step_is_running(graph_exec_id: str, block_id: str) -> bool:
    return (
        await prisma.agentnodeexecution.find_first(
            where={
                "agentGraphExecutionId": graph_exec_id,
                "Node": {"is": {"agentBlockId": block_id}},
                "executionStatus": ExecutionStatus.RUNNING,
            }
        )
        is not None
    )


async def _run_on_an_executor_pod(
    entry: GraphExecutionEntry,
    *,
    credits: bool,
    step_cost: int = STEP_COST,
    lose_the_answer_to: str | None = None,
) -> tuple[int, str]:
    """Run the queued run on a fresh executor pod with its own database
    manager, with credits on or off and its steps at *step_cost*. The answer
    to the pod's first call of *lose_the_answer_to*, if named, is lost on its
    way back."""
    env = {
        **os.environ,
        **POD_RPC_RETRY_ENV,
        "DATABASE_API_PORT": str(_free_port()),
        "ENABLE_CREDIT": "true" if credits else "false",
        "E2E_STEP_COST": str(step_cost),
        **({"E2E_LOSE_ANSWER_TO": lose_the_answer_to} if lose_the_answer_to else {}),
    }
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
        output, _ = await asyncio.wait_for(
            pod.communicate(entry.model_dump_json().encode()), POD_DEADLINE
        )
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
