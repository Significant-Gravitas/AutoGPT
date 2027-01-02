"""A retry key on an MCP `run_agent` call: one run however often it's sent."""

import asyncio
import json
from itertools import count
from types import SimpleNamespace
from typing import Any
from unittest import mock

import anyio
import pytest
import pytest_mock
from fastapi import HTTPException
from mcp.client import Client
from mcp.server.mcpserver import MCPServer
from mcp.shared.inbound import (
    MCP_METHOD_HEADER,
    MCP_NAME_HEADER,
    MCP_PROTOCOL_VERSION_HEADER,
)
from mcp.types import CLIENT_CAPABILITIES_META_KEY, PROTOCOL_VERSION_META_KEY
from mcp.types.version import LATEST_HANDSHAKE_VERSION, LATEST_MODERN_VERSION
from prisma.enums import APIKeyPermission
from prisma.models import Organization
from starlette.types import Message

from backend.api.external.v2 import idempotency as idempotency_store
from backend.api.external.v2.mcp_calls import RETRY_KEY, TOOL_LIMITERS
from backend.api.external.v2.mcp_server import (
    MCPMount,
    TenantedAccessToken,
    create_mcp_server,
)
from backend.copilot.tools import TOOL_REGISTRY
from backend.copilot.tools._test_data import setup_test_data
from backend.copilot.tools.models import (
    AgentDetails,
    AgentDetailsResponse,
    ErrorResponse,
    ExecutionStartedResponse,
)
from backend.data import onboarding as onboarding_db
from backend.data.execution import ExecutionStatus
from backend.data.org_migration import ensure_personal_org
from backend.executor.run_started import report_started_run

# Re-exported so pytest finds the session-scoped fixture of a user in the DB.
setup_test_data = setup_test_data

RUN = {"library_agent_id": "agent-1", "inputs": {"topic": "mail"}}
RUN_SCOPES = [APIKeyPermission.RUN_AGENT, APIKeyPermission.WRITE_SCHEDULE]
TOKEN = TenantedAccessToken(
    token="agpt_test",
    client_id="user-1",
    scopes=[s.value for s in RUN_SCOPES],
    organization_id="org-1",
    team_id="team-1",
)


async def _call(arguments: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Call `run_agent` over MCP: whether it failed, and the JSON it answered."""
    async with Client(create_mcp_server()) as client:
        reply = await client.call_tool("run_agent", arguments)
    text = reply.content[0].text
    try:
        return reply.is_error, json.loads(text)
    except ValueError:
        return reply.is_error, {"text": text}


@pytest.fixture(autouse=True)
def granted_tool_access(mocker: pytest_mock.MockFixture) -> None:
    """A tool checks its organization's live access, a read of the membership
    tables; every call here is in a scope it may act in."""
    scope_db = mock.MagicMock(
        has_live_resource_access=mock.AsyncMock(return_value=True)
    )
    mocker.patch("backend.copilot.tools.base.credit_db", return_value=scope_db)


@pytest.fixture
def key_store(mocker: pytest_mock.MockFixture) -> dict[str, str]:
    """The idempotency key store REST shares, kept in memory."""
    store: dict[str, str] = {}

    async def set_(name: str, value: str, nx: bool = False, ex: int = 0) -> bool:
        if nx and name in store:
            return False
        store[name] = value
        return True

    async def delete(name: str) -> None:
        store.pop(name, None)

    mocker.patch(
        "backend.api.external.v2.idempotency.get_redis_async",
        new_callable=mock.AsyncMock,
        return_value=mock.Mock(
            set=mock.AsyncMock(side_effect=set_),
            get=mock.AsyncMock(side_effect=store.get),
            delete=mock.AsyncMock(side_effect=delete),
        ),
    )
    return store


@pytest.fixture
def tool(mocker: pytest_mock.MockFixture, key_store: dict[str, str]) -> mock.AsyncMock:
    """`run_agent` behind a caller who may run it, starting a new run each time;
    a retried call reads the first run back as still running."""
    mocker.patch(
        "backend.api.external.v2.mcp_server.get_access_token", return_value=TOKEN
    )
    mocker.patch(
        "backend.api.external.v2.mcp_server.check_ids_in_tenant",
        new_callable=mock.AsyncMock,
    )
    for limiter in TOOL_LIMITERS.values():
        mocker.patch.object(limiter, "check", new_callable=mock.AsyncMock)
    mocker.patch(
        "backend.api.external.v2.mcp_calls.get_credit_model",
        new_callable=mock.AsyncMock,
        return_value=mock.Mock(get_credits=mock.AsyncMock(return_value=100)),
    )
    mocker.patch(
        "backend.api.external.v2.mcp_idempotency.execution_db.get_graph_execution",
        new_callable=mock.AsyncMock,
        side_effect=lambda **kw: SimpleNamespace(
            graph_id="graph-1", status=ExecutionStatus.RUNNING
        ),
    )
    mocker.patch(
        "backend.api.external.v2.mcp_idempotency.library_db"
        ".get_library_agent_by_graph_id",
        new_callable=mock.AsyncMock,
        return_value=SimpleNamespace(
            id="agent-1", name="Mail digest", organization_id="org-1"
        ),
    )
    runs = count(1)

    async def start(*_args: Any, **_kwargs: Any) -> ExecutionStartedResponse:
        run_id = f"run-{next(runs)}"
        # As `add_graph_execution` does once the run is on the queue.
        await report_started_run(run_id)
        return ExecutionStartedResponse(
            message="Started",
            execution_id=run_id,
            graph_id="graph-1",
            graph_name="Mail digest",
            session_id=None,
        )

    return mocker.patch.object(
        type(TOOL_REGISTRY["run_agent"]),
        "_execute",
        new_callable=mock.AsyncMock,
        side_effect=start,
    )


async def test_a_retried_call_with_the_same_key_starts_one_run(
    tool: mock.AsyncMock,
):
    """The retry a client sends after a timeout gets the first run back, with
    matching structuredContent on both the initial call and the replay."""
    async with Client(create_mcp_server()) as client:
        first_result = await client.call_tool("run_agent", {**RUN, RETRY_KEY: "k-1"})
        retry_result = await client.call_tool("run_agent", {**RUN, RETRY_KEY: "k-1"})

    assert tool.await_count == 1
    assert not first_result.is_error and not retry_result.is_error
    first = json.loads(first_result.content[0].text)
    retry = json.loads(retry_result.content[0].text)
    assert first_result.structured_content == first
    assert retry_result.structured_content == retry
    assert first["type"] == retry["type"] == "execution_started"
    assert retry["execution_id"] == first["execution_id"] == "run-1"
    # The run as it is now, not as the first answer had it.
    assert retry["status"] == ExecutionStatus.RUNNING.value
    assert retry["library_agent_id"] == "agent-1"
    assert "session_id" not in retry


async def test_calls_without_a_key_or_with_new_keys_each_start_a_run(
    tool: mock.AsyncMock, key_store: dict[str, str]
):
    await _call(RUN)
    await _call(RUN)
    await _call({**RUN, RETRY_KEY: "k-1"})
    await _call({**RUN, RETRY_KEY: "k-2"})
    # A blank key is no key.
    await _call({**RUN, RETRY_KEY: "  "})

    assert tool.await_count == 5
    assert len(key_store) == 2


async def test_a_retry_while_the_first_call_still_runs_is_refused(
    tool: mock.AsyncMock,
):
    """There is no run to hand back yet, and starting one would be a second."""
    held, release = asyncio.Event(), asyncio.Event()
    starts = tool.side_effect

    async def start_slowly(*args: Any, **kwargs: Any) -> ExecutionStartedResponse:
        held.set()
        await release.wait()
        return await starts(*args, **kwargs)

    tool.side_effect = start_slowly
    first = asyncio.create_task(_call({**RUN, RETRY_KEY: "k-1"}))
    try:
        async with asyncio.timeout(30):
            await held.wait()
            failed, retry = await _call({**RUN, RETRY_KEY: "k-1"})
    finally:
        # Every way out lets the first call finish, so no request outlives the test.
        release.set()
        async with asyncio.timeout(30):
            first_failed, started = await first

    assert failed
    assert retry["type"] == "error"
    assert retry["error"] == "idempotency_key_in_flight"
    assert not first_failed and started["execution_id"] == "run-1"
    assert tool.await_count == 1


async def test_a_key_sent_again_with_other_arguments_is_refused(
    tool: mock.AsyncMock,
):
    """A key is bound to the call it came with, never a replay of another."""
    await _call({**RUN, RETRY_KEY: "k-1"})

    failed, reply = await _call(
        {**RUN, "inputs": {"topic": "calendar"}, RETRY_KEY: "k-1"}
    )

    assert failed
    assert reply["error"] == "idempotency_key_reused"
    assert tool.await_count == 1


def _missing_inputs(**_kwargs: Any) -> AgentDetailsResponse:
    return AgentDetailsResponse(
        message="Send the inputs",
        agent=AgentDetails(id="agent-1", name="Mail digest", description=""),
        session_id=None,
    )


def _failed(**_kwargs: Any) -> ErrorResponse:
    return ErrorResponse(message="Workflow not found", session_id=None)


@pytest.mark.parametrize("first_answer", [_missing_inputs, _failed])
async def test_a_call_that_started_no_run_frees_its_key(
    tool: mock.AsyncMock, key_store: dict[str, str], first_answer
):
    """Fixed and sent again under the same key, the call runs, and its run
    holds the key."""
    starts = tool.side_effect
    calls = count()

    async def first_then_start(*args: Any, **kwargs: Any) -> Any:
        if next(calls) == 0:
            return first_answer()
        return await starts(*args, **kwargs)

    tool.side_effect = first_then_start

    await _call({**RUN, "inputs": {}, RETRY_KEY: "k-1"})
    assert key_store == {}
    failed, reply = await _call({**RUN, RETRY_KEY: "k-1"})

    assert not failed
    assert reply["type"] == "execution_started"
    assert tool.await_count == 2
    assert [json.loads(v)["run"] for v in key_store.values()] == [reply["execution_id"]]


async def test_a_call_refused_before_the_tool_frees_its_key(
    tool: mock.AsyncMock, key_store: dict[str, str], mocker: pytest_mock.MockFixture
):
    limiter = mocker.patch.object(
        TOOL_LIMITERS["run_agent"],
        "check",
        new_callable=mock.AsyncMock,
        side_effect=[
            HTTPException(status_code=429, detail="Rate limit exceeded"),
            None,
        ],
    )

    failed, reply = await _call({**RUN, RETRY_KEY: "k-1"})
    assert failed and "Rate limit exceeded" in reply["text"]
    assert key_store == {}
    retry_failed, retry = await _call({**RUN, RETRY_KEY: "k-1"})

    assert not retry_failed and retry["execution_id"] == "run-1"
    assert limiter.await_count == 2
    assert tool.await_count == 1


async def test_a_schedule_takes_no_key(tool: mock.AsyncMock, key_store: dict[str, str]):
    """Scheduling the same thing again already returns the existing schedule."""
    schedule = {**RUN, "schedule_name": "Daily", "cron": "0 9 * * *"}

    await _call({**schedule, RETRY_KEY: "k-1"})
    await _call({**schedule, RETRY_KEY: "k-1"})

    assert key_store == {}
    assert tool.await_count == 2


async def test_a_key_the_store_cannot_claim_starts_nothing(
    tool: mock.AsyncMock, mocker: pytest_mock.MockFixture
):
    """Running anyway would make the retry the key was sent for a second run."""
    mocker.patch(
        "backend.api.external.v2.idempotency.get_redis_async",
        new_callable=mock.AsyncMock,
        side_effect=ConnectionError("redis down"),
    )

    failed, reply = await _call({**RUN, RETRY_KEY: "k-1"})

    assert failed
    assert reply["error"] == "idempotency_unavailable"
    tool.assert_not_awaited()


@pytest.mark.parametrize("key", [7, "k" * 256])
async def test_a_key_that_is_not_a_short_string_is_refused(
    tool: mock.AsyncMock, key: Any
):
    failed, reply = await _call({**RUN, RETRY_KEY: key})

    assert failed and reply["error"] == "idempotency_key_invalid"
    assert "must be a string" in reply["message"]
    tool.assert_not_awaited()


async def test_a_caller_without_permission_hears_that_before_a_bad_key(
    tool: mock.AsyncMock, mocker: pytest_mock.MockFixture
):
    mocker.patch(
        "backend.api.external.v2.mcp_server.get_access_token",
        return_value=TenantedAccessToken(
            token="agpt_test",
            client_id="user-1",
            scopes=[],
            organization_id="org-1",
            team_id="team-1",
        ),
    )

    failed, reply = await _call({**RUN, RETRY_KEY: 7})

    assert failed and "Missing required permission" in reply["text"]
    tool.assert_not_awaited()


async def test_only_run_agents_mcp_schema_offers_the_key():
    """Otto's own schema doesn't: its turns aren't retried by an HTTP client."""
    listed = {t.name: t for t in await MCPServer.list_tools(create_mcp_server())}

    offering = [
        n for n, t in listed.items() if RETRY_KEY in t.input_schema["properties"]
    ]
    assert offering == ["run_agent"]
    assert RETRY_KEY not in TOOL_REGISTRY["run_agent"].parameters["properties"]


async def _queue_then_answer_an_error(*_args: Any, **_kwargs: Any) -> ErrorResponse:
    """A run queued, then a later step failed, as a preset that can't be saved."""
    await report_started_run("run-queued")
    return ErrorResponse(message="An unexpected error occurred", session_id=None)


async def _queue_then_raise(*_args: Any, **_kwargs: Any) -> ExecutionStartedResponse:
    await report_started_run("run-queued")
    raise RuntimeError("the preset could not be saved")


@pytest.mark.parametrize(
    "first_call",
    [_queue_then_answer_an_error, _queue_then_raise],
    ids=["error-reply", "exception"],
)
async def test_a_call_that_fails_after_queueing_its_run_keeps_its_key(
    tool: mock.AsyncMock, first_call
):
    """Its retry gets the queued run back: starting another would charge twice."""
    tool.side_effect = first_call

    first_failed, _ = await _call({**RUN, RETRY_KEY: "k-1"})
    retry_failed, retry = await _call({**RUN, RETRY_KEY: "k-1"})

    assert first_failed
    assert not retry_failed and retry["execution_id"] == "run-queued"
    assert tool.await_count == 1


async def test_a_call_cancelled_after_queueing_its_run_keeps_its_key(
    tool: mock.AsyncMock,
):
    """A client that hangs up once the run is queued gets that run on retry."""
    starts = tool.side_effect
    calls: list[str] = []
    queued = asyncio.Event()

    async def queue_then_hang(*args: Any, **kwargs: Any) -> ExecutionStartedResponse:
        calls.append("call")
        if len(calls) > 1:
            return await starts(*args, **kwargs)
        await report_started_run("run-queued")
        queued.set()
        await asyncio.Event().wait()  # the client hangs up while this waits
        raise AssertionError("the call should have been cancelled")

    tool.side_effect = queue_then_hang
    first = asyncio.create_task(_call({**RUN, RETRY_KEY: "k-1"}))
    try:
        async with asyncio.timeout(30):
            await queued.wait()
    finally:
        first.cancel()
        await asyncio.wait([first], timeout=30)
    async with asyncio.timeout(30):
        retry_failed, retry = await _call({**RUN, RETRY_KEY: "k-1"})

    assert first.done()
    assert not retry_failed and retry["execution_id"] == "run-queued"
    assert calls == ["call"]


@pytest.mark.parametrize(
    "era",
    [LATEST_MODERN_VERSION, LATEST_HANDSHAKE_VERSION],
    ids=["2026-07-28", "handshake"],
)
@pytest.mark.parametrize(
    "sent",
    [{RETRY_KEY: "k-1"}, {}, {"cron": "0 9 * * *", "schedule_name": "Daily"}],
    ids=["run-with-key", "run", "schedule"],
)
async def test_a_call_whose_client_hangs_up_midway_still_finishes(
    tool: mock.AsyncMock,
    mocker: pytest_mock.MockFixture,
    era: str,
    sent: dict[str, str],
):
    """The SDK cancels a call when its client disconnects, on either protocol
    era. The call still finishes: a run is still queued and the steps after it
    run, such as counting it, a schedule is still made, and a key stays on its
    run, so a retry gets that run back: neither refused as in flight until the
    key expires, nor a second run."""
    mocker.patch(
        "backend.api.external.v2.mcp_server.ExternalAPITokenVerifier.verify_token",
        new_callable=mock.AsyncMock,
        return_value=TOKEN,
    )
    publishing, publish, ended = asyncio.Event(), asyncio.Event(), asyncio.Event()
    steps: list[str] = []

    async def queue_as_the_client_hangs_up(
        *_args: Any, **_kwargs: Any
    ) -> ExecutionStartedResponse:
        try:
            publishing.set()
            await publish.wait()  # the queue's publish, under way as it hangs up
            await report_started_run("run-1")
            steps.append("queued")
            await asyncio.sleep(0)  # then the steps after it, such as counting it
            steps.append("counted")
            return ExecutionStartedResponse(
                message="Started",
                execution_id="run-1",
                graph_id="graph-1",
                graph_name="Mail digest",
                session_id=None,
            )
        finally:
            ended.set()

    tool.side_effect = queue_as_the_client_hangs_up
    hang_up = asyncio.Event()
    mount = MCPMount()
    async with mount.running():
        request = asyncio.create_task(
            _post_then_hang_up(mount, era, {**RUN, **sent}, hang_up)
        )
        try:
            async with asyncio.timeout(30):
                await publishing.wait()
                hang_up.set()
                await anyio.wait_all_tasks_blocked()  # the server has heard it
        finally:
            # Every way out lets the call end, so no request outlives the test.
            publish.set()
            async with asyncio.timeout(30):
                await ended.wait()
                await request

    assert steps == ["queued", "counted"]
    if RETRY_KEY in sent:
        failed, retry = await _call({**RUN, **sent})
        assert not failed and retry["execution_id"] == "run-1"
        assert tool.await_count == 1


@pytest.mark.parametrize(
    "era",
    [LATEST_MODERN_VERSION, LATEST_HANDSHAKE_VERSION],
    ids=["2026-07-28", "handshake"],
)
async def test_a_call_whose_client_hangs_up_after_queueing_still_finishes(
    tool: mock.AsyncMock, mocker: pytest_mock.MockFixture, era: str
):
    """What a call does once its run is queued and recorded (count it,
    publish it, record its spend) runs to the end after its client hangs up:
    cut off there, a queued run would go uncounted. The key stays on the run."""
    mocker.patch(
        "backend.api.external.v2.mcp_server.ExternalAPITokenVerifier.verify_token",
        new_callable=mock.AsyncMock,
        return_value=TOKEN,
    )
    queued, count, ended = asyncio.Event(), asyncio.Event(), asyncio.Event()
    steps: list[str] = []

    async def queue_then_count(*_args: Any, **_kwargs: Any) -> ExecutionStartedResponse:
        try:
            await report_started_run("run-1")
            queued.set()
            await count.wait()  # the client hangs up while the call counts it
            steps.append("counted")
            return ExecutionStartedResponse(
                message="Started",
                execution_id="run-1",
                graph_id="graph-1",
                graph_name="Mail digest",
                session_id=None,
            )
        finally:
            ended.set()

    tool.side_effect = queue_then_count
    hang_up = asyncio.Event()
    mount = MCPMount()
    async with mount.running():
        request = asyncio.create_task(
            _post_then_hang_up(mount, era, {**RUN, RETRY_KEY: "k-1"}, hang_up)
        )
        try:
            async with asyncio.timeout(30):
                await queued.wait()
                hang_up.set()
                await anyio.wait_all_tasks_blocked()  # the server has heard it
        finally:
            # Every way out lets the call end, so no request outlives the test.
            count.set()
            async with asyncio.timeout(30):
                await ended.wait()
                await request

    assert steps == ["counted"]
    failed, retry = await _call({**RUN, RETRY_KEY: "k-1"})
    assert not failed and retry["execution_id"] == "run-1"
    assert tool.await_count == 1


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "era",
    [LATEST_MODERN_VERSION, LATEST_HANDSHAKE_VERSION],
    ids=["2026-07-28", "handshake"],
)
async def test_a_real_run_is_queued_and_counted_after_its_client_hangs_up(
    mocker: pytest_mock.MockFixture, setup_test_data: dict[str, Any], era: str
):
    """End to end through the real `run_agent` and `add_graph_execution`: a
    client that hangs up while its run is published to the queue still gets
    the run queued, and counted toward its onboarding, as `add_graph_execution`
    does once the run is on the queue."""
    user = setup_test_data["user"]
    _admit(mocker, await _personal_token(user.id))
    # Linking the run to a shared chat goes over the database manager's RPC,
    # which this test's stack doesn't run; the call would retry it until it
    # gave up, and the test would wait for that.
    mocker.patch(
        "backend.copilot.tools.run_agent._safe_link_to_chat_share",
        new_callable=mock.AsyncMock,
    )
    publishing, publish, counted = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def publish_as_the_client_hangs_up(**_kwargs: Any) -> None:
        publishing.set()
        await publish.wait()

    mocker.patch(
        "backend.executor.utils.get_async_execution_queue",
        new_callable=mock.AsyncMock,
        return_value=mock.Mock(
            publish_message=mock.AsyncMock(side_effect=publish_as_the_client_hangs_up)
        ),
    )
    count_run = onboarding_db.increment_onboarding_runs

    async def count_then_tell(user_id: str) -> None:
        await count_run(user_id)
        counted.set()

    mocker.patch.object(
        onboarding_db, "increment_onboarding_runs", side_effect=count_then_tell
    )
    runs_before = (await onboarding_db.ensure_user_onboarding(user.id)).agentRuns
    slug = setup_test_data["store_submission"].slug
    arguments = {
        "username_agent_slug": f"{user.email.split('@')[0]}/{slug}",
        "inputs": {"test_input": "Hello World"},
    }
    hang_up = asyncio.Event()
    mount = MCPMount()
    async with mount.running():
        request = asyncio.create_task(
            _post_then_hang_up(mount, era, arguments, hang_up)
        )
        try:
            async with asyncio.timeout(30):
                await publishing.wait()
                hang_up.set()
                await anyio.wait_all_tasks_blocked()  # the server has heard it
        finally:
            # Every way out lets the call end, so no request outlives the test.
            publish.set()
            async with asyncio.timeout(30):
                await counted.wait()
                await request

    onboarding = await onboarding_db.ensure_user_onboarding(user.id)
    assert onboarding.agentRuns == runs_before + 1


async def _personal_token(user_id: str) -> TenantedAccessToken:
    """A credential with every permission, for `user_id` in their own personal
    organization."""
    await ensure_personal_org(user_id)
    org = await Organization.prisma().find_first(
        where={
            "isPersonal": True,
            "Members": {"some": {"userId": user_id, "isOwner": True}},
        }
    )
    assert org is not None
    return TOKEN.model_copy(
        update={
            "client_id": user_id,
            "scopes": [p.value for p in APIKeyPermission],
            "organization_id": org.id,
            "team_id": None,
        }
    )


def _admit(mocker: pytest_mock.MockFixture, token: TenantedAccessToken) -> None:
    """Let `token` through the checks made before a tool runs: its limits,
    plan, balance and tenancy are other tests' concern."""
    mocker.patch(
        "backend.api.external.v2.mcp_server.ExternalAPITokenVerifier.verify_token",
        new_callable=mock.AsyncMock,
        return_value=token,
    )
    mocker.patch(
        "backend.api.external.v2.mcp_server.get_access_token", return_value=token
    )
    for check in (
        "check_ids_in_tenant",
        "check_tool_limits",
        "check_plan",
        "check_spend_allowance",
    ):
        mocker.patch(
            f"backend.api.external.v2.mcp_server.{check}", new_callable=mock.AsyncMock
        )


async def _post_then_hang_up(
    mount: MCPMount, era: str, arguments: dict[str, Any], hang_up: asyncio.Event
) -> None:
    """POST a `run_agent` call on `era`'s protocol, from a client that hangs
    up once `hang_up` is set: its connection then reads as `http.disconnect`."""
    params: dict[str, Any] = {"name": "run_agent", "arguments": arguments}
    headers = {
        "host": "mcp.agpt.co",
        "authorization": "Bearer agpt_test",
        "content-type": "application/json",
        "accept": "application/json, text/event-stream",
        MCP_PROTOCOL_VERSION_HEADER: era,
    }
    if era == LATEST_MODERN_VERSION:
        # Such a request carries its own protocol, and names its call in headers.
        params["_meta"] = {
            PROTOCOL_VERSION_META_KEY: era,
            CLIENT_CAPABILITIES_META_KEY: {},
        }
        headers |= {MCP_METHOD_HEADER: "tools/call", MCP_NAME_HEADER: "run_agent"}
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": params}
    unread: list[Message] = [
        {"type": "http.request", "body": json.dumps(body).encode()}
    ]

    async def receive() -> Message:
        if unread:
            return unread.pop()
        await hang_up.wait()
        return {"type": "http.disconnect"}

    async def send(_message: Message) -> None:
        pass  # nobody is left to read the answer

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "https",
        "path": "/",
        "raw_path": b"/",
        "root_path": "",
        "query_string": b"",
        "headers": [(name.encode(), value.encode()) for name, value in headers.items()],
        "server": ("mcp.agpt.co", 443),
        "client": ("127.0.0.1", 50000),
    }
    await mount(scope, receive, send)


async def test_a_retry_for_a_run_that_is_gone_says_so(
    tool: mock.AsyncMock, mocker: pytest_mock.MockFixture
):
    await _call({**RUN, RETRY_KEY: "k-1"})
    mocker.patch(
        "backend.api.external.v2.mcp_idempotency.execution_db.get_graph_execution",
        new_callable=mock.AsyncMock,
        return_value=None,
    )

    failed, reply = await _call({**RUN, RETRY_KEY: "k-1"})

    assert failed and reply["error"] == "execution_not_found"
    assert tool.await_count == 1


_OURS = SimpleNamespace(id="agent-1", name="Mail digest", organization_id="org-1")
_UNTAGGED = SimpleNamespace(id="agent-1", name="Mail digest", organization_id=None)
_THEIRS = SimpleNamespace(id="agent-9", name="Theirs", organization_id="org-2")
_ARCHIVED = SimpleNamespace(id="agent-0", name="Old digest", organization_id="org-1")


@pytest.mark.parametrize(
    "live, archived, named",
    [
        (_OURS, _ARCHIVED, "agent-1"),
        (_UNTAGGED, None, "agent-1"),
        (None, _ARCHIVED, "agent-0"),
        (_THEIRS, _ARCHIVED, None),
        (None, None, None),
    ],
    ids=[
        "live beside an archived one",
        "untagged",
        "archived only",
        "another organization",
        "none",
    ],
)
async def test_a_retry_names_the_library_entry_the_first_call_ran(
    tool: mock.AsyncMock, mocker: pytest_mock.MockFixture, live, archived, named
):
    """Found as `run_agent` finds it: a live entry first, then an archived one,
    and never one in another organization."""

    async def lookup(
        user_id: str, graph_id: str, include_archived: bool = False
    ) -> SimpleNamespace | None:
        assert (user_id, graph_id) == ("user-1", "graph-1")
        return archived if include_archived else live

    mocker.patch(
        "backend.api.external.v2.mcp_idempotency.library_db"
        ".get_library_agent_by_graph_id",
        new_callable=mock.AsyncMock,
        side_effect=lookup,
    )
    await _call({**RUN, RETRY_KEY: "k-1"})

    failed, retry = await _call({**RUN, RETRY_KEY: "k-1"})

    assert not failed and retry["execution_id"] == "run-1"
    if named:
        assert retry["library_agent_id"] == named
    else:
        assert retry["graph_name"] == "graph-1"
        assert "library_agent_id" not in retry
        assert "library_agent_link" not in retry


async def test_a_run_named_only_in_the_reply_still_keeps_its_key(
    tool: mock.AsyncMock,
):
    """A run the hook never reported, which the tool's reply names, is recorded
    too, so a run started outside the hook can't free its key."""

    async def start_unreported(*_args: Any, **_kwargs: Any) -> ExecutionStartedResponse:
        return ExecutionStartedResponse(
            message="Started",
            execution_id="run-quiet",
            graph_id="graph-1",
            graph_name="Mail digest",
            session_id=None,
        )

    tool.side_effect = start_unreported

    await _call({**RUN, RETRY_KEY: "k-1"})
    failed, retry = await _call({**RUN, RETRY_KEY: "k-1"})

    assert not failed and retry["execution_id"] == "run-quiet"
    assert tool.await_count == 1


async def test_a_call_that_reports_a_second_run_keeps_its_key_on_the_first(
    tool: mock.AsyncMock, key_store: dict[str, str]
):
    """run_agent queues one run; were a second reported, a retry must still
    get the run the first answer named."""

    async def start_two(*_args: Any, **_kwargs: Any) -> ExecutionStartedResponse:
        await report_started_run("run-a")
        await report_started_run("run-b")
        return ExecutionStartedResponse(
            message="Started",
            execution_id="run-a",
            graph_id="graph-1",
            graph_name="Mail digest",
            session_id=None,
        )

    tool.side_effect = start_two

    await _call({**RUN, RETRY_KEY: "k-1"})

    assert [json.loads(v)["run"] for v in key_store.values()] == ["run-a"]


async def test_a_call_cancelled_while_recording_its_run_still_records_it(
    tool: mock.AsyncMock, key_store: dict[str, str]
):
    """The write that points the key at the run finishes even when the call is
    cancelled during it; cut off, it would leave every retry refused."""
    writing, finish, written = asyncio.Event(), asyncio.Event(), asyncio.Event()
    redis = idempotency_store.get_redis_async.return_value
    plain_set = redis.set.side_effect

    async def slow_record(name: str, value: str, nx: bool = False, ex: int = 0):
        if not nx:  # the record; the claim sets with nx
            writing.set()
            await finish.wait()
        result = await plain_set(name, value, nx=nx, ex=ex)
        if not nx:
            written.set()
        return result

    redis.set.side_effect = slow_record
    first = asyncio.create_task(_call({**RUN, RETRY_KEY: "k-1"}))
    try:
        async with asyncio.timeout(30):
            await writing.wait()
    finally:
        first.cancel()
        await asyncio.wait([first], timeout=30)
        # Released on every path, and waited for once started, so the
        # shielded writer never outlives the test.
        finish.set()
        if writing.is_set():
            async with asyncio.timeout(30):
                await written.wait()

    failed, retry = await _call({**RUN, RETRY_KEY: "k-1"})

    assert first.done()
    assert not failed and retry["execution_id"] == "run-1"
    assert tool.await_count == 1


async def test_a_retry_whose_run_cant_be_read_says_to_retry_shortly(
    tool: mock.AsyncMock, mocker: pytest_mock.MockFixture
):
    """Never the error's own text, which can name the platform's internals."""
    await _call({**RUN, RETRY_KEY: "k-1"})
    mocker.patch(
        "backend.api.external.v2.mcp_idempotency.execution_db.get_graph_execution",
        new_callable=mock.AsyncMock,
        side_effect=RuntimeError("could not reach db-internal:5432"),
    )

    failed, reply = await _call({**RUN, RETRY_KEY: "k-1"})

    assert failed and reply["error"] == "idempotency_unavailable"
    assert "db-internal" not in json.dumps(reply)
    assert tool.await_count == 1
