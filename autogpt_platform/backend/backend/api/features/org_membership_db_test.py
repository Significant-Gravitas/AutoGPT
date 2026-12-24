"""Ownership and membership changes, on a real database.

Outside `orgs/`, whose conftest replaces the `server` fixture with a no-op.
"""

import asyncio
import logging
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from unittest.mock import AsyncMock

import fastapi
import httpx
import prisma.actions
import prisma.models
import pytest
import pytest_asyncio
from autogpt_libs.auth import get_request_context
from autogpt_libs.auth.models import RequestContext

from backend.api.features.orgs import db as orgs_db
from backend.api.features.orgs import member_removal, member_runs
from backend.api.features.orgs.routes import router as orgs_router
from backend.api.rest_api import app as rest_app
from backend.data.execution import ExecutionStatus
from backend.data.user import get_or_create_user
from backend.executor.utils import CancelExecutionEvent
from backend.util.exceptions import NotFoundError
from backend.util.json import SafeJson
from backend.util.test import SpinTestServer


@pytest.mark.asyncio(loop_scope="session")
async def test_two_concurrent_transfers_by_one_owner_leave_one_owner(
    server: SpinTestServer, users: list[str], monkeypatch: pytest.MonkeyPatch
):
    owner, first, second = await _user(users), await _user(users), await _user(users)
    org = await _create_org(owner)
    for member in (first, second):
        await orgs_db.add_org_member(org.id, member)
    _meet_the_other_call_at_the_owner_row(monkeypatch, owner)

    results = await asyncio.gather(
        orgs_db.transfer_ownership(org.id, owner, first),
        orgs_db.transfer_ownership(org.id, owner, second),
        return_exceptions=True,
    )

    # The second finds its caller no longer the owner, so not allowed to give
    # the organization away.
    assert sorted(type(r).__name__ for r in results) == [
        "NoneType",
        "NotAuthorizedError",
    ]
    assert await _owners(org.id) in ([first], [second])


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "new_owner_sorts_first", [True, False], ids=["new-first", "old-first"]
)
async def test_a_transfer_leaves_one_owner_whatever_order_the_rows_are_read_in(
    server: SpinTestServer, users: list[str], new_owner_sorts_first: bool
):
    """The one-owner index is checked row by row, so a swap that reached the
    new owner's row before the old owner's broke it. The owner's row is
    touched so it is stored after the member's, and the ids are ordered both
    ways, so a scan in either storage or id order meets the new owner first."""
    low, high = sorted(str(uuid.uuid4()) for _ in range(2))
    member_id, owner_id = (low, high) if new_owner_sorts_first else (high, low)
    owner = await _user(users, owner_id)
    member = await _user(users, member_id)
    org = await _create_org(owner)
    await orgs_db.add_org_member(org.id, member)
    await prisma.models.OrgMember.prisma().update(
        where={"orgId_userId": {"orgId": org.id, "userId": owner}},
        data={"isAdmin": True},
    )

    await orgs_db.transfer_ownership(org.id, owner, member)

    assert await _owners(org.id) == [member]


@pytest.mark.asyncio(loop_scope="session")
async def test_a_transfer_to_a_non_member_keeps_the_owner(
    server: SpinTestServer, users: list[str]
):
    owner, stranger = await _user(users), await _user(users)
    org = await _create_org(owner)

    with pytest.raises(NotFoundError):
        await orgs_db.transfer_ownership(org.id, owner, stranger)

    assert await _owners(org.id) == [owner]


@pytest.mark.asyncio(loop_scope="session")
async def test_a_member_who_belongs_to_no_other_org_is_kept(
    server: SpinTestServer, users: list[str]
):
    """Removing them would leave them in no organization at all, so the
    removal is refused and they stay a member."""
    owner = await _user(users)
    org = await _create_org(owner)
    member = await _user_without_an_org(users)
    await orgs_db.add_org_member(org.id, member)

    response = await _as_owner(owner, org.id).delete(f"/orgs/{org.id}/members/{member}")

    assert response.status_code == 400, response.text
    assert "would be locked out" in response.json()["detail"]
    assert await prisma.models.OrgMember.prisma().find_many(
        where={"orgId": org.id, "userId": member, "status": "ACTIVE"}
    )
    assert await prisma.models.TeamMember.prisma().find_many(
        where={"userId": member, "Team": {"orgId": org.id}}
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_a_removed_members_runs_in_the_org_are_stopped_while_they_are_suspended(
    server: SpinTestServer, users: list[str], monkeypatch: pytest.MonkeyPatch
):
    """The removal suspends the membership first, so nothing new of theirs
    starts there, then stops their unfinished runs there before deleting them."""
    owner, member = await _user(users), await _user(users)
    org, elsewhere = await _create_org(owner), await _create_org(member)
    await orgs_db.add_org_member(org.id, member)
    running = await _run(member, org.id, ExecutionStatus.RUNNING)
    await _run(member, org.id, ExecutionStatus.COMPLETED)
    await _run(member, elsewhere.id, ExecutionStatus.RUNNING)
    stopped: list[tuple[str, str | None]] = []

    async def stop(*, graph_exec_id: str, **_) -> None:
        membership = await prisma.models.OrgMember.prisma().find_unique(
            where={"orgId_userId": {"orgId": org.id, "userId": member}}
        )
        stopped.append((graph_exec_id, membership.status if membership else None))

    monkeypatch.setattr(member_runs, "stop_graph_execution", stop)
    monkeypatch.setattr(
        "backend.executor.utils.get_async_execution_queue",
        AsyncMock(return_value=AsyncMock()),
    )

    async with _as_owner(owner, org.id) as client:
        response = await client.delete(f"/orgs/{org.id}/members/{member}")

    assert response.status_code == 204, response.text
    # Seen from outside the removal: its suspension had committed by then.
    assert stopped == [(running, "SUSPENDED")]


@pytest.mark.asyncio(loop_scope="session")
async def test_a_removed_members_run_waiting_for_review_is_ended_once(
    server: SpinTestServer, users: list[str], monkeypatch: pytest.MonkeyPatch
):
    owner, member = await _user(users), await _user(users)
    org = await _create_org(owner)
    await orgs_db.add_org_member(org.id, member)
    paused = await _run(member, org.id, ExecutionStatus.REVIEW)
    # Each stopped run's status as its stop returns: the removal deletes it after.
    stops: list[tuple[str, str | None]] = []
    stop_run = member_runs.stop_graph_execution

    async def stop(**kwargs) -> None:
        await stop_run(**kwargs)
        run = await prisma.models.AgentGraphExecution.prisma().find_unique(
            where={"id": kwargs["graph_exec_id"]}
        )
        stops.append((kwargs["graph_exec_id"], run and run.executionStatus))

    monkeypatch.setattr(member_runs, "stop_graph_execution", stop)
    monkeypatch.setattr(
        "backend.executor.utils.get_async_execution_queue",
        AsyncMock(return_value=AsyncMock()),
    )

    async with _as_owner(owner, org.id) as client:
        response = await client.delete(f"/orgs/{org.id}/members/{member}")

    assert response.status_code == 204, response.text
    assert stops == [(paused, ExecutionStatus.TERMINATED)]


@pytest.mark.asyncio(loop_scope="session")
async def test_a_child_run_given_the_members_own_org_is_stopped_with_its_parent(
    server: SpinTestServer, users: list[str], monkeypatch: pytest.MonkeyPatch
):
    """A run that starts a child after its member has left gets the child the
    member's own org, which the lookup by org can't see."""
    owner, member = await _user(users), await _user(users)
    org, own = await _create_org(owner), await _create_org(member)
    await orgs_db.add_org_member(org.id, member)
    parent = await _run(member, org.id, ExecutionStatus.RUNNING)
    child = await _run(member, own.id, ExecutionStatus.RUNNING, parent=parent)
    stopped: list[tuple[str, bool]] = []

    async def stop(*, graph_exec_id: str, cascade: bool, **_) -> None:
        stopped.append((graph_exec_id, cascade))

    monkeypatch.setattr(member_runs, "stop_graph_execution", stop)
    monkeypatch.setattr(
        "backend.executor.utils.get_async_execution_queue",
        AsyncMock(return_value=AsyncMock()),
    )

    async with _as_owner(owner, org.id) as client:
        response = await client.delete(f"/orgs/{org.id}/members/{member}")

    assert response.status_code == 204, response.text
    assert stopped == [(parent, False), (child, True)]


@pytest.mark.asyncio(loop_scope="session")
async def test_a_removal_whose_runs_never_stop_answers_at_the_deadline(
    server: SpinTestServer, users: list[str], monkeypatch: pytest.MonkeyPatch
):
    """Every run is sent its cancel first, so the removal waits for the runs to
    end only until `RUN_STOPS_DEADLINE_SECONDS`, then finishes."""
    owner, member = await _user(users), await _user(users)
    org = await _create_org(owner)
    await _create_org(member)
    await orgs_db.add_org_member(org.id, member)
    runs = [
        await _run(member, org.id, ExecutionStatus.RUNNING)
        for _ in range(2 * member_runs.STOP_CONCURRENCY)
    ]
    never = asyncio.Event()

    async def stop(**_) -> None:
        await never.wait()

    queue = AsyncMock()
    monkeypatch.setattr(member_runs, "stop_graph_execution", stop)
    monkeypatch.setattr(member_runs, "RUN_STOPS_DEADLINE_SECONDS", 0.5)
    monkeypatch.setattr(
        "backend.executor.utils.get_async_execution_queue",
        AsyncMock(return_value=queue),
    )

    async with _as_owner(owner, org.id) as client:
        response = await asyncio.wait_for(
            client.delete(f"/orgs/{org.id}/members/{member}"), timeout=30
        )

    assert response.status_code == 204, response.text
    assert sorted(_cancelled(queue)) == sorted(runs)
    assert not await prisma.models.OrgMember.prisma().find_unique(
        where={"orgId_userId": {"orgId": org.id, "userId": member}}
    )


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("broker_takes_cancels", [True, False], ids=["sent", "unsent"])
async def test_the_deadline_warning_claims_only_the_cancels_that_went_out(
    server: SpinTestServer,
    users: list[str],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    broker_takes_cancels: bool,
):
    """A run that never ends keeps the removal waiting until the deadline,
    whose warning then says the listed runs were sent their cancels only if
    they were: a deleted run gets no stop to send its cancel again."""
    owner, member = await _user(users), await _user(users)
    org = await _create_org(owner)
    await _create_org(member)
    await orgs_db.add_org_member(org.id, member)
    run = await _run(member, org.id, ExecutionStatus.RUNNING)
    never = asyncio.Event()

    async def stop(**_) -> None:
        await never.wait()

    queue = AsyncMock()
    if not broker_takes_cancels:
        queue.publish_message.side_effect = ConnectionError("broker down")
    monkeypatch.setattr(member_runs, "stop_graph_execution", stop)
    monkeypatch.setattr(member_runs, "RUN_STOPS_DEADLINE_SECONDS", 0.5)
    monkeypatch.setattr(
        "backend.executor.utils.get_async_execution_queue",
        AsyncMock(return_value=queue),
    )

    with caplog.at_level(logging.WARNING, logger=member_runs.__name__):
        async with _as_owner(owner, org.id) as client:
            response = await asyncio.wait_for(
                client.delete(f"/orgs/{org.id}/members/{member}"), timeout=30
            )

    assert response.status_code == 204, response.text
    [warning] = [
        record.message
        for record in caplog.records
        if record.message.startswith("Stopped waiting")
    ]
    assert run in warning
    claims = "Every listed run was sent its cancel" in warning
    assert claims is broker_takes_cancels, warning


@pytest.mark.asyncio(loop_scope="session")
async def test_a_child_of_a_run_that_never_ends_is_still_sent_its_cancel(
    server: SpinTestServer, users: list[str], monkeypatch: pytest.MonkeyPatch
):
    """The waits for a run that never ends use up the deadline, so the pass
    that waits for the runs' children never reaches its child, which no lookup
    by org sees in the member's own org. The cancels after the deadline do."""
    owner, member = await _user(users), await _user(users)
    org, own = await _create_org(owner), await _create_org(member)
    await orgs_db.add_org_member(org.id, member)
    parent = await _run(member, org.id, ExecutionStatus.RUNNING)
    child = await _run(member, own.id, ExecutionStatus.RUNNING, parent=parent)
    never = asyncio.Event()

    async def stop(**_) -> None:
        await never.wait()

    queue = AsyncMock()
    monkeypatch.setattr(member_runs, "stop_graph_execution", stop)
    monkeypatch.setattr(member_runs, "RUN_STOPS_DEADLINE_SECONDS", 0.5)
    monkeypatch.setattr(
        "backend.executor.utils.get_async_execution_queue",
        AsyncMock(return_value=queue),
    )

    async with _as_owner(owner, org.id) as client:
        response = await asyncio.wait_for(
            client.delete(f"/orgs/{org.id}/members/{member}"), timeout=30
        )

    assert response.status_code == 204, response.text
    assert _cancelled(queue) == [parent, child]


@pytest.mark.asyncio(loop_scope="session")
async def test_a_slow_first_cancel_send_comes_out_of_the_waits(
    server: SpinTestServer, users: list[str], monkeypatch: pytest.MonkeyPatch
):
    """The deadline runs from the start of the stops, so a first cancel send
    slower than it leaves the waits nothing: no stop is left waiting, and
    every run and the stuck run's child are still sent their cancels."""
    owner, member = await _user(users), await _user(users)
    org, own = await _create_org(owner), await _create_org(member)
    await orgs_db.add_org_member(org.id, member)
    stuck = await _run(member, org.id, ExecutionStatus.RUNNING)
    others = [await _run(member, org.id, ExecutionStatus.RUNNING) for _ in range(2)]
    child = await _run(member, own.id, ExecutionStatus.RUNNING, parent=stuck)
    deadline = 1.0
    never = asyncio.Event()
    waiting: list[str] = []

    async def stop(*, graph_exec_id: str, **_) -> None:
        waiting.append(graph_exec_id)
        await never.wait()

    sent: list[str] = []

    async def publish_message(*, message: str, **_) -> None:
        run_id = CancelExecutionEvent.model_validate_json(message).graph_exec_id
        if run_id != child:
            # The first send, the listed runs': slower than the whole deadline.
            await asyncio.sleep(1.5 * deadline)
        sent.append(run_id)

    queue = AsyncMock()
    queue.publish_message.side_effect = publish_message
    monkeypatch.setattr(member_runs, "stop_graph_execution", stop)
    monkeypatch.setattr(member_runs, "RUN_STOPS_DEADLINE_SECONDS", deadline)
    monkeypatch.setattr(
        "backend.executor.utils.get_async_execution_queue",
        AsyncMock(return_value=queue),
    )

    async with _as_owner(owner, org.id) as client:
        response = await asyncio.wait_for(
            client.delete(f"/orgs/{org.id}/members/{member}"), timeout=30
        )

    assert response.status_code == 204, response.text
    assert sorted(sent) == sorted([stuck, *others, child])
    # The first send used the deadline up, so no stop was left to wait: a
    # deadline counted from the start of the waits would have given each run
    # its own wait.
    assert waiting == []


@pytest.mark.asyncio(loop_scope="session")
async def test_a_run_the_member_deleted_from_their_history_is_sent_its_cancel(
    server: SpinTestServer, users: list[str], monkeypatch: pytest.MonkeyPatch
):
    """Deleting a run hides it without stopping it. The removal sends it its
    cancel with the others, and tries no stop, which couldn't read it."""
    owner, member = await _user(users), await _user(users)
    org = await _create_org(owner)
    await _create_org(member)
    await orgs_db.add_org_member(org.id, member)
    hidden = await _run(member, org.id, ExecutionStatus.RUNNING, deleted=True)
    stopped: list[str] = []

    async def stop(*, graph_exec_id: str, **_) -> None:
        stopped.append(graph_exec_id)

    queue = AsyncMock()
    monkeypatch.setattr(member_runs, "stop_graph_execution", stop)
    monkeypatch.setattr(
        "backend.executor.utils.get_async_execution_queue",
        AsyncMock(return_value=queue),
    )

    async with _as_owner(owner, org.id) as client:
        response = await client.delete(f"/orgs/{org.id}/members/{member}")

    assert response.status_code == 204, response.text
    assert _cancelled(queue) == [hidden]
    assert stopped == []


@pytest.mark.asyncio(loop_scope="session")
async def test_a_removal_that_fails_part_way_keeps_the_membership(
    server: SpinTestServer, users: list[str], monkeypatch: pytest.MonkeyPatch
):
    owner, member = await _user(users), await _user(users)
    org = await _create_org(owner)
    await orgs_db.add_org_member(org.id, member)

    async def fail(self, *args, **kwargs):
        raise RuntimeError("team memberships could not be deleted")

    monkeypatch.setattr(prisma.actions.TeamMemberActions, "delete_many", fail)

    with pytest.raises(RuntimeError):
        await member_removal.remove_org_member(org.id, member, requesting_user_id=owner)

    assert await prisma.models.OrgMember.prisma().find_unique(
        where={"orgId_userId": {"orgId": org.id, "userId": member}}
    )


@pytest.mark.parametrize(
    "change_meanwhile",
    [
        pytest.param(
            lambda org, owner, member: orgs_db.transfer_ownership(org, owner, member),
            id="made-owner",
        ),
        pytest.param(
            lambda org, owner, member: member_removal.remove_org_member(
                org, member, requesting_user_id=owner
            ),
            id="removed",
        ),
    ],
)
@pytest.mark.asyncio(loop_scope="session")
async def test_a_change_to_the_member_meanwhile_waits_for_the_removal_and_is_refused(
    server: SpinTestServer,
    users: list[str],
    monkeypatch: pytest.MonkeyPatch,
    change_meanwhile: Callable[[str, str, str], Awaitable[None]],
):
    """The removal locks the organization before it reads the member, so
    making them its owner, or removing them, while it runs waits for it and
    then finds them gone. The removal completes and the owner stays."""
    owner, member = await _user(users), await _user(users)
    org = await _create_org(owner)
    await orgs_db.add_org_member(org.id, member)
    started = _start_after_the_first_read_of(
        monkeypatch, member, lambda: change_meanwhile(org.id, owner, member)
    )

    await member_removal.remove_org_member(org.id, member, requesting_user_id=owner)

    [change] = started
    with pytest.raises(NotFoundError):
        # hang-cap: the change runs as soon as the removal lets go of the lock.
        await asyncio.wait_for(change, timeout=60)
    assert await _owners(org.id) == [owner]
    assert not await prisma.models.TeamMember.prisma().find_many(
        where={"userId": member, "Team": {"orgId": org.id}}
    )


def _start_after_the_first_read_of(
    monkeypatch: pytest.MonkeyPatch, user_id: str, act: Callable[[], Awaitable[None]]
) -> list[asyncio.Future[None]]:
    """Start *act* in a task of its own, once, right after the first read of
    *user_id*'s membership row; the list it returns holds that task."""
    real = prisma.actions.OrgMemberActions.find_unique
    started: list[asyncio.Future[None]] = []

    async def find_unique(self, *args, **kwargs):
        result = await real(self, *args, **kwargs)
        key = (kwargs.get("where") or {}).get("orgId_userId", {})
        if not started and key.get("userId") == user_id:
            started.append(asyncio.ensure_future(act()))
        return result

    monkeypatch.setattr(prisma.actions.OrgMemberActions, "find_unique", find_unique)
    return started


def _meet_the_other_call_at_the_owner_row(
    monkeypatch: pytest.MonkeyPatch, owner_id: str
) -> None:
    """Each call waits for the other once it has read or written the owner's row,
    so both get past the owner check together unless the database serializes
    them. A transfer locks the organization before it reads the owner, so the
    database holds the second call there and the first waits for it in vain;
    one that read before locking would meet the other call here and race."""
    barrier = asyncio.Barrier(2)
    actions = prisma.actions.OrgMemberActions

    for name in ("find_unique", "update_many"):
        real = getattr(actions, name)

        async def call(self, *args, _real=real, **kwargs):
            result = await _real(self, *args, **kwargs)
            where = kwargs.get("where") or {}
            if owner_id in (
                where.get("userId"),
                where.get("orgId_userId", {}).get("userId"),
            ):
                try:
                    # hang-cap: correct code holds the other call, so this runs out.
                    await asyncio.wait_for(barrier.wait(), timeout=2)
                except (TimeoutError, asyncio.BrokenBarrierError):
                    pass
            return result

        monkeypatch.setattr(actions, name, call)


def _as_owner(owner_id: str, org_id: str) -> httpx.AsyncClient:
    app = fastapi.FastAPI(exception_handlers=rest_app.exception_handlers)
    app.include_router(orgs_router, prefix="/orgs")
    app.dependency_overrides[get_request_context] = lambda: RequestContext(
        user_id=owner_id,
        org_id=org_id,
        team_id=None,
        is_org_owner=True,
        is_org_admin=True,
        is_org_billing_manager=False,
        is_team_admin=False,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    return httpx.AsyncClient(transport=transport, base_url="http://orgs")


@pytest_asyncio.fixture(loop_scope="session")
async def users() -> AsyncIterator[list[str]]:
    """Ids of the users a test makes; they and every org they belong to go after it."""
    made: list[str] = []
    try:
        yield made
    finally:
        await prisma.models.Organization.prisma().delete_many(
            where={"Members": {"some": {"userId": {"in": made}}}}
        )
        await prisma.models.User.prisma().delete_many(where={"id": {"in": made}})


async def _user(users: list[str], user_id: str | None = None) -> str:
    user = await get_or_create_user(
        {
            "sub": user_id or str(uuid.uuid4()),
            "email": f"org-membership-{uuid.uuid4().hex[:8]}@example.com",
            "name": "Org Membership",
        }
    )
    users.append(user.id)
    return user.id


async def _user_without_an_org(users: list[str]) -> str:
    """The row the sign-up hook writes, before anything creates a personal org."""
    user = await prisma.models.User.prisma().create(
        data={
            "id": str(uuid.uuid4()),
            "email": f"org-membership-{uuid.uuid4().hex[:8]}@example.com",
        }
    )
    users.append(user.id)
    return user.id


async def _owners(org_id: str) -> list[str]:
    owners = await prisma.models.OrgMember.prisma().find_many(
        where={"orgId": org_id, "isOwner": True}
    )
    return [m.userId for m in owners]


async def _run(
    user_id: str,
    org_id: str,
    status: ExecutionStatus,
    parent: str | None = None,
    deleted: bool = False,
) -> str:
    """A run of a new graph of *user_id*'s, stored in *org_id*."""
    graph = await prisma.models.AgentGraph.prisma().create(
        data={
            "id": str(uuid.uuid4()),
            "version": 1,
            "name": "run",
            "userId": user_id,
            "organizationId": org_id,
        }
    )
    run = await prisma.models.AgentGraphExecution.prisma().create(
        data={
            "agentGraphId": graph.id,
            "agentGraphVersion": 1,
            "userId": user_id,
            "organizationId": org_id,
            "executionStatus": status,
            "inputs": SafeJson({}),
            "parentGraphExecutionId": parent,
            "isDeleted": deleted,
        }
    )
    return run.id


def _cancelled(queue: AsyncMock) -> list[str]:
    """The runs *queue* was sent a cancel for, in order."""
    return [
        CancelExecutionEvent.model_validate_json(c.kwargs["message"]).graph_exec_id
        for c in queue.publish_message.await_args_list
    ]


async def _create_org(user_id: str):
    slug = f"org-membership-{uuid.uuid4().hex[:12]}"
    return await orgs_db.create_org("Org Membership", slug, user_id)
