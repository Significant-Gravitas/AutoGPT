"""The admin routes behind a sales-led team plan: who may call them and what
they accept. ``org_plan_e2e_test.py`` drives them against the database."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import fastapi
import fastapi.testclient
import httpx
import pytest
import pytest_mock
from autogpt_libs.auth.jwt_utils import get_jwt_payload

from backend.api.utils.exceptions import add_exception_handlers
from backend.copilot import turn_queue
from backend.copilot.rate_limit import SubscriptionTier
from backend.data.org_plan_admin import OrgCreditGrantResult
from backend.util.background import spawn_background_task

from . import org_plan_admin_routes
from .org_plan_admin_routes import router

app = fastapi.FastAPI()
app.include_router(router)
add_exception_handlers(app)
client = fastapi.testclient.TestClient(app)

_ROUTES = "backend.api.features.admin.org_plan_admin_routes"
# Only stops a hung test; a passing one ends at once.
_HANG_SECONDS = 10


@pytest.fixture(autouse=True)
def as_admin(mock_jwt_admin):
    app.dependency_overrides[get_jwt_payload] = mock_jwt_admin["get_jwt_payload"]
    yield
    app.dependency_overrides.clear()


@pytest.fixture(autouse=True)
def resumed(mocker: pytest_mock.MockerFixture) -> AsyncMock:
    """The queued turns a plan change gives another look, which
    ``turn_queue_test.py`` runs for real. No resume is under way, or asked
    for again, at the start of a test, whatever another test left."""
    mocker.patch.dict(org_plan_admin_routes._resuming, clear=True)
    mocker.patch.object(org_plan_admin_routes, "_changed_while_resuming", set())
    return mocker.patch(f"{_ROUTES}.resume_queued_turns", AsyncMock())


def test_only_an_admin_may_call_them(mock_jwt_user, mocker: pytest_mock.MockerFixture):
    app.dependency_overrides[get_jwt_payload] = mock_jwt_user["get_jwt_payload"]
    write = mocker.patch(f"{_ROUTES}.set_org_plan", AsyncMock())

    response = client.put(
        "/admin/org-plans/orgs/org-1", json={"tier": "PRO", "seats": 2}
    )

    assert response.status_code == 403
    write.assert_not_awaited()


@pytest.mark.parametrize("tier", ["NO_TIER", "TRIAL"])
def test_a_plan_gives_a_paid_tier(tier: str, mocker: pytest_mock.MockerFixture):
    write = mocker.patch(f"{_ROUTES}.set_org_plan", AsyncMock())

    response = client.put(
        "/admin/org-plans/orgs/org-1", json={"tier": tier, "seats": 2}
    )

    assert response.status_code == 422
    write.assert_not_awaited()


def test_a_plan_needs_at_least_one_seat(mocker: pytest_mock.MockerFixture):
    write = mocker.patch(f"{_ROUTES}.set_org_plan", AsyncMock())
    response = client.put(
        "/admin/org-plans/orgs/org-1", json={"tier": "BUSINESS", "seats": 0}
    )
    assert response.status_code == 422
    write.assert_not_awaited()


_SUMMARY = {
    "org_id": "org-1",
    "name": "Acme",
    "slug": "acme",
    "owner_user_id": None,
    "owner_email": None,
    "plan": None,
    "members": 1,
    "pending_invitations": 0,
    "seats_in_use": 1,
    "balance": 0,
    "access_enabled": True,
}


# An admin acting as a customer is still the one recorded.
_ACTING_AS = {"X-Act-As-User-Id": "customer-1"}


@pytest.mark.parametrize("headers", [{}, _ACTING_AS], ids=["as-self", "acting-as"])
def test_setting_a_plan_passes_the_admin_and_the_plan(
    mocker: pytest_mock.MockerFixture, admin_user_id: str, headers: dict[str, str]
):
    write = mocker.patch(f"{_ROUTES}.set_org_plan", AsyncMock())
    write.return_value = _SUMMARY

    response = client.put(
        "/admin/org-plans/orgs/org-1",
        json={"tier": "BUSINESS", "seats": 5, "note": "INV-7"},
        headers=headers,
    )

    assert response.status_code == 200, response.text
    org_id, actor, plan = write.await_args.args
    assert (org_id, actor) == ("org-1", admin_user_id)
    assert (plan.tier, plan.seats, plan.status, plan.note) == (
        SubscriptionTier.BUSINESS,
        5,
        "active",
        "INV-7",
    )


@pytest.mark.asyncio
async def test_setting_a_plan_gives_the_orgs_queued_turns_another_look_unwaited(
    mocker: pytest_mock.MockerFixture, resumed: AsyncMock
):
    """A renewal releases the chat turns the ended plan held, at once, off
    the admin's request: a large organization can have many to start, and
    the PUT answers while they still are."""
    mocker.patch(f"{_ROUTES}.set_org_plan", AsyncMock(return_value=_SUMMARY))
    resuming, done = asyncio.Event(), asyncio.Event()

    async def resume(_org_id: str) -> int:
        resuming.set()
        await done.wait()
        return 0

    resumed.side_effect = resume
    spawned = _record_spawns(mocker)

    try:
        async with _api() as api:
            async with asyncio.timeout(_HANG_SECONDS):
                response = await api.put("/admin/org-plans/orgs/org-1", json=_PLAN)
                await resuming.wait()

        assert response.status_code == 200, response.text
        resumed.assert_awaited_once_with("org-1")
    finally:
        await _finish(done, spawned)


@pytest.mark.asyncio
async def test_a_plan_change_while_a_resume_runs_asks_it_for_one_more_pass(
    mocker: pytest_mock.MockerFixture, resumed: AsyncMock
):
    """Repeated PUTs for one organization share the resume under way, which
    makes one more pass once its current one ends; after it has ended, the
    next PUT starts another."""
    mocker.patch(f"{_ROUTES}.set_org_plan", AsyncMock(return_value=_SUMMARY))
    done = asyncio.Event()

    async def resume(_org_id: str) -> int:
        await done.wait()
        return 0

    resumed.side_effect = resume
    spawned = _record_spawns(mocker)

    try:
        async with _api() as api:
            async with asyncio.timeout(_HANG_SECONDS):
                for _ in range(3):
                    answer = await api.put("/admin/org-plans/orgs/org-1", json=_PLAN)
                    assert answer.status_code == 200, answer.text
                assert len(spawned) == 1

                done.set()
                await spawned[0]
                assert resumed.await_count == 2
                answer = await api.put("/admin/org-plans/orgs/org-1", json=_PLAN)
                assert answer.status_code == 200, answer.text

        assert len(spawned) == 2
    finally:
        await _finish(done, spawned)


@pytest.mark.asyncio
async def test_a_renewal_during_a_pass_that_refused_a_turn_still_starts_it(
    mocker: pytest_mock.MockerFixture,
):
    """A pass that began while the plan was still ended refuses A's queued
    turn and moves on. The renewal arrives while it is still on B: dropped
    for the pass under way, it would leave A queued with nothing left to
    start it. Each user here has one queued turn."""
    mocker.patch(f"{_ROUTES}.set_org_plan", AsyncMock(return_value=_SUMMARY))
    mocker.patch(f"{_ROUTES}.resume_queued_turns", turn_queue.resume_queued_turns)
    queues = MagicMock()
    queues.list_chat_session_users_by_status = AsyncMock(
        return_value=["user-a", "user-b"]
    )
    mocker.patch.object(turn_queue, "chat_db", return_value=queues)
    plan_ended = True
    started: list[str] = []
    on_b, renewed = asyncio.Event(), asyncio.Event()

    async def dispatch_next_for_user(user_id: str) -> bool:
        if user_id == "user-b" and not renewed.is_set():
            on_b.set()
            await renewed.wait()
            return False
        if plan_ended or user_id in started:
            return False
        started.append(user_id)
        return True

    mocker.patch.object(
        turn_queue,
        "dispatch_next_for_user",
        new=AsyncMock(side_effect=dispatch_next_for_user),
    )
    spawned = _record_spawns(mocker)

    try:
        async with _api() as api:
            async with asyncio.timeout(_HANG_SECONDS):
                # Set while the end date is still past: the pass refuses A
                # and is held on B.
                await api.put("/admin/org-plans/orgs/org-1", json=_PLAN)
                await on_b.wait()

                plan_ended = False  # the admin corrects the end date
                await api.put("/admin/org-plans/orgs/org-1", json=_PLAN)
                renewed.set()
                await asyncio.gather(*spawned)

        assert started == ["user-a", "user-b"]
    finally:
        await _finish(renewed, spawned)


_PLAN = {"tier": "BUSINESS", "seats": 5}


def _api() -> httpx.AsyncClient:
    """The routes on this test's own loop, so a resume they start in the
    background runs there too."""
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    )


def _record_spawns(mocker: pytest_mock.MockerFixture) -> list[asyncio.Task]:
    """The resumes the route starts, so a test can await each one."""
    spawned: list[asyncio.Task] = []

    def spawn(coro, *, name: str) -> asyncio.Task:
        spawned.append(spawn_background_task(coro, name=name))
        return spawned[-1]

    mocker.patch(f"{_ROUTES}.spawn_background_task", side_effect=spawn)
    return spawned


async def _finish(done: asyncio.Event, spawned: list[asyncio.Task]) -> None:
    """Let every resume end and wait for it, whether the test passed or not,
    so none outlives it."""
    done.set()
    async with asyncio.timeout(_HANG_SECONDS):
        await asyncio.gather(*spawned)


@pytest.mark.parametrize("headers", [{}, _ACTING_AS], ids=["as-self", "acting-as"])
def test_credits_carry_their_reference(
    mocker: pytest_mock.MockerFixture, admin_user_id: str, headers: dict[str, str]
):
    grant = mocker.patch(
        f"{_ROUTES}.grant_org_credits",
        AsyncMock(
            return_value=OrgCreditGrantResult(
                org_id="org-1", reference="INV-7", granted=True, balance=500
            )
        ),
    )

    response = client.post(
        "/admin/org-plans/orgs/org-1/credits",
        json={"amount": 500, "reference": "INV-7"},
        headers=headers,
    )

    assert response.status_code == 200
    grant.assert_awaited_once_with("org-1", admin_user_id, 500, "INV-7", None)


@pytest.mark.parametrize(
    "body", [{"amount": 0, "reference": "INV-7"}, {"amount": 5, "reference": ""}]
)
def test_credits_need_an_amount_and_a_reference(
    body: dict, mocker: pytest_mock.MockerFixture
):
    grant = mocker.patch(f"{_ROUTES}.grant_org_credits", AsyncMock())
    response = client.post("/admin/org-plans/orgs/org-1/credits", json=body)
    assert response.status_code == 422
    grant.assert_not_awaited()


def test_finding_orgs_by_an_unknown_email_is_a_404(
    mocker: pytest_mock.MockerFixture,
):
    mocker.patch.object(
        org_plan_admin_routes, "find_user_id_by_email", AsyncMock(return_value=None)
    )
    response = client.get("/admin/org-plans/orgs", params={"email": "x@example.com"})
    assert response.status_code == 404


def test_finding_orgs_needs_an_account():
    assert client.get("/admin/org-plans/orgs").status_code == 422
