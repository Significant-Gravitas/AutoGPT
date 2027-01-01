"""Tests for the schedule routes."""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
from unittest.mock import AsyncMock, Mock

import fastapi
import fastapi.testclient
import pytest
import pytest_mock
from autogpt_libs.auth.dependencies import get_request_context
from autogpt_libs.auth.models import RequestContext
from fastapi.routing import APIRoute

from backend.api.features.schedules.routes import router
from backend.api.rest_api import app as real_app
from backend.api.utils import openapi as openapi_utils
from backend.copilot.scheduled_chats import cadence_service
from backend.copilot.scheduled_chats.service import PausedScheduledChat
from backend.executor import scheduler
from backend.executor.schedule_skip_notice import RunsSkipped
from backend.util.exceptions import NotAuthorizedError, NotFoundError

app = fastapi.FastAPI()
app.include_router(router)
client = fastapi.testclient.TestClient(app)


@pytest.fixture(autouse=True)
def setup_app_auth(mock_jwt_user, test_user_id):
    from autogpt_libs.auth.jwt_utils import get_jwt_payload

    app.dependency_overrides[get_jwt_payload] = mock_jwt_user["get_jwt_payload"]

    # The real get_request_context queries Prisma to resolve the personal org,
    # which closes the test event loop between sync TestClient calls.
    async def _fake_request_context() -> RequestContext:
        return RequestContext(
            user_id=test_user_id,
            org_id="test-org",
            team_id=None,
            is_org_owner=True,
            is_org_admin=True,
            is_org_billing_manager=False,
            is_team_admin=True,
            is_team_billing_manager=False,
            seat_status="ACTIVE",
        )

    app.dependency_overrides[get_request_context] = _fake_request_context
    yield
    app.dependency_overrides.clear()


@pytest.fixture(autouse=True)
def allow_live_scope(mocker: pytest_mock.MockFixture):
    """The live tenancy barriers and the team lookup read memberships from the
    database; these tests pin the routes, so the scope is held open."""

    @asynccontextmanager
    async def allowed(*_args, **_kwargs):
        yield True

    mocker.patch(
        "backend.api.features.schedules.routes.library_db.get_library_agent_by_graph_id",
        AsyncMock(return_value=Mock()),
    )
    mocker.patch(
        "backend.api.features.schedule_visibility.experts_db",
        return_value=Mock(active_expert_ids=AsyncMock(return_value=set())),
    )
    mocker.patch("backend.api.live_auth.live_resource_permission_barrier", allowed)
    for name in ("live_resource_permission_barrier", "live_resource_access_barrier"):
        mocker.patch(f"backend.api.features.schedules.routes.{name}", allowed)
    mocker.patch(
        "backend.api.features.schedules.routes.get_user_team_ids",
        AsyncMock(return_value=[]),
    )


EXPECTED_OPERATIONS = {
    ("post", "/api/graphs/{graph_id}/schedules"): "postV1Create execution schedule",
    ("get", "/api/graphs/{graph_id}/schedules"): (
        "getV1List execution schedules for a graph"
    ),
    ("get", "/api/schedules"): "getV1List execution schedules for a user",
    ("get", "/api/schedules/followups"): "listCopilotFollowupSchedules",
    ("get", "/api/schedules/followups/paused"): "listPausedScheduledChats",
    (
        "post",
        "/api/schedules/followups/{schedule_key}/resume",
    ): "resumeScheduledChat",
    (
        "get",
        "/api/schedules/followups/{schedule_key}/cadence",
    ): "getScheduledChatCadence",
    (
        "post",
        "/api/schedules/followups/{schedule_key}/cadence",
    ): "setScheduledChatCadence",
    ("delete", "/api/schedules/{schedule_id}"): "deleteV1Delete execution schedule",
    ("patch", "/api/schedules/{schedule_id}"): "patchV1Update execution schedule",
}


@pytest.mark.parametrize(
    "method,path,operation_id",
    [(m, p, oid) for (m, p), oid in EXPECTED_OPERATIONS.items()],
)
def test_schedule_operation_is_published(method: str, path: str, operation_id: str):
    """The mounted surface is contract: the generated frontend client is built from it."""
    operation = real_app.openapi()["paths"][path][method]
    assert operation["operationId"] == operation_id
    assert operation["tags"] == ["v1", "schedules"]


def test_schedule_surface_has_no_other_operations():
    published = {
        (method, path)
        for path, operations in real_app.openapi()["paths"].items()
        for method, operation in operations.items()
        if "schedules" in operation["tags"] and "v1" in operation["tags"]
    }
    assert published == set(EXPECTED_OPERATIONS)


@pytest.mark.parametrize("path", sorted({p for _, p in EXPECTED_OPERATIONS}))
def test_schedule_path_is_served_by_this_module(path: str):
    handlers = {
        route.endpoint.__module__
        for route in real_app.routes
        if isinstance(route, APIRoute) and route.path == path
    }
    assert handlers == {"backend.api.features.schedules.routes"}


def test_followups_is_not_shadowed_by_the_schedule_id_route():
    """Only registration order keeps these apart; a GET on {schedule_id} would win."""
    paths = [
        route.path
        for route in real_app.routes
        if isinstance(route, APIRoute) and route.path.startswith("/api/schedules/")
    ]
    assert paths.index("/api/schedules/followups") < paths.index(
        "/api/schedules/{schedule_id}"
    )


def test_list_copilot_turn_schedules_filters_to_copilot_kind(
    mocker: pytest_mock.MockFixture,
    test_user_id: str,
) -> None:
    """GET /schedules/followups returns only CopilotTurnJobInfo items for the user.

    The route delegates to ``Scheduler.get_execution_schedules(kind="copilot_turn")``;
    we mock the client to make sure (a) the kind filter is forwarded and
    (b) any non-copilot rows are dropped from the response.
    """
    from backend.executor.scheduler import CopilotTurnJobInfo, GraphExecutionJobInfo

    copilot_info = CopilotTurnJobInfo(
        id="sched-1",
        name="copilot followup",
        next_run_time="2026-05-22T10:00:00+00:00",
        timezone="UTC",
        user_id=test_user_id,
        session_id="sess-1",
        message="check status",
        cron="0 9 * * *",
    )
    graph_info = GraphExecutionJobInfo(
        id="sched-2",
        name="graph run",
        next_run_time="2026-05-22T11:00:00+00:00",
        timezone="UTC",
        user_id=test_user_id,
        graph_id="g-1",
        graph_version=1,
        cron="0 10 * * *",
        input_data={},
    )

    mock_client = Mock()
    mock_client.get_execution_schedules = AsyncMock(
        return_value=[copilot_info, graph_info]
    )
    mocker.patch(
        "backend.api.features.schedules.routes.get_scheduler_client",
        return_value=mock_client,
    )

    response = client.get("/schedules/followups")

    assert response.status_code == 200
    body = response.json()
    assert len(body) == 1
    assert body[0]["id"] == "sched-1"
    assert body[0]["kind"] == "copilot_turn"
    assert body[0]["session_id"] == "sess-1"

    mock_client.get_execution_schedules.assert_awaited_once_with(
        user_id=test_user_id,
        kind="copilot_turn",
        organization_id="test-org",
        team_ids=[],
    )


def _job_info(**overrides) -> scheduler.GraphExecutionJobInfo:
    defaults = {
        "id": "sched-1",
        "name": "nightly",
        "next_run_time": "2026-01-01T03:00:00+00:00",
        "user_id": "user-1",
        "graph_id": "graph-1",
        "graph_version": 3,
        "cron": "0 3 * * *",
        "input_data": {},
    }
    defaults.update(overrides)
    return scheduler.GraphExecutionJobInfo(**defaults)


def _patch_scheduler(mocker: pytest_mock.MockFixture, **methods) -> Mock:
    scheduler_client = Mock(
        get_execution_schedule=AsyncMock(
            return_value=_job_info(organization_id="test-org")
        )
    )
    for name, value in methods.items():
        setattr(scheduler_client, name, value)
    mocker.patch(
        "backend.api.features.schedules.routes.get_scheduler_client",
        return_value=scheduler_client,
    )
    return scheduler_client


def test_list_graph_execution_schedules_scopes_to_the_graph(
    mocker: pytest_mock.MockFixture,
) -> None:
    sched = _patch_scheduler(
        mocker, get_graph_execution_schedules=AsyncMock(return_value=[_job_info()])
    )
    mocker.patch(
        "backend.api.features.schedules.routes.get_user_team_ids",
        AsyncMock(return_value=["team-9"]),
    )

    response = client.get("/graphs/graph-1/schedules")

    assert response.status_code == 200
    assert [s["id"] for s in response.json()] == ["sched-1"]
    assert sched.get_graph_execution_schedules.await_args.kwargs["graph_id"] == (
        "graph-1"
    )


def test_list_all_schedules_does_not_scope_to_a_graph(
    mocker: pytest_mock.MockFixture,
) -> None:
    """The user-wide route shares a scheduler method with the per-graph one, so
    passing a graph_id here would silently narrow it."""
    sched = _patch_scheduler(
        mocker, get_graph_execution_schedules=AsyncMock(return_value=[])
    )
    mocker.patch(
        "backend.api.features.schedules.routes.get_user_team_ids",
        AsyncMock(return_value=[]),
    )

    response = client.get("/schedules")

    assert response.status_code == 200
    assert "graph_id" not in sched.get_graph_execution_schedules.await_args.kwargs


def test_delete_schedule_returns_the_id(mocker: pytest_mock.MockFixture) -> None:
    sched = _patch_scheduler(
        mocker,
        get_execution_schedule=AsyncMock(return_value=_job_info()),
        delete_schedule=AsyncMock(),
    )
    mocker.patch(
        "backend.api.features.schedules.routes.forget.forget_scheduled_chat",
        AsyncMock(),
    )

    response = client.delete("/schedules/sched-1")

    assert response.status_code == 200
    assert response.json() == {"id": "sched-1"}
    assert sched.delete_schedule.await_args.args[0] == "sched-1"


def test_deleting_a_schedule_forgets_its_failure_streak(
    mocker: pytest_mock.MockFixture, test_user_id: str
) -> None:
    """A paused chat that is deleted must not stay listed as paused, raise
    its alert, or answer Resume."""
    _patch_scheduler(
        mocker,
        get_execution_schedule=AsyncMock(return_value=_job_info()),
        delete_schedule=AsyncMock(),
    )
    forget = mocker.patch(
        "backend.api.features.schedules.routes.forget.forget_scheduled_chat",
        AsyncMock(),
    )

    response = client.delete("/schedules/sched-1")

    assert response.status_code == 200
    forget.assert_awaited_once_with(test_user_id, "sched-1")


def test_a_retried_delete_still_forgets_the_streak(
    mocker: pytest_mock.MockFixture, test_user_id: str
) -> None:
    """The job went, then the streak cleanup failed: the retry finds no job,
    and must still clear the streak, or the chat stays listed as paused."""
    _patch_scheduler(
        mocker,
        get_execution_schedule=AsyncMock(side_effect=NotFoundError("gone")),
        delete_schedule=AsyncMock(side_effect=NotFoundError("gone")),
    )
    forget = mocker.patch(
        "backend.api.features.schedules.routes.forget.forget_scheduled_chat",
        AsyncMock(),
    )

    assert client.delete("/schedules/sched-1").status_code == 404
    forget.assert_awaited_once_with(test_user_id, "sched-1")


def test_a_delete_from_another_workspace_keeps_the_streak(
    mocker: pytest_mock.MockFixture,
) -> None:
    """Not found here is not gone: the schedule still runs in the workspace
    it belongs to, so its pause and alert stay with it."""

    async def lookup(schedule_id, *, user_id, organization_id=None, team_ids=None):
        if organization_id is not None:
            raise NotFoundError("not in this workspace")
        return _job_info()

    delete = AsyncMock()
    _patch_scheduler(
        mocker,
        get_execution_schedule=AsyncMock(side_effect=lookup),
        delete_schedule=delete,
    )
    forget = mocker.patch(
        "backend.api.features.schedules.routes.forget.forget_scheduled_chat",
        AsyncMock(),
    )

    assert client.delete("/schedules/sched-1").status_code == 404
    delete.assert_not_awaited()
    forget.assert_not_awaited()


def test_a_delete_whose_streak_cleanup_fails_still_reports_the_delete(
    mocker: pytest_mock.MockFixture,
) -> None:
    """The job is gone by then. A 500 would tell the owner the delete
    failed; the paused row it leaves is cleared by deleting it again."""
    _patch_scheduler(
        mocker,
        get_execution_schedule=AsyncMock(return_value=_job_info()),
        delete_schedule=AsyncMock(),
    )
    mocker.patch(
        "backend.api.features.schedules.routes.forget.forget_scheduled_chat",
        AsyncMock(side_effect=RuntimeError("database down")),
    )

    response = client.delete("/schedules/sched-1")

    assert response.status_code == 200
    assert response.json() == {"id": "sched-1"}


def _scheduled_chats_in_scope(
    mocker: pytest_mock.MockFixture, test_user_id: str, *routine_ids: str
) -> Mock:
    """The scheduler's copilot jobs this workspace sees: one per routine, and no routine
    of a team's expert, which has none."""
    mocker.patch(
        "backend.api.features.schedules.routes.scheduled_chats.team_routine_scopes",
        AsyncMock(return_value={}),
    )
    return _patch_scheduler(
        mocker,
        get_execution_schedules=AsyncMock(
            return_value=[
                scheduler.CopilotTurnJobInfo(
                    id=f"job-{routine_id}",
                    name=routine_id,
                    next_run_time="2026-10-12T09:00:00+00:00",
                    timezone="UTC",
                    user_id=test_user_id,
                    session_id="session-1",
                    message="check",
                    cron="* * * * *",
                    routine_id=routine_id,
                    organization_id="test-org",
                )
                for routine_id in routine_ids
            ]
        ),
    )


def test_paused_scheduled_chats_are_listed_for_the_caller(
    mocker: pytest_mock.MockFixture, test_user_id: str
) -> None:
    jobs = _scheduled_chats_in_scope(mocker, test_user_id, "routine-1")
    paused = PausedScheduledChat(
        schedule_key="routine-1",
        title="Discord monitor",
        session_id="session-1",
        reason="chat_link",
        provider="discord",
        summary="Paused: can't post to Discord",
        paused_at=datetime(2026, 10, 11, tzinfo=timezone.utc),
    )
    listing = mocker.patch(
        "backend.api.features.schedules.routes.scheduled_chats"
        ".list_paused_scheduled_chats",
        AsyncMock(return_value=[paused]),
    )

    response = client.get("/schedules/followups/paused")

    assert response.status_code == 200
    assert response.json()[0]["schedule_key"] == "routine-1"
    assert response.json()[0]["summary"] == "Paused: can't post to Discord"
    listing.assert_awaited_once_with(test_user_id)
    # Paused jobs count: the streak's pause is what stopped them.
    kwargs = jobs.get_execution_schedules.await_args.kwargs
    assert (kwargs["organization_id"], kwargs["include_paused"]) == ("test-org", True)


def test_a_paused_chat_of_another_workspace_is_not_listed(
    mocker: pytest_mock.MockFixture, test_user_id: str
) -> None:
    _scheduled_chats_in_scope(mocker, test_user_id, "routine-1")
    elsewhere = PausedScheduledChat(
        schedule_key="routine-2",
        title="Other org's monitor",
        session_id="session-2",
        reason="chat_link",
        provider="discord",
        summary="Paused: can't post to Discord",
        paused_at=datetime(2026, 10, 11, tzinfo=timezone.utc),
    )
    mocker.patch(
        "backend.api.features.schedules.routes.scheduled_chats"
        ".list_paused_scheduled_chats",
        AsyncMock(return_value=[elsewhere]),
    )

    response = client.get("/schedules/followups/paused")

    assert (response.status_code, response.json()) == (200, [])


@pytest.mark.parametrize(
    "method, path, target",
    [
        (
            "POST",
            "/schedules/followups/routine-2/resume",
            "scheduled_chats.resume_scheduled_chat",
        ),
        (
            "GET",
            "/schedules/followups/routine-2/cadence",
            "cadence_service.get_cadence",
        ),
        (
            "POST",
            "/schedules/followups/routine-2/cadence",
            "cadence_service.set_cadence",
        ),
    ],
    ids=["resume", "get-cadence", "set-cadence"],
)
def test_a_scheduled_chat_of_another_workspace_is_not_found(
    mocker: pytest_mock.MockFixture,
    test_user_id: str,
    method: str,
    path: str,
    target: str,
) -> None:
    _scheduled_chats_in_scope(mocker, test_user_id, "routine-1")
    acted = mocker.patch(f"backend.api.features.schedules.routes.{target}", AsyncMock())

    response = client.request(method, path, json={"cron": "0 * * * *"})

    assert response.status_code == 404
    acted.assert_not_awaited()


def test_resume_scheduled_chat_resumes_the_callers_chat(
    mocker: pytest_mock.MockFixture, test_user_id: str
) -> None:
    _scheduled_chats_in_scope(mocker, test_user_id, "routine-1")
    resume = mocker.patch(
        "backend.api.features.schedules.routes.scheduled_chats.resume_scheduled_chat",
        AsyncMock(return_value=True),
    )

    response = client.post("/schedules/followups/routine-1/resume")

    assert response.status_code == 200
    assert response.json() == {"resumed": True}
    resume.assert_awaited_once_with(test_user_id, "routine-1")


def test_resume_scheduled_chat_maps_nothing_paused_to_404(
    mocker: pytest_mock.MockFixture, test_user_id: str
) -> None:
    """A second click on an old card, or a chat resumed some other way."""
    _scheduled_chats_in_scope(mocker, test_user_id, "routine-1")
    mocker.patch(
        "backend.api.features.schedules.routes.scheduled_chats.resume_scheduled_chat",
        AsyncMock(return_value=False),
    )

    response = client.post("/schedules/followups/routine-1/resume")

    assert response.status_code == 404


def test_a_resume_the_scheduler_refuses_can_be_tried_again(
    mocker: pytest_mock.MockFixture, test_user_id: str
) -> None:
    _scheduled_chats_in_scope(mocker, test_user_id, "routine-1")
    mocker.patch(
        "backend.api.features.schedules.routes.scheduled_chats.resume_scheduled_chat",
        AsyncMock(side_effect=RuntimeError("scheduler down")),
    )

    response = client.post("/schedules/followups/routine-1/resume")

    assert response.status_code == 503


def _cadence(**overrides) -> cadence_service.ScheduledChatCadence:
    fields = dict(
        schedule_key="routine-1",
        title="Discord monitor",
        current="Every minute",
        timezone="America/Chicago",
        options=[
            cadence_service.CadenceOption(cron="0 * * * *", label="Every hour"),
        ],
    )
    fields.update(overrides)
    return cadence_service.ScheduledChatCadence(**fields)


def test_get_cadence_offers_the_callers_chat_its_cadences(
    mocker: pytest_mock.MockFixture, test_user_id: str
) -> None:
    _scheduled_chats_in_scope(mocker, test_user_id, "routine-1")
    get = mocker.patch(
        "backend.api.features.schedules.routes.cadence_service.get_cadence",
        AsyncMock(return_value=_cadence()),
    )

    response = client.get("/schedules/followups/routine-1/cadence")

    assert response.status_code == 200
    assert response.json()["options"] == [{"cron": "0 * * * *", "label": "Every hour"}]
    get.assert_awaited_once_with(test_user_id, "routine-1")


def test_set_cadence_applies_the_chosen_one(
    mocker: pytest_mock.MockFixture, test_user_id: str
) -> None:
    _scheduled_chats_in_scope(mocker, test_user_id, "routine-1")
    set_ = mocker.patch(
        "backend.api.features.schedules.routes.cadence_service.set_cadence",
        AsyncMock(return_value=_cadence(current="Every hour", options=[])),
    )

    response = client.post(
        "/schedules/followups/routine-1/cadence", json={"cron": "0 * * * *"}
    )

    assert response.status_code == 200
    assert response.json()["current"] == "Every hour"
    set_.assert_awaited_once_with(test_user_id, "routine-1", "0 * * * *")


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (cadence_service.CadenceNotOffered("* * * * *"), 400),
        (cadence_service.CadenceNotFound("routine-1"), 404),
        (cadence_service.ScheduledChatPaused("routine-1"), 409),
        (RuntimeError("scheduler down"), 503),
    ],
    ids=["not-offered", "not-found", "paused", "scheduler-down"],
)
def test_set_cadence_maps_each_refusal(
    mocker: pytest_mock.MockFixture, error: Exception, status: int, test_user_id: str
) -> None:
    _scheduled_chats_in_scope(mocker, test_user_id, "routine-1")
    mocker.patch(
        "backend.api.features.schedules.routes.cadence_service.set_cadence",
        AsyncMock(side_effect=error),
    )

    response = client.post(
        "/schedules/followups/routine-1/cadence", json={"cron": "* * * * *"}
    )

    assert response.status_code == status


def test_delete_schedule_maps_not_found_to_404(
    mocker: pytest_mock.MockFixture,
) -> None:
    _patch_scheduler(
        mocker,
        get_execution_schedule=AsyncMock(side_effect=NotFoundError("gone")),
        delete_schedule=AsyncMock(side_effect=NotFoundError("gone")),
    )
    mocker.patch(
        "backend.api.features.schedules.routes.forget.forget_scheduled_chat",
        AsyncMock(),
    )

    response = client.delete("/schedules/missing")

    assert response.status_code == 404


def test_a_delete_of_another_accounts_schedule_is_answered_as_a_missing_one(
    mocker: pytest_mock.MockFixture,
) -> None:
    """A schedule another account owns, which the scheduler refuses to show
    the caller, gets the same answer as a missing one, as an edit of it does.
    The schedule is left as it is, its streak with it: nothing is deleted or
    forgotten."""
    forget = mocker.patch(
        "backend.api.features.schedules.routes.forget.forget_scheduled_chat",
        AsyncMock(),
    )
    _patch_scheduler(
        mocker,
        get_execution_schedule=AsyncMock(
            side_effect=NotFoundError("Job #sched-1 not found.")
        ),
        delete_schedule=AsyncMock(side_effect=NotFoundError("gone")),
    )
    missing = client.delete("/schedules/sched-1")
    forget.reset_mock()
    delete = AsyncMock()
    _patch_scheduler(
        mocker,
        get_execution_schedule=AsyncMock(
            side_effect=NotAuthorizedError("User ID does not match the job's user ID")
        ),
        delete_schedule=delete,
    )

    theirs = client.delete("/schedules/sched-1")

    assert (theirs.status_code, theirs.json()) == (missing.status_code, missing.json())
    assert missing.status_code == 404
    delete.assert_not_awaited()
    forget.assert_not_awaited()


def test_update_schedule_rejects_an_empty_timezone(
    mocker: pytest_mock.MockFixture,
) -> None:
    """An empty timezone is a bad value, not an omitted one: it must not be
    silently ignored while the rest of the edit is saved."""
    sched = _patch_scheduler(mocker, update_execution_schedule=AsyncMock())

    response = client.patch("/schedules/sched-1", json={"timezone": ""})

    assert response.status_code == 422
    sched.update_execution_schedule.assert_not_awaited()


def test_update_schedule_forwards_only_the_sent_fields(
    mocker: pytest_mock.MockFixture,
) -> None:
    """Omitted fields go through as None so the scheduler keeps them, and the
    next run comes back in the schedule's own timezone, as on create."""
    updated = scheduler.GraphExecutionJobInfo(
        id="sched-1",
        name="Evening report",
        next_run_time="2026-10-12T22:30:00+00:00",
        timezone="America/New_York",
        user_id="test-user-id",
        graph_id="graph-1",
        graph_version=1,
        cron="30 18 * * 1,2,3,4,5",
        input_data={},
    )
    sched = _patch_scheduler(
        mocker, update_execution_schedule=AsyncMock(return_value=updated)
    )

    response = client.patch(
        "/schedules/sched-1",
        json={"name": "Evening report", "cron": "30 18 * * 1,2,3,4,5"},
    )

    assert response.status_code == 200
    assert response.json()["next_run_time"] == "2026-10-12T18:30:00-04:00"
    kwargs = sched.update_execution_schedule.await_args.kwargs
    assert kwargs["schedule_id"] == "sched-1"
    assert (kwargs["name"], kwargs["cron"]) == ("Evening report", "30 18 * * 1,2,3,4,5")
    assert (
        kwargs["user_timezone"],
        kwargs["input_data"],
        kwargs["input_credentials"],
    ) == (None, None, None)


@pytest.mark.parametrize(
    "error", [NotFoundError("gone"), NotAuthorizedError("not yours")]
)
def test_update_schedule_hides_other_users_schedules_behind_404(
    mocker: pytest_mock.MockFixture, error: Exception
) -> None:
    """A schedule someone else owns must look exactly like a missing one, so
    ids can't be probed by editing them."""
    _patch_scheduler(mocker, update_execution_schedule=AsyncMock(side_effect=error))

    response = client.patch("/schedules/sched-1", json={"cron": "0 9 * * 1-5"})

    assert response.status_code == 404


def test_someone_who_only_views_the_team_cannot_schedule_its_workflow(
    mocker: pytest_mock.MockFixture,
    test_user_id: str,
) -> None:
    """The schedule is tagged with the request's org and team, and its runs
    start there, which looking at the team doesn't cover. A billing manager is a member like any other there (`resource_roles_db_test.py`).
    """
    app.dependency_overrides[get_request_context] = lambda: RequestContext(
        user_id=test_user_id,
        org_id="test-org",
        team_id="team-1",
        is_org_owner=False,
        is_org_admin=True,
        is_org_billing_manager=True,
        is_team_admin=False,
        is_team_billing_manager=True,
        seat_status="ACTIVE",
        team_view_only=True,
    )
    mocker.patch(
        "backend.api.features.schedules.routes.graph_db.get_graph",
        AsyncMock(
            return_value=Mock(version=3, organization_id="test-org", team_id=None)
        ),
    )
    sched = _patch_scheduler(
        mocker, add_execution_schedule=AsyncMock(return_value=_job_info())
    )

    response = client.post(
        "/graphs/graph-1/schedules",
        json={"name": "nightly", "cron": "0 3 * * *", "inputs": {}},
    )

    assert response.status_code == 403, response.text
    sched.add_execution_schedule.assert_not_awaited()


def test_create_schedule_returns_404_for_an_unknown_graph(
    mocker: pytest_mock.MockFixture,
) -> None:
    mocker.patch(
        "backend.api.features.schedules.routes.graph_db.get_graph",
        AsyncMock(return_value=None),
    )

    response = client.post(
        "/graphs/graph-1/schedules",
        json={"name": "nightly", "cron": "0 3 * * *", "inputs": {}},
    )

    assert response.status_code == 404


def test_create_schedule_resolves_the_expert_when_none_is_given(
    mocker: pytest_mock.MockFixture,
) -> None:
    """Attribution for schedules made through the generic UI rests on this
    lookup; without it every such schedule loses its expert."""
    mocker.patch(
        "backend.api.features.schedules.routes.graph_db.get_graph",
        AsyncMock(
            return_value=Mock(version=3, organization_id="test-org", team_id=None)
        ),
    )
    mocker.patch(
        "backend.api.features.schedules.routes.experts_db.resolve_expert_for_graph",
        AsyncMock(return_value="expert-7"),
    )
    sched = _patch_scheduler(
        mocker, add_execution_schedule=AsyncMock(return_value=_job_info())
    )
    mocker.patch(
        "backend.api.features.schedules.routes.complete_onboarding_step", AsyncMock()
    )

    response = client.post(
        "/graphs/graph-1/schedules",
        json={
            "name": "nightly",
            "cron": "0 3 * * *",
            "inputs": {},
            "timezone": "Europe/Amsterdam",
        },
    )

    assert response.status_code == 200
    kwargs = sched.add_execution_schedule.await_args.kwargs
    assert kwargs["expert_id"] == "expert-7"
    assert kwargs["user_timezone"] == "Europe/Amsterdam"


def test_create_schedule_rejects_an_archived_expert(
    mocker: pytest_mock.MockFixture,
) -> None:
    """An explicit expert_id must be live and the caller's; an archived one
    would otherwise attribute the schedule's spend to a retired expert."""
    mocker.patch(
        "backend.api.features.schedules.routes.graph_db.get_graph",
        AsyncMock(
            return_value=Mock(version=3, organization_id="test-org", team_id=None)
        ),
    )
    mocker.patch(
        "backend.api.features.schedules.routes.experts_db.get_expert",
        AsyncMock(return_value=Mock(is_archived=True)),
    )

    response = client.post(
        "/graphs/graph-1/schedules",
        json={
            "name": "nightly",
            "cron": "0 3 * * *",
            "inputs": {},
            "timezone": "UTC",
            "expert_id": "expert-7",
        },
    )

    assert response.status_code == 404


def _skipping(state: str) -> RunsSkipped:
    return RunsSkipped(
        problem="key_removed",
        fingerprint="f1",
        since=datetime(2026, 11, 28, 9, tzinfo=timezone.utc),
        generation="g1",
        state=state,
    )


@pytest.mark.parametrize(
    "state, shown",
    [("raising", True), ("told", True), ("released", False), (None, False)],
)
def test_a_listed_schedule_carries_its_skipped_runs_view_not_the_notice(
    mocker: pytest_mock.MockFixture, state: str | None, shown: bool
) -> None:
    """The notice is the scheduler's own state. The page gets why the runs
    are skipped and since when, while they are: not once a run that started
    released the notice, or new inputs or keys dropped it."""
    _patch_scheduler(
        mocker,
        get_graph_execution_schedules=AsyncMock(
            return_value=[_job_info(runs_skipped=_skipping(state) if state else None)]
        ),
    )
    mocker.patch(
        "backend.api.features.schedules.routes.get_user_team_ids",
        AsyncMock(return_value=[]),
    )
    mocker.patch(
        "backend.api.features.schedules.routes.visible_graph_schedules",
        AsyncMock(side_effect=lambda schedules, user_id: schedules),
    )

    response = client.get("/schedules")

    assert response.status_code == 200
    [listed] = response.json()
    assert "runs_skipped" not in listed
    assert listed["skipped_runs"] == (
        {
            "problem": "key_removed",
            "since": "2026-11-28T09:00:00Z",
            "ended_share": None,
        }
        if shown
        else None
    )


def test_an_edited_schedule_answers_without_the_notice(
    mocker: pytest_mock.MockFixture,
) -> None:
    _patch_scheduler(
        mocker,
        update_execution_schedule=AsyncMock(
            return_value=_job_info(runs_skipped=_skipping("told"))
        ),
    )

    response = client.patch("/schedules/sched-1", json={"name": "Morning"})

    assert response.status_code == 200
    assert "runs_skipped" not in response.json()
    assert response.json()["skipped_runs"]["problem"] == "key_removed"


def test_the_published_schema_leaves_out_only_the_notice_and_gateway_steps(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """The document drops every schema no route reaches, and for this app
    that is the notice and what the MCP catalog tells Otto about a gateway. A
    model that starts being dropped is one the generated client would lose: it
    fails here until a route carries it or this list names it."""
    drop = mocker.spy(openapi_utils, "_drop_unreachable_schemas")
    real_app.openapi_schema = None

    real_app.openapi()

    assert drop.spy_return == [
        "MCPGateway",
        "MCPGatewayStep",
        "MCPGatewaySteps",
        "RunsSkipped",
    ]


def test_the_published_schema_carries_the_view_and_not_the_notice() -> None:
    """Out of the API, the notice can change without changing the client."""
    schemas = real_app.openapi()["components"]["schemas"]
    properties = schemas["GraphExecutionJobInfo"]["properties"]

    assert "RunsSkipped" not in schemas
    assert "runs_skipped" not in properties
    assert "skipped_runs" in properties
