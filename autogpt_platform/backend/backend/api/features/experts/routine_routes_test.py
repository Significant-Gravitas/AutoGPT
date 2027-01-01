"""Tests for the routes an owner manages an expert's, or Otto's, routines through.

The routes are thin: each checks the routine is the caller's, then hands off
to ``routines``. What is tested here is that hand-off, the owner check, and
how each failure reaches the app.
"""

from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import fastapi
import fastapi.testclient
import prisma.models
import pytest
import pytest_mock
from autogpt_libs.auth.dependencies import get_request_context
from autogpt_libs.auth.jwt_utils import get_jwt_payload

from backend.api.features.experts import routine_routes
from backend.api.features.experts.models import ExpertRoutine
from backend.copilot.scheduled_chats.run_log import RoutineRun
from backend.data.entitlement import enforce_payment_paywall
from backend.util.exceptions import (
    NotAuthorizedError,
    RoutineChangingError,
    RoutineNotFoundError,
    RoutineUnansweredAsksError,
    RoutineUnreadableLimitsError,
)

app = fastapi.FastAPI()
app.include_router(routine_routes.router)
app.include_router(routine_routes.account_router)
client = fastapi.testclient.TestClient(app)

_DB = "backend.api.features.experts.routine_routes.routines_db"
_ROUTINE = ExpertRoutine(
    id="routine-1", expert_id="expert-1", title="Digest", prompt="Summarise."
)


@pytest.fixture(autouse=True)
def setup_app_auth(mock_jwt_user):
    app.dependency_overrides[get_jwt_payload] = mock_jwt_user["get_jwt_payload"]
    app.dependency_overrides[get_request_context] = mock_jwt_user["get_request_context"]
    yield
    app.dependency_overrides.clear()


@pytest.fixture(autouse=True)
def experts_in_the_requests_org(mocker: pytest_mock.MockerFixture, mock_jwt_user):
    """Switching a routine on reads the plan of its expert's organization,
    finding the expert in the database: each one asked about here is the
    caller's, in the request's organization, whose plan lets them."""
    org_id = mock_jwt_user["get_request_context"]().org_id
    mocker.patch(
        "backend.api.features.experts.tenancy.experts_db",
        return_value=SimpleNamespace(
            get_expert=AsyncMock(return_value=SimpleNamespace(organization_id=org_id))
        ),
    )


def _expert(mocker: pytest_mock.MockerFixture, expert: object) -> AsyncMock:
    return mocker.patch.object(
        routine_routes.experts_db, "get_expert", AsyncMock(return_value=expert)
    )


def test_list_returns_the_owners_routines(
    mocker: pytest_mock.MockerFixture, test_user_id: str
):
    _expert(mocker, SimpleNamespace(is_archived=False))
    listed = mocker.patch(f"{_DB}.list_routines", AsyncMock(return_value=[_ROUTINE]))

    response = client.get("/expert-1/routines")

    assert response.status_code == 200
    assert [r["id"] for r in response.json()] == ["routine-1"]
    listed.assert_awaited_once_with(test_user_id, "expert-1")


@pytest.mark.parametrize(
    "expert",
    [None, SimpleNamespace(is_archived=True)],
    ids=["someone-elses-or-missing", "archived"],
)
def test_list_hides_an_expert_that_isnt_the_callers_to_use(
    mocker: pytest_mock.MockerFixture, expert: object
):
    _expert(mocker, expert)
    listed = mocker.patch(f"{_DB}.list_routines", AsyncMock())

    response = client.get("/expert-1/routines")

    assert response.status_code == 404
    listed.assert_not_awaited()


def test_enable_and_disable_return_the_routine_as_it_now_stands(
    mocker: pytest_mock.MockerFixture, test_user_id: str
):
    on = _ROUTINE.model_copy(update={"enabled": True})
    enable = mocker.patch(f"{_DB}.enable_routine", AsyncMock(return_value=on))
    disable = mocker.patch(f"{_DB}.disable_routine", AsyncMock(return_value=_ROUTINE))

    turned_on = client.post("/expert-1/routines/routine-1/enable")
    turned_off = client.post("/expert-1/routines/routine-1/disable")

    assert turned_on.status_code == 200 and turned_on.json()["enabled"] is True
    assert turned_off.status_code == 200 and turned_off.json()["enabled"] is False
    enable.assert_awaited_once_with(test_user_id, "expert-1", "routine-1")
    disable.assert_awaited_once_with(test_user_id, "expert-1", "routine-1")


@pytest.mark.parametrize(
    "error, status, detail",
    [
        (RoutineNotFoundError("routine-1"), 404, "Routine not found"),
        (
            RoutineUnansweredAsksError("needs answers"),
            409,
            "This routine needs a few answers before it can run.",
        ),
        (
            ValueError("That time has already passed"),
            400,
            "This routine can't run as it is. Change it in chat.",
        ),
        (
            RoutineChangingError("routine-1"),
            503,
            "This routine was being changed just now. Try again.",
        ),
        (
            RoutineUnreadableLimitsError("Delete it and set it up again in chat."),
            400,
            "Delete it and set it up again in chat.",
        ),
    ],
    ids=["someone-elses", "unanswered", "cant-run", "changing", "unreadable-limits"],
)
def test_enable_says_why_it_could_not(
    mocker: pytest_mock.MockerFixture, error: Exception, status: int, detail: str
):
    mocker.patch(f"{_DB}.enable_routine", AsyncMock(side_effect=error))

    response = client.post("/expert-1/routines/routine-1/enable")

    assert response.status_code == status
    assert response.json()["detail"] == detail


def test_enable_leaves_lost_access_to_the_app(mocker: pytest_mock.MockerFixture):
    """The app answers it with 403. A 400 would send the owner to change the
    routine in chat, which can't bring their access back."""
    mocker.patch(
        f"{_DB}.enable_routine", AsyncMock(side_effect=NotAuthorizedError("gone"))
    )

    with pytest.raises(NotAuthorizedError):
        client.post("/routines/routine-1/enable")


def test_disable_hides_someone_elses_routine(mocker: pytest_mock.MockerFixture):
    mocker.patch(
        f"{_DB}.disable_routine",
        AsyncMock(side_effect=RoutineNotFoundError("routine-1")),
    )

    assert client.post("/expert-1/routines/routine-1/disable").status_code == 404


def test_delete_that_fails_can_be_tried_again(
    mocker: pytest_mock.MockerFixture, test_user_id: str
):
    delete = mocker.patch(
        f"{_DB}.delete_routine",
        AsyncMock(side_effect=[RoutineChangingError("routine-1"), None]),
    )

    first = client.delete("/expert-1/routines/routine-1")
    second = client.delete("/expert-1/routines/routine-1")

    assert first.status_code == 503
    assert first.json()["detail"] == (
        "This routine couldn't be removed just now. Try again."
    )
    assert second.status_code == 204
    delete.assert_awaited_with(test_user_id, "expert-1", "routine-1")


def test_delete_the_scheduler_stops_finishes_when_tried_again(
    mocker: pytest_mock.MockerFixture,
):
    # The real delete runs here: a job the scheduler can't remove keeps the
    # row, so the routine stays listed and the retry removes both.
    row = SimpleNamespace(id="routine-1", expertId="expert-1", scheduleIds=["job-1"])
    mocker.patch(f"{_DB}._owned_routine", AsyncMock(return_value=row))
    scheduler = mocker.MagicMock(
        delete_schedule=AsyncMock(side_effect=[ConnectionError("down"), None])
    )
    mocker.patch(f"{_DB}.get_scheduler_client", return_value=scheduler)
    table = mocker.MagicMock(delete_many=AsyncMock(return_value=1))
    mocker.patch.object(prisma.models.ExpertRoutine, "prisma", return_value=table)
    mocker.patch(f"{_DB}.forget_routine", AsyncMock())

    first = client.delete("/expert-1/routines/routine-1")
    table.delete_many.assert_not_awaited()
    second = client.delete("/expert-1/routines/routine-1")

    assert first.status_code == 503
    assert second.status_code == 204
    assert scheduler.delete_schedule.await_count == 2
    table.delete_many.assert_awaited_once()


def test_delete_hides_someone_elses_routine(mocker: pytest_mock.MockerFixture):
    mocker.patch(
        f"{_DB}.delete_routine",
        AsyncMock(side_effect=RoutineNotFoundError("routine-1")),
    )

    assert client.delete("/expert-1/routines/routine-1").status_code == 404


def test_runs_are_read_for_the_owner_only(
    mocker: pytest_mock.MockerFixture, test_user_id: str
):
    mocker.patch(f"{_DB}.get_owned_routine", AsyncMock(return_value=_ROUTINE))
    run = RoutineRun(
        turn_id="turn-1",
        status="failed",
        reason="It hit a limit.",
        started_at=datetime(2026, 12, 14, 9, tzinfo=UTC),
    )
    runs = mocker.patch.object(
        routine_routes, "list_routine_runs", AsyncMock(return_value=[run])
    )

    response = client.get("/expert-1/routines/routine-1/runs")

    assert response.status_code == 200
    assert response.json()[0]["reason"] == "It hit a limit."
    runs.assert_awaited_once_with(test_user_id, "routine-1")


def test_runs_of_someone_elses_routine_are_not_read(
    mocker: pytest_mock.MockerFixture,
):
    mocker.patch(
        f"{_DB}.get_owned_routine",
        AsyncMock(side_effect=RoutineNotFoundError("routine-1")),
    )
    runs = mocker.patch.object(routine_routes, "list_routine_runs", AsyncMock())

    response = client.get("/expert-1/routines/routine-1/runs")

    assert response.status_code == 404
    runs.assert_not_awaited()


# Otto's: the account's own, found with no expert and only in the organization
# the request names.


def test_ottos_routines_are_managed_in_the_requests_organization(
    mocker: pytest_mock.MockerFixture, test_user_id: str, mock_jwt_user
):
    org_id = mock_jwt_user["get_request_context"]().org_id
    routine = _ROUTINE.model_copy(update={"expert_id": None})
    on = routine.model_copy(update={"enabled": True})
    listed = mocker.patch(f"{_DB}.list_routines", AsyncMock(return_value=[routine]))
    enable = mocker.patch(f"{_DB}.enable_routine", AsyncMock(return_value=on))
    disable = mocker.patch(f"{_DB}.disable_routine", AsyncMock(return_value=routine))
    delete = mocker.patch(f"{_DB}.delete_routine", AsyncMock())

    in_list = client.get("/routines")
    turned_on = client.post("/routines/routine-1/enable")
    turned_off = client.post("/routines/routine-1/disable")
    deleted = client.delete("/routines/routine-1")

    assert [r["id"] for r in in_list.json()] == ["routine-1"]
    assert turned_on.status_code == 200 and turned_on.json()["enabled"] is True
    assert turned_off.status_code == 200 and turned_off.json()["enabled"] is False
    assert deleted.status_code == 204
    listed.assert_awaited_once_with(test_user_id, None, organization_id=org_id)
    for call in (enable, disable, delete):
        call.assert_awaited_once_with(
            test_user_id, None, "routine-1", organization_id=org_id
        )


def test_ottos_runs_are_read_only_once_the_routine_is_found(
    mocker: pytest_mock.MockerFixture, test_user_id: str, mock_jwt_user
):
    org_id = mock_jwt_user["get_request_context"]().org_id
    owned = mocker.patch(
        f"{_DB}.get_owned_routine",
        AsyncMock(side_effect=[_ROUTINE, RoutineNotFoundError("routine-1")]),
    )
    runs = mocker.patch.object(
        routine_routes, "list_routine_runs", AsyncMock(return_value=[])
    )

    assert client.get("/routines/routine-1/runs").json() == []
    assert client.get("/routines/routine-1/runs").status_code == 404
    owned.assert_awaited_with(test_user_id, None, "routine-1", organization_id=org_id)
    runs.assert_awaited_once_with(test_user_id, "routine-1")


@pytest.mark.parametrize(
    "method, path, function",
    [
        ("GET", "/routines", "list_routines"),
        ("POST", "/routines/routine-1/enable", "enable_routine"),
        ("POST", "/routines/routine-1/disable", "disable_routine"),
        ("DELETE", "/routines/routine-1", "delete_routine"),
    ],
)
def test_someone_elses_routine_is_not_ottos(
    mocker: pytest_mock.MockerFixture, method: str, path: str, function: str
):
    mocker.patch(
        f"{_DB}.{function}", AsyncMock(side_effect=RoutineNotFoundError("routine-1"))
    )

    response = client.request(method, path)

    assert response.status_code == 404
    assert response.json()["detail"] == "Routine not found"


def test_enabling_ottos_routine_needs_a_plan(mocker: pytest_mock.MockerFixture):
    enable = mocker.patch(f"{_DB}.enable_routine", AsyncMock())

    async def no_plan():
        raise fastapi.HTTPException(402, "A plan is needed")

    app.dependency_overrides[enforce_payment_paywall] = no_plan

    assert client.post("/routines/routine-1/enable").status_code == 402
    enable.assert_not_awaited()
