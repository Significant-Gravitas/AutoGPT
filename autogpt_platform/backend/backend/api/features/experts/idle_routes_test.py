"""Tests for the routes an owner manages an expert's idle instructions through.

The routes hand off to ``idle_instructions``. What is tested here is that
hand-off, the owner check (another account's expert is a 404, never data), and
how each failure reaches the app.
"""

from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import fastapi
import fastapi.testclient
import pytest
import pytest_mock
from autogpt_libs.auth.dependencies import get_request_context
from autogpt_libs.auth.jwt_utils import get_jwt_payload

from backend.api.features.experts import idle_routes
from backend.api.features.experts.idle_instructions import (
    IdleInstruction,
    IdleInstructionInvalidError,
    IdleInstructionNotFoundError,
)

app = fastapi.FastAPI()
app.include_router(idle_routes.router)
client = fastapi.testclient.TestClient(app)

_DB = "backend.api.features.experts.idle_routes.idle_db"
_NOW = datetime(2026, 12, 19, tzinfo=UTC)
_IDLE = IdleInstruction(
    id="idle-1",
    expert_id="expert-1",
    prompt="Tidy the backlog.",
    workflow_id=None,
    idle_minutes=60,
    cooldown_minutes=None,
    paused=False,
    count_automation_activity=False,
    use_connected_services=False,
    active_days=[],
    active_start_minute=None,
    active_end_minute=None,
    active_timezone=None,
    last_run_at=None,
    last_run_session_id=None,
    last_skip_reason=None,
    created_at=_NOW,
    updated_at=_NOW,
)
_URL = "/expert-1/idle-instruction"


@pytest.fixture(autouse=True)
def setup_app_auth(mock_jwt_user):
    app.dependency_overrides[get_jwt_payload] = mock_jwt_user["get_jwt_payload"]
    app.dependency_overrides[get_request_context] = mock_jwt_user["get_request_context"]
    yield
    app.dependency_overrides.clear()


@pytest.fixture(autouse=True)
def paid_expert(mocker: pytest_mock.MockerFixture):
    """PUT and resume check the expert's organization plan. Tests that need a
    missing expert still see a 404 from ``_require_expert``."""
    return mocker.patch.object(
        idle_routes,
        "expert_paid_for",
        AsyncMock(return_value=SimpleNamespace(is_archived=False)),
    )


def _expert(mocker: pytest_mock.MockerFixture, expert: object) -> AsyncMock:
    return mocker.patch.object(
        idle_routes.experts_db, "get_expert", AsyncMock(return_value=expert)
    )


def test_get_returns_the_owners_instruction(
    mocker: pytest_mock.MockerFixture, test_user_id: str
):
    _expert(mocker, SimpleNamespace(is_archived=False))
    read = mocker.patch(f"{_DB}.get_idle_instruction", AsyncMock(return_value=_IDLE))

    response = client.get(_URL)

    assert response.status_code == 200
    assert response.json()["prompt"] == "Tidy the backlog."
    read.assert_awaited_once_with(test_user_id, "expert-1")


def test_get_is_null_when_none_is_set(mocker: pytest_mock.MockerFixture):
    _expert(mocker, SimpleNamespace(is_archived=False))
    mocker.patch(f"{_DB}.get_idle_instruction", AsyncMock(return_value=None))

    response = client.get(_URL)

    assert response.status_code == 200
    assert response.json() is None


@pytest.mark.parametrize(
    "method,url,body",
    [
        ("get", _URL, None),
        ("put", _URL, {"prompt": "Do it."}),
        ("post", f"{_URL}/pause", None),
        ("post", f"{_URL}/resume", None),
        ("delete", _URL, None),
    ],
)
def test_another_users_expert_is_a_404_and_nothing_is_touched(
    mocker: pytest_mock.MockerFixture, method: str, url: str, body: dict | None
):
    """Someone else's expert (or a made-up id) looks the same as a missing one,
    on every route, and never reaches the data layer."""
    _expert(mocker, None)
    db = mocker.patch(_DB)

    response = getattr(client, method)(url, **({"json": body} if body else {}))

    assert response.status_code == 404
    assert db.mock_calls == []


def test_an_archived_expert_is_a_404(mocker: pytest_mock.MockerFixture):
    _expert(mocker, SimpleNamespace(is_archived=True))
    db = mocker.patch(_DB)

    assert client.get(_URL).status_code == 404
    assert db.mock_calls == []


def test_put_sets_the_instruction_for_the_caller(
    mocker: pytest_mock.MockerFixture, test_user_id: str, paid_expert
):
    _expert(mocker, SimpleNamespace(is_archived=False))
    saved = mocker.patch(f"{_DB}.set_idle_instruction", AsyncMock(return_value=_IDLE))

    response = client.put(
        _URL, json={"prompt": "Tidy the backlog.", "idle_minutes": 30}
    )

    assert response.status_code == 200
    user, expert, data = saved.await_args.args
    assert (user, expert) == (test_user_id, "expert-1")
    assert data.prompt == "Tidy the backlog."
    assert data.idle_minutes == 30
    assert data.cooldown_minutes is None
    paid_expert.assert_awaited()


def test_put_passes_the_idle_definition_through(
    mocker: pytest_mock.MockerFixture,
):
    _expert(mocker, SimpleNamespace(is_archived=False))
    saved = mocker.patch(f"{_DB}.set_idle_instruction", AsyncMock(return_value=_IDLE))

    response = client.put(
        _URL,
        json={
            "prompt": "Tidy.",
            "count_automation_activity": True,
            "active_days": [0, 1, 2, 3, 4],
            "active_start_minute": 540,
            "active_end_minute": 1020,
            "active_timezone": "America/New_York",
        },
    )

    assert response.status_code == 200
    data = saved.await_args.args[2]
    assert data.count_automation_activity is True
    assert data.active_days == [0, 1, 2, 3, 4]
    assert (data.active_start_minute, data.active_end_minute) == (540, 1020)
    assert data.active_timezone == "America/New_York"


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"prompt": "   "},
        {"prompt": "x", "idle_minutes": 1},
        {"prompt": "x", "cooldown_minutes": 0},
        {"prompt": "x", "active_days": [1]},  # no timezone
        {"prompt": "x", "active_start_minute": 540},  # no end
        {"prompt": "x", "active_days": [9], "active_timezone": "UTC"},
        {"prompt": "x", "active_days": [1], "active_timezone": "Nowhere/Land"},
    ],
)
def test_put_rejects_nothing_to_run_and_out_of_range_times(
    mocker: pytest_mock.MockerFixture, body: dict
):
    _expert(mocker, SimpleNamespace(is_archived=False))
    saved = mocker.patch(f"{_DB}.set_idle_instruction", AsyncMock())

    assert client.put(_URL, json=body).status_code == 422
    saved.assert_not_awaited()


def test_put_with_a_workflow_that_is_not_installed_is_a_400(
    mocker: pytest_mock.MockerFixture,
):
    _expert(mocker, SimpleNamespace(is_archived=False))
    mocker.patch(
        f"{_DB}.set_idle_instruction",
        AsyncMock(side_effect=IdleInstructionInvalidError("not installed")),
    )

    response = client.put(
        _URL,
        json={
            "workflow_id": "someone-elses-workflow",
            "use_connected_services": True,
        },
    )

    assert response.status_code == 400


def test_pause_and_resume_flip_the_flag(mocker: pytest_mock.MockerFixture):
    _expert(mocker, SimpleNamespace(is_archived=False))
    paused = mocker.patch(
        f"{_DB}.set_idle_paused",
        AsyncMock(return_value=_IDLE.model_copy(update={"paused": True})),
    )

    assert client.post(f"{_URL}/pause").json()["paused"] is True
    assert paused.await_args.kwargs == {"paused": True}
    client.post(f"{_URL}/resume")
    assert paused.await_args.kwargs == {"paused": False}


def test_pause_without_an_instruction_is_a_404(mocker: pytest_mock.MockerFixture):
    _expert(mocker, SimpleNamespace(is_archived=False))
    mocker.patch(
        f"{_DB}.set_idle_paused",
        AsyncMock(side_effect=IdleInstructionNotFoundError("expert-1")),
    )

    assert client.post(f"{_URL}/pause").status_code == 404


def test_delete_removes_it(mocker: pytest_mock.MockerFixture, test_user_id: str):
    _expert(mocker, SimpleNamespace(is_archived=False))
    gone = mocker.patch(f"{_DB}.delete_idle_instruction", AsyncMock())

    response = client.delete(_URL)

    assert response.status_code == 204
    gone.assert_awaited_once_with(test_user_id, "expert-1")


def test_delete_without_an_instruction_is_a_404(mocker: pytest_mock.MockerFixture):
    _expert(mocker, SimpleNamespace(is_archived=False))
    mocker.patch(
        f"{_DB}.delete_idle_instruction",
        AsyncMock(side_effect=IdleInstructionNotFoundError("expert-1")),
    )

    assert client.delete(_URL).status_code == 404
