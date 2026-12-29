"""Route tests for POST /sessions/{session_id}/continue (the Paused card's Keep going)."""

from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

import fastapi
import fastapi.testclient
import pytest
import pytest_mock

from backend.api.features.chat import admission
from backend.api.features.chat import continuation as continuation_routes
from backend.copilot import model as chat_model
from backend.copilot.active_turns import ConcurrentTurnLimitError
from backend.copilot.at_reset import cancel_resume_at_reset_in_background
from backend.copilot.chats import admission as chat_admission
from backend.copilot.constants import COPILOT_SYSTEM_PREFIX
from backend.copilot.continuation import KEEP_GOING_NOTE
from backend.copilot.executor import utils as executor_utils
from backend.copilot.model import ONBOARDING_INTERVIEW_KIND, ChatMessage, ChatSession
from backend.copilot.onboarding_interview import INTERVIEW_USER_MESSAGES_ONLY
from backend.copilot.rate_limit import RateLimitExceeded, RateLimitUnavailable

app = fastapi.FastAPI()
app.include_router(continuation_routes.router)
client = fastapi.testclient.TestClient(app)

SESSION_ID = "8d2f5c1e-2b7a-4c55-9d0e-3f6a1b2c4d5e"
URL = f"/sessions/{SESSION_ID}/continue"


@pytest.fixture(autouse=True)
def setup_app_auth(mock_jwt_user):
    from autogpt_libs.auth.dependencies import get_request_context
    from autogpt_libs.auth.jwt_utils import get_jwt_payload

    app.dependency_overrides[get_jwt_payload] = mock_jwt_user["get_jwt_payload"]
    app.dependency_overrides[get_request_context] = mock_jwt_user["get_request_context"]
    yield
    app.dependency_overrides.clear()


def _session(route: str = "platform") -> MagicMock:
    session = MagicMock()
    session.expert_id = None
    session.metadata.team_expert = False
    session.organization_id = None
    session.team_id = None
    session.metadata.llm_auth_provider = route
    session.metadata.llm_credential_id = None
    session.metadata.origin = "interactive"
    session.metadata.source_platform = None
    return session


@pytest.fixture
def chat(mocker: pytest_mock.MockerFixture):
    """Patch everything the route touches; tests flip what they need."""
    mocks = MagicMock()
    mocks.session = mocker.patch.object(
        continuation_routes,
        "get_writable_chat",
        new=AsyncMock(return_value=_session()),
    )
    mocks.paywall = mocker.patch.object(
        admission, "enforce_entitlement", new=AsyncMock()
    )
    mocks.codex_access = mocker.patch.object(
        continuation_routes, "enforce_codex_access_http", new=AsyncMock()
    )
    mocker.patch.object(
        chat_admission,
        "get_global_rate_limits",
        new=AsyncMock(return_value=(1_000_000, 5_000_000, "PRO")),
    )
    mocks.check_rate_limit = mocker.patch.object(
        chat_admission, "check_rate_limit", new=AsyncMock()
    )
    mocks.busy = mocker.patch.object(
        continuation_routes, "is_turn_in_flight", new=AsyncMock(return_value=False)
    )
    mocks.schedule = mocker.patch.object(
        continuation_routes, "schedule_chat_turn", new=AsyncMock(return_value="t-1")
    )
    mocker.patch.object(
        continuation_routes, "resolve_session_permissions", return_value=None
    )
    mocks.publish = mocker.patch.object(
        continuation_routes.stream_registry, "publish_chunk", new=AsyncMock()
    )
    mocks.cancel_resume = mocker.patch.object(
        continuation_routes, "cancel_resume_at_reset_in_background"
    )
    return mocks


def test_keep_going_starts_a_continuation_turn(chat):
    response = client.post(URL, json={"model": "standard"})

    assert response.status_code == 202
    assert response.json() == {"turn_id": "t-1"}
    kwargs = chat.schedule.await_args.kwargs
    assert kwargs["message"] == KEEP_GOING_NOTE
    assert kwargs["is_user_message"] is False
    assert kwargs["require_fresh_slot"] is True
    assert kwargs["dedupe_content"] is False
    assert kwargs["model"] == "standard"
    chat.paywall.assert_awaited_once()
    chat.check_rate_limit.assert_awaited_once()
    chat.publish.assert_awaited_once()


def test_body_is_optional(chat):
    assert client.post(URL).status_code == 202
    assert chat.schedule.await_args.kwargs["model"] is None


def test_a_running_turn_is_not_doubled(chat):
    chat.busy.return_value = True

    response = client.post(URL)

    assert response.status_code == 409
    chat.schedule.assert_not_awaited()


def test_an_out_of_budget_user_gets_the_usage_limit_envelope(chat):
    resets = datetime.now(UTC) + timedelta(hours=4)
    chat.check_rate_limit.side_effect = RateLimitExceeded("daily", resets)

    response = client.post(URL)

    assert response.status_code == 429
    detail = response.json()["detail"]
    assert detail["kind"] == "usage_limit"
    assert detail["resetsAt"] == int(resets.timestamp())
    chat.schedule.assert_not_awaited()


def test_an_unreadable_allowance_fails_closed(chat):
    chat.check_rate_limit.side_effect = RateLimitUnavailable()

    response = client.post(URL)

    assert response.status_code == 503
    chat.schedule.assert_not_awaited()


def test_a_chatgpt_chat_skips_the_platform_allowance(chat):
    chat.session.return_value = _session(route="codex")

    assert client.post(URL).status_code == 202
    chat.codex_access.assert_awaited_once()
    chat.paywall.assert_not_awaited()
    chat.check_rate_limit.assert_not_awaited()


def test_a_microsoft_365_chat_is_refused_and_nothing_is_sent(chat):
    """Keep going would hand Microsoft our system note as the user's message,
    on a connection with no tools and none of the task."""
    chat.session.return_value = _session(route="microsoft_365_copilot")

    response = client.post(URL)

    assert response.status_code == 409
    assert response.json()["detail"] == "unsupported_connection"
    chat.schedule.assert_not_awaited()
    chat.publish.assert_not_awaited()


def test_a_full_concurrency_cap_is_a_429(chat, chat_blocked_events, test_user_id):
    chat.schedule.side_effect = ConcurrentTurnLimitError("5 turns running", cap=5)

    assert client.post(URL).status_code == 429
    (event,) = chat_blocked_events
    assert (event["distinct_id"], event["limit"], event["surface"]) == (
        test_user_id,
        "concurrency",
        "chat",
    )
    assert event["cap"] == 5


def test_a_chat_taken_after_the_busy_check_is_a_409(chat):
    chat.schedule.return_value = None

    assert client.post(URL).status_code == 409
    chat.publish.assert_not_awaited()


def test_keep_going_cancels_a_pending_resume_at_reset(chat, test_user_id):
    # Only the resume: ``cancel_resume_at_reset_in_background`` leaves a
    # pending send alone (copilot/at_reset_test.py).
    assert client.post(URL).status_code == 202
    chat.cancel_resume.assert_called_once_with(SESSION_ID, test_user_id)


@pytest.mark.parametrize("refusal", ["busy", "duplicate"])
def test_a_keep_going_that_didnt_start_leaves_the_resume(chat, refusal):
    if refusal == "busy":
        chat.busy.return_value = True
    else:
        chat.schedule.return_value = None

    assert client.post(URL).status_code == 409
    chat.cancel_resume.assert_not_called()


def test_a_failing_resume_cancel_never_fails_keep_going(
    chat, mocker: pytest_mock.MockerFixture
):
    mocker.patch.object(
        continuation_routes,
        "cancel_resume_at_reset_in_background",
        cancel_resume_at_reset_in_background,
    )
    scheduler_down = MagicMock(
        cancel_at_reset_turn=AsyncMock(side_effect=RuntimeError("scheduler down"))
    )
    mocker.patch(
        "backend.copilot.at_reset.get_scheduler_client", return_value=scheduler_down
    )

    assert client.post(URL).status_code == 202
    chat.schedule.assert_awaited_once()


_PAUSE = f"{COPILOT_SYSTEM_PREFIX} Paused: checking in after a long run."


@pytest.fixture
def stored(mocker: pytest_mock.MockerFixture, chat: MagicMock) -> MagicMock:
    """The real scheduler and row store behind the route, over rows in memory.

    Mocked at the boundaries: the turn slot, the session lock, the queue and
    the database.
    """
    mocker.patch.object(
        continuation_routes,
        "schedule_chat_turn",
        new=executor_utils.schedule_chat_turn,
    )
    io = MagicMock()
    io.slot = MagicMock(admitted=True)
    io.session = ChatSession.new("test-user-id", dry_run=False)
    io.session.messages = [
        ChatMessage(role="user", content="Build the report"),
        ChatMessage(role="assistant", content=_PAUSE),
    ]

    @asynccontextmanager
    async def acquire(*_args, **_kwargs):
        yield io.slot

    @asynccontextmanager
    async def session_lock(_session_id: str):
        yield True

    # The live tenancy barrier reads memberships in a database transaction;
    # the sync TestClient would run it on its own event loop, which leaves the
    # shared Prisma client unusable for every later test in the process.
    @asynccontextmanager
    async def allowed(*_args, **_kwargs):
        yield True

    mocker.patch.object(executor_utils, "live_resource_access_barrier", new=allowed)
    mocker.patch.object(executor_utils, "acquire_turn_slot", new=acquire)
    io.dispatch = mocker.patch.object(executor_utils, "dispatch_turn", new=AsyncMock())
    mocker.patch.object(chat_model, "_get_session_lock", new=session_lock)
    mocker.patch.object(
        chat_model, "get_chat_session", new=AsyncMock(return_value=io.session)
    )
    io.save = mocker.patch.object(chat_model, "_save_session_to_db", new=AsyncMock())
    mocker.patch.object(
        chat_model,
        "chat_db",
        return_value=MagicMock(get_next_sequence=AsyncMock(return_value=2)),
    )
    mocker.patch.object(chat_model, "cache_chat_session", new=AsyncMock())
    return io


def _notes(session: ChatSession) -> int:
    return [m.content for m in session.messages].count(KEEP_GOING_NOTE)


def test_a_chat_another_turn_holds_is_a_409_and_saves_nothing(stored):
    # /stream and /continue both found the chat idle; /stream reserved it
    # first, so this request only refreshed the slot.
    stored.slot.admitted = False

    assert client.post(URL).status_code == 409
    assert _notes(stored.session) == 0
    stored.save.assert_not_awaited()
    stored.dispatch.assert_not_awaited()


def test_a_double_click_starts_one_turn(stored):
    first = client.post(URL)
    stored.slot.admitted = False  # the first click's turn holds the chat now
    second = client.post(URL)

    assert (first.status_code, second.status_code) == (202, 409)
    assert _notes(stored.session) == 1
    stored.dispatch.assert_awaited_once()


@pytest.mark.parametrize(
    "rows_after_the_note",
    [
        pytest.param(["Two of three sections done.", _PAUSE], id="assistant-rows"),
        pytest.param([], id="nothing"),
    ],
)
def test_keep_going_again_after_a_continuation_left_no_user_row(
    stored, rows_after_the_note: list[str]
):
    # The earlier note is still in the chat's trailing assistant run.
    stored.session.messages += [
        ChatMessage(role="assistant", content=KEEP_GOING_NOTE),
        *(ChatMessage(role="assistant", content=row) for row in rows_after_the_note),
    ]

    response = client.post(URL)

    assert response.status_code == 202
    assert stored.session.messages[-1].content == KEEP_GOING_NOTE
    assert _notes(stored.session) == 2
    stored.dispatch.assert_awaited_once()


def test_an_onboarding_interview_takes_no_continuation(
    chat, mocker: pytest_mock.MockerFixture
):
    """A continuation is a system note, and an interview takes only the
    user's own messages."""
    session = _session()
    session.metadata.kind = ONBOARDING_INTERVIEW_KIND
    chat.session.return_value = session
    admit = mocker.patch.object(
        continuation_routes,
        "admit_onboarding_interview_turn",
        new=AsyncMock(
            side_effect=fastapi.HTTPException(
                status_code=422, detail=INTERVIEW_USER_MESSAGES_ONLY
            )
        ),
    )

    response = client.post(URL)

    assert response.status_code == 422
    assert admit.await_args.kwargs == {"is_user_message": False}
    chat.schedule.assert_not_awaited()


def test_keep_going_is_refused_when_the_expert_is_over_budget(chat, mocker):
    from backend.util.exceptions import ExpertRunPausedError

    session = _session()
    session.expert_id = "expert-1"
    chat.session.return_value = session
    gate = mocker.patch.object(
        chat_admission.expert_scheduling,
        "enforce_expert_chat_budget",
        new=AsyncMock(
            side_effect=ExpertRunPausedError(
                "Maria hit her weekly credit budget", "expert-1"
            )
        ),
    )

    response = client.post(URL, json={"model": "standard"})

    assert response.status_code == 429
    assert "weekly credit budget" in response.json()["detail"]["message"]
    gate.assert_awaited_once()
    chat.schedule.assert_not_awaited()


def test_keep_going_skips_the_expert_gate_for_ottos_own_session(chat, mocker):
    gate = mocker.patch.object(
        chat_admission.expert_scheduling,
        "enforce_expert_chat_budget",
        new=AsyncMock(),
    )

    response = client.post(URL, json={"model": "standard"})

    assert response.status_code == 202
    gate.assert_not_awaited()
