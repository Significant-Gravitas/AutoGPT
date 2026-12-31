"""Tests for chat API routes: session title update, file attachment validation, usage, and rate limiting."""

import asyncio
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import get_args
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import fastapi
import fastapi.testclient
import httpx
import pytest
import pytest_mock
from autogpt_libs.auth.dependencies import get_request_context
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from autogpt_libs.auth.models import RequestContext
from pydantic import SecretStr
from sentry_sdk.integrations.asgi import SentryAsgiMiddleware

from backend.api.features.chat import routes as chat_routes
from backend.api.features.chat.routes import (
    QueuePendingMessageRequest,
    StreamChatRequest,
    _strip_injected_context,
)
from backend.copilot import pending_messages as pending_messages_module
from backend.copilot import transports as chat_transports
from backend.copilot.active_turns import ConcurrentTurnLimitError
from backend.copilot.at_reset import cancel_resume_at_reset_in_background
from backend.copilot.background_task import BackgroundSessionState
from backend.copilot.chats import admission as chat_admission
from backend.copilot.chats import attempt as chat_attempt
from backend.copilot.chats import dispatch as chat_dispatch
from backend.copilot.chats import send as chat_send
from backend.copilot.chats import sessions as chat_sessions
from backend.copilot.chats import start as chat_start
from backend.copilot.chats.models import ChatRoute
from backend.copilot.config import CopilotLlmAuthProvider
from backend.copilot.constants import (
    BUDGET_EXHAUSTED_NOTICE,
    EMPTY_COMPLETION_NOTICE,
    NO_COMMENTARY_NOTICE,
    STREAM_INCOMPLETE_MARKER,
)
from backend.copilot.continuation import KEEP_GOING_NOTE
from backend.copilot.db import PaginatedMessages
from backend.copilot.expert_kickoff import expert_kickoff_message_id
from backend.copilot.model import (
    ONBOARDING_INTERVIEW_KIND,
    AutopilotMode,
    ChatMessage,
    ChatSession,
    ChatSessionGroup,
    ChatSessionInfo,
    ChatSessionMetadata,
    SessionIdConflictError,
)
from backend.copilot.offers import EntitlementUnavailable
from backend.copilot.onboarding_interview import (
    INTERVIEW_NO_CONNECTION_CHANGE,
    INTERVIEW_TURN_CAP,
    InterviewTurnPlan,
)
from backend.copilot.pending_messages import PendingMessage
from backend.copilot.rate_limit import SubscriptionTier, UserPaywalledError
from backend.copilot.response_model import (
    StreamFinish,
    StreamReasoningDelta,
    StreamStatus,
    StreamTextDelta,
    StreamToolInputStart,
)
from backend.copilot.session_permissions import resolve_session_permissions
from backend.copilot.tools.local_pc_machine import (
    MachineControlError,
    MachineNotConnectedError,
    MachineSessionBinding,
)
from backend.copilot.tools.local_pc_shim import ShimHello
from backend.copilot.tools.models import ExpertSoulUpdatedResponse
from backend.copilot.tree import ENVELOPE_KEY, HELD_IN_TREES_KEY, TREE_KEY
from backend.data import db_accessors
from backend.data.entitlement import paywall_message
from backend.data.model import HostScopedCredentials, OAuth2Credentials
from backend.data.workspace_scope import WorkspaceScope
from backend.integrations.codex.auth_bundle import (
    CodexAuthBundleV1,
    CodexAuthTokensV1,
    encode_provider_state,
)
from backend.integrations.oauth.microsoft_365_copilot import (
    Microsoft365CopilotDeviceAuthHandler,
)
from backend.integrations.providers import ProviderName
from backend.platform_linking.models import BotChatRequest
from backend.util.exceptions import DatabaseError, ExpertRunPausedError, NotFoundError
from backend.util.sandbox_limits import SandboxLimitError
from backend.util.settings import BehaveAs

app = fastapi.FastAPI()
app.include_router(chat_routes.router)


@app.exception_handler(NotFoundError)
async def _not_found_handler(
    request: fastapi.Request, exc: NotFoundError
) -> fastapi.responses.JSONResponse:
    """Mirror the production NotFoundError → 404 mapping from the REST app."""
    return fastapi.responses.JSONResponse(status_code=404, content={"detail": str(exc)})


client = fastapi.testclient.TestClient(app)


@pytest.fixture(scope="session", autouse=True)
def graph_cleanup():
    """These route tests mock service boundaries and do not create graphs."""
    yield


TEST_USER_ID = "3e53486c-cf57-477e-ba2a-cb02dc828e1a"
VALID_CODEX_PROVIDER_STATE = encode_provider_state(
    CodexAuthBundleV1(
        tokens=CodexAuthTokensV1(
            id_token=SecretStr("id-token"),
            access_token=SecretStr("access-token"),
            refresh_token=SecretStr("refresh-token"),
        ),
        codex_runtime_version="0.144.4",
    )
)


def test_tool_response_union_exports_expert_soul_response() -> None:
    assert ExpertSoulUpdatedResponse in get_args(chat_routes.ToolResponseUnion)


@pytest.fixture(autouse=True)
def setup_app_auth(
    mock_jwt_user,
    mocker: pytest_mock.MockerFixture,
    chat_access_holds: None,
    chat_lookups_read_routes: None,
    organizations_restrict_nobody: None,
):
    """Setup auth overrides for all tests in this module"""
    from autogpt_libs.auth.dependencies import get_request_context

    mocker.patch.object(chat_routes, "cancel_background_subtasks", new=AsyncMock())
    # The cancel route's stop step is a Redis script; its tests run it for real.
    mocker.patch.object(chat_routes, "stop_follow_ups", new=AsyncMock(return_value=[]))
    mocker.patch.object(
        chat_routes,
        "background_task_db",
        return_value=MagicMock(
            cancel_queued_background_followup=AsyncMock(return_value=False),
            get_session_background_state=AsyncMock(
                return_value=BackgroundSessionState()
            ),
        ),
    )

    app.dependency_overrides[get_jwt_payload] = mock_jwt_user["get_jwt_payload"]
    app.dependency_overrides[get_request_context] = mock_jwt_user["get_request_context"]
    mocker.patch.object(
        chat_transports.credentials_manager.store,
        "get_creds_by_provider",
        new=AsyncMock(return_value=[]),
    )
    mocker.patch.object(
        chat_transports,
        "has_codex_access_for_discovery",
        new=AsyncMock(return_value=True),
    )
    # The pending route's check, the send path's and a new chat's.
    codex_access = AsyncMock()
    for module in (chat_routes, chat_send, chat_start):
        mocker.patch.object(module, "enforce_codex_access_http", new=codex_access)
    mocker.patch.object(
        chat_routes,
        "get_chat_session_metadata",
        new=AsyncMock(
            return_value=MagicMock(
                organization_id="test-org",
                team_id="test-team",
                expert_id=None,
            )
        ),
    )
    mocker.patch.object(
        chat_routes,
        "has_live_resource_access",
        new=AsyncMock(return_value=True),
    )

    # A chat's own live checks hold (`chat_access_holds`); so do queueing's.
    mocker.patch(
        "backend.copilot.pending_message_helpers.credit_db",
        return_value=MagicMock(has_live_resource_access=AsyncMock(return_value=True)),
    )

    @asynccontextmanager
    async def allowed_barrier(*_args, **_kwargs):
        yield True

    mocker.patch(
        "backend.api.live_auth.live_resource_permission_barrier", allowed_barrier
    )
    mocker.patch(
        "backend.copilot.pending_message_helpers.require_exact_chat_session_scope",
        new=AsyncMock(),
    )
    mocker.patch.object(
        chat_transports,
        "user_db",
        return_value=MagicMock(
            get_user_default_chat_route=AsyncMock(return_value=(None, None))
        ),
    )
    mocker.patch.object(
        chat_transports,
        "set_user_default_chat_route",
        new=AsyncMock(),
    )
    mocker.patch.object(chat_routes.settings.config, "behave_as", BehaveAs.CLOUD)
    mocker.patch.object(chat_transports.settings.config, "behave_as", BehaveAs.CLOUD)
    # The request's organization is a personal one unless a test says so.
    mocker.patch.object(
        chat_routes, "org_plan_decides", new=AsyncMock(return_value=False)
    )
    yield
    app.dependency_overrides.clear()


def _mock_update_session_title(
    mocker: pytest_mock.MockerFixture, *, success: bool = True
):
    """Mock update_session_title."""
    return mocker.patch(
        "backend.api.features.chat.routes.update_session_title",
        new_callable=AsyncMock,
        return_value=success,
    )


# ─── Update title: success ─────────────────────────────────────────────


def test_update_title_success(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    mock_update = _mock_update_session_title(mocker, success=True)

    response = client.patch(
        "/sessions/sess-1/title",
        json={"title": "My project"},
    )

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    mock_update.assert_called_once_with("sess-1", test_user_id, "My project")


def test_update_title_trims_whitespace(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    mock_update = _mock_update_session_title(mocker, success=True)

    response = client.patch(
        "/sessions/sess-1/title",
        json={"title": "  trimmed  "},
    )

    assert response.status_code == 200
    mock_update.assert_called_once_with("sess-1", test_user_id, "trimmed")


# ─── Update title: blank / whitespace-only → 422 ──────────────────────


def test_update_title_blank_rejected(
    test_user_id: str,
) -> None:
    """Whitespace-only titles must be rejected before hitting the DB."""
    response = client.patch(
        "/sessions/sess-1/title",
        json={"title": "   "},
    )

    assert response.status_code == 422


def test_update_title_empty_rejected(
    test_user_id: str,
) -> None:
    response = client.patch(
        "/sessions/sess-1/title",
        json={"title": ""},
    )

    assert response.status_code == 422


def test_update_title_nul_rejected(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    """Titles containing NUL must be rejected with 422, not misreported
    as 404 when Postgres refuses the UPDATE."""
    mock_update = _mock_update_session_title(mocker, success=False)
    response = client.patch(
        "/sessions/sess-1/title",
        json={"title": "Mic\u0000unavailable"},
    )
    assert response.status_code == 422
    assert "Title contains an invisible character" in response.text
    mock_update.assert_not_called()


# ─── Update title: session not found or wrong user → 404 ──────────────


def test_update_title_not_found(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    _mock_update_session_title(mocker, success=False)

    response = client.patch(
        "/sessions/sess-1/title",
        json={"title": "New name"},
    )

    assert response.status_code == 404


# ─── Update pinned ────────────────────────────────────────────────────


def _mock_update_session_pinned(
    mocker: pytest_mock.MockerFixture, *, success: bool = True
):
    """Mock update_session_pinned."""
    return mocker.patch(
        "backend.api.features.chat.routes.update_session_pinned",
        new_callable=AsyncMock,
        return_value=success,
    )


def test_update_pinned_success(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    mock_update = _mock_update_session_pinned(mocker, success=True)

    response = client.patch(
        "/sessions/sess-1/pinned",
        json={"is_pinned": True},
    )

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    mock_update.assert_called_once_with("sess-1", test_user_id, True)


def test_update_pinned_unpin(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    mock_update = _mock_update_session_pinned(mocker, success=True)

    response = client.patch(
        "/sessions/sess-1/pinned",
        json={"is_pinned": False},
    )

    assert response.status_code == 200
    mock_update.assert_called_once_with("sess-1", test_user_id, False)


def test_update_pinned_missing_field_rejected(
    test_user_id: str,
) -> None:
    response = client.patch("/sessions/sess-1/pinned", json={})

    assert response.status_code == 422


def test_update_pinned_not_found(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    _mock_update_session_pinned(mocker, success=False)

    response = client.patch(
        "/sessions/sess-1/pinned",
        json={"is_pinned": True},
    )

    assert response.status_code == 404


# ─── file_ids Pydantic validation ─────────────────────────────────────


def test_stream_chat_rejects_too_many_file_ids():
    """More than 20 file_ids should be rejected by Pydantic validation (422)."""
    response = client.post(
        "/sessions/sess-1/stream",
        json={
            "message": "hello",
            "file_ids": [f"00000000-0000-0000-0000-{i:012d}" for i in range(21)],
        },
    )
    assert response.status_code == 422


_EXPERT_GATE = (
    "backend.copilot.chats.admission.expert_scheduling.enforce_expert_chat_budget"
)


def _mock_stream_internals(
    mocker: pytest_mock.MockerFixture,
    *,
    llm_auth_provider: CopilotLlmAuthProvider = "platform",
):
    """Mock the async internals of stream_chat_post so tests can exercise
    validation and enrichment logic without needing RabbitMQ.

    Returns:
        A namespace with ``save`` and ``enqueue`` mock objects so
        callers can make additional assertions about side-effects.
    """
    import types

    # The route anchors turn tenancy on the session row
    # (session.organization_id / session.team_id), so the stub must carry
    # both — None exercises the legacy ctx-fallback path.
    mock_session = mocker.MagicMock(
        user_id=TEST_USER_ID,
        organization_id=None,
        team_id=None,
        expert_id=None,
        archived_at=None,
        is_multiplayer=False,
    )
    mock_session.metadata.team_expert = False
    mock_session.is_on_someone_elses_computer.return_value = False
    mock_session.metadata.llm_auth_provider = llm_auth_provider
    mock_session.metadata.llm_credential_id = (
        "cred-codex" if llm_auth_provider == "codex" else None
    )
    mocker.patch(
        "backend.copilot.chats.sessions.get_owned_chat",
        return_value=mock_session,
    )
    mocker.patch(
        "backend.copilot.chats.send.is_turn_in_flight",
        new_callable=AsyncMock,
        return_value=False,
    )
    # The pending-message route still looks both of these up in routes.py.
    received = AsyncMock(return_value=False)
    for module in (chat_routes, chat_send):
        mocker.patch.object(module, "pending_message_was_received", received)
    mocker.patch(
        "backend.copilot.briefing.scheduling.ensure_morning_briefing_scheduled",
        new_callable=AsyncMock,
    )
    mocker.patch.object(chat_admission, "check_rate_limit", AsyncMock())
    mocker.patch.object(
        chat_admission,
        "get_global_rate_limits",
        AsyncMock(return_value=(0, 0, SubscriptionTier.BASIC)),
    )
    # The write gate only queries when ``session.expert_id`` is set; default it
    # to "still hired" so expert-scoped tests reach the logic they care about.
    # The gate's own tests re-patch this with the verdict they need.
    mock_owns_active_expert = mocker.patch(
        "backend.api.features.chat.routes.experts_db.owns_active_expert",
        new_callable=AsyncMock,
        return_value=True,
    )
    # Likewise the expert's spend limits: no limit is spent unless a test
    # re-patches this gate.
    mocker.patch(_EXPERT_GATE, new_callable=AsyncMock)
    mocker.patch(
        "backend.copilot.chats.admission.chat_message_has_assistant_reply",
        new_callable=AsyncMock,
        return_value=None,
    )
    mock_paywall = mocker.patch(
        "backend.api.features.chat.admission.enforce_entitlement",
        new_callable=AsyncMock,
        return_value=None,
    )
    # Validation tests do not need a live entitlement snapshot or Redis.
    # Gate-specific tests replace these boundary mocks with their verdict.
    mocker.patch(
        "backend.copilot.chats.admission.get_global_rate_limits",
        new_callable=AsyncMock,
        return_value=(1_000_000, 5_000_000, SubscriptionTier.BASIC),
    )
    mocker.patch(
        "backend.copilot.chats.admission.check_rate_limit",
        new_callable=AsyncMock,
        return_value=None,
    )
    # ``schedule_chat_turn`` owns acquire-slot + persist-message + dispatch
    # in one call. Patching it at the route boundary lets tests exercise
    # validation/enrichment (file_ids, message length, rate limits, etc.)
    # without touching Redis, RabbitMQ, or the chat DB. Returning a turn_id
    # mimics a fresh dispatch (vs ``None`` which would mean a duplicate).
    mock_schedule = mocker.patch(
        "backend.copilot.chats.dispatch.schedule_chat_turn",
        new_callable=AsyncMock,
        return_value="turn-id-mock",
    )
    mocker.patch.object(
        chat_routes.stream_registry,
        "publish_chunk",
        new_callable=AsyncMock,
        return_value=None,
    )
    mocker.patch.object(
        chat_routes.stream_registry,
        "subscribe_to_session",
        new_callable=AsyncMock,
        return_value=None,
    )
    mocker.patch.object(
        chat_routes.stream_registry,
        "publish_chunk",
        new_callable=AsyncMock,
    )
    # A sent message cancels the chat's pending resume at the budget reset;
    # keep that off the scheduler.
    mock_cancel_resume = mocker.patch(
        "backend.copilot.chats.dispatch.cancel_resume_at_reset_in_background"
    )
    claims = _mock_client_message_claims(mocker)
    return types.SimpleNamespace(
        enqueue=mock_schedule,
        paywall=mock_paywall,
        session=mock_session,
        owns_active_expert=mock_owns_active_expert,
        cancel_resume=mock_cancel_resume,
        claims=claims,
    )


def test_stream_chat_records_when_the_first_chunk_and_token_reached_the_client(
    mocker: pytest_mock.MockerFixture, sentry_transactions
) -> None:
    """The relay's latency lands on the request's own transaction, which the
    ASGI middleware starts for it in production."""
    _relay_through_the_stream_route(
        mocker,
        [
            StreamStatus(message="Message received…"),
            StreamTextDelta(id="t", delta="hi"),
            StreamFinish(),
        ],
    )

    [request] = sentry_transactions
    data = request["contexts"]["trace"]["data"]
    assert request["contexts"]["trace"]["op"] == "http.server"
    assert 0 <= data["copilot.stream.first_chunk_ms"] <= data["copilot.stream.ttft_ms"]
    assert data["copilot.stream.ttft_ms"] <= data["copilot.stream.first_text_ms"]
    assert data["copilot.stream.chunk_count"] == 3


@pytest.mark.parametrize(
    "before_the_finish, answered",
    [
        (
            [
                StreamReasoningDelta(id="r", delta="thinking"),
                StreamTextDelta(id="t", delta="hi"),
            ],
            True,
        ),
        (
            [
                StreamReasoningDelta(id="r", delta="thinking"),
                StreamToolInputStart(toolCallId="c", toolName="run_block"),
            ],
            False,
        ),
        # Whitespace on its own shows nothing.
        ([StreamTextDelta(id="t", delta="\n\n")], False),
    ],
)
def test_stream_chat_records_when_the_answer_text_reached_the_client(
    mocker: pytest_mock.MockerFixture, sentry_transactions, before_the_finish, answered
) -> None:
    """Reasoning and a tool call are the turn's first token, not its answer:
    only text times the answer."""
    _relay_through_the_stream_route(
        mocker,
        [StreamStatus(message="Message received…"), *before_the_finish, StreamFinish()],
    )

    [request] = sentry_transactions
    data = request["contexts"]["trace"]["data"]
    assert "copilot.stream.ttft_ms" in data
    assert ("copilot.stream.first_text_ms" in data) is answered


@pytest.mark.parametrize(
    "notice",
    [
        STREAM_INCOMPLETE_MARKER,
        EMPTY_COMPLETION_NOTICE,
        BUDGET_EXHAUSTED_NOTICE,
        NO_COMMENTARY_NOTICE,
    ],
)
def test_stream_chat_does_not_time_a_notice_as_the_answer(
    mocker: pytest_mock.MockerFixture, sentry_transactions, notice
) -> None:
    """A turn that ends without an answer streams a notice the platform wrote
    in its place: it is neither the turn's first token nor its answer."""
    _relay_through_the_stream_route(
        mocker,
        [
            StreamStatus(message="Message received…"),
            StreamTextDelta(id="n", delta=notice),
            StreamFinish(),
        ],
    )

    [request] = sentry_transactions
    data = request["contexts"]["trace"]["data"]
    assert "copilot.stream.ttft_ms" not in data
    assert "copilot.stream.first_text_ms" not in data


def _relay_through_the_stream_route(
    mocker: pytest_mock.MockerFixture, chunks: list
) -> None:
    """POST a message and have the stream route relay *chunks* to the client."""
    _mock_stream_internals(mocker)
    relayed: asyncio.Queue = asyncio.Queue()
    for chunk in chunks:
        relayed.put_nowait((None, chunk))
    mocker.patch.object(
        chat_routes.stream_registry,
        "subscribe_to_session",
        new_callable=AsyncMock,
        return_value=relayed,
    )
    mocker.patch.object(
        chat_routes.stream_registry, "unsubscribe_from_session", new_callable=AsyncMock
    )
    mocker.patch.object(
        chat_routes.stream_registry, "publish_chunk", new_callable=AsyncMock
    )
    mocker.patch(
        "backend.copilot.chats.admission.get_global_rate_limits",
        new_callable=AsyncMock,
        return_value=(0, 0, SubscriptionTier.BASIC),
    )
    mocker.patch(
        "backend.copilot.chats.admission.check_rate_limit", new_callable=AsyncMock
    )

    response = fastapi.testclient.TestClient(SentryAsgiMiddleware(app)).post(
        "/sessions/sess-1/stream", json={"message": "hello"}
    )

    assert response.status_code == 200


def test_stream_chat_accepts_20_file_ids(mocker: pytest_mock.MockerFixture):
    """Exactly 20 file_ids should be accepted (not rejected by validation)."""
    _mock_stream_internals(mocker)
    # Patch workspace lookup as imported by the routes module
    mocker.patch(
        "backend.data.workspace.get_or_create_workspace",
        return_value=type("W", (), {"id": "ws-1"})(),
    )
    mock_prisma = mocker.MagicMock()
    mock_prisma.find_many = mocker.AsyncMock(return_value=[])
    mocker.patch(
        "prisma.models.UserWorkspaceFile.prisma",
        return_value=mock_prisma,
    )

    response = client.post(
        "/sessions/sess-1/stream",
        json={
            "message": "hello",
            "file_ids": [f"00000000-0000-0000-0000-{i:012d}" for i in range(20)],
        },
    )
    # Should get past validation — 200 streaming response expected
    assert response.status_code == 200


@pytest.mark.asyncio
async def test_stream_chat_pins_turn_and_files_to_persisted_session_scope(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocks = _mock_stream_internals(mocker)
    mocks.session.organization_id = "org-1"
    mocks.session.team_id = "team-a"
    resolve_files = mocker.patch.object(
        chat_send,
        "resolve_attachments_for_http",
        new_callable=AsyncMock,
        return_value=[],
    )
    ctx = RequestContext(
        user_id=TEST_USER_ID,
        org_id="org-1",
        team_id=None,
        is_org_owner=True,
        is_org_admin=False,
        is_org_billing_manager=False,
        is_team_admin=False,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )
    file_id = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"

    await chat_routes.stream_chat_post(
        session_id="sess-1",
        request=chat_routes.StreamChatRequest(
            message="hello",
            file_ids=[file_id],
        ),
        user_id=TEST_USER_ID,
        ctx=ctx,
        http_request=fastapi.Request(
            {"type": "http", "method": "POST", "path": "/", "headers": []}
        ),
    )

    resolve_files.assert_awaited_once_with(
        TEST_USER_ID,
        [file_id],
        session_id="sess-1",
        expert_id=None,
        organization_id="org-1",
        team_id="team-a",
    )
    assert mocks.enqueue.await_args.kwargs["organization_id"] == "org-1"
    assert mocks.enqueue.await_args.kwargs["team_id"] == "team-a"


def _mock_rate_limits_for_an_unseeded_user(mocker: pytest_mock.MockerFixture) -> None:
    """The impersonated user has no row in the test database, so the tier
    lookup behind the rate limit would fail before the turn is scheduled."""
    mocker.patch(
        "backend.copilot.chats.admission.get_global_rate_limits",
        new_callable=AsyncMock,
        return_value=(0, 0, SubscriptionTier.BASIC),
    )
    mocker.patch(
        "backend.copilot.chats.admission.check_rate_limit", new_callable=AsyncMock
    )


def test_stream_chat_turn_is_not_impersonated_by_default(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocks = _mock_stream_internals(mocker)

    response = client.post("/sessions/sess-1/stream", json={"message": "hello"})

    assert response.status_code == 200
    assert mocks.enqueue.await_args.kwargs["impersonated"] is False


def test_stream_chat_marks_a_turn_an_impersonating_admin_starts(
    mocker: pytest_mock.MockerFixture,
    mock_jwt_admin,
    target_user_id: str,
) -> None:
    """The turn still runs and is still tracked, as the user, but its LLM
    analytics say an admin sent it."""
    app.dependency_overrides[get_jwt_payload] = mock_jwt_admin["get_jwt_payload"]
    mocks = _mock_stream_internals(mocker)
    _mock_rate_limits_for_an_unseeded_user(mocker)

    response = client.post(
        "/sessions/sess-1/stream",
        json={"message": "hello"},
        headers={"X-Act-As-User-Id": target_user_id},
    )

    assert response.status_code == 200
    kwargs = mocks.enqueue.await_args.kwargs
    assert kwargs["user_id"] == target_user_id
    assert kwargs["impersonated"] is True


def test_stream_chat_queues_an_impersonated_turn_as_impersonated(
    mocker: pytest_mock.MockerFixture,
    mock_jwt_admin,
    target_user_id: str,
) -> None:
    """A turn queued behind the running cap is promoted later, from the stored
    row, so the row has to say an admin sent it."""
    app.dependency_overrides[get_jwt_payload] = mock_jwt_admin["get_jwt_payload"]
    mocks = _mock_stream_internals(mocker)
    # The admin acts as the chat's own creator.
    mocks.session.user_id = target_user_id
    _mock_rate_limits_for_an_unseeded_user(mocker)
    mocks.enqueue.side_effect = ConcurrentTurnLimitError("busy")
    queue = mocker.patch.object(
        chat_routes.turn_queue, "try_enqueue_turn", new_callable=AsyncMock
    )

    client.post(
        "/sessions/sess-1/stream",
        json={"message": "hello"},
        headers={"X-Act-As-User-Id": target_user_id},
    )

    assert queue.await_args.kwargs["user_id"] == target_user_id
    assert queue.await_args.kwargs["impersonated"] is True


def test_stream_chat_takes_the_chats_slot_in_its_creators_name(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocks = _mock_stream_internals(mocker)
    _mock_rate_limits_for_an_unseeded_user(mocker)
    mocks.session.user_id = "the-creator"

    client.post("/sessions/sess-1/stream", json={"message": "hello"})

    assert mocks.enqueue.await_args.kwargs["slot_user_id"] == "the-creator"
    assert mocks.enqueue.await_args.kwargs["user_id"] == TEST_USER_ID


def test_stream_chat_refuses_someone_elses_turn_at_the_creators_cap_instead_of_queueing(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocks = _mock_stream_internals(mocker)
    _mock_rate_limits_for_an_unseeded_user(mocker)
    mocks.session.user_id = "the-creator"
    mocks.enqueue.side_effect = ConcurrentTurnLimitError("busy", cap=5)
    queue = mocker.patch.object(
        chat_routes.turn_queue, "try_enqueue_turn", new_callable=AsyncMock
    )

    response = client.post("/sessions/sess-1/stream", json={"message": "hello"})

    assert response.status_code == 429
    queue.assert_not_awaited()


def test_stream_chat_a_turn_queued_behind_the_running_cap_is_sent_as_queued(
    mocker: pytest_mock.MockerFixture,
    chat_blocked_events: list[dict],
    test_user_id: str,
) -> None:
    mocks = _mock_stream_internals(mocker)
    _mock_rate_limits_for_an_unseeded_user(mocker)
    mocks.enqueue.side_effect = ConcurrentTurnLimitError("busy", cap=5)
    mocker.patch.object(
        chat_routes.turn_queue, "try_enqueue_turn", new_callable=AsyncMock
    )

    assert (
        client.post("/sessions/sess-1/stream", json={"message": "hello"}).status_code
        == 200
    )

    assert chat_blocked_events == [
        {
            "distinct_id": test_user_id,
            "reason": "rate_limit",
            "limit": "concurrency",
            "outcome": "queued",
            "surface": "chat",
            "tier": None,
            "used": None,
            "cap": 5,
            "resets_at": None,
        }
    ]


def test_stream_chat_allows_an_active_expert_session(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    mocks = _mock_stream_internals(mocker)
    mocks.session.expert_id = "expert-active"
    active_check = mocks.owns_active_expert

    response = client.post(
        "/sessions/sess-1/stream",
        json={"message": "keep working"},
    )

    assert response.status_code == 200
    active_check.assert_awaited_once_with(test_user_id, "expert-active")
    mocks.enqueue.assert_awaited_once()


def test_stream_chat_rejects_an_archived_expert_session(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    mocks = _mock_stream_internals(mocker)
    mocks.session.expert_id = "expert-archived"
    active_check = mocks.owns_active_expert
    active_check.return_value = False

    response = client.post(
        "/sessions/sess-1/stream",
        json={"message": "keep working"},
    )

    assert response.status_code == 404
    active_check.assert_awaited_once_with(test_user_id, "expert-archived")
    mocks.enqueue.assert_not_awaited()
    mocks.paywall.assert_not_awaited()


def test_stream_chat_skips_the_expert_gate_for_a_non_expert_session(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """Plain Otto turns must not pay for the write-gate's extra query."""
    mocks = _mock_stream_internals(mocker)
    mocks.session.expert_id = None

    response = client.post("/sessions/sess-1/stream", json={"message": "hello"})

    assert response.status_code == 200
    mocks.owns_active_expert.assert_not_awaited()
    mocks.enqueue.assert_awaited_once()


@pytest.mark.parametrize("is_user_message", [True, False])
def test_stream_chat_records_card_decisions_only_from_the_users_message(
    mocker: pytest_mock.MockerFixture, test_user_id: str, is_user_message: bool
) -> None:
    """The only writer of the approvals the gate trusts for a proposal's confirm."""
    _mock_stream_internals(mocker)
    record = mocker.patch(
        "backend.copilot.chats.send.record_card_decisions",
        new_callable=AsyncMock,
    )
    line = "Approved: create Otto (confirmation_id: c-1)."

    response = client.post(
        "/sessions/sess-1/stream",
        json={"message": line, "is_user_message": is_user_message},
    )

    assert response.status_code == 200
    if is_user_message:
        record.assert_awaited_once_with(test_user_id, "sess-1", line)
    else:
        record.assert_not_awaited()


# ─── A sent message cancels the pending resume at the budget reset ────


def test_a_user_message_cancels_the_pending_resume(
    mocker: pytest_mock.MockerFixture, test_user_id: str
) -> None:
    mocks = _mock_stream_internals(mocker)

    response = client.post("/sessions/sess-1/stream", json={"message": "carry on"})

    assert response.status_code == 200
    mocks.cancel_resume.assert_called_once_with("sess-1", test_user_id)


@pytest.mark.parametrize(
    "payload, turn_id",
    [
        ({"message": KEEP_GOING_NOTE, "is_user_message": False}, "turn-id-mock"),
        ({"message": "carry on"}, None),
    ],
    ids=["not-a-user-message", "duplicate-not-scheduled"],
)
def test_the_resume_stays_unless_a_user_turn_was_scheduled(
    mocker: pytest_mock.MockerFixture, payload: dict, turn_id: str | None
) -> None:
    mocks = _mock_stream_internals(mocker)
    mocks.enqueue.return_value = turn_id

    response = client.post("/sessions/sess-1/stream", json=payload)

    assert response.status_code == 200
    mocks.cancel_resume.assert_not_called()


def test_a_failing_resume_cancel_never_fails_the_send(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocks = _mock_stream_internals(mocker)
    mocker.patch.object(
        chat_dispatch,
        "cancel_resume_at_reset_in_background",
        cancel_resume_at_reset_in_background,
    )
    scheduler_down = MagicMock(
        cancel_at_reset_turn=AsyncMock(side_effect=RuntimeError("scheduler down"))
    )
    mocker.patch(
        "backend.copilot.at_reset.get_scheduler_client", return_value=scheduler_down
    )

    response = client.post("/sessions/sess-1/stream", json={"message": "carry on"})

    assert response.status_code == 200
    mocks.enqueue.assert_awaited_once()


# ─── Duplicate message dedup ──────────────────────────────────────────


def test_stream_chat_skips_enqueue_for_duplicate_message(
    mocker: pytest_mock.MockerFixture,
):
    """When ``schedule_chat_turn`` returns ``None`` (duplicate-message detected
    inside the slot context), the route must surface the empty UI message stream
    without scheduling another turn — otherwise reconnecting clients would miss
    the original turn's response."""
    mocks = _mock_stream_internals(mocker)
    # Patched ``schedule_chat_turn`` returns None on duplicate.
    mocks.enqueue.return_value = None

    response = client.post(
        "/sessions/sess-1/stream",
        json={"message": "hello"},
    )
    assert response.status_code == 200
    # The dup branch returns early; the helper was *called* once but it returned
    # None, so no further dispatch happened (verified by the helper's own
    # contract — see schedule_chat_turn tests).
    mocks.enqueue.assert_called_once()


@pytest.mark.parametrize(
    ("body", "dedupe_content"),
    [
        # A turn stopped before it streamed leaves "yes" as the last row; the
        # resend carries a fresh id and must not be collapsed into it.
        ({"message": "yes", "message_id": "client-send-2"}, False),
        ({"message": "yes"}, True),
    ],
)
def test_stream_chat_collapses_same_text_only_without_a_client_id(
    mocker: pytest_mock.MockerFixture,
    body: dict[str, str],
    dedupe_content: bool,
):
    mocks = _mock_stream_internals(mocker)

    response = client.post("/sessions/sess-1/stream", json=body)

    assert response.status_code == 200
    assert mocks.enqueue.await_args.kwargs["dedupe_content"] is dedupe_content


# What only the server puts on a message: whose turn it starts, among others.
_FORGED = {
    TREE_KEY: "somebody-elses",
    HELD_IN_TREES_KEY: ["somebody-elses"],
    "from_session_id": "another-chat",
    "delegated_task": True,
    "queued_turn_refused": True,
}


@pytest.mark.parametrize(
    "model", [StreamChatRequest, QueuePendingMessageRequest, BotChatRequest]
)
def test_a_sent_message_has_no_field_for_what_the_server_puts_on_it(model):
    assert not {"metadata", "message_metadata", *_FORGED} & set(model.model_fields)


@pytest.mark.parametrize(
    "forged",
    [_FORGED, {"metadata": _FORGED}, {"message_metadata": _FORGED}],
    ids=["top level", "metadata", "message_metadata"],
)
def test_a_sent_message_carries_nothing_the_server_did_not_put_on_it(
    forged: dict, mocker: pytest_mock.MockerFixture
) -> None:
    mocks = _mock_stream_internals(mocker)

    response = client.post(
        "/sessions/sess-1/stream", json={"message": "hello", **forged}
    )

    assert response.status_code == 200
    assert mocks.enqueue.await_args.kwargs["message_metadata"] is None


@pytest.mark.parametrize("forged", [_FORGED, {"metadata": _FORGED}])
def test_a_follow_up_carries_nothing_the_server_did_not_put_on_it(
    forged: dict, mocker: pytest_mock.MockerFixture
) -> None:
    _mock_stream_queue_internals(mocker)
    push = mocker.patch(
        "backend.copilot.pending_message_helpers.push_pending_message_if_session_running",
        new_callable=AsyncMock,
        return_value=1,
    )

    response = client.post(
        "/sessions/sess-1/messages/pending", json={"message": "and Friday", **forged}
    )

    assert response.status_code == 200
    [pushed] = [
        value
        for value in [*push.await_args.args, *push.await_args.kwargs.values()]
        if isinstance(value, PendingMessage)
    ]
    assert pushed.metadata is None


def test_stream_chat_canonicalizes_expert_kickoff(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    expert_id = "3f8b0f7e-9f30-4a3b-a6a1-000000000001"
    mocks = _mock_stream_internals(mocker)
    mocks.session.expert_id = expert_id

    response = client.post(
        "/sessions/sess-1/stream",
        json={
            "message": "You were just hired.",
            "message_id": "attacker-controlled-id",
            "expert_kickoff": True,
        },
    )

    assert response.status_code == 200
    call = mocks.enqueue.await_args.kwargs
    assert call["message_id"] == expert_kickoff_message_id(
        test_user_id,
        "sess-1",
        expert_id,
    )
    assert call["message_metadata"] == {
        "hidden": True,
        "kind": "expert_kickoff",
        "expert_id": expert_id,
    }


def test_stream_chat_short_circuits_completed_expert_kickoff(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocks = _mock_stream_internals(mocker)
    mocks.session.expert_id = "3f8b0f7e-9f30-4a3b-a6a1-000000000001"
    mocker.patch(
        "backend.copilot.chats.admission.chat_message_has_assistant_reply",
        new_callable=AsyncMock,
        return_value=True,
    )

    response = client.post(
        "/sessions/sess-1/stream",
        json={"message": "You were just hired.", "expert_kickoff": True},
    )

    assert response.status_code == 200
    mocks.enqueue.assert_not_awaited()


def test_stream_chat_redispatches_orphaned_expert_kickoff(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocks = _mock_stream_internals(mocker)
    mocks.session.expert_id = "3f8b0f7e-9f30-4a3b-a6a1-000000000001"
    mocker.patch(
        "backend.copilot.chats.admission.chat_message_has_assistant_reply",
        new_callable=AsyncMock,
        return_value=False,
    )

    response = client.post(
        "/sessions/sess-1/stream",
        json={"message": "You were just hired.", "expert_kickoff": True},
    )

    assert response.status_code == 200
    assert mocks.enqueue.await_args.kwargs["message_already_persisted"] is True


def test_stream_chat_returns_retryable_limit_for_orphaned_expert_kickoff(
    mocker: pytest_mock.MockerFixture,
    chat_blocked_events: list[dict],
) -> None:
    mocks = _mock_stream_internals(mocker)
    mocks.session.expert_id = "3f8b0f7e-9f30-4a3b-a6a1-000000000001"
    mocker.patch(
        "backend.copilot.chats.admission.chat_message_has_assistant_reply",
        new_callable=AsyncMock,
        return_value=False,
    )
    mocks.enqueue.side_effect = ConcurrentTurnLimitError("try again")

    response = client.post(
        "/sessions/sess-1/stream",
        json={"message": "You were just hired.", "expert_kickoff": True},
    )

    assert response.status_code == 429
    assert response.json() == {"detail": "try again"}
    assert [(e["limit"], e["outcome"]) for e in chat_blocked_events] == [
        ("concurrency", "refused")
    ]


def test_stream_chat_does_not_redispatch_running_persisted_kickoff(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocks = _mock_stream_internals(mocker)
    mocks.session.expert_id = "3f8b0f7e-9f30-4a3b-a6a1-000000000001"
    mocker.patch(
        "backend.copilot.chats.admission.chat_message_has_assistant_reply",
        new_callable=AsyncMock,
        return_value=False,
    )
    mocker.patch(
        "backend.copilot.chats.send.is_turn_in_flight",
        new_callable=AsyncMock,
        return_value=True,
    )

    response = client.post(
        "/sessions/sess-1/stream",
        json={"message": "You were just hired.", "expert_kickoff": True},
    )

    assert response.status_code == 200
    mocks.enqueue.assert_not_awaited()


def test_stream_chat_does_not_queue_kickoff_behind_an_unrelated_turn(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocks = _mock_stream_internals(mocker)
    mocks.session.expert_id = "3f8b0f7e-9f30-4a3b-a6a1-000000000001"
    mocker.patch(
        "backend.copilot.chats.send.is_turn_in_flight",
        new_callable=AsyncMock,
        return_value=True,
    )
    queue_pending = mocker.patch(
        "backend.copilot.chats.attempt.queue_pending_for_http",
        new_callable=AsyncMock,
    )

    response = client.post(
        "/sessions/sess-1/stream",
        json={"message": "You were just hired.", "expert_kickoff": True},
    )

    assert response.status_code == 409
    queue_pending.assert_not_awaited()
    mocks.enqueue.assert_not_awaited()


def test_stream_chat_marks_a_send_queued_behind_a_running_turn(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocks = _mock_stream_internals(mocker)
    mocker.patch(
        "backend.copilot.chats.send.is_turn_in_flight",
        new_callable=AsyncMock,
        return_value=True,
    )
    queue_pending = mocker.patch(
        "backend.copilot.chats.attempt.queue_pending_for_http",
        new_callable=AsyncMock,
    )

    response = client.post(
        "/sessions/sess-1/stream", json={"message": "And example.org?"}
    )

    assert response.status_code == 200
    queue_pending.assert_awaited_once()
    mocks.enqueue.assert_not_awaited()
    assert '"type": "data-follow-up-queued"' in response.text


async def test_other_empty_streams_carry_no_follow_up_marker() -> None:
    # The queued-at-cap and kicked-off-already streams are empty too.
    response = chat_routes._empty_ui_message_stream_response()
    body = "".join([str(chunk) async for chunk in response.body_iterator])

    assert "data: [DONE]" in body
    assert "data-follow-up-queued" not in body


def test_stream_chat_rejects_kickoff_for_plain_session(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocks = _mock_stream_internals(mocker)

    response = client.post(
        "/sessions/sess-1/stream",
        json={"message": "You were just hired.", "expert_kickoff": True},
    )

    assert response.status_code == 422
    mocks.enqueue.assert_not_awaited()


@pytest.mark.parametrize(
    "payload",
    [
        {"message": "", "expert_kickoff": True},
        {
            "message": "You were just hired.",
            "is_user_message": False,
            "expert_kickoff": True,
        },
    ],
)
def test_stream_chat_rejects_invalid_kickoff_message_shape(
    mocker: pytest_mock.MockerFixture,
    payload: dict,
) -> None:
    mocks = _mock_stream_internals(mocker)
    mocks.session.expert_id = "3f8b0f7e-9f30-4a3b-a6a1-000000000001"

    response = client.post("/sessions/sess-1/stream", json=payload)

    assert response.status_code == 422
    assert response.json()["detail"] == (
        "expert_kickoff requires a non-empty user message"
    )
    mocks.enqueue.assert_not_awaited()


def test_stream_chat_scopes_client_message_id_to_owner_and_session(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    mocks = _mock_stream_internals(mocker)

    response = client.post(
        "/sessions/sess-1/stream",
        json={"message": "hello", "message_id": "client-click-id"},
    )

    assert response.status_code == 200
    assert mocks.enqueue.await_args.kwargs[
        "message_id"
    ] == chat_routes.scoped_client_message_id(
        test_user_id,
        "sess-1",
        "client-click-id",
    )


# ─── Client message id idempotency (SECRT-2695) ───────────────────────


class _ClaimRedis:
    """The client-message claim's SET NX / GET / compare-and-set, plus the
    LLEN a duplicate's response reads the buffer length with."""

    def __init__(self) -> None:
        self.values: dict[str, str] = {}
        self.receipt_deadlines: dict[str, int] = {}

    @property
    def keys(self) -> set[str]:
        return set(self.values)

    async def set(
        self, key: str, value: str, nx: bool = False, ex: int | None = None
    ) -> bool | None:
        if nx and key in self.values:
            return None
        self.values[key] = value
        return True

    async def get(self, key: str) -> str | None:
        return self.values.get(key)

    async def pexpiretime(self, key: str) -> int:
        return self.receipt_deadlines.get(key, -2)

    async def eval(
        self,
        script: str,
        numkeys: int,
        key: str,
        expected: str,
        new: str,
        expiry_value: int,
        or_missing: str,
        expiry_mode: str,
    ) -> int:
        """``string_compare_and_set``, which settles a claim."""
        assert expiry_mode in {"EX", "PXAT"}
        current = self.values.get(key)
        if current != expected and not (current is None and or_missing == "1"):
            return 0
        if new:
            self.values[key] = new
        else:
            self.values.pop(key, None)
        return 1

    async def llen(self, key: str) -> int:
        return 0


def _mock_client_message_claims(mocker: pytest_mock.MockerFixture) -> _ClaimRedis:
    redis = _ClaimRedis()
    mocker.patch(
        "backend.copilot.pending_messages.get_redis_async",
        new_callable=AsyncMock,
        return_value=redis,
    )
    return redis


def _mock_pending_push(
    mocker: pytest_mock.MockerFixture, claims: _ClaimRedis
) -> AsyncMock:
    """Run the real ``queue_pending_for_http`` down to the Redis push."""

    async def receive(
        session_id: str,
        message: pending_messages_module.PendingMessage,
        **_kwargs: object,
    ) -> int:
        receipt_key = pending_messages_module.pending_message_receipt_key(
            session_id, message.id
        )
        claims.receipt_deadlines[receipt_key] = int(
            (datetime.now(UTC) + timedelta(hours=1)).timestamp() * 1000
        )
        return 1

    mocker.patch(
        "backend.copilot.pending_message_helpers.get_redis_async",
        new_callable=AsyncMock,
        return_value=mocker.MagicMock(),
    )
    mocker.patch(
        "backend.copilot.pending_message_helpers.incr_with_ttl",
        new_callable=AsyncMock,
        return_value=1,
    )
    return mocker.patch(
        "backend.copilot.pending_message_helpers.push_pending_message_if_session_running",
        new_callable=AsyncMock,
        side_effect=receive,
    )


def test_stream_chat_retransmits_of_a_started_turn_queue_nothing(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """The same send arriving three times starts one turn. The copies that
    land once the turn is running used to be buffered as follow-ups, each
    one becoming another user message and another turn."""
    mocks = _mock_stream_internals(mocker)
    push = _mock_pending_push(mocker, mocks.claims)
    in_flight = mocker.patch(
        "backend.copilot.chats.send.is_turn_in_flight",
        new_callable=AsyncMock,
        return_value=False,
    )
    body = {"message": "hello", "message_id": "client-click-id"}

    assert client.post("/sessions/sess-1/stream", json=body).status_code == 200
    in_flight.return_value = True
    for _ in range(2):
        assert client.post("/sessions/sess-1/stream", json=body).status_code == 200

    mocks.enqueue.assert_awaited_once()
    push.assert_not_awaited()


def test_stream_chat_retransmits_of_a_queued_send_are_buffered_once(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """A stale tab posts to /stream while another tab's turn runs, so the
    send is queued. Its copies must neither queue again nor, once the turn
    has drained it, start a turn of their own."""
    mocks = _mock_stream_internals(mocker)
    push = _mock_pending_push(mocker, mocks.claims)
    in_flight = mocker.patch(
        "backend.copilot.chats.send.is_turn_in_flight",
        new_callable=AsyncMock,
        return_value=True,
    )
    body = {"message": "hello", "message_id": "client-click-id"}

    for _ in range(3):
        assert client.post("/sessions/sess-1/stream", json=body).status_code == 200
    in_flight.return_value = False
    assert client.post("/sessions/sess-1/stream", json=body).status_code == 200

    push.assert_awaited_once()
    mocks.enqueue.assert_not_awaited()


def test_stream_chat_distinct_message_ids_are_each_queued(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """Two clicks with the same text are two messages."""
    mocks = _mock_stream_internals(mocker)
    push = _mock_pending_push(mocker, mocks.claims)
    mocker.patch(
        "backend.copilot.chats.send.is_turn_in_flight",
        new_callable=AsyncMock,
        return_value=True,
    )

    for message_id in ("click-1", "click-2"):
        response = client.post(
            "/sessions/sess-1/stream",
            json={"message": "hello", "message_id": message_id},
        )
        assert response.status_code == 200

    assert push.await_count == 2


def test_stream_chat_refused_send_can_be_retried_with_the_same_id(
    mocker: pytest_mock.MockerFixture,
    chat_blocked_events: list[dict],
) -> None:
    """A send the server turned away was never accepted, so its id must not
    stay claimed: the retry would be dropped as a duplicate of nothing."""
    mocks = _mock_stream_internals(mocker)
    mocks.enqueue.side_effect = ConcurrentTurnLimitError("busy")
    mocker.patch.object(
        chat_routes.turn_queue,
        "try_enqueue_turn",
        new_callable=AsyncMock,
        side_effect=chat_routes.turn_queue.InflightCapExceeded(used=15, cap=15),
    )
    body = {"message": "hello", "message_id": "client-click-id"}

    assert client.post("/sessions/sess-1/stream", json=body).status_code == 429
    assert mocks.claims.keys == set()
    (event,) = chat_blocked_events
    assert (event["limit"], event["outcome"], event["surface"]) == (
        "concurrency",
        "refused",
        "chat",
    )
    assert (event["used"], event["cap"]) == (15, 15)

    mocks.enqueue.side_effect = None
    assert client.post("/sessions/sess-1/stream", json=body).status_code == 200
    assert mocks.enqueue.await_count == 2


def test_stream_chat_failed_queue_fallback_can_be_retried_with_the_same_id(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """The running cap sends the turn to the queue. If that fails too, the
    send was never accepted and its id must be free for the retry."""
    mocks = _mock_stream_internals(mocker)
    mocks.enqueue.side_effect = ConcurrentTurnLimitError("busy")
    mocker.patch.object(
        chat_routes.turn_queue,
        "try_enqueue_turn",
        new_callable=AsyncMock,
        side_effect=RuntimeError("database unavailable"),
    )
    body = {"message": "hello", "message_id": "client-click-id"}
    safe_client = fastapi.testclient.TestClient(app, raise_server_exceptions=False)

    response = safe_client.post("/sessions/sess-1/stream", json=body)
    assert response.status_code == 500
    assert mocks.claims.keys == set()

    mocks.enqueue.side_effect = None
    assert client.post("/sessions/sess-1/stream", json=body).status_code == 200
    assert mocks.enqueue.await_count == 2


@pytest.mark.asyncio
async def test_stream_chat_copy_carries_a_send_the_first_copy_had_refused(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """A copy lands while the first copy is being scheduled, and the first is
    then refused at the in-flight cap. The send was never taken, so the copy
    must schedule it, not be answered as a duplicate of nothing."""
    mocks = _mock_stream_internals(mocker)
    first_scheduling = asyncio.Event()
    let_first_finish = asyncio.Event()
    scheduled: list[str] = []

    async def schedule(**kwargs: object) -> str:
        scheduled.append("call")
        if len(scheduled) == 1:
            first_scheduling.set()
            await let_first_finish.wait()
            raise ConcurrentTurnLimitError("busy")
        return "turn-2"

    mocks.enqueue.side_effect = schedule
    mocker.patch.object(
        chat_routes.turn_queue,
        "try_enqueue_turn",
        new_callable=AsyncMock,
        side_effect=chat_routes.turn_queue.InflightCapExceeded(),
    )
    body = {"message": "hello", "message_id": "client-click-id"}

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as async_client:
        first = asyncio.create_task(
            async_client.post("/sessions/sess-1/stream", json=body)
        )
        await first_scheduling.wait()
        copy = asyncio.create_task(
            async_client.post("/sessions/sess-1/stream", json=body)
        )
        await asyncio.sleep(0.2)
        let_first_finish.set()
        first_response = await first
        copy_response = await copy

    assert first_response.status_code == 429
    assert copy_response.status_code == 200
    assert len(scheduled) == 2
    assert list(mocks.claims.values.values()) == ["accepted"]


def _reserve_client_message(claims: _ClaimRedis, user_id: str) -> None:
    """Hold the id the way a first copy still being scheduled does."""
    scoped_id = chat_routes.scoped_client_message_id(
        user_id, "sess-1", "client-click-id"
    )
    key = pending_messages_module._client_message_key("sess-1", scoped_id)
    claims.values[key] = "reserved:first-copy"


def test_stream_chat_lost_slot_is_retryable_without_accepting_the_message(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocks = _mock_stream_internals(mocker)
    mocks.enqueue.side_effect = chat_routes.turn_queue.SessionNotIdle("sess-1")
    request = {"message": "hello", "message_id": "client-click-id"}

    response = client.post("/sessions/sess-1/stream", json=request)

    assert response.status_code == 409
    assert "send this message again" in response.json()["detail"]
    assert not mocks.claims.values
    mocks.enqueue.side_effect = None
    retry = client.post("/sessions/sess-1/stream", json=request)
    assert retry.status_code == 200
    assert list(mocks.claims.values.values()) == ["accepted"]


def test_stream_chat_copy_is_told_to_retry_while_the_first_is_unsettled(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    """The first copy is still being scheduled and may yet be refused, so
    this one is told neither that the send was taken nor that it failed."""
    mocks = _mock_stream_internals(mocker)
    mocker.patch.object(pending_messages_module, "_CLIENT_MESSAGE_WAIT_SECONDS", 0.05)
    _reserve_client_message(mocks.claims, test_user_id)

    response = client.post(
        "/sessions/sess-1/stream",
        json={"message": "hello", "message_id": "client-click-id"},
    )

    assert response.status_code == 503
    mocks.enqueue.assert_not_awaited()
    assert list(mocks.claims.values.values()) == ["reserved:first-copy"]


# ─── UUID format filtering ─────────────────────────────────────────────


def test_file_ids_filters_invalid_uuids(mocker: pytest_mock.MockerFixture):
    """Non-UUID strings in file_ids should be silently filtered out
    and NOT passed to the database query."""
    _mock_stream_internals(mocker)
    mocker.patch(
        "backend.data.workspace.get_or_create_workspace",
        return_value=type("W", (), {"id": "ws-1"})(),
    )

    mock_prisma = mocker.MagicMock()
    mock_prisma.find_many = mocker.AsyncMock(return_value=[])
    mocker.patch(
        "prisma.models.UserWorkspaceFile.prisma",
        return_value=mock_prisma,
    )

    valid_id = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
    client.post(
        "/sessions/sess-1/stream",
        json={
            "message": "hello",
            "file_ids": [
                valid_id,
                "not-a-uuid",
                "../../../etc/passwd",
                "",
            ],
        },
    )

    # The find_many call should only receive the one valid UUID
    mock_prisma.find_many.assert_called_once()
    call_kwargs = mock_prisma.find_many.call_args[1]
    assert call_kwargs["where"]["id"]["in"] == [valid_id]


# ─── Cross-workspace file_ids ─────────────────────────────────────────


def test_file_ids_scoped_to_workspace(mocker: pytest_mock.MockerFixture):
    """The batch query should scope to the user's workspace."""
    _mock_stream_internals(mocker)
    mocker.patch(
        "backend.data.workspace.get_or_create_workspace",
        return_value=type("W", (), {"id": "my-workspace-id"})(),
    )

    mock_prisma = mocker.MagicMock()
    mock_prisma.find_many = mocker.AsyncMock(return_value=[])
    mocker.patch(
        "prisma.models.UserWorkspaceFile.prisma",
        return_value=mock_prisma,
    )

    fid = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
    client.post(
        "/sessions/sess-1/stream",
        json={"message": "hi", "file_ids": [fid]},
    )

    call_kwargs = mock_prisma.find_many.call_args[1]
    assert call_kwargs["where"]["workspaceId"] == "my-workspace-id"
    assert call_kwargs["where"]["isDeleted"] is False


# ─── Expert sessions: attachments stay inside the expert's scope ────────

ATTACHED_FILE_ID = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"


def _workspace_file(path: str) -> SimpleNamespace:
    return SimpleNamespace(
        id=ATTACHED_FILE_ID,
        name=path.rsplit("/", 1)[-1],
        path=path,
        mimeType="text/plain",
        sizeBytes=1024,
    )


def _mock_attached_files(mocker: pytest_mock.MockerFixture, path: str) -> AsyncMock:
    mocker.patch(
        "backend.data.workspace.resolve_workspace_files",
        new=AsyncMock(return_value=[_workspace_file(path)]),
    )
    return mocker.patch(
        "backend.data.workspace.resolve_expert_workspace_scope",
        new=AsyncMock(
            return_value=WorkspaceScope(expert_id="expert-a", session_ids=["older"])
        ),
    )


def test_expert_session_rejects_files_outside_its_scope(
    mocker: pytest_mock.MockerFixture,
):
    mocks = _mock_stream_internals(mocker)
    mocks.session.expert_id = "expert-a"
    _mock_attached_files(mocker, "/sessions/other-expert/secret.txt")

    response = client.post(
        "/sessions/sess-1/stream",
        json={"message": "hi", "file_ids": [ATTACHED_FILE_ID]},
    )

    assert response.status_code == 400
    assert "secret.txt" in response.json()["detail"]
    mocks.enqueue.assert_not_awaited()


def test_expert_session_accepts_files_from_its_own_conversations(
    mocker: pytest_mock.MockerFixture,
):
    mocks = _mock_stream_internals(mocker)
    mocks.session.expert_id = "expert-a"
    scope_mock = _mock_attached_files(mocker, "/sessions/sess-1/notes.txt")

    response = client.post(
        "/sessions/sess-1/stream",
        json={"message": "hi", "file_ids": [ATTACHED_FILE_ID]},
    )

    assert response.status_code == 200
    scope_mock.assert_awaited_once_with(TEST_USER_ID, "expert-a")
    assert mocks.enqueue.await_args.kwargs["file_ids"] == [ATTACHED_FILE_ID]


def test_personal_session_attaches_any_workspace_file(
    mocker: pytest_mock.MockerFixture,
):
    mocks = _mock_stream_internals(mocker)
    scope_mock = _mock_attached_files(mocker, "/sessions/expert-b-session/report.txt")

    response = client.post(
        "/sessions/sess-1/stream",
        json={"message": "hi", "file_ids": [ATTACHED_FILE_ID]},
    )

    assert response.status_code == 200
    scope_mock.assert_not_awaited()
    assert mocks.enqueue.await_args.kwargs["file_ids"] == [ATTACHED_FILE_ID]


# ─── Rate limit → 429 ─────────────────────────────────────────────────


def test_stream_chat_returns_429_on_daily_rate_limit(mocker: pytest_mock.MockerFixture):
    """When check_rate_limit raises RateLimitExceeded for daily limit the endpoint returns 429."""
    from backend.copilot.rate_limit import RateLimitExceeded

    _mock_stream_internals(mocker)
    # Ensure the rate-limit branch is entered by setting a non-zero limit.
    mocker.patch.object(chat_admission.config, "daily_cost_limit_microdollars", 10000)
    mocker.patch.object(chat_admission.config, "weekly_cost_limit_microdollars", 50000)
    mocker.patch(
        "backend.copilot.chats.admission.get_global_rate_limits",
        new_callable=AsyncMock,
        return_value=(10_000, 50_000, SubscriptionTier.BASIC),
    )
    mocker.patch(
        "backend.copilot.chats.admission.check_rate_limit",
        side_effect=RateLimitExceeded("daily", datetime.now(UTC) + timedelta(hours=1)),
    )

    response = client.post(
        "/sessions/sess-1/stream",
        json={"message": "hello"},
    )
    assert response.status_code == 429
    detail = response.json()["detail"]
    assert "daily" in detail["message"].lower()
    assert detail["kind"] == "usage_limit"


def test_stream_chat_codex_skips_platform_paywall_and_cost_limit(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocks = _mock_stream_internals(mocker, llm_auth_provider="codex")
    mocks.paywall.side_effect = fastapi.HTTPException(
        status_code=402,
        detail="subscription required",
    )
    mock_global_limits = mocker.patch(
        "backend.copilot.chats.admission.get_global_rate_limits",
        new_callable=AsyncMock,
        side_effect=AssertionError("platform cost limits must not run for Codex"),
    )
    mock_cost_limit = mocker.patch(
        "backend.copilot.chats.admission.check_rate_limit",
        new_callable=AsyncMock,
        side_effect=AssertionError("platform cost limits must not run for Codex"),
    )

    response = client.post(
        "/sessions/sess-1/stream",
        json={"message": "hello"},
    )

    assert response.status_code == 200
    mocks.paywall.assert_not_awaited()
    mock_global_limits.assert_not_awaited()
    mock_cost_limit.assert_not_awaited()
    mocks.enqueue.assert_awaited_once()


def test_stream_chat_platform_still_enforces_paywall(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocks = _mock_stream_internals(mocker)
    mocks.paywall.side_effect = fastapi.HTTPException(
        status_code=402,
        detail="subscription required",
    )

    response = client.post(
        "/sessions/sess-1/stream",
        json={"message": "hello"},
    )

    assert response.status_code == 402
    mocks.paywall.assert_awaited_once()
    mocks.enqueue.assert_not_awaited()


def test_stream_chat_on_a_chatgpt_connection_is_refused_once_the_org_plan_ended(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """The person's own connection needs no plan, but an organization whose
    plan has ended is read-only whatever the connection."""
    mocks = _mock_stream_internals(mocker, llm_auth_provider="codex")
    mocker.patch(
        "backend.data.entitlement.org_plan_has_ended",
        new=AsyncMock(return_value=True),
    )

    with pytest.raises(UserPaywalledError, match="you can't send messages until"):
        client.post("/sessions/sess-1/stream", json={"message": "hello"})
    mocks.paywall.assert_not_awaited()
    mocks.enqueue.assert_not_awaited()


def test_stream_chat_returns_429_on_weekly_rate_limit(
    mocker: pytest_mock.MockerFixture,
    chat_blocked_events: list[dict],
    test_user_id: str,
):
    """When check_rate_limit raises RateLimitExceeded for weekly limit the endpoint returns 429."""
    from backend.copilot.limit_tracking import LimitReading
    from backend.copilot.rate_limit import RateLimitExceeded

    _mock_stream_internals(mocker)
    mocker.patch.object(chat_admission.config, "daily_cost_limit_microdollars", 10000)
    mocker.patch.object(chat_admission.config, "weekly_cost_limit_microdollars", 50000)
    resets_at = datetime.now(UTC) + timedelta(days=3)
    mocker.patch(
        "backend.copilot.chats.admission.check_rate_limit",
        side_effect=RateLimitExceeded(
            "weekly", resets_at, reading=LimitReading(tier="PRO", used=0.06, cap=0.05)
        ),
    )

    response = client.post(
        "/sessions/sess-1/stream",
        json={"message": "hello"},
    )
    assert response.status_code == 429
    detail = response.json()["detail"]
    message = detail["message"].lower()
    assert "weekly" in message
    assert "resets in" in message
    assert chat_blocked_events == [
        {
            "distinct_id": test_user_id,
            "reason": "usage_limit",
            "limit": "weekly",
            "outcome": "refused",
            "surface": "chat",
            "tier": "PRO",
            "used": 0.06,
            "cap": 0.05,
            "resets_at": resets_at.isoformat(),
        }
    ]


def test_stream_chat_429_includes_reset_time(mocker: pytest_mock.MockerFixture):
    """The 429 response detail should include the human-readable reset time."""
    from backend.copilot.rate_limit import RateLimitExceeded

    _mock_stream_internals(mocker)
    mocker.patch.object(chat_admission.config, "daily_cost_limit_microdollars", 10000)
    mocker.patch.object(chat_admission.config, "weekly_cost_limit_microdollars", 50000)
    mocker.patch(
        "backend.copilot.chats.admission.check_rate_limit",
        side_effect=RateLimitExceeded(
            "daily", datetime.now(UTC) + timedelta(hours=2, minutes=30)
        ),
    )

    response = client.post(
        "/sessions/sess-1/stream",
        json={"message": "hello"},
    )
    assert response.status_code == 429
    detail = response.json()["detail"]
    assert "2h" in detail["message"]
    assert "Resets in" in detail["message"]


def test_stream_chat_429_carries_provider_failure_envelope_for_switch_connection(
    mocker: pytest_mock.MockerFixture,
):
    """The platform usage-cap 429 must be a structured ProviderFailure, not a
    bare string, so the frontend can offer "switch to another connection"
    (e.g. a connected BYOSUB/Codex credential) instead of only "upgrade your
    plan". A plain string here silently drops that UI even though the
    frontend already supports it end-to-end.
    """
    from backend.copilot.rate_limit import RateLimitExceeded

    _mock_stream_internals(mocker)
    mocker.patch.object(chat_admission.config, "daily_cost_limit_microdollars", 10000)
    mocker.patch.object(chat_admission.config, "weekly_cost_limit_microdollars", 50000)
    resets_at = datetime.now(UTC) + timedelta(hours=1)
    mocker.patch(
        "backend.copilot.chats.admission.check_rate_limit",
        side_effect=RateLimitExceeded("daily", resets_at),
    )

    response = client.post(
        "/sessions/sess-1/stream",
        json={"message": "hello"},
    )

    assert response.status_code == 429
    detail = response.json()["detail"]
    assert isinstance(detail, dict)
    assert detail["kind"] == "usage_limit"
    assert detail["authProvider"] == "platform"
    assert detail["resetsAt"] == int(resets_at.timestamp())


def test_stream_chat_returns_503_with_retry_after_when_rate_limit_unavailable(
    mocker: pytest_mock.MockerFixture,
):
    """Redis brown-out must NOT bypass the per-user USD cap.

    When ``check_rate_limit`` raises :class:`RateLimitUnavailable` the
    endpoint must respond 503 with ``Retry-After``, not 429 (different UX:
    transient outage, not "you hit your limit") and not 200 (which would
    silently let the user blast the LLM during the outage)."""
    from backend.copilot.rate_limit import RateLimitUnavailable

    _mock_stream_internals(mocker)
    mocker.patch.object(chat_admission.config, "daily_cost_limit_microdollars", 10000)
    mocker.patch.object(chat_admission.config, "weekly_cost_limit_microdollars", 50000)
    # Patch the limit-resolution helper so the test does not exercise the
    # real PostHog / tier-lookup path — keeps the assertion focused on
    # the RateLimitUnavailable → 503 mapping.
    mocker.patch(
        "backend.copilot.chats.admission.get_global_rate_limits",
        new_callable=AsyncMock,
        return_value=(10_000, 50_000, SubscriptionTier.BASIC),
    )
    mocker.patch(
        "backend.copilot.chats.admission.check_rate_limit",
        side_effect=RateLimitUnavailable(),
    )

    response = client.post(
        "/sessions/sess-1/stream",
        json={"message": "hello"},
    )
    assert response.status_code == 503
    assert response.headers.get("Retry-After") == "30"
    assert "degraded" in response.json()["detail"].lower()


def test_stream_chat_returns_503_when_stream_registry_unavailable(
    mocker: pytest_mock.MockerFixture,
):
    """``is_turn_in_flight`` runs BEFORE ``check_rate_limit`` in the
    pre-flight chain. A Redis brown-out at this step (e.g. ``hgetall`` on
    the session-meta key fails with ``RedisClusterException``) must be
    mapped to the same 503 + Retry-After response, NOT bubble as a raw
    HTTP 500 with internal Redis error in the body. Cap-bypass cannot
    happen (LLM is not invoked), but the UX must be polished."""
    from backend.copilot.pending_message_helpers import StreamRegistryUnavailable

    _mock_stream_internals(mocker)
    # Force the is_turn_in_flight branch to fail-closed by raising the
    # typed unavailability exception (helper-level Redis-error mapping is
    # exercised in pending_message_helpers_test).
    mocker.patch(
        "backend.copilot.chats.send.is_turn_in_flight",
        side_effect=StreamRegistryUnavailable(),
    )

    response = client.post(
        "/sessions/sess-1/stream",
        json={"message": "hello"},
    )
    assert response.status_code == 503
    assert response.headers.get("Retry-After") == "30"
    assert "degraded" in response.json()["detail"].lower()


@pytest.mark.parametrize("endpoint", ["stream", "messages/pending"])
def test_pending_history_outage_is_retryable_without_admitting_a_duplicate(
    mocker: pytest_mock.MockerFixture, endpoint: str
) -> None:
    mocks = _mock_stream_internals(mocker)
    push = _mock_pending_push(mocker, mocks.claims)
    in_flight = AsyncMock(return_value=True)
    for module in (chat_routes, chat_send):
        mocker.patch.object(module, "is_turn_in_flight", in_flight)
    lookup = mocker.patch.object(
        chat_admission,
        "chat_message_has_assistant_reply",
        AsyncMock(side_effect=ConnectionError("database unavailable")),
    )
    body = {"message": "Include the weekly totals", "message_id": "retry-after-db"}
    with fastapi.testclient.TestClient(app, raise_server_exceptions=False) as requester:
        response = requester.post(f"/sessions/sess-1/{endpoint}", json=body)
        lookup.assert_awaited_once()
        assert response.status_code == 503
        assert response.headers["Retry-After"] == "30"
        assert response.json() == {"detail": "Chat service degraded, retry shortly"}
        push.assert_not_awaited()
        mocks.enqueue.assert_not_awaited()

        lookup.side_effect = None
        lookup.return_value = None
        for _ in range(2):
            assert (
                requester.post(f"/sessions/sess-1/{endpoint}", json=body).status_code
                == 200
            )

    push.assert_awaited_once()
    mocks.enqueue.assert_not_awaited()


def test_expert_kickoff_history_outage_returns_retryable_refusal(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocks = _mock_stream_internals(mocker)
    mocks.session.expert_id = "3f8b0f7e-9f30-4a3b-a6a1-000000000001"
    lookup = mocker.patch.object(
        chat_admission,
        "chat_message_has_assistant_reply",
        AsyncMock(side_effect=ConnectionError("database unavailable")),
    )
    with fastapi.testclient.TestClient(app, raise_server_exceptions=False) as requester:
        response = requester.post(
            "/sessions/sess-1/stream",
            json={"message": "You were just hired.", "expert_kickoff": True},
        )
    lookup.assert_awaited_once()
    assert response.status_code == 503
    assert response.headers["Retry-After"] == "30"
    mocks.enqueue.assert_not_awaited()


# ─── Usage endpoint ───────────────────────────────────────────────────


def _mock_usage(
    mocker: pytest_mock.MockerFixture,
    *,
    daily_used: int = 500,
    weekly_used: int = 2000,
    daily_limit: int = 10000,
    weekly_limit: int = 50000,
    tier: "SubscriptionTier" = SubscriptionTier.BASIC,
) -> AsyncMock:
    """Mock get_usage_status and get_global_rate_limits for usage endpoint tests.

    Mocks both ``get_global_rate_limits`` (returns the given limits + tier) and
    ``get_usage_status`` so that tests exercise the endpoint without hitting
    PostHog or Prisma.
    """
    from backend.copilot.rate_limit import CoPilotUsageStatus, UsageWindow

    mocker.patch(
        "backend.api.features.chat.routes.get_global_rate_limits",
        new_callable=AsyncMock,
        return_value=(daily_limit, weekly_limit, tier),
    )

    resets_at = datetime.now(UTC) + timedelta(days=1)
    status = CoPilotUsageStatus(
        daily=UsageWindow(used=daily_used, limit=daily_limit, resets_at=resets_at),
        weekly=UsageWindow(used=weekly_used, limit=weekly_limit, resets_at=resets_at),
    )
    return mocker.patch(
        "backend.api.features.chat.routes.get_usage_status",
        new_callable=AsyncMock,
        return_value=status,
    )


def test_usage_returns_daily_and_weekly(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    """GET /usage returns percentages for daily and weekly windows only.

    The raw used/limit microdollar values MUST NOT leak — clients should not
    be able to derive per-turn cost or platform margins from the public API.
    """
    mock_get = _mock_usage(mocker, daily_used=500, weekly_used=2000)

    mocker.patch.object(chat_routes.config, "daily_cost_limit_microdollars", 10000)
    mocker.patch.object(chat_routes.config, "weekly_cost_limit_microdollars", 50000)

    response = client.get("/usage")

    assert response.status_code == 200
    data = response.json()
    # 500 / 10000 = 5%, 2000 / 50000 = 4%
    assert data["daily"]["percent_used"] == 5.0
    assert data["weekly"]["percent_used"] == 4.0
    # Raw spend/limit must not be exposed.
    assert "used" not in data["daily"]
    assert "limit" not in data["daily"]
    assert "used" not in data["weekly"]
    assert "limit" not in data["weekly"]

    mock_get.assert_called_once_with(
        user_id=test_user_id,
        daily_cost_limit=10000,
        weekly_cost_limit=50000,
        rate_limit_reset_cost=chat_routes.config.rate_limit_reset_cost,
        tier=SubscriptionTier.BASIC,
        org_id="test-org",
    )


def test_usage_uses_config_limits(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    """The endpoint forwards resolved limits from get_global_rate_limits to get_usage_status."""
    mock_get = _mock_usage(mocker, daily_limit=99999, weekly_limit=77777)

    mocker.patch.object(chat_routes.config, "rate_limit_reset_cost", 500)

    response = client.get("/usage")

    assert response.status_code == 200
    mock_get.assert_called_once_with(
        user_id=test_user_id,
        daily_cost_limit=99999,
        weekly_cost_limit=77777,
        rate_limit_reset_cost=500,
        tier=SubscriptionTier.BASIC,
        org_id="test-org",
    )


def test_usage_reports_the_limit_that_blocks_the_next_turn(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """Both windows used up: the client is told which one it waits for and
    when that refills, computed server-side from the meters' own status."""
    _mock_usage(mocker, daily_used=10000, weekly_used=50000)

    response = client.get("/usage")

    assert response.status_code == 200
    data = response.json()
    assert data["state"] == "exhausted"
    assert data["limiting_window"] == "weekly"
    assert data["resets_at"] == data["weekly"]["resets_at"]


def test_usage_state_is_ok_with_room_left(mocker: pytest_mock.MockerFixture) -> None:
    _mock_usage(mocker, daily_used=500, weekly_used=2000)

    data = client.get("/usage").json()

    assert (data["state"], data["limiting_window"], data["resets_at"]) == (
        "ok",
        None,
        None,
    )


def test_usage_rejects_unauthenticated_request() -> None:
    """GET /usage should return 401 when no valid JWT is provided."""
    unauthenticated_app = fastapi.FastAPI()
    unauthenticated_app.include_router(chat_routes.router)
    unauthenticated_client = fastapi.testclient.TestClient(unauthenticated_app)

    response = unauthenticated_client.get("/usage")

    assert response.status_code == 401


# ─── Suggested prompts endpoint ──────────────────────────────────────


def _mock_get_business_understanding(
    mocker: pytest_mock.MockerFixture,
    *,
    return_value=None,
):
    """Mock get_business_understanding."""
    return mocker.patch(
        "backend.api.features.chat.routes.get_business_understanding",
        new_callable=AsyncMock,
        return_value=return_value,
    )


def test_suggested_prompts_returns_themes(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    """User with themed prompts gets them back as themes list."""
    mock_understanding = MagicMock()
    mock_understanding.suggested_prompts = {
        "Learn": ["L1", "L2"],
        "Create": ["C1"],
    }
    _mock_get_business_understanding(mocker, return_value=mock_understanding)

    response = client.get("/suggested-prompts")

    assert response.status_code == 200
    data = response.json()
    assert "themes" in data
    themes_by_name = {t["name"]: t["prompts"] for t in data["themes"]}
    assert themes_by_name["Learn"] == ["L1", "L2"]
    assert themes_by_name["Create"] == ["C1"]


def test_suggested_prompts_no_understanding(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    """User with no understanding gets empty themes list."""
    _mock_get_business_understanding(mocker, return_value=None)

    response = client.get("/suggested-prompts")

    assert response.status_code == 200
    assert response.json() == {"themes": []}


def test_suggested_prompts_empty_prompts(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    """User with understanding but empty prompts gets empty themes list."""
    mock_understanding = MagicMock()
    mock_understanding.suggested_prompts = {}
    _mock_get_business_understanding(mocker, return_value=mock_understanding)

    response = client.get("/suggested-prompts")

    assert response.status_code == 200
    assert response.json() == {"themes": []}


# ─── Create session: dry_run contract ─────────────────────────────────


def _mock_create_chat_session(mocker: pytest_mock.MockerFixture):
    """Mock create_chat_session to return a fake session."""
    from backend.copilot.model import ChatSession

    async def _fake_create(
        user_id: str,
        *,
        dry_run: bool,
        builder_graph_id: str | None = None,
        organization_id: str | None = None,
        team_id: str | None = None,
        source_platform: str | None = None,
        llm_auth_provider: CopilotLlmAuthProvider = "platform",
        llm_credential_id: str | None = None,
        expert_id: str | None = None,
        autopilot_mode: AutopilotMode | None = None,
    ):
        return ChatSession.new(
            user_id,
            dry_run=dry_run,
            llm_auth_provider=llm_auth_provider,
            llm_credential_id=llm_credential_id,
            expert_id=expert_id,
            autopilot_mode=autopilot_mode,
        )

    return mocker.patch(
        "backend.copilot.chats.start.create_chat_session",
        new_callable=AsyncMock,
        side_effect=_fake_create,
    )


def _codex_credentials(
    credential_id: str = "cred-codex",
    *,
    provider_state: str | None = VALID_CODEX_PROVIDER_STATE,
    provider_state_version: int = 1,
) -> OAuth2Credentials:
    return OAuth2Credentials(
        id=credential_id,
        provider="codex",
        access_token=SecretStr("access"),
        refresh_token=SecretStr("refresh"),
        scopes=[],
        refresh_strategy="provider_runtime",
        provider_state=SecretStr(provider_state) if provider_state else None,
        provider_state_version=provider_state_version,
    )


def _microsoft_365_copilot_credentials(
    credential_id: str = "cred-microsoft",
) -> OAuth2Credentials:
    return OAuth2Credentials(
        id=credential_id,
        provider=ProviderName.MICROSOFT_365_COPILOT,
        access_token=SecretStr("access"),
        refresh_token=SecretStr("refresh"),
        scopes=Microsoft365CopilotDeviceAuthHandler.DEFAULT_SCOPES,
    )


def _set_self_hosted_chat_config(
    mocker: pytest_mock.MockerFixture,
    *,
    configured: bool,
) -> None:
    mocker.patch.object(chat_transports.settings.config, "behave_as", BehaveAs.LOCAL)
    self_hosted_config = MagicMock()
    self_hosted_config.test_mode = False
    self_hosted_config.use_claude_code_subscription = False
    self_hosted_config.main_client_credentials = (
        ("configured-key", "http://llm.example/v1")
        if configured
        else (None, "https://api.anthropic.com/v1/")
    )
    mocker.patch.object(chat_transports, "config", self_hosted_config)


def test_list_chat_transports_hosted_platform_only(
    test_user_id: str,
) -> None:
    response = client.get("/transports")

    assert response.status_code == 200
    assert response.json() == {
        "transports": [
            {
                "auth_provider": "platform",
                "credential_id": None,
                "label": "AutoGPT Platform",
                "available": True,
                "default": True,
            }
        ]
    }


def test_list_chat_transports_hosted_defaults_to_platform_with_codex(
    test_user_id: str,
) -> None:
    chat_transports.credentials_manager.store.get_creds_by_provider.return_value = [
        _codex_credentials()
    ]

    response = client.get("/transports")

    assert response.status_code == 200
    assert response.json() == {
        "transports": [
            {
                "auth_provider": "platform",
                "credential_id": None,
                "label": "AutoGPT Platform",
                "available": True,
                "default": True,
            },
            {
                "auth_provider": "codex",
                "credential_id": "cred-codex",
                "label": "ChatGPT",
                "available": True,
                "default": False,
            },
        ]
    }


def test_list_chat_transports_includes_microsoft_365_copilot(
    test_user_id: str,
) -> None:
    lookup = chat_transports.credentials_manager.store.get_creds_by_provider
    credential = _microsoft_365_copilot_credentials()
    lookup.side_effect = lambda _user_id, provider: (
        [credential] if provider == ProviderName.MICROSOFT_365_COPILOT else []
    )

    response = client.get("/transports")

    assert response.status_code == 200
    assert response.json()["transports"] == [
        {
            "auth_provider": "platform",
            "credential_id": None,
            "label": "AutoGPT Platform",
            "available": True,
            "default": True,
        },
        {
            "auth_provider": "microsoft_365_copilot",
            "credential_id": "cred-microsoft",
            "label": "Microsoft 365 Copilot",
            "available": True,
            "default": False,
        },
    ]


def test_list_chat_transports_hosted_omits_codex_without_required_plan(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    access = mocker.patch.object(
        chat_transports,
        "has_codex_access_for_discovery",
        new=AsyncMock(return_value=False),
    )
    lookup = chat_transports.credentials_manager.store.get_creds_by_provider
    lookup.return_value = [_codex_credentials()]

    response = client.get("/transports")

    assert response.status_code == 200
    assert response.json() == {
        "transports": [
            {
                "auth_provider": "platform",
                "credential_id": None,
                "label": "AutoGPT Platform",
                "available": True,
                "default": True,
            }
        ]
    }
    access.assert_awaited_once_with(test_user_id)
    # Only Microsoft connections are read; ChatGPT ones are never looked up.
    assert [call.args for call in lookup.await_args_list] == [
        (test_user_id, ProviderName.MICROSOFT),
        (test_user_id, ProviderName.MICROSOFT_365_COPILOT),
    ]


def test_list_chat_transports_omits_invalid_codex_credentials(
    test_user_id: str,
) -> None:
    chat_transports.credentials_manager.store.get_creds_by_provider.return_value = [
        _codex_credentials(provider_state=None)
    ]

    response = client.get("/transports")

    assert response.status_code == 200
    assert [
        transport["auth_provider"] for transport in response.json()["transports"]
    ] == ["platform"]


@pytest.mark.parametrize("configured", [False, True])
def test_list_chat_transports_self_hosted_platform_availability(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
    configured: bool,
) -> None:
    _set_self_hosted_chat_config(mocker, configured=configured)

    response = client.get("/transports")

    assert response.status_code == 200
    assert response.json() == {
        "transports": [
            {
                "auth_provider": "platform",
                "credential_id": None,
                "label": "Self-hosted chat",
                "available": configured,
                "default": configured,
            }
        ]
    }


def test_list_chat_transports_self_hosted_codex_is_default_without_deployment(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    _set_self_hosted_chat_config(mocker, configured=False)
    chat_transports.credentials_manager.store.get_creds_by_provider.return_value = [
        _codex_credentials()
    ]

    response = client.get("/transports")

    assert response.status_code == 200
    assert response.json()["transports"] == [
        {
            "auth_provider": "platform",
            "credential_id": None,
            "label": "Self-hosted chat",
            "available": False,
            "default": False,
        },
        {
            "auth_provider": "codex",
            "credential_id": "cred-codex",
            "label": "ChatGPT",
            "available": True,
            "default": True,
        },
    ]


def test_list_chat_transports_self_hosted_deployment_stays_default_with_codex(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    _set_self_hosted_chat_config(mocker, configured=True)
    chat_transports.credentials_manager.store.get_creds_by_provider.return_value = [
        _codex_credentials()
    ]

    response = client.get("/transports")

    assert response.status_code == 200
    platform, codex = response.json()["transports"]
    assert platform == {
        "auth_provider": "platform",
        "credential_id": None,
        "label": "Self-hosted chat",
        "available": True,
        "default": True,
    }
    assert codex == {
        "auth_provider": "codex",
        "credential_id": "cred-codex",
        "label": "ChatGPT",
        "available": True,
        "default": False,
    }


def test_someone_who_only_views_a_team_cannot_chat_there() -> None:
    """Starting and running a chat each take a role in the team beyond
    looking at its workflows. A billing manager is a member like any other there (`resource_roles_db_test.py`).
    """
    app.dependency_overrides[get_request_context] = lambda: RequestContext(
        user_id=TEST_USER_ID,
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

    responses = [
        client.post("/sessions"),
        client.post("/sessions/sess-1/stream", json={"message": "create a folder"}),
    ]

    assert [(r.status_code, r.json()["detail"]) for r in responses] == [
        (403, "Your role in this workspace doesn't allow this.")
    ] * 2


# ─── the default connection for new chats ──────────────────────────────


def test_list_chat_transports_marks_the_saved_default(
    test_user_id: str,
) -> None:
    chat_transports.credentials_manager.store.get_creds_by_provider.return_value = [
        _codex_credentials()
    ]
    chat_transports.user_db().get_user_default_chat_route.return_value = (
        "codex",
        "cred-codex",
    )

    response = client.get("/transports")

    assert response.status_code == 200
    platform, codex = response.json()["transports"]
    assert platform["default"] is False
    assert codex["default"] is True


def test_set_default_transport_saves_the_choice(
    test_user_id: str,
) -> None:
    chat_transports.credentials_manager.store.get_creds_by_provider.return_value = [
        _codex_credentials()
    ]

    response = client.put(
        "/transports/default",
        json={"auth_provider": "codex", "credential_id": "cred-codex"},
    )

    assert response.status_code == 200
    chat_transports.set_user_default_chat_route.assert_awaited_once_with(
        test_user_id, "codex", "cred-codex"
    )
    platform, codex = response.json()["transports"]
    assert platform["default"] is False
    assert codex["default"] is True


def test_set_default_transport_clears_the_choice(
    test_user_id: str,
) -> None:
    chat_transports.user_db().get_user_default_chat_route.return_value = (
        "codex",
        "cred-codex",
    )

    response = client.put("/transports/default", json={})

    assert response.status_code == 200
    chat_transports.set_user_default_chat_route.assert_awaited_once_with(
        test_user_id, None, None
    )


def test_set_default_transport_requires_an_account_for_chatgpt() -> None:
    response = client.put("/transports/default", json={"auth_provider": "codex"})

    assert response.status_code == 422
    assert response.json()["detail"] == "codex_credential_required"
    chat_transports.set_user_default_chat_route.assert_not_awaited()


def test_set_default_transport_rejects_an_unknown_account() -> None:
    response = client.put(
        "/transports/default",
        json={"auth_provider": "codex", "credential_id": "cred-nope"},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "codex_credential_not_found"
    chat_transports.set_user_default_chat_route.assert_not_awaited()


def test_set_default_transport_reports_a_missing_user_profile() -> None:
    chat_transports.set_user_default_chat_route.side_effect = NotFoundError(
        "User user-1 not found"
    )

    response = client.put(
        "/transports/default",
        json={"auth_provider": "platform"},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "User user-1 not found"


def test_set_default_transport_documents_not_found_responses() -> None:
    operation = client.get("/openapi.json").json()["paths"]["/transports/default"][
        "put"
    ]

    assert operation["responses"]["404"]["description"] == (
        "The credential or user profile was not found"
    )


def test_set_default_transport_rejects_unknown_fields() -> None:
    response = client.put(
        "/transports/default",
        json={"auth_provider": "platform", "make_it_sticky": True},
    )

    assert response.status_code == 422


def test_create_session_uses_the_saved_default(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    """A new chat with no route in the request starts on the saved default."""
    chat_transports.credentials_manager.store.get_creds_by_provider.return_value = [
        _codex_credentials()
    ]
    chat_transports.user_db().get_user_default_chat_route.return_value = (
        "codex",
        "cred-codex",
    )
    mock_create = _mock_create_chat_session(mocker)
    mock_paywall = mocker.patch(
        "backend.api.features.chat.admission.enforce_entitlement",
        new_callable=AsyncMock,
    )

    response = client.post("/sessions", json={})

    assert response.status_code == 200
    assert mock_create.call_args.kwargs["llm_auth_provider"] == "codex"
    assert mock_create.call_args.kwargs["llm_credential_id"] == "cred-codex"
    # The platform paywall is for platform-backed turns; this one isn't.
    mock_paywall.assert_not_awaited()


def test_an_explicit_route_still_beats_the_saved_default(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    chat_transports.credentials_manager.store.get_creds_by_provider.return_value = [
        _codex_credentials()
    ]
    chat_transports.user_db().get_user_default_chat_route.return_value = (
        "codex",
        "cred-codex",
    )
    mock_create = _mock_create_chat_session(mocker)
    mocker.patch(
        "backend.api.features.chat.admission.enforce_entitlement",
        new_callable=AsyncMock,
    )

    response = client.post("/sessions", json={"llm_auth_provider": "platform"})

    assert response.status_code == 200
    assert mock_create.call_args.kwargs["llm_auth_provider"] == "platform"
    assert mock_create.call_args.kwargs["llm_credential_id"] is None


def test_a_saved_default_that_vanished_falls_back_instead_of_failing(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    """The saved ChatGPT account was disconnected since it was chosen."""
    chat_transports.user_db().get_user_default_chat_route.return_value = (
        "codex",
        "cred-gone",
    )
    mock_create = _mock_create_chat_session(mocker)
    mocker.patch(
        "backend.api.features.chat.admission.enforce_entitlement",
        new_callable=AsyncMock,
    )

    response = client.post("/sessions", json={})

    assert response.status_code == 200
    assert mock_create.call_args.kwargs["llm_auth_provider"] == "platform"


def test_create_session_dry_run_true(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    """Sending ``{"dry_run": true}`` sets metadata.dry_run to True."""
    _mock_create_chat_session(mocker)

    response = client.post("/sessions", json={"dry_run": True})

    assert response.status_code == 200
    assert response.json()["metadata"]["dry_run"] is True


def test_create_session_dry_run_default_false(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    """Empty body defaults dry_run to False."""
    _mock_create_chat_session(mocker)

    response = client.post("/sessions")

    assert response.status_code == 200
    assert response.json()["metadata"]["dry_run"] is False
    assert response.json()["metadata"]["execution_target"] == {"kind": "cloud"}


def test_create_session_explicit_cloud_uses_normal_creation(
    mocker: pytest_mock.MockerFixture,
) -> None:
    create = _mock_create_chat_session(mocker)
    local_create = mocker.patch(
        "backend.api.features.chat.routes._create_local_chat_session",
        new_callable=AsyncMock,
    )

    response = client.post(
        "/sessions",
        json={"execution_target": {"kind": "cloud"}},
    )

    assert response.status_code == 200
    create.assert_awaited_once()
    local_create.assert_not_awaited()


@pytest.mark.asyncio
async def test_local_session_activation_failure_detaches_and_deletes(
    mocker: pytest_mock.MockerFixture,
) -> None:
    detach, delete = _patch_failing_local_activation(mocker)

    with pytest.raises(fastapi.HTTPException) as raised:
        await chat_routes._create_local_chat_session(
            user_id="user-1",
            organization_id="org-1",
            team_id="team-1",
            dry_run=False,
            target=_LOCAL_TARGET,
        )

    assert raised.value.status_code == 503
    detach.assert_awaited_once()
    delete.assert_awaited_once()
    assert delete.await_args.kwargs["organization_id"] == "org-1"


@pytest.mark.asyncio
async def test_local_session_cleanup_deletes_under_the_tenancy_it_was_saved_with(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """create_chat_session resolves a private expert's tenancy again. If that
    moved since this request resolved it, the cleanup must delete under the
    tenancy the row was saved with, or the delete matches nothing and the
    session is orphaned."""
    mocker.patch(
        "backend.api.features.chat.routes.experts_db.resolve_private_expert_tenancy",
        new_callable=AsyncMock,
        return_value=("org-resolved", "team-resolved"),
    )

    async def create_after_a_move(user_id, *, session_id, execution_target, **_):
        return ChatSession.new(
            user_id,
            dry_run=False,
            session_id=session_id,
            execution_target=execution_target,
            organization_id="org-moved",
            team_id="team-moved",
        )

    _, delete = _patch_failing_local_activation(mocker, create=create_after_a_move)

    with pytest.raises(fastapi.HTTPException):
        await chat_routes._create_local_chat_session(
            user_id="user-1",
            organization_id="org-1",
            team_id="team-1",
            dry_run=False,
            target=_LOCAL_TARGET,
            expert_id="expert-1",
        )

    delete.assert_awaited_once()
    assert delete.await_args.kwargs["organization_id"] == "org-moved"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("attach_error", "undone"),
    [
        (MachineControlError("MACHINE_REQUEST_TIMEOUT", "no reply"), True),
        (
            MachineControlError("SESSION_ALREADY_ACTIVE", "busy", refused=True),
            False,
        ),
    ],
)
async def test_an_attach_the_machine_never_answered_is_undone(
    mocker: pytest_mock.MockerFixture, attach_error: MachineControlError, undone: bool
) -> None:
    """An attach that timed out may have happened on the machine, and would
    refuse the user's retry as SESSION_ALREADY_ACTIVE; undo it. One the
    machine refused changed nothing there, so leave the machine alone."""
    detach, delete = _patch_failing_local_activation(mocker, attach_error=attach_error)

    with pytest.raises(fastapi.HTTPException):
        await chat_routes._create_local_chat_session(
            user_id="user-1",
            organization_id="org-1",
            team_id="team-1",
            dry_run=False,
            target=_LOCAL_TARGET,
        )

    assert detach.await_count == (1 if undone else 0)
    # The insert comes after the attach, so no row of this request's exists.
    delete.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_cloud_chat_that_won_the_id_survives_the_local_cleanup(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """A Cloud create for the same id takes no Local PC lock. If it inserts
    first, this create is refused on the id (`SessionIdConflictError`, the
    route's 409), and the cleanup must leave the Cloud chat that won alone."""

    async def insert_after_the_cloud_create(user_id, *, session_id, **_):
        raise SessionIdConflictError(session_id)

    detach, delete = _patch_failing_local_activation(
        mocker, create=insert_after_the_cloud_create
    )
    mocker.patch(
        "backend.api.features.chat.routes.get_chat_session_metadata",
        new_callable=AsyncMock,
        side_effect=lambda session_id, user_id: ChatSession.new(
            user_id, dry_run=False, session_id=session_id
        ),
    )

    with pytest.raises(SessionIdConflictError):
        await chat_routes._create_local_chat_session(
            user_id="user-1",
            organization_id="org-1",
            team_id="team-1",
            dry_run=False,
            target=_LOCAL_TARGET,
        )

    detach.assert_awaited_once()
    delete.assert_not_awaited()


_LOCAL_TARGET = chat_routes.LocalExecutionTargetRequest(
    machine_id="machine-1",
    expected_connection_id="connection-1",
    browse_id="browse-1",
    directory_ref="directory-1",
)


def _patch_failing_local_activation(
    mocker: pytest_mock.MockerFixture,
    *,
    create=None,
    attach_error: BaseException | None = None,
):
    """Stub a Local PC create through attach and save, failing at activation.

    The default ``create`` saves the row under the tenancy it is given, as
    ``create_chat_session`` does. Returns the detach and delete mocks."""
    binding = MachineSessionBinding(
        session_id="placeholder",
        allowed_root="/workspace",
        fingerprint="a" * 64,
        revision=1,
        root_grant="grant-1",
    )

    async def _attach(_presence, *, session_id, browse_id, directory_ref):
        return binding.model_copy(update={"session_id": session_id})

    async def _create(
        user_id, *, session_id, execution_target, organization_id, team_id, **_
    ):
        return ChatSession.new(
            user_id,
            dry_run=False,
            session_id=session_id,
            execution_target=execution_target,
            organization_id=organization_id,
            team_id=team_id,
        )

    mocker.patch(
        "backend.api.features.chat.routes.is_local_executor_enabled",
        new_callable=AsyncMock,
        return_value=True,
    )
    mocker.patch(
        "backend.api.features.chat.routes.ChatConfig",
        return_value=SimpleNamespace(
            local_pc_executor_oauth_client_id="autogpt-local-executor",
        ),
    )
    mocker.patch(
        "backend.api.features.chat.routes.get_machine_presence",
        new_callable=AsyncMock,
        return_value=SimpleNamespace(connection_id="connection-1"),
    )
    mocker.patch(
        "backend.api.features.chat.routes.attach_machine_session",
        new_callable=AsyncMock,
        side_effect=attach_error or _attach,
    )
    saved: dict[str, ChatSession] = {}

    async def _insert(*args, **kwargs):
        row = await (create or _create)(*args, **kwargs)
        saved[row.session_id] = row
        return row

    mocker.patch(
        "backend.api.features.chat.routes.create_chat_session",
        new_callable=AsyncMock,
        side_effect=_insert,
    )
    mocker.patch(
        "backend.api.features.chat.routes.get_chat_session_metadata",
        new_callable=AsyncMock,
        side_effect=lambda session_id, user_id: saved.get(session_id),
    )
    mocker.patch(
        "backend.api.features.chat.routes.activate_machine_session",
        new_callable=AsyncMock,
        side_effect=MachineControlError("ACTIVATE_FAILED", "activate failed"),
    )
    detach = mocker.patch(
        "backend.api.features.chat.routes.detach_machine_session",
        new_callable=AsyncMock,
    )
    delete = mocker.patch(
        "backend.api.features.chat.routes.delete_chat_session",
        new_callable=AsyncMock,
        return_value=True,
    )
    return detach, delete


@pytest.mark.asyncio
@pytest.mark.parametrize("expert_id", [None, "expert-1"])
@pytest.mark.parametrize("llm_auth_provider", ["platform", "codex"])
async def test_local_session_success_detaches_validation_child(
    mocker: pytest_mock.MockerFixture,
    expert_id: str | None,
    llm_auth_provider: CopilotLlmAuthProvider,
) -> None:
    llm_credential_id = "credential-1" if llm_auth_provider == "codex" else None
    tenancy = mocker.patch(
        "backend.api.features.chat.routes.experts_db.resolve_private_expert_tenancy",
        new=AsyncMock(return_value=("private-org", None)),
    )
    target = chat_routes.LocalExecutionTargetRequest(
        machine_id="machine-1",
        expected_connection_id="connection-1",
        browse_id="browse-1",
        directory_ref="directory-1",
    )
    presence = SimpleNamespace(connection_id="connection-1")

    async def _attach(_presence, *, session_id, browse_id, directory_ref):
        return MachineSessionBinding(
            session_id=session_id,
            allowed_root="/workspace",
            fingerprint="a" * 64,
            revision=1,
            root_grant="grant-1",
        )

    async def _create(user_id, *, session_id, execution_target, **_kwargs):
        return ChatSession.new(
            user_id,
            dry_run=False,
            session_id=session_id,
            execution_target=execution_target,
            llm_auth_provider=_kwargs["llm_auth_provider"],
            llm_credential_id=_kwargs["llm_credential_id"],
            expert_id=_kwargs["expert_id"],
            organization_id=_kwargs["organization_id"],
        )

    async def _activate(_presence, binding):
        return binding

    manager = MagicMock()
    manager.wait_for = AsyncMock()
    manager.get_hello_async = AsyncMock(
        return_value=ShimHello(
            machine_id="machine-1",
            platform="linux",
            arch="x86_64",
            allowed_root="/workspace",
        )
    )
    mocker.patch(
        "backend.api.features.chat.routes.is_local_executor_enabled",
        new_callable=AsyncMock,
        return_value=True,
    )
    mocker.patch(
        "backend.api.features.chat.routes.ChatConfig",
        return_value=SimpleNamespace(
            local_pc_executor_oauth_client_id="autogpt-local-executor",
        ),
    )
    mocker.patch(
        "backend.api.features.chat.routes.get_machine_presence",
        new_callable=AsyncMock,
        return_value=presence,
    )
    mocker.patch(
        "backend.api.features.chat.routes.attach_machine_session",
        new_callable=AsyncMock,
        side_effect=_attach,
    )
    mocker.patch(
        "backend.api.features.chat.routes.create_chat_session",
        new_callable=AsyncMock,
        side_effect=_create,
    )
    mocker.patch(
        "backend.api.features.chat.routes.activate_machine_session",
        new_callable=AsyncMock,
        side_effect=_activate,
    )
    mocker.patch(
        "backend.api.features.chat.routes.get_shim_manager",
        return_value=manager,
    )
    detach = mocker.patch(
        "backend.api.features.chat.routes.detach_machine_session",
        new_callable=AsyncMock,
    )

    session = await chat_routes._create_local_chat_session(
        user_id="user-1",
        organization_id="org-1",
        team_id="team-1",
        dry_run=False,
        target=target,
        llm_auth_provider=llm_auth_provider,
        llm_credential_id=llm_credential_id,
        expert_id=expert_id,
    )

    assert session.metadata.llm_auth_provider == llm_auth_provider
    assert session.metadata.llm_credential_id == llm_credential_id
    assert session.expert_id == expert_id
    if expert_id:
        tenancy.assert_awaited_once_with("user-1", expert_id)
        assert session.organization_id == "private-org"
    else:
        tenancy.assert_not_awaited()
        assert session.organization_id == "org-1"
    assert session.metadata.execution_target.kind == "local"
    detach.assert_awaited_once_with(presence, session.session_id)


@pytest.mark.asyncio
async def test_local_session_detach_failure_preserves_valid_session(
    mocker: pytest_mock.MockerFixture,
) -> None:
    target = chat_routes.LocalExecutionTargetRequest(
        machine_id="machine-1",
        expected_connection_id="connection-1",
        browse_id="browse-1",
        directory_ref="directory-1",
    )
    presence = SimpleNamespace(connection_id="connection-1")

    async def _attach(_presence, *, session_id, browse_id, directory_ref):
        return MachineSessionBinding(
            session_id=session_id,
            allowed_root="/workspace",
            fingerprint="a" * 64,
            revision=1,
            root_grant="grant-1",
        )

    async def _create(user_id, *, session_id, execution_target, **_kwargs):
        return ChatSession.new(
            user_id,
            dry_run=False,
            session_id=session_id,
            execution_target=execution_target,
        )

    async def _activate(_presence, binding):
        return binding

    manager = MagicMock()
    manager.wait_for = AsyncMock()
    manager.get_hello_async = AsyncMock(
        return_value=ShimHello(
            machine_id="machine-1",
            platform="linux",
            arch="x86_64",
            allowed_root="/workspace",
        )
    )
    mocker.patch(
        "backend.api.features.chat.routes.is_local_executor_enabled",
        new_callable=AsyncMock,
        return_value=True,
    )
    mocker.patch(
        "backend.api.features.chat.routes.ChatConfig",
        return_value=SimpleNamespace(
            local_pc_executor_oauth_client_id="autogpt-local-executor",
        ),
    )
    mocker.patch(
        "backend.api.features.chat.routes.get_machine_presence",
        new_callable=AsyncMock,
        return_value=presence,
    )
    mocker.patch(
        "backend.api.features.chat.routes.attach_machine_session",
        new_callable=AsyncMock,
        side_effect=_attach,
    )
    mocker.patch(
        "backend.api.features.chat.routes.create_chat_session",
        new_callable=AsyncMock,
        side_effect=_create,
    )
    mocker.patch(
        "backend.api.features.chat.routes.activate_machine_session",
        new_callable=AsyncMock,
        side_effect=_activate,
    )
    mocker.patch(
        "backend.api.features.chat.routes.get_shim_manager",
        return_value=manager,
    )
    detach = mocker.patch(
        "backend.api.features.chat.routes.detach_machine_session",
        new_callable=AsyncMock,
        side_effect=RuntimeError("control channel unavailable"),
    )
    delete = mocker.patch(
        "backend.api.features.chat.routes.delete_chat_session",
        new_callable=AsyncMock,
    )

    session = await chat_routes._create_local_chat_session(
        user_id="user-1",
        organization_id="org-1",
        team_id="team-1",
        dry_run=False,
        target=target,
    )

    assert session.metadata.execution_target.kind == "local"
    detach.assert_awaited_once_with(presence, session.session_id)
    delete.assert_not_awaited()


def _bound_local_session(
    session_id: str, directory_ref: str = "directory-1"
) -> ChatSession:
    return ChatSession.new(
        "user-1",
        dry_run=False,
        session_id=session_id,
        organization_id="org-1",
        team_id="team-1",
        execution_target=chat_routes.LocalExecutionTargetMetadata(
            machine_id="machine-1",
            directory_ref=directory_ref,
            allowed_root="/workspace",
            root_fingerprint="a" * 64,
            root_grant="grant-1",
        ),
    )


def _mock_local_create_preconditions(mocker: pytest_mock.MockerFixture) -> MagicMock:
    mocker.patch(
        "backend.api.features.chat.routes.is_local_executor_enabled",
        new_callable=AsyncMock,
        return_value=True,
    )
    mocker.patch(
        "backend.api.features.chat.routes.ChatConfig",
        return_value=SimpleNamespace(
            local_pc_executor_oauth_client_id="autogpt-local-executor",
        ),
    )
    mocker.patch(
        "backend.api.features.chat.routes.get_machine_presence",
        new_callable=AsyncMock,
        return_value=SimpleNamespace(connection_id="connection-1"),
    )
    return mocker.patch(
        "backend.api.features.chat.routes.attach_machine_session",
        new_callable=AsyncMock,
    )


@pytest.mark.asyncio
async def test_local_session_retry_adopts_the_session_its_first_attempt_made(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """A retry after a lost response names the same session id and target; it
    gets the committed session back and never touches the machine again."""
    session_id = str(uuid4())
    attach = _mock_local_create_preconditions(mocker)
    mocker.patch(
        "backend.copilot.model.get_chat_session",
        new_callable=AsyncMock,
        return_value=_bound_local_session(session_id),
    )
    create = mocker.patch(
        "backend.api.features.chat.routes.create_chat_session", new_callable=AsyncMock
    )

    session = await chat_routes._create_local_chat_session(
        user_id="user-1",
        organization_id="org-1",
        team_id="team-1",
        dry_run=False,
        session_id=session_id,
        target=chat_routes.LocalExecutionTargetRequest(
            machine_id="machine-1",
            expected_connection_id="connection-1",
            browse_id="browse-1",
            directory_ref="directory-1",
        ),
    )

    assert session.session_id == session_id
    attach.assert_not_awaited()
    create.assert_not_awaited()


@pytest.mark.asyncio
async def test_local_session_retry_adopts_even_while_the_machine_is_offline(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """Adopting a committed session needs nothing from the machine, so a retry
    still gets it back after the machine went offline."""
    session_id = str(uuid4())
    attach = _mock_local_create_preconditions(mocker)
    mocker.patch(
        "backend.api.features.chat.routes.get_machine_presence",
        new_callable=AsyncMock,
        side_effect=MachineNotConnectedError("MACHINE_NOT_CONNECTED", "offline"),
    )
    mocker.patch(
        "backend.copilot.model.get_chat_session",
        new_callable=AsyncMock,
        return_value=_bound_local_session(session_id),
    )

    session = await chat_routes._create_local_chat_session(
        user_id="user-1",
        organization_id="org-1",
        team_id="team-1",
        dry_run=False,
        session_id=session_id,
        target=_LOCAL_TARGET,
    )

    assert session.session_id == session_id
    attach.assert_not_awaited()


@pytest.mark.asyncio
async def test_local_session_id_of_another_user_is_refused_before_attaching(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """The insert would fail on another user's id only after the machine had
    attached a folder; refuse the id before touching the machine."""
    session_id = str(uuid4())
    attach = _mock_local_create_preconditions(mocker)

    async def _get(session_id_: str, user_id: str | None = None):
        return None if user_id else _bound_local_session(session_id_)

    mocker.patch("backend.copilot.model.get_chat_session", side_effect=_get)

    with pytest.raises(SessionIdConflictError):
        await chat_routes._create_local_chat_session(
            user_id="user-1",
            organization_id="org-1",
            team_id="team-1",
            dry_run=False,
            session_id=session_id,
            target=_LOCAL_TARGET,
        )

    attach.assert_not_awaited()


@pytest.mark.asyncio
async def test_local_session_id_bound_elsewhere_is_refused_untouched(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """An id already bound to another folder is a conflict, and the request
    that lost it detaches and deletes nothing."""
    session_id = str(uuid4())
    attach = _mock_local_create_preconditions(mocker)
    mocker.patch(
        "backend.copilot.model.get_chat_session",
        new_callable=AsyncMock,
        return_value=_bound_local_session(session_id, directory_ref="directory-2"),
    )
    detach = mocker.patch(
        "backend.api.features.chat.routes.detach_machine_session",
        new_callable=AsyncMock,
    )
    delete = mocker.patch(
        "backend.api.features.chat.routes.delete_chat_session",
        new_callable=AsyncMock,
    )

    with pytest.raises(SessionIdConflictError):
        await chat_routes._create_local_chat_session(
            user_id="user-1",
            organization_id="org-1",
            team_id="team-1",
            dry_run=False,
            session_id=session_id,
            target=chat_routes.LocalExecutionTargetRequest(
                machine_id="machine-1",
                expected_connection_id="connection-1",
                browse_id="browse-1",
                directory_ref="directory-1",
            ),
        )

    attach.assert_not_awaited()
    detach.assert_not_awaited()
    delete.assert_not_awaited()


@pytest.mark.asyncio
async def test_local_session_creation_cancellation_still_compensates(
    mocker: pytest_mock.MockerFixture,
) -> None:
    target = chat_routes.LocalExecutionTargetRequest(
        machine_id="machine-1",
        expected_connection_id="connection-1",
        browse_id="browse-1",
        directory_ref="directory-1",
    )
    presence = SimpleNamespace(connection_id="connection-1")

    async def _attach(_presence, *, session_id, browse_id, directory_ref):
        return MachineSessionBinding(
            session_id=session_id,
            allowed_root="/workspace",
            fingerprint="a" * 64,
            revision=1,
            root_grant="grant-1",
        )

    mocker.patch(
        "backend.api.features.chat.routes.is_local_executor_enabled",
        new_callable=AsyncMock,
        return_value=True,
    )
    mocker.patch(
        "backend.api.features.chat.routes.ChatConfig",
        return_value=SimpleNamespace(
            local_pc_executor_oauth_client_id="autogpt-local-executor",
        ),
    )
    mocker.patch(
        "backend.api.features.chat.routes.get_machine_presence",
        new_callable=AsyncMock,
        return_value=presence,
    )
    mocker.patch(
        "backend.api.features.chat.routes.attach_machine_session",
        new_callable=AsyncMock,
        side_effect=_attach,
    )
    mocker.patch(
        "backend.api.features.chat.routes.create_chat_session",
        new_callable=AsyncMock,
        side_effect=asyncio.CancelledError,
    )
    # The insert committed before the cancellation landed, so the row there is
    # this request's own, bound to the folder it attached.
    mocker.patch(
        "backend.api.features.chat.routes.get_chat_session_metadata",
        new_callable=AsyncMock,
        return_value=ChatSession.new(
            "user-1",
            dry_run=False,
            execution_target=chat_routes.LocalExecutionTargetMetadata(
                machine_id="machine-1",
                directory_ref="directory-1",
                allowed_root="/workspace",
                root_fingerprint="a" * 64,
                root_grant="grant-1",
            ),
        ),
    )
    detach = mocker.patch(
        "backend.api.features.chat.routes.detach_machine_session",
        new_callable=AsyncMock,
    )
    delete = mocker.patch(
        "backend.api.features.chat.routes.delete_chat_session",
        new_callable=AsyncMock,
        return_value=False,
    )

    with pytest.raises(asyncio.CancelledError):
        await chat_routes._create_local_chat_session(
            user_id="user-1",
            organization_id="org-1",
            team_id="team-1",
            dry_run=False,
            target=target,
        )

    detach.assert_awaited_once()
    delete.assert_awaited_once()


def test_create_session_rejects_nested_metadata(
    test_user_id: str,
) -> None:
    """Sending ``{"metadata": {"dry_run": true}}`` must return 422, not silently
    default to ``dry_run=False``. This guards against the common mistake of
    nesting dry_run inside metadata instead of providing it at the top level."""
    response = client.post(
        "/sessions",
        json={"metadata": {"dry_run": True}},
    )

    assert response.status_code == 422


def test_create_session_rejects_credential_on_platform_route() -> None:
    response = client.post(
        "/sessions",
        json={"llm_auth_provider": "platform", "llm_credential_id": "cred-1"},
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "codex_credential_not_allowed"


def test_create_session_requires_credential_for_codex_route() -> None:
    response = client.post(
        "/sessions",
        json={"llm_auth_provider": "codex"},
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "codex_credential_required"


def test_create_session_codex_route_rejects_unowned_credential(
    test_user_id: str,
) -> None:
    lookup = chat_transports.credentials_manager.store.get_creds_by_provider

    response = client.post(
        "/sessions",
        json={"llm_auth_provider": "codex", "llm_credential_id": "other-cred"},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "codex_credential_not_found"
    lookup.assert_any_await(test_user_id, "codex")


def test_create_session_codex_route_rejects_user_without_required_plan(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    gate = mocker.patch.object(
        chat_start,
        "enforce_codex_access_http",
        new=AsyncMock(
            side_effect=fastapi.HTTPException(
                status_code=402,
                detail="A Max plan or higher is required to use ChatGPT.",
            )
        ),
    )
    lookup = chat_transports.credentials_manager.store.get_creds_by_provider
    mock_create = mocker.patch.object(
        chat_start,
        "create_chat_session",
        new=AsyncMock(),
    )

    response = client.post(
        "/sessions",
        json={"llm_auth_provider": "codex", "llm_credential_id": "cred-1"},
    )

    assert response.status_code == 402
    assert response.json()["detail"] == (
        "A Max plan or higher is required to use ChatGPT."
    )
    gate.assert_awaited_once_with(test_user_id)
    lookup.assert_not_awaited()
    mock_create.assert_not_awaited()


def test_create_session_codex_route_persists_owned_credential(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mock_create = _mock_create_chat_session(mocker)
    mock_paywall = mocker.patch(
        "backend.api.features.chat.admission.enforce_entitlement",
        new_callable=AsyncMock,
        side_effect=fastapi.HTTPException(
            status_code=402,
            detail="subscription required",
        ),
    )
    credential = _codex_credentials("cred-1")
    chat_transports.credentials_manager.store.get_creds_by_provider.return_value = [
        credential
    ]

    response = client.post(
        "/sessions",
        json={"llm_auth_provider": "codex", "llm_credential_id": "cred-1"},
    )

    assert response.status_code == 200
    assert response.json()["metadata"]["llm_auth_provider"] == "codex"
    assert response.json()["metadata"]["llm_credential_id"] == "cred-1"
    assert mock_create.call_args.kwargs["llm_auth_provider"] == "codex"
    assert mock_create.call_args.kwargs["llm_credential_id"] == "cred-1"
    mock_paywall.assert_not_awaited()


def test_create_session_microsoft_route_persists_owned_credential(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mock_create = _mock_create_chat_session(mocker)
    mock_paywall = mocker.patch(
        "backend.api.features.chat.admission.enforce_entitlement",
        new_callable=AsyncMock,
    )
    codex_gate = mocker.patch.object(
        chat_start,
        "enforce_codex_access_http",
        new=AsyncMock(),
    )
    credential = _microsoft_365_copilot_credentials("cred-msft")
    lookup = chat_transports.credentials_manager.store.get_creds_by_provider
    lookup.side_effect = lambda _user_id, provider: (
        [credential] if provider == ProviderName.MICROSOFT_365_COPILOT else []
    )

    response = client.post(
        "/sessions",
        json={
            "llm_auth_provider": "microsoft_365_copilot",
            "llm_credential_id": "cred-msft",
        },
    )

    assert response.status_code == 200
    assert response.json()["metadata"]["llm_auth_provider"] == ("microsoft_365_copilot")
    assert response.json()["metadata"]["llm_credential_id"] == "cred-msft"
    assert mock_create.call_args.kwargs["llm_auth_provider"] == (
        "microsoft_365_copilot"
    )
    assert mock_create.call_args.kwargs["llm_credential_id"] == "cred-msft"
    mock_paywall.assert_not_awaited()
    codex_gate.assert_not_awaited()


def test_create_session_hosted_defaults_to_platform_with_codex_connected(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    credential = _codex_credentials()
    lookup = chat_transports.credentials_manager.store.get_creds_by_provider
    lookup.return_value = [credential]
    mock_create = _mock_create_chat_session(mocker)
    mock_paywall = mocker.patch(
        "backend.api.features.chat.admission.enforce_entitlement",
        new_callable=AsyncMock,
    )

    response = client.post("/sessions", json={})

    assert response.status_code == 200
    assert response.json()["metadata"]["llm_auth_provider"] == "platform"
    assert response.json()["metadata"]["llm_credential_id"] is None
    assert mock_create.call_args.kwargs["llm_auth_provider"] == "platform"
    assert mock_create.call_args.kwargs["llm_credential_id"] is None
    lookup.assert_any_await(test_user_id, "codex")
    mock_paywall.assert_awaited_once_with(
        test_user_id, "test-org", name_the_owner=True, on_screen="test-org"
    )


def test_create_session_self_hosted_defaults_to_codex_when_unconfigured(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    _set_self_hosted_chat_config(mocker, configured=False)
    credential = _codex_credentials()
    chat_transports.credentials_manager.store.get_creds_by_provider.return_value = [
        credential
    ]
    mock_create = _mock_create_chat_session(mocker)
    mock_paywall = mocker.patch(
        "backend.api.features.chat.admission.enforce_entitlement",
        new_callable=AsyncMock,
    )

    response = client.post("/sessions", json={})

    assert response.status_code == 200
    assert response.json()["metadata"]["llm_auth_provider"] == "codex"
    assert response.json()["metadata"]["llm_credential_id"] == "cred-codex"
    assert mock_create.call_args.kwargs["llm_auth_provider"] == "codex"
    assert mock_create.call_args.kwargs["llm_credential_id"] == "cred-codex"
    mock_paywall.assert_not_awaited()


def test_create_session_self_hosted_without_any_transport_returns_setup_error(
    mocker: pytest_mock.MockerFixture,
) -> None:
    _set_self_hosted_chat_config(mocker, configured=False)
    mock_create = _mock_create_chat_session(mocker)

    response = client.post("/sessions", json={})

    assert response.status_code == 503
    assert response.json()["detail"] == "chat_transport_not_configured"
    mock_create.assert_not_awaited()


def test_create_session_self_hosted_rejects_explicit_unconfigured_platform(
    mocker: pytest_mock.MockerFixture,
) -> None:
    _set_self_hosted_chat_config(mocker, configured=False)
    mock_create = _mock_create_chat_session(mocker)

    response = client.post(
        "/sessions",
        json={"llm_auth_provider": "platform"},
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "chat_transport_not_configured"
    mock_create.assert_not_awaited()


@pytest.mark.parametrize(
    ("provider_state", "provider_state_version"),
    [
        (None, 1),
        ("{}", 1),
        (VALID_CODEX_PROVIDER_STATE, 2),
    ],
)
def test_create_session_self_hosted_rejects_invalid_codex_as_unconfigured(
    mocker: pytest_mock.MockerFixture,
    provider_state: str | None,
    provider_state_version: int,
) -> None:
    _set_self_hosted_chat_config(mocker, configured=False)
    lookup = chat_transports.credentials_manager.store.get_creds_by_provider
    lookup.return_value = [
        _codex_credentials(
            provider_state=provider_state,
            provider_state_version=provider_state_version,
        )
    ]
    mock_create = _mock_create_chat_session(mocker)
    mock_paywall = mocker.patch(
        "backend.api.features.chat.admission.enforce_entitlement",
        new_callable=AsyncMock,
    )

    response = client.post("/sessions", json={})

    assert response.status_code == 503
    assert response.json()["detail"] == "chat_transport_not_configured"
    mock_create.assert_not_awaited()
    mock_paywall.assert_not_awaited()


def test_create_session_self_hosted_requires_selection_for_multiple_codex_routes(
    mocker: pytest_mock.MockerFixture,
) -> None:
    _set_self_hosted_chat_config(mocker, configured=False)
    lookup = chat_transports.credentials_manager.store.get_creds_by_provider
    lookup.return_value = [
        _codex_credentials("cred-one"),
        _codex_credentials("cred-two"),
    ]
    mock_create = _mock_create_chat_session(mocker)
    mock_paywall = mocker.patch(
        "backend.api.features.chat.admission.enforce_entitlement",
        new_callable=AsyncMock,
    )

    response = client.post("/sessions", json={})

    assert response.status_code == 409
    assert response.json()["detail"] == "chat_transport_selection_required"
    mock_create.assert_not_awaited()
    mock_paywall.assert_not_awaited()


def test_create_session_respects_explicit_platform_route(
    mocker: pytest_mock.MockerFixture,
) -> None:
    lookup = chat_transports.credentials_manager.store.get_creds_by_provider
    mock_create = _mock_create_chat_session(mocker)
    mocker.patch(
        "backend.api.features.chat.admission.enforce_entitlement",
        new_callable=AsyncMock,
    )

    response = client.post("/sessions", json={"llm_auth_provider": "platform"})

    assert response.status_code == 200
    assert response.json()["metadata"]["llm_auth_provider"] == "platform"
    assert mock_create.call_args.kwargs["llm_auth_provider"] == "platform"
    lookup.assert_any_await(TEST_USER_ID, "codex")
    lookup.assert_any_await(TEST_USER_ID, ProviderName.MICROSOFT_365_COPILOT)


def test_create_session_platform_route_still_enforces_paywall(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mock_create = _mock_create_chat_session(mocker)
    mock_paywall = mocker.patch(
        "backend.api.features.chat.admission.enforce_entitlement",
        new_callable=AsyncMock,
        side_effect=fastapi.HTTPException(
            status_code=402,
            detail="subscription required",
        ),
    )

    response = client.post("/sessions", json={"llm_auth_provider": "platform"})

    assert response.status_code == 402
    mock_paywall.assert_awaited_once()
    mock_create.assert_not_awaited()


# ─── Create session: expert_id ──────────────────────────────────────────


def _make_expert(expert_id: str = "expert-1", *, is_archived: bool = False):
    from backend.api.features.experts.models import PROTECTED_SOUL_RULES, Expert

    return Expert(
        id=expert_id,
        name="Maria",
        avatar_url=None,
        role="Marketing",
        tagline=None,
        bio=None,
        skills=[],
        identity="You are Maria, a marketing expert.",
        voice_preferences="Direct and concise.",
        boundaries="Ask before external actions.",
        protected_soul_rules=list(PROTECTED_SOUL_RULES),
        is_template=False,
        source_template_id="tpl-1",
        is_archived=is_archived,
        workflows=[],
    )


def _mock_get_expert(
    mocker: pytest_mock.MockerFixture, return_value, refusal: str | None = None
):
    """Mock experts_db.get_expert at the chat routes import site, and what a
    team's expert answers to an id it doesn't find, where the chat service
    asks."""
    from backend.api.features.experts.team_experts import TeamExpertChatRefused

    mocker.patch(
        "backend.copilot.chats.team_expert.team_experts.team_expert_for_chat",
        new_callable=AsyncMock,
        return_value=None,
        side_effect=TeamExpertChatRefused(refusal) if refusal else None,
    )
    return mocker.patch(
        "backend.api.features.chat.routes.experts_db.get_expert",
        new_callable=AsyncMock,
        return_value=return_value,
    )


def test_create_session_with_expert_id_persists_it(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    """A valid owned expert id is validated and threaded into the session."""
    mock_create = _mock_create_chat_session(mocker)
    mock_get = _mock_get_expert(mocker, _make_expert("expert-1"))

    response = client.post("/sessions", json={"expert_id": "expert-1"})

    assert response.status_code == 200
    assert response.json()["expert_id"] == "expert-1"
    mock_get.assert_called_once_with(test_user_id, "expert-1")
    mock_create.assert_called_once()
    assert mock_create.call_args.kwargs["expert_id"] == "expert-1"


def test_create_expert_kickoff_session_uses_atomic_get_or_create(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    from backend.copilot.model import ChatSession

    expert_id = "3f8b0f7e-9f30-4a3b-a6a1-000000000001"
    mock_get = _mock_get_expert(mocker, _make_expert(expert_id))
    mock_create = _mock_create_chat_session(mocker)
    existing = ChatSession.new(test_user_id, dry_run=False, expert_id=expert_id)
    mock_get_or_create = mocker.patch.object(
        chat_routes,
        "get_or_create_expert_kickoff_session",
        new=AsyncMock(return_value=existing),
    )

    response = client.post(
        "/sessions",
        json={"expert_id": expert_id, "expert_kickoff": True},
    )

    assert response.status_code == 200
    assert response.json()["id"] == existing.session_id
    mock_get.assert_awaited_once_with(test_user_id, expert_id)
    mock_get_or_create.assert_awaited_once()
    assert mock_get_or_create.await_args.args[:2] == (test_user_id, expert_id)
    mock_create.assert_not_awaited()


def test_create_expert_kickoff_session_requires_expert_id(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mock_create = _mock_create_chat_session(mocker)

    response = client.post("/sessions", json={"expert_kickoff": True})

    assert response.status_code == 422
    assert response.json()["detail"] == "expert_kickoff requires expert_id"
    mock_create.assert_not_awaited()


def test_create_session_with_other_users_expert_returns_404(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    """get_expert scopes by owner — another user's expert looks like None."""
    mock_create = _mock_create_chat_session(mocker)
    _mock_get_expert(mocker, None)

    response = client.post("/sessions", json={"expert_id": "expert-other"})

    assert response.status_code == 404
    mock_create.assert_not_called()


def test_create_session_with_a_teams_expert_says_why_it_cannot(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mock_create = _mock_create_chat_session(mocker)
    _mock_get_expert(mocker, None, refusal="Ada belongs to a team.")

    response = client.post("/sessions", json={"expert_id": "expert-1"})

    assert (response.status_code, response.json()["detail"]) == (
        409,
        "Ada belongs to a team.",
    )
    mock_create.assert_not_called()


def test_create_session_with_archived_expert_returns_404(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    """Archived experts are not chat targets."""
    mock_create = _mock_create_chat_session(mocker)
    _mock_get_expert(mocker, _make_expert("expert-1", is_archived=True))

    response = client.post("/sessions", json={"expert_id": "expert-1"})

    assert response.status_code == 404
    mock_create.assert_not_called()


def test_create_session_maps_raced_expert_validation_to_404(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """An expert archived after route validation still fails without a 500."""
    from backend.api.features.experts import experts_db

    mock_create = _mock_create_chat_session(mocker)
    mock_create.side_effect = experts_db.ExpertNotFoundError("expert-1")
    _mock_get_expert(mocker, _make_expert("expert-1"))

    response = client.post("/sessions", json={"expert_id": "expert-1"})

    assert response.status_code == 404
    assert response.json() == {"detail": "Expert not found"}


def test_create_session_looks_the_expert_up_alongside_the_connection(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """Neither lookup waits for the other: read one after another, the first
    would never finish."""
    mock_create = _mock_create_chat_session(mocker)
    mocker.patch(
        "backend.api.features.chat.admission.enforce_entitlement",
        new_callable=AsyncMock,
    )
    barrier: dict = {"started": 0, "event": None}

    async def both_started() -> None:
        if barrier["event"] is None:
            barrier["event"] = asyncio.Event()
        barrier["started"] += 1
        if barrier["started"] == 2:
            barrier["event"].set()
        await asyncio.wait_for(barrier["event"].wait(), timeout=5)

    async def expert(*_args):
        await both_started()
        return _make_expert("expert-1")

    async def route(*_args, **_kwargs):
        await both_started()
        return ChatRoute()

    mocker.patch(
        "backend.api.features.chat.routes.experts_db.get_expert", side_effect=expert
    )
    mocker.patch.object(chat_start, "resolve_chat_route", side_effect=route)

    response = client.post("/sessions", json={"expert_id": "expert-1"})

    assert response.status_code == 200
    assert mock_create.call_args.kwargs["expert_id"] == "expert-1"


@pytest.mark.parametrize(
    "expert", [None, _make_expert(is_archived=True)], ids=["missing", "archived"]
)
def test_create_session_reports_a_missing_or_archived_expert_before_a_bad_connection(
    mocker: pytest_mock.MockerFixture,
    expert,
) -> None:
    """Both lookups fail: the expert's 404 wins, as when it was looked up
    first."""
    mock_create = _mock_create_chat_session(mocker)
    _mock_get_expert(mocker, expert)
    mocker.patch.object(
        chat_start,
        "resolve_chat_route",
        side_effect=fastapi.HTTPException(
            status_code=422, detail="codex_credential_required"
        ),
    )

    response = client.post(
        "/sessions", json={"expert_id": "expert-1", "llm_auth_provider": "codex"}
    )

    assert response.status_code == 404
    assert response.json() == {"detail": "Expert not found"}
    mock_create.assert_not_called()


def test_create_session_reports_a_failed_expert_lookup_before_a_bad_connection(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """The expert lookup errors and the connection is bad: the lookup's error
    surfaces, as when it ran first, rather than reading as a missing expert."""
    mock_create = _mock_create_chat_session(mocker)
    mocker.patch(
        "backend.api.features.chat.routes.experts_db.get_expert",
        new_callable=AsyncMock,
        side_effect=RuntimeError("expert lookup failed"),
    )
    mocker.patch.object(
        chat_start,
        "resolve_chat_route",
        side_effect=fastapi.HTTPException(
            status_code=422, detail="codex_credential_required"
        ),
    )

    with pytest.raises(RuntimeError, match="expert lookup failed"):
        client.post(
            "/sessions", json={"expert_id": "expert-1", "llm_auth_provider": "codex"}
        )
    mock_create.assert_not_called()


@pytest.mark.asyncio
async def test_create_session_abandoned_mid_lookup_leaves_no_lookup_running(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """The client goes away while the expert and the connection are being
    looked up: every lookup stops with the request, the connection's three
    reads included, and nothing is created."""
    mock_create = _mock_create_chat_session(mocker)
    started: list[str] = []
    stopped: list[str] = []
    all_started = asyncio.Event()

    async def lookup(name: str) -> None:
        started.append(name)
        if len(started) == 4:
            all_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            stopped.append(name)
            raise

    async def expert(*_args) -> None:
        await lookup("expert")

    async def connections(_user_id: str, provider: str) -> None:
        await lookup("chatgpt" if provider == "codex" else "microsoft")

    async def saved_default(_user_id: str) -> None:
        await lookup("saved default")

    mocker.patch(
        "backend.api.features.chat.routes.experts_db.get_expert", side_effect=expert
    )
    chat_transports.credentials_manager.store.get_creds_by_provider.side_effect = (
        connections
    )
    chat_transports.user_db().get_user_default_chat_route.side_effect = saved_default

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as async_client:
        request = asyncio.create_task(
            async_client.post("/sessions", json={"expert_id": "expert-1"})
        )
        try:
            await asyncio.wait_for(all_started.wait(), timeout=5)
            request.cancel()
            with pytest.raises(asyncio.CancelledError):
                await request
        finally:
            request.cancel()
            await asyncio.gather(request, return_exceptions=True)

    assert sorted(started) == ["chatgpt", "expert", "microsoft", "saved default"]
    assert sorted(stopped) == sorted(started)
    mock_create.assert_not_called()


def test_create_session_maps_missing_personal_org_to_503(
    mocker: pytest_mock.MockerFixture,
) -> None:
    from backend.api.features.experts import experts_db

    mock_create = _mock_create_chat_session(mocker)
    mock_create.side_effect = experts_db.ExpertPrivateTenancyNotFoundError("expert-1")
    _mock_get_expert(mocker, _make_expert("expert-1"))

    response = client.post("/sessions", json={"expert_id": "expert-1"})

    assert response.status_code == 503
    assert response.json() == {
        "detail": "Your expert workspace is still being set up. Try again shortly."
    }


def test_create_session_rejects_builder_graph_id_with_expert_id(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """The builder branch ignores expert_id, so the combo is rejected upfront
    instead of silently dropping the expert scoping."""
    mock_create = _mock_create_chat_session(mocker)
    mock_get = _mock_get_expert(mocker, _make_expert("expert-1"))

    response = client.post(
        "/sessions",
        json={"builder_graph_id": "graph-1", "expert_id": "expert-1"},
    )

    assert response.status_code == 422
    mock_get.assert_not_called()
    mock_create.assert_not_called()


class TestStreamChatRequestLegacyMode:
    """Old clients may still send ``mode`` after the server stopped using it."""

    @pytest.mark.parametrize(
        "legacy_mode", ["fast", "extended_thinking", "turbo", None]
    )
    def test_legacy_mode_is_ignored(self, legacy_mode: str | None) -> None:
        from backend.api.features.chat.routes import StreamChatRequest

        req = StreamChatRequest(message="hi", mode=legacy_mode)  # type: ignore[call-arg]
        assert "mode" not in req.model_dump()


# ─── Pending message queue (when a turn is already in flight) ─────────


def _mock_stream_queue_internals(
    mocker: pytest_mock.MockerFixture,
    *,
    session_exists: bool = True,
    turn_in_flight: bool = True,
    call_count: int = 1,
    push_length: int | None = 1,
):
    """Mock dependencies for the pending-message queue path."""
    received = AsyncMock(return_value=False)
    for module in (chat_routes, chat_send):
        mocker.patch.object(module, "pending_message_was_received", received)
    mocker.patch.object(
        chat_admission, "chat_message_has_assistant_reply", AsyncMock(return_value=None)
    )
    if session_exists:
        mock_session = mocker.MagicMock()
        mock_session.metadata.team_expert = False
        mock_session.is_on_someone_elses_computer.return_value = False
        mock_session.id = "sess-1"
        mock_session.expert_id = None
        # A chat in the user's personal organization.
        mock_session.organization_id = None
        mock_session.archived_at = None
        mocker.patch(
            "backend.copilot.chats.sessions.get_owned_chat",
            new_callable=AsyncMock,
            return_value=mock_session,
        )
    else:
        mocker.patch(
            "backend.copilot.chats.sessions.get_owned_chat",
            side_effect=fastapi.HTTPException(
                status_code=404, detail="Session not found."
            ),
        )
    in_flight = AsyncMock(return_value=turn_in_flight)
    for module in (chat_routes, chat_send):
        mocker.patch.object(module, "is_turn_in_flight", in_flight)
    mocker.patch(
        "backend.copilot.chats.admission.get_global_rate_limits",
        new_callable=AsyncMock,
        return_value=(0, 0, None),
    )
    mocker.patch(
        "backend.copilot.chats.admission.check_rate_limit",
        new_callable=AsyncMock,
        return_value=None,
    )
    mocker.patch(
        "backend.copilot.pending_message_helpers.get_redis_async",
        new_callable=AsyncMock,
        return_value=mocker.MagicMock(),
    )
    mocker.patch(
        "backend.copilot.pending_message_helpers.incr_with_ttl",
        new_callable=AsyncMock,
        return_value=call_count,
    )
    mocker.patch(
        "backend.copilot.pending_message_helpers.push_pending_message_if_session_running",
        new_callable=AsyncMock,
        return_value=push_length,
    )
    mocker.patch(
        "backend.copilot.pending_message_helpers.get_active_session_meta",
        new_callable=AsyncMock,
        return_value=None,
    )
    return mock_session if session_exists else None


def test_queue_pending_message_returns_200_when_turn_in_flight(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """Happy path: POST /messages/pending to a live turn queues the message."""
    _mock_stream_queue_internals(mocker)

    response = client.post(
        "/sessions/sess-1/messages/pending",
        json={"message": "follow-up"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["buffer_length"] == 1
    assert "turn_in_flight" in data


def test_queue_pending_message_on_the_platform_route_needs_a_plan(
    mocker: pytest_mock.MockerFixture, paywalled_user
) -> None:
    session = _mock_stream_queue_internals(mocker)
    session.metadata.llm_auth_provider = "platform"
    push = mocker.patch(
        "backend.copilot.pending_message_helpers.push_pending_message_if_session_running",
        new_callable=AsyncMock,
        return_value=1,
    )

    with pytest.raises(UserPaywalledError):
        client.post("/sessions/sess-1/messages/pending", json={"message": "more"})
    push.assert_not_awaited()


def test_queue_pending_message_same_message_id_is_buffered_once(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """A retransmitted follow-up is queued once, and a copy that lands after
    the turn ended is answered as accepted rather than 409 (which would send
    the client to POST /stream with the message all over again)."""
    _mock_stream_queue_internals(mocker)
    claims = _mock_client_message_claims(mocker)
    push = _mock_pending_push(mocker, claims)
    body = {"message": "follow-up", "message_id": "client-click-id"}

    for _ in range(2):
        response = client.post("/sessions/sess-1/messages/pending", json=body)
        assert response.status_code == 200
        assert response.json()["turn_in_flight"] is True
    mocker.patch(
        "backend.api.features.chat.routes.is_turn_in_flight",
        new_callable=AsyncMock,
        return_value=False,
    )
    response = client.post("/sessions/sess-1/messages/pending", json=body)

    assert response.status_code == 200
    assert response.json()["turn_in_flight"] is True
    push.assert_awaited_once()


def test_queue_pending_message_copy_is_told_to_retry_while_the_first_is_unsettled(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    _mock_stream_queue_internals(mocker)
    claims = _mock_client_message_claims(mocker)
    mocker.patch.object(pending_messages_module, "_CLIENT_MESSAGE_WAIT_SECONDS", 0.05)
    _reserve_client_message(claims, test_user_id)
    push = mocker.patch(
        "backend.copilot.pending_message_helpers.push_pending_message_if_session_running",
        new_callable=AsyncMock,
        return_value=1,
    )

    response = client.post(
        "/sessions/sess-1/messages/pending",
        json={"message": "follow-up", "message_id": "client-click-id"},
    )

    assert response.status_code == 503
    push.assert_not_awaited()


def test_queue_pending_message_session_not_found_returns_404(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """If the session doesn't exist or belong to the user, returns 404."""
    _mock_stream_queue_internals(mocker, session_exists=False)

    response = client.post(
        "/sessions/bad-sess/messages/pending",
        json={"message": "hi"},
    )
    assert response.status_code == 404


def test_queue_pending_message_allows_an_active_expert_session(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    mock_session = _mock_stream_queue_internals(mocker)
    assert mock_session is not None
    mock_session.expert_id = "expert-active"
    mock_session.metadata.team_expert = False
    active_check = mocker.patch(
        "backend.api.features.chat.routes.experts_db.owns_active_expert",
        new_callable=AsyncMock,
        return_value=True,
    )

    response = client.post(
        "/sessions/sess-1/messages/pending",
        json={"message": "follow-up"},
    )

    assert response.status_code == 200
    assert response.json()["buffer_length"] == 1
    active_check.assert_awaited_once_with(test_user_id, "expert-active")


def test_queue_pending_message_rejects_an_archived_expert_session(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    mock_session = _mock_stream_queue_internals(mocker)
    assert mock_session is not None
    mock_session.expert_id = "expert-archived"
    mock_session.metadata.team_expert = False
    active_check = mocker.patch(
        "backend.api.features.chat.routes.experts_db.owns_active_expert",
        new_callable=AsyncMock,
        return_value=False,
    )

    response = client.post(
        "/sessions/sess-1/messages/pending",
        json={"message": "follow-up"},
    )

    assert response.status_code == 404
    active_check.assert_awaited_once_with(test_user_id, "expert-archived")


def test_queue_pending_message_skips_the_expert_gate_for_a_non_expert_session(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mock_session = _mock_stream_queue_internals(mocker)
    assert mock_session is not None
    mock_session.expert_id = None
    active_check = mocker.patch(
        "backend.api.features.chat.routes.experts_db.owns_active_expert",
        new_callable=AsyncMock,
        return_value=True,
    )

    response = client.post(
        "/sessions/sess-1/messages/pending",
        json={"message": "follow-up"},
    )

    assert response.status_code == 200
    active_check.assert_not_awaited()


def test_queue_pending_message_without_active_turn_returns_409(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """A pending-message push needs an active turn to consume it."""
    _mock_stream_queue_internals(mocker, turn_in_flight=False)

    response = client.post(
        "/sessions/sess-1/messages/pending",
        json={"message": "hi"},
    )

    assert response.status_code == 409


def test_queue_pending_message_returns_503_when_stream_registry_unavailable(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """Redis brown-out on the pre-flight ``is_turn_in_flight`` check must
    return 503 + Retry-After, not bubble as 500."""
    from backend.copilot.pending_message_helpers import StreamRegistryUnavailable

    _mock_stream_queue_internals(mocker)
    mocker.patch(
        "backend.api.features.chat.routes.is_turn_in_flight",
        side_effect=StreamRegistryUnavailable(),
    )

    response = client.post(
        "/sessions/sess-1/messages/pending",
        json={"message": "hi"},
    )

    assert response.status_code == 503
    assert response.headers.get("Retry-After") == "30"


def test_queue_pending_message_race_after_active_check_returns_409(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """If the active turn ends before the atomic push, the message is not queued."""
    _mock_stream_queue_internals(mocker, push_length=None)

    response = client.post(
        "/sessions/sess-1/messages/pending",
        json={"message": "hi"},
    )

    assert response.status_code == 409


def test_queue_pending_message_call_frequency_limit_returns_429(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """Per-user call-frequency cap rejects rapid-fire queued pushes."""
    from backend.copilot.pending_message_helpers import PENDING_CALL_LIMIT

    _mock_stream_queue_internals(mocker, call_count=PENDING_CALL_LIMIT + 1)

    response = client.post(
        "/sessions/sess-1/messages/pending",
        json={"message": "hi"},
    )
    assert response.status_code == 429
    assert "Too many queued message requests this minute" in response.json()["detail"]


def test_queue_pending_message_converts_context_dict_to_pending_context(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """StreamChatRequest.context is a raw dict; must be coerced to the
    typed PendingMessageContext before being pushed onto the buffer."""
    _mock_stream_queue_internals(mocker)
    queue_spy = mocker.patch(
        "backend.copilot.pending_message_helpers.queue_user_message",
        new_callable=AsyncMock,
    )
    from backend.copilot.pending_message_helpers import QueuePendingMessageResponse

    queue_spy.return_value = QueuePendingMessageResponse(
        buffer_length=1, max_buffer_length=10, turn_in_flight=True
    )

    response = client.post(
        "/sessions/sess-1/messages/pending",
        json={
            "message": "hi",
            "context": {"url": "https://example.test", "content": "body"},
        },
    )

    assert response.status_code == 200
    queue_spy.assert_awaited_once()
    kwargs = queue_spy.await_args.kwargs
    from backend.copilot.pending_messages import PendingMessageContext

    assert isinstance(kwargs["context"], PendingMessageContext)
    assert kwargs["context"].url == "https://example.test"
    assert kwargs["context"].content == "body"


def test_queue_pending_message_passes_none_context_when_omitted(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """When request.context is omitted, the queue call receives context=None."""
    _mock_stream_queue_internals(mocker)
    queue_spy = mocker.patch(
        "backend.copilot.pending_message_helpers.queue_user_message",
        new_callable=AsyncMock,
    )
    from backend.copilot.pending_message_helpers import QueuePendingMessageResponse

    queue_spy.return_value = QueuePendingMessageResponse(
        buffer_length=1, max_buffer_length=10, turn_in_flight=True
    )

    response = client.post(
        "/sessions/sess-1/messages/pending",
        json={"message": "hi"},
    )

    assert response.status_code == 200
    queue_spy.assert_awaited_once()
    assert queue_spy.await_args.kwargs["context"] is None


def test_stream_chat_queues_legacy_inflight_post_but_returns_sse(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """POST /stream must not return JSON to an AI SDK transport."""
    _mock_stream_queue_internals(mocker)

    response = client.post(
        "/sessions/sess-1/stream",
        json={"message": "follow-up", "is_user_message": True},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert '"type":"finish"' in response.text


# ─── get_pending_messages (GET /sessions/{session_id}/messages/pending) ─────


def test_get_pending_messages_returns_200_with_empty_buffer(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """Happy path: no pending messages returns 200 with empty list."""
    mocker.patch(
        "backend.api.features.chat.routes.get_owned_chat",
        new_callable=AsyncMock,
        return_value=mocker.MagicMock(archived_at=None),
    )
    mocker.patch(
        "backend.api.features.chat.routes.peek_pending_messages",
        new_callable=AsyncMock,
        return_value=[],
    )

    response = client.get("/sessions/sess-1/messages/pending")

    assert response.status_code == 200
    data = response.json()
    assert data["messages"] == []
    assert data["count"] == 0


def test_get_pending_messages_returns_queued_messages(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """Returns pending messages from buffer without consuming them."""
    mocker.patch(
        "backend.api.features.chat.routes.get_owned_chat",
        new_callable=AsyncMock,
        return_value=mocker.MagicMock(archived_at=None),
    )
    mocker.patch(
        "backend.api.features.chat.routes.peek_pending_messages",
        new_callable=AsyncMock,
        return_value=[
            MagicMock(content="first message"),
            MagicMock(content="second message"),
        ],
    )

    response = client.get("/sessions/sess-1/messages/pending")

    assert response.status_code == 200
    data = response.json()
    assert data["count"] == 2
    assert data["messages"] == ["first message", "second message"]


def test_get_pending_messages_session_not_found_returns_404(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """If session does not exist or belongs to another user, returns 404."""
    mocker.patch(
        "backend.api.features.chat.routes.get_owned_chat",
        side_effect=fastapi.HTTPException(status_code=404, detail="Session not found."),
    )

    response = client.get("/sessions/bad-sess/messages/pending")

    assert response.status_code == 404


class TestStripInjectedContext:
    """Unit tests for `_strip_injected_context` — the GET-side helper that
    hides the server-injected `<user_context>` block from API responses.

    The strip is intentionally exact-match: it only removes the prefix the
    inject helper writes (`<user_context>...</user_context>\\n\\n` at the very
    start of the message). Any drift between writer and reader leaves the raw
    block visible in the chat history, which is the failure mode this suite
    documents.
    """

    @staticmethod
    def _msg(role: str, content):
        return {"role": role, "content": content}

    @pytest.mark.parametrize("role", ["user", "assistant"])
    def test_hides_whose_turn_it_was(self, role: str) -> None:
        """Only the server reads the trees. The saved message keeps them."""
        metadata = {
            "held_call": {"outcome": "approved"},
            HELD_IN_TREES_KEY: ["task-tree"],
            TREE_KEY: "task-tree",
            ENVELOPE_KEY: {"tree_id": "task-tree", "tools": ["web_fetch"]},
        }
        message = {**self._msg(role, "Done"), "metadata": metadata}

        result = _strip_injected_context(message)

        assert result["metadata"] == {"held_call": {"outcome": "approved"}}
        assert message["metadata"] is metadata and len(metadata) == 4

    def test_strips_well_formed_prefix(self) -> None:

        original = "<user_context>\nbiz ctx\n</user_context>\n\nhello world"
        result = _strip_injected_context(self._msg("user", original))
        assert result["content"] == "hello world"

    def test_passes_through_message_without_prefix(self) -> None:

        result = _strip_injected_context(self._msg("user", "just a question"))
        assert result["content"] == "just a question"

    def test_only_strips_when_prefix_is_at_start(self) -> None:
        """An embedded `<user_context>` block later in the message must NOT
        be stripped — only the leading prefix is server-injected."""

        content = (
            "I copied this from somewhere: <user_context>\nfoo\n</user_context>\n\n"
        )
        result = _strip_injected_context(self._msg("user", content))
        assert result["content"] == content

    def test_does_not_strip_with_only_single_newline_separator(self) -> None:
        """The strip regex requires `\\n\\n` after the closing tag — a single
        newline indicates a different format and must not be touched."""

        content = "<user_context>\nfoo\n</user_context>\nhello"
        result = _strip_injected_context(self._msg("user", content))
        assert result["content"] == content

    def test_assistant_messages_pass_through(self) -> None:

        original = "<user_context>\nfoo\n</user_context>\n\nhi"
        result = _strip_injected_context(self._msg("assistant", original))
        assert result["content"] == original

    def test_non_string_content_passes_through(self) -> None:
        """Multimodal / structured content (e.g. list of blocks) is not a
        string and must not be touched by the strip helper."""

        blocks = [{"type": "text", "text": "hello"}]
        result = _strip_injected_context(self._msg("user", blocks))
        assert result["content"] is blocks

    def test_strip_with_multiline_understanding(self) -> None:
        """The understanding payload spans multiple lines (markdown headings,
        bullet points). `re.DOTALL` must allow the regex to span them."""

        original = (
            "<user_context>\n"
            "# User Business Context\n\n"
            "## User\nName: Alice\n\n"
            "## Business\nCompany: Acme\n"
            "</user_context>\n\nactual question"
        )
        result = _strip_injected_context(self._msg("user", original))
        assert result["content"] == "actual question"

    def test_strip_when_message_is_only_the_prefix(self) -> None:
        """An empty user message gets injected with just the prefix; the
        strip should yield an empty string."""

        original = "<user_context>\nctx\n</user_context>\n\n"
        result = _strip_injected_context(self._msg("user", original))
        assert result["content"] == ""

    def test_does_not_mutate_original_dict(self) -> None:
        """The helper must return a copy — the original dict stays intact."""
        original_content = "<user_context>\nctx\n</user_context>\n\nhello"
        msg = self._msg("user", original_content)
        result = _strip_injected_context(msg)
        assert result["content"] == "hello"
        assert msg["content"] == original_content
        assert result is not msg

    def test_no_role_field_does_not_crash(self) -> None:

        msg = {"content": "hello"}
        result = _strip_injected_context(msg)
        # Without a role, the helper short-circuits without touching content.
        assert result["content"] == "hello"


# ─── message max_length validation ───────────────────────────────────


def test_stream_chat_rejects_too_long_message():
    """A message exceeding max_length=64_000 must be rejected (422)."""
    response = client.post(
        "/sessions/sess-1/stream",
        json={
            "message": "x" * 64_001,
        },
    )
    assert response.status_code == 422


def test_stream_chat_accepts_exactly_max_length_message(
    mocker: pytest_mock.MockFixture,
):
    """A message exactly at max_length=64_000 must be accepted."""
    _mock_stream_internals(mocker)

    response = client.post(
        "/sessions/sess-1/stream",
        json={
            "message": "x" * 64_000,
        },
    )
    assert response.status_code == 200


# ─── list_sessions ────────────────────────────────────────────────────


def _make_session_info(
    session_id: str = "sess-1",
    title: str | None = "Test",
    source_platform: str | None = None,
    is_pinned: bool = False,
    expert_id: str | None = None,
    organization_id: str | None = "test-org",
    team_id: str | None = "test-team",
):
    """Build a minimal ChatSessionInfo-like mock, by default in the org and
    team of the request context ``mock_jwt_user`` gives every test."""
    from backend.copilot.model import ChatSessionInfo

    return ChatSessionInfo(
        session_id=session_id,
        user_id=TEST_USER_ID,
        title=title,
        usage=[],
        started_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
        metadata=ChatSessionMetadata(source_platform=source_platform),
        is_pinned=is_pinned,
        expert_id=expert_id,
        organization_id=organization_id,
        team_id=team_id,
    )


def test_list_sessions_returns_sessions(mocker: pytest_mock.MockerFixture) -> None:
    """GET /sessions returns list of sessions with is_processing=False when Redis OK."""
    session = _make_session_info("sess-abc")
    mocker.patch(
        "backend.api.features.chat.routes.get_user_sessions",
        new_callable=AsyncMock,
        return_value=([session], 1),
    )
    # Redis pipeline returns "done" (not "running") for this session
    mock_redis = MagicMock()
    mock_pipe = MagicMock()
    mock_pipe.hget = MagicMock(return_value=None)
    mock_pipe.execute = AsyncMock(return_value=["done"])
    mock_redis.pipeline = MagicMock(return_value=mock_pipe)
    mocker.patch(
        "backend.api.features.chat.routes.get_redis_async",
        new_callable=AsyncMock,
        return_value=mock_redis,
    )

    response = client.get("/sessions")

    assert response.status_code == 200
    data = response.json()
    assert data["total"] == 1
    assert len(data["sessions"]) == 1
    assert data["sessions"][0]["id"] == "sess-abc"
    assert data["sessions"][0]["is_processing"] is False


def test_list_sessions_returns_source_platform(
    mocker: pytest_mock.MockerFixture,
) -> None:
    session = _make_session_info("sess-discord", source_platform="discord")
    mocker.patch(
        "backend.api.features.chat.routes.get_user_sessions",
        new_callable=AsyncMock,
        return_value=([session], 1),
    )
    mock_redis = MagicMock()
    mock_pipe = MagicMock()
    mock_pipe.hget = MagicMock(return_value=None)
    mock_pipe.execute = AsyncMock(return_value=["done"])
    mock_redis.pipeline = MagicMock(return_value=mock_pipe)
    mocker.patch(
        "backend.api.features.chat.routes.get_redis_async",
        new_callable=AsyncMock,
        return_value=mock_redis,
    )

    response = client.get("/sessions")

    assert response.status_code == 200
    assert response.json()["sessions"][0]["source_platform"] == "discord"


def test_list_sessions_includes_team_tenancy(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """Session rows surface team_id/organization_id for list badges (SECRT-2488)."""
    session = _make_session_info("sess-team", organization_id="org-1", team_id="team-7")
    mocker.patch(
        "backend.api.features.chat.routes.get_user_sessions",
        new_callable=AsyncMock,
        return_value=([session], 1),
    )
    mock_redis = MagicMock()
    mock_pipe = MagicMock()
    mock_pipe.hget = MagicMock(return_value=None)
    mock_pipe.execute = AsyncMock(return_value=["done"])
    mock_redis.pipeline = MagicMock(return_value=mock_pipe)
    mocker.patch(
        "backend.api.features.chat.routes.get_redis_async",
        new_callable=AsyncMock,
        return_value=mock_redis,
    )

    response = client.get("/sessions")

    assert response.status_code == 200
    row = response.json()["sessions"][0]
    assert row["team_id"] == "team-7"
    assert row["organization_id"] == "org-1"


def test_list_sessions_returns_is_pinned(
    mocker: pytest_mock.MockerFixture,
) -> None:
    session = _make_session_info("sess-pinned", is_pinned=True)
    mocker.patch(
        "backend.api.features.chat.routes.get_user_sessions",
        new_callable=AsyncMock,
        return_value=([session], 1),
    )
    mock_redis = MagicMock()
    mock_pipe = MagicMock()
    mock_pipe.hget = MagicMock(return_value=None)
    mock_pipe.execute = AsyncMock(return_value=["done"])
    mock_redis.pipeline = MagicMock(return_value=mock_pipe)
    mocker.patch(
        "backend.api.features.chat.routes.get_redis_async",
        new_callable=AsyncMock,
        return_value=mock_redis,
    )

    response = client.get("/sessions")

    assert response.status_code == 200
    assert response.json()["sessions"][0]["is_pinned"] is True


def test_list_sessions_filters_by_expert_id(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """GET /sessions?expert_id=... passes the filter through and echoes it."""
    session = _make_session_info("sess-expert", expert_id="expert-1")
    mock_get = mocker.patch(
        "backend.api.features.chat.routes.get_user_sessions",
        new_callable=AsyncMock,
        return_value=([session], 1),
    )
    mock_redis = MagicMock()
    mock_pipe = MagicMock()
    mock_pipe.hget = MagicMock(return_value=None)
    mock_pipe.execute = AsyncMock(return_value=["done"])
    mock_redis.pipeline = MagicMock(return_value=mock_pipe)
    mocker.patch(
        "backend.api.features.chat.routes.get_redis_async",
        new_callable=AsyncMock,
        return_value=mock_redis,
    )

    response = client.get("/sessions?expert_id=expert-1")

    assert response.status_code == 200
    data = response.json()
    assert data["sessions"][0]["expert_id"] == "expert-1"
    assert mock_get.call_args.kwargs["expert_id"] == "expert-1"


def test_list_sessions_rejects_empty_expert_id(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """GET /sessions?expert_id= must 422 at validation instead of reaching
    the db layer, whose ValueError on "" would surface as a 4xx/5xx."""
    mock_get = mocker.patch(
        "backend.api.features.chat.routes.get_user_sessions",
        new_callable=AsyncMock,
    )

    response = client.get("/sessions?expert_id=")

    assert response.status_code == 422
    mock_get.assert_not_awaited()


def test_list_sessions_can_request_strict_recency(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mock_get = mocker.patch(
        "backend.api.features.chat.routes.get_user_sessions",
        new_callable=AsyncMock,
        return_value=([], 0),
    )

    response = client.get("/sessions?pinned_first=false")

    assert response.status_code == 200
    assert mock_get.await_args.kwargs["pinned_first"] is False


def test_list_sessions_marks_running_as_processing(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """Sessions with Redis status='running' should have is_processing=True."""
    session = _make_session_info("sess-xyz")
    mocker.patch(
        "backend.api.features.chat.routes.get_user_sessions",
        new_callable=AsyncMock,
        return_value=([session], 1),
    )
    mock_redis = MagicMock()
    mock_pipe = MagicMock()
    mock_pipe.hget = MagicMock(return_value=None)
    mock_pipe.execute = AsyncMock(return_value=["running"])
    mock_redis.pipeline = MagicMock(return_value=mock_pipe)
    mocker.patch(
        "backend.api.features.chat.routes.get_redis_async",
        new_callable=AsyncMock,
        return_value=mock_redis,
    )

    response = client.get("/sessions")

    assert response.status_code == 200
    assert response.json()["sessions"][0]["is_processing"] is True


def test_list_sessions_redis_failure_defaults_to_not_processing(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """Redis failures must be swallowed and sessions default to is_processing=False."""
    session = _make_session_info("sess-fallback")
    mocker.patch(
        "backend.api.features.chat.routes.get_user_sessions",
        new_callable=AsyncMock,
        return_value=([session], 1),
    )
    mocker.patch(
        "backend.api.features.chat.routes.get_redis_async",
        side_effect=Exception("Redis down"),
    )

    response = client.get("/sessions")

    assert response.status_code == 200
    assert response.json()["sessions"][0]["is_processing"] is False


def test_list_sessions_empty(mocker: pytest_mock.MockerFixture) -> None:
    """GET /sessions with no sessions returns empty list without hitting Redis."""
    mocker.patch(
        "backend.api.features.chat.routes.get_user_sessions",
        new_callable=AsyncMock,
        return_value=([], 0),
    )

    response = client.get("/sessions")

    assert response.status_code == 200
    data = response.json()
    assert data["total"] == 0
    assert data["sessions"] == []


def test_list_sessions_passes_the_otto_scope_and_pinned_filter(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """Paging through Otto's group asks for his own chats, unpinned when the
    sidebar lists pinned chats on their own."""
    mock_get = mocker.patch(
        "backend.api.features.chat.routes.get_user_sessions",
        new_callable=AsyncMock,
        return_value=([], 0),
    )

    response = client.get("/sessions?autopilot_only=true&pinned=false")

    assert response.status_code == 200
    assert mock_get.await_args.kwargs["autopilot_only"] is True
    assert mock_get.await_args.kwargs["pinned"] is False


def test_list_sessions_rejects_an_expert_and_the_otto_scope_together(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mock_get = mocker.patch(
        "backend.api.features.chat.routes.get_user_sessions",
        new_callable=AsyncMock,
    )

    response = client.get("/sessions?expert_id=expert-1&autopilot_only=true")

    assert response.status_code == 400
    mock_get.assert_not_awaited()


def test_list_session_groups_returns_each_group_with_its_real_total(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """Each group carries the count of all its chats next to the few listed,
    and the running chat is marked wherever it is listed."""
    maria = _make_session_info("sess-maria", expert_id="expert-maria")
    otto = _make_session_info("sess-otto")
    pinned = _make_session_info("sess-pinned", is_pinned=True)
    mock_groups = mocker.patch(
        "backend.api.features.chat.routes.get_user_session_groups",
        new_callable=AsyncMock,
        return_value=(
            [
                ChatSessionGroup(expert_id="expert-maria", total=17, sessions=[maria]),
                ChatSessionGroup(expert_id=None, total=29, sessions=[otto]),
            ],
            [pinned],
        ),
    )
    mock_redis = MagicMock()
    mock_pipe = MagicMock()
    mock_pipe.hget = MagicMock(return_value=None)
    # Read in the order the route asks: pinned first, then each group's chats.
    mock_pipe.execute = AsyncMock(return_value=["done", "running", None])
    mock_redis.pipeline = MagicMock(return_value=mock_pipe)
    mocker.patch(
        "backend.api.features.chat.routes.get_redis_async",
        new_callable=AsyncMock,
        return_value=mock_redis,
    )

    response = client.get(
        "/session-groups?min_per_group=5&limit=40&pinned_separately=true"
    )

    assert response.status_code == 200
    data = response.json()
    assert [(g["expert_id"], g["total"]) for g in data["groups"]] == [
        ("expert-maria", 17),
        (None, 29),
    ]
    assert [
        (s["id"], s["is_processing"]) for g in data["groups"] for s in g["sessions"]
    ] == [("sess-maria", True), ("sess-otto", False)]
    assert [(s["id"], s["is_pinned"]) for s in data["pinned"]] == [
        ("sess-pinned", True)
    ]
    assert mock_groups.await_args.args[1:] == (5, 40)
    assert mock_groups.await_args.kwargs["pinned_separately"] is True


def test_list_session_groups_with_no_chats_skips_redis(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocker.patch(
        "backend.api.features.chat.routes.get_user_session_groups",
        new_callable=AsyncMock,
        return_value=([], []),
    )
    mock_redis = mocker.patch(
        "backend.api.features.chat.routes.get_redis_async",
        new_callable=AsyncMock,
    )

    response = client.get("/session-groups")

    assert response.status_code == 200
    assert response.json() == {"groups": [], "pinned": []}
    mock_redis.assert_not_awaited()


@pytest.mark.parametrize(
    "query", ["min_per_group=0", "min_per_group=21", "limit=0", "limit=101"]
)
def test_list_session_groups_rejects_sizes_out_of_range(
    mocker: pytest_mock.MockerFixture, query: str
) -> None:
    mock_groups = mocker.patch(
        "backend.api.features.chat.routes.get_user_session_groups",
        new_callable=AsyncMock,
    )

    response = client.get(f"/session-groups?{query}")

    assert response.status_code == 422
    mock_groups.assert_not_awaited()


# ─── delete_session ───────────────────────────────────────────────────


def test_delete_session_success(mocker: pytest_mock.MockerFixture) -> None:
    """DELETE /sessions/{id} returns 204 when deleted successfully."""
    mocker.patch(
        "backend.api.features.chat.routes.get_chat_session_metadata",
        new_callable=AsyncMock,
        return_value=_make_session_info("sess-1"),
    )
    mocker.patch(
        "backend.api.features.chat.routes.delete_chat_session",
        new_callable=AsyncMock,
        return_value=True,
    )
    # Patch use_e2b_sandbox env-var to disable E2B so the route skips sandbox cleanup.
    # Patching the Pydantic property directly doesn't work (Pydantic v2 intercepts
    # attribute setting on BaseSettings instances and raises AttributeError).
    mocker.patch.dict("os.environ", {"CHAT_USE_E2B_SANDBOX": "false"})

    response = client.delete("/sessions/sess-1")

    assert response.status_code == 204


def test_delete_session_not_found(mocker: pytest_mock.MockerFixture) -> None:
    """DELETE /sessions/{id} returns 404 when session not found or not owned."""
    mocker.patch(
        "backend.api.features.chat.routes.get_chat_session_metadata",
        new_callable=AsyncMock,
        return_value=None,
    )
    mocker.patch(
        "backend.api.features.chat.routes.delete_chat_session",
        new_callable=AsyncMock,
        return_value=False,
    )

    spawn = mocker.patch.object(chat_routes, "spawn_background_task")

    response = client.delete("/sessions/sess-missing")

    assert response.status_code == 404
    spawn.assert_not_called()


def test_delete_session_without_e2b_spawns_no_cleanup(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """With E2B inactive the delete starts no sandbox-kill task."""
    mocker.patch(
        "backend.api.features.chat.routes.get_chat_session_metadata",
        new_callable=AsyncMock,
        return_value=_make_session_info("sess-1"),
    )
    mocker.patch(
        "backend.api.features.chat.routes.delete_chat_session",
        new_callable=AsyncMock,
        return_value=True,
    )
    mocker.patch.object(
        chat_routes,
        "ChatConfig",
        return_value=SimpleNamespace(e2b_active=False, e2b_api_key=None),
    )
    kill = mocker.patch.object(chat_routes, "kill_sandbox", new_callable=AsyncMock)
    spawn = mocker.patch.object(chat_routes, "spawn_background_task")

    response = client.delete("/sessions/sess-1")

    assert response.status_code == 204
    kill.assert_not_called()
    spawn.assert_not_called()


def test_delete_session_kills_sandbox_in_background(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """The E2B sandbox kill is handed to a background task, not awaited inline."""
    mocker.patch(
        "backend.api.features.chat.routes.get_chat_session_metadata",
        new_callable=AsyncMock,
        return_value=_make_session_info("sess-1"),
    )
    mocker.patch(
        "backend.api.features.chat.routes.delete_chat_session",
        new_callable=AsyncMock,
        return_value=True,
    )
    mocker.patch.object(
        chat_routes,
        "ChatConfig",
        return_value=SimpleNamespace(e2b_active=True, e2b_api_key="test-e2b-key"),
    )
    mocker.patch.object(
        chat_routes, "cached_chat_sandbox_id", AsyncMock(return_value="sb-1")
    )
    # Forgotten before the response; only the kill waits.
    forget = mocker.patch.object(chat_routes, "forget_chat_sandbox", AsyncMock())
    kill = mocker.patch.object(chat_routes, "kill_sandbox", new_callable=AsyncMock)
    spawn = mocker.patch.object(chat_routes, "spawn_background_task")

    response = client.delete("/sessions/sess-1")

    assert response.status_code == 204
    forget.assert_awaited_once_with("sess-1", "sb-1")
    kill.assert_called_once_with(
        chat_routes.SandboxOwner(kind="session", id="sess-1"),
        "test-e2b-key",
        user_id=TEST_USER_ID,
        sandbox_id="sb-1",
    )
    kill.assert_not_awaited()
    spawn.assert_called_once()
    assert spawn.call_args.kwargs["name"] == "e2b-session-kill-sess-1"
    spawn.call_args.args[0].close()


# ─── cancel_session_task ──────────────────────────────────────────────


@pytest.mark.parametrize("deleted", [True, False])
def test_delete_local_session_only_cleans_up_after_deletion(
    mocker: pytest_mock.MockerFixture, deleted: bool
) -> None:
    session = _make_session_info()
    session.metadata.execution_target = chat_routes.LocalExecutionTargetMetadata(
        machine_id="machine-1",
        directory_ref="directory-1",
        allowed_root="/workspace",
        root_fingerprint="a" * 64,
        root_grant="grant-1",
    )
    mocker.patch.object(
        chat_routes, "get_chat_session_metadata", AsyncMock(return_value=session)
    )
    delete = mocker.patch.object(
        chat_routes, "delete_chat_session", AsyncMock(return_value=deleted)
    )

    machine = SimpleNamespace(connection_id="connection-1")

    async def presence_after_delete(*args, **kwargs):
        delete.assert_awaited_once()
        return machine

    presence = mocker.patch.object(
        chat_routes,
        "get_machine_presence",
        AsyncMock(side_effect=presence_after_delete),
    )
    detach = mocker.patch.object(chat_routes, "detach_machine_session", AsyncMock())
    manager = MagicMock()
    manager.close_existing_session = AsyncMock()
    mocker.patch.object(chat_routes, "get_shim_manager", return_value=manager)
    mocker.patch.object(chat_routes, "kill_sandbox", AsyncMock())
    mocker.patch.dict("os.environ", {"CHAT_USE_E2B_SANDBOX": "false"})

    response = client.delete("/sessions/sess-1")

    assert response.status_code == (204 if deleted else 404)
    manager.get_or_create_shim_for_session.assert_not_called()
    if deleted:
        detach.assert_awaited_once_with(machine, "sess-1")
        manager.close_existing_session.assert_awaited_once_with("sess-1")
    else:
        presence.assert_not_awaited()
        detach.assert_not_awaited()
        manager.close_existing_session.assert_not_awaited()


def test_delete_session_detaches_and_closes_every_folder(
    mocker: pytest_mock.MockerFixture,
) -> None:
    session = _make_session_info()
    session.metadata.execution_target = chat_routes.LocalExecutionTargetMetadata(
        machine_id="machine-1",
        directory_ref="directory-1",
        allowed_root="/workspace",
        root_fingerprint="a" * 64,
        root_grant="grant-1",
    )
    session.metadata.local_folders = [
        chat_routes.LocalFolderGrant(
            folder_id=folder_id,
            directory_ref=f"directory-{folder_id}",
            allowed_root=f"/other-{folder_id}",
            root_fingerprint="b" * 64,
            root_grant=f"grant-{folder_id}",
        )
        for folder_id in ("f1", "f2")
    ]
    mocker.patch.object(
        chat_routes, "get_chat_session_metadata", AsyncMock(return_value=session)
    )
    mocker.patch.object(
        chat_routes, "delete_chat_session", AsyncMock(return_value=True)
    )
    machine = SimpleNamespace(connection_id="connection-1")
    mocker.patch.object(
        chat_routes, "get_machine_presence", AsyncMock(return_value=machine)
    )
    detach = mocker.patch.object(chat_routes, "detach_machine_session", AsyncMock())
    manager = MagicMock()
    manager.close_existing_session = AsyncMock()
    mocker.patch.object(chat_routes, "get_shim_manager", return_value=manager)
    mocker.patch.dict("os.environ", {"CHAT_USE_E2B_SANDBOX": "false"})

    response = client.delete("/sessions/sess-1")

    assert response.status_code == 204
    expected = ["sess-1", "sess-1-f1", "sess-1-f2"]
    assert [call.args[1] for call in detach.await_args_list] == expected
    assert [
        call.args[0] for call in manager.close_existing_session.await_args_list
    ] == (expected)


def _mock_validate_session(
    mocker: pytest_mock.MockerFixture, *, session_id: str = "sess-1"
):
    """Mock get_owned_chat to return a dummy session."""
    from backend.copilot.model import ChatSession

    dummy = ChatSession.new(TEST_USER_ID, dry_run=False)
    mocker.patch(
        "backend.api.features.chat.routes.get_owned_chat",
        new_callable=AsyncMock,
        return_value=dummy,
    )
    mocker.patch(
        "backend.api.features.chat.routes.clear_pending_messages_unsafe",
        new_callable=AsyncMock,
    )


def test_cancel_session_no_active_task(mocker: pytest_mock.MockerFixture) -> None:
    """Cancel returns ``reason="no_active_session"`` when no Redis
    stream exists AND the orphan-reset age gate isn't satisfied (e.g.
    DB ``chatStatus='idle'`` or a fresh admit racing this read).  The
    separate test below covers the orphan-release branch."""
    _mock_validate_session(mocker)
    mocker.patch(
        "backend.copilot.turn_queue.cancel_queued_turn",
        new=AsyncMock(return_value=False),
    )
    mock_registry = MagicMock()
    mock_registry.get_active_session = AsyncMock(return_value=(None, None))
    mocker.patch("backend.api.features.chat.routes.stream_registry", mock_registry)
    # No orphan release: metadata returns idle, so the age gate yields False.
    from backend.copilot.model import ChatSessionInfo

    now = datetime.now(UTC)
    metadata = mocker.patch(
        "backend.api.features.chat.routes.get_chat_session_metadata",
        new=AsyncMock(
            return_value=ChatSessionInfo(
                session_id="sess-1",
                user_id=TEST_USER_ID,
                usage=[],
                started_at=now,
                updated_at=now,
                metadata=ChatSessionMetadata(),
                chat_status="idle",
            )
        ),
    )
    # Its ownership check reads the chat through the chat service.
    mocker.patch(
        "backend.copilot.chats.sessions.get_chat_session_metadata", new=metadata
    )

    response = client.post("/sessions/sess-1/cancel")

    assert response.status_code == 200
    data = response.json()
    assert data["cancelled"] is True
    assert data["reason"] == "no_active_session"


def test_cancel_session_releases_orphan_running(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """When the DB has been stuck at ``chatStatus='running'`` past the
    age threshold and Redis has no live stream, cancel force-releases
    the slot and returns ``reason='orphan_released'``."""
    _mock_validate_session(mocker)
    mocker.patch(
        "backend.copilot.turn_queue.cancel_queued_turn",
        new=AsyncMock(return_value=False),
    )
    mock_registry = MagicMock()
    mock_registry.get_active_session = AsyncMock(return_value=(None, None))
    mocker.patch("backend.api.features.chat.routes.stream_registry", mock_registry)
    from backend.copilot.model import ChatSessionInfo

    # Session has been running for ~1 hour — past the 30s threshold.
    stale = datetime.now(UTC) - timedelta(hours=1)
    metadata = mocker.patch(
        "backend.api.features.chat.routes.get_chat_session_metadata",
        new=AsyncMock(
            return_value=ChatSessionInfo(
                session_id="sess-1",
                user_id=TEST_USER_ID,
                usage=[],
                started_at=stale,
                updated_at=stale,
                metadata=ChatSessionMetadata(),
                chat_status="running",
                organization_id="test-org",
                team_id="test-team",
            )
        ),
    )
    # Its ownership check reads the chat through the chat service.
    mocker.patch(
        "backend.copilot.chats.sessions.get_chat_session_metadata", new=metadata
    )
    mock_release = AsyncMock(return_value=True)
    mocker.patch(
        "backend.api.features.chat.routes.cancel_orphaned_background_subtasks",
        new=mock_release,
    )

    response = client.post("/sessions/sess-1/cancel")

    assert response.status_code == 200
    data = response.json()
    assert data["cancelled"] is True
    assert data["reason"] == "orphan_released"
    mock_release.assert_awaited_once_with(TEST_USER_ID, "sess-1", stale)


def test_cancel_session_skips_orphan_release_within_race_window(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """A session whose DB ``chatStatus='running'`` flip happened
    sub-second ago is almost certainly a fresh admit racing
    ``dispatch_turn.create_session`` — NOT an orphan.  The age gate
    must skip the release so we don't stomp the in-flight dispatch."""
    _mock_validate_session(mocker)
    mocker.patch(
        "backend.copilot.turn_queue.cancel_queued_turn",
        new=AsyncMock(return_value=False),
    )
    mock_registry = MagicMock()
    mock_registry.get_active_session = AsyncMock(return_value=(None, None))
    mocker.patch("backend.api.features.chat.routes.stream_registry", mock_registry)
    from backend.copilot.model import ChatSessionInfo

    fresh = datetime.now(UTC) - timedelta(seconds=1)
    metadata = mocker.patch(
        "backend.api.features.chat.routes.get_chat_session_metadata",
        new=AsyncMock(
            return_value=ChatSessionInfo(
                session_id="sess-1",
                user_id=TEST_USER_ID,
                usage=[],
                started_at=fresh,
                updated_at=fresh,
                metadata=ChatSessionMetadata(),
                chat_status="running",
            )
        ),
    )
    # Its ownership check reads the chat through the chat service.
    mocker.patch(
        "backend.copilot.chats.sessions.get_chat_session_metadata", new=metadata
    )
    mock_release = AsyncMock()
    mocker.patch(
        "backend.api.features.chat.routes.active_turns.release_turn_slot",
        new=mock_release,
    )

    response = client.post("/sessions/sess-1/cancel")

    assert response.status_code == 200
    data = response.json()
    assert data["reason"] == "no_active_session"
    mock_release.assert_not_awaited()


def test_cancel_session_dequeues_when_queued(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """A queued session is cancelled by flipping chatStatus → idle (no
    executor cancel event needed).  ``reason='dequeued'`` distinguishes
    this branch from the running-stream cancel."""
    _mock_validate_session(mocker)
    mocker.patch(
        "backend.copilot.turn_queue.cancel_queued_turn",
        new=AsyncMock(return_value=True),
    )

    response = client.post("/sessions/sess-1/cancel")

    assert response.status_code == 200
    data = response.json()
    assert data["cancelled"] is True
    assert data["reason"] == "dequeued"


@pytest.mark.parametrize(
    ("stored", "streams", "steps"),
    [
        ("running", True, ["hold", "subtasks of turn-1", "tell the executor"]),
        # Not running after all, or waiting for a slot: the queue is asked.
        ("running", False, ["hold", "subtasks", "queued?", "queued?"]),
        ("queued", True, ["hold", "subtasks", "queued?", "queued?"]),
    ],
)
def test_cancel_goes_straight_to_the_executor_only_for_a_running_turn(
    mocker: pytest_mock.MockerFixture, stored: str, streams: bool, steps: list[str]
) -> None:
    """The steps for a queued chat match nothing on a running one, and each is
    a wait between the user's Stop and the reply stopping. Subtasks are still
    cancelled first: one could wake the chat as its turn ends."""
    from backend.copilot.stream_registry import ActiveSession

    _mock_validate_session(mocker)
    chat_routes.get_owned_chat.return_value.chat_status = stored
    done: list[str] = []

    def step(name: str, result: object = None) -> AsyncMock:
        async def record(*args: object, **_: object) -> object:
            turn = f" of {args[2]}" if name == "subtasks" and len(args) > 2 else ""
            done.append(name + turn)
            return result

        return AsyncMock(side_effect=record)

    mocker.patch.object(chat_routes, "stop_follow_ups", step("hold", []))
    mocker.patch.object(chat_routes, "cancel_background_subtasks", step("subtasks"))
    mocker.patch.object(
        chat_routes,
        "background_task_db",
        return_value=MagicMock(
            cancel_queued_background_followup=step("queued?", False)
        ),
    )
    mocker.patch.object(
        chat_routes.turn_queue, "cancel_queued_turn", step("queued?", False)
    )
    mocker.patch.object(chat_routes, "enqueue_cancel_task", step("tell the executor"))
    mocker.patch.object(chat_routes, "_CANCEL_CONFIRM_POLL_INTERVAL_SECONDS", 0.01)
    turn = ActiveSession(
        session_id="sess-1",
        user_id=TEST_USER_ID,
        tool_call_id="chat_stream",
        tool_name="chat",
        turn_id="turn-1",
    )
    mocker.patch.object(
        chat_routes.stream_registry,
        "get_active_session",
        AsyncMock(return_value=(turn if streams else None, "0-0")),
    )
    mocker.patch.object(
        chat_routes.stream_registry, "get_session", AsyncMock(return_value=None)
    )

    response = client.post("/sessions/sess-1/cancel")

    assert response.status_code == 200
    assert response.json()["cancelled"] is True
    assert done[: len(steps)] == steps
    assert ("tell the executor" in done) is streams
    if stored == "running" and streams:
        assert done == steps


def test_cancel_by_someone_whose_access_ended_stops_nothing(
    mocker: pytest_mock.MockerFixture,
) -> None:
    session = _make_session_info()
    session.chat_status = "running"
    mocker.patch.object(
        chat_routes, "get_chat_session_metadata", AsyncMock(return_value=session)
    )
    access = mocker.patch.object(
        chat_routes, "has_live_resource_access", AsyncMock(return_value=False)
    )
    stop = mocker.patch.object(chat_routes, "_cancel_session_task_live")

    response = client.post("/sessions/sess-1/cancel")

    assert response.status_code == 404
    assert access.await_args.args[-1] == "execute"
    stop.assert_not_called()


def test_cancel_session_enqueues_cancel_and_confirms(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """Cancel enqueues cancel task and returns cancelled=True once stream stops."""
    from backend.copilot.stream_registry import ActiveSession

    _mock_validate_session(mocker)
    # Session isn't queued — fall through to the running-stream path.
    mocker.patch(
        "backend.copilot.turn_queue.cancel_queued_turn",
        new=AsyncMock(return_value=False),
    )
    active_session = ActiveSession(
        session_id="sess-1",
        user_id=TEST_USER_ID,
        tool_call_id="chat_stream",
        tool_name="chat",
        turn_id="turn-1",
        status="running",
    )
    stopped_session = ActiveSession(
        session_id="sess-1",
        user_id=TEST_USER_ID,
        tool_call_id="chat_stream",
        tool_name="chat",
        turn_id="turn-1",
        status="completed",
    )
    mock_registry = MagicMock()
    mock_registry.get_active_session = AsyncMock(return_value=(active_session, "1-0"))
    mock_registry.get_session = AsyncMock(return_value=stopped_session)
    mocker.patch("backend.api.features.chat.routes.stream_registry", mock_registry)
    mock_enqueue = mocker.patch(
        "backend.api.features.chat.routes.enqueue_cancel_task",
        new_callable=AsyncMock,
    )

    response = client.post("/sessions/sess-1/cancel")

    assert response.status_code == 200
    assert response.json()["cancelled"] is True
    # The executor ignores a cancel for a turn it no longer runs.
    mock_enqueue.assert_called_once_with("sess-1", "turn-1")


def test_cancel_session_timeout_completes_as_cancelled_not_as_an_error(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """A Stop the executor never confirms is still the user's Stop.

    The force-complete branch used to publish a ``StreamError``, which every
    live and resumed stream renders as "the assistant encountered an error" --
    the user's own cancel reported back to them as the assistant failing.
    ``skip_error_publish`` keeps the status flip (locks released, queued turns
    promoted) without the error frame, and the ``reason`` tells the caller the
    turn may still be draining, which is what the frontend's "Stop may take a
    moment" toast is keyed on.
    """
    from backend.copilot.stream_registry import ActiveSession

    _mock_validate_session(mocker)
    mocker.patch(
        "backend.copilot.turn_queue.cancel_queued_turn",
        new=AsyncMock(return_value=False),
    )
    running = ActiveSession(
        session_id="sess-1",
        user_id=TEST_USER_ID,
        tool_call_id="chat_stream",
        tool_name="chat",
        turn_id="turn-1",
        status="running",
    )
    mock_registry = MagicMock()
    mock_registry.get_active_session = AsyncMock(return_value=(running, "1-0"))
    # Never leaves "running": the executor did not confirm inside the window.
    mock_registry.get_session = AsyncMock(return_value=running)
    mock_registry.mark_session_completed = AsyncMock(return_value=True)
    mocker.patch("backend.api.features.chat.routes.stream_registry", mock_registry)
    mocker.patch(
        "backend.api.features.chat.routes.enqueue_cancel_task",
        new_callable=AsyncMock,
    )
    mocker.patch.object(chat_routes, "_CANCEL_CONFIRM_TIMEOUT_SECONDS", 0.02)
    mocker.patch.object(chat_routes, "_CANCEL_CONFIRM_POLL_INTERVAL_SECONDS", 0.01)

    response = client.post("/sessions/sess-1/cancel")

    assert response.status_code == 200
    assert response.json()["cancelled"] is True
    mock_registry.mark_session_completed.assert_awaited_once()
    assert (
        mock_registry.mark_session_completed.await_args.kwargs.get("skip_error_publish")
        is True
    ), "a user cancel must not be published to the stream as an error"
    assert mock_registry.mark_session_completed.await_args.kwargs["turn_id"] == "turn-1"
    assert response.json()["reason"] == "cancel_published_not_confirmed"


def test_cancel_confirms_once_the_next_turn_holds_the_session(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """The cancelled turn's end can wake the next turn; the poll must not
    force-complete that one as the user's cancel."""
    from backend.copilot.stream_registry import ActiveSession

    _mock_validate_session(mocker)
    mocker.patch(
        "backend.copilot.turn_queue.cancel_queued_turn",
        new=AsyncMock(return_value=False),
    )

    def turn(turn_id: str) -> ActiveSession:
        return ActiveSession(
            session_id="sess-1",
            user_id=TEST_USER_ID,
            tool_call_id="chat_stream",
            tool_name="chat",
            turn_id=turn_id,
            status="running",
        )

    mock_registry = MagicMock()
    mock_registry.get_active_session = AsyncMock(return_value=(turn("turn-1"), "1-0"))
    mock_registry.get_session = AsyncMock(return_value=turn("turn-2"))
    mock_registry.mark_session_completed = AsyncMock(return_value=True)
    mocker.patch("backend.api.features.chat.routes.stream_registry", mock_registry)
    mocker.patch(
        "backend.api.features.chat.routes.enqueue_cancel_task",
        new_callable=AsyncMock,
    )
    mocker.patch.object(chat_routes, "_CANCEL_CONFIRM_TIMEOUT_SECONDS", 0.02)
    mocker.patch.object(chat_routes, "_CANCEL_CONFIRM_POLL_INTERVAL_SECONDS", 0.01)
    clear_pending = mocker.patch.object(
        chat_routes, "_clear_pending_best_effort", new_callable=AsyncMock
    )

    response = client.post("/sessions/sess-1/cancel")

    assert response.json()["cancelled"] is True
    mock_registry.mark_session_completed.assert_not_awaited()
    # No clear once the next turn holds the session; its follow-ups stay queued.
    clear_pending.assert_not_awaited()


def test_cancel_session_clears_pending_buffer(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """Cancelling a turn must drop any queued follow-ups so they don't
    leak into the next unrelated turn (the pending buffer only exists to
    feed the running turn), and report them for the client to give back."""
    _mock_validate_session(mocker)
    mocker.patch(
        "backend.copilot.turn_queue.cancel_queued_turn",
        new=AsyncMock(return_value=True),
    )
    mock_stop = mocker.patch.object(
        chat_routes,
        "stop_follow_ups",
        new=AsyncMock(
            return_value=[
                pending_messages_module.PendingMessage(content="typed before")
            ]
        ),
    )

    response = client.post("/sessions/sess-1/cancel")

    assert response.status_code == 200
    assert response.json()["cancelled"] is True
    assert response.json()["discarded_messages"] == ["typed before"]
    mock_stop.assert_awaited_once_with("sess-1")


def test_cancel_session_reclears_pending_buffer_after_running_settles(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """The running path must clear the buffer a second time after the turn
    is confirmed stopped.  The first clear only drops what existed when
    cancel started; the Stop's hold keeps HTTP sends out after it, but an
    internal sender writes past that gate during the 0-5s cancel window and
    would otherwise leak into the next turn."""
    from backend.copilot.stream_registry import ActiveSession

    _mock_validate_session(mocker)
    mocker.patch(
        "backend.copilot.turn_queue.cancel_queued_turn",
        new=AsyncMock(return_value=False),
    )
    active_session = ActiveSession(
        session_id="sess-1",
        user_id=TEST_USER_ID,
        tool_call_id="chat_stream",
        tool_name="chat",
        turn_id="turn-1",
        status="running",
    )
    stopped_session = ActiveSession(
        session_id="sess-1",
        user_id=TEST_USER_ID,
        tool_call_id="chat_stream",
        tool_name="chat",
        turn_id="turn-1",
        status="completed",
    )
    mock_registry = MagicMock()
    mock_registry.get_active_session = AsyncMock(return_value=(active_session, "1-0"))
    mock_registry.get_session = AsyncMock(return_value=stopped_session)
    mocker.patch("backend.api.features.chat.routes.stream_registry", mock_registry)
    mocker.patch(
        "backend.api.features.chat.routes.enqueue_cancel_task",
        new_callable=AsyncMock,
    )
    mock_stop = mocker.patch.object(
        chat_routes, "stop_follow_ups", new=AsyncMock(return_value=[])
    )
    mock_clear = mocker.patch(
        "backend.api.features.chat.routes.clear_pending_messages_unsafe",
        new_callable=AsyncMock,
    )

    response = client.post("/sessions/sess-1/cancel")

    assert response.status_code == 200
    assert response.json()["cancelled"] is True
    # Taken up front, cleared again after the turn settles.
    mock_stop.assert_awaited_once_with("sess-1")
    mock_clear.assert_awaited_once_with("sess-1")


# ─── session_assign_user ──────────────────────────────────────────────


def test_session_assign_user(mocker: pytest_mock.MockerFixture) -> None:
    """PATCH /sessions/{id}/assign-user calls assign_user_to_session and returns ok."""
    mock_assign = mocker.patch(
        "backend.api.features.chat.routes.chat_service.assign_user_to_session",
        new_callable=AsyncMock,
        return_value=None,
    )

    response = client.patch("/sessions/sess-1/assign-user")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    mock_assign.assert_called_once_with("sess-1", TEST_USER_ID)


# ─── get_ttl_config ──────────────────────────────────────────────────


def test_get_ttl_config(mocker: pytest_mock.MockerFixture) -> None:
    """GET /config/ttl returns correct TTL values derived from config."""
    mocker.patch.object(chat_routes.config, "stream_ttl", 300)

    response = client.get("/config/ttl")

    assert response.status_code == 200
    data = response.json()
    assert data["stream_ttl_seconds"] == 300
    assert data["stream_ttl_ms"] == 300_000


# ─── reset_copilot_usage ──────────────────────────────────────────────


def _mock_reset_internals(
    mocker: pytest_mock.MockerFixture,
    *,
    cost: int = 100,
    enable_credit: bool = True,
    daily_limit: int = 10_000,
    weekly_limit: int = 50_000,
    tier: "SubscriptionTier" = SubscriptionTier.BASIC,
    daily_used: int = 10_001,
    weekly_used: int = 1_000,
    reset_count: int | None = 0,
    acquire_lock: bool = True,
    reset_daily: bool = True,
    remaining_balance: int = 9_000,
    team_org: bool = False,
):
    """Set up all dependencies for reset_copilot_usage tests."""
    from backend.copilot.rate_limit import CoPilotUsageStatus, UsageWindow

    mocker.patch.object(chat_routes.config, "rate_limit_reset_cost", cost)
    mocker.patch.object(chat_routes.config, "max_daily_resets", 3)
    mocker.patch.object(chat_routes.settings.config, "enable_credit", enable_credit)
    mocker.patch(
        "backend.api.features.chat.routes.org_plan_decides",
        new_callable=AsyncMock,
        return_value=team_org,
    )

    mocker.patch(
        "backend.api.features.chat.routes.get_global_rate_limits",
        new_callable=AsyncMock,
        return_value=(daily_limit, weekly_limit, tier),
    )
    resets_at = datetime.now(UTC) + timedelta(hours=1)
    status = CoPilotUsageStatus(
        daily=UsageWindow(used=daily_used, limit=daily_limit, resets_at=resets_at),
        weekly=UsageWindow(used=weekly_used, limit=weekly_limit, resets_at=resets_at),
    )
    mocker.patch(
        "backend.api.features.chat.routes.get_usage_status",
        new_callable=AsyncMock,
        return_value=status,
    )
    mocker.patch(
        "backend.api.features.chat.routes.get_daily_reset_count",
        new_callable=AsyncMock,
        return_value=reset_count,
    )
    mocker.patch(
        "backend.api.features.chat.routes.acquire_reset_lock",
        new_callable=AsyncMock,
        return_value=acquire_lock,
    )
    mocker.patch(
        "backend.api.features.chat.routes.release_reset_lock",
        new_callable=AsyncMock,
    )
    mocker.patch(
        "backend.api.features.chat.routes.reset_daily_usage",
        new_callable=AsyncMock,
        return_value=reset_daily,
    )
    mocker.patch(
        "backend.api.features.chat.routes.increment_daily_reset_count",
        new_callable=AsyncMock,
    )

    mock_credit_model = MagicMock()
    mock_credit_model.spend_credits = AsyncMock(return_value=remaining_balance)
    mock_credit_model.top_up_credits = AsyncMock(return_value=None)
    mock_credit_model.grant_credits = AsyncMock(return_value=remaining_balance)
    mocker.patch(
        "backend.api.features.chat.routes.get_user_credit_model",
        new_callable=AsyncMock,
        return_value=mock_credit_model,
    )
    return mock_credit_model


def test_reset_usage_returns_400_when_cost_is_zero(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """POST /usage/reset returns 400 when rate_limit_reset_cost <= 0."""
    mocker.patch.object(chat_routes.config, "rate_limit_reset_cost", 0)

    response = client.post("/usage/reset")

    assert response.status_code == 400
    assert "not available" in response.json()["detail"].lower()


def test_reset_usage_returns_400_when_credits_disabled(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """POST /usage/reset returns 400 when credit system is disabled."""
    mocker.patch.object(chat_routes.config, "rate_limit_reset_cost", 100)
    mocker.patch.object(chat_routes.settings.config, "enable_credit", False)

    response = client.post("/usage/reset")

    assert response.status_code == 400
    assert "disabled" in response.json()["detail"].lower()


def test_reset_usage_returns_400_when_no_daily_limit(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """POST /usage/reset returns 400 when daily_limit is 0."""
    mocker.patch.object(chat_routes.config, "rate_limit_reset_cost", 100)
    mocker.patch.object(chat_routes.settings.config, "enable_credit", True)
    mocker.patch(
        "backend.api.features.chat.routes.get_global_rate_limits",
        new_callable=AsyncMock,
        return_value=(0, 50_000, SubscriptionTier.BASIC),
    )
    mocker.patch(
        "backend.api.features.chat.routes.get_daily_reset_count",
        new_callable=AsyncMock,
        return_value=0,
    )

    response = client.post("/usage/reset")

    assert response.status_code == 400
    assert "nothing to reset" in response.json()["detail"].lower()


def test_reset_usage_returns_503_when_redis_unavailable(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """POST /usage/reset returns 503 when Redis is unavailable for reset count."""
    mocker.patch.object(chat_routes.config, "rate_limit_reset_cost", 100)
    mocker.patch.object(chat_routes.settings.config, "enable_credit", True)
    mocker.patch(
        "backend.api.features.chat.routes.get_global_rate_limits",
        new_callable=AsyncMock,
        return_value=(10_000, 50_000, SubscriptionTier.BASIC),
    )
    mocker.patch(
        "backend.api.features.chat.routes.get_daily_reset_count",
        new_callable=AsyncMock,
        return_value=None,
    )

    response = client.post("/usage/reset")

    assert response.status_code == 503


def test_reset_usage_returns_429_when_max_resets_reached(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """POST /usage/reset returns 429 when max daily resets exceeded."""
    mocker.patch.object(chat_routes.config, "rate_limit_reset_cost", 100)
    mocker.patch.object(chat_routes.config, "max_daily_resets", 2)
    mocker.patch.object(chat_routes.settings.config, "enable_credit", True)
    mocker.patch(
        "backend.api.features.chat.routes.get_global_rate_limits",
        new_callable=AsyncMock,
        return_value=(10_000, 50_000, SubscriptionTier.BASIC),
    )
    mocker.patch(
        "backend.api.features.chat.routes.get_daily_reset_count",
        new_callable=AsyncMock,
        return_value=2,
    )

    response = client.post("/usage/reset")

    assert response.status_code == 429
    assert "resets" in response.json()["detail"].lower()


def test_reset_usage_returns_429_when_lock_not_acquired(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """POST /usage/reset returns 429 when a concurrent reset is in progress."""
    mocker.patch.object(chat_routes.config, "rate_limit_reset_cost", 100)
    mocker.patch.object(chat_routes.config, "max_daily_resets", 3)
    mocker.patch.object(chat_routes.settings.config, "enable_credit", True)
    mocker.patch(
        "backend.api.features.chat.routes.get_global_rate_limits",
        new_callable=AsyncMock,
        return_value=(10_000, 50_000, SubscriptionTier.BASIC),
    )
    mocker.patch(
        "backend.api.features.chat.routes.get_daily_reset_count",
        new_callable=AsyncMock,
        return_value=0,
    )
    mocker.patch(
        "backend.api.features.chat.routes.acquire_reset_lock",
        new_callable=AsyncMock,
        return_value=False,
    )

    response = client.post("/usage/reset")

    assert response.status_code == 429
    assert "in progress" in response.json()["detail"].lower()


def test_reset_usage_returns_400_when_limit_not_reached(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """POST /usage/reset returns 400 when daily limit has not been reached."""
    _mock_reset_internals(mocker, daily_used=500, daily_limit=10_000)
    mocker.patch(
        "backend.api.features.chat.routes.release_reset_lock",
        new_callable=AsyncMock,
    )

    response = client.post("/usage/reset")

    assert response.status_code == 400
    assert "not reached" in response.json()["detail"].lower()


def test_reset_usage_returns_400_when_weekly_also_exhausted(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """POST /usage/reset returns 400 when weekly limit is also exhausted."""
    _mock_reset_internals(
        mocker,
        daily_used=10_001,
        daily_limit=10_000,
        weekly_used=50_001,
        weekly_limit=50_000,
    )
    mocker.patch(
        "backend.api.features.chat.routes.release_reset_lock",
        new_callable=AsyncMock,
    )

    response = client.post("/usage/reset")

    assert response.status_code == 400
    assert "weekly" in response.json()["detail"].lower()


def test_reset_usage_returns_402_when_insufficient_credits(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """POST /usage/reset returns 402 when credits are insufficient."""
    from backend.util.exceptions import InsufficientBalanceError

    mock_credit = _mock_reset_internals(mocker)
    mock_credit.spend_credits = AsyncMock(
        side_effect=InsufficientBalanceError(
            message="Insufficient balance",
            user_id=TEST_USER_ID,
            balance=0.0,
            amount=100.0,
        )
    )
    mocker.patch(
        "backend.api.features.chat.routes.release_reset_lock",
        new_callable=AsyncMock,
    )

    response = client.post("/usage/reset")

    assert response.status_code == 402


def test_reset_usage_returns_409_in_a_team_org(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """A team organization's plan sets each member's limits there, so a reset
    in one is refused before any credits are charged."""
    mock_credit = _mock_reset_internals(mocker, team_org=True)

    response = client.post("/usage/reset")

    assert response.status_code == 409
    assert "team organization" in response.json()["detail"]
    mock_credit.spend_credits.assert_not_awaited()


def test_reset_usage_success(mocker: pytest_mock.MockerFixture) -> None:
    """POST /usage/reset returns 200 with updated usage on success."""
    _mock_reset_internals(mocker, remaining_balance=8_900)

    response = client.post("/usage/reset")

    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["credits_charged"] == 100
    assert data["remaining_balance"] == 8_900
    assert "daily" in data["usage"]
    assert "weekly" in data["usage"]


def test_reset_usage_refunds_on_redis_failure(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """POST /usage/reset returns 503 and refunds credits when Redis reset fails."""
    mock_credit = _mock_reset_internals(mocker, reset_daily=False)

    response = client.post("/usage/reset")

    assert response.status_code == 503
    # Credits should be refunded via grant_credits (GRANT, not TOP_UP), and
    # the Stripe-charging top_up_credits path must not be hit.
    mock_credit.grant_credits.assert_called_once()
    mock_credit.top_up_credits.assert_not_called()


# ─── resume_session_stream ───────────────────────────────────────────


@pytest.fixture
def resumed_chat(mocker: pytest_mock.MockerFixture):
    """The chat a resume reads, still open; a test archives it to reset it."""
    chat = _make_session_info(expert_id="expert-1")
    mocker.patch(
        "backend.api.features.chat.routes.get_chat_session_metadata",
        new=AsyncMock(return_value=chat),
    )
    return chat


@pytest.mark.parametrize("query", ["", "?turn=turn-1&after=0-0"])
def test_resume_session_stream_of_a_reset_experts_chat_says_it_was_removed(
    mocker: pytest_mock.MockerFixture, resumed_chat, query: str
) -> None:
    """A finished turn of a chat a reset removed stays in Redis until it
    expires; resuming it answers like opening the chat, not with the turn."""
    resumed_chat.archived_at = datetime.now(UTC)
    mock_registry = MagicMock()
    mocker.patch("backend.api.features.chat.routes.stream_registry", mock_registry)
    find = mocker.patch(
        "backend.api.features.chat.removed_chat.prisma.models.Expert.prisma"
    )
    expert = MagicMock(id="expert-1", isArchived=False)
    expert.name = "Remy"
    find.return_value.find_first = AsyncMock(return_value=expert)

    response = client.get(f"/sessions/sess-1/stream{query}")

    assert response.status_code == 410
    assert response.json() == {
        "detail": {
            "type": "chat_removed",
            "expert_id": "expert-1",
            "expert_name": "Remy",
            "message": "This chat was removed when Remy was reset.",
        }
    }
    mock_registry.subscribe_to_turn.assert_not_called()
    mock_registry.get_active_session.assert_not_called()
    mock_registry.subscribe_to_session.assert_not_called()


def test_resume_session_stream_no_active_session(
    mocker: pytest_mock.MockerFixture, resumed_chat
) -> None:
    """GET /sessions/{id}/stream returns 204 when no active session."""
    mock_registry = MagicMock()
    mock_registry.get_active_session = AsyncMock(return_value=(None, None))
    mocker.patch("backend.api.features.chat.routes.stream_registry", mock_registry)

    response = client.get("/sessions/sess-1/stream")

    assert response.status_code == 204


def test_resume_session_stream_no_subscriber_queue(
    mocker: pytest_mock.MockerFixture, resumed_chat
) -> None:
    """GET /sessions/{id}/stream returns 204 when subscribe_to_session returns None."""
    from backend.copilot.stream_registry import ActiveSession

    active_session = ActiveSession(
        session_id="sess-1",
        user_id=TEST_USER_ID,
        tool_call_id="chat_stream",
        tool_name="chat",
        turn_id="turn-1",
        status="running",
    )
    mock_registry = MagicMock()
    mock_registry.get_active_session = AsyncMock(return_value=(active_session, "1-0"))
    mock_registry.subscribe_to_session = AsyncMock(return_value=None)
    mocker.patch("backend.api.features.chat.routes.stream_registry", mock_registry)

    response = client.get("/sessions/sess-1/stream?last_chunk_id=9999-9")

    assert response.status_code == 204
    mock_registry.subscribe_to_session.assert_awaited_once_with(
        session_id="sess-1",
        user_id=TEST_USER_ID,
        last_message_id="0-0",
        shared=False,
    )


# ─── DELETE /sessions/{id}/stream — disconnect listeners ──────────────


def test_disconnect_stream_returns_204_and_awaits_registry(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    mock_session = MagicMock(
        organization_id="test-org", team_id="test-team", is_multiplayer=False
    )
    mock_session.metadata.team_expert = False
    mocker.patch(
        "backend.copilot.chats.sessions.get_chat_session_metadata",
        new_callable=AsyncMock,
        return_value=mock_session,
    )
    mock_disconnect = mocker.patch(
        "backend.api.features.chat.routes.stream_registry.disconnect_all_listeners",
        new_callable=AsyncMock,
        return_value=2,
    )

    response = client.delete("/sessions/sess-1/stream")

    assert response.status_code == 204
    mock_disconnect.assert_awaited_once_with("sess-1")


def test_disconnect_stream_leaves_the_others_in_a_multiplayer_chat_connected(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocker.patch(
        "backend.api.features.chat.routes.get_chat_session_metadata",
        new_callable=AsyncMock,
        return_value=MagicMock(
            organization_id="test-org", team_id="test-team", is_multiplayer=True
        ),
    )
    mock_disconnect = mocker.patch(
        "backend.api.features.chat.routes.stream_registry.disconnect_all_listeners",
        new_callable=AsyncMock,
    )

    response = client.delete("/sessions/sess-1/stream")

    assert response.status_code == 204
    mock_disconnect.assert_not_awaited()


def test_disconnect_stream_returns_404_when_session_missing(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    mocker.patch(
        "backend.copilot.chats.sessions.get_chat_session_metadata",
        new_callable=AsyncMock,
        return_value=None,
    )
    mock_disconnect = mocker.patch(
        "backend.api.features.chat.routes.stream_registry.disconnect_all_listeners",
        new_callable=AsyncMock,
    )

    response = client.delete("/sessions/unknown-session/stream")

    assert response.status_code == 404
    mock_disconnect.assert_not_awaited()


# ─── GET /sessions/{session_id} — backward pagination ─────────────────────────


def _make_paginated_messages(
    mocker: pytest_mock.MockerFixture, *, has_more: bool = False
):
    """Return a mock PaginatedMessages and configure the DB patch."""
    from datetime import UTC, datetime

    from backend.copilot.db import PaginatedMessages
    from backend.copilot.model import ChatMessage, ChatSessionInfo, ChatSessionMetadata

    now = datetime.now(UTC)
    session_info = ChatSessionInfo(
        session_id="sess-1",
        user_id=TEST_USER_ID,
        usage=[],
        started_at=now,
        updated_at=now,
        metadata=ChatSessionMetadata(),
    )
    page = PaginatedMessages(
        messages=[ChatMessage(role="user", content="hello", sequence=0)],
        has_more=has_more,
        oldest_sequence=0,
        session=session_info,
    )
    mock_paginate = mocker.patch(
        "backend.api.features.chat.routes.get_chat_messages_paginated",
        new_callable=AsyncMock,
        return_value=page,
    )
    return page, mock_paginate


def test_get_session_returns_backward_paginated(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    """All sessions use backward (newest-first) pagination."""
    _make_paginated_messages(mocker)
    mocker.patch(
        "backend.api.features.chat.routes.stream_registry.get_active_session",
        new_callable=AsyncMock,
        return_value=(None, None),
    )

    response = client.get("/sessions/sess-1")

    assert response.status_code == 200
    data = response.json()
    assert data["oldest_sequence"] == 0
    assert "forward_paginated" not in data
    assert "newest_sequence" not in data


@pytest.mark.parametrize("first, has_older", [(1, True), (0, False)])
def test_get_session_of_a_running_turn_holds_the_rows_its_checkpoint_counts(
    mocker: pytest_mock.MockerFixture, first: int, has_older: bool
) -> None:
    """A turn longer than the page is returned from its checkpoint's first row;
    one that starts the chat leaves nothing older to page to."""
    page, mock_paginate = _make_paginated_messages(mocker, has_more=True)
    page.messages = [ChatMessage(role="assistant", content="hi", sequence=60)]
    page.oldest_sequence = 60
    turn_rows = PaginatedMessages(
        messages=[
            ChatMessage(role="assistant", content="hi", sequence=sequence)
            for sequence in range(first, 60)
        ],
        has_more=False,
        oldest_sequence=first,
        session=page.session,
    )
    mock_paginate.side_effect = [page, turn_rows]
    running = chat_routes.stream_registry.ActiveSession(
        session_id="sess-1",
        user_id=TEST_USER_ID,
        tool_call_id="",
        tool_name="",
        turn_id="turn-1",
        checkpoint=chat_routes.stream_registry.TurnCheckpoint(
            entry_id="9-0", rows=56, sequence=first
        ),
    )
    mocker.patch(
        "backend.api.features.chat.routes.stream_registry.get_active_session",
        new_callable=AsyncMock,
        return_value=(running, "9-0"),
    )

    response = client.get("/sessions/sess-1")

    assert response.status_code == 200
    data = response.json()
    assert [m["sequence"] for m in data["messages"]] == list(range(first, 61))
    assert data["oldest_sequence"] == first
    assert data["has_more_messages"] is has_older
    assert mock_paginate.await_args_list[1].kwargs["after_sequence"] == first


def test_get_session_reports_background_state_from_the_durable_record(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """A child's outcome and a parent's follow-up window come from the task
    record, so they survive the marker rows paging out of the transcript."""
    _make_paginated_messages(mocker)
    mocker.patch(
        "backend.api.features.chat.routes.stream_registry.get_active_session",
        new_callable=AsyncMock,
        return_value=(None, None),
    )
    mocker.patch.object(
        chat_routes,
        "background_task_db",
        return_value=MagicMock(
            get_session_background_state=AsyncMock(
                return_value=BackgroundSessionState(outcome="completed", pending=True)
            )
        ),
    )

    response = client.get("/sessions/sess-1")

    assert response.status_code == 200
    data = response.json()
    assert data["background_outcome"] == "completed"
    assert data["background_pending"] is True


@pytest.mark.parametrize(
    "expert_name, is_fired, expert_id, message",
    [
        ("Remy", False, "expert-1", "This chat was removed when Remy was reset."),
        # Fired since: still named, but there is no chat with them to offer.
        ("Remy", True, None, "This chat was removed when Remy was reset."),
        (None, False, None, "This chat was removed when its expert was reset."),
    ],
)
def test_get_session_of_a_reset_experts_chat_says_it_was_removed(
    mocker: pytest_mock.MockerFixture,
    expert_name: str | None,
    is_fired: bool,
    expert_id: str | None,
    message: str,
) -> None:
    """Resetting an expert archives its chats: an old link no longer opens
    one, though the row is kept, and the page is told why and, while the
    expert is still on the team, which expert to chat with instead."""
    page, _ = _make_paginated_messages(mocker)
    page.session.archived_at = datetime.now(UTC)
    page.session.expert_id = "expert-1"
    page.session.metadata.team_expert = False
    find = mocker.patch(
        "backend.api.features.chat.removed_chat.prisma.models.Expert.prisma"
    )
    find.return_value.find_first = AsyncMock(
        return_value=MagicMock(name="expert") if expert_name else None
    )
    if expert_name:
        expert = find.return_value.find_first.return_value
        expert.name = expert_name
        expert.id = "expert-1"
        expert.isArchived = is_fired

    response = client.get("/sessions/sess-1")

    assert response.status_code == 410
    assert response.json() == {
        "detail": {
            "type": "chat_removed",
            "expert_id": expert_id,
            "expert_name": expert_name,
            "message": message,
        }
    }
    find.return_value.find_first.assert_awaited_once_with(
        where={"id": "expert-1", "ownerUserId": TEST_USER_ID}
    )


@pytest.mark.asyncio
async def test_a_reset_experts_chat_cannot_be_continued(
    mocker: pytest_mock.MockerFixture,
) -> None:
    archived = _make_session_info(expert_id="expert-1")
    archived.archived_at = datetime.now(UTC)
    mocker.patch(
        "backend.copilot.chats.sessions.get_owned_chat",
        new=AsyncMock(return_value=archived),
    )
    owns = mocker.patch(
        "backend.api.features.chat.routes.experts_db.owns_active_expert",
        new=AsyncMock(return_value=True),
    )

    with pytest.raises(NotFoundError):
        await chat_sessions.get_writable_chat("sess-1", TEST_USER_ID)
    owns.assert_not_awaited()


def test_get_session_serves_history_for_an_archived_expert_session(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """Firing an expert must not take the thread's history with it.

    The write gate lives on the two POST routes only. Reading a session
    whose expert is fired stays a 200 and must not even consult the gate,
    otherwise the read-only archive UX has nothing left to render.
    """
    page, _ = _make_paginated_messages(mocker)
    page.session.expert_id = "expert-archived"
    page.session.metadata.team_expert = False
    mocker.patch(
        "backend.api.features.chat.routes.stream_registry.get_active_session",
        new_callable=AsyncMock,
        return_value=(None, None),
    )
    owns_active_expert = mocker.patch(
        "backend.api.features.chat.routes.experts_db.owns_active_expert",
        new_callable=AsyncMock,
        return_value=False,
    )

    response = client.get("/sessions/sess-1")

    assert response.status_code == 200
    assert response.json()["messages"][0]["content"] == "hello"
    owns_active_expert.assert_not_awaited()


def test_get_session_releases_orphan_when_redis_empty_and_db_running(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """A session whose DB says ``chatStatus='running'`` for longer than
    the race-window threshold AND has no live Redis stream is an orphan
    (executor crashed mid-turn).  Opening the chat must force-release
    the slot so the sidebar's green dot stops showing."""
    from backend.copilot.model import ChatSessionInfo

    stale = datetime.now(UTC) - timedelta(hours=1)
    page, _ = _make_paginated_messages(mocker)
    page.session.chat_status = "running"
    page.session.updated_at = stale
    mocker.patch(
        "backend.api.features.chat.routes.stream_registry.get_active_session",
        new_callable=AsyncMock,
        return_value=(None, None),
    )
    mocker.patch(
        "backend.api.features.chat.routes.get_chat_session_metadata",
        new=AsyncMock(
            return_value=ChatSessionInfo(
                session_id="sess-1",
                user_id=TEST_USER_ID,
                usage=[],
                started_at=stale,
                updated_at=stale,
                metadata=ChatSessionMetadata(),
                chat_status="running",
                organization_id="test-org",
                team_id="test-team",
            )
        ),
    )
    mock_release = AsyncMock()
    mocker.patch(
        "backend.api.features.chat.routes.active_turns.release_turn_slot",
        new=mock_release,
    )

    response = client.get("/sessions/sess-1")

    assert response.status_code == 200
    data = response.json()
    # Local fixup also flips the response's chat_status so the frontend
    # doesn't render the green dot on the very response that triggered
    # the reset.
    assert data["chat_status"] == "idle"
    mock_release.assert_awaited_once()


# ─── POST /sessions with builder_graph_id (get-or-create) ──────────────


def test_create_session_with_builder_graph_id_uses_get_or_create(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    """``POST /sessions`` with ``builder_graph_id`` routes through
    ``get_or_create_builder_session`` and returns a session bound to the graph."""
    from backend.copilot.model import ChatSession

    async def _fake_get_or_create(
        user_id: str,
        graph_id: str,
        *,
        organization_id: str | None = None,
        team_id: str | None = None,
        autopilot_mode: AutopilotMode | None = None,
    ) -> ChatSession:
        return ChatSession.new(
            user_id,
            dry_run=False,
            builder_graph_id=graph_id,
            autopilot_mode=autopilot_mode,
        )

    mocker.patch(
        "backend.api.features.chat.routes.get_or_create_builder_session",
        new_callable=AsyncMock,
        side_effect=_fake_get_or_create,
    )
    lookup = chat_transports.credentials_manager.store.get_creds_by_provider
    lookup.return_value = [_codex_credentials()]

    response = client.post("/sessions", json={"builder_graph_id": "graph-1"})

    assert response.status_code == 200
    body = response.json()
    assert body["metadata"]["builder_graph_id"] == "graph-1"
    assert body["metadata"]["dry_run"] is False
    assert body["metadata"]["llm_auth_provider"] == "platform"
    lookup.assert_not_awaited()


def test_create_session_with_builder_graph_id_returns_404_when_not_owned(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    """``get_or_create_builder_session`` raises ``NotFoundError`` when the
    user doesn't own the graph; the route must map that to HTTP 404."""

    async def _fake_get_or_create(user_id: str, graph_id: str, **_kwargs):
        raise NotFoundError(f"Graph {graph_id} not found")

    mocker.patch(
        "backend.api.features.chat.routes.get_or_create_builder_session",
        new_callable=AsyncMock,
        side_effect=_fake_get_or_create,
    )

    response = client.post("/sessions", json={"builder_graph_id": "graph-unauthorized"})

    assert response.status_code == 404
    assert "not found" in response.json()["detail"].lower()


@pytest.mark.parametrize(
    ("route", "detail"),
    [
        (
            {"llm_auth_provider": "codex", "llm_credential_id": "cred-codex"},
            "codex_builder_session_unsupported",
        ),
        ({"llm_credential_id": "cred-1"}, "platform_builder_session_unsupported"),
    ],
    ids=["codex", "platform_with_a_credential"],
)
def test_a_builder_session_runs_on_the_platform_connection_only(
    mocker: pytest_mock.MockerFixture, route: dict[str, str], detail: str
) -> None:
    builder = mocker.patch(
        "backend.api.features.chat.routes.get_or_create_builder_session",
        new_callable=AsyncMock,
    )

    response = client.post("/sessions", json={"builder_graph_id": "graph-1", **route})

    assert response.status_code == 422
    assert response.json() == {"detail": detail}
    builder.assert_not_awaited()


def test_create_session_without_builder_graph_id_creates_fresh(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    """With no ``builder_graph_id`` the endpoint falls through to the
    default ``create_chat_session`` path — no get-or-create lookup."""
    from backend.copilot.model import ChatSession

    gorc = mocker.patch(
        "backend.api.features.chat.routes.get_or_create_builder_session",
        new_callable=AsyncMock,
    )

    async def _fake_create(user_id: str, *, dry_run: bool, **_kwargs) -> ChatSession:
        return ChatSession.new(user_id, dry_run=dry_run)

    mocker.patch(
        "backend.copilot.chats.start.create_chat_session",
        new_callable=AsyncMock,
        side_effect=_fake_create,
    )

    response = client.post("/sessions", json={"dry_run": True})

    assert response.status_code == 200
    assert response.json()["metadata"]["dry_run"] is True
    gorc.assert_not_called()


def test_create_session_rejects_unknown_fields(
    test_user_id: str,
) -> None:
    """Extra request fields are rejected (422) to prevent silent mis-use."""
    response = client.post("/sessions", json={"unexpected": "x"})
    assert response.status_code == 422


def test_resolve_session_permissions_blocks_out_of_scope_tools() -> None:
    """Builder-bound sessions return a blacklist of the three tools that
    conflict with the panel's graph-bound scope. Regular sessions return
    ``None`` so default (unrestricted) behaviour is preserved."""
    from backend.copilot.model import ChatSession
    from backend.copilot.session_permissions import BUILDER_BLOCKED_TOOLS

    unbound = ChatSession.new("u1", dry_run=False)
    assert resolve_session_permissions(unbound) is None

    bound = ChatSession.new("u1", dry_run=False, builder_graph_id="g1")
    perms = resolve_session_permissions(bound)
    assert perms is not None
    assert perms.tools_exclude is True  # blacklist, not whitelist
    assert sorted(perms.tools) == sorted(BUILDER_BLOCKED_TOOLS)
    # Read-side lookups stay available — only write-scope / guide-dup are blocked.
    assert "find_block" not in perms.tools
    assert "find_agent" not in perms.tools
    assert "search_docs" not in perms.tools
    # The write tools (edit_agent / run_agent) are NOT blacklisted — they
    # enforce scope per-tool via the builder_graph_id guard.
    assert "edit_agent" not in perms.tools
    assert "run_agent" not in perms.tools


# ─── Change the connection an existing chat runs on ────────────────────


def _transport(auth_provider: str, credential_id: str | None, available: bool = True):
    from backend.copilot.transports import ChatTransportResponse

    return ChatTransportResponse(
        auth_provider=auth_provider,  # type: ignore[arg-type]
        credential_id=credential_id,
        label="Test",
        available=available,
        default=False,
    )


def _mock_route_change(
    mocker: pytest_mock.MockerFixture,
    *,
    transports: list,
    success: bool = True,
    kind: str | None = None,
):
    """The route's reads stubbed: the user's transports, and the session as
    its owner reads it (an ordinary chat unless *kind* says otherwise; none
    at all for someone else's)."""
    session = _make_session_info()
    session.metadata.kind = kind
    mocker.patch(
        "backend.api.features.chat.routes.get_chat_session_metadata",
        new_callable=AsyncMock,
        return_value=session if success else None,
    )
    mocker.patch(
        "backend.api.features.chat.routes.get_chat_transports",
        new_callable=AsyncMock,
        return_value=transports,
    )
    return mocker.patch(
        "backend.api.features.chat.routes.update_session_llm_route",
        new_callable=AsyncMock,
        return_value=success,
    )


def test_change_connection_moves_the_chat(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    """The continue-path after a provider stops accepting turns: the run keeps
    going on a connection the user picked, rather than ending."""
    mock_update = _mock_route_change(mocker, transports=[_transport("platform", None)])

    response = client.put(
        "/sessions/sess-1/connection",
        json={"llm_auth_provider": "platform"},
    )

    assert response.status_code == 200
    mock_update.assert_called_once_with("sess-1", test_user_id, "platform", None)


def test_change_connection_refuses_a_route_the_user_does_not_have(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """Otherwise this endpoint would be a way to route a turn down a
    connection the entitlement checks already refused."""
    mock_update = _mock_route_change(mocker, transports=[_transport("platform", None)])

    response = client.put(
        "/sessions/sess-1/connection",
        json={"llm_auth_provider": "codex", "llm_credential_id": "cred-nope"},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "codex_credential_not_found"
    mock_update.assert_not_called()


def test_change_connection_refuses_an_unavailable_transport(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mock_update = _mock_route_change(
        mocker, transports=[_transport("platform", None, available=False)]
    )

    response = client.put(
        "/sessions/sess-1/connection",
        json={"llm_auth_provider": "platform"},
    )

    assert response.status_code == 503
    mock_update.assert_not_called()


def test_change_connection_rejects_a_credential_on_the_platform_route(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mock_update = _mock_route_change(mocker, transports=[_transport("platform", None)])

    response = client.put(
        "/sessions/sess-1/connection",
        json={"llm_auth_provider": "platform", "llm_credential_id": "cred-1"},
    )

    assert response.status_code == 422
    mock_update.assert_not_called()


def test_change_connection_requires_a_credential_for_codex(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mock_update = _mock_route_change(mocker, transports=[_transport("codex", "cred-1")])

    response = client.put(
        "/sessions/sess-1/connection",
        json={"llm_auth_provider": "codex"},
    )

    assert response.status_code == 422
    mock_update.assert_not_called()


def test_change_connection_on_someone_elses_session_is_a_404(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """update_session_llm_route filters on the owning user, so a session that
    is not theirs reports as missing rather than as forbidden."""
    _mock_route_change(mocker, transports=[_transport("platform", None)], success=False)

    response = client.put(
        "/sessions/not-mine/connection",
        json={"llm_auth_provider": "platform"},
    )

    assert response.status_code == 404


@pytest.mark.parametrize(
    "target",
    [
        {"llm_auth_provider": "platform"},
        {"llm_auth_provider": "codex", "llm_credential_id": "cred-1"},
    ],
    ids=["platform", "codex"],
)
def test_change_connection_refuses_an_onboarding_interview(
    mocker: pytest_mock.MockerFixture, target: dict[str, str]
) -> None:
    """The interview owns its route: on another one its turns would not end
    at Otto's end signal, so it is never moved, whatever the target."""
    mock_update = _mock_route_change(
        mocker,
        transports=[_transport("platform", None), _transport("codex", "cred-1")],
        kind=ONBOARDING_INTERVIEW_KIND,
    )

    response = client.put("/sessions/sess-1/connection", json=target)

    assert response.status_code == 409
    assert response.json()["detail"] == INTERVIEW_NO_CONNECTION_CHANGE
    mock_update.assert_not_called()


# ─── Advanced tier is enforced where a turn starts, not just in the picker ──


def test_advanced_tier_is_refused_without_the_entitlement(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """Found by a blue-team review of this stack: the Advanced tier was
    declared Max-only but checked only where the picker decides what to grey
    out, so posting model="advanced" directly was served on platform credits."""
    mocker.patch(
        "backend.copilot.chats.admission.advanced_tier_entitled",
        new_callable=AsyncMock,
        return_value=False,
    )
    validate = mocker.patch(
        "backend.copilot.chats.send.get_writable_chat",
        new_callable=AsyncMock,
        return_value=ChatSession.new(TEST_USER_ID, dry_run=False),
    )

    response = client.post(
        "/sessions/sess-1/stream",
        json={"message": "hello", "model": "advanced"},
    )

    assert response.status_code == 403
    assert response.json()["detail"] == "advanced_tier_not_entitled"
    validate.assert_awaited_once()
    assert validate.await_args.args[:2] == ("sess-1", TEST_USER_ID)


def test_advanced_tier_is_refused_when_entitlement_cannot_be_resolved(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """Not knowing is not permission.

    The picker deliberately stays generous when the entitlement service is
    down, because a billing hiccup should not make someone's model vanish
    from the menu. Spending is the other way round: a second blue-team pass
    found the endpoint reusing that generous helper, so an outage handed
    Advanced to anyone who asked. It refuses now, and says so as a 503 rather
    than a 403 -- the account may well be entitled; we simply cannot tell.
    """
    mocker.patch(
        "backend.copilot.chats.admission.advanced_tier_entitled",
        new_callable=AsyncMock,
        side_effect=EntitlementUnavailable("billing down"),
    )
    validate = mocker.patch(
        "backend.copilot.chats.send.get_writable_chat",
        new_callable=AsyncMock,
        return_value=ChatSession.new(TEST_USER_ID, dry_run=False),
    )

    response = client.post(
        "/sessions/sess-1/stream",
        json={"message": "hello", "model": "advanced"},
    )

    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail == "advanced_tier_unavailable"
    # The underlying failure is not handed to the client.
    assert "billing down" not in str(detail)
    validate.assert_awaited_once()
    assert validate.await_args.args[:2] == ("sess-1", TEST_USER_ID)


def test_advanced_tier_is_not_applied_to_microsoft_365_copilot(
    mocker: pytest_mock.MockerFixture,
) -> None:
    entitled = mocker.patch(
        "backend.copilot.chats.admission.advanced_tier_entitled",
        new_callable=AsyncMock,
        return_value=False,
    )
    session = ChatSession.new(
        TEST_USER_ID,
        dry_run=False,
        llm_auth_provider="microsoft_365_copilot",
        llm_credential_id="cred-msft",
    )
    mocker.patch(
        "backend.copilot.chats.send.get_writable_chat",
        new=AsyncMock(return_value=session),
    )
    mocker.patch(
        "backend.copilot.briefing.scheduling.ensure_morning_briefing_scheduled",
        return_value=None,
    )
    mocker.patch.object(chat_send, "spawn_background_task")
    mocker.patch.object(
        chat_send,
        "is_turn_in_flight",
        new=AsyncMock(
            side_effect=fastapi.HTTPException(status_code=418, detail="stop here")
        ),
    )

    response = client.post(
        "/sessions/sess-1/stream",
        json={"message": "hello", "model": "advanced"},
    )

    assert response.status_code == 418
    entitled.assert_not_awaited()


def test_standard_tier_is_not_gated(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """The gate is on the paid tier only — Balanced must stay open to everyone
    even when the entitlement lookup says no."""
    allowed = mocker.patch(
        "backend.copilot.chats.admission.advanced_tier_entitled",
        new_callable=AsyncMock,
        return_value=False,
    )
    mocker.patch(
        "backend.copilot.chats.send.get_writable_chat",
        new_callable=AsyncMock,
        # Stops the handler right after the gate with something the test
        # client turns into a response rather than re-raising.
        side_effect=fastapi.HTTPException(status_code=418, detail="stop here"),
    )

    response = client.post(
        "/sessions/sess-1/stream",
        json={"message": "hello", "model": "standard"},
    )

    assert response.status_code == 418

    # Short-circuits on the tier, so the entitlement is never consulted for
    # Balanced. The request goes on to fail for unrelated reasons in this
    # harness; what matters is that it was not refused for entitlement.
    allowed.assert_not_called()


def test_a_named_local_create_runs_inside_the_session_create_lock(
    mocker: pytest_mock.MockerFixture, test_user_id: str
) -> None:
    """A resent create must wait for the first attempt to keep or delete the
    session, so the route adopts or creates only while holding the lock on
    the session id the browser named."""
    session_id = str(uuid4())
    held: list[tuple[str, str | None]] = []
    released: list[str | None] = []

    @asynccontextmanager
    async def lock(user_id: str, named: str | None):
        held.append((user_id, named))
        yield
        released.append(named)

    async def create_local(*, user_id: str, session_id: str | None, **_kwargs):
        assert held == [(user_id, session_id)] and released == []
        return ChatSession.new(
            user_id,
            dry_run=False,
            session_id=session_id,
            execution_target=chat_routes.LocalExecutionTargetMetadata(
                machine_id="machine-1",
                directory_ref="directory-1",
                allowed_root="/workspace",
                root_fingerprint="a" * 64,
                root_grant="grant-1",
            ),
        )

    mocker.patch.object(chat_routes, "client_named_local_create", lock)
    mocker.patch.object(
        chat_routes,
        "_create_local_chat_session",
        new=AsyncMock(side_effect=create_local),
    )

    response = client.post(
        "/sessions",
        json={
            "session_id": session_id,
            "execution_target": {
                "kind": "local",
                "machine_id": "machine-1",
                "expected_connection_id": "connection-1",
                "browse_id": "browse-1",
                "directory_ref": "directory-1",
            },
        },
    )

    assert response.status_code == 200
    assert response.json()["id"] == session_id
    assert held == [(test_user_id, session_id)]
    assert released == [session_id]


def test_local_pc_expert_kickoff_rejects_before_session_creation(
    mocker: pytest_mock.MockerFixture,
) -> None:
    create = _mock_create_chat_session(mocker)
    local_create = mocker.patch.object(
        chat_routes, "_create_local_chat_session", new=AsyncMock()
    )
    response = client.post(
        "/sessions",
        json={
            "expert_id": "expert-1",
            "expert_kickoff": True,
            "execution_target": {
                "kind": "local",
                "machine_id": "machine-1",
                "expected_connection_id": "connection-1",
                "browse_id": "browse-1",
                "directory_ref": "directory-1",
            },
        },
    )
    assert response.status_code == 422
    create.assert_not_awaited()
    local_create.assert_not_awaited()


# --- Computer -----------------------------------------------------------------


def _session_like(expert_id: str | None):
    return MagicMock(
        session_id="sess-1",
        user_id="u1",
        expert_id=expert_id,
        box_expert_id=expert_id,
        box_teams_expert_id=None,
        metadata=ChatSessionMetadata(),
        archived_at=None,
        is_on_someone_elses_computer=MagicMock(return_value=False),
    )


def test_get_session_computer_uses_the_expert_owner_for_expert_chats(
    mocker: pytest_mock.MockerFixture,
) -> None:
    from backend.copilot.computer import ComputerInfo

    mocker.patch(
        "backend.copilot.chats.sessions.get_chat_session_metadata",
        new_callable=AsyncMock,
        return_value=_session_like("exp-9"),
    )
    describe = mocker.patch(
        "backend.api.features.chat.routes.describe_computer",
        new_callable=AsyncMock,
        return_value=ComputerInfo(
            owner_kind="expert", owner_id="exp-9", e2b_active=True
        ),
    )

    response = client.get("/sessions/sess-1/computer")

    assert response.status_code == 200
    assert response.json()["owner_kind"] == "expert"
    owner, mounts = describe.await_args.args
    assert describe.await_args.kwargs == {"user_id": None}
    assert owner.kind == "expert" and owner.id == "exp-9"
    assert "/home/user/shared" in mounts


def test_get_session_computer_plain_chat_is_session_owned(
    mocker: pytest_mock.MockerFixture,
) -> None:
    from backend.copilot.computer import ComputerInfo

    mocker.patch(
        "backend.copilot.chats.sessions.get_chat_session_metadata",
        new_callable=AsyncMock,
        return_value=_session_like(None),
    )
    describe = mocker.patch(
        "backend.api.features.chat.routes.describe_computer",
        new_callable=AsyncMock,
        return_value=ComputerInfo(
            owner_kind="session", owner_id="sess-1", e2b_active=True
        ),
    )
    assert client.get("/sessions/sess-1/computer").status_code == 200
    owner, _mounts = describe.await_args.args
    assert describe.await_args.kwargs == {"user_id": TEST_USER_ID}
    assert owner.kind == "session" and owner.id == "sess-1"


def test_get_session_computer_unknown_session_is_404(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocker.patch(
        "backend.copilot.chats.sessions.get_chat_session_metadata",
        new_callable=AsyncMock,
        return_value=None,
    )
    assert client.get("/sessions/nope/computer").status_code == 404


def test_start_session_desktop_returns_the_stream(
    mocker: pytest_mock.MockerFixture,
) -> None:
    from backend.blocks.desktop._api import DesktopStream

    mocker.patch(
        "backend.copilot.chats.sessions.get_chat_session_metadata",
        new_callable=AsyncMock,
        return_value=_session_like(None),
    )
    config = mocker.patch("backend.api.features.chat.routes.ChatConfig")
    config.return_value.active_e2b_api_key = "e2b-key"
    mocker.patch(
        "backend.api.features.chat.routes.open_desktop_from_ui",
        new_callable=AsyncMock,
        return_value=(
            DesktopStream(url="https://6080-sbx.e2b.app/vnc.html", sandbox_id="sbx"),
            False,
            True,
        ),
    )
    response = client.post("/sessions/sess-1/desktop")
    assert response.status_code == 200
    assert response.json()["sandbox_id"] == "sbx"


def test_start_session_desktop_refused_under_a_sandbox_limit_is_a_429_saying_so(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocker.patch(
        "backend.copilot.chats.sessions.get_chat_session_metadata",
        new_callable=AsyncMock,
        return_value=_session_like(None),
    )
    config = mocker.patch("backend.api.features.chat.routes.ChatConfig")
    config.return_value.active_e2b_api_key = "e2b-key"
    mocker.patch(
        "backend.api.features.chat.routes.open_desktop_from_ui",
        new_callable=AsyncMock,
        side_effect=SandboxLimitError("Too many sandboxes are running right now."),
    )
    response = client.post("/sessions/sess-1/desktop")
    assert response.status_code == 429
    assert response.json()["detail"] == "Too many sandboxes are running right now."


def test_start_session_desktop_past_the_usage_allowance_is_a_429_and_opens_nothing(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """No turn's admission stands behind the panel's open, so the route itself
    must refuse a box on the platform's E2B key once the allowance is spent."""
    mocker.patch(
        "backend.copilot.chats.sessions.get_chat_session_metadata",
        new_callable=AsyncMock,
        return_value=_session_like(None),
    )
    config = mocker.patch("backend.api.features.chat.routes.ChatConfig")
    config.return_value.active_e2b_api_key = "e2b-key"
    mocker.patch(
        "backend.copilot.computer.platform_spend_refusal",
        new_callable=AsyncMock,
        return_value="You've reached your daily usage limit.",
    )
    mocker.patch("backend.copilot.computer._charge_box_time", new_callable=AsyncMock)
    open_desktop = mocker.patch(
        "backend.copilot.computer.open_desktop", new_callable=AsyncMock
    )
    response = client.post("/sessions/sess-1/desktop")
    assert response.status_code == 429
    assert response.json()["detail"] == "You've reached your daily usage limit."
    open_desktop.assert_not_awaited()


def test_start_session_desktop_without_e2b_is_503(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocker.patch(
        "backend.copilot.chats.sessions.get_chat_session_metadata",
        new_callable=AsyncMock,
        return_value=_session_like(None),
    )
    config = mocker.patch("backend.api.features.chat.routes.ChatConfig")
    config.return_value.active_e2b_api_key = None
    assert client.post("/sessions/sess-1/desktop").status_code == 503


def test_start_session_desktop_is_refused_for_a_local_pc_chat(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """A Local PC chat's commands run on the user's computer, so the panel must
    not start a cloud box and show it as that chat's machine."""
    session = _session_like(None)
    session.metadata.execution_target = chat_routes.LocalExecutionTargetMetadata(
        machine_id="machine-1",
        directory_ref="directory-1",
        allowed_root="/workspace",
        root_fingerprint="a" * 64,
        root_grant="grant-1",
    )
    mocker.patch(
        "backend.copilot.chats.sessions.get_chat_session_metadata",
        new_callable=AsyncMock,
        return_value=session,
    )
    config = mocker.patch("backend.api.features.chat.routes.ChatConfig")
    config.return_value.active_e2b_api_key = "e2b-key"
    open_desktop = mocker.patch(
        "backend.api.features.chat.routes.open_desktop_from_ui", new_callable=AsyncMock
    )

    response = client.post("/sessions/sess-1/desktop")

    assert response.status_code == 409
    assert "Local PC" in response.json()["detail"]
    open_desktop.assert_not_awaited()


def test_start_session_desktop_is_refused_for_an_archived_experts_chat(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """The archive killed the expert's boxes; a Start from an old chat must not
    create a new one that nothing will ever kill."""
    mocker.patch(
        "backend.copilot.chats.sessions.get_chat_session_metadata",
        new_callable=AsyncMock,
        return_value=_session_like("exp-archived"),
    )
    owns_active = mocker.patch(
        "backend.api.features.chat.routes.experts_db.owns_active_expert",
        new_callable=AsyncMock,
        return_value=False,
    )
    open_desktop = mocker.patch(
        "backend.api.features.chat.routes.open_desktop_from_ui", new_callable=AsyncMock
    )
    response = client.post("/sessions/sess-1/desktop")
    # Same non-enumerable 404 a turn gets for a fired or foreign expert.
    assert response.status_code == 404
    owns_active.assert_awaited_once()
    assert owns_active.await_args.args[1] == "exp-archived"
    open_desktop.assert_not_awaited()


def _session_in_request_scope() -> MagicMock:
    """A chat session in the org and team the request acts in."""
    return MagicMock(
        organization_id="test-org",
        team_id="test-team",
        expert_id=None,
        box_expert_id=None,
        box_teams_expert_id=None,
        metadata=ChatSessionMetadata(),
    )


def _manager_scoped_to(store: MagicMock) -> MagicMock:
    """The route reads credentials through the session org's scoped manager."""
    manager = MagicMock()
    manager.scoped.return_value = MagicMock(store=store)
    return manager


def test_credential_selection_rejects_a_provider_named_twice(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """ " GitHub " and "github" normalise to the same provider. Keeping only the
    later one would silently drop a credential the request had validated."""
    mocker.patch(
        "backend.api.features.chat.routes.get_chat_session_metadata",
        new=AsyncMock(return_value=_session_in_request_scope()),
    )
    store = MagicMock()
    store.get_creds_by_id = AsyncMock(return_value=MagicMock(provider="github"))
    mocker.patch(
        "backend.api.features.chat.routes.IntegrationCredentialsManager",
        return_value=_manager_scoped_to(store),
    )
    remember = mocker.patch(
        "backend.api.features.chat.routes.remember_selection", new=AsyncMock()
    )

    response = client.put(
        "/sessions/sess-1/credential-selection",
        json={"selections": {" GitHub ": "cred-a", "github": "cred-b"}},
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "duplicate_provider"
    remember.assert_not_awaited()


@pytest.mark.parametrize("host", ["api.linear.app", "api.github.com"])
def test_credential_selection_keeps_host_scoped_picks(mocker, host):
    mocker.patch(
        "backend.api.features.chat.routes.get_chat_session_metadata",
        new=AsyncMock(return_value=_session_in_request_scope()),
    )
    store = MagicMock()
    store.get_creds_by_id = AsyncMock(
        return_value=HostScopedCredentials(
            id="work-key",
            provider="http",
            host=host,
        )
    )
    manager = _manager_scoped_to(store)
    mocker.patch(
        "backend.api.features.chat.routes.IntegrationCredentialsManager",
        return_value=manager,
    )
    remember = mocker.patch(
        "backend.api.features.chat.routes.remember_selection", new=AsyncMock()
    )
    response = client.put(
        "/sessions/sess-1/credential-selection",
        json={"selections": {f"http:{host}": "work-key"}},
    )
    assert response.status_code == 200
    manager.scoped.assert_called_once_with("test-org")
    store.get_creds_by_id.assert_awaited_once_with(TEST_USER_ID, "work-key")
    remember.assert_awaited_once_with("sess-1", {f"http:{host}": "work-key"})


def test_credential_selection_rejects_a_pick_for_another_host(mocker):
    mocker.patch(
        "backend.api.features.chat.routes.get_chat_session_metadata",
        new=AsyncMock(return_value=_session_in_request_scope()),
    )
    store = MagicMock()
    store.get_creds_by_id = AsyncMock(
        return_value=HostScopedCredentials(
            id="work-key",
            provider="http",
            host="api.github.com",
        )
    )
    mocker.patch(
        "backend.api.features.chat.routes.IntegrationCredentialsManager",
        return_value=_manager_scoped_to(store),
    )
    remember = mocker.patch(
        "backend.api.features.chat.routes.remember_selection", new=AsyncMock()
    )
    response = client.put(
        "/sessions/sess-1/credential-selection",
        json={"selections": {"http:api.linear.app": "work-key"}},
    )
    assert response.status_code == 404
    remember.assert_not_awaited()


@pytest.mark.parametrize("missing", ["session", "credential"])
def test_host_credential_selection_rejects_inaccessible_resources(mocker, missing):
    mocker.patch(
        "backend.api.features.chat.routes.get_chat_session_metadata",
        new=AsyncMock(
            return_value=None if missing == "session" else _session_in_request_scope()
        ),
    )
    store = MagicMock()
    store.get_creds_by_id = AsyncMock(return_value=None)
    mocker.patch(
        "backend.api.features.chat.routes.IntegrationCredentialsManager",
        return_value=_manager_scoped_to(store),
    )
    remember = mocker.patch(
        "backend.api.features.chat.routes.remember_selection", new=AsyncMock()
    )
    response = client.put(
        "/sessions/sess-1/credential-selection",
        json={"selections": {"http:api.linear.app": "another-users-key"}},
    )
    assert response.status_code == 404
    remember.assert_not_awaited()


# ─── Create session: client-named session_id ────────────────────────────


def _in_memory_session_store(mocker: pytest_mock.MockerFixture):
    """Back the model's get/create with a dict so a replayed create sees the
    session the first request persisted, and a second insert of the same id
    fails the way the primary key would."""
    store: dict[str, ChatSession] = {}

    async def _get(session_id: str, user_id: str | None = None):
        session = store.get(session_id)
        if session is None or (user_id is not None and session.user_id != user_id):
            return None
        return session

    async def _create(user_id: str, *, dry_run: bool, session_id=None, **kwargs):
        if session_id in store:
            raise DatabaseError(f"Failed to create chat session {session_id}")
        session = ChatSession.new(
            user_id,
            dry_run=dry_run,
            session_id=session_id,
            organization_id=kwargs.get("organization_id"),
            team_id=kwargs.get("team_id"),
            expert_id=kwargs.get("expert_id"),
        )
        store[session.session_id] = session
        return session

    mocker.patch("backend.copilot.model.get_chat_session", side_effect=_get)
    create = mocker.patch(
        "backend.copilot.model.create_chat_session",
        new_callable=AsyncMock,
        side_effect=_create,
    )
    return store, create


def test_create_session_replayed_with_the_same_session_id_returns_one_session(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    """A retry after the first response was lost (the phone saw "Load failed"
    while the server had already committed) adopts that session instead of
    leaving it empty behind a second one."""
    store, create = _in_memory_session_store(mocker)
    session_id = "0b8f3c1e-2d4a-4f6b-9c1d-3e5f7a9b1c2d"

    first = client.post("/sessions", json={"session_id": session_id})
    second = client.post("/sessions", json={"session_id": session_id})

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["id"] == session_id
    assert second.json()["id"] == session_id
    assert list(store) == [session_id]
    create.assert_awaited_once()


def test_create_session_replay_keeps_the_expert_scope(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    _store, create = _in_memory_session_store(mocker)
    _mock_get_expert(mocker, _make_expert("expert-1"))
    session_id = "0b8f3c1e-2d4a-4f6b-9c1d-3e5f7a9b1c2e"
    body = {"session_id": session_id, "expert_id": "expert-1"}

    first = client.post("/sessions", json=body)
    second = client.post("/sessions", json=body)

    assert second.status_code == 200
    assert second.json()["id"] == first.json()["id"] == session_id
    assert second.json()["expert_id"] == "expert-1"
    create.assert_awaited_once()


def test_create_session_rejects_a_session_id_scoped_to_another_expert(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    """Replaying an id with a different expert must not hand back a session
    that runs as someone else."""
    store, _ = _in_memory_session_store(mocker)
    _mock_get_expert(mocker, _make_expert("expert-1"))
    session_id = "0b8f3c1e-2d4a-4f6b-9c1d-3e5f7a9b1c2f"
    client.post("/sessions", json={"session_id": session_id})

    response = client.post(
        "/sessions", json={"session_id": session_id, "expert_id": "expert-1"}
    )

    assert response.status_code == 409
    assert store[session_id].expert_id is None


def test_create_session_rejects_another_users_session_id(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    """An id already taken by someone else is a conflict, never an adoption."""
    store, _ = _in_memory_session_store(mocker)
    session_id = "0b8f3c1e-2d4a-4f6b-9c1d-3e5f7a9b1c30"
    store[session_id] = ChatSession.new(
        "someone-else", dry_run=False, session_id=session_id
    )

    response = client.post("/sessions", json={"session_id": session_id})

    assert response.status_code == 409
    assert "someone-else" not in response.text


@pytest.mark.parametrize(
    "body",
    [
        {"session_id": "not-a-uuid"},
        {
            "session_id": "0b8f3c1e-2d4a-4f6b-9c1d-3e5f7a9b1c31",
            "builder_graph_id": "graph-1",
        },
        {
            "session_id": "0b8f3c1e-2d4a-4f6b-9c1d-3e5f7a9b1c31",
            "expert_id": "expert-1",
            "expert_kickoff": True,
        },
    ],
)
def test_create_session_rejects_session_id_it_cannot_honour(
    mocker: pytest_mock.MockerFixture,
    body: dict,
) -> None:
    """Builder and kickoff sessions pick their own ids, so a client id there
    would be silently dropped; reject it instead."""
    _, create = _in_memory_session_store(mocker)
    _mock_get_expert(mocker, _make_expert("expert-1"))

    response = client.post("/sessions", json=body)

    assert response.status_code == 422
    create.assert_not_awaited()


def test_create_session_replay_keeps_the_mode_it_was_created_with(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    """The first create starts on the expert's default approval mode. A replay
    of the same id, even after the expert's default changed or with a pick
    of its own, adopts that session and never resets its mode."""
    store: dict[str, ChatSession] = {}

    async def _get(session_id: str, user_id: str | None = None):
        session = store.get(session_id)
        if session is None or (user_id is not None and session.user_id != user_id):
            return None
        return session

    async def _persist(**kwargs):
        if kwargs["session_id"] in store:
            raise DatabaseError("duplicate session id")
        return ChatSessionInfo(
            session_id=kwargs["session_id"],
            user_id=kwargs["user_id"],
            usage=[],
            started_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
            metadata=kwargs["metadata"],
            organization_id=kwargs["organization_id"],
            team_id=kwargs["team_id"],
            expert_id=kwargs["expert_id"],
        )

    mock_experts_db = MagicMock()
    mock_experts_db.resolve_private_expert_tenancy = AsyncMock(
        return_value=("personal-org", "personal-team")
    )
    mock_experts_db.get_autopilot_mode = AsyncMock(return_value="ask_first")
    mock_chat_db = MagicMock()
    mock_chat_db.create_chat_session = AsyncMock(side_effect=_persist)
    mocker.patch("backend.copilot.model.experts_db", return_value=mock_experts_db)
    mocker.patch("backend.copilot.model.chat_db", return_value=mock_chat_db)
    mocker.patch(
        "backend.copilot.model.team_expert_actor", AsyncMock(return_value=None)
    )
    mocker.patch("backend.copilot.model.get_chat_session", side_effect=_get)
    mocker.patch(
        "backend.copilot.model.cache_chat_session",
        new_callable=AsyncMock,
        side_effect=lambda session: store.setdefault(session.session_id, session),
    )
    mocker.patch(
        "backend.copilot.model.is_feature_enabled",
        new_callable=AsyncMock,
        return_value=True,
    )
    _mock_get_expert(mocker, _make_expert("expert-1"))
    session_id = "0b8f3c1e-2d4a-4f6b-9c1d-3e5f7a9b1c32"
    body = {"session_id": session_id, "expert_id": "expert-1"}

    first = client.post("/sessions", json=body)
    mock_experts_db.get_autopilot_mode.return_value = "unsupervised"
    replay = client.post("/sessions", json=body)
    picked_replay = client.post("/sessions", json={**body, "autopilot_mode": "auto"})

    assert first.status_code == 200
    assert first.json()["metadata"]["autopilot_mode"] == "ask_first"
    for response in (replay, picked_replay):
        assert response.status_code == 200
        assert response.json()["id"] == session_id
        assert response.json()["metadata"]["autopilot_mode"] == "ask_first"
    assert list(store) == [session_id]
    assert store[session_id].metadata.autopilot_mode == "ask_first"
    mock_chat_db.create_chat_session.assert_awaited_once()


def test_create_session_with_a_session_id_passes_a_picked_mode_through(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    """A client-named create starts on the mode the user picked, like any
    other create."""
    _, create = _in_memory_session_store(mocker)

    response = client.post(
        "/sessions",
        json={
            "session_id": "0b8f3c1e-2d4a-4f6b-9c1d-3e5f7a9b1c33",
            "autopilot_mode": "ask_first",
        },
    )

    assert response.status_code == 200
    assert create.await_args.kwargs["autopilot_mode"] == "ask_first"


def test_create_session_passes_a_picked_mode_through(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    mock_create = _mock_create_chat_session(mocker)
    _mock_get_expert(mocker, _make_expert("expert-1"))

    response = client.post(
        "/sessions", json={"expert_id": "expert-1", "autopilot_mode": "ask_first"}
    )

    assert response.status_code == 200
    assert mock_create.call_args.kwargs["autopilot_mode"] == "ask_first"


def test_create_session_without_a_pick_leaves_the_mode_to_the_server(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    mock_create = _mock_create_chat_session(mocker)
    _mock_get_expert(mocker, _make_expert("expert-1"))

    response = client.post("/sessions", json={"expert_id": "expert-1"})

    assert response.status_code == 200
    assert mock_create.call_args.kwargs["autopilot_mode"] is None


def test_create_session_rejects_an_unknown_mode(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mock_create = _mock_create_chat_session(mocker)

    response = client.post("/sessions", json={"autopilot_mode": "yolo"})

    assert response.status_code == 422
    mock_create.assert_not_awaited()


def test_expert_kickoff_receives_the_picked_mode(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    expert_id = "3f8b0f7e-9f30-4a3b-a6a1-000000000002"
    _mock_get_expert(mocker, _make_expert(expert_id))
    existing = ChatSession.new(test_user_id, dry_run=False, expert_id=expert_id)
    mock_get_or_create = mocker.patch.object(
        chat_routes,
        "get_or_create_expert_kickoff_session",
        new=AsyncMock(return_value=existing),
    )

    response = client.post(
        "/sessions",
        json={
            "expert_id": expert_id,
            "expert_kickoff": True,
            "autopilot_mode": "unsupervised",
        },
    )

    assert response.status_code == 200
    assert mock_get_or_create.await_args.kwargs["autopilot_mode"] == "unsupervised"


def test_a_builder_session_keeps_the_picked_mode(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    mock_get_or_create = mocker.patch(
        "backend.api.features.chat.routes.get_or_create_builder_session",
        new=AsyncMock(
            return_value=ChatSession.new(
                test_user_id, dry_run=False, builder_graph_id="graph-1"
            )
        ),
    )

    response = client.post(
        "/sessions", json={"builder_graph_id": "graph-1", "autopilot_mode": "ask_first"}
    )

    assert response.status_code == 200
    assert mock_get_or_create.await_args.kwargs["autopilot_mode"] == "ask_first"


# ─── A user message is stored as the engines will read it ─────────────


@pytest.mark.parametrize("is_user_message", [True, False])
def test_a_user_message_is_stored_without_server_only_blocks(
    mocker: pytest_mock.MockerFixture, is_user_message: bool
) -> None:
    """The stored row is what later turns replay as history, after the
    engines' own entry sanitising, so it gets the same normalisation first."""
    mocks = _mock_stream_internals(mocker)
    with_block = "<user_context>\nA note.\n</user_context>\n\nhello"

    response = client.post(
        "/sessions/sess-1/stream",
        json={"message": with_block, "is_user_message": is_user_message},
    )

    assert response.status_code == 200
    sent = mocks.enqueue.await_args.kwargs["message"]
    assert sent == ("hello" if is_user_message else with_block)


def test_a_message_with_nothing_of_the_users_own_is_refused(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """A message that is all server-only blocks would otherwise start a turn
    with no message of the user's at all."""
    mocks = _mock_stream_internals(mocker)

    response = client.post(
        "/sessions/sess-1/stream",
        json={"message": "<user_context>\nA note.\n</user_context>\n\n"},
    )

    assert response.status_code == 422
    mocks.enqueue.assert_not_awaited()


def test_attachments_do_not_carry_a_message_of_only_server_only_blocks(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocks = _mock_stream_internals(mocker)

    response = client.post(
        "/sessions/sess-1/stream",
        json={
            "message": "<user_context>\nA note.\n</user_context>",
            "file_ids": ["00000000-0000-0000-0000-000000000001"],
        },
    )

    assert response.status_code == 422
    mocks.enqueue.assert_not_awaited()


def test_a_refused_message_writes_nothing_first(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """The refusal comes before the mode change and every other write."""
    mocks = _mock_stream_internals(mocker)
    apply_mode = mocker.patch.object(
        chat_admission, "apply_autopilot_mode", new=AsyncMock()
    )

    response = client.post(
        "/sessions/sess-1/stream",
        json={
            "message": "<user_context>\nA note.\n</user_context>",
            "autopilot_mode": "unsupervised",
        },
    )

    assert response.status_code == 422
    apply_mode.assert_not_awaited()
    mocks.enqueue.assert_not_awaited()


# ─── Expert spend limits on a chat turn ───────────────────────────────


@pytest.mark.asyncio
async def test_the_turn_gate_maps_a_spent_limit_to_a_429(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocker.patch(
        _EXPERT_GATE,
        new_callable=AsyncMock,
        side_effect=ExpertRunPausedError("Maria hit her daily credit limit", "e1"),
    )

    with pytest.raises(fastapi.HTTPException) as exc:
        await chat_admission.enforce_expert_turn_budget("owner", "e1")

    assert exc.value.status_code == 429
    assert exc.value.detail == {
        "code": "expert_spend_limit",
        "message": "Maria hit her daily credit limit",
    }


@pytest.mark.asyncio
async def test_the_turn_gate_ignores_a_session_with_no_expert(
    mocker: pytest_mock.MockerFixture,
) -> None:
    gate = mocker.patch(_EXPERT_GATE, new_callable=AsyncMock)

    await chat_admission.enforce_expert_turn_budget("owner", None)

    gate.assert_not_awaited()


def test_a_turn_for_an_expert_over_budget_is_refused(
    mocker: pytest_mock.MockerFixture, test_user_id: str
) -> None:
    mocks = _mock_stream_internals(mocker)
    mocks.session.expert_id = "expert-1"
    gate = mocker.patch(
        _EXPERT_GATE,
        new_callable=AsyncMock,
        side_effect=ExpertRunPausedError(
            "Maria hit her weekly credit budget", "expert-1"
        ),
    )

    response = client.post("/sessions/sess-1/stream", json={"message": "hi"})

    assert response.status_code == 429
    assert "weekly credit budget" in response.json()["detail"]["message"]
    gate.assert_awaited_once_with(test_user_id, "expert-1")
    mocks.enqueue.assert_not_awaited()


def test_an_accepted_retry_replays_after_the_expert_budget_is_spent(
    mocker: pytest_mock.MockerFixture, test_user_id: str
) -> None:
    """The first send spent the remaining budget. Retrying that same
    message_id starts no new spending, so it must still get the stream."""
    mocks = _mock_stream_internals(mocker)
    mocks.session.expert_id = "expert-1"
    gate = mocker.patch(_EXPERT_GATE, new_callable=AsyncMock)
    body = {"message": "hi", "message_id": "client-click-id"}

    first = client.post("/sessions/sess-1/stream", json=body)
    assert first.status_code == 200
    gate.side_effect = ExpertRunPausedError(
        "Maria hit her weekly credit budget", "expert-1"
    )

    retry = client.post("/sessions/sess-1/stream", json=body)

    assert retry.status_code == 200
    assert mocks.enqueue.await_count == 1
    gate.assert_awaited_once_with(test_user_id, "expert-1")


@pytest.mark.parametrize(
    "failure",
    [
        ExpertRunPausedError("Maria hit her daily credit limit", "expert-1"),
        RuntimeError("expert lookup failed"),
    ],
    ids=["refusal", "unexpected"],
)
def test_a_failed_budget_check_releases_the_message_id(
    mocker: pytest_mock.MockerFixture, failure: Exception
) -> None:
    mocks = _mock_stream_internals(mocker)
    mocks.session.expert_id = "expert-1"
    mocker.patch(_EXPERT_GATE, new_callable=AsyncMock, side_effect=failure)
    lenient = fastapi.testclient.TestClient(app, raise_server_exceptions=False)

    response = lenient.post(
        "/sessions/sess-1/stream",
        json={"message": "hi", "message_id": "client-click-id"},
    )

    assert response.status_code >= 400
    assert mocks.claims.keys == set()
    mocks.enqueue.assert_not_awaited()


def test_a_turn_for_ottos_own_session_skips_the_expert_gate(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocks = _mock_stream_internals(mocker)
    mocks.session.expert_id = None
    gate = mocker.patch(_EXPERT_GATE, new_callable=AsyncMock)

    response = client.post("/sessions/sess-1/stream", json={"message": "hi"})

    assert response.status_code == 200
    gate.assert_not_awaited()


def test_a_turn_stream_stops_once_the_readers_access_goes(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """A turn's stream holds no locks per frame: it checks the reader's access
    once a second (here far more often) and ends, without the turn's finish,
    once it is gone, even while it waits for the next chunk."""
    _mock_stream_internals(mocker)
    access = {"allowed": True}

    async def has_access(*_args) -> bool:
        return access["allowed"]

    mocker.patch.object(
        chat_routes,
        "credit_db",
        return_value=MagicMock(
            has_live_resource_access=AsyncMock(side_effect=has_access)
        ),
    )
    mocker.patch.object(db_accessors.ChatSessionAccessGuard, "check_interval", 0.01)
    relayed: asyncio.Queue = asyncio.Queue()
    relayed.put_nowait((None, StreamTextDelta(id="t", delta="first")))
    mocker.patch.object(
        chat_routes.stream_registry,
        "subscribe_to_session",
        new_callable=AsyncMock,
        return_value=relayed,
    )
    mocker.patch.object(
        chat_routes.stream_registry, "unsubscribe_from_session", new_callable=AsyncMock
    )
    mocker.patch(
        "backend.copilot.chats.admission.get_global_rate_limits",
        new_callable=AsyncMock,
        return_value=(0, 0, SubscriptionTier.BASIC),
    )
    mocker.patch(
        "backend.copilot.chats.admission.check_rate_limit", new_callable=AsyncMock
    )

    # The test client reads the whole body, so access goes as the first frame
    # is sent rather than when the client reads it. The turn's finish follows
    # later, so a stream that went on would end with it rather than hang.
    sse_frame = chat_routes.stream_registry.sse_frame

    def send_then_lose_access(entry):
        if access["allowed"]:
            access["allowed"] = False
            asyncio.get_running_loop().call_later(
                5.0, relayed.put_nowait, (None, StreamFinish())
            )
        return sse_frame(entry)

    mocker.patch.object(
        chat_routes.stream_registry, "sse_frame", side_effect=send_then_lose_access
    )

    response = fastapi.testclient.TestClient(app).post(
        "/sessions/sess-1/stream", json={"message": "hello"}
    )

    assert response.status_code == 200
    assert "first" in response.text
    assert '"type":"finish"' not in response.text


@pytest.mark.parametrize(
    "method, path, read",
    [
        ("GET", "/sessions/sess-1", "get_chat_messages_paginated"),
        ("GET", "/sessions/sess-1/messages/pending", "peek_pending_messages"),
        ("GET", "/sessions/sess-1/stream", "stream_registry.get_active_session"),
        (
            "GET",
            "/sessions/sess-1/stream?turn=t-1",
            "stream_registry.subscribe_to_turn",
        ),
        (
            "DELETE",
            "/sessions/sess-1/stream",
            "stream_registry.disconnect_all_listeners",
        ),
    ],
)
def test_a_read_refuses_a_reader_who_has_lost_the_chat(
    mocker: pytest_mock.MockerFixture, method: str, path: str, read: str
) -> None:
    """A read holds no locks: it checks first, once, that the reader may still
    see the chat, and reads nothing when they can't."""
    mocker.patch(
        "backend.api.features.chat.routes.get_owned_chat",
        new_callable=AsyncMock,
        return_value=mocker.MagicMock(archived_at=None, is_multiplayer=False),
    )
    mocker.patch.object(
        chat_routes,
        "credit_db",
        return_value=MagicMock(has_live_resource_access=AsyncMock(return_value=False)),
    )
    reader = mocker.patch(
        f"backend.api.features.chat.routes.{read}", new_callable=AsyncMock
    )

    response = client.request(method, path)

    assert response.status_code == 404
    reader.assert_not_awaited()


def test_a_turn_stream_whose_access_cannot_be_confirmed_ends_with_an_error(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """No answer to the stream's access check isn't a "no": the reader hears
    the stream failed, as for any other error, not a quiet end that reads as
    lost access."""
    _mock_stream_internals(mocker)
    mocker.patch.object(
        chat_routes,
        "credit_db",
        return_value=MagicMock(
            has_live_resource_access=AsyncMock(side_effect=ConnectionError("down"))
        ),
    )
    relayed: asyncio.Queue = asyncio.Queue()
    relayed.put_nowait((None, StreamTextDelta(id="t", delta="never sent")))
    mocker.patch.object(
        chat_routes.stream_registry,
        "subscribe_to_session",
        new_callable=AsyncMock,
        return_value=relayed,
    )
    mocker.patch.object(
        chat_routes.stream_registry, "unsubscribe_from_session", new_callable=AsyncMock
    )
    mocker.patch(
        "backend.copilot.chats.admission.get_global_rate_limits",
        new_callable=AsyncMock,
        return_value=(0, 0, SubscriptionTier.BASIC),
    )
    mocker.patch(
        "backend.copilot.chats.admission.check_rate_limit", new_callable=AsyncMock
    )

    response = fastapi.testclient.TestClient(app).post(
        "/sessions/sess-1/stream", json={"message": "hello"}
    )

    assert response.status_code == 200
    assert '"type":"error"' in response.text
    assert '"type":"finish"' in response.text
    assert "never sent" not in response.text


# ─── Onboarding interview turns ───────────────────────────────────────

# The interview's functions, where the pending route and the chat service
# call them.
_ROUTES = "backend.api.features.chat.routes"
_SEND = "backend.copilot.chats.send"
_ADMISSION = "backend.copilot.chats.admission"
_DISPATCH = "backend.copilot.chats.dispatch"


def _interview_charge(mocker: pytest_mock.MockerFixture) -> AsyncMock:
    """The interview's turn budget, charged when a turn is dispatched."""
    return mocker.patch(
        f"{_DISPATCH}.enforce_onboarding_interview_allowance",
        new_callable=AsyncMock,
    )


def test_an_interview_turn_is_admitted_by_the_interview_alone(
    mocker: pytest_mock.MockerFixture, test_user_id: str
) -> None:
    """In place of the paywall and allowance every other turn passes, so the
    interview's one allowance decides its kickoff and all its turns."""
    mocks = _mock_stream_internals(mocker)
    mocks.session.metadata.kind = ONBOARDING_INTERVIEW_KIND
    plan = InterviewTurnPlan(reply=INTERVIEW_TURN_CAP)
    admit = mocker.patch(
        f"{_SEND}.admit_onboarding_interview_turn",
        new_callable=AsyncMock,
        return_value=plan,
    )
    started = mocker.patch(
        f"{_ADMISSION}.record_onboarding_interview_turn_started",
        new_callable=AsyncMock,
    )
    platform_allowance = mocker.patch(
        "backend.copilot.chats.admission.enforce_platform_allowance",
        new_callable=AsyncMock,
    )
    charge = _interview_charge(mocker)

    response = client.post(
        "/sessions/sess-1/stream", json={"message": "Yes, that's right."}
    )

    assert response.status_code == 200
    assert admit.await_args.kwargs == {
        "is_user_message": True,
        "expert_kickoff": False,
        "has_attachments": False,
    }
    mocks.paywall.assert_not_awaited()
    platform_allowance.assert_not_awaited()
    charge.assert_awaited_once_with(test_user_id)
    mocks.enqueue.assert_awaited_once()
    # The goodbye turn is dispatched: its hand-off is lined up behind it.
    started.assert_awaited_once_with(test_user_id, "sess-1", plan)


def test_an_interview_message_queued_behind_the_running_cap_counts_as_started(
    mocker: pytest_mock.MockerFixture, test_user_id: str
) -> None:
    """Queued for a free slot rather than dispatched, the message is in the
    interview all the same, and its message id stays taken."""
    mocks = _mock_stream_internals(mocker)
    mocks.session.metadata.kind = ONBOARDING_INTERVIEW_KIND
    plan = InterviewTurnPlan(reply=3)
    mocker.patch(
        f"{_SEND}.admit_onboarding_interview_turn",
        new_callable=AsyncMock,
        return_value=plan,
    )
    _interview_charge(mocker)
    accepted = mocker.patch(
        f"{_ADMISSION}.typed_message_accepted", new_callable=AsyncMock
    )
    started = mocker.patch(
        f"{_ADMISSION}.record_onboarding_interview_turn_started",
        new_callable=AsyncMock,
    )
    mocks.enqueue.side_effect = ConcurrentTurnLimitError("busy", cap=5)
    queue = mocker.patch.object(
        chat_routes.turn_queue, "try_enqueue_turn", new_callable=AsyncMock
    )

    response = client.post(
        "/sessions/sess-1/stream",
        json={"message": "We bake bread.", "message_id": "client-click-id"},
    )

    assert response.status_code == 200
    queue.assert_awaited_once()
    accepted.assert_awaited_once_with(test_user_id)
    started.assert_awaited_once_with(test_user_id, "sess-1", plan)
    assert list(mocks.claims.values.values()) == ["accepted"]


def test_a_turn_the_interview_refuses_is_never_stored(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocks = _mock_stream_internals(mocker)
    mocks.session.metadata.kind = ONBOARDING_INTERVIEW_KIND
    mocker.patch(
        f"{_SEND}.admit_onboarding_interview_turn",
        new_callable=AsyncMock,
        side_effect=fastapi.HTTPException(status_code=409, detail="closed"),
    )

    response = client.post("/sessions/sess-1/stream", json={"message": "One more?"})

    assert response.status_code == 409
    mocks.enqueue.assert_not_awaited()


def _interview_turn(mocker: pytest_mock.MockerFixture) -> SimpleNamespace:
    mocks = _mock_stream_internals(mocker)
    mocks.session.metadata.kind = ONBOARDING_INTERVIEW_KIND
    mocker.patch(
        f"{_SEND}.admit_onboarding_interview_turn",
        new_callable=AsyncMock,
        return_value=InterviewTurnPlan(reply=3),
    )
    mocker.patch(
        f"{_ADMISSION}.record_onboarding_interview_turn_started",
        new_callable=AsyncMock,
    )
    mocker.patch(
        "backend.copilot.chats.send.is_turn_in_flight",
        new_callable=AsyncMock,
        return_value=False,
    )
    # Accepted when the turn starts, or once the queue keeps the message.
    mocks.accepted = AsyncMock()
    for module in (chat_admission, chat_attempt):
        mocker.patch.object(module, "typed_message_accepted", mocks.accepted)
    return mocks


def test_an_interview_turn_is_charged_just_before_it_is_dispatched(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocks = _interview_turn(mocker)
    order: list[str] = []
    charge = _interview_charge(mocker)
    charge.side_effect = lambda *_: order.append("charge")

    async def dispatch(**_):
        order.append("dispatch")
        return "turn-id-mock"

    mocks.enqueue.side_effect = dispatch

    response = client.post(
        "/sessions/sess-1/stream",
        json={"message": "We bake for cafes.", "message_id": "click-1"},
    )

    assert response.status_code == 200
    assert order == ["charge", "dispatch"]


def test_a_retransmit_of_an_interview_turn_already_taken_costs_nothing(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocks = _interview_turn(mocker)
    charge = _interview_charge(mocker)
    body = {"message": "We bake for cafes.", "message_id": "click-1"}

    assert client.post("/sessions/sess-1/stream", json=body).status_code == 200
    assert client.post("/sessions/sess-1/stream", json=body).status_code == 200

    charge.assert_awaited_once()
    mocks.enqueue.assert_awaited_once()


def test_an_interview_turn_its_budget_refuses_releases_the_send_for_a_retry(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """Refused at the charge: nothing is stored, and the same send can be
    tried again once the budget allows it."""
    mocks = _interview_turn(mocker)
    charge = _interview_charge(mocker)
    charge.side_effect = fastapi.HTTPException(
        status_code=429, detail="You have sent a lot of messages in a short time."
    )
    body = {"message": "We bake for cafes.", "message_id": "click-1"}

    refused = client.post("/sessions/sess-1/stream", json=body)

    assert refused.status_code == 429
    mocks.enqueue.assert_not_awaited()
    assert mocks.claims.keys == set()

    charge.side_effect = None
    assert client.post("/sessions/sess-1/stream", json=body).status_code == 200
    mocks.enqueue.assert_awaited_once()


def test_an_interview_message_supersedes_an_ended_call_once_dispatched(
    mocker: pytest_mock.MockerFixture, test_user_id: str
) -> None:
    """The message is the person's from its dispatch: a voice call of theirs
    that ended before it is outranked then, and not before."""
    mocks = _interview_turn(mocker)
    order: list[str] = []
    charge = _interview_charge(mocker)
    charge.side_effect = lambda *_: order.append("charge")
    mocks.accepted.side_effect = lambda *_: order.append("supersede")

    async def dispatch(**_):
        order.append("dispatch")
        return "turn-id-mock"

    mocks.enqueue.side_effect = dispatch

    response = client.post(
        "/sessions/sess-1/stream", json={"message": "We bake for cafes."}
    )

    assert response.status_code == 200
    assert order == ["charge", "dispatch", "supersede"]
    mocks.accepted.assert_awaited_once_with(test_user_id)


def test_an_interview_message_its_budget_refuses_supersedes_nothing(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocks = _interview_turn(mocker)
    charge = _interview_charge(mocker)
    charge.side_effect = fastapi.HTTPException(
        status_code=429, detail="You have sent a lot of messages in a short time."
    )

    response = client.post(
        "/sessions/sess-1/stream", json={"message": "We bake for cafes."}
    )

    assert response.status_code == 429
    mocks.enqueue.assert_not_awaited()
    mocks.accepted.assert_not_awaited()


def _interview_follow_up(
    mocker: pytest_mock.MockerFixture, *, call_count: int = 1
) -> SimpleNamespace:
    session = _mock_stream_queue_internals(mocker, call_count=call_count)
    session.metadata.kind = ONBOARDING_INTERVIEW_KIND
    session.metadata.llm_auth_provider = "platform"
    mocker.patch(
        f"{_ROUTES}.admit_onboarding_interview_turn",
        new_callable=AsyncMock,
        return_value=InterviewTurnPlan(reply=3),
    )
    mocker.patch(
        "backend.api.features.chat.admission.enforce_entitlement",
        new_callable=AsyncMock,
    )
    return SimpleNamespace(
        session=session,
        accepted=mocker.patch(
            f"{_ROUTES}.typed_message_accepted", new_callable=AsyncMock
        ),
    )


def test_a_follow_up_queued_in_an_interview_supersedes_an_ended_call(
    mocker: pytest_mock.MockerFixture, test_user_id: str
) -> None:
    mocks = _interview_follow_up(mocker)

    response = client.post(
        "/sessions/sess-1/messages/pending", json={"message": "And weddings."}
    )

    assert response.status_code == 200
    mocks.accepted.assert_awaited_once_with(test_user_id)


def _interview_message(
    mocker: pytest_mock.MockerFixture, endpoint: str, org_id: str
) -> SimpleNamespace:
    """An interview turn sent to *endpoint* in *org_id*: a new turn on
    ``stream``, one queued behind the running turn on ``messages/pending``.
    ``taken`` is what admitting it calls."""
    if endpoint == "stream":
        mocks = _interview_turn(mocker)
        _interview_charge(mocker)
        mocks.session.organization_id = org_id
        return SimpleNamespace(taken=mocks.enqueue)
    mocks = _interview_follow_up(mocker)
    mocks.session.organization_id = org_id
    return SimpleNamespace(taken=mocks.accepted)


@pytest.mark.parametrize("endpoint", ["stream", "messages/pending"])
def test_an_interview_turn_is_refused_once_its_org_plan_ended(
    mocker: pytest_mock.MockerFixture, ended_org_plan: str, endpoint: str
) -> None:
    """An interview needs no plan, but an organization whose plan has ended
    is read-only whatever the turn: refused as every other turn there is."""
    mocks = _interview_message(mocker, endpoint, ended_org_plan)

    with pytest.raises(UserPaywalledError) as refused:
        client.post(f"/sessions/sess-1/{endpoint}", json={"message": "We bake."})

    assert str(refused.value) == paywall_message(
        "org_plan_ended", "send messages", renewal="Ask its owner to renew it."
    )
    mocks.taken.assert_not_awaited()


@pytest.mark.parametrize("endpoint", ["stream", "messages/pending"])
def test_an_interview_turn_in_the_personal_org_needs_no_plan(
    mocker: pytest_mock.MockerFixture, ended_org_plan: str, endpoint: str
) -> None:
    mocks = _interview_message(mocker, endpoint, "personal-org")

    response = client.post(f"/sessions/sess-1/{endpoint}", json={"message": "We bake."})

    assert response.status_code == 200
    mocks.taken.assert_awaited_once()


def _interview_send_behind_a_running_turn(
    mocker: pytest_mock.MockerFixture,
) -> SimpleNamespace:
    mocks = _interview_turn(mocker)
    mocker.patch(
        "backend.copilot.chats.send.is_turn_in_flight",
        new_callable=AsyncMock,
        return_value=True,
    )
    mocks.queue_pending = mocker.patch(
        "backend.copilot.chats.attempt.queue_pending_for_http",
        side_effect=_queue_that_keeps_the_message,
    )
    return mocks


async def _queue_that_keeps_the_message(**kwargs) -> None:
    """The queue as it answers a message it kept: it tells the caller."""
    if kwargs["on_queued"] is not None:
        await kwargs["on_queued"]()


def test_an_interview_send_queued_behind_a_running_turn_supersedes_an_ended_call(
    mocker: pytest_mock.MockerFixture, test_user_id: str
) -> None:
    mocks = _interview_send_behind_a_running_turn(mocker)

    response = client.post("/sessions/sess-1/stream", json={"message": "And weddings."})

    assert response.status_code == 200
    mocks.queue_pending.assert_awaited_once()
    mocks.accepted.assert_awaited_once_with(test_user_id)
    mocks.enqueue.assert_not_awaited()


def test_an_ordinary_send_queued_behind_a_running_turn_supersedes_nothing(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocks = _mock_stream_internals(mocker)
    mocker.patch(
        "backend.copilot.chats.send.is_turn_in_flight",
        new_callable=AsyncMock,
        return_value=True,
    )
    queue_pending = mocker.patch(
        "backend.copilot.chats.attempt.queue_pending_for_http",
        side_effect=_queue_that_keeps_the_message,
    )
    accepted = AsyncMock()
    for module in (chat_admission, chat_attempt):
        mocker.patch.object(module, "typed_message_accepted", accepted)

    response = client.post("/sessions/sess-1/stream", json={"message": "And weddings."})

    assert response.status_code == 200
    queue_pending.assert_awaited_once()
    assert queue_pending.await_args.kwargs["on_queued"] is None
    accepted.assert_not_awaited()
    mocks.enqueue.assert_not_awaited()


def test_a_follow_up_kept_past_the_rate_cap_supersedes_an_ended_call(
    mocker: pytest_mock.MockerFixture, test_user_id: str
) -> None:
    """The rate cap's 429 keeps the message in the queue, so it is in the
    interview all the same."""
    from backend.copilot.pending_message_helpers import PENDING_CALL_LIMIT

    mocks = _interview_follow_up(mocker, call_count=PENDING_CALL_LIMIT + 1)

    response = client.post(
        "/sessions/sess-1/messages/pending", json={"message": "And weddings."}
    )

    assert response.status_code == 429
    mocks.accepted.assert_awaited_once_with(test_user_id)


def test_attachments_in_an_interview_go_to_the_interview_s_admission(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocks = _mock_stream_internals(mocker)
    mocks.session.metadata.kind = ONBOARDING_INTERVIEW_KIND
    admit = mocker.patch(
        f"{_SEND}.admit_onboarding_interview_turn",
        new_callable=AsyncMock,
        side_effect=fastapi.HTTPException(status_code=422, detail="no files"),
    )

    response = client.post(
        "/sessions/sess-1/stream",
        json={"message": "Here's my menu.", "file_ids": ["f-1"]},
    )

    assert response.status_code == 422
    assert admit.await_args.kwargs["has_attachments"] is True
    mocks.enqueue.assert_not_awaited()


def test_a_follow_up_queued_in_an_interview_is_admitted_by_the_interview(
    mocker: pytest_mock.MockerFixture,
) -> None:
    session = _mock_stream_queue_internals(mocker)
    session.metadata.kind = ONBOARDING_INTERVIEW_KIND
    session.metadata.llm_auth_provider = "platform"
    admit = mocker.patch(
        f"{_ROUTES}.admit_onboarding_interview_turn",
        new_callable=AsyncMock,
        return_value=InterviewTurnPlan(reply=3),
    )
    paywall = mocker.patch(
        "backend.api.features.chat.admission.enforce_entitlement",
        new_callable=AsyncMock,
    )

    charge = _interview_charge(mocker)
    # The pending route stays in routes.py, which charges no interview today;
    # watching the name there too catches a charge added to it later.
    route_charge = mocker.patch.object(
        chat_routes,
        "enforce_onboarding_interview_allowance",
        new_callable=AsyncMock,
        create=True,
    )

    response = client.post(
        "/sessions/sess-1/messages/pending", json={"message": "And weddings."}
    )

    assert response.status_code == 200
    assert admit.await_args.kwargs == {"has_attachments": False}
    paywall.assert_not_awaited()
    # It rides the running turn and starts nothing, so it costs nothing.
    charge.assert_not_awaited()
    route_charge.assert_not_awaited()


def test_an_interview_turn_ignores_the_request_s_model_voice_and_approval_mode(
    mocker: pytest_mock.MockerFixture, test_user_id: str
) -> None:
    """Before the plan step nobody picks a costlier model, and the typed
    interview keeps its own style: the switches a request can carry are not
    the interview's to change."""
    mocks = _mock_stream_internals(mocker)
    mocks.session.metadata.kind = ONBOARDING_INTERVIEW_KIND
    mocker.patch(
        f"{_SEND}.admit_onboarding_interview_turn",
        new_callable=AsyncMock,
        return_value=InterviewTurnPlan(reply=3),
    )
    mocker.patch(
        f"{_ADMISSION}.record_onboarding_interview_turn_started",
        new_callable=AsyncMock,
    )
    _interview_charge(mocker)
    entitled = mocker.patch(
        "backend.copilot.chats.admission.advanced_tier_entitled",
        new_callable=AsyncMock,
        return_value=False,
    )
    apply_mode = mocker.patch(
        "backend.copilot.chats.admission.apply_autopilot_mode",
        new_callable=AsyncMock,
    )

    response = client.post(
        "/sessions/sess-1/stream",
        json={
            "message": "We use Gmail.",
            "model": "advanced",
            "voice": True,
            "autopilot_mode": "unsupervised",
        },
    )

    # Not refused for the Advanced tier: the tier never reaches the turn.
    assert response.status_code == 200
    entitled.assert_not_awaited()
    apply_mode.assert_awaited_once_with(mocks.session, test_user_id, None)
    sent = mocks.enqueue.await_args.kwargs
    assert sent["model"] is None
    assert sent["voice"] is False
    assert sent["message"] == "We use Gmail."


def test_an_interview_turn_takes_no_page_context(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocks = _mock_stream_internals(mocker)
    mocks.session.metadata.kind = ONBOARDING_INTERVIEW_KIND
    mocker.patch(
        f"{_SEND}.admit_onboarding_interview_turn",
        new_callable=AsyncMock,
        return_value=InterviewTurnPlan(reply=3),
    )
    mocker.patch(
        f"{_ADMISSION}.record_onboarding_interview_turn_started",
        new_callable=AsyncMock,
    )
    _interview_charge(mocker)

    response = client.post(
        "/sessions/sess-1/stream",
        json={
            "message": "We use Gmail.",
            "context": {"url": "https://page.example.com", "content": "Page text"},
        },
    )

    assert response.status_code == 200
    assert mocks.enqueue.await_args.kwargs["context"] is None


def test_a_follow_up_queued_in_an_interview_takes_no_page_context(
    mocker: pytest_mock.MockerFixture,
) -> None:
    session = _mock_stream_queue_internals(mocker)
    session.metadata.kind = ONBOARDING_INTERVIEW_KIND
    session.metadata.llm_auth_provider = "platform"
    mocker.patch(
        f"{_ROUTES}.admit_onboarding_interview_turn",
        new_callable=AsyncMock,
        return_value=InterviewTurnPlan(reply=3),
    )
    _interview_charge(mocker)
    queue = mocker.patch(
        f"{_ROUTES}.queue_pending_for_http",
        new_callable=AsyncMock,
        return_value={
            "buffer_length": 1,
            "max_buffer_length": 10,
            "turn_in_flight": True,
        },
    )

    response = client.post(
        "/sessions/sess-1/messages/pending",
        json={
            "message": "And weddings.",
            "context": {"url": "https://page.example.com", "content": "Page text"},
        },
    )

    assert response.status_code == 200
    assert queue.await_args.kwargs["context"] is None


def test_an_ordinary_chat_still_takes_the_request_s_switches(
    mocker: pytest_mock.MockerFixture, test_user_id: str
) -> None:
    mocks = _mock_stream_internals(mocker)
    mocker.patch(
        "backend.copilot.chats.admission.advanced_tier_entitled",
        new_callable=AsyncMock,
        return_value=True,
    )
    apply_mode = mocker.patch(
        "backend.copilot.chats.admission.apply_autopilot_mode",
        new_callable=AsyncMock,
    )

    response = client.post(
        "/sessions/sess-1/stream",
        json={"message": "Hi.", "model": "advanced", "autopilot_mode": "auto"},
    )

    assert response.status_code == 200
    apply_mode.assert_awaited_once_with(mocks.session, test_user_id, "auto")
    assert mocks.enqueue.await_args.kwargs["model"] == "advanced"
