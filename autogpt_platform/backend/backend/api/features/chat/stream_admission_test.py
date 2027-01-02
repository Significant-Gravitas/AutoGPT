"""The admission checklist of ``POST /sessions/{session_id}/stream``.

Each test pins one check or branch the web chat's send path takes: a refusal
with its exact status, body and headers, or where an admitted message goes (a
new turn, a follow-up to the running turn, or the queue behind the running-turn
cap) and what that carries. The route's other tests (``routes_test.py``,
``trial_admission_test.py``, ``stop_then_send_test.py``) pin the rest of the
list; this file adds the rows they leave open.

Requests go through the real route, with the app's own exception handlers.
Only what the send path reads or writes outside the process is stubbed, each
where the send path looks it up: ``_SEND_PATH`` names that module for every
name these tests patch by name.
"""

import asyncio
import json
import time
from datetime import UTC, datetime
from types import ModuleType
from unittest.mock import AsyncMock, MagicMock

import fastapi
import fastapi.testclient
import pytest
import pytest_mock
from autogpt_libs.auth.dependencies import get_request_context
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from autogpt_libs.auth.models import RequestContext
from prisma.enums import SubscriptionTier

from backend.api.features.chat import routes as chat_routes
from backend.api.features.experts import experts_db
from backend.api.utils.exceptions import add_exception_handlers
from backend.copilot import pending_message_helpers
from backend.copilot import pending_messages as pending_messages_module
from backend.copilot import stream_registry, turn_queue
from backend.copilot.active_turns import (
    ConcurrentTurnLimitError,
    ExpertAdmitLockTimeout,
    SessionNotIdle,
    get_inflight_turn_limit,
    inflight_turn_limit_message,
)
from backend.copilot.chats import admission as chat_admission
from backend.copilot.chats import attempt as chat_attempt
from backend.copilot.chats import dispatch as chat_dispatch
from backend.copilot.chats import send as chat_send
from backend.copilot.chats import sessions as chat_sessions
from backend.copilot.expert_kickoff import scoped_client_message_id
from backend.copilot.model import (
    ChatSessionInfo,
    ChatSessionMetadata,
    LocalExecutionTargetMetadata,
)
from backend.copilot.pending_message_helpers import (
    PENDING_CALL_LIMIT,
    StreamRegistryUnavailable,
)
from backend.copilot.pending_message_receipts import PendingMessageReceiptUnavailable
from backend.copilot.permissions import CopilotPermissions
from backend.copilot.rate_limit import RateLimitExceeded, RateLimitUnavailable
from backend.copilot.response_model import (
    StreamError,
    StreamFinish,
    StreamHeartbeat,
    StreamStatus,
    StreamTextDelta,
)
from backend.copilot.session_permissions import BUILDER_BLOCKED_TOOLS
from backend.data.redis_helpers import RedisListCapacityExceeded
from backend.integrations.codex.access import CODEX_MINIMUM_PLAN_ERROR
from backend.util.entitlements import Entitlement, EntitlementRequiredError

CHAT_ID = "chat-1"
STREAM = f"/sessions/{CHAT_ID}/stream"

# Where the send path looks up each name these tests patch by name.
_SEND_PATH: dict[str, ModuleType] = {
    "advanced_tier_entitled": chat_admission,
    "cancel_resume_at_reset_in_background": chat_dispatch,
    "chat_message_has_assistant_reply": chat_admission,
    "check_rate_limit": chat_admission,
    "get_chat_session_metadata": chat_sessions,
    "get_global_rate_limits": chat_admission,
    "has_live_resource_access": chat_sessions,
    "is_feature_enabled": chat_admission,
    "is_turn_in_flight": chat_send,
    "pending_message_was_received": chat_send,
    "queue_pending_for_http": chat_attempt,
    "resolve_attachable_workspace_folders": chat_send,
    "resolve_attachments_for_http": chat_send,
    "schedule_chat_turn": chat_dispatch,
    "update_session_autopilot_mode": chat_admission,
    "wait_for_next_turn": chat_dispatch,
    "wait_for_stopped_turn": chat_send,
}

app = fastapi.FastAPI()
add_exception_handlers(app)
app.include_router(chat_routes.router)
client = fastapi.testclient.TestClient(app)


@pytest.fixture(scope="session", autouse=True)
def graph_cleanup():
    """These tests stub the services at their edges and create no graphs."""
    yield


# The turn's stream checks its reader for as long as it runs; here they may.
pytestmark = pytest.mark.usefixtures("chat_access_holds")


@pytest.fixture(autouse=True)
def signed_in(mock_jwt_user, test_user_id: str):
    app.dependency_overrides[get_jwt_payload] = mock_jwt_user["get_jwt_payload"]
    # Sent from the chat's own workspace.
    _request_from(test_user_id, "org-chat", "team-chat")
    yield
    app.dependency_overrides.clear()


def _request_from(user_id: str, org_id: str, team_id: str | None) -> None:
    """Requests act in organization *org_id*: in its team *team_id*, or at
    its home when that is None."""
    app.dependency_overrides[get_request_context] = lambda: RequestContext(
        user_id=user_id,
        org_id=org_id,
        team_id=team_id,
        is_org_owner=True,
        is_org_admin=True,
        is_org_billing_manager=False,
        is_team_admin=True,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )


def _patch(mocker: pytest_mock.MockerFixture, name: str, new: object):
    return mocker.patch.object(_SEND_PATH[name], name, new=new)


class _ClaimRedis:
    """The client-message claim's keys: SET NX, GET and compare-and-set."""

    def __init__(self) -> None:
        self.values: dict[str, str] = {}

    async def set(self, key: str, value: str, nx: bool = False, ex: int = 0):
        if nx and key in self.values:
            return None
        self.values[key] = value
        return True

    async def get(self, key: str) -> str | None:
        return self.values.get(key)

    async def eval(self, script, numkeys, key, expected, new, *_args) -> int:
        current = self.values.get(key)
        if current not in (expected, None):
            return 0
        if new:
            self.values[key] = new
        else:
            self.values.pop(key, None)
        return 1


class _World:
    """A user's chat and everything the send path reads outside the process."""

    def __init__(self, mocker: pytest_mock.MockerFixture, user_id: str) -> None:
        now = datetime.now(UTC)
        self.user_id = user_id
        self.chat: ChatSessionInfo | None = ChatSessionInfo(
            session_id=CHAT_ID,
            user_id=user_id,
            usage=[],
            started_at=now,
            updated_at=now,
            metadata=ChatSessionMetadata(origin="interactive"),
            organization_id="org-chat",
            team_id="team-chat",
        )
        # Someone else the chat's creator added, when it is multiplayer.
        self.participants: set[str] = set()
        self.lookup = _patch(
            mocker, "get_chat_session_metadata", AsyncMock(side_effect=self._lookup)
        )
        self.live_access = _patch(
            mocker, "has_live_resource_access", AsyncMock(return_value=True)
        )
        self.owns_expert = mocker.patch.object(
            experts_db, "owns_active_expert", new=AsyncMock(return_value=True)
        )
        self.in_flight = _patch(
            mocker, "is_turn_in_flight", AsyncMock(return_value=False)
        )
        self.received = _patch(
            mocker, "pending_message_was_received", AsyncMock(return_value=False)
        )
        self.reply_status = _patch(
            mocker, "chat_message_has_assistant_reply", AsyncMock(return_value=None)
        )
        self.limits = _patch(
            mocker,
            "get_global_rate_limits",
            AsyncMock(return_value=(1_000_000, 5_000_000, SubscriptionTier.PRO)),
        )
        self.allowance = _patch(mocker, "check_rate_limit", AsyncMock())
        self.schedule = _patch(
            mocker, "schedule_chat_turn", AsyncMock(return_value="turn-1")
        )
        self.resume = _patch(
            mocker, "cancel_resume_at_reset_in_background", MagicMock()
        )
        self.briefing = mocker.patch(
            "backend.copilot.briefing.scheduling.ensure_morning_briefing_scheduled",
            new=AsyncMock(),
        )
        self.publish = mocker.patch.object(
            stream_registry, "publish_chunk", new=AsyncMock()
        )
        self.subscribe = mocker.patch.object(
            stream_registry, "subscribe_to_session", new=AsyncMock(return_value=None)
        )
        self.unsubscribe = mocker.patch.object(
            stream_registry, "unsubscribe_from_session", new=AsyncMock()
        )
        self.queue_behind_cap = mocker.patch.object(
            turn_queue, "try_enqueue_turn", new=AsyncMock()
        )
        # The running turn's meta: none, so no Stop holds the chat.
        mocker.patch.object(
            pending_message_helpers,
            "get_active_session_meta",
            new=AsyncMock(return_value=None),
        )
        # The follow-up queue's own Redis: the push and the per-user call count.
        self.push = mocker.patch.object(
            pending_message_helpers,
            "push_pending_message_if_session_running",
            new=AsyncMock(return_value=1),
        )
        # The queue's own check that the sender may still use the chat.
        mocker.patch.object(
            pending_message_helpers,
            "credit_db",
            return_value=MagicMock(
                has_live_resource_access=AsyncMock(return_value=True)
            ),
        )
        mocker.patch.object(
            pending_message_helpers, "require_exact_chat_session_scope", AsyncMock()
        )
        self.follow_up_calls = mocker.patch.object(
            pending_message_helpers, "incr_with_ttl", new=AsyncMock(return_value=1)
        )
        mocker.patch.object(
            pending_message_helpers,
            "get_redis_async",
            new=AsyncMock(return_value=MagicMock()),
        )
        self.claims = _ClaimRedis()
        mocker.patch.object(
            pending_messages_module,
            "get_redis_async",
            new=AsyncMock(return_value=self.claims),
        )

    async def _lookup(
        self, session_id: str, user_id: str | None = None, *, participants=False
    ):
        if session_id != CHAT_ID or self.chat is None:
            return None
        if user_id == self.chat.user_id or (
            participants and user_id in self.participants
        ):
            return self.chat
        return None

    def shared_by(self, creator: str) -> None:
        """Make the chat *creator*'s multiplayer chat, with the user in it."""
        assert self.chat is not None
        self.chat.user_id = creator
        self.chat.is_multiplayer = True
        self.participants.add(self.user_id)


@pytest.fixture
def world(mocker: pytest_mock.MockerFixture, test_user_id: str) -> _World:
    return _World(mocker, test_user_id)


def _events(response) -> list[str]:
    """The ``type`` of each data frame, then ``[DONE]``."""
    types = []
    for line in response.text.splitlines():
        if not line.startswith("data: "):
            continue
        payload = line.removeprefix("data: ")
        types.append(payload if payload == "[DONE]" else json.loads(payload)["type"])
    return types


def _handled(detail: str) -> dict[str, str]:
    """The body the app's exception handlers give a refusal of the client's."""
    return {
        "message": f"Failed to process POST {STREAM}",
        "detail": detail,
        "hint": "Adjust the request and retry.",
    }


# ─── Signed in ──────────────────────────────────────────────────────────


def test_a_send_without_a_sign_in_is_refused(world: _World) -> None:
    app.dependency_overrides.clear()

    response = client.post(STREAM, json={"message": "hello"})

    assert response.status_code == 401
    world.lookup.assert_not_awaited()
    world.schedule.assert_not_awaited()


# ─── Refusals: exact status, body and headers, and nothing started ──────


def _unknown_chat(world: _World, mocker) -> dict:
    world.chat = None
    return {"message": "hello"}


def _archived_chat(world: _World, mocker) -> dict:
    assert world.chat is not None
    world.chat.expert_id = "expert-1"
    world.chat.archived_at = datetime.now(UTC)
    return {"message": "hello"}


def _fired_expert(world: _World, mocker) -> dict:
    assert world.chat is not None
    world.chat.expert_id = "expert-1"
    world.owns_expert.return_value = False
    return {"message": "hello"}


def _nothing_of_the_users_own(world: _World, mocker) -> dict:
    return {"message": "<user_context>\nA note.\n</user_context>"}


def _kickoff_on_a_plain_chat(world: _World, mocker) -> dict:
    return {"message": "You were just hired.", "expert_kickoff": True}


def _kickoff_while_a_turn_runs(world: _World, mocker) -> dict:
    assert world.chat is not None
    world.chat.expert_id = "expert-1"
    world.in_flight.return_value = True
    return {"message": "You were just hired.", "expert_kickoff": True}


def _codex_without_its_plan(world: _World, mocker) -> dict:
    _codex_chat(world)
    mocker.patch(
        "backend.integrations.codex.access.require_entitlement",
        new=AsyncMock(
            side_effect=EntitlementRequiredError(
                Entitlement.CODEX_SUBSCRIPTION_TRANSPORT, SubscriptionTier.MAX
            )
        ),
    )
    return {"message": "hello"}


def _codex_plan_unknown(world: _World, mocker) -> dict:
    _codex_chat(world)
    mocker.patch(
        "backend.integrations.codex.access.require_entitlement",
        new=AsyncMock(side_effect=ConnectionError("billing down")),
    )
    return {"message": "hello"}


def _codex_chat(world: _World) -> None:
    assert world.chat is not None
    world.chat.metadata.llm_auth_provider = "codex"
    world.chat.metadata.llm_credential_id = "cred-codex"


def _receipts_unreadable(world: _World, mocker) -> dict:
    world.received.side_effect = PendingMessageReceiptUnavailable()
    return {"message": "hello"}


def _running_turn_unreadable(world: _World, mocker) -> dict:
    world.in_flight.side_effect = StreamRegistryUnavailable()
    return {"message": "hello"}


def _allowance_unreadable(world: _World, mocker) -> dict:
    world.allowance.side_effect = RateLimitUnavailable()
    return {"message": "hello"}


def _follow_up_buffer_full(world: _World, mocker) -> dict:
    world.in_flight.return_value = True
    world.push.side_effect = RedisListCapacityExceeded()
    return {"message": "And example.org?"}


def _follow_ups_too_often(world: _World, mocker) -> dict:
    world.in_flight.return_value = True
    world.follow_up_calls.return_value = PENDING_CALL_LIMIT + 1
    return {"message": "And example.org?"}


def _copy_of_a_send_still_being_scheduled(world: _World, mocker) -> dict:
    mocker.patch.object(pending_messages_module, "_CLIENT_MESSAGE_WAIT_SECONDS", 0.05)
    scoped = scoped_client_message_id(world.user_id, CHAT_ID, "click-1")
    key = pending_messages_module._client_message_key(CHAT_ID, scoped)
    world.claims.values[key] = "reserved:the-first-copy"
    return {"message": "hello", "message_id": "click-1"}


def _another_reply_started(world: _World, mocker) -> dict:
    world.schedule.side_effect = SessionNotIdle(CHAT_ID)
    return {"message": "hello"}


def _expert_starting_another_turn(world: _World, mocker) -> dict:
    world.schedule.side_effect = ExpertAdmitLockTimeout("Try again in a moment.")
    world.queue_behind_cap.side_effect = AssertionError("queued")
    return {"message": "hello"}


def _too_many_tasks(world: _World, mocker) -> dict:
    world.schedule.side_effect = ConcurrentTurnLimitError("busy", cap=5)
    world.queue_behind_cap.side_effect = turn_queue.InflightCapExceeded(used=15, cap=15)
    return {"message": "hello"}


def _chat_of_another_organization(world: _World, mocker) -> dict:
    _request_from(world.user_id, "org-other", None)
    return {"message": "hello"}


def _chat_of_another_team(world: _World, mocker) -> dict:
    _request_from(world.user_id, "org-chat", "team-other")
    return {"message": "hello"}


def _chat_in_a_team_the_sender_left(world: _World, mocker) -> dict:
    # From the organization's home, which reaches its teams' chats, by someone
    # no longer allowed to run things in the chat's team.
    _request_from(world.user_id, "org-chat", None)
    world.live_access.return_value = False
    return {"message": "hello"}


def _someone_elses_turn_runs(world: _World, mocker) -> dict:
    world.shared_by("the-creator")
    world.in_flight.return_value = True
    mocker.patch.object(
        stream_registry,
        "get_active_session",
        new=AsyncMock(return_value=(MagicMock(sender_id="the-creator"), None)),
    )
    return {"message": "And example.org?"}


def _at_the_creators_running_cap(world: _World, mocker) -> dict:
    world.shared_by("the-creator")
    world.schedule.side_effect = ConcurrentTurnLimitError("busy", cap=5)
    # The queue promotes a turn into its own sender's chats only.
    world.queue_behind_cap.side_effect = AssertionError("queued")
    return {"message": "hello"}


_DEGRADED = {"detail": "Chat service degraded, retry shortly"}


@pytest.mark.parametrize(
    ("arrange", "status", "body", "headers"),
    [
        (_unknown_chat, 404, _handled(f"Session {CHAT_ID} not found."), {}),
        (
            _chat_of_another_organization,
            404,
            _handled(f"Session {CHAT_ID} not found."),
            {},
        ),
        (_chat_of_another_team, 404, _handled(f"Session {CHAT_ID} not found."), {}),
        (
            _chat_in_a_team_the_sender_left,
            404,
            _handled(f"Session {CHAT_ID} not found."),
            {},
        ),
        (
            _someone_elses_turn_runs,
            409,
            {
                "detail": "Otto is still answering someone else in this chat. "
                "Send this again once that reply finishes."
            },
            {},
        ),
        (
            _at_the_creators_running_cap,
            429,
            {
                "detail": "The person who started this chat has too many chats "
                "running right now. Send this again in a moment."
            },
            {},
        ),
        (_archived_chat, 404, _handled(f"Session {CHAT_ID} not found."), {}),
        (_fired_expert, 404, {"detail": "Expert not found"}, {}),
        (_nothing_of_the_users_own, 422, {"detail": "The message is empty."}, {}),
        (
            _kickoff_on_a_plain_chat,
            422,
            {"detail": "expert_kickoff requires an expert-scoped session"},
            {},
        ),
        (
            _kickoff_while_a_turn_runs,
            409,
            {"detail": "expert kickoff requires an idle session"},
            {},
        ),
        (_codex_without_its_plan, 402, {"detail": CODEX_MINIMUM_PLAN_ERROR}, {}),
        (
            _codex_plan_unknown,
            503,
            {"detail": "Subscription state temporarily unavailable, retry shortly."},
            {"Retry-After": "30"},
        ),
        (_receipts_unreadable, 503, _DEGRADED, {"Retry-After": "30"}),
        (_running_turn_unreadable, 503, _DEGRADED, {"Retry-After": "30"}),
        (
            _allowance_unreadable,
            503,
            {"detail": "Rate limit service degraded, retry shortly"},
            {"Retry-After": "30"},
        ),
        (
            _follow_up_buffer_full,
            429,
            {
                "detail": "Pending message buffer is full. "
                "Retry after messages are delivered."
            },
            {"Retry-After": "5", "X-Error-Code": "pending_buffer_full"},
        ),
        (
            _follow_ups_too_often,
            429,
            {
                "detail": "Too many queued message requests this minute: limit "
                f"is {PENDING_CALL_LIMIT} per 60s across all sessions"
            },
            {},
        ),
        (
            _copy_of_a_send_still_being_scheduled,
            503,
            {"detail": "Your message is still being sent, retry shortly"},
            {"Retry-After": "5"},
        ),
        (
            _another_reply_started,
            409,
            {
                "detail": "Another reply started while this message was being "
                "sent. Please send this message again."
            },
            {},
        ),
        (
            _expert_starting_another_turn,
            409,
            {"detail": "Try again in a moment."},
            {},
        ),
        (
            _too_many_tasks,
            429,
            {"detail": inflight_turn_limit_message(get_inflight_turn_limit())},
            {},
        ),
    ],
    ids=lambda value: getattr(value, "__name__", "").lstrip("_") or None,
)
def test_a_refused_send_gets_its_exact_answer_and_opens_no_turn(
    world: _World,
    mocker: pytest_mock.MockerFixture,
    arrange,
    status: int,
    body: dict,
    headers: dict[str, str],
) -> None:
    request = arrange(world, mocker)

    response = client.post(STREAM, json=request)

    assert response.status_code == status
    assert response.json() == body
    for name, value in headers.items():
        assert response.headers.get(name) == value
    # A turn that starts always says so on its stream first.
    world.publish.assert_not_awaited()
    world.subscribe.assert_not_awaited()


def test_a_user_without_a_plan_is_refused_at_the_paywall(
    world: _World, paywalled_user: str
) -> None:
    response = client.post(STREAM, json={"message": "hello"})

    assert response.status_code == 402
    assert response.json() == _handled(
        "A subscription is required to use this feature. Upgrade to continue."
    )
    world.schedule.assert_not_awaited()


# ─── Where each chat's turn is billed ───────────────────────────────────


def test_a_microsoft_365_copilot_chat_is_held_to_none_of_our_plan_checks(
    world: _World, mocker: pytest_mock.MockerFixture, paywalled_user: str
) -> None:
    """Microsoft bills its own turns: no paywall, Codex plan or allowance."""
    assert world.chat is not None
    world.chat.metadata.llm_auth_provider = "microsoft_365_copilot"
    world.chat.metadata.llm_credential_id = "cred-msft"
    codex_plan = mocker.patch(
        "backend.integrations.codex.access.require_entitlement",
        new=AsyncMock(side_effect=AssertionError("not a Codex chat")),
    )
    world.allowance.side_effect = RateLimitExceeded("daily", datetime.now(UTC))

    response = client.post(STREAM, json={"message": "hello"})

    assert response.status_code == 200
    codex_plan.assert_not_awaited()
    world.allowance.assert_not_awaited()
    world.schedule.assert_awaited_once()


def test_a_codex_chat_with_its_plan_is_not_held_to_the_platform_allowance(
    world: _World, mocker: pytest_mock.MockerFixture
) -> None:
    _codex_chat(world)
    codex_plan = mocker.patch(
        "backend.integrations.codex.access.require_entitlement", new=AsyncMock()
    )

    response = client.post(STREAM, json={"message": "hello"})

    assert response.status_code == 200
    codex_plan.assert_awaited_once_with(
        world.user_id, Entitlement.CODEX_SUBSCRIPTION_TRANSPORT
    )
    world.allowance.assert_not_awaited()
    world.schedule.assert_awaited_once()


def test_a_follow_up_is_not_held_to_the_platform_allowance(world: _World) -> None:
    """The allowance is for a turn about to start; a follow-up rides one."""
    world.in_flight.return_value = True
    world.allowance.side_effect = RateLimitExceeded("daily", datetime.now(UTC))

    response = client.post(STREAM, json={"message": "And example.org?"})

    assert response.status_code == 200
    assert "data-follow-up-queued" in _events(response)
    world.allowance.assert_not_awaited()
    world.push.assert_awaited_once()


def test_the_standard_tier_is_open_to_everyone(
    world: _World, mocker: pytest_mock.MockerFixture
) -> None:
    entitled = _patch(mocker, "advanced_tier_entitled", AsyncMock(return_value=False))

    response = client.post(STREAM, json={"message": "hello", "model": "standard"})

    assert response.status_code == 200
    entitled.assert_not_awaited()
    assert world.schedule.await_args.kwargs["model"] == "standard"


# ─── The chat's approval mode ───────────────────────────────────────────


def test_a_mode_picked_with_a_message_is_stored_before_its_turn_starts(
    world: _World, mocker: pytest_mock.MockerFixture
) -> None:
    order: list[str] = []
    _patch(mocker, "is_feature_enabled", AsyncMock(return_value=True))
    store = _patch(
        mocker,
        "update_session_autopilot_mode",
        AsyncMock(side_effect=lambda *_: order.append("store") or True),
    )
    world.schedule.side_effect = lambda **_: order.append("turn") or "turn-1"

    response = client.post(STREAM, json={"message": "hello", "autopilot_mode": "auto"})

    assert response.status_code == 200
    store.assert_awaited_once_with(CHAT_ID, world.user_id, "auto")
    assert order == ["store", "turn"]


# ─── The morning briefing ───────────────────────────────────────────────


@pytest.mark.parametrize(
    ("arrange", "status", "registered"),
    [
        (lambda world: None, 200, True),
        (
            lambda world: setattr(
                world.allowance,
                "side_effect",
                RateLimitExceeded("daily", datetime.now(UTC)),
            ),
            429,
            True,
        ),
        (lambda world: _fired_expert(world, None), 404, False),
    ],
    ids=["admitted", "refused_after_the_plan_checks_start", "refused_chat"],
)
def test_a_send_past_its_chat_and_tier_checks_registers_the_morning_briefing(
    world: _World, arrange, status: int, registered: bool
) -> None:
    arrange(world)

    response = client.post(STREAM, json={"message": "hello"})

    assert response.status_code == status
    if registered:
        world.briefing.assert_called_once_with(world.user_id)
    else:
        world.briefing.assert_not_called()


# ─── Whose turn it is ───────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("chat_team", "request_team"),
    [
        ("team-chat", "team-chat"),
        # From the organization's home, which reaches its teams' chats.
        ("team-chat", None),
        # A chat of the organization's own, in none of its teams.
        (None, None),
    ],
    ids=["from_its_team", "a_teams_chat_from_the_home", "the_organizations_own"],
)
def test_a_turn_runs_in_the_organization_and_team_its_chat_belongs_to(
    world: _World, chat_team: str | None, request_team: str | None
) -> None:
    assert world.chat is not None
    world.chat.team_id = chat_team
    _request_from(world.user_id, "org-chat", request_team)

    response = client.post(STREAM, json={"message": "hello"})

    assert response.status_code == 200
    kwargs = world.schedule.await_args.kwargs
    assert (kwargs["organization_id"], kwargs["team_id"]) == ("org-chat", chat_team)
    # The sender may still run things in the chat's own team.
    world.live_access.assert_awaited_once_with(
        world.user_id, "org-chat", chat_team, "execute"
    )


def test_a_message_from_someone_in_a_shared_chat_runs_as_them_in_its_creators_slot(
    world: _World,
) -> None:
    world.shared_by("the-creator")

    response = client.post(STREAM, json={"message": "hello"})

    assert response.status_code == 200
    kwargs = world.schedule.await_args.kwargs
    assert (kwargs["user_id"], kwargs["slot_user_id"]) == (
        world.user_id,
        "the-creator",
    )


# ─── The expert kickoff's own id ────────────────────────────────────────


def test_a_kickoff_is_never_claimed_as_a_client_send(world: _World) -> None:
    """The kickoff's id is the server's, and its replays are answered from
    its stored row: it takes no client-message claim, whatever id the client
    sent, and repeats of its text collapse as for any send without one."""
    assert world.chat is not None
    world.chat.expert_id = "expert-1"

    response = client.post(
        STREAM,
        json={
            "message": "You were just hired.",
            "message_id": "click-1",
            "expert_kickoff": True,
        },
    )

    assert response.status_code == 200
    assert world.claims.values == {}
    assert world.schedule.await_args.kwargs["dedupe_content"] is True


@pytest.mark.parametrize(
    ("has_reply", "turn_running"),
    [(True, False), (False, True)],
    ids=["answered", "stored_and_running"],
)
def test_a_kickoff_the_chat_already_has_gets_an_empty_stream(
    world: _World, has_reply: bool, turn_running: bool
) -> None:
    """Nothing new starts, and there is nothing of this send's to follow."""
    assert world.chat is not None
    world.chat.expert_id = "expert-1"
    world.reply_status.return_value = has_reply
    world.in_flight.return_value = turn_running

    response = client.post(
        STREAM, json={"message": "You were just hired.", "expert_kickoff": True}
    )

    assert response.status_code == 200
    assert _events(response) == [
        "start",
        "start-step",
        "finish-step",
        "finish",
        "[DONE]",
    ]
    world.schedule.assert_not_awaited()
    world.subscribe.assert_not_awaited()


# ─── What a new turn carries ────────────────────────────────────────────


_CONTEXT = {"url": "https://example.com/page", "content": "The page"}


@pytest.mark.parametrize("builder", [False, True], ids=["chat", "builder_chat"])
def test_a_new_turn_carries_the_request_and_the_chat(
    world: _World, builder: bool
) -> None:
    assert world.chat is not None
    if builder:
        world.chat.metadata.builder_graph_id = "graph-1"
    before = time.time()

    response = client.post(
        STREAM,
        json={
            "message": "Plan my week",
            "message_id": "click-1",
            "context": _CONTEXT,
            "voice": True,
            "model": "standard",
        },
    )

    after = time.time()
    assert response.status_code == 200
    kwargs = dict(world.schedule.await_args.kwargs)
    assert before <= kwargs.pop("request_arrival_at") <= after
    assert kwargs == {
        "session_id": CHAT_ID,
        "user_id": world.user_id,
        "message": "Plan my week",
        "message_id": scoped_client_message_id(world.user_id, CHAT_ID, "click-1"),
        "dedupe_content": False,
        "message_metadata": None,
        "message_already_persisted": False,
        "is_user_message": True,
        "expert_id": None,
        "session_origin": "interactive",
        "session_source_platform": None,
        "session_surface": None,
        "context": _CONTEXT,
        "voice": True,
        "file_ids": None,
        "organization_id": "org-chat",
        "team_id": "team-chat",
        "model": "standard",
        "llm_auth_provider": "platform",
        "llm_credential_id": None,
        "permissions": (
            CopilotPermissions(tools=list(BUILDER_BLOCKED_TOOLS), tools_exclude=True)
            if builder
            else None
        ),
        "impersonated": False,
        "slot_user_id": world.user_id,
    }


@pytest.mark.parametrize("builder", [False, True], ids=["chat", "builder_chat"])
def test_a_turn_queued_behind_the_running_cap_carries_the_request(
    world: _World, builder: bool
) -> None:
    assert world.chat is not None
    if builder:
        world.chat.metadata.builder_graph_id = "graph-1"
    world.schedule.side_effect = ConcurrentTurnLimitError("busy", cap=5)
    before = time.time()

    response = client.post(
        STREAM,
        json={
            "message": "Plan my week",
            "message_id": "click-1",
            "context": _CONTEXT,
            "model": "standard",
        },
    )

    after = time.time()
    assert response.status_code == 200
    kwargs = dict(world.queue_behind_cap.await_args.kwargs)
    assert before <= kwargs.pop("request_arrival_at") <= after
    assert kwargs == {
        "user_id": world.user_id,
        "inflight_cap": get_inflight_turn_limit(),
        "session_id": CHAT_ID,
        "organization_id": "org-chat",
        "team_id": "team-chat",
        "message": "Plan my week",
        "message_id": scoped_client_message_id(world.user_id, CHAT_ID, "click-1"),
        "message_metadata": None,
        "is_user_message": True,
        "author_user_id": world.user_id,
        "context": _CONTEXT,
        "file_ids": None,
        "model": "standard",
        "llm_auth_provider": "platform",
        "llm_credential_id": None,
        # Stored with the queued row, so as plain data.
        "permissions": (
            CopilotPermissions(
                tools=list(BUILDER_BLOCKED_TOOLS), tools_exclude=True
            ).model_dump(exclude_none=True)
            if builder
            else None
        ),
        "impersonated": False,
    }
    # Queued, it has no stream yet: the response is the empty one, unmarked.
    assert _events(response) == [
        "start",
        "start-step",
        "finish-step",
        "finish",
        "[DONE]",
    ]
    world.publish.assert_not_awaited()


def _folder(folder_id: str) -> MagicMock:
    folder = MagicMock(id=folder_id, file_count=3)
    folder.name = "Receipts"
    return folder


def test_attached_folders_are_named_in_the_message_and_never_expanded(
    world: _World, mocker: pytest_mock.MockerFixture
) -> None:
    files = _patch(mocker, "resolve_attachments_for_http", AsyncMock(return_value=[]))
    folders = _patch(
        mocker,
        "resolve_attachable_workspace_folders",
        AsyncMock(return_value=[_folder("folder-1")]),
    )

    response = client.post(
        STREAM, json={"message": "Sort these", "folder_ids": ["folder-1"]}
    )

    assert response.status_code == 200
    # Each resolved in the chat's own organization and team.
    files.assert_awaited_once_with(
        world.user_id,
        [],
        session_id=CHAT_ID,
        expert_id=None,
        organization_id="org-chat",
        team_id="team-chat",
    )
    folders.assert_awaited_once_with(
        world.user_id,
        ["folder-1"],
        expert_id=None,
        organization_id="org-chat",
        team_id="team-chat",
    )
    kwargs = world.schedule.await_args.kwargs
    assert kwargs["message"].startswith("Sort these")
    assert "folder_id=folder-1" in kwargs["message"]
    assert kwargs["file_ids"] is None


def _workspace_file(file_id: str) -> MagicMock:
    attached = MagicMock(id=file_id, mimeType="text/plain", sizeBytes=2048)
    attached.name = f"{file_id}.txt"
    return attached


@pytest.mark.parametrize(
    ("resolved", "turn_file_ids"),
    [(["file-1"], ["file-1"]), ([], None)],
    ids=["one_of_two_resolves", "none_resolves"],
)
def test_only_the_files_that_resolve_reach_the_turn(
    world: _World,
    mocker: pytest_mock.MockerFixture,
    resolved: list[str],
    turn_file_ids: list[str] | None,
) -> None:
    _patch(
        mocker,
        "resolve_attachments_for_http",
        AsyncMock(return_value=[_workspace_file(f) for f in resolved]),
    )

    response = client.post(
        STREAM, json={"message": "Read these", "file_ids": ["file-1", "file-gone"]}
    )

    assert response.status_code == 200
    assert world.schedule.await_args.kwargs["file_ids"] == turn_file_ids


# ─── Follow-ups to the running turn ─────────────────────────────────────


def test_a_follow_up_carries_the_request_to_the_running_turn(
    world: _World, mocker: pytest_mock.MockerFixture
) -> None:
    world.in_flight.return_value = True
    queue = _patch(mocker, "queue_pending_for_http", AsyncMock())

    response = client.post(
        STREAM,
        json={
            "message": "<user_context>\nA note.\n</user_context>\n\nAnd Tuesday",
            "message_id": "click-2",
            "context": _CONTEXT,
            "file_ids": ["file-1"],
            "folder_ids": ["folder-1"],
        },
    )

    assert response.status_code == 200
    assert _events(response) == [
        "start",
        "start-step",
        "data-follow-up-queued",
        "finish-step",
        "finish",
        "[DONE]",
    ]
    queue.assert_awaited_once_with(
        session_id=CHAT_ID,
        user_id=world.user_id,
        organization_id="org-chat",
        team_id="team-chat",
        # Normalised, and without an attachments block: the queue adds its own.
        message="And Tuesday",
        context=_CONTEXT,
        file_ids=["file-1"],
        folder_ids=["folder-1"],
        expert_id=None,
        client_message_id=scoped_client_message_id(world.user_id, CHAT_ID, "click-2"),
        on_queued=None,
    )
    world.schedule.assert_not_awaited()


def test_a_send_that_loses_the_next_turn_to_another_follows_it_without_its_files_block(
    world: _World, mocker: pytest_mock.MockerFixture
) -> None:
    """Held for a stopped turn, the send then lost the slot to another send's
    turn, which it follows instead: as typed, its files resolved by the queue."""
    _patch(mocker, "wait_for_stopped_turn", AsyncMock(return_value=True))
    _patch(mocker, "wait_for_next_turn", AsyncMock(return_value=True))
    attached = MagicMock(id="file-1", mimeType="text/plain", sizeBytes=2048)
    attached.name = "notes.txt"
    _patch(mocker, "resolve_attachments_for_http", AsyncMock(return_value=[attached]))
    world.schedule.side_effect = SessionNotIdle(CHAT_ID)
    queue = _patch(mocker, "queue_pending_for_http", AsyncMock())

    response = client.post(
        STREAM, json={"message": "Use these notes", "file_ids": ["file-1"]}
    )

    assert response.status_code == 200
    assert "data-follow-up-queued" in _events(response)
    assert "file_id=file-1" in world.schedule.await_args.kwargs["message"]
    assert queue.await_args.kwargs["message"] == "Use these notes"
    assert queue.await_args.kwargs["file_ids"] == ["file-1"]


def test_a_copy_of_a_queued_follow_up_is_answered_as_queued_after_its_claim_lapsed(
    world: _World,
) -> None:
    """The follow-up's receipt outlives the claim on its id: the copy is
    answered as queued, and nothing is queued or started again."""
    world.received.return_value = True

    response = client.post(
        STREAM, json={"message": "And example.org?", "message_id": "click-1"}
    )

    assert response.status_code == 200
    assert "data-follow-up-queued" in _events(response)
    world.push.assert_not_awaited()
    world.schedule.assert_not_awaited()


def test_a_copy_of_the_running_turns_own_message_is_not_queued_again(
    world: _World,
) -> None:
    """The running turn's own message, already stored, arrives again once
    the claim on its id has lapsed: it is that turn's, so it joins nothing
    and its store finds the duplicate."""
    world.in_flight.return_value = True
    # Stored, and the turn has not replied yet.
    world.reply_status.return_value = False
    world.schedule.return_value = None

    response = client.post(STREAM, json={"message": "hello", "message_id": "click-1"})

    assert response.status_code == 200
    world.push.assert_not_awaited()
    world.schedule.assert_awaited_once()
    world.subscribe.assert_awaited_once()


def test_a_follow_up_that_finds_its_turn_over_starts_the_next_turn(
    world: _World,
) -> None:
    """The turn ended between the in-flight check and the push."""
    world.in_flight.return_value = True
    world.push.return_value = None

    response = client.post(STREAM, json={"message": "And example.org?"})

    assert response.status_code == 200
    assert "data-follow-up-queued" not in _events(response)
    world.push.assert_awaited_once()
    world.schedule.assert_awaited_once()


@pytest.mark.parametrize(
    "request_body",
    [
        {"message": "Carry on", "is_user_message": False},
        {"message": ""},
    ],
    ids=["not_the_users_message", "empty_user_message"],
)
def test_a_message_without_the_users_words_never_joins_a_running_turn(
    world: _World, request_body: dict
) -> None:
    world.in_flight.return_value = True

    response = client.post(STREAM, json=request_body)

    assert response.status_code == 200
    world.in_flight.assert_not_awaited()
    world.push.assert_not_awaited()
    world.schedule.assert_awaited_once()
    assert world.schedule.await_args.kwargs["message"] == request_body["message"]
    if request_body.get("is_user_message") is False:
        world.received.assert_not_awaited()


# ─── A started turn and its stream ──────────────────────────────────────


@pytest.mark.parametrize(
    ("scheduled", "says_received"),
    [("turn-1", True), (None, False)],
    ids=["new_turn", "duplicate"],
)
def test_a_started_turn_opens_its_stream_with_a_received_status(
    world: _World, scheduled: str | None, says_received: bool
) -> None:
    world.schedule.return_value = scheduled

    response = client.post(STREAM, json={"message": "hello"})

    assert response.status_code == 200
    if says_received:
        world.publish.assert_awaited_once_with(
            "turn-1", StreamStatus(message="Message received…"), session_id=CHAT_ID
        )
    else:
        world.publish.assert_not_awaited()
    # A duplicate follows the turn its first copy started.
    world.subscribe.assert_awaited_once_with(
        session_id=CHAT_ID, user_id=world.user_id, last_message_id="0-0"
    )


def test_a_status_that_cannot_be_published_does_not_fail_the_send(
    world: _World,
) -> None:
    world.publish.side_effect = ConnectionError("redis down")

    response = client.post(STREAM, json={"message": "hello"})

    assert response.status_code == 200
    world.schedule.assert_awaited_once()
    world.resume.assert_called_once_with(CHAT_ID, world.user_id)


def test_the_turn_is_relayed_until_it_finishes(world: _World) -> None:
    entries = [
        ("1-0", StreamStatus(message="Message received…")),
        ("2-0", StreamTextDelta(id="t", delta="Hello")),
        ("3-0", StreamFinish()),
    ]
    relayed: asyncio.Queue = asyncio.Queue()
    for entry in entries:
        relayed.put_nowait(entry)
    # Anything after the finish belongs to no one.
    relayed.put_nowait(("4-0", StreamTextDelta(id="t", delta="late")))
    world.subscribe.return_value = relayed

    response = client.post(STREAM, json={"message": "hello"})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"
    assert response.headers["x-vercel-ai-ui-message-stream"] == "v1"
    assert response.text == (
        "".join(stream_registry.sse_frame(entry) for entry in entries)
        + "data: [DONE]\n\n"
    )
    world.unsubscribe.assert_awaited_once_with(CHAT_ID, relayed)


def test_a_turn_with_no_stream_to_follow_finishes_at_once(world: _World) -> None:
    response = client.post(STREAM, json={"message": "hello"})

    assert response.status_code == 200
    assert response.text == StreamFinish().to_sse() + "data: [DONE]\n\n"
    world.unsubscribe.assert_not_awaited()


class _QuietOnce:
    """A turn's stream that stays silent past the wait once, then finishes."""

    def __init__(self) -> None:
        self.reads = 0

    async def get(self):
        self.reads += 1
        if self.reads == 1:
            raise TimeoutError
        return ("1-0", StreamFinish())


def test_a_quiet_turn_keeps_its_stream_alive(world: _World) -> None:
    world.subscribe.return_value = _QuietOnce()

    response = client.post(STREAM, json={"message": "hello"})

    assert response.text == (
        StreamHeartbeat().to_sse()
        + stream_registry.sse_frame(("1-0", StreamFinish()))
        + "data: [DONE]\n\n"
    )


class _Broken:
    async def get(self):
        raise RuntimeError("stream lost")


def test_a_relay_that_breaks_tells_the_sender_and_still_ends_the_stream(
    world: _World,
) -> None:
    broken = _Broken()
    world.subscribe.return_value = broken

    response = client.post(STREAM, json={"message": "hello"})

    assert response.status_code == 200
    assert response.text == (
        StreamError(
            errorText="An error occurred. Please try again.", code="stream_error"
        ).to_sse()
        + StreamFinish().to_sse()
        + "data: [DONE]\n\n"
    )
    world.unsubscribe.assert_awaited_once_with(CHAT_ID, broken)


# ─── Local PC ───────────────────────────────────────────────────────────


def test_a_local_pc_chat_is_admitted_without_asking_for_its_computer(
    world: _World,
) -> None:
    """Whether the computer is connected is the turn's question, not the
    send's: nothing here asks, and the turn starts as any other does."""
    assert world.chat is not None
    world.chat.metadata.execution_target = LocalExecutionTargetMetadata(
        machine_id="pc-1",
        directory_ref="dir-1",
        allowed_root="/home/me/project",
        root_fingerprint="a" * 64,
        root_grant="grant",
    )

    response = client.post(STREAM, json={"message": "Run the tests"})

    assert response.status_code == 200
    world.schedule.assert_awaited_once()
