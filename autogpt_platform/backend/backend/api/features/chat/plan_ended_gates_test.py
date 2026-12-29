"""The chat entry points that skip the paywall still refuse a turn in an
organization whose plan has ended: a chat on the person's own AI connection
needs no plan, but the organization is read-only whatever the connection. A
plan that can't be read lets the turn through.

Each entry point is called as the route calls it, and its first step after
the plan gate raises ``_PastTheGate``, so a test sees which side of the gate
the turn ended on.
"""

from collections.abc import Awaitable, Callable
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_mock
from autogpt_libs.auth.models import RequestContext
from prisma.enums import SubscriptionTier

from backend.api.features.chat import continuation as continuation_routes
from backend.api.features.chat import routes as chat_routes
from backend.copilot.chats import start as chat_start
from backend.copilot.chats.models import ChatRoute
from backend.data import entitlement
from backend.data.entitlement import paywall_message
from backend.data.pro_activation import UsageActivationState
from backend.util.exceptions import UserPaywalledError

EntryPoint = Callable[[pytest_mock.MockerFixture, str, str], Awaitable[object]]


class _PastTheGate(Exception):
    """Raised by the first step after an entry point's plan gate."""


def _session(org_id: str) -> MagicMock:
    session = MagicMock(organization_id=org_id, team_id="team-1", expert_id=None)
    session.metadata.llm_auth_provider = "codex"
    session.metadata.team_expert = False
    session.metadata.kind = None
    return session


def _context(user_id: str, org_id: str) -> RequestContext:
    return RequestContext(
        user_id=user_id,
        org_id=org_id,
        team_id="team-1",
        is_org_owner=False,
        is_org_admin=False,
        is_org_billing_manager=False,
        is_team_admin=False,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )


async def _start_a_chat(mocker: pytest_mock.MockerFixture, user_id: str, org_id: str):
    mocker.patch.object(
        chat_start,
        "resolve_chat_route",
        AsyncMock(
            return_value=ChatRoute(auth_provider="codex", credential_id="cred-1")
        ),
    )
    mocker.patch.object(
        chat_start, "create_chat_session", AsyncMock(side_effect=_PastTheGate)
    )
    return await chat_routes.create_session(
        user_id=user_id,
        ctx=_context(user_id, org_id),
        request=chat_routes.CreateSessionRequest(
            llm_auth_provider="codex", llm_credential_id="cred-1"
        ),
    )


async def _queue_a_message(
    mocker: pytest_mock.MockerFixture, user_id: str, org_id: str
):
    mocker.patch.object(
        chat_routes,
        "get_writable_chat",
        AsyncMock(return_value=_session(org_id)),
    )
    mocker.patch.object(
        chat_routes, "enforce_codex_access_http", AsyncMock(side_effect=_PastTheGate)
    )
    return await chat_routes.queue_pending_message(
        "sess-1",
        chat_routes.QueuePendingMessageRequest(message="And weddings."),
        user_id=user_id,
        ctx=_context(user_id, org_id),
    )


async def _continue_a_task(
    mocker: pytest_mock.MockerFixture, user_id: str, org_id: str
):
    mocker.patch.object(
        continuation_routes,
        "enforce_codex_access_http",
        AsyncMock(side_effect=_PastTheGate),
    )
    return await continuation_routes._admit(_session(org_id), user_id, org_id)


ENTRY_POINTS = [
    pytest.param(_start_a_chat, "start chats", id="create_session"),
    pytest.param(_queue_a_message, "send messages", id="queue_pending_message"),
    pytest.param(_continue_a_task, "send messages", id="continuation-admit"),
]


@pytest.mark.parametrize(
    "role, owner_name, last_words",
    [
        ("renewer", "Dana", "Contact AutoGPT to renew it."),
        ("member", "Dana", "Ask Dana to renew it."),
        ("member", None, "Ask its owner to renew it."),
        ("outsider", "Dana", "Ask its owner to renew it."),
    ],
    ids=["owner", "member", "member-whose-owner-has-no-name", "not-a-member"],
)
@pytest.mark.parametrize("enter, action", ENTRY_POINTS)
async def test_a_chat_on_the_persons_own_connection_is_refused_once_the_plan_ended(
    mocker: pytest_mock.MockerFixture,
    ended_org_plan: str,
    test_user_id: str,
    enter: EntryPoint,
    action: str,
    role: str,
    owner_name: str | None,
    last_words: str,
):
    """Refused in words for the person refused, read for them in the chat's
    organization: whether they can renew the plan themselves, and if not, the
    owner the banner names, by display name, to an active member. Someone
    who is no longer one, continuing an old chat, is told "its owner", and
    the owner is read only for a member who can't renew."""
    members = SimpleNamespace(
        query_renewal_role=AsyncMock(return_value=role),
        query_owner_display_name=AsyncMock(return_value=owner_name),
    )
    mocker.patch.object(entitlement, "org_plan_db", return_value=members)

    with pytest.raises(UserPaywalledError) as refused:
        await enter(mocker, test_user_id, ended_org_plan)

    assert str(refused.value) == paywall_message(
        "org_plan_ended", action, renewal=last_words
    )
    members.query_renewal_role.assert_awaited_once_with(ended_org_plan, test_user_id)
    if role != "member":
        members.query_owner_display_name.assert_not_awaited()


@pytest.mark.parametrize("enter, action", ENTRY_POINTS)
async def test_a_chat_in_a_personal_org_needs_no_plan(
    mocker: pytest_mock.MockerFixture,
    ended_org_plan: str,
    test_user_id: str,
    enter: EntryPoint,
    action: str,
):
    with pytest.raises(_PastTheGate):
        await enter(mocker, test_user_id, "personal-org")


@pytest.mark.parametrize(
    "experts_org, open_org, refused",
    [("ended", "personal-org", True), ("personal-org", "ended", False)],
    ids=["expert-in-the-ended-org", "expert-in-the-personal-org"],
)
async def test_an_experts_new_chat_answers_for_the_experts_organization(
    mocker: pytest_mock.MockerFixture,
    real_entitlement: None,
    ended_org_plan: str,
    test_user_id: str,
    experts_org: str,
    open_org: str,
    refused: bool,
):
    """An expert's chat runs in the organization the expert was hired into,
    whichever is open: that organization's plan decides. On the platform's
    models that is the paywall's own check, run for real here, with the
    person's own plan active; a refusal names the expert's organization,
    which isn't the one open."""
    experts_org = ended_org_plan if experts_org == "ended" else experts_org
    open_org = ended_org_plan if open_org == "ended" else open_org
    mocker.patch.object(
        entitlement,
        "org_plan_db",
        return_value=SimpleNamespace(
            query_active_membership=AsyncMock(return_value=True),
            query_renewal_role=AsyncMock(return_value="member"),
            query_owner_display_name=AsyncMock(return_value=None),
            query_org_name=AsyncMock(return_value="Lumen Labs"),
        ),
    )
    mocker.patch(
        "backend.copilot.usage_activation.pro_activation_db",
        return_value=SimpleNamespace(
            get_usage_activation_state=AsyncMock(
                return_value=UsageActivationState(
                    user_id=test_user_id, tier=SubscriptionTier.PRO, ready=True
                )
            )
        ),
    )
    mocker.patch.object(
        chat_start,
        "_new_chat_expert",
        AsyncMock(
            return_value=MagicMock(organization_id=experts_org, is_archived=False)
        ),
    )
    mocker.patch.object(
        chat_start, "resolve_chat_route", AsyncMock(return_value=ChatRoute())
    )
    mocker.patch.object(
        chat_start, "create_chat_session", AsyncMock(side_effect=_PastTheGate)
    )
    request = chat_routes.CreateSessionRequest(
        expert_id="3f8b0f7e-9f30-4a3b-a6a1-000000000001"
    )

    with pytest.raises(UserPaywalledError if refused else _PastTheGate) as entered:
        await chat_routes.create_session(
            user_id=test_user_id, ctx=_context(test_user_id, open_org), request=request
        )

    if refused:
        # The paywall's words, as for every chat on the platform's models.
        assert str(entered.value) == (
            "Lumen Labs's plan has ended, so you can't use this feature until "
            "it's renewed. Its workflows and chats stay open to read. Ask its "
            "owner to renew it."
        )


@pytest.mark.parametrize("enter, action", ENTRY_POINTS)
async def test_a_plan_that_cant_be_read_lets_the_chat_through(
    mocker: pytest_mock.MockerFixture,
    ended_org_plan: str,
    test_user_id: str,
    enter: EntryPoint,
    action: str,
):
    """A database blip must not refuse paying customers: the gate lets the
    turn through, unlike the paywall's 503."""
    mocker.patch.object(
        entitlement,
        "get_org_plan_snapshot",
        AsyncMock(side_effect=ConnectionError("database unavailable")),
    )

    with pytest.raises(_PastTheGate):
        await enter(mocker, test_user_id, ended_org_plan)
