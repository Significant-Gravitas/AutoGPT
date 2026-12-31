"""start_chat: a chat made as the web chat's create makes one, then sent its
first message as the web chat's send sends one.

The create's checks and the send's are each pinned through their routes
(``routes_test.py``, ``stream_admission_test.py``); these tests pin how
``start_chat`` puts the two together.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_mock
from fastapi import HTTPException

from backend.api.features.experts import experts_db, team_experts
from backend.copilot.chats import start, team_expert
from backend.copilot.chats.models import (
    ChatCaller,
    ChatRoute,
    NewChat,
    OutgoingMessage,
    SendOutcome,
)
from backend.copilot.model import ChatSession, SessionIdConflictError

USER_ID = "user-1"
CALLER = ChatCaller(user_id=USER_ID, organization_id="org-1", team_id="team-1")
FIRST = OutgoingMessage(message="Plan my week")
STARTED = SendOutcome(
    delivery="started",
    chat=ChatSession.new(USER_ID, dry_run=False),
    turn_id="turn-1",
)


def _transport(auth_provider: str, credential_id: str | None, *, default: bool):
    return SimpleNamespace(
        auth_provider=auth_provider,
        credential_id=credential_id,
        available=True,
        default=default,
    )


def _made(user_id: str, *, dry_run: bool, **kwargs) -> ChatSession:
    return ChatSession.new(
        user_id,
        dry_run=dry_run,
        session_id=kwargs.get("session_id"),
        organization_id=kwargs.get("organization_id"),
        team_id=kwargs.get("team_id"),
        llm_auth_provider=kwargs.get("llm_auth_provider", "platform"),
        llm_credential_id=kwargs.get("llm_credential_id"),
        expert_id=kwargs.get("expert_id"),
        autopilot_mode=kwargs.get("autopilot_mode"),
    )


class _World:
    def __init__(self, mocker: pytest_mock.MockerFixture) -> None:
        self.transports = mocker.patch.object(
            start,
            "get_chat_transports",
            new=AsyncMock(return_value=[_transport("platform", None, default=True)]),
        )
        self.expert = mocker.patch.object(
            experts_db,
            "get_expert",
            new=AsyncMock(
                return_value=SimpleNamespace(
                    is_archived=False, organization_id="expert-org"
                )
            ),
        )
        self.team_expert = mocker.patch.object(
            team_experts, "team_expert_for_chat", new=AsyncMock(return_value=None)
        )
        self.plan = mocker.patch.object(start, "admit_chat_turn", new=AsyncMock())
        self.codex_plan = mocker.patch.object(
            start, "enforce_codex_access_http", new=AsyncMock()
        )
        self.create = mocker.patch.object(
            start,
            "create_chat_session",
            new=AsyncMock(side_effect=lambda user_id, **kw: _made(user_id, **kw)),
        )
        self.adopt = mocker.patch.object(
            start,
            "get_or_create_client_chat_session",
            new=AsyncMock(
                side_effect=lambda user_id, chat_id, **kw: _made(
                    user_id, session_id=chat_id, **kw
                )
            ),
        )
        self.send = mocker.patch.object(
            start, "send_message", new=AsyncMock(return_value=STARTED)
        )


@pytest.fixture
def world(mocker: pytest_mock.MockerFixture) -> _World:
    return _World(mocker)


async def test_a_chat_is_made_where_the_caller_works_and_sent_its_first_message(
    world: _World,
) -> None:
    started = await start.start_chat(
        CALLER,
        NewChat(expert_id="expert-1", autopilot_mode="ask_first"),
        FIRST,
    )

    world.create.assert_awaited_once_with(
        USER_ID,
        dry_run=False,
        organization_id="org-1",
        team_id="team-1",
        llm_auth_provider="platform",
        llm_credential_id=None,
        expert_id="expert-1",
        autopilot_mode="ask_first",
    )
    world.adopt.assert_not_awaited()
    world.expert.assert_awaited_once_with(USER_ID, "expert-1")
    # The expert's chat runs in the organization the expert was hired into,
    # so that one's plan decides; a refusal names it against the caller's.
    world.plan.assert_awaited_once_with(
        USER_ID,
        "expert-org",
        route="platform",
        action="start chats",
        on_screen="org-1",
    )
    world.send.assert_awaited_once_with(CALLER, started.chat.session_id, FIRST)
    assert started.chat.expert_id == "expert-1"
    assert started.outcome == STARTED


async def test_the_first_message_goes_to_the_workspace_the_chat_was_made_in(
    world: _World,
) -> None:
    """A private expert's chat is made in its expert's workspace, and the send
    holds a chat to its own: the first message goes there, still sent by the
    caller, impersonation and all."""
    world.create.side_effect = lambda user_id, **kw: _made(
        user_id, **{**kw, "organization_id": "expert-org", "team_id": "expert-team"}
    )
    caller = CALLER.model_copy(update={"impersonated": True})

    started = await start.start_chat(caller, NewChat(expert_id="expert-1"), FIRST)

    world.send.assert_awaited_once_with(
        ChatCaller(
            user_id=USER_ID,
            organization_id="expert-org",
            team_id="expert-team",
            impersonated=True,
        ),
        started.chat.session_id,
        FIRST,
    )


async def test_a_named_chat_is_adopted_on_a_retry_rather_than_made_twice(
    world: _World,
) -> None:
    chat_id = "0b8f3c1e-2d4a-4f6b-9c1d-3e5f7a9b1c2d"

    started = await start.start_chat(CALLER, NewChat(chat_id=chat_id), FIRST)

    world.adopt.assert_awaited_once()
    assert world.adopt.await_args.args == (USER_ID, chat_id)
    world.create.assert_not_awaited()
    assert started.chat.session_id == chat_id
    world.send.assert_awaited_once_with(CALLER, chat_id, FIRST)


async def test_a_chat_on_the_users_default_connection_bills_there(
    world: _World,
) -> None:
    """With no connection picked, the chat runs on the user's default one,
    and the plan of the caller's organization admits it on that connection."""
    world.transports.return_value = [
        _transport("platform", None, default=False),
        _transport("codex", "cred-codex", default=True),
    ]

    await start.start_chat(CALLER, NewChat(), FIRST)

    kwargs = world.create.await_args.kwargs
    assert (kwargs["llm_auth_provider"], kwargs["llm_credential_id"]) == (
        "codex",
        "cred-codex",
    )
    world.plan.assert_awaited_once_with(
        USER_ID, "org-1", route="codex", action="start chats", on_screen="org-1"
    )


async def test_a_picked_connection_needs_its_plan(world: _World) -> None:
    world.transports.return_value = [_transport("codex", "cred-codex", default=False)]
    world.codex_plan.side_effect = HTTPException(status_code=402, detail="plan")

    with pytest.raises(HTTPException) as refused:
        await start.start_chat(
            CALLER,
            NewChat(route=ChatRoute(auth_provider="codex", credential_id="cred-codex")),
            FIRST,
        )

    assert refused.value.status_code == 402
    world.create.assert_not_awaited()
    world.send.assert_not_awaited()


@pytest.mark.parametrize(
    "expert",
    [None, SimpleNamespace(is_archived=True)],
    ids=["missing", "archived"],
)
async def test_a_chat_with_an_expert_the_user_cannot_have_is_not_made(
    world: _World, expert
) -> None:
    world.expert.return_value = expert

    with pytest.raises(HTTPException) as refused:
        await start.start_chat(CALLER, NewChat(expert_id="expert-1"), FIRST)

    assert (refused.value.status_code, refused.value.detail) == (
        404,
        "Expert not found",
    )
    world.create.assert_not_awaited()
    world.send.assert_not_awaited()


async def test_a_chat_with_a_teams_expert_says_why_it_cannot_be_made(
    world: _World,
) -> None:
    world.expert.return_value = None
    world.team_expert.side_effect = team_experts.TeamExpertChatRefused(
        "Ada belongs to a team."
    )

    with pytest.raises(HTTPException) as refused:
        await start.start_chat(CALLER, NewChat(expert_id="expert-1"), FIRST)

    assert (refused.value.status_code, refused.value.detail) == (
        409,
        "Ada belongs to a team.",
    )
    world.team_expert.assert_awaited_once_with(USER_ID, "expert-1")
    world.create.assert_not_awaited()
    world.send.assert_not_awaited()


async def test_a_teams_expert_runs_on_the_platforms_model_in_its_organization(
    world: _World, mocker: pytest_mock.MockerFixture
) -> None:
    """Never on the caller's own sign-in, though that is their default, nor
    looser than the team's managers allow."""
    world.transports.return_value = [_transport("codex", "cred-codex", default=True)]
    world.expert.return_value = None
    world.team_expert.return_value = SimpleNamespace(
        expert_id="expert-1", organization_id="expert-org"
    )
    mocker.patch.object(team_expert, "is_deployment_chat_available", return_value=True)
    mocker.patch.object(
        team_expert.team_expert_chats,
        "team_expert_autopilot_mode",
        new=AsyncMock(return_value="ask_first"),
    )
    mine = ChatRoute(auth_provider="codex", credential_id="cred-codex")
    for new, reason in (
        (NewChat(expert_id="expert-1", route=mine), team_expert.MODEL_IS_FIXED),
        (
            NewChat(expert_id="expert-1", autopilot_mode="auto"),
            team_expert.MODE_IS_THE_LOOSEST,
        ),
    ):
        with pytest.raises(HTTPException) as refused:
            await start.start_chat(CALLER, new, FIRST)
        assert (refused.value.status_code, refused.value.detail) == (409, reason)
    world.create.assert_not_awaited()

    await start.start_chat(CALLER, NewChat(expert_id="expert-1"), FIRST)

    kwargs = world.create.await_args.kwargs
    assert (kwargs["llm_auth_provider"], kwargs["llm_credential_id"]) == (
        "platform",
        None,
    )
    world.plan.assert_awaited_once_with(
        USER_ID,
        "expert-org",
        route="platform",
        action="start chats",
        on_screen="org-1",
    )


async def test_a_chat_id_someone_else_holds_is_refused_and_nothing_is_sent(
    world: _World,
) -> None:
    world.adopt.side_effect = SessionIdConflictError("taken")

    with pytest.raises(HTTPException) as refused:
        await start.start_chat(CALLER, NewChat(chat_id="chat-taken"), FIRST)

    assert (refused.value.status_code, refused.value.detail) == (
        409,
        "Session id already in use",
    )
    world.send.assert_not_awaited()


async def test_a_first_message_the_chat_refuses_leaves_the_chat_for_a_retry(
    world: _World,
) -> None:
    """The chat stays made: a retry with the same chat id adopts it and sends
    the message again."""
    world.send.side_effect = HTTPException(status_code=429, detail="limit")

    with pytest.raises(HTTPException) as refused:
        await start.start_chat(CALLER, NewChat(chat_id="chat-1"), FIRST)

    assert refused.value.status_code == 429
    world.adopt.assert_awaited_once()


async def test_a_local_pc_chat_leaves_a_default_xai_key_for_the_platform(
    world: _World,
) -> None:
    """Grok has no engine bound to the user's computer."""
    world.transports.return_value = [
        _transport("platform", None, default=False),
        _transport("xai", "cred-xai", default=True),
    ]

    route = await start.prepare_new_chat(CALLER, None, None, local=True)

    assert route.auth_provider == "platform"


async def test_a_local_pc_chat_refuses_a_picked_xai_key(world: _World) -> None:
    world.transports.return_value = [_transport("xai", "cred-xai", default=False)]

    with pytest.raises(HTTPException) as refused:
        await start.prepare_new_chat(
            CALLER,
            None,
            ChatRoute(auth_provider="xai", credential_id="cred-xai"),
            local=True,
        )

    assert refused.value.detail == "xai_local_pc_unsupported"


@pytest.mark.parametrize(
    "others, expected",
    [
        ([("codex", "cred-codex")], "codex"),
        ([("microsoft_365_copilot", "cred-m365")], None),
        ([], None),
    ],
)
async def test_a_local_pc_chat_without_the_platform_skips_the_default_xai_key(
    world: _World, others: list[tuple[str, str]], expected: str | None
) -> None:
    world.transports.return_value = [
        _transport("xai", "cred-xai", default=True),
        *[_transport(provider, cred, default=False) for provider, cred in others],
    ]

    if expected is None:
        with pytest.raises(HTTPException) as refused:
            await start.prepare_new_chat(CALLER, None, None, local=True)
        assert refused.value.detail == "xai_local_pc_unsupported"
    else:
        route = await start.prepare_new_chat(CALLER, None, None, local=True)
        assert route.auth_provider == expected
