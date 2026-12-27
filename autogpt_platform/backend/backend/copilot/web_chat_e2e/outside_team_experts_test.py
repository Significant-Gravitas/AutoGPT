"""An outside app's chats with a team's experts, end to end through the chat
service. ``outside_test.py`` says how these tests reach the chat service.

A chat with a team's expert is made, and runs, in the expert's team, on the
platform's connection and the approval mode the team's managers set. An app
starts one only with an expert of the workspace its credential acts in; any
other is answered as an expert that doesn't exist. Within that workspace,
whether the person may chat with it is the team's to say, as in AutoGPT.
"""

import uuid
from typing import Any

import pytest

from backend.copilot.chat_client import ChatClient
from backend.copilot.chats import team_expert
from backend.copilot.chats.models import ChatCaller, NewChat, OutgoingMessage
from backend.copilot.chats.refusals import ChatRefusal
from backend.copilot.chats.start import start_chat
from backend.copilot.model import get_chat_session

from .harness import World

pytestmark = pytest.mark.real_org_access

CLAUDE = ChatClient(
    kind="oauth", id="claude-app", name="Claude", credential_id=str(uuid.uuid4())
)
PLAN = OutgoingMessage(message="Plan my week")
# A missing expert's answer, word for word.
NOT_FOUND = ("expert_not_found", 404, "Expert not found")


async def test_an_app_starts_a_chat_with_a_team_expert_of_its_workspace(
    w: World,
) -> None:
    """From the expert's team, or from its organization's home: made in the
    expert's team, on the mode its managers set, with the app on it."""
    you = await w.account("you")
    team = await w.organization(you)
    squad = await w.another_team(team, you, label="squad")
    expert = await w.team_expert(squad)
    home = ChatCaller.app(you.user_id, team.org_id, None, CLAUDE)

    for caller in (await w.outside(you, CLAUDE, squad), home):
        started = await start_chat(
            caller, NewChat(chat_id=_named(w), expert_id=expert), PLAN
        )
        assert started.outcome.delivery == "started"
        stored = await get_chat_session(started.chat.session_id, you.user_id)
        assert stored is not None
        assert (
            stored.organization_id,
            stored.team_id,
            stored.metadata.team_expert,
            stored.metadata.autopilot_mode,
            stored.metadata.client,
        ) == (team.org_id, squad.team_id, True, "ask_first", CLAUDE)


async def test_an_app_starts_no_chat_with_a_team_expert_of_another_workspace(
    w: World,
) -> None:
    """The person may chat with the expert in AutoGPT, but the app's
    credential acts in another team, or in another organization: answered as
    a missing expert, and nothing is made."""
    you = await w.account("you")
    team = await w.organization(you)
    squad = await w.another_team(team, you, label="squad")
    expert = await w.team_expert(squad)

    for caller in (await w.outside(you, CLAUDE, team), await w.outside(you, CLAUDE)):
        chat = _named(w)
        with pytest.raises(ChatRefusal) as refused:
            await start_chat(caller, NewChat(chat_id=chat, expert_id=expert), PLAN)
        assert _answer(refused.value) == NOT_FOUND
        assert await get_chat_session(chat, you.user_id) is None
    # AutoGPT's own chat, from the team the page is in, makes it in the
    # expert's team.
    made = await w.request(
        you, "POST", "/api/chat/sessions", {"expert_id": expert}, team.team()
    )
    assert made["status"] == 200, made
    w.chats.add(made["body"]["id"])


async def test_a_team_expert_of_the_apps_workspace_is_the_teams_to_open(
    w: World,
) -> None:
    """The organization's owner, who isn't in the expert's team, is told why
    they can't chat with it, from the organization's home, as AutoGPT's own
    chat tells them."""
    you = await w.account("you")
    friend = await w.account("friend")
    team = await w.organization(you, friend)
    squad = await w.another_team(team, friend, label="squad")
    expert = await w.team_expert(squad)
    home = ChatCaller.app(you.user_id, team.org_id, None, CLAUDE)

    with pytest.raises(ChatRefusal) as refused:
        await start_chat(home, NewChat(chat_id=_named(w), expert_id=expert), PLAN)
    web = await w.request(
        you, "POST", "/api/chat/sessions", {"expert_id": expert}, team.home()
    )

    assert (refused.value.code, refused.value.status_code) == (
        "expert_not_available",
        409,
    )
    assert (web["status"], web["body"]) == (409, {"detail": refused.value.detail})


async def test_an_apps_mode_for_a_team_expert_is_held_to_its_managers(
    w: World,
) -> None:
    """The managers set a looser mode than the platform's: an app may start
    a chat on it, as the person may in AutoGPT."""
    you = await w.account("you")
    team = await w.organization(you)
    expert = await w.team_expert(team, mode="unsupervised")
    app = await w.outside(you, CLAUDE, team)

    started = await start_chat(
        app,
        NewChat(chat_id=_named(w), expert_id=expert, autopilot_mode="unsupervised"),
        PLAN,
    )

    stored = await get_chat_session(started.chat.session_id, you.user_id)
    assert stored is not None and stored.metadata.autopilot_mode == "unsupervised"


@pytest.fixture(autouse=True)
def _no_teams_experts() -> None:
    """Takes the place of the copilot suite's fixture of this name, which says
    no expert is a team's: here they are what is tested, and whose an expert
    is comes from the database these tests run."""


@pytest.fixture
def w(world: World) -> World:
    # Chats with a team's experts are open where approvals are, on a
    # platform with a model of its own.
    world.environment.setenv("FORCE_FLAG_COPILOT_AUTO_MODE", "true")
    world.environment.setattr(team_expert, "is_deployment_chat_available", lambda: True)
    return world


def _named(w: World) -> str:
    chat = w.name(str(uuid.uuid4()), "<app chat>")
    w.chats.add(chat)
    return chat


def _answer(refusal: ChatRefusal) -> tuple[str, int, Any]:
    return (refusal.code, refusal.status_code, refusal.detail)
