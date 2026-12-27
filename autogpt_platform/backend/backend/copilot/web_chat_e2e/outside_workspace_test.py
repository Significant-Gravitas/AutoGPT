"""Where an outside app's new chats are made, and which chats AutoGPT's own
expert kickoff takes up, end to end through the chat service.

An app's credential acts in one workspace: an organization, and one of its
teams or the organization's home. A chat with an expert is made, and runs, in
the expert's organization and team, so an app starts one only with an expert
of the workspace its credential acts in. AutoGPT's own kickoff with an expert
takes up only a chat AutoGPT's own apps made. ``outside_test.py`` says how
these tests reach the chat service.
"""

import uuid
from typing import Any

import prisma.models
import pytest

from backend.api.features.experts.reset import _archive_chats
from backend.api.features.orgs.db import get_user_default_team
from backend.copilot import model
from backend.copilot.chat_client import ChatClient
from backend.copilot.chats.models import (
    ChatCaller,
    ChatRoute,
    NewChat,
    OutgoingMessage,
)
from backend.copilot.chats.refusals import ChatRefusal
from backend.copilot.chats.start import create_cloud_chat, start_chat
from backend.copilot.model import (
    create_chat_session,
    expert_kickoff_session_id,
    get_chat_session,
    get_chat_session_metadata,
    kickoff_id_after,
)

from .harness import World

pytestmark = pytest.mark.real_org_access

CLAUDE = ChatClient(
    kind="oauth", id="claude-app", name="Claude", credential_id=str(uuid.uuid4())
)
PLAN = OutgoingMessage(message="Plan my week")
# A missing expert's answer, word for word.
NOT_FOUND = ("expert_not_found", 404, "Expert not found")


async def test_an_app_starts_no_chat_with_an_expert_of_another_workspace(
    w: World,
) -> None:
    """From the team organization, with the person's own expert; from their
    own workspace, with the team's; from another team, with the default
    team's. Each is answered as a missing expert is, and nothing is made."""
    you = await w.account("you")
    team = await w.organization(you)
    other_team = await w.another_team(team, you)
    own_expert = await w.expert(you, "own expert")
    teams_expert = await w.expert(you, "team's expert", workspace=team)

    for caller, expert in (
        (await w.outside(you, CLAUDE, team), own_expert),
        (await w.outside(you, CLAUDE), teams_expert),
        (await w.outside(you, CLAUDE, other_team), teams_expert),
        (await w.outside(you, CLAUDE), str(uuid.uuid4())),
    ):
        chat = _named(w)
        with pytest.raises(ChatRefusal) as refused:
            await start_chat(caller, NewChat(chat_id=chat, expert_id=expert), PLAN)
        assert _answer(refused.value) == NOT_FOUND
        assert await get_chat_session(chat, you.user_id) is None
    assert await w.handed_turns() == []


async def test_an_app_starts_chats_with_the_experts_of_its_workspace(
    w: World,
) -> None:
    """From the expert's team, or from its organization's home while the
    person is in that team, the chat is made in the expert's team; from the
    person's own workspace, with their own expert, in theirs."""
    you = await w.account("you")
    team = await w.organization(you)
    teams_expert = await w.expert(you, "team's expert", workspace=team)
    own_expert = await w.expert(you, "own expert")
    home = ChatCaller.app(you.user_id, team.org_id, None, CLAUDE)
    own = await w.outside(you, CLAUDE)

    for caller, expert, made_in in (
        (await w.outside(you, CLAUDE, team), teams_expert, team.team_id),
        (home, teams_expert, team.team_id),
        (own, own_expert, own.team_id),
    ):
        started = await start_chat(
            caller, NewChat(chat_id=_named(w), expert_id=expert), PLAN
        )
        assert started.outcome.delivery == "started"
        assert (started.chat.organization_id, started.chat.team_id) == (
            caller.organization_id,
            made_in,
        )
    assert len(await w.handed_turns()) == 3


async def test_an_app_at_the_organizations_home_needs_the_experts_team(
    w: World,
) -> None:
    """The person left the team their expert was hired into, so an app at
    the organization's home starts no chat with that expert. The expert
    lookup itself needs the person's live access to the expert's team, and
    answers as AutoGPT's own chat is answered: the expert is the team's."""
    you = await w.account("you")
    team = await w.organization(you)
    expert = await w.expert(you, workspace=team)
    await w.leave_team(you, team)
    home = ChatCaller.app(you.user_id, team.org_id, None, CLAUDE)
    chat = _named(w)

    with pytest.raises(ChatRefusal) as refused:
        await start_chat(home, NewChat(chat_id=chat, expert_id=expert), PLAN)
    web = await w.request(
        you, "POST", "/api/chat/sessions", {"expert_id": expert}, team.home()
    )

    assert (refused.value.code, refused.value.status_code) == (
        "expert_not_available",
        409,
    )
    assert (web["status"], web["body"]) == (409, {"detail": refused.value.detail})
    assert await get_chat_session(chat, you.user_id) is None


async def test_a_retried_start_adopts_its_chat_only_where_it_was_made(
    w: World,
) -> None:
    """The expert moved to another team after its chat was made. A retry
    from that team could not have made the chat, so it is refused the id,
    and nothing more is sent."""
    you = await w.account("you")
    team = await w.organization(you)
    other_team = await w.another_team(team, you)
    expert = await w.expert(you, workspace=team)
    chat = _named(w)
    first = OutgoingMessage(message="Plan my week", message_id="m-1")
    await start_chat(
        await w.outside(you, CLAUDE, team),
        NewChat(chat_id=chat, expert_id=expert),
        first,
    )
    await prisma.models.Expert.prisma().update(
        where={"id": expert}, data={"teamId": other_team.team_id}
    )

    with pytest.raises(ChatRefusal) as refused:
        await start_chat(
            await w.outside(you, CLAUDE, other_team),
            NewChat(chat_id=chat, expert_id=expert),
            first,
        )

    assert refused.value.code == "chat_id_in_use"
    assert len(await w.handed_turns()) == 1


async def test_autogpts_kickoff_takes_up_none_of_an_apps_chats(w: World) -> None:
    """AutoGPT's kickoff with an expert returns the person's latest chat with
    it made in AutoGPT, or makes one: never a chat an app started with it,
    the newest or one under the kickoff's own id."""
    you = await w.account("you")
    expert = await w.expert(you)
    app = await w.outside(you, CLAUDE)
    under_the_kickoffs_id = w.name(
        expert_kickoff_session_id(you.user_id, expert, app.organization_id),
        "<kickoff id>",
    )
    w.chats.add(under_the_kickoffs_id)
    newest = _named(w)
    for chat in (under_the_kickoffs_id, newest):
        await start_chat(app, NewChat(chat_id=chat, expert_id=expert), PLAN)
    kickoff = {"expert_id": expert, "expert_kickoff": True}

    made = await w.request(you, "POST", "/api/chat/sessions", kickoff)
    again = await w.request(you, "POST", "/api/chat/sessions", kickoff)

    assert (made["status"], again["status"]) == (200, 200), (made, again)
    w.chats.add(made["body"]["id"])
    assert made["body"]["id"] not in (under_the_kickoffs_id, newest)
    assert again["body"]["id"] == made["body"]["id"]


async def test_an_apps_chat_is_made_by_start_chat_alone(w: World) -> None:
    """The create AutoGPT's own chat uses refuses an app's caller, so no
    edge makes an app's chat without the checks ``start_chat`` makes first."""
    you = await w.account("you")
    team = await w.organization(you)
    teams_expert = await w.expert(you, "team's expert", workspace=team)
    chat = _named(w)

    with pytest.raises(TypeError, match="start_chat"):
        await create_cloud_chat(
            await w.outside(you, CLAUDE),
            NewChat(chat_id=chat, expert_id=teams_expert),
            ChatRoute(),
        )

    assert await get_chat_session(chat, you.user_id) is None


async def test_autogpts_kickoff_passes_over_an_id_someone_else_holds(
    w: World,
) -> None:
    """Someone else's chat under the kickoff's own id: the kickoff is made
    under the next id, as for a reset expert's thread."""
    you = await w.account("you")
    someone = await w.account("someone")
    expert = await w.expert(you)
    taken = _kickoff_id(w, you.user_id, expert, (await _home(w, you)))
    held = await w.request(someone, "POST", "/api/chat/sessions", {"session_id": taken})
    assert held["status"] == 200, held

    made = await w.request(
        you, "POST", "/api/chat/sessions", {"expert_id": expert, "expert_kickoff": True}
    )

    assert made["status"] == 200, made
    w.chats.add(made["body"]["id"])
    assert made["body"]["id"] != taken


async def test_autogpts_kickoff_looks_at_so_many_ids_and_then_takes_a_fresh_one(
    w: World, caplog: pytest.LogCaptureFixture
) -> None:
    """Every id the kickoff looks at is held, by someone else's chats: it is
    made under a fresh id, not the next one along, and says so in the log."""
    you = await w.account("you")
    someone = await w.account("someone")
    expert = await w.expert(you)
    held = [_kickoff_id(w, you.user_id, expert, await _home(w, you))]
    while len(held) < model._KICKOFF_IDS_LOOKED_AT:
        held.append(kickoff_id_after(held[-1], "someone-else"))
    for chat_id in held:
        await create_chat_session(someone.user_id, dry_run=False, session_id=chat_id)

    made = await w.request(
        you, "POST", "/api/chat/sessions", {"expert_id": expert, "expert_kickoff": True}
    )

    assert made["status"] == 200, made
    w.chats.add(made["body"]["id"])
    assert made["body"]["id"] not in {*held, kickoff_id_after(held[-1], "someone-else")}
    assert "so it takes a fresh id" in caplog.text


async def test_autogpts_kickoff_keeps_one_id_however_often_the_expert_is_reset(
    w: World,
) -> None:
    """Each reset archives the person's thread with the expert, and the next
    kickoff is made under the id that follows from it: one id for every
    browser and for the hire's own kickoff, past more resets than the kickoff
    looks past other chats."""
    you = await w.account("you")
    expert = await w.expert(you)
    expected = _kickoff_id(w, you.user_id, expert, await _home(w, you))

    for _ in range(model._KICKOFF_IDS_LOOKED_AT + 1):
        made = await w.request(
            you,
            "POST",
            "/api/chat/sessions",
            {"expert_id": expert, "expert_kickoff": True},
        )
        assert made["status"] == 200, made
        assert made["body"]["id"] == expected
        await _archive_chats(you.user_id, expert)
        archived = await get_chat_session_metadata(expected)
        assert archived is not None and archived.archived_at is not None
        expected = kickoff_id_after(expected, archived.archived_at.isoformat())
        w.chats.add(expected)

    made = await w.request(
        you, "POST", "/api/chat/sessions", {"expert_id": expert, "expert_kickoff": True}
    )

    assert made["status"] == 200, made
    assert made["body"]["id"] == expected


async def test_an_app_at_its_personal_organizations_home_finds_its_chat_again(
    w: World,
) -> None:
    """A personal organization's chats are stored in its default team: a
    retried start from the organization's home adopts the chat it made
    there."""
    you = await w.account("you")
    org_id, _ = await get_user_default_team(you.user_id)
    assert org_id is not None
    home = ChatCaller.app(you.user_id, org_id, None, CLAUDE)
    chat = _named(w)
    first = OutgoingMessage(message="Plan my week", message_id="m-1")

    made = await start_chat(home, NewChat(chat_id=chat), first)
    retried = await start_chat(home, NewChat(chat_id=chat), first)

    assert retried.chat.session_id == made.chat.session_id == chat
    assert (made.outcome.delivery, retried.outcome.delivery) == ("started", "duplicate")
    assert len(await w.handed_turns()) == 1


@pytest.fixture
def w(world: World) -> World:
    return world


async def _home(w: World, account: Any) -> str:
    """The organization the person's own workspace is in."""
    return (await w.outside(account, CLAUDE)).organization_id


def _kickoff_id(w: World, user_id: str, expert: str, organization_id: str) -> str:
    chat_id = w.name(
        expert_kickoff_session_id(user_id, expert, organization_id), "<kickoff id>"
    )
    w.chats.add(chat_id)
    return chat_id


def _named(w: World) -> str:
    chat = w.name(str(uuid.uuid4()), "<app chat>")
    w.chats.add(chat)
    return chat


def _answer(refusal: ChatRefusal) -> tuple[str, int, object]:
    return (refusal.code, refusal.status_code, refusal.detail)
