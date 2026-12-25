"""Otto works with a person's own experts from wherever in their organization the
chat is. The app opens an organization in its own space, with no team, and the
experts are in General."""

import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import pytest_asyncio
from pydantic import BaseModel, ConfigDict, SecretStr

from backend.api.request_path.conftest import Account, Accounts
from backend.blocks.basic import FileStoreBlock
from backend.copilot import db as chat_db
from backend.copilot import expert_reach, gate, model, tools
from backend.copilot.context import get_workspace_manager, set_execution_context
from backend.copilot.executor.utils import CoPilotExecutionEntry
from backend.copilot.expert_context import build_expert_context
from backend.copilot.gate.held import _WAKE_KEY
from backend.copilot.model import (
    ChatSession,
    _get_session_lock,
    cache_chat_session,
    create_chat_session,
    get_chat_session,
    get_saved_chat_session,
    invalidate_session_cache,
)
from backend.copilot.sdk import session_waiter
from backend.copilot.sdk.first_turn_context import rebuild_first_turn_context
from backend.copilot.sdk.session_waiter import SessionResult
from backend.copilot.tools import (
    delegate_to_expert,
    delegated_answer,
    find_session,
    get_sub_session_result,
    hire_handoff,
    message_session,
    run_sub_session,
)
from backend.copilot.tools.expert_delegation import (
    resolve_target_expert,
    unknown_target_message,
)
from backend.copilot.tools.models import (
    ExpertChangeAppliedResponse,
    ExpertHandoffTask,
    ExpertSummary,
)
from backend.copilot.tree import HELD_IN_TREES_KEY, TurnEnvelope, root_envelope
from backend.data.db import prisma
from backend.data.model import OAuth2Credentials
from backend.data.workspace_internal import USER_UPLOAD_METADATA
from backend.integrations.credential_scope import credential_scope
from backend.integrations.creds_manager import IntegrationCredentialsManager
from backend.integrations.oauth.microsoft_services import COPILOT_SCOPES
from backend.util import clients
from backend.util import file as file_module
from backend.util import workspace as workspace_module
from backend.util.testing import cancel_left_running
from backend.util.workspace_storage import LocalWorkspaceStorage

pytestmark = pytest.mark.asyncio(loop_scope="session")


class Company(BaseModel):
    """Somebody with an expert, Noor, in General, whose chat with Otto is
    elsewhere in the organization; and a colleague with an expert too."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    person: Account
    org_id: str
    general: str
    noor: str
    colleagues: str
    otto: ChatSession
    turns: AsyncMock

    def shared(self) -> ChatSession:
        """The same chat, with other people in it."""
        return self.otto.model_copy(update={"is_multiplayer": True})


@pytest.fixture(params=["the organization's own space", "another team"])
def place(request: pytest.FixtureRequest) -> Literal["home", "team"]:
    return "home" if request.param.startswith("the organization") else "team"


@pytest_asyncio.fixture(loop_scope="session")
async def company(
    accounts: Accounts,
    monkeypatch: pytest.MonkeyPatch,
    place: Literal["home", "team"],
) -> AsyncIterator[Company]:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    monkeypatch.setattr(gate, "gate_mode", AsyncMock(return_value="off"))
    # The expert's turn itself. Everything before and after it is real.
    turns = AsyncMock(return_value=("running", SessionResult()))
    monkeypatch.setattr(delegate_to_expert, "run_copilot_turn_via_queue", turns)
    person, colleague = await accounts.personal(), await accounts.personal()
    org_id, general = await accounts.team_org(person)
    await accounts.join(colleague, org_id, general)
    squad = await accounts.team(org_id, person)
    otto = await create_chat_session(
        person.user_id,
        dry_run=False,
        organization_id=org_id,
        team_id=None if place == "home" else squad,
        origin="interactive",
    )
    assert otto.team_id == (None if place == "home" else squad)
    yield Company(
        person=person,
        org_id=org_id,
        general=general,
        noor=await _expert(person, org_id, general, "Noor"),
        colleagues=await _expert(colleague, org_id, general, "Theirs"),
        otto=otto,
        turns=turns,
    )


async def test_otto_is_told_who_they_are(company: Company) -> None:
    async def told(*, others_read: bool) -> str:
        blocks = await build_expert_context(
            company.person.user_id,
            None,
            organization_id=company.org_id,
            team_id=company.otto.team_id,
            others_read=others_read,
        )
        [roster] = [block for block in blocks if block.tag == "team_context"]
        return roster.head + "".join(roster.items)

    roster = await told(others_read=False)
    assert "The user has hired these experts" in roster
    assert company.noor in roster and company.colleagues not in roster
    # Everybody in the chat would read what Otto does with them.
    assert company.noor not in await told(others_read=True)


@pytest.mark.parametrize("named", ["id", "name"])
async def test_otto_hands_one_a_task_and_reads_the_result(
    company: Company, named: str
) -> None:
    asked = {
        "expert_id": company.noor if named == "id" else "noor",
        "prompt": "Sum up the week.",
    }
    handed = await _tool(company.otto, "delegate_to_expert", **asked)

    assert handed["type"] != "error", handed
    thread = await get_chat_session(handed["sub_session_id"])
    # The expert works where it always does.
    assert thread is not None and thread.expert_id == company.noor
    assert (thread.organization_id, thread.team_id) == (company.org_id, company.general)
    assert company.general in handed["sub_autopilot_session_link"]

    # As the turn stores the task and its answer.
    turn = company.turns.await_args
    assert turn is not None
    await _stored(**turn.kwargs)
    await _said(thread, "The week was quiet.", sequence=1)
    result = await _tool(
        company.otto, "get_sub_session_result", sub_session_id=thread.session_id
    )
    assert "The week was quiet." in json.dumps(result)
    # Other chats of theirs handed nothing over, so they read no result: one in
    # the expert's own team, and one in another organization.
    for place in ((company.org_id, company.general), (None, None)):
        another = await create_chat_session(
            company.person.user_id,
            dry_run=False,
            organization_id=place[0],
            team_id=place[1],
        )
        unknown = await _tool(
            another, "get_sub_session_result", sub_session_id=thread.session_id
        )
        assert "No sub-session" in unknown["message"]

    again = await _tool(
        company.otto,
        "delegate_to_expert",
        **asked,
        delegated_session_id=thread.session_id,
    )
    assert again["sub_session_id"] == thread.session_id, again


async def test_what_an_expert_without_a_team_was_handed_is_read_too(
    company: Company, place: Literal["home", "team"]
) -> None:
    """It works in the organization's own space, and its chats are there."""
    solo = await _expert(company.person, company.org_id, None, "Solo")
    handed = await _tool(
        company.otto, "delegate_to_expert", expert_id=solo, prompt="Sum up the week."
    )
    assert handed["type"] != "error", handed
    thread = await get_chat_session(handed["sub_session_id"])
    assert thread is not None
    assert (thread.organization_id, thread.team_id) == (company.org_id, None)
    turn = company.turns.await_args
    assert turn is not None
    await _stored(**turn.kwargs)
    await _said(thread, "The week was quiet.", sequence=1)

    result = await _tool(
        company.otto, "get_sub_session_result", sub_session_id=thread.session_id
    )
    assert "The week was quiet." in json.dumps(result)
    assert await _reaches(company.otto, thread)

    # With other people in the chat only the experts of its own place, both ways.
    shared, near = company.shared(), place == "home"
    company.turns.reset_mock()
    again = await _tool(shared, "delegate_to_expert", expert_id=solo, prompt="Go.")
    assert (again["type"] != "error") is near, again
    assert company.turns.await_count == int(near)
    # Beyond the result it asked for, it reads no chat only its person can open.
    assert not await _reaches(shared, thread)
    result = await _tool(
        shared, "get_sub_session_result", sub_session_id=thread.session_id
    )
    assert ("The week was quiet." in json.dumps(result)) is near


async def test_a_name_two_experts_share_is_asked_about(
    company: Company, accounts: Accounts
) -> None:
    legal = await accounts.team(company.org_id, company.person)
    await prisma.team.update(where={"id": legal}, data={"name": "Legal"})
    other = await _expert(company.person, company.org_id, legal, "Noor")

    unclear = await _tool(
        company.otto, "delegate_to_expert", expert_id="Noor", prompt="Go."
    )

    assert unclear["type"] == "error"
    for named in ("in the team General", "in the team Legal", company.noor, other):
        assert named in unclear["message"], unclear
    company.turns.assert_not_awaited()


async def test_otto_finds_its_own_places_chats_without_the_experts(
    company: Company, monkeypatch: pytest.MonkeyPatch
) -> None:
    near = await create_chat_session(
        company.person.user_id,
        dry_run=False,
        organization_id=company.org_id,
        team_id=company.otto.team_id,
    )
    monkeypatch.setattr(
        find_session, "experts_elsewhere", AsyncMock(side_effect=RuntimeError("down"))
    )
    found = await _tool(company.otto, "find_session")
    assert [s["session_id"] for s in found["sessions"]] == [near.session_id]


async def test_a_new_hire_starts_on_its_first_task(company: Company) -> None:
    applied = ExpertChangeAppliedResponse(
        message="Noor joined.",
        session_id=company.otto.session_id,
        kind="hire",
        expert=ExpertSummary(id=company.noor, name="Noor", role="Analyst"),
    )
    task = ExpertHandoffTask(title="The week", brief="Sum up the week.")

    sent = await hire_handoff.hand_off_to_new_hire(
        company.person.user_id, company.otto, applied, task
    )

    assert sent.handoff is not None and sent.handoff.status == "sent", sent
    assert sent.handoff.link and company.general in sent.handoff.link


async def test_otto_reads_and_messages_the_persons_chats_with_them(
    company: Company,
) -> None:
    person = company.person.user_id
    noors = await create_chat_session(person, dry_run=False, expert_id=company.noor)
    await _said(noors, "Here is the report.")
    ottos = await create_chat_session(
        person,
        dry_run=False,
        organization_id=company.org_id,
        team_id=company.general,
    )
    # Nothing is sent from a dry run, so only the chat's reach is asked.
    dry = company.otto.model_copy(deep=True)
    dry.metadata.dry_run = True

    async def message(chat: ChatSession, sender: ChatSession) -> str:
        sent = await _tool(
            sender, "message_session", session_id=chat.session_id, message="Hello"
        )
        return sent["message"]

    listed = await _tool(company.otto, "list_expert_chats")
    assert [chat["session_id"] for chat in listed["chats"]] == [noors.session_id]
    read = await _tool(company.otto, "read_expert_chat", session_id=noors.session_id)
    assert [m["content"] for m in read["messages"]] == ["Here is the report."]
    found = await _tool(company.otto, "find_session")
    assert [s["session_id"] for s in found["sessions"]] == [noors.session_id]
    one = await _tool(company.otto, "find_session", expert_id=company.noor)
    assert len(one["sessions"]) == 1
    assert "Dry run" in await message(noors, dry)
    # Their chat with Otto in another team stays that team's.
    assert "No session" in await message(ottos, dry)

    # With other people in the chat, none of it.
    shared = company.shared()
    assert (await _tool(shared, "list_expert_chats"))["type"] == "error"
    refused = await _tool(shared, "read_expert_chat", session_id=noors.session_id)
    assert refused["type"] == "error"
    assert (await _tool(shared, "find_session"))["type"] == "error"
    shared_dry = dry.model_copy(update={"is_multiplayer": True})
    assert "No session" in await message(noors, shared_dry)


async def test_a_page_promises_only_chats_there_are(company: Company) -> None:
    person = company.person.user_id
    former = await _expert(company.person, company.org_id, company.general, "Former")
    chats = [
        await create_chat_session(person, dry_run=False, expert_id=expert)
        for expert in (company.noor, former, company.noor)
    ]
    for minutes, chat in enumerate(chats):
        await _last_used(chat, minutes)
    # Newest first, theirs is between Noor's two.
    await prisma.expert.update(where={"id": former}, data={"isArchived": True})

    async def page(**asked: int) -> tuple[list[str], int | None]:
        listed = await _tool(company.otto, "list_expert_chats", limit=1, **asked)
        return [c["session_id"] for c in listed["chats"]], listed.get("next_offset")

    assert await page() == ([chats[2].session_id], 1)
    assert await page(offset=1) == ([chats[0].session_id], None)


async def test_the_expert_answers_on_the_login_the_person_picked(
    company: Company, api: httpx.AsyncClient
) -> None:
    """As when they open the expert's chat themselves: which logins a chat is
    offered goes by the person and the organization, not by the team."""
    person = company.person
    login = OAuth2Credentials(
        provider="microsoft_365_copilot",
        access_token=SecretStr("token"),
        refresh_token=SecretStr("refresh"),
        scopes=list(COPILOT_SCOPES),
        title="Work",
    )
    with credential_scope(company.org_id):
        await IntegrationCredentialsManager().create(person.user_id, login)
    picked = {
        "llm_auth_provider": "microsoft_365_copilot",
        "llm_credential_id": login.id,
    }
    opened = await api.post(
        "/api/chat/sessions",
        json={"expert_id": company.noor, **picked},
        headers=person.headers(company.org_id, company.general),
    )
    assert opened.status_code == 200, opened.text

    company.otto.metadata.llm_auth_provider = "microsoft_365_copilot"
    company.otto.metadata.llm_credential_id = login.id
    handed = await _tool(
        company.otto, "delegate_to_expert", expert_id=company.noor, prompt="Go."
    )

    for session_id in (opened.json()["id"], handed["sub_session_id"]):
        thread = await get_chat_session(session_id)
        assert thread is not None and thread.team_id == company.general
        assert thread.metadata.llm_auth_provider == "microsoft_365_copilot"
        assert thread.metadata.llm_credential_id == login.id


async def test_a_result_isnt_read_once_the_experts_team_is_closed_to_them(
    company: Company, accounts: Accounts
) -> None:
    person = company.person
    legal = await accounts.team(company.org_id, person)
    ada = await _expert(person, company.org_id, legal, "Ada")
    handed = await _tool(
        company.otto, "delegate_to_expert", expert_id=ada, prompt="Read the contract."
    )
    thread = await get_chat_session(handed["sub_session_id"])
    assert thread is not None and thread.team_id == legal
    await _said(thread, "Clause 4 is missing.")
    asked = {"sub_session_id": thread.session_id, "wait_if_running": 0}
    known = await _tool(company.otto, "get_sub_session_result", **asked)
    assert "No sub-session" not in known["message"]

    await prisma.teammember.delete_many(
        where={"teamId": legal, "userId": person.user_id}
    )

    refused = await _tool(company.otto, "get_sub_session_result", **asked)
    assert "No sub-session" in refused["message"]
    assert "Clause 4" not in json.dumps(refused)
    read = await _tool(company.otto, "read_expert_chat", session_id=thread.session_id)
    assert read["type"] == "error"
    assert await resolve_target_expert(person.user_id, ada, company.otto) is None


async def test_an_expert_answers_the_chat_that_wrote_to_it(
    company: Company, monkeypatch: pytest.MonkeyPatch
) -> None:
    person = company.person.user_id
    noors = await create_chat_session(person, dry_run=False, expert_id=company.noor)

    woken = AsyncMock(side_effect=_stored)
    monkeypatch.setattr(message_session, "try_enqueue_turn", woken)

    async def write(sender: ChatSession, to: str) -> dict[str, Any]:
        return await _tool(sender, "message_session", session_id=to, message="Hello")

    # Not before it was written to.
    assert "No session" in (await write(noors, company.otto.session_id))["message"]
    assert (await write(company.otto, noors.session_id))["delivery"] == "woke"

    asked = await get_chat_session(noors.session_id)
    assert asked is not None
    another = await create_chat_session(
        person,
        dry_run=False,
        organization_id=company.org_id,
        team_id=company.otto.team_id,
    )
    assert "No session" in (await write(asked, another.session_id))["message"]
    answered = await write(asked, company.otto.session_id)
    assert answered["delivery"] == "woke", answered
    turn = woken.await_args
    assert turn is not None
    assert (turn.kwargs["session_id"], turn.kwargs["team_id"]) == (
        company.otto.session_id,
        company.otto.team_id,
    )

    # Others are in the chat by now, and would read the answer.
    await prisma.chatsession.update(
        where={"id": company.otto.session_id}, data={"isMultiplayer": True}
    )
    await invalidate_session_cache(company.otto.session_id)
    assert "No session" in (await write(asked, company.otto.session_id))["message"]


@pytest.mark.parametrize("again", [False, True], ids=["at-once", "one-hop-later"])
async def test_what_a_shared_chat_hands_on_keeps_to_its_team(
    company: Company,
    accounts: Accounts,
    monkeypatch: pytest.MonkeyPatch,
    again: bool,
) -> None:
    """The thread is private, but its answer goes back to a chat that others read."""
    person = company.person.user_id
    queue = _real_dispatch(monkeypatch)
    noors = await create_chat_session(person, dry_run=False, expert_id=company.noor)
    await _said(noors, "Here is the report.")
    legal = await accounts.team(company.org_id, company.person)
    near, nearer = [
        await _expert(company.person, company.org_id, legal, name)
        for name in ("Near", "Nearer")
    ]

    async def handed_on(shared: bool) -> bool:
        """Whether a chat that Otto's chat in Legal hands work to reaches Noor."""
        start = await create_chat_session(
            person, dry_run=False, organization_id=company.org_id, team_id=legal
        )
        if shared:
            await prisma.chatsession.update(
                where={"id": start.session_id}, data={"isMultiplayer": True}
            )
            start = start.model_copy(update={"is_multiplayer": True})
        chat, envelope = start, _a_turn_of(start)
        for expert in (near, nearer)[: 2 if again else 1]:
            handed = await _tool(
                chat,
                "delegate_to_expert",
                envelope=envelope,
                expert_id=expert,
                prompt="Go.",
                wait_for_result=0,
            )
            assert handed["type"] != "error", handed
            turn = queue[-1]
            assert turn.envelope is not None
            loaded = await get_chat_session(turn.session_id)
            assert loaded is not None
            chat, envelope = loaded, turn.envelope
        by_its_turn = await _reaches(chat, noors, envelope)
        # The person writes there later: a turn of its own, in a chat whose
        # answers still go back.
        await chat_db.add_chat_message(
            session_id=chat.session_id,
            role="user",
            sequence=0,
            content=queue[-1].message,
            metadata=queue[-1].message_metadata,
        )
        await invalidate_session_cache(chat.session_id)
        loaded = await get_chat_session(chat.session_id)
        assert loaded is not None
        assert await _reaches(loaded, noors, _a_turn_of(loaded)) is by_its_turn
        return by_its_turn

    assert await handed_on(shared=False)
    assert not await handed_on(shared=True)


async def test_an_expert_a_shared_chat_wrote_to_keeps_to_its_team(
    company: Company, accounts: Accounts, monkeypatch: pytest.MonkeyPatch
) -> None:
    person = company.person.user_id
    noors = await create_chat_session(person, dry_run=False, expert_id=company.noor)
    legal = await accounts.team(company.org_id, company.person)
    near = await _expert(company.person, company.org_id, legal, "Near")
    nears = await create_chat_session(person, dry_run=False, expert_id=near)
    shared = (
        await create_chat_session(
            person, dry_run=False, organization_id=company.org_id, team_id=legal
        )
    ).model_copy(update={"is_multiplayer": True})
    monkeypatch.setattr(message_session, "try_enqueue_turn", _stored)

    assert await _reaches(nears, noors)
    sent = await _tool(
        shared, "message_session", session_id=nears.session_id, message="Look."
    )
    assert sent["delivery"] == "woke", sent
    written_to = await get_chat_session(nears.session_id)
    assert written_to is not None
    assert not await _reaches(written_to, noors)


async def test_a_chat_outside_its_experts_team_is_in_nobodys_reach(
    company: Company, accounts: Accounts
) -> None:
    """Listed, found and read go by one rule."""
    legal = await accounts.team(company.org_id, company.person)
    chat = await create_chat_session(
        company.person.user_id, dry_run=False, expert_id=company.noor
    )
    assert await _reaches(company.otto, chat)
    await prisma.chatsession.update(
        where={"id": chat.session_id}, data={"teamId": legal}
    )
    await invalidate_session_cache(chat.session_id)
    assert not await _reaches(company.otto, chat)


@pytest.mark.parametrize("tool", ["delegate_to_expert", "get_sub_session_result"])
@pytest.mark.parametrize("change", ["others joined", "access was lost"])
async def test_a_waited_for_answer_asks_again(
    company: Company,
    accounts: Accounts,
    monkeypatch: pytest.MonkeyPatch,
    tool: str,
    change: str,
) -> None:
    person = company.person.user_id
    legal = await accounts.team(company.org_id, company.person)
    ada = await _expert(company.person, company.org_id, legal, "Ada")
    handed = await _tool(
        company.otto, "delegate_to_expert", expert_id=ada, prompt="Read it."
    )
    thread = await get_chat_session(handed["sub_session_id"])
    assert thread is not None
    turn = company.turns.await_args
    assert turn is not None
    await _stored(**turn.kwargs)

    async def meanwhile(**_: Any) -> tuple[str, SessionResult]:
        await _said(thread, "Clause 4 is missing.", sequence=1)
        if change == "others joined":
            await prisma.chatsession.update(
                where={"id": company.otto.session_id}, data={"isMultiplayer": True}
            )
        else:
            await prisma.teammember.delete_many(
                where={"teamId": legal, "userId": person}
            )
        return "completed", SessionResult(response_text="Clause 4 is missing.")

    company.turns.side_effect = meanwhile
    monkeypatch.setattr(get_sub_session_result, "wait_for_session_result", meanwhile)
    asked = (
        {"expert_id": ada, "prompt": "Again."}
        if tool == "delegate_to_expert"
        else {"sub_session_id": thread.session_id, "wait_if_running": 5}
    )
    answer = await _tool(company.otto, tool, **asked)

    assert answer["type"] == "error", answer
    assert "Clause 4" not in json.dumps(answer)


@pytest.mark.parametrize("change", ["others joined", "access was lost"])
async def test_an_answer_read_by_name_asks_again(
    company: Company,
    accounts: Accounts,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    """Reading how the task stands can wait for a save that runs."""
    legal = await accounts.team(company.org_id, company.person)
    ada = await _expert(company.person, company.org_id, legal, "Ada")
    handed = await _tool(
        company.otto, "delegate_to_expert", expert_id=ada, prompt="Read it."
    )
    thread = await get_chat_session(handed["sub_session_id"])
    turn = company.turns.await_args
    assert thread is not None and turn is not None
    await _stored(**turn.kwargs)
    await _said(thread, "Clause 4 is missing.", sequence=1)
    # What waits there is the person's.
    await prisma.chatsession.update(
        where={"id": thread.session_id}, data={"chatStatus": "queued"}
    )
    await invalidate_session_cache(thread.session_id)
    asked = {
        "sub_session_id": thread.session_id,
        "task_id": handed["task_id"],
        "wait_if_running": 5,
    }
    before = await _tool(company.otto, "get_sub_session_result", **asked)
    assert before["response"] == "Clause 4 is missing.", before

    async def meanwhile(session_id: str, **how: bool) -> ChatSession | None:
        saved = await get_saved_chat_session(session_id, **how)
        if change == "others joined":
            await prisma.chatsession.update(
                where={"id": company.otto.session_id}, data={"isMultiplayer": True}
            )
        else:
            await prisma.teammember.delete_many(
                where={"teamId": legal, "userId": company.person.user_id}
            )
        return saved

    monkeypatch.setattr(delegated_answer, "get_saved_chat_session", meanwhile)
    answer = await _tool(company.otto, "get_sub_session_result", **asked)

    assert answer["type"] == "error", answer
    assert "Clause 4" not in json.dumps(answer)


@pytest.mark.parametrize("went_on", ["they wrote", "their own card was answered"])
@pytest.mark.parametrize("change", ["nothing", "access was lost"])
async def test_the_result_is_the_tasks_while_the_person_goes_on_there(
    company: Company, monkeypatch: pytest.MonkeyPatch, went_on: str, change: str
) -> None:
    """In the expert's own team, where the person writes too: what they are told
    there isn't Otto's to read, and nothing is once they lose the team."""
    handed = await _tool(
        company.otto,
        "delegate_to_expert",
        envelope=_a_turn_of(company.otto),
        expert_id=company.noor,
        prompt="Sum up the week.",
    )
    thread = await get_chat_session(handed["sub_session_id"])
    assert thread is not None and thread.team_id == company.general
    turn = company.turns.await_args
    assert turn is not None
    await _stored(**turn.kwargs)

    async def meanwhile(**_: Any) -> tuple[str, SessionResult]:
        await _said(thread, "The week was quiet.", sequence=1)
        await chat_db.add_chat_message(
            session_id=thread.session_id,
            role="user",
            sequence=2,
            content="Between us",
            metadata=(
                {_WAKE_KEY: True, HELD_IN_TREES_KEY: ["a-turn-of-theirs"]}
                if went_on == "their own card was answered"
                else None
            ),
        )
        await _said(thread, "Private", sequence=3)
        if change == "access was lost":
            await prisma.teammember.delete_many(
                where={"teamId": company.general, "userId": company.person.user_id}
            )
        return "completed", SessionResult(response_text="Private")

    monkeypatch.setattr(get_sub_session_result, "wait_for_session_result", meanwhile)
    waited = {"sub_session_id": thread.session_id, "wait_if_running": 5}
    later = {"sub_session_id": thread.session_id, "wait_if_running": 0}

    for asked in (waited, later):
        result = await _tool(company.otto, "get_sub_session_result", **asked)
        assert "Private" not in json.dumps(result)
        if change == "nothing":
            assert result["response"] == "The week was quiet.", result
        else:
            assert "No sub-session" in result["message"]
            assert "quiet" not in json.dumps(result)


@pytest.mark.parametrize("tool", ["delegate_to_expert", "get_sub_session_result"])
@pytest.mark.parametrize("saved", ["in time", "slowly", "not at all", "but not cached"])
@pytest.mark.parametrize("went_on", [False, True])
async def test_a_waiting_chat_gets_what_was_saved_not_what_was_streamed(
    company: Company,
    monkeypatch: pytest.MonkeyPatch,
    tool: str,
    saved: str,
    went_on: bool,
) -> None:
    """The person can write while the expert works, and the same turn answers them."""
    handed = await _tool(
        company.otto,
        "delegate_to_expert",
        envelope=_a_turn_of(company.otto),
        expert_id=company.noor,
        prompt="Sum up the week.",
    )
    thread_id = handed["sub_session_id"]
    first = company.turns.await_args
    assert first is not None
    if tool == "get_sub_session_result":
        await _stored(**first.kwargs)
    reading, waits_for_the_save = asyncio.Event(), asyncio.Event()
    saving: list[asyncio.Task[Any]] = []

    async def reads(session_id: str, **how: bool) -> ChatSession | None:
        reading.set()
        return await get_saved_chat_session(session_id, **how)

    @asynccontextmanager
    async def lock(session_id: str) -> AsyncIterator[bool]:
        if reading.is_set():
            waits_for_the_save.set()
        async with _get_session_lock(session_id) as locked:
            yield locked

    async def save(asked: dict[str, Any] | None) -> None:
        rows = [
            ("user", asked["message"], asked["message_metadata"]) if asked else None,
            ("assistant", "Quiet, mostly.", None),
            ("user", "Between us", None) if went_on else None,
            ("assistant", "Private", None) if went_on else None,
        ]
        for sequence, row in enumerate(rows):
            if row is not None:
                role, content, metadata = row
                await chat_db.add_chat_message(
                    session_id=thread_id,
                    role=role,
                    sequence=sequence,
                    content=content,
                    metadata=metadata,
                )

    async def save_slowly(asked: dict[str, Any] | None, begun: asyncio.Event) -> None:
        async with _get_session_lock(thread_id):
            begun.set()
            # Nothing is saved before the read waits: one that doesn't finds nothing.
            await waits_for_the_save.wait()
            await save(asked)
        await invalidate_session_cache(thread_id)

    async def streams(**turn: Any) -> tuple[str, SessionResult]:
        asked = turn if tool == "delegate_to_expert" else None
        if saved == "slowly":
            begun = asyncio.Event()
            saving.append(asyncio.create_task(save_slowly(asked, begun)))
            await begun.wait()
        elif saved != "not at all":
            before = await get_chat_session(thread_id)
            await save(asked)
            if saved == "but not cached":
                assert before is not None
                await cache_chat_session(before)
            else:
                await invalidate_session_cache(thread_id)
        return "completed", SessionResult(response_text="Quiet, mostly. Private")

    monkeypatch.setattr(delegated_answer, "get_saved_chat_session", reads)
    monkeypatch.setattr(model, "_get_session_lock", lock)
    company.turns.side_effect = streams
    monkeypatch.setattr(get_sub_session_result, "wait_for_session_result", streams)
    try:
        if tool == "delegate_to_expert":
            waited = await _tool(
                company.otto,
                tool,
                envelope=_a_turn_of(company.otto),
                expert_id=company.noor,
                prompt="Sum up the week.",
                delegated_session_id=thread_id,
            )
        else:
            waited = await _tool(
                company.otto, tool, sub_session_id=thread_id, wait_if_running=5
            )
    finally:
        # Through by now, unless the read didn't wait for it.
        await cancel_left_running(*saving)

    assert "Private" not in json.dumps(waited)
    if saved == "not at all":
        assert waited["status"] == "error", waited
        assert waited["sub_autopilot_session_link"]
        assert "Quiet" not in json.dumps(waited)
    else:
        assert (waited["status"], waited["response"]) == ("completed", "Quiet, mostly.")


async def test_each_task_of_a_thread_is_read_by_its_own_name(company: Company) -> None:
    """Two in the same thread, one after the other, as Otto hands them over and asks."""
    named: list[str] = []
    thread_id = ""
    for turn, answer in enumerate(("The week was quiet.", "The month was loud.")):
        handed = await _tool(
            company.otto,
            "delegate_to_expert",
            envelope=_a_turn_of(company.otto),
            expert_id=company.noor,
            prompt="Sum it up.",
            delegated_session_id=thread_id,
        )
        named.append(handed["task_id"])
        thread_id = handed["sub_session_id"]
        sent = company.turns.await_args
        assert sent is not None
        await chat_db.add_chat_message(
            session_id=thread_id,
            role="user",
            sequence=2 * turn,
            content=sent.kwargs["message"],
            metadata=sent.kwargs["message_metadata"],
        )
        await chat_db.add_chat_message(
            session_id=thread_id,
            role="assistant",
            sequence=2 * turn + 1,
            content=answer,
        )
        await invalidate_session_cache(thread_id)

    async def ask(**name: str) -> dict[str, Any]:
        return await _tool(
            company.otto, "get_sub_session_result", sub_session_id=thread_id, **name
        )

    first, second = [await ask(task_id=name) for name in named]
    assert (first["response"], first["task_id"]) == ("The week was quiet.", named[0])
    assert (second["response"], second["task_id"]) == ("The month was loud.", named[1])
    # Without a name, the last one, and which one that was.
    last = await ask()
    assert (last["response"], last["task_id"]) == ("The month was loud.", named[1])
    unknown = await ask(task_id=str(uuid.uuid4()))
    assert unknown["status"] == "error" and "response" not in unknown


async def test_a_file_a_block_saved_is_named_with_the_answer(
    company: Company, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A block names what it saved as a link, not in a field. A file of the person's
    that the expert read is not its own, and other files take none of its places."""
    monkeypatch.setattr(
        workspace_module,
        "get_workspace_storage",
        AsyncMock(return_value=LocalWorkspaceStorage(str(tmp_path / "workspaces"))),
    )
    monkeypatch.setattr(file_module, "TEMP_DIR", tmp_path / "runs")
    monkeypatch.setattr(run_sub_session, "_WORKSPACE_FILE_MANIFEST_LIMIT", 1)
    # Neither has a virus scanner to ask here.
    for module in (file_module, workspace_module):
        monkeypatch.setattr(module, "scan_content_safe", AsyncMock())
    handed = await _tool(
        company.otto, "delegate_to_expert", expert_id=company.noor, prompt="Draw it."
    )
    thread = await get_chat_session(handed["sub_session_id"])
    turn = company.turns.await_args
    assert thread is not None and turn is not None
    await _stored(**turn.kwargs)
    set_execution_context(thread.user_id, thread)
    ran = await tools.execute_tool(
        "run_capability",
        {
            "id": f"block:{FileStoreBlock().id}",
            "input": {"file_in": "data:text/plain;base64,aGVsbG8="},
        },
        thread.user_id,
        thread,
        "call-1",
        disabled_groups=(),
        disabled_tools=(),
    )
    output = str(ran.output)
    assert "workspace://" in output, output
    manager = await get_workspace_manager(thread.user_id, thread.session_id)
    theirs = await manager.write_file(
        b"theirs", "theirs.txt", metadata=USER_UPLOAD_METADATA
    )
    await manager.write_file(b"newer", "newer.txt")
    await chat_db.add_chat_message(
        session_id=thread.session_id,
        role="assistant",
        sequence=1,
        tool_calls=[
            {"id": each, "function": {"name": "run_capability", "arguments": "{}"}}
            for each in ("call-1", "call-2")
        ],
    )
    await chat_db.add_chat_message(
        session_id=thread.session_id,
        role="tool",
        sequence=3,
        content=json.dumps({"files": [{"file_id": theirs.id}]}),
        tool_call_id="call-2",
    )
    await chat_db.add_chat_message(
        session_id=thread.session_id,
        role="tool",
        sequence=2,
        content=output,
        tool_call_id="call-1",
    )
    await _said(thread, "Here it is.", sequence=4)

    told = await _tool(
        company.otto, "get_sub_session_result", sub_session_id=thread.session_id
    )

    assert told["response"] == "Here it is.", told
    [file] = told["sub_workspace_files"]
    assert f"workspace://{file['file_id']}#" in output


async def test_an_expert_answers_from_a_long_chat(
    company: Company, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A long chat is loaded from its end, without the message that wrote to it."""
    noors = await create_chat_session(
        company.person.user_id, dry_run=False, expert_id=company.noor
    )
    await chat_db.add_chat_message(
        session_id=noors.session_id,
        role="user",
        sequence=0,
        content="Hello",
        metadata={"from_session_id": company.otto.session_id},
    )
    monkeypatch.setattr(expert_reach, "MAX_LOADED_CHAT_MESSAGES", 0)
    another = await create_chat_session(
        company.person.user_id,
        dry_run=False,
        organization_id=company.org_id,
        team_id=company.otto.team_id,
    )
    for chat, answers in ((company.otto, True), (another, False)):
        may = await expert_reach.may_answer(company.person.user_id, chat, noors)
        assert may is answers

    if team := company.otto.team_id:
        await prisma.teammember.delete_many(
            where={"teamId": team, "userId": company.person.user_id}
        )
        assert not await expert_reach.may_answer(
            company.person.user_id, company.otto, noors
        )


async def test_the_roster_after_a_compaction_is_the_first_turns(
    company: Company,
) -> None:
    async def told(session: ChatSession, *, by_its_turn: bool = False) -> str:
        envelope = _a_turn_of(session).model_copy(update={"own_team_only": by_its_turn})
        set_execution_context(company.person.user_id, session, envelope=envelope)
        blocks = await rebuild_first_turn_context(
            session, company.person.user_id, env_ctx=""
        )
        return "".join(b.head + "".join(b.items) for b in blocks)

    assert company.noor in await told(company.otto)
    assert company.noor not in await told(company.shared())
    # The person's own chat, but its turn works for one that others read.
    assert company.noor not in await told(company.otto, by_its_turn=True)


async def test_a_chat_kept_to_its_team_says_why(company: Company) -> None:
    person, otto = company.person.user_id, company.otto

    async def refused(session: ChatSession, *, by_its_turn: bool = False) -> str:
        envelope = _a_turn_of(session).model_copy(update={"own_team_only": by_its_turn})
        set_execution_context(person, session, envelope=envelope)
        return await unknown_target_message(person, "Nobody", None, session)

    limited = otto.model_copy(
        update={"external_team_id_restriction": otto.team_id or "a-team"}
    )
    for said, why in (
        (await refused(company.shared()), "more people than the user read it"),
        (await refused(limited), "the access it was opened with is limited"),
        (await refused(otto, by_its_turn=True), "it works for a chat with that limit"),
    ):
        assert f"only work with its own team's experts, because {why}" in said
        assert company.noor not in said
        assert "If the user has such an expert elsewhere" in said

    alone = await refused(otto)
    assert "own team's experts" not in alone and company.noor in alone


async def test_a_chat_in_no_team_is_with_no_expert_elsewhere(company: Company) -> None:
    noors = await create_chat_session(
        company.person.user_id, dry_run=False, expert_id=company.noor
    )
    in_a_team = company.otto.model_copy(update={"team_id": str(uuid.uuid4())})
    assert noors.team_id is not None
    elsewhere = {company.noor: noors.team_id}
    assert expert_reach.chat_in_reach(noors, in_a_team, elsewhere)

    in_none = noors.model_copy(update={"team_id": None})
    for reached in (elsewhere, {}):
        assert not expert_reach.chat_in_reach(in_none, in_a_team, reached)


async def test_who_stays_out_of_reach(company: Company, accounts: Accounts) -> None:
    person = company.person.user_id

    async def reached(reference: str, session: ChatSession) -> bool:
        return await resolve_target_expert(person, reference, session) is not None

    assert await reached(company.noor, company.otto)
    assert not await reached(company.noor, company.shared())
    limited = company.otto.model_copy(
        update={"external_team_id_restriction": company.otto.team_id or "a-team"}
    )
    assert not await reached(company.noor, limited)

    # Somebody else's, and their own in another organization.
    assert not await reached(company.colleagues, company.otto)
    other_org, other_general = await accounts.team_org(company.person)
    assert not await reached(
        await _expert(company.person, other_org, other_general, "Max"), company.otto
    )

    refused = await _tool(
        company.shared(), "delegate_to_expert", expert_id="Noor", prompt="Go."
    )
    assert refused["type"] == "error" and company.noor not in refused["message"]
    company.turns.assert_not_awaited()

    await prisma.expert.update(where={"id": company.noor}, data={"isArchived": True})
    assert not await reached("Noor", company.otto)
    assert not await reached(company.noor, company.otto)


async def _expert(person: Account, org_id: str, team_id: str | None, name: str) -> str:
    expert = await prisma.expert.create(
        data={
            "name": name,
            "role": "Analyst",
            "identity": f"You are {name}.",
            "ownerUserId": person.user_id,
            "organizationId": org_id,
            "teamId": team_id,
        }
    )
    return expert.id


async def _reaches(
    chat: ChatSession, noors: ChatSession, envelope: TurnEnvelope | None = None
) -> bool:
    """Whether *chat* reaches *noors*, by every tool that could."""
    found = await _tool(chat, "find_session", envelope=envelope)
    listed = await _tool(chat, "list_expert_chats", envelope=envelope)
    read = await _tool(
        chat, "read_expert_chat", envelope=envelope, session_id=noors.session_id
    )
    seen = {
        noors.session_id in json.dumps(found),
        noors.session_id in json.dumps(listed),
        read["type"] != "error",
    }
    assert len(seen) == 1, (found, listed, read)
    return seen.pop()


def _a_turn_of(chat: ChatSession) -> TurnEnvelope:
    """One its person starts."""
    return root_envelope(str(uuid.uuid4()), session_id=chat.session_id)


def _real_dispatch(monkeypatch: pytest.MonkeyPatch) -> list[CoPilotExecutionEntry]:
    """Turns are started as in production and end up here instead of the queue."""
    published: list[CoPilotExecutionEntry] = []

    async def publish(*, message: str, **_: Any) -> None:
        published.append(CoPilotExecutionEntry.model_validate_json(message))

    monkeypatch.setattr(
        clients,
        "get_async_copilot_queue",
        AsyncMock(return_value=MagicMock(publish_message=publish)),
    )
    monkeypatch.setattr(
        delegate_to_expert,
        "run_copilot_turn_via_queue",
        session_waiter.run_copilot_turn_via_queue,
    )
    return published


async def _stored(**turn: Any) -> None:
    """As the message a turn starts with is stored."""
    await chat_db.add_chat_message(
        session_id=turn["session_id"],
        role="user",
        sequence=0,
        content=turn["message"],
        metadata=turn["message_metadata"],
    )
    await invalidate_session_cache(turn["session_id"])


async def _last_used(chat: ChatSession, minutes: int) -> None:
    """So the order of a list isn't up to two chats made in one moment."""
    await prisma.chatsession.update(
        where={"id": chat.session_id},
        data={"updatedAt": datetime(2026, 1, 1, 0, minutes, tzinfo=UTC)},
    )


async def _said(chat: ChatSession, text: str, *, sequence: int = 0) -> None:
    await chat_db.add_chat_message(
        session_id=chat.session_id, role="assistant", sequence=sequence, content=text
    )
    await invalidate_session_cache(chat.session_id)


async def _tool(
    session: ChatSession,
    name: str,
    *,
    envelope: TurnEnvelope | None = None,
    **asked: Any,
) -> dict[str, Any]:
    set_execution_context(session.user_id, session, envelope=envelope)
    answered = await tools.execute_tool(
        "run_capability",
        {"id": f"tool:{name}", "input": asked},
        session.user_id,
        session,
        "call",
        disabled_groups=(),
        disabled_tools=(),
    )
    return json.loads(str(answered.output))
