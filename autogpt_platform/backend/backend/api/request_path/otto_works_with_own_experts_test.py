"""Otto works with a person's own experts from wherever in their organization the
chat is. The app opens an organization in its own space, with no team, and the
experts are in General."""

import json
from collections.abc import AsyncIterator
from typing import Any, Literal
from unittest.mock import AsyncMock

import httpx
import pytest
import pytest_asyncio
from pydantic import BaseModel, ConfigDict, SecretStr

from backend.api.request_path.conftest import Account, Accounts
from backend.copilot import db as chat_db
from backend.copilot import gate, tools
from backend.copilot.expert_context import build_expert_context
from backend.copilot.model import (
    ChatSession,
    create_chat_session,
    get_chat_session,
    invalidate_session_cache,
)
from backend.copilot.sdk.session_waiter import SessionResult
from backend.copilot.tools import delegate_to_expert, hire_handoff, message_session
from backend.copilot.tools.expert_delegation import resolve_target_expert
from backend.copilot.tools.models import (
    ExpertChangeAppliedResponse,
    ExpertHandoffTask,
    ExpertSummary,
)
from backend.data.db import prisma
from backend.data.model import OAuth2Credentials
from backend.integrations.credential_scope import credential_scope
from backend.integrations.creds_manager import IntegrationCredentialsManager
from backend.integrations.oauth.microsoft_services import COPILOT_SCOPES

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
    async def told(**who_reads: bool) -> str:
        blocks = await build_expert_context(
            company.person.user_id,
            None,
            organization_id=company.org_id,
            team_id=company.otto.team_id,
            **who_reads,
        )
        [roster] = [block for block in blocks if block.tag == "team_context"]
        return roster.head + "".join(roster.items)

    roster = await told()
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
    await chat_db.add_chat_message(
        session_id=thread.session_id,
        role="user",
        sequence=0,
        content=turn.kwargs["message"],
        metadata=turn.kwargs["message_metadata"],
    )
    await _said(thread, "The week was quiet.", sequence=1)
    result = await _tool(
        company.otto, "get_sub_session_result", sub_session_id=thread.session_id
    )
    assert "The week was quiet." in json.dumps(result)
    # Another chat of theirs handed nothing over, so it reads no result.
    elsewhere = await create_chat_session(company.person.user_id, dry_run=False)
    unknown = await _tool(
        elsewhere, "get_sub_session_result", sub_session_id=thread.session_id
    )
    assert "No sub-session" in unknown["message"]

    again = await _tool(
        company.otto,
        "delegate_to_expert",
        **asked,
        delegated_session_id=thread.session_id,
    )
    assert again["sub_session_id"] == thread.session_id, again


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
    assert (await _tool(shared, "list_expert_chats"))["chats"] == []
    refused = await _tool(shared, "read_expert_chat", session_id=noors.session_id)
    assert refused["type"] == "error"
    assert (await _tool(shared, "find_session"))["sessions"] == []
    shared_dry = dry.model_copy(update={"is_multiplayer": True})
    assert "No session" in await message(noors, shared_dry)


async def test_a_page_promises_only_chats_there_are(company: Company) -> None:
    person = company.person.user_id
    former = await _expert(company.person, company.org_id, company.general, "Former")
    chats = [
        await create_chat_session(person, dry_run=False, expert_id=expert)
        for expert in (company.noor, former, company.noor)
    ]
    # Newest first, theirs is between Noor's two.
    await prisma.expert.update(where={"id": former}, data={"isArchived": True})

    async def page(**asked: int) -> tuple[list[str], int | None]:
        listed = await _tool(company.otto, "list_expert_chats", limit=1, **asked)
        return [c["session_id"] for c in listed["chats"]], listed.get("next_offset")

    assert await page() == ([chats[2].session_id], 2)
    assert await page(offset=2) == ([chats[0].session_id], None)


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

    async def deliver(**turn: Any) -> None:
        # As the queue stores the message a turn starts with.
        await chat_db.add_chat_message(
            session_id=turn["session_id"],
            role="user",
            sequence=0,
            content=turn["message"],
            metadata=turn["message_metadata"],
        )
        await invalidate_session_cache(turn["session_id"])

    woken = AsyncMock(side_effect=deliver)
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


async def _expert(person: Account, org_id: str, team_id: str, name: str) -> str:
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


async def _said(chat: ChatSession, text: str, *, sequence: int = 0) -> None:
    await chat_db.add_chat_message(
        session_id=chat.session_id, role="assistant", sequence=sequence, content=text
    )
    await invalidate_session_cache(chat.session_id)


async def _tool(session: ChatSession, name: str, **asked: Any) -> dict[str, Any]:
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
