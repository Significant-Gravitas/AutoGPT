"""Otto reads a person's chats with their experts, by the real tools and rows."""

import json
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock

import pytest

from backend.api.request_path.conftest import Account, Accounts
from backend.copilot import db as chat_db
from backend.copilot import gate, tools
from backend.copilot.model import ChatSession, create_chat_session
from backend.data.db import prisma

pytestmark = pytest.mark.asyncio(loop_scope="session")


async def test_otto_reads_the_persons_expert_chats_in_its_organization(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In every team of it, and in no other organization."""
    monkeypatch.setattr(gate, "gate_mode", AsyncMock(return_value="off"))
    person, other = await accounts.personal(), await accounts.personal()
    org_id, general = await accounts.team_org(person)
    await accounts.join(other, org_id, general)
    otto = await create_chat_session(person.user_id, dry_run=False)
    assert otto.organization_id and otto.team_id
    own = await _expert_chat(person, otto.organization_id, otto.team_id)
    at_work = await _expert_chat(person, org_id, general)
    others = await _expert_chat(other, org_id, general)
    squad = await accounts.team(org_id, person)
    in_squad = await _expert_chat(person, org_id, squad)
    # The order of the list isn't up to two chats made in one moment.
    for minutes, chat in enumerate((at_work, in_squad)):
        await prisma.chatsession.update(
            where={"id": chat.session_id},
            data={"updatedAt": datetime(2026, 1, 1, 0, minutes, tzinfo=UTC)},
        )
    otto_at_work = await create_chat_session(
        person.user_id, dry_run=False, organization_id=org_id, team_id=general
    )

    for here, reads, not_these in (
        (otto, [own], [at_work, in_squad, others]),
        (otto_at_work, [in_squad, at_work], [own, others]),
    ):
        listed = await _tool(here, "list_expert_chats")
        assert [chat["session_id"] for chat in listed["chats"]] == [
            chat.session_id for chat in reads
        ]
        for chat in reads:
            read = await _tool(here, "read_expert_chat", session_id=chat.session_id)
            assert [m["content"] for m in read["messages"]] == ["Here is the report."]
        for chat in not_these:
            refused = await _tool(here, "read_expert_chat", session_id=chat.session_id)
            assert refused["type"] == "error"


async def test_it_tells_nobody_else_and_leaves_out_what_was_archived(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gate, "gate_mode", AsyncMock(return_value="off"))
    person = await accounts.personal()
    otto = await create_chat_session(person.user_id, dry_run=False)
    assert otto.organization_id and otto.team_id
    chat = await _expert_chat(person, otto.organization_id, otto.team_id)
    called: dict[str, dict[str, str]] = {
        "find_session": {},
        "list_expert_chats": {},
        "read_expert_chat": {"session_id": chat.session_id},
    }

    shared = otto.model_copy(update={"is_multiplayer": True})
    for name, asked in called.items():
        assert chat.session_id in json.dumps(await _tool(otto, name, **asked))
        refused = await _tool(shared, name, **asked)
        assert refused["type"] == "error" and "other people" in refused["message"]

    await prisma.chatsession.update(
        where={"id": chat.session_id}, data={"archivedAt": datetime.now(UTC)}
    )
    assert (await _tool(otto, "list_expert_chats"))["chats"] == []
    gone = await _tool(otto, "read_expert_chat", session_id=chat.session_id)
    assert gone["type"] == "error"


async def _expert_chat(person: Account, org_id: str, team_id: str) -> ChatSession:
    expert = await prisma.expert.create(
        data={
            "name": "Max",
            "role": "Analyst",
            "identity": "You are Max.",
            "ownerUserId": person.user_id,
            "organizationId": org_id,
            "teamId": team_id,
        }
    )
    chat = await create_chat_session(person.user_id, dry_run=False, expert_id=expert.id)
    await chat_db.add_chat_message(
        session_id=chat.session_id,
        role="assistant",
        sequence=0,
        content="Here is the report.",
    )
    return chat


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
