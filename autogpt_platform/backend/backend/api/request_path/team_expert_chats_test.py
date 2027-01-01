"""A member's chat with an expert their team owns, through the real app: who may
start one, what the chat is, and what ends it."""

import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import pytest_asyncio
from fastapi import HTTPException
from prisma.enums import OwnerType, ResourceVisibility
from pydantic import BaseModel

from backend.api.features.chat import routes as chat_routes
from backend.api.features.chat import share as chat_share
from backend.api.features.experts import team_expert_chats
from backend.api.features.graph_executions.review import service as review_service
from backend.api.request_path.conftest import Account, Accounts
from backend.blocks import persistence
from backend.blocks._base import Block
from backend.blocks.email_me import SendEmailToMeBlock
from backend.blocks.http import SendWebRequestBlock
from backend.blocks.mem0 import AddMemoryBlock, SearchMemoryBlock
from backend.blocks.persistence import (
    PersistInformationBlock,
    RetrieveInformationBlock,
)
from backend.blocks.system.library_operations import (
    AddToLibraryFromStoreBlock,
    ListLibraryAgentsBlock,
)
from backend.copilot import db as chat_db
from backend.copilot import gate, skill_invocation, tools
from backend.copilot.chats import start, team_expert
from backend.copilot.chats.admission import apply_autopilot_mode
from backend.copilot.computer import ComputerInfo
from backend.copilot.executor import processor
from backend.copilot.expert_check import remember_expert_check, sharing_expert_checks
from backend.copilot.expert_context import (
    ExpertSessionUnavailableError,
    build_expert_context,
    build_expert_identity_suffix,
)
from backend.copilot.gate import chat_rules
from backend.copilot.gate import review as review_store
from backend.copilot.gate import spent_approval
from backend.copilot.model import (
    ChatMessage,
    ChatSession,
    create_chat_session,
    get_chat_session,
    invalidate_session_cache,
    update_session_autopilot_mode,
    upsert_chat_session,
)
from backend.copilot.sdk import service as sdk_service
from backend.copilot.sdk.first_turn_context import rebuild_first_turn_context
from backend.copilot.service import fetch_business_understanding, inject_user_context
from backend.copilot.session_permissions import (
    TEAM_EXPERT_ALLOWED_TOOLS,
    resolve_session_permissions,
)
from backend.copilot.tools import find_capability
from backend.copilot.tools.base import BaseTool
from backend.copilot.tools.chat_platform_hint import ChatPlatformLinks
from backend.copilot.tools.e2b_sandbox import SandboxOwner
from backend.copilot.tools.models import ErrorResponse, ResponseType
from backend.copilot.tools.run_block import RunBlockTool
from backend.copilot.tools.skills import (
    build_skills_update_notice,
    get_default_skills_for_index,
    skills_context_block,
)
from backend.data import execution as execution_db
from backend.data import team_expert_connections
from backend.data.db import prisma
from backend.data.understanding import (
    BusinessUnderstandingInput,
    upsert_business_understanding,
)
from backend.data.workspace import get_or_create_workspace
from backend.data.workspace_scope import WorkspaceAccessDeniedError
from backend.integrations import expert_connections
from backend.integrations.credential_scope import acting_as
from backend.integrations.expert_connections import chat_actor, team_expert_actor
from backend.util import feature_flag
from backend.util import file as file_util
from backend.util import workspace as workspace_util
from backend.util.exceptions import ExpertNotFoundError
from backend.util.service import MissingRouteError
from backend.util.type import MediaFileType
from backend.util.workspace import WorkspaceManager

pytestmark = pytest.mark.asyncio(loop_scope="session")

SESSIONS = "/api/chat/sessions"
_HANG_SECONDS = 30


class Scene(BaseModel):
    """Squad, its member and its expert; the organization's owner, who isn't in
    Squad; and somebody from elsewhere."""

    owner: Account
    member: Account
    stranger: Account
    org_id: str
    general: str
    squad: str
    expert_id: str

    def headers(self, person: Account) -> dict[str, str]:
        if person == self.stranger:
            return person.headers()
        return person.headers(self.org_id, self.general)


@pytest.fixture(autouse=True)
def chats_on(monkeypatch: pytest.MonkeyPatch, no_schedules: None) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    monkeypatch.setenv("FORCE_FLAG_COPILOT_AUTO_MODE", "true")
    # As where the platform has a model of its own.
    monkeypatch.setattr(team_expert, "is_deployment_chat_available", lambda: True)


@pytest_asyncio.fixture(loop_scope="session")
async def scene(accounts: Accounts) -> AsyncIterator[Scene]:
    owner, member, stranger = [await accounts.personal() for _ in range(3)]
    org_id, general = await accounts.team_org(owner)
    await accounts.join(member, org_id, general)
    squad = await accounts.team(org_id, member)
    expert = await prisma.expert.create(
        data={
            "name": "Ada",
            "role": "Analyst",
            "identity": "You are Ada.",
            "ownerType": OwnerType.TEAM,
            "visibility": ResourceVisibility.TEAM,
            "organizationId": org_id,
            "teamId": squad,
            "autopilotMode": "ask_first",
        }
    )
    try:
        yield Scene(
            owner=owner,
            member=member,
            stranger=stranger,
            org_id=org_id,
            general=general,
            squad=squad,
            expert_id=expert.id,
        )
    finally:
        await prisma.chatsession.delete_many(where={"organizationId": org_id})
        await prisma.expert.delete_many(where={"organizationId": org_id})


async def _start(
    api: httpx.AsyncClient, scene: Scene, person: Account, **body: Any
) -> httpx.Response:
    return await api.post(
        SESSIONS,
        json={"expert_id": scene.expert_id, **body},
        headers=scene.headers(person),
    )


async def _chat(
    api: httpx.AsyncClient, scene: Scene, person: Account | None = None
) -> ChatSession:
    started = await _start(api, scene, person or scene.member)
    assert started.status_code == 200, started.text
    chat = await get_chat_session(started.json()["id"])
    assert chat is not None
    return chat


async def test_a_member_starts_a_chat_of_their_own_with_the_teams_expert(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    chat = await _chat(api, scene)

    assert (chat.user_id, chat.expert_id) == (scene.member.user_id, scene.expert_id)
    # Whichever workspace the page is in, it's in the expert's.
    assert (chat.organization_id, chat.team_id) == (scene.org_id, scene.squad)
    assert chat.metadata.team_expert and chat.box_expert_id is None
    assert chat.metadata.llm_auth_provider == "platform"
    # The mode its managers gave it.
    assert chat.metadata.autopilot_mode == "ask_first"


async def test_whoever_manages_the_experts_sets_the_mode_of_new_chats(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    path = (
        f"/api/orgs/{scene.org_id}/workspaces/{scene.squad}"
        f"/experts/{scene.expert_id}/mode"
    )
    before = await _chat(api, scene)
    headers, wanted = scene.headers(scene.member), {"autopilot_mode": "auto"}

    refused = await api.patch(path, json=wanted, headers=headers)
    assert refused.status_code == 403, refused.text
    await prisma.teammember.update_many(
        where={"teamId": scene.squad, "userId": scene.member.user_id},
        data={"isAdmin": True},
    )
    changed = await api.patch(path, json=wanted, headers=headers)
    assert changed.status_code == 200, changed.text
    assert changed.json()["expert"]["autopilot_mode"] == "auto"
    assert changed.json()["permissions"]["can_chat"] is True

    assert (await _chat(api, scene)).metadata.autopilot_mode == "auto"
    kept = await get_chat_session(before.session_id)
    assert kept and kept.metadata.autopilot_mode == "ask_first"


async def test_a_member_chooses_a_stricter_mode_and_never_a_looser_one(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    async def allow(mode: str) -> None:
        await prisma.expert.update(
            where={"id": scene.expert_id}, data={"autopilotMode": mode}
        )

    async def turn(chat: ChatSession) -> str | None:
        stored = await get_chat_session(chat.session_id)
        assert stored is not None
        ready = await processor._normalize_private_expert_session_tenancy(stored)
        return ready.metadata.autopilot_mode

    person = scene.member.user_id
    looser = await _start(api, scene, scene.member, autopilot_mode="auto")
    assert looser.status_code == 409
    assert "not a looser one" in looser.json()["detail"]
    # Below the route too.
    made = await create_chat_session(
        person, dry_run=False, expert_id=scene.expert_id, autopilot_mode="auto"
    )
    assert made.metadata.autopilot_mode == "ask_first"

    await allow("auto")
    stricter = await _start(api, scene, scene.member, autopilot_mode="ask_first")
    assert stricter.status_code == 200, stricter.text
    chat = await _chat(api, scene)
    assert await turn(chat) == "auto"
    with pytest.raises(HTTPException) as refused:
        await apply_autopilot_mode(chat, person, "unsupervised")
    assert refused.value.status_code == 409
    await apply_autopilot_mode(chat, person, "ask_first")
    assert await turn(chat) == "ask_first"

    # The managers' word holds in a chat that is open already.
    another = await _chat(api, scene)
    await allow("ask_first")
    assert await turn(another) == "ask_first"
    kept = await get_chat_session(another.session_id)
    assert kept and kept.metadata.autopilot_mode == "ask_first"
    # A page still open names the old one with each message, which goes through.
    await apply_autopilot_mode(kept, person, "auto")
    with pytest.raises(HTTPException):
        await apply_autopilot_mode(kept, person, "unsupervised")
    assert await turn(another) == "ask_first"
    # Allowed again, it is a choice like any other.
    await allow("auto")
    await apply_autopilot_mode(kept, person, "auto")
    assert await turn(another) == "auto"


async def test_a_stricter_mode_picked_as_the_managers_word_is_applied_stays(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    """The turn read the chat before the person picked it."""
    person, expert = scene.member.user_id, {"id": scene.expert_id}
    await prisma.expert.update(where=expert, data={"autopilotMode": "unsupervised"})
    chat, untouched = await _chat(api, scene), await _chat(api, scene)
    assert chat.metadata.autopilot_mode == "unsupervised"
    await prisma.expert.update(where=expert, data={"autopilotMode": "auto"})
    await update_session_autopilot_mode(chat.session_id, person, "ask_first")

    for read, mode, before in (
        (chat, "ask_first", None),
        (untouched, "auto", "unsupervised"),
    ):
        ready = await processor._normalize_private_expert_session_tenancy(read)
        assert ready.metadata.autopilot_mode == mode
        # Also when it's read from the database and saved by a turn's old copy.
        await invalidate_session_cache(read.session_id)
        saved = await upsert_chat_session(read)
        assert saved.metadata.autopilot_mode == mode
        assert saved.metadata.autopilot_mode_before == before


async def test_with_no_mode_set_the_platforms_is_the_loosest(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    path = (
        f"/api/orgs/{scene.org_id}/workspaces/{scene.squad}"
        f"/experts/{scene.expert_id}/mode"
    )
    await prisma.teammember.update_many(
        where={"teamId": scene.squad, "userId": scene.member.user_id},
        data={"isAdmin": True},
    )
    unset = await api.patch(
        path, json={"autopilot_mode": None}, headers=scene.headers(scene.member)
    )
    assert unset.status_code == 200, unset.text
    assert unset.json()["expert"]["autopilot_mode"] is None

    assert (await _chat(api, scene)).metadata.autopilot_mode == "auto"
    looser = await _start(api, scene, scene.member, autopilot_mode="unsupervised")
    assert looser.status_code == 409, looser.text


async def test_the_persons_otto_doesnt_read_it(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It holds what the team's accounts answered, and their Otto works with
    their own accounts and memory."""
    _nothing_asks_first(monkeypatch)
    person = scene.member.user_id
    place = {"organization_id": scene.org_id, "team_id": scene.squad}
    otto = await create_chat_session(person, dry_run=False, **place)
    own = await prisma.expert.create(
        data={
            "name": "Max",
            "role": "Assistant",
            "identity": "You are Max.",
            "ownerUserId": person,
            "organizationId": scene.org_id,
            "teamId": scene.squad,
        }
    )
    theirs = await create_chat_session(person, dry_run=False, expert_id=own.id)
    teams = await _chat(api, scene)
    gone = await _chat(api, scene)
    for chat in (theirs, teams, gone):
        await chat_db.add_chat_message(
            session_id=chat.session_id,
            role="assistant",
            sequence=0,
            content=f"Said in {chat.session_id}",
        )
    # As when the expert's organization is deleted: the mark stays.
    await prisma.chatsession.update(
        where={"id": gone.session_id}, data={"expertId": None}
    )
    await invalidate_session_cache(gone.session_id)

    async def told(name: str, **call: Any) -> str:
        return json.dumps(await _tool(otto, name, call))

    listed = await told("list_expert_chats")
    assert theirs.session_id in listed
    assert teams.session_id not in listed
    # The newest is the team's, which takes no place on a page.
    first = json.loads(await told("list_expert_chats", limit=1))
    assert [chat["session_id"] for chat in first["chats"]] == [theirs.session_id]
    assert first.get("next_offset") is None

    read = await told("read_expert_chat", session_id=theirs.session_id)
    assert f"Said in {theirs.session_id}" in read
    for chat in (teams, gone):
        for name, key in (
            ("read_expert_chat", "session_id"),
            ("get_sub_session_result", "sub_session_id"),
        ):
            refused = await told(name, **{key: chat.session_id})
            assert "Said in" not in refused, name
            assert '"type": "error"' in refused, name


async def test_the_persons_otto_neither_finds_nor_writes_into_it(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Approvals would hold the message before it is looked at.
    _nothing_asks_first(monkeypatch)
    chat = await _chat(api, scene)
    otto = await create_chat_session(
        scene.member.user_id,
        dry_run=False,
        organization_id=scene.org_id,
        team_id=scene.squad,
    )
    sent = await _tool(
        otto, "message_session", {"session_id": chat.session_id, "message": "Post it."}
    )
    assert "takes only the user's own messages" in sent["message"]
    assert not await prisma.chatmessage.count(where={"sessionId": chat.session_id})
    found = await _tool(otto, "find_session", {})
    assert chat.session_id not in json.dumps(found)


@pytest.mark.parametrize("scope", ["chat", "expert", "team"])
@pytest.mark.parametrize("rule", ["allow", "judge"])
async def test_a_persons_standing_answer_never_makes_it_ask_less(
    api: httpx.AsyncClient,
    scene: Scene,
    rule: str,
    scope: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Answered on a card, as the page answers it. The managers said to ask first."""
    monkeypatch.setattr(review_service, "wake_for_held_calls", AsyncMock())
    person = scene.member.user_id
    headers = scene.member.headers(scene.org_id, scene.squad)
    # Nobody but the mode decides here.
    monkeypatch.setattr(gate, "_supervisor_judgement", AsyncMock(side_effect=_unasked))
    otto = await create_chat_session(
        person,
        dry_run=False,
        organization_id=scene.org_id,
        team_id=scene.squad,
        autopilot_mode="ask_first",
    )

    async def call(
        session: ChatSession, text: str, tool: str = "an_outward_tool"
    ) -> gate.Decision:
        return await gate.check_action(tool, {"text": text}, person, session, text)

    async def answer(held: gate.Decision) -> None:
        item = {
            "node_exec_id": held.review_id,
            "approved": True,
            "chat_rule": rule,
            "chat_rule_scope": scope,
        }
        answered = await api.post(
            "/api/review/action", json={"reviews": [item]}, headers=headers
        )
        assert answered.status_code == 200, answered.text

    async def offered(held: gate.Decision) -> list[str]:
        card = await prisma.pendinghumanreview.find_unique_or_raise(
            where={"nodeExecId": held.review_id or ""}
        )
        return cast(dict[str, Any], card.payload)["chat_rules_allowed"]

    first = await call(otto, "one")
    assert await offered(first) == ["allow", "judge"]
    await answer(first)
    if rule == "allow":
        assert (await call(otto, "two")).allowed
    else:
        with pytest.raises(AssertionError, match="supervisor"):
            await call(otto, "two")

    chat = await _chat(api, scene)
    held = await call(chat, "three")
    assert not held.allowed and held.review_id
    assert await offered(held) == []
    await answer(held)
    assert not (await call(chat, "four")).allowed
    # Nor does an answer given there count in the person's own chats.
    await answer(await call(chat, "five", "another_tool"))
    for expert_id in (None, scene.expert_id):
        rule_elsewhere = chat_rules.rule_for(
            otto.session_id, "another_tool", person, expert_id
        )
        assert await rule_elsewhere is None


async def test_a_persons_no_there_doesnt_count_in_their_own_chats(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(review_service, "wake_for_held_calls", AsyncMock())
    person = scene.member.user_id
    headers = scene.member.headers(scene.org_id, scene.squad)
    tool, call = "an_outward_tool", {"text": "one"}
    # As "always allow" on a card, for all their experts, sets it.
    await chat_rules.set_scoped_rule("team", person, None, tool, "allow")

    async def says_no(chat: ChatSession) -> None:
        held = await gate.check_action(tool, call, person, chat, "one")
        assert held.review_id is not None
        item = {"node_exec_id": held.review_id, "approved": False}
        answered = await api.post(
            "/api/review/action", json={"reviews": [item]}, headers=headers
        )
        assert answered.status_code == 200, answered.text
        # The same call again is what picks the answer up.
        again = await gate.check_action(tool, call, person, chat, "two")
        assert not again.allowed and "declined" in again.reason

    async def rule_in(chat: ChatSession, *, teams: bool) -> str | None:
        hit = await chat_rules.rule_for(
            chat.session_id, tool, person, chat.expert_id, this_chat_only=teams
        )
        return hit and hit.rule

    async def own_chat() -> ChatSession:
        return await create_chat_session(
            person,
            dry_run=False,
            organization_id=scene.org_id,
            team_id=scene.squad,
            autopilot_mode="ask_first",
        )

    chat, own = await _chat(api, scene), await own_chat()
    await says_no(chat)
    assert await rule_in(chat, teams=True) == "ask"
    assert await rule_in(own, teams=False) == "allow"
    assert (await gate.check_action(tool, call, person, own, "one")).allowed

    # Said in a chat of their own, it takes the wider answer back.
    await chat_rules.set_rule(own.session_id, person, tool, "ask")
    await says_no(own)
    assert await rule_in(await own_chat(), teams=False) == "ask"


async def test_a_command_rejected_there_asks_again_there_and_nowhere_else(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In the shell a no is about the one command. It asks again there whatever the
    managers allow since, and the person's own chats go on as they were."""
    monkeypatch.setattr(review_service, "wake_for_held_calls", AsyncMock())
    person = scene.member.user_id
    command = {"command": "npm run ship"}
    await chat_rules.set_scoped_rule("team", person, None, "bash_exec", "allow")
    chat = await _chat(api, scene)
    own = await create_chat_session(
        person,
        dry_run=False,
        organization_id=scene.org_id,
        team_id=scene.squad,
        autopilot_mode="ask_first",
    )

    async def ruled(session: ChatSession) -> gate.Decision:
        return await gate.check_action("bash_exec", command, person, session, "call")

    held = await ruled(chat)
    assert held.review_id is not None
    answered = await api.post(
        "/api/review/action",
        json={"reviews": [{"node_exec_id": held.review_id, "approved": False}]},
        headers=scene.member.headers(scene.org_id, scene.squad),
    )
    assert answered.status_code == 200, answered.text
    assert not (await ruled(chat)).allowed

    chat.metadata.autopilot_mode = "unsupervised"
    again = await ruled(chat)
    assert not again.allowed and again.review_id is not None
    assert "You declined this command earlier" in again.reason
    assert (await ruled(own)).allowed
    wider = await chat_rules.rule_for(
        own.session_id, "bash_exec", person, None, this_chat_only=False
    )
    assert wider and wider.rule == "allow"


async def test_what_a_person_says_of_all_their_experts_isnt_about_the_teams(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    """Not even where it asks more: it is their word on their own accounts."""
    person = scene.member.user_id
    chat = await _chat(api, scene)
    for scope in ("expert", "team"):
        await chat_rules.set_scoped_rule(
            scope, person, scene.expert_id, "a_third_tool", "ask"
        )

    ruled = await gate.rule_on(
        chat, person, "a_third_tool", gate.Effect.EXTERNAL, None, AsyncMock()
    )
    assert (ruled.run, ruled.by) == (False, "mode")
    # Said of this chat, it counts.
    await chat_rules.set_ask(
        chat.session_id, "a_third_tool", person, scene.expert_id, this_chat_only=True
    )
    ruled = await gate.rule_on(
        chat, person, "a_third_tool", gate.Effect.EXTERNAL, None, AsyncMock()
    )
    assert (ruled.run, ruled.by) == (False, "rule")


@pytest.mark.parametrize("now", ["off", "unread", "shadow"])
async def test_without_approvals_a_running_turn_does_nothing_that_would_ask(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch, now: str
) -> None:
    """Switched off, or not read, after the turn has started."""
    person = scene.member.user_id
    chat = await _chat(api, scene)
    otto = await create_chat_session(
        person, dry_run=False, organization_id=scene.org_id, team_id=scene.squad
    )
    if now == "unread":
        monkeypatch.delenv("FORCE_FLAG_COPILOT_AUTO_MODE")
        monkeypatch.setattr(
            feature_flag,
            "_evaluate_flag_value",
            AsyncMock(side_effect=lambda _key, _user, default: (default, False)),
        )
    elif now == "shadow":
        monkeypatch.setattr(gate, "get_flag_variant", AsyncMock(return_value=now))
        monkeypatch.setattr(gate.action_shadow, "judge_later", AsyncMock())
    else:
        monkeypatch.setenv("FORCE_FLAG_COPILOT_AUTO_MODE", "false")

    async def ruled(session: ChatSession, tool: str) -> gate.Decision:
        return await gate.check_action(tool, {}, person, session, "call")

    refused = await ruled(chat, "an_outward_tool")
    assert not refused.allowed and refused.review_id is None
    assert "approvals are on" in refused.reason
    assert (await ruled(chat, "web_search")).allowed
    # The person's own chats are as they were.
    assert (await ruled(otto, "an_outward_tool")).allowed


async def test_a_call_the_person_approved_runs_once_with_approvals_off_since(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What its managers asked for was met: a person looked at this very call."""
    person, chat = scene.member.user_id, await _chat(api, scene)

    async def ruled(text: str) -> gate.Decision:
        return await gate.check_action(
            "an_outward_tool", {"text": text}, person, chat, "call"
        )

    asked = await ruled("this")
    assert asked.review_id is not None
    answered = await api.post(
        "/api/review/action",
        json={"reviews": [{"node_exec_id": asked.review_id, "approved": True}]},
        headers=scene.member.headers(scene.org_id, scene.squad),
    )
    assert answered.status_code == 200, answered.text
    card = await review_store.find_review(asked.review_id, person, chat.session_id)
    assert card is not None
    monkeypatch.setenv("FORCE_FLAG_COPILOT_AUTO_MODE", "false")

    # As the turn that delivers the answer runs it.
    with spent_approval.running(asked.review_id, spent_approval.FoldPass(card)):
        assert not (await ruled("something else")).allowed
        assert (await ruled("this")).allowed
        assert not (await ruled("this")).allowed
    assert not (await ruled("this")).allowed


async def test_a_step_takes_files_of_this_chat_only(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Neither the person's own nor another chat's with the same expert."""
    monkeypatch.setattr(file_util, "scan_content_safe", AsyncMock())
    monkeypatch.setattr(workspace_util, "scan_content_safe", AsyncMock())
    person = scene.member.user_id
    chat, another = await _chat(api, scene), await _chat(api, scene)
    workspace = await get_or_create_workspace(person)

    async def saved(chat_id: str | None) -> str:
        manager = WorkspaceManager(
            person,
            workspace.id,
            chat_id,
            organization_id=scene.org_id,
            team_id=scene.squad,
        )
        return (await manager.write_file(b"words", f"{uuid.uuid4()}.txt")).id

    async def taken(file_id: str) -> bool:
        run_id = f"test-{uuid.uuid4()}"
        context = execution_db.ExecutionContext(
            user_id=person,
            workspace_id=workspace.id,
            session_id=chat.session_id,
            expert_id=scene.expert_id,
            organization_id=scene.org_id,
            team_id=scene.squad,
            graph_exec_id=run_id,
        )
        with (
            acting_as(await team_expert_actor(person, scene.expert_id)),
            file_util.separate_exec_files(run_id),
        ):
            try:
                await SendWebRequestBlock._prepare_files(
                    context, "file", [MediaFileType(f"workspace://{file_id}")]
                )
            except WorkspaceAccessDeniedError:
                return False
        return True

    of_chats = [await saved(chat.session_id), await saved(another.session_id)]
    assert [await taken(file) for file in (*of_chats, await saved(None))] == [
        True,
        False,
        False,
    ]

    # Nor a temporary upload, whose address names the person.
    storage = MagicMock(is_cloud_path=MagicMock(return_value=True))
    monkeypatch.setattr(
        file_util, "get_cloud_storage_handler", AsyncMock(return_value=storage)
    )
    upload = MediaFileType(f"gcs://bucket/uploads/users/{person}/id/words.txt")
    context = execution_db.ExecutionContext(user_id=person, graph_exec_id="test-upload")
    with (
        acting_as(await team_expert_actor(person, scene.expert_id)),
        file_util.separate_exec_files("test-upload"),
        pytest.raises(ValueError, match="files of its chat only"),
    ):
        await SendWebRequestBlock._prepare_files(context, "file", [upload])
    storage.retrieve_file.assert_not_called()


async def test_no_account_of_the_persons_own_is_picked_for_it(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    chat = await _chat(api, scene)
    picked = await api.put(
        f"{SESSIONS}/{chat.session_id}/credential-selection",
        json={"selections": {"github": "theirs"}},
        headers=scene.member.headers(scene.org_id, scene.squad),
    )
    assert picked.status_code == 409, picked.text


async def test_who_only_sees_the_team_is_told_to_join_and_nobody_else_finds_it(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    looked = await _start(api, scene, scene.owner)
    unknown = await _start(api, scene, scene.stranger)

    assert looked.status_code == 409
    assert looked.json()["detail"].endswith("Join the team to chat with it.")
    seen = await api.get(
        f"/api/orgs/{scene.org_id}/workspaces/{scene.squad}/experts",
        headers=scene.headers(scene.owner),
    )
    assert seen.json()["permissions"]["can_chat"] is False
    assert unknown.status_code == 404
    assert not await prisma.chatsession.count(where={"expertId": scene.expert_id})


@pytest.mark.parametrize(
    "now",
    [
        "organizations off",
        "approvals off",
        "approvals in shadow",
        "approvals unread",
        "approvals read without the account",
    ],
)
async def test_nobody_starts_one_or_goes_on_with_one_while_it_is_off(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch, now: str
) -> None:
    """Without approvals it would ask nothing, whatever its managers set, and in
    shadow they are only recorded."""

    async def offered() -> bool | None:
        path = f"/api/orgs/{scene.org_id}/workspaces/{scene.squad}/experts"
        shown = await api.get(path, headers=scene.headers(scene.member))
        if shown.status_code == 403:
            return None
        assert shown.status_code == 200, shown.text
        return shown.json()["permissions"]["can_chat"]

    chat = await _chat(api, scene)
    assert await processor._read_expert_check(chat, scene.expert_id)
    assert await offered()
    if now == "organizations off":
        monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "false")
    elif now == "approvals off":
        monkeypatch.setenv("FORCE_FLAG_COPILOT_AUTO_MODE", "false")
    else:
        monkeypatch.delenv("FORCE_FLAG_COPILOT_AUTO_MODE")
        answer = {
            "approvals in shadow": ("shadow", True),
            "approvals unread": (False, False),
            "approvals read without the account": (True, False),
        }[now]
        monkeypatch.setattr(
            feature_flag, "_evaluate_flag_value", AsyncMock(return_value=answer)
        )

    refused = await _start(api, scene, scene.member)
    went_on = await _go_on(api, scene, chat)
    if now == "organizations off":
        # Refused before anybody looks at the expert, and nothing says there is one.
        assert (refused.status_code, went_on.status_code) == (403, 403)
        own = await api.post(
            SESSIONS,
            json={"expert_id": scene.expert_id},
            headers=scene.member.headers(),
        )
        assert own.status_code == 404, own.text
        assert await offered() is None
    else:
        assert (refused.status_code, went_on.status_code) == (409, 409)
        assert "Approvals aren't on for your account" in refused.json()["detail"]
        assert await offered() is False
    # Nor does anything below the route make one.
    with pytest.raises(ExpertNotFoundError):
        await create_chat_session(
            scene.member.user_id, dry_run=False, expert_id=scene.expert_id
        )
    # A message sent before, still waiting for its turn, doesn't get one.
    with pytest.raises(ExpertSessionUnavailableError):
        await processor._read_expert_check(chat, scene.expert_id)


@pytest.mark.parametrize(
    "asked",
    [
        {"llm_auth_provider": "codex", "llm_credential_id": "theirs"},
        {
            "execution_target": {
                "kind": "local",
                "machine_id": "machine",
                "expected_connection_id": "connection",
                "browse_id": "browse",
                "directory_ref": "folder",
            }
        },
        {"expert_kickoff": True},
    ],
)
async def test_nothing_of_the_persons_own_runs_it(
    api: httpx.AsyncClient,
    scene: Scene,
    asked: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(start, "enforce_codex_access_http", _allowed)
    refused = await _start(api, scene, scene.member, **asked)
    assert refused.status_code == 409, refused.text
    if "expert_kickoff" in asked:
        assert "has no setup chat" in refused.json()["detail"]
    assert not await prisma.chatsession.count(where={"expertId": scene.expert_id})


async def test_a_chat_made_for_it_never_takes_a_sign_in_of_the_persons(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    """However it's made: a subtask passes its parent's on. Nor later."""
    made = await create_chat_session(
        scene.member.user_id,
        dry_run=False,
        expert_id=scene.expert_id,
        llm_auth_provider="codex",
        llm_credential_id="theirs",
    )
    assert (
        made.metadata.llm_auth_provider,
        made.metadata.llm_credential_id,
    ) == ("platform", None)

    changed = await api.put(
        f"{SESSIONS}/{made.session_id}/connection",
        json={"llm_auth_provider": "codex", "llm_credential_id": "theirs"},
        headers=scene.member.headers(scene.org_id, scene.squad),
    )
    assert changed.status_code == 409, changed.text


async def test_nobody_else_gets_into_it(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It may hold what the team's own accounts answered."""
    chat = await _chat(api, scene)
    monkeypatch.setattr(
        chat_share.settings.config, "frontend_base_url", "https://app.example.com"
    )
    headers = scene.member.headers(scene.org_id, scene.squad)
    link = await api.post(f"{SESSIONS}/{chat.session_id}/share", headers=headers)
    assert link.status_code == 409, link.text
    others = await api.get(
        f"{SESSIONS}/{chat.session_id}",
        headers=scene.owner.headers(scene.org_id, scene.squad),
    )
    assert others.status_code in (403, 404)


@pytest.mark.parametrize(
    ("how", "status"),
    [("left the team", 403), ("archived", 404), ("team deleted", 403)],
)
async def test_it_ends_at_the_next_message(
    api: httpx.AsyncClient,
    scene: Scene,
    how: str,
    status: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CHAT_E2B_API_KEY", "")
    monkeypatch.setenv("E2B_API_KEY", "")
    chat = await _chat(api, scene)
    check = await processor._read_expert_check(chat, scene.expert_id)
    assert (check.organization_id, check.team_id) == (scene.org_id, scene.squad)
    assert check.expert.name == "Ada"
    # Past every check: only the computer itself isn't there.
    assert (await _go_on(api, scene, chat)).status_code == 503

    if how == "left the team":
        await prisma.teammember.delete_many(
            where={"teamId": scene.squad, "userId": scene.member.user_id}
        )
    elif how == "archived":
        await prisma.expert.update(
            where={"id": scene.expert_id}, data={"isArchived": True}
        )
    else:
        await prisma.team.update(
            where={"id": scene.squad}, data={"archivedAt": datetime.now(UTC)}
        )

    assert (await _go_on(api, scene, chat)).status_code == status
    with pytest.raises(ExpertSessionUnavailableError):
        await processor._read_expert_check(chat, scene.expert_id)
    with pytest.raises(ExpertNotFoundError):
        await team_expert_chats.check_team_expert(scene.member.user_id, scene.expert_id)


async def test_who_left_the_team_isnt_told_about_its_computer(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    described = AsyncMock(
        return_value=ComputerInfo(owner_kind="session", owner_id="x", e2b_active=True)
    )
    monkeypatch.setattr(chat_routes, "describe_computer", described)
    chat = await _chat(api, scene)
    path = f"{SESSIONS}/{chat.session_id}/computer"
    # From whichever workspace the page is in.
    headers = scene.member.headers()

    assert (await api.get(path, headers=headers)).status_code == 200
    await prisma.teammember.delete_many(
        where={"teamId": scene.squad, "userId": scene.member.user_id}
    )
    described.reset_mock()
    assert (await api.get(path, headers=headers)).status_code == 404
    described.assert_not_awaited()


async def test_a_computer_that_starts_as_its_chat_is_deleted_is_ended(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It's the chat's own, not one the expert keeps."""
    chat = await _chat(api, scene)
    ended = asyncio.Event()

    async def starts(*_: Any, **__: Any) -> Any:
        await prisma.chatsession.delete(where={"id": chat.session_id})
        await invalidate_session_cache(chat.session_id)
        raise RuntimeError("gone")

    killed = AsyncMock(side_effect=lambda *_, **__: ended.set())
    monkeypatch.setenv("CHAT_E2B_API_KEY", "test-key")
    monkeypatch.setenv("CHAT_USE_E2B_SANDBOX", "true")
    monkeypatch.setattr(chat_routes, "open_desktop_from_ui", starts)
    monkeypatch.setattr(chat_routes, "kill_sandbox", killed)

    assert (await _go_on(api, scene, chat)).status_code == 502
    async with asyncio.timeout(_HANG_SECONDS):
        await ended.wait()
    killed.assert_awaited_once_with(
        SandboxOwner.of_the_chat_itself(chat), "test-key", user_id=scene.member.user_id
    )


async def test_a_chat_asked_about_before_it_was_made_isnt_taken_for_a_plain_one(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    """The page chooses the chat's id."""
    wanted = str(uuid.uuid4())
    assert await chat_actor(scene.member.user_id, wanted) is None
    started = await _start(api, scene, scene.member, session_id=wanted)
    assert started.json()["id"] == wanted, started.text

    actor = await chat_actor(scene.member.user_id, wanted)
    assert actor is not None and actor.expert_id == scene.expert_id


async def test_a_chat_with_the_id_of_a_deleted_one_isnt_taken_for_that(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    """Its computer is a new one, and what was kept about the old one's isn't
    said of it."""
    person = scene.member.user_id
    plain = await create_chat_session(person, dry_run=False)
    for box in (None, "old-box"):
        assert await chat_actor(person, plain.session_id, box=box) is None
    await prisma.chatsession.delete(where={"id": plain.session_id})
    await invalidate_session_cache(plain.session_id)
    started = await _start(api, scene, scene.member, session_id=plain.session_id)
    assert started.status_code == 200, started.text

    for box in (None, "new-box"):
        actor = await chat_actor(person, plain.session_id, box=box)
        assert actor is not None and actor.expert_id == scene.expert_id


async def test_a_chat_whose_expert_is_gone_isnt_the_persons_own_instead(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    chat = await _chat(api, scene)
    await prisma.chatsession.update(
        where={"id": chat.session_id}, data={"expertId": None}
    )
    await invalidate_session_cache(chat.session_id)
    left = await get_chat_session(chat.session_id)
    assert left is not None and left.metadata.team_expert and left.expert_id is None

    assert (await _go_on(api, scene, left)).status_code == 404
    # Nor is a mode chosen for it as if its managers had set none.
    with pytest.raises(ExpertNotFoundError):
        await team_expert_chats.team_expert_autopilot_mode(
            scene.member.user_id, str(uuid.uuid4())
        )
    with pytest.raises(ExpertSessionUnavailableError):
        await processor._normalize_private_expert_session_tenancy(left)
    with pytest.raises(ExpertNotFoundError):
        await chat_actor(scene.member.user_id, chat.session_id)
    probe = _Probe("web_search")
    answered = await probe.execute(scene.member.user_id, left, "call")
    assert not answered.success and not probe.ran


async def test_an_older_database_manager_never_makes_it_the_persons_chat(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What the chat's computer may use follows from whose expert this says."""
    chat = await _chat(api, scene)
    plain = await create_chat_session(scene.member.user_id, dry_run=False)
    older = MagicMock(wraps=team_expert_connections)
    older.team_expert_of_chat = AsyncMock(
        side_effect=MissingRouteError("team_expert_of_chat", "older")
    )
    monkeypatch.setattr(
        expert_connections, "team_expert_connections_db", lambda **_: older
    )

    actor = await chat_actor(scene.member.user_id, chat.session_id)
    assert actor is not None and actor.expert_id == scene.expert_id
    assert await chat_actor(scene.member.user_id, plain.session_id) is None


async def test_a_chat_that_says_wrongly_whose_expert_it_has_runs_nothing(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    chat = await _chat(api, scene)
    chat.metadata.team_expert = False
    with pytest.raises(ExpertSessionUnavailableError):
        await processor._read_expert_check(chat, scene.expert_id)


async def _go_on(
    api: httpx.AsyncClient, scene: Scene, chat: ChatSession
) -> httpx.Response:
    """What a person does next in the chat; opening its screen asks what sending
    a message asks."""
    return await api.post(
        f"{SESSIONS}/{chat.session_id}/desktop",
        headers=scene.member.headers(scene.org_id, scene.squad),
    )


async def _tool(
    session: ChatSession, name: str, call: dict[str, Any]
) -> dict[str, Any]:
    return json.loads(await _said(session, name, call))


async def _said(session: ChatSession, name: str, call: dict[str, Any]) -> str:
    """What *name* answers in the chat, called as either engine calls it."""
    if name not in ("find_capability", "run_capability"):
        name, call = "run_capability", {"id": f"tool:{name}", "input": call}
    answered = await tools.execute_tool(
        name,
        call,
        session.user_id,
        session,
        "call",
        disabled_groups=(),
        disabled_tools=(),
    )
    return str(answered.output)


async def _block(
    session: ChatSession, block: Block, given: dict[str, Any]
) -> dict[str, Any]:
    answered = await RunBlockTool().execute(
        session.user_id, session, "call", block_id=block.id, input_data=given
    )
    return json.loads(str(answered.output))


def _nothing_asks_first(monkeypatch: pytest.MonkeyPatch) -> None:
    """Approvals are on, and the gate lets every call through."""
    monkeypatch.setattr(gate, "check_action", AsyncMock(return_value=gate.ALLOW))


def _unasked(*_: Any, **__: Any) -> None:
    raise AssertionError("The supervisor was asked")


async def _allowed(_user_id: str) -> None:
    return None


# ------------------------------------------------------------- what it may do


class _Probe(BaseTool):
    """A tool that would run if nothing refused it."""

    def __init__(self, name: str) -> None:
        self._name = name
        self.ran = False

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return ""

    @property
    def parameters(self) -> dict[str, Any]:
        return {"type": "object", "properties": {}}

    async def _execute(self, user_id: str | None, session: Any, **kwargs: Any) -> Any:
        self.ran = True
        return ErrorResponse(message="ran", session_id=session.session_id)


async def test_only_the_tools_on_its_list_run_however_they_are_called(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Called straight, as a caller that passed no filter would."""
    # A card would hold some that it may use.
    _nothing_asks_first(monkeypatch)
    chat = await _chat(api, scene)
    plain = await create_chat_session(scene.member.user_id, dry_run=False)
    ran = {}
    for name in [*tools.TOOL_REGISTRY, "a_tool_added_tomorrow"]:
        probe = _Probe(name)
        await probe.execute(scene.member.user_id, chat, "call")
        ran[name] = probe.ran
    assert {name for name, did in ran.items() if did} == {
        name for name in TEAM_EXPERT_ALLOWED_TOOLS if name in ran
    }
    for name in (
        "delegate_to_expert",
        "find_session",
        "memory_store",
        "message_session",
        "read_skill",
        "store_skill",
    ):
        assert ran[name] is False
        own = _Probe(name)
        await own.execute(scene.member.user_id, plain, "call")
        assert own.ran

    hidden = resolve_session_permissions(chat)
    assert hidden is not None and not hidden.tools_exclude
    assert "memory_search" not in hidden.tools


@pytest.mark.parametrize("given", [{}, {"connect": True}])
async def test_a_skill_is_not_read_through_run_capability_either(
    api: httpx.AsyncClient,
    scene: Scene,
    monkeypatch: pytest.MonkeyPatch,
    given: dict[str, bool],
) -> None:
    """A skill's id becomes the `read_skill` call it is, which is refused. With
    `connect` it stays a `run_capability` call, which finds no skill here."""
    _nothing_asks_first(monkeypatch)
    skill = get_default_skills_for_index()[0].name

    async def read(session: ChatSession) -> str:
        call = {"id": f"skill:{skill}", "input": given}
        return await _said(session, "run_capability", call)

    refused = json.loads(await read(await _chat(api, scene)))
    assert refused["type"] == ResponseType.ERROR
    plain = await create_chat_session(scene.member.user_id, dry_run=False)
    # Not as JSON: where files are kept, a long answer is given as an outline.
    assert ResponseType.SKILL_LOADED.value in await read(plain)


@pytest.mark.parametrize("gone", ["archived", "no row", "no row, no id"])
async def test_a_call_after_the_expert_is_gone_is_an_answer_not_a_failure(
    api: httpx.AsyncClient, scene: Scene, gone: str
) -> None:
    """Nor does the chat become the person's own."""
    chat = await _chat(api, scene)
    if gone == "archived":
        await prisma.expert.update(
            where={"id": scene.expert_id}, data={"isArchived": True}
        )
    elif gone == "no row":
        # As the turn's own copy of the chat still names it.
        chat.expert_id = str(uuid.uuid4())
    else:
        chat.expert_id = None
    probe = _Probe("web_search")
    answered = await probe.execute(scene.member.user_id, chat, "call")
    assert not answered.success and not probe.ran
    assert "isn't available any more" in str(answered.output)


async def test_the_model_is_told_only_what_is_true_in_this_chat(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    chat = await _chat(api, scene)
    check = await processor._read_expert_check(chat, scene.expert_id)
    place = {"organization_id": scene.org_id, "team_id": scene.squad}
    actor = await team_expert_actor(scene.member.user_id, scene.expert_id)
    monkeypatch.setenv("CHAT_USE_E2B_SANDBOX", "true")
    monkeypatch.setenv("CHAT_E2B_API_KEY", "key")

    with acting_as(actor), sharing_expert_checks():
        remember_expert_check(scene.member.user_id, scene.expert_id, check)
        who = await build_expert_identity_suffix(
            scene.member.user_id, scene.expert_id, **place
        )
        context = await build_expert_context(
            scene.member.user_id, scene.expert_id, others_read=False, **place
        )
        skills = await skills_context_block(
            scene.member.user_id, scene.expert_id, organization_id=scene.org_id
        )

    assert "you are Ada — Analyst, an expert that belongs to the user's team" in who
    assert "You are Ada." in who
    assert [block.tag for block in context] == ["expert_workflows", "expert_computer"]
    assert skills is None
    told = who + "".join(block.head for block in context)
    assert "tool:list_routines" in told and "tool:schedule_routine" in told
    for promise in ("delegate_to_expert", "stays", "shared folder"):
        assert promise not in told


async def test_it_runs_no_step_that_works_with_the_persons_own_things(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Called as a block, and by its id as the model finds it."""
    _nothing_asks_first(monkeypatch)
    person = scene.member.user_id
    chat = await _chat(api, scene)
    plain = await create_chat_session(person, dry_run=False)
    asked: list[str] = []

    async def listed(*_: Any, **__: Any) -> list[Any]:
        asked.append("library")
        return []

    monkeypatch.setattr(ListLibraryAgentsBlock, "_list_library_agents", listed)

    async def run(session: ChatSession, block: Block, by_id: bool) -> dict[str, Any]:
        if by_id:
            called = {"id": f"block:{block.id}", "input": {}}
            return await _tool(session, "run_capability", called)
        return await _block(session, block, {})

    own = [
        ListLibraryAgentsBlock(),
        AddToLibraryFromStoreBlock(),
        SendEmailToMeBlock(),
        SearchMemoryBlock(),
        AddMemoryBlock(),
    ]
    for block in own:
        for by_id in (False, True):
            refused = await run(chat, block, by_id)
            assert refused.get("error") == "not_for_team_experts", (block.name, refused)
    assert not asked
    await run(plain, own[0], False)
    assert asked


async def test_what_a_step_saves_for_later_is_kept_apart_from_the_persons(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    _nothing_asks_first(monkeypatch)
    monkeypatch.setattr(
        persistence, "get_database_manager_async_client", lambda: execution_db
    )
    person = scene.member.user_id
    await execution_db.set_execution_kv_data(person, "a-step", "global#goal", "theirs")
    chat = await _chat(api, scene)
    plain = await create_chat_session(person, dry_run=False)

    async def run(session: ChatSession, block: Block, **given: str) -> str:
        given["scope"] = "across_agents"
        return json.dumps(await _block(session, block, given))

    assert "theirs" in await run(plain, RetrieveInformationBlock(), key="goal")
    assert "theirs" not in await run(chat, RetrieveInformationBlock(), key="goal")
    await run(chat, PersistInformationBlock(), key="goal", value="the-experts")
    assert "the-experts" in await run(chat, RetrieveInformationBlock(), key="goal")
    assert (await execution_db.get_execution_kv_data(person, "global#goal")) == "theirs"


async def test_a_search_names_nothing_of_the_persons_own(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    person = scene.member.user_id
    zelda = await prisma.expert.create(
        data={
            "name": "Zelda",
            "role": "Private bookkeeper",
            "identity": "private",
            "ownerType": OwnerType.USER,
            "ownerUserId": person,
            "visibility": ResourceVisibility.PRIVATE,
            "organizationId": scene.org_id,
        }
    )
    links = AsyncMock(return_value=ChatPlatformLinks())
    monkeypatch.setattr(find_capability, "chat_platform_links", links)
    # A tool that is here: posting needs a chat platform's own settings.
    monkeypatch.setattr(find_capability, "POST_TOOL", "search_docs")
    chat = await _chat(api, scene)
    plain = await create_chat_session(
        person, dry_run=False, organization_id=scene.org_id, team_id=scene.squad
    )

    async def found(session: ChatSession) -> str:
        answers = [
            await _tool(session, "find_capability", {"query": query})
            for query in ("Zelda bookkeeper", "search_docs")
        ]
        return json.dumps(answers)

    assert zelda.id in await found(plain) and links.await_count
    links.reset_mock()
    assert zelda.id not in await found(chat)
    links.assert_not_awaited()


async def test_nothing_the_person_told_otto_or_taught_it_is_put_in_a_turn(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What the engines add by themselves, past any tool: both write the first
    message with `inject_user_context`, and the SDK one builds its blocks again
    for a conversation it has compacted."""
    chat = await _chat(api, scene)
    person = scene.member.user_id
    actor = await team_expert_actor(person, scene.expert_id)
    plain = await create_chat_session(person, dry_run=False)
    await upsert_business_understanding(
        person, BusinessUnderstandingInput(business_name="Their own shop")
    )
    looked_up = AsyncMock(return_value=None)
    monkeypatch.setattr(skill_invocation, "resolve_invocable_skill", looked_up)

    async def added(session: ChatSession) -> tuple[list[bool], str, int]:
        looked_up.reset_mock()
        written = await inject_user_context(
            await fetch_business_understanding(person),
            "Hello",
            session.session_id,
            [ChatMessage(role="user", content="Hello")],
            user_id=person,
            expert_id=session.expert_id,
            organization_id=session.organization_id,
            team_id=session.team_id,
            others_read=False,
        )
        again = await rebuild_first_turn_context(session, person, env_ctx="")
        notice = await build_skills_update_notice(person, session.expert_id)
        await skill_invocation.inject_skill_invocation(
            "/their-skill please",
            session.session_id,
            [],
            user_id=person,
            expert_id=session.expert_id,
        )
        told = [written or "", "".join(block.text for block in again)]
        return ["Their own shop" in t for t in told], notice, looked_up.await_count

    with acting_as(actor):
        assert await added(chat) == ([False, False], "", 0)
    told, notice, lookups = await added(plain)
    assert told == [True, True] and notice and lookups == 1


async def test_it_neither_reads_nor_feeds_anybodys_memory(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    chat = await _chat(api, scene)
    plain = await create_chat_session(scene.member.user_id, dry_run=False)

    assert plain.has_private_memory and not chat.has_private_memory
    assert sdk_service._graphiti_enabled(scene.member.user_id, plain)
    assert not sdk_service._graphiti_enabled(scene.member.user_id, chat)
    # Nor do the night's passes find it among the person's own.
    kept = await chat_db.get_user_chat_sessions(
        scene.member.user_id, limit=50, autopilot_only=True
    )
    assert chat.session_id not in {found.session_id for found in kept}
