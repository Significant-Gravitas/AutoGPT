"""A member's chat with an expert their team owns, through the real app: who may
start one, what the chat is, and what ends it."""

import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
import pytest_asyncio
from prisma.enums import OwnerType, ResourceVisibility
from pydantic import BaseModel

from backend.api.features.chat import routes as chat_routes
from backend.api.features.chat import share as chat_share
from backend.api.features.experts import team_expert_chats
from backend.api.request_path.conftest import Account, Accounts
from backend.copilot import db as chat_db
from backend.copilot import tools
from backend.copilot.executor import processor
from backend.copilot.expert_check import remember_expert_check, sharing_expert_checks
from backend.copilot.expert_context import (
    ExpertSessionUnavailableError,
    build_expert_context,
    build_expert_identity_suffix,
)
from backend.copilot.model import ChatSession, create_chat_session, get_chat_session
from backend.copilot.sdk import service as sdk_service
from backend.copilot.session_permissions import (
    TEAM_EXPERT_ALLOWED_TOOLS,
    resolve_session_permissions,
)
from backend.copilot.tools.base import BaseTool
from backend.copilot.tools.models import ErrorResponse, ResponseType
from backend.copilot.tools.skills import (
    get_default_skills_for_index,
    skills_context_block,
)
from backend.data.db import prisma
from backend.integrations.credential_scope import acting_as
from backend.integrations.expert_connections import team_expert_actor
from backend.util.exceptions import ExpertNotFoundError

pytestmark = pytest.mark.asyncio(loop_scope="session")

SESSIONS = "/api/chat/sessions"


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
    monkeypatch.setenv("FORCE_FLAG_TEAM_EXPERT_CHATS", "true")
    monkeypatch.setenv("FORCE_FLAG_COPILOT_AUTO_MODE", "true")
    # As where the platform has a model of its own.
    monkeypatch.setattr(chat_routes, "is_deployment_chat_available", lambda: True)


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
    assert changed.json()["expert"]["autopilot_mode"] == "auto", changed.text
    assert changed.json()["permissions"]["can_chat"] is True

    assert (await _chat(api, scene)).metadata.autopilot_mode == "auto"
    kept = await get_chat_session(before.session_id)
    assert kept and kept.metadata.autopilot_mode == "ask_first"


async def test_who_only_sees_the_team_is_told_to_join_and_nobody_else_finds_it(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    looked = await _start(api, scene, scene.owner)
    unknown = await _start(api, scene, scene.stranger)

    assert looked.status_code == 409
    assert looked.json()["detail"].endswith("Join the team to chat with it.")
    assert unknown.status_code == 404
    assert not await prisma.chatsession.count(where={"expertId": scene.expert_id})


async def test_nobody_starts_one_or_goes_on_with_one_while_it_is_off(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    chat = await _chat(api, scene)
    monkeypatch.setenv("FORCE_FLAG_TEAM_EXPERT_CHATS", "false")

    refused = await _start(api, scene, scene.member)
    assert refused.status_code == 409
    assert "can't chat with a team's experts yet" in refused.json()["detail"]
    assert (await _go_on(api, scene, chat)).status_code == 409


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
    monkeypatch.setattr(chat_routes, "enforce_codex_access_http", _allowed)
    refused = await _start(api, scene, scene.member, **asked)
    assert refused.status_code == 409, refused.text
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


@pytest.mark.parametrize("how", ["left the team", "archived", "team deleted"])
async def test_it_ends_at_the_next_message(
    api: httpx.AsyncClient, scene: Scene, how: str
) -> None:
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

    assert (await _go_on(api, scene, chat)).status_code in (403, 404, 409)
    with pytest.raises(ExpertSessionUnavailableError):
        await processor._read_expert_check(chat, scene.expert_id)
    with pytest.raises(ExpertNotFoundError):
        await team_expert_chats.check_team_expert(scene.member.user_id, scene.expert_id)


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
    # Approvals would hold some that it may use.
    monkeypatch.setenv("FORCE_FLAG_COPILOT_AUTO_MODE", "false")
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
    for name in ("memory_store", "run_agent", "delegate_to_expert", "store_skill"):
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
    monkeypatch.setenv("FORCE_FLAG_COPILOT_AUTO_MODE", "false")
    skill = get_default_skills_for_index()[0].name

    async def read(session: ChatSession) -> str:
        answered = await tools.execute_tool(
            "run_capability",
            {"id": f"skill:{skill}", "input": given},
            scene.member.user_id,
            session,
            "call",
            disabled_groups=(),
            disabled_tools=(),
        )
        return json.loads(str(answered.output))["type"]

    assert await read(await _chat(api, scene)) == ResponseType.ERROR
    plain = await create_chat_session(scene.member.user_id, dry_run=False)
    assert await read(plain) == ResponseType.SKILL_LOADED


async def test_a_call_after_the_expert_is_gone_is_an_answer_not_a_failure(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    chat = await _chat(api, scene)
    await prisma.expert.update(where={"id": scene.expert_id}, data={"isArchived": True})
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
            scene.member.user_id, scene.expert_id, **place
        )
        skills = await skills_context_block(
            scene.member.user_id, scene.expert_id, organization_id=scene.org_id
        )

    assert "you are Ada — Analyst, an expert that belongs to the user's team" in who
    assert "You are Ada." in who
    assert [block.tag for block in context] == ["expert_computer"]
    assert skills is None
    told = who + context[0].head
    for promise in ("list_routines", "delegate_to_expert", "stays", "shared folder"):
        assert promise not in told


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
