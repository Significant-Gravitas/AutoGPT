"""Whose cloud computer a chat gets, through the real app: the chat routes, the
database and Redis are real, and E2B is a fake that keeps the boxes it makes.
"""

import json
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import datetime, timezone
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
import pytest_asyncio
from e2b import SandboxQuery, SandboxState
from e2b.exceptions import SandboxNotFoundException
from prisma.enums import OwnerType, ResourceVisibility
from pydantic import BaseModel, SecretStr

from backend.api.features.chat import routes as chat_routes
from backend.api.request_path.conftest import Account, Accounts
from backend.blocks.desktop._api import DesktopStream
from backend.blocks.desktop._common import user_volume_name
from backend.copilot import computer, transports
from backend.copilot.chats import team_expert
from backend.copilot.integration_creds import granted_to_box
from backend.copilot.tools import e2b_sandbox
from backend.copilot.tools.e2b_sandbox import SandboxOwner
from backend.data.db import prisma
from backend.data.model import APIKeyCredentials
from backend.data.redis_client import get_redis_async
from backend.integrations.creds_manager import IntegrationCredentialsManager
from backend.util import e2b_network
from backend.util.background import _background_tasks
from backend.util.e2b_network import forget_sandbox

pytestmark = pytest.mark.asyncio(loop_scope="session")

SESSIONS = "/api/chat/sessions"


class Box(BaseModel):
    sandbox_id: str
    metadata: dict[str, str]
    volumes: list[str]
    state: SandboxState = SandboxState.RUNNING
    started_at: datetime
    cpu_count: int = 1
    memory_mb: int = 2048
    template_id: str = "template"

    async def is_running(self) -> bool:
        return True

    async def pause(self) -> None:
        self.state = SandboxState.PAUSED


class FakeE2B:
    """Stands in for ``e2b.AsyncSandbox``."""

    def __init__(self) -> None:
        self.boxes: dict[str, Box] = {}
        self.connected: list[str] = []
        self.kills_fail = False
        self.listing_fails = False
        self.while_creating: Callable[[], Awaitable[None]] | None = None

    async def create(
        self, *, metadata: dict[str, str], volume_mounts: dict | None, **_: Any
    ) -> Box:
        if self.while_creating:
            await self.while_creating()
        box = Box(
            sandbox_id=f"box-{uuid.uuid4().hex}",
            metadata=metadata,
            volumes=list((volume_mounts or {}).values()),
            started_at=datetime.now(timezone.utc),
        )
        self.boxes[box.sandbox_id] = box
        return box

    async def connect(self, sandbox_id: str, **_: Any) -> Box:
        self.connected.append(sandbox_id)
        self.boxes[sandbox_id].state = SandboxState.RUNNING
        return self.boxes[sandbox_id]

    async def get_info(self, sandbox_id: str, **_: Any) -> Box:
        if sandbox_id not in self.boxes:
            raise SandboxNotFoundException(sandbox_id)
        return self.boxes[sandbox_id]

    async def kill(self, sandbox_id: str, **_: Any) -> bool:
        if self.kills_fail:
            raise ConnectionError("E2B is down")
        return self.boxes.pop(sandbox_id, None) is not None

    def list(self, *, query: SandboxQuery, **_: Any) -> "Listing":
        if self.listing_fails:
            raise ConnectionError("E2B is down")
        wanted = (query.metadata or {}).items()
        return Listing(
            [box for box in self.boxes.values() if wanted <= box.metadata.items()]
        )


class Listing:
    def __init__(self, boxes: list[Box]) -> None:
        self._boxes = boxes

    async def next_items(self) -> list[Box]:
        return self._boxes


class Screen:
    """Stands in for the desktop started inside a box."""

    def __init__(self, sandbox: Box) -> None:
        self._sandbox = sandbox

    async def ensure_display(self, *_: Any) -> None: ...

    async def is_workspace_mounted(self) -> bool:
        return True

    async def ensure_persistent_home(self) -> None: ...

    async def stop_stream(self) -> None: ...

    async def start_stream(self, password: str | None) -> tuple[DesktopStream, str]:
        box_id = self._sandbox.sandbox_id
        stream = DesktopStream(url=f"https://{box_id}.test/", sandbox_id=box_id)
        return stream, password or uuid.uuid4().hex


@pytest.fixture(autouse=True)
def a_model_to_chat_with(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(transports, "is_deployment_chat_available", lambda: True)


@pytest_asyncio.fixture(loop_scope="session")
async def e2b(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[FakeE2B]:
    fake = FakeE2B()
    monkeypatch.setenv("CHAT_USE_E2B_SANDBOX", "true")
    monkeypatch.setenv("CHAT_E2B_API_KEY", "test-key")
    monkeypatch.setattr(computer, "chat_config", chat_routes.ChatConfig())
    monkeypatch.setattr(e2b_sandbox, "AsyncSandbox", fake)
    monkeypatch.setattr(e2b_sandbox, "DesktopSession", Screen)
    monkeypatch.setattr(computer, "DesktopSession", Screen)
    monkeypatch.setattr(e2b_sandbox, "ensure_template", AsyncMock())
    monkeypatch.setattr(e2b_sandbox, "take_baseline", AsyncMock())
    monkeypatch.setattr(e2b_sandbox, "run_internal", AsyncMock())
    monkeypatch.setattr(e2b_sandbox, "sleep", AsyncMock())
    monkeypatch.setattr(
        e2b_sandbox, "resolve_volume", AsyncMock(side_effect=lambda name, _key: name)
    )
    monkeypatch.setattr(computer, "platform_spend_refusal", AsyncMock(return_value=""))
    monkeypatch.setattr(computer, "_charge_box_time", AsyncMock())
    yield fake
    await _finish_kills()
    # Out of the count of running boxes, which every test here shares.
    for sandbox_id in fake.boxes:
        await forget_sandbox(sandbox_id)


async def test_a_chat_reusing_a_deleted_chats_id_gets_its_own_computer(
    api: httpx.AsyncClient,
    accounts: Accounts,
    e2b: FakeE2B,
    caplog: pytest.LogCaptureFixture,
) -> None:
    first, second = await accounts.personal(), await accounts.personal()
    chat_id = await _start_chat(api, first)
    firsts_box = await _open_computer(api, first, chat_id)
    assert e2b.boxes[firsts_box].volumes == [user_volume_name(first.user_id)]

    e2b.kills_fail = True
    await _delete_chat(api, first, chat_id)
    # Before the kill has run, the id already leads to no box.
    assert await _cached_box(chat_id) is None
    await _finish_kills()
    assert firsts_box in e2b.boxes
    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert [e for e in errors if firsts_box in e]

    await _start_chat(api, second, chat_id)
    assert await _shown_box(api, second, chat_id) is None
    e2b.connected.clear()
    seconds_box = await _open_computer(api, second, chat_id)

    assert seconds_box != firsts_box
    assert e2b.connected == []
    assert e2b.boxes[seconds_box].metadata["autogpt_user"] == second.user_id
    assert e2b.boxes[seconds_box].volumes == [user_volume_name(second.user_id)]
    assert await _shown_box(api, second, chat_id) == seconds_box


async def test_a_box_still_cached_for_the_id_is_left_alone(
    api: httpx.AsyncClient, accounts: Accounts, e2b: FakeE2B
) -> None:
    """The person is checked where the box is handed over too, not only by the
    delete having forgotten it."""
    first, second = await accounts.personal(), await accounts.personal()
    chat_id = await _start_chat(api, first)
    firsts_box = await _open_computer(api, first, chat_id)
    e2b.kills_fail = True
    await _delete_chat(api, first, chat_id)
    await _finish_kills()
    redis = await get_redis_async()
    await redis.set(_key(chat_id), firsts_box)

    await _start_chat(api, second, chat_id)
    e2b.connected.clear()
    seconds_box = await _open_computer(api, second, chat_id)

    assert seconds_box != firsts_box
    assert e2b.connected == []
    assert firsts_box in e2b.boxes
    assert await _cached_box(chat_id) == seconds_box


async def test_a_late_kill_ends_the_deleted_chats_box_and_not_the_next_ones(
    api: httpx.AsyncClient,
    accounts: Accounts,
    e2b: FakeE2B,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first, second = await accounts.personal(), await accounts.personal()
    chat_id = await _start_chat(api, first)
    await _open_computer(api, first, chat_id)
    e2b.kills_fail = e2b.listing_fails = True
    seconds_box = ""

    async def the_id_is_reused_before_the_next_try(_seconds: float) -> None:
        nonlocal seconds_box
        if not seconds_box:
            await _start_chat(api, second, chat_id)
            seconds_box = await _open_computer(api, second, chat_id)
            e2b.kills_fail = e2b.listing_fails = False

    monkeypatch.setattr(e2b_sandbox, "sleep", the_id_is_reused_before_the_next_try)
    await _delete_chat(api, first, chat_id)
    await _finish_kills()

    assert seconds_box
    assert list(e2b.boxes) == [seconds_box]
    assert await _cached_box(chat_id) == seconds_box


async def test_a_chat_that_takes_the_id_during_the_delete_keeps_its_computer(
    api: httpx.AsyncClient,
    accounts: Accounts,
    e2b: FakeE2B,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first, second = await accounts.personal(), await accounts.personal()
    chat_id = await _start_chat(api, first)
    await _open_computer(api, first, chat_id)
    delete_the_row = chat_routes.delete_chat_session
    seconds_box = ""

    async def and_the_id_is_taken_at_once(*args: Any, **scope: Any) -> bool:
        nonlocal seconds_box
        deleted = await delete_the_row(*args, **scope)
        await _start_chat(api, second, chat_id)
        seconds_box = await _open_computer(api, second, chat_id)
        return deleted

    monkeypatch.setattr(chat_routes, "delete_chat_session", and_the_id_is_taken_at_once)
    await _delete_chat(api, first, chat_id)
    await _finish_kills()

    assert seconds_box
    assert list(e2b.boxes) == [seconds_box]
    assert await _cached_box(chat_id) == seconds_box


async def test_a_computer_still_starting_when_its_chat_is_deleted_is_ended(
    api: httpx.AsyncClient, accounts: Accounts, e2b: FakeE2B
) -> None:
    person = await accounts.personal()
    chat_id = await _start_chat(api, person)

    async def the_chat_is_deleted() -> None:
        await _delete_chat(api, person, chat_id)
        await _finish_kills()

    e2b.while_creating = the_chat_is_deleted
    await _open_computer(api, person, chat_id)
    await _finish_kills()

    assert e2b.boxes == {}


async def test_a_person_keeps_the_computer_of_their_own_chat(
    api: httpx.AsyncClient, accounts: Accounts, e2b: FakeE2B
) -> None:
    person = await accounts.personal()
    chat_id = await _start_chat(api, person)
    box = await _open_computer(api, person, chat_id)
    e2b.boxes[box].state = SandboxState.PAUSED

    assert await _open_computer(api, person, chat_id) == box
    assert list(e2b.boxes) == [box]

    await _delete_chat(api, person, chat_id)
    await _finish_kills()
    assert e2b.boxes == {}


@pytest.mark.parametrize("first", ["the team's expert", "nobody"])
async def test_a_teams_experts_computer_is_never_another_chats(
    api: httpx.AsyncClient, teams: "Teams", e2b: FakeE2B, first: str
) -> None:
    """The same person, the same id, and the old computer still there under it:
    one has a volume of theirs, the other what the team's accounts answered."""
    person, own = teams.member, [user_volume_name(teams.member.user_id)]
    experts = [teams.expert_id, None]
    volumes: list[list[str]] = [[], own]
    if first == "nobody":
        experts.reverse()
        volumes.reverse()
    chat_id = await _start_chat(api, person, expert_id=experts[0])
    old = await _open_computer(api, person, chat_id)
    assert e2b.boxes[old].volumes == volumes[0]
    # The chat's own it is.
    assert await _open_computer(api, person, chat_id) == old
    e2b.kills_fail = True
    in_team = person.headers(teams.org_id, teams.team_id)
    headers = in_team if experts[0] else person.headers()
    await _delete_chat(api, person, chat_id, headers)
    await _finish_kills()
    redis = await get_redis_async()
    await redis.set(_key(chat_id), old)

    await _start_chat(api, person, chat_id, expert_id=experts[1])
    # Nor is it told about the other's, which is still there.
    assert await _shown_box(api, person, chat_id) is None
    e2b.connected.clear()
    new = await _open_computer(api, person, chat_id)

    assert new != old and e2b.connected == []
    assert e2b.boxes[new].volumes == volumes[1]
    assert await _cached_box(chat_id) == new
    assert await _shown_box(api, person, chat_id) == new


@pytest.mark.parametrize("when", ["has run", "is still starting"])
async def test_a_deleted_chats_computer_is_ended_with_a_teams_expert_too(
    api: httpx.AsyncClient, teams: "Teams", e2b: FakeE2B, when: str
) -> None:
    person = teams.member
    chat_id = await _start_chat(api, person, expert_id=teams.expert_id)

    async def delete() -> None:
        headers = person.headers(teams.org_id, teams.team_id)
        await _delete_chat(api, person, chat_id, headers)
        await _finish_kills()

    if when == "is still starting":
        e2b.while_creating = delete
        await _open_computer(api, person, chat_id)
        await _finish_kills()
    else:
        box = await _open_computer(api, person, chat_id)
        assert list(e2b.boxes) == [box]
        # As a turn leaves it.
        e2b.boxes[box].state = SandboxState.PAUSED
        await delete()

    assert e2b.boxes == {}


@pytest.mark.parametrize(
    "since", ["left the team", "archived", "organizations off", "approvals off"]
)
async def test_its_computer_is_shown_only_while_the_person_may_go_on(
    api: httpx.AsyncClient,
    teams: "Teams",
    e2b: FakeE2B,
    monkeypatch: pytest.MonkeyPatch,
    since: str,
) -> None:
    """The page's panel and earlier links alike. What the chat holds stays readable
    for whoever is in the team."""

    async def panel(chat: str) -> int:
        shown = await api.get(
            f"{SESSIONS}/{chat}/computer", headers=teams.member.headers()
        )
        return shown.status_code

    async def opens(link: str) -> int:
        token = httpx.URL(link).params["token"]
        shown = await api.get(
            "/api/desktop-preview/stream",
            params={"token": token},
            headers=teams.member.headers(),
        )
        return shown.status_code

    chats = [
        await _start_chat(api, teams.member, expert_id=expert)
        for expert in (teams.expert_id, None)
    ]
    of_team, of_theirs = [
        (await _open_screen(api, teams.member, chat))["url"] for chat in chats
    ]
    assert (await opens(of_team), await opens(of_theirs)) == (200, 200)
    assert [await panel(chat) for chat in chats] == [200, 200]

    if since == "left the team":
        await prisma.teammember.delete_many(
            where={"teamId": teams.team_id, "userId": teams.member.user_id}
        )
    elif since == "archived":
        await prisma.expert.update(
            where={"id": teams.expert_id}, data={"isArchived": True}
        )
    elif since == "organizations off":
        monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "false")
    else:
        monkeypatch.setenv("FORCE_FLAG_COPILOT_AUTO_MODE", "false")
    assert (await opens(of_team), await opens(of_theirs)) == (404, 200)
    assert [await panel(chat) for chat in chats] == [404, 200]
    read = await api.get(
        f"{SESSIONS}/{chats[0]}",
        headers=teams.member.headers(teams.org_id, teams.team_id),
    )
    in_the_team = since in ("archived", "approvals off")
    assert read.status_code == (200 if in_the_team else 403)


@pytest.mark.parametrize("opened_from", ["the chat's panel", "the expert's page"])
async def test_a_computer_opened_from_the_page_has_its_own_organizations_connections(
    api: httpx.AsyncClient,
    teams: "Teams",
    e2b: FakeE2B,
    monkeypatch: pytest.MonkeyPatch,
    opened_from: str,
) -> None:
    """The person has a login in their personal organization too. A chat opens from
    there as well; an expert's page only from the expert's own organization."""
    monkeypatch.setattr(e2b_network, "proxy_address", lambda: "proxy.test:1080")
    person = teams.member
    here = await _connect_github(person, teams.org_id)
    elsewhere = await _connect_github(person, person.org_id)
    in_team = person.headers(teams.org_id, teams.team_id)
    if opened_from == "the chat's panel":
        chat_id = str(uuid.uuid4())
        made = await api.post(SESSIONS, json={"session_id": chat_id}, headers=in_team)
        assert made.status_code == 200, made.text
        path, headers = f"{SESSIONS}/{chat_id}/desktop", person.headers()
    else:
        expert_id = await _own_expert(person, teams, [here, elsewhere])
        path, headers = f"/api/experts/{expert_id}/computer/desktop", in_team

    opened = await api.post(path, headers=headers)

    assert opened.status_code == 200, opened.text
    box = opened.json()["sandbox_id"]
    organization, logins = (
        await _connections_organization(box),
        await granted_to_box(box, "github"),
    )
    assert (organization, logins) == (teams.org_id, {here})


class Teams(BaseModel):
    member: Account
    org_id: str
    team_id: str
    expert_id: str


@pytest_asyncio.fixture(loop_scope="session")
async def teams(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch, no_schedules: None
) -> AsyncIterator[Teams]:
    """A member of a team, and the expert it owns."""
    for flag in ("SHOW_ORG_SETTINGS", "COPILOT_AUTO_MODE"):
        monkeypatch.setenv(f"FORCE_FLAG_{flag}", "true")
    monkeypatch.setattr(team_expert, "is_deployment_chat_available", lambda: True)
    owner, member = await accounts.personal(), await accounts.personal()
    org_id, general = await accounts.team_org(owner)
    await accounts.join(member, org_id, general)
    team_id = await accounts.team(org_id, member)
    expert = await prisma.expert.create(
        data={
            "name": "Ada",
            "role": "Analyst",
            "identity": "You are Ada.",
            "ownerType": OwnerType.TEAM,
            "visibility": ResourceVisibility.TEAM,
            "organizationId": org_id,
            "teamId": team_id,
        }
    )
    try:
        yield Teams(member=member, org_id=org_id, team_id=team_id, expert_id=expert.id)
    finally:
        await prisma.chatsession.delete_many(where={"organizationId": org_id})
        await prisma.expert.delete_many(where={"organizationId": org_id})


async def _start_chat(
    api: httpx.AsyncClient,
    person: Account,
    chat_id: str | None = None,
    *,
    expert_id: str | None = None,
) -> str:
    chat_id = chat_id or str(uuid.uuid4())
    made = await api.post(
        SESSIONS,
        json={"session_id": chat_id, "expert_id": expert_id},
        headers=person.headers(),
    )
    assert made.status_code == 200, made.text
    assert made.json()["id"] == chat_id
    return chat_id


async def _connect_github(person: Account, organization_id: str) -> str:
    login = APIKeyCredentials(
        provider="github", title="Mine", api_key=SecretStr("github-key")
    )
    manager = IntegrationCredentialsManager().scoped(organization_id)
    await manager.create(person.user_id, login)
    return login.id


async def _own_expert(person: Account, teams: Teams, logins: list[str]) -> str:
    """An expert *person* hired in the company organization, given *logins*."""
    expert = await prisma.expert.create(
        data={
            "name": "Bo",
            "role": "Analyst",
            "identity": "You are Bo.",
            "ownerUserId": person.user_id,
            "organizationId": teams.org_id,
            "teamId": teams.team_id,
            "credentialsSeededAt": datetime.now(timezone.utc),
        }
    )
    await prisma.expertcredential.create_many(
        data=[
            {"expertId": expert.id, "credentialId": login, "provider": "github"}
            for login in logins
        ]
    )
    return expert.id


async def _connections_organization(sandbox_id: str) -> str | None:
    """Whose connections the credential swap looks the box's requests up in."""
    username = await e2b_network._bound_username(sandbox_id)
    assert username is not None
    redis = await get_redis_async()
    record = await redis.get(e2b_network._CREDENTIAL_KEY_PREFIX + username)
    return json.loads(record)["organization_id"]


async def _open_computer(api: httpx.AsyncClient, person: Account, chat_id: str) -> str:
    return (await _open_screen(api, person, chat_id))["sandbox_id"]


async def _open_screen(
    api: httpx.AsyncClient, person: Account, chat_id: str
) -> dict[str, Any]:
    opened = await api.post(f"{SESSIONS}/{chat_id}/desktop", headers=person.headers())
    assert opened.status_code == 200, opened.text
    return opened.json()


async def _shown_box(
    api: httpx.AsyncClient, person: Account, chat_id: str
) -> str | None:
    shown = await api.get(f"{SESSIONS}/{chat_id}/computer", headers=person.headers())
    assert shown.status_code == 200, shown.text
    box = shown.json()["box"]
    return box and box["sandbox_id"]


async def _delete_chat(
    api: httpx.AsyncClient,
    person: Account,
    chat_id: str,
    headers: dict[str, str] | None = None,
) -> None:
    gone = await api.delete(
        f"{SESSIONS}/{chat_id}", headers=headers or person.headers()
    )
    assert gone.status_code == 204, gone.text


async def _finish_kills() -> None:
    for task in [
        task for task in _background_tasks if task.get_name().startswith("e2b-session-")
    ]:
        await task


def _key(chat_id: str) -> str:
    return SandboxOwner.for_session(chat_id).key()


async def _cached_box(chat_id: str) -> str | None:
    redis = await get_redis_async()
    raw = await redis.get(_key(chat_id))
    return raw.decode() if isinstance(raw, bytes) else raw
