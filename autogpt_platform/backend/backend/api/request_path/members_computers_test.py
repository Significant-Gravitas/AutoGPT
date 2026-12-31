"""An organization that turns its members' own computers off, or only their
screens, end to end: its owner changes the setting and a member tries every way
to their computer, all through the real app, with the database and Redis real.
The computer is a stand-in at the far end of the wire that keeps what it was
asked (``office_pc_test_support``), and a message begins its turn as the engine does.
"""

import uuid
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
import pytest_asyncio
from pydantic import BaseModel

from backend.api.features.local_executor.consent import _consent_key
from backend.api.features.local_executor.organization import OrganizationRefusedError
from backend.api.features.local_executor.state import (
    _recording_order_key,
    _recordings_key,
)
from backend.api.features.orgs import db as org_db
from backend.api.request_path.conftest import Account, Accounts
from backend.api.request_path.office_pc_test_support import (
    CONNECTION,
    FOLDERS,
    MACHINE,
    OfficePC,
)
from backend.copilot import transports
from backend.copilot.local_folders import local_folders
from backend.copilot.model import get_chat_session
from backend.copilot.sdk import service
from backend.copilot.sdk.computer_use_harness_test import SEE, Turn, begin_turn, read
from backend.copilot.tools.local_pc_relay import get_local_pc_relay
from backend.copilot.tools.local_pc_shim import LocalPCShim
from backend.data.db import prisma
from backend.data.redis_client import get_redis_async

pytestmark = pytest.mark.asyncio(loop_scope="session")

SESSIONS = "/api/chat/sessions"
EXECUTORS = "/api/copilot/executors"

NOT_IN_ACME = "Acme doesn't allow members' own computers."
CHAT_NOT_IN_ACME = (
    "Acme doesn't allow members' own computers, so this chat can't reach yours. An "
    "owner or admin can change that in the organization's settings."
)
NO_SCREENS_IN_ACME = "Acme doesn't let Otto use members' screens."
UNCHECKED = (
    "Whether this organization allows members' own computers could not be checked "
    "just now. Try again."
)


class Place(BaseModel):
    """Where a chat is: an organization and a team in it."""

    org_id: str
    team_id: str


class Scene(BaseModel):
    """Ada works in two companies, Acme and Globex, and has her own
    organization. The boss owns both companies."""

    ada: Account
    boss: Account
    acme: Place
    globex: Place

    @property
    def own(self) -> Place:
        return Place(org_id=self.ada.org_id, team_id=self.ada.team_id)

    def at(self, place: Place, who: Account | None = None) -> dict[str, str]:
        return (who or self.ada).headers(place.org_id, place.team_id)


@pytest.fixture(autouse=True)
def rollout(monkeypatch: pytest.MonkeyPatch) -> None:
    """Organizations and Local PC are on for everyone here. Approvals are off,
    so computer use is asked about in the pop-up."""
    for flag, value in {
        "SHOW_ORG_SETTINGS": "true",
        "LOCAL_PC_EXECUTOR": "true",
        "LOCAL_PC_COMPUTER_USE": "true",
        "WORKFLOW_RECORDING": "true",
        "COPILOT_AUTO_MODE": "false",
    }.items():
        monkeypatch.setenv(f"FORCE_FLAG_{flag}", value)
    monkeypatch.setattr(transports, "is_deployment_chat_available", lambda: True)


@pytest_asyncio.fixture(loop_scope="session")
async def scene(api: httpx.AsyncClient, accounts: Accounts) -> Scene:
    ada, boss = await accounts.personal(), await accounts.personal()
    companies: list[Place] = []
    for name in ("Acme", "Globex"):
        org_id, team_id = await accounts.team_org(boss)
        await accounts.join(ada, org_id, team_id)
        place = Place(org_id=org_id, team_id=team_id)
        await _change(api, boss, place, name=name)
        companies.append(place)
    return Scene(ada=ada, boss=boss, acme=companies[0], globex=companies[1])


@pytest_asyncio.fixture(loop_scope="session")
async def computer(
    scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[OfficePC]:
    """Ada's computer, connected."""
    ada = scene.ada.user_id
    pc = OfficePC(ada)
    monkeypatch.setattr(get_local_pc_relay(), "open_transport", pc.open_transport)
    await pc.connect()
    yield pc
    await pc.disconnect()
    redis = await get_redis_async()
    for chat in await prisma.chatsession.find_many(where={"userId": ada}):
        for key in (
            _consent_key(chat.id, ada),
            _recordings_key(chat.id),
            _recording_order_key(chat.id),
        ):
            await redis.delete(key)


# ── Computers off ────────────────────────────────────────────────────────────


async def test_with_computers_off_no_chat_starts_on_one(
    api: httpx.AsyncClient, scene: Scene, computer: OfficePC
) -> None:
    changed = await _change(
        api, scene.boss, scene.acme, members_computers_allowed=False
    )
    assert changed["members_computers_allowed"] is False
    # The screens' own switch was not touched, and can't be on without them.
    assert changed["members_screens_allowed"] is False
    at_acme = scene.at(scene.acme)

    listed = await api.get(EXECUTORS, headers=at_acme)
    assert listed.status_code == 200, listed.text
    assert listed.json() == {
        "executors": [],
        "organization_refusal": {
            "organization": "Acme",
            "refuses": "computers",
            "message": NOT_IN_ACME,
        },
    }
    _refused(await _browse(api, at_acme), NOT_IN_ACME)
    _refused(await _start(api, at_acme), NOT_IN_ACME)

    assert computer.asked == []
    chats = await api.get(SESSIONS, headers=at_acme)
    assert chats.json()["total"] == 0


async def test_with_computers_off_a_chat_already_on_one_reaches_it_no_more(
    api: httpx.AsyncClient, scene: Scene, computer: OfficePC
) -> None:
    chat = await _chat_on_the_computer(api, scene, scene.acme)
    shown = await _status(api, scene, chat)
    assert (shown["kind"], shown["organization_refusal"]) == ("shim", None)
    before = list(computer.asked)

    await _change(api, scene.boss, scene.acme, members_computers_allowed=False)

    off = await _status(api, scene, chat)
    assert off["kind"] == "none"
    assert off["organization_refusal"] == {
        "organization": "Acme",
        "refuses": "computers",
        "message": CHAT_NOT_IN_ACME,
    }
    # What an open page would still try, and the chat's next message.
    _refused(await _add_folder(api, scene, scene.acme, chat), CHAT_NOT_IN_ACME)
    _refused(await _allow_computer_use(api, scene, chat, shown), CHAT_NOT_IN_ACME)
    _refused(await _record(api, scene, chat), CHAT_NOT_IN_ACME)
    assert await _next_message(scene, chat) == CHAT_NOT_IN_ACME
    assert computer.asked == before

    await _change(api, scene.boss, scene.acme, members_computers_allowed=True)

    assert (await _status(api, scene, chat))["organization_refusal"] is None
    working = await _next_message(scene, chat)
    assert isinstance(working, LocalPCShim)
    assert (await working.commands.run("dir")).stdout == "Done."


async def test_what_one_organization_turns_off_stays_on_everywhere_else(
    api: httpx.AsyncClient, scene: Scene, computer: OfficePC
) -> None:
    """The organization a chat is in decides, whichever one a request names."""
    at_acme = scene.at(scene.acme)
    acme_chat = await _chat_on_the_computer(api, scene, scene.acme)
    globex_chat = await _chat_on_the_computer(api, scene, scene.globex)
    await _change(api, scene.boss, scene.acme, members_computers_allowed=False)

    for place in (scene.globex, scene.own):
        there = scene.at(place)
        listed = (await api.get(EXECUTORS, headers=there)).json()
        assert [pc["display_name"] for pc in listed["executors"]] == ["OFFICE-PC"]
        assert listed["organization_refusal"] is None
        browsed = await _browse(api, there)
        assert browsed.status_code == 200, browsed.text
        chat = await _chat_on_the_computer(api, scene, place)
        added = await _add_folder(api, scene, place, chat)
        assert added.status_code == 200, added.text
        assert isinstance(await _next_message(scene, chat), LocalPCShim)

    # Globex's chat, from a page that has Acme open, and the other way round.
    shown = await _status(api, scene, globex_chat, at_acme)
    assert shown["organization_refusal"] is None
    allowed = await _allow_computer_use(api, scene, globex_chat, shown, at_acme)
    assert allowed.status_code == 200, allowed.text
    recorded = await _record(api, scene, globex_chat, at_acme)
    assert recorded.status_code == 200, recorded.text
    at_globex = scene.at(scene.globex)
    assert (await _status(api, scene, acme_chat, at_globex))["kind"] == "none"
    _refused(
        await _allow_computer_use(api, scene, acme_chat, shown, at_globex),
        CHAT_NOT_IN_ACME,
    )
    _refused(await _record(api, scene, acme_chat, at_globex), CHAT_NOT_IN_ACME)


async def test_an_experts_chat_goes_by_the_organization_it_was_hired_in(
    api: httpx.AsyncClient, scene: Scene, computer: OfficePC
) -> None:
    """Its chats are made there, whichever organization is open."""
    expert = await prisma.expert.create(
        data={
            "name": "Max",
            "role": "Bookkeeper",
            "identity": "You are Max.",
            "ownerUserId": scene.ada.user_id,
            "organizationId": scene.acme.org_id,
            "teamId": scene.acme.team_id,
        }
    )
    at_globex = scene.at(scene.globex)
    made = await _start(api, at_globex, expert_id=expert.id)
    assert made.status_code == 200, made.text
    assert made.json()["organization_id"] == scene.acme.org_id
    before = list(computer.asked)

    await _change(api, scene.boss, scene.acme, members_computers_allowed=False)

    _refused(await _start(api, at_globex, expert_id=expert.id), NOT_IN_ACME)
    assert computer.asked == before


# ── Screens off ──────────────────────────────────────────────────────────────


async def test_with_screens_off_otto_works_in_the_folder_and_sees_nothing(
    api: httpx.AsyncClient, scene: Scene, computer: OfficePC
) -> None:
    """A turn is under way when the owner turns the screens off."""
    chat = await _chat_on_the_computer(api, scene, scene.acme)
    shown = await _status(api, scene, chat)
    assert "get_window_state" in shown["computer_use_tools"]
    allowed = await _allow_computer_use(api, scene, chat, shown)
    assert allowed.status_code == 200, allowed.text
    recording = (await _record(api, scene, chat)).json()["recording_id"]
    turn = await _turn(scene, chat)
    assert _text(await turn.call(SEE)) == "Done."
    before = list(computer.asked)

    changed = await _change(api, scene.boss, scene.acme, members_screens_allowed=False)
    assert changed["members_computers_allowed"] is True
    assert changed["members_screens_allowed"] is False

    # Its next call, and every tool that reads the screen or a recording of it.
    for name, tool in turn.tools.items():
        answer = read(await tool({**SEE, "recording_id": recording}))
        assert answer["code"] == "COMPUTER_USE_OFF_IN_ORGANIZATION", name
        assert "Acme" not in answer["error"]
    # What the page shows, and what one that is still open would try.
    shown = await _status(api, scene, chat)
    assert (shown["kind"], shown["computer_use_tools"]) == ("shim", None)
    assert (shown["recording_channels"], shown["recording_routes"]) == (None, None)
    assert shown["organization_refusal"] == {
        "organization": "Acme",
        "refuses": "screens",
        "message": NO_SCREENS_IN_ACME,
    }
    still_open = {**shown, "computer_use_tools": ["click"]}
    _refused(
        await _allow_computer_use(api, scene, chat, still_open), NO_SCREENS_IN_ACME
    )
    _refused(await _record(api, scene, chat), NO_SCREENS_IN_ACME)
    _refused(
        await api.post(
            f"/api/copilot/sessions/{chat}/executor/recording/{recording}/review",
            json={},
            headers=scene.at(scene.acme),
        ),
        NO_SCREENS_IN_ACME,
    )
    assert computer.asked == before
    # A recording under way can always be stopped, and a no is always taken.
    stopped = await api.post(
        f"/api/copilot/sessions/{chat}/executor/recording/stop",
        json={"recording_id": recording},
        headers=scene.at(scene.acme),
    )
    assert stopped.status_code == 200, stopped.text

    # The chat's next message: files and commands work, and a call for the screen says
    # why it doesn't.
    working = await _next_message(scene, chat)
    assert isinstance(working, LocalPCShim)
    assert (await working.commands.run("dir")).stdout == "Done."
    turn, before = await _begin(scene, chat, working), list(computer.asked)
    assert read(await turn.call(SEE))["code"] == "COMPUTER_USE_OFF_IN_ORGANIZATION"
    assert computer.asked == before

    await _change(api, scene.boss, scene.acme, members_screens_allowed=True)

    turn = await _begin(scene, chat, working)
    assert _text(await turn.call(SEE)) == "Done."


async def test_a_no_to_computer_use_is_taken_whatever_the_organization_says(
    api: httpx.AsyncClient, scene: Scene, computer: OfficePC
) -> None:
    chat = await _chat_on_the_computer(api, scene, scene.acme)
    await _change(api, scene.boss, scene.acme, members_screens_allowed=False)

    said_no = await api.post(
        f"/api/copilot/sessions/{chat}/executor/consent",
        json={"approved": False},
        headers=scene.at(scene.acme),
    )

    assert said_no.status_code == 200, said_no.text
    assert said_no.json() == {"computer_use_consent": "denied"}


# ── Who decides ──────────────────────────────────────────────────────────────


async def test_only_those_who_change_the_organization_change_this(
    api: httpx.AsyncClient, scene: Scene, computer: OfficePC
) -> None:
    acme = f"/api/orgs/{scene.acme.org_id}"
    at_acme = scene.at(scene.acme)
    everything_off = {
        "members_computers_allowed": False,
        "members_screens_allowed": False,
    }

    refused = await api.patch(acme, json=everything_off, headers=at_acme)

    assert refused.status_code == 403, refused.text
    seen = (await api.get(acme, headers=at_acme)).json()
    assert seen["members_computers_allowed"] is True
    assert seen["members_screens_allowed"] is True

    await prisma.orgmember.update_many(
        where={"orgId": scene.acme.org_id, "userId": scene.ada.user_id},
        data={"isAdmin": True},
    )
    as_admin = await api.patch(acme, json=everything_off, headers=at_acme)
    assert as_admin.status_code == 200, as_admin.text
    seen = (await api.get(acme, headers=scene.at(scene.acme, scene.boss))).json()
    assert seen["members_computers_allowed"] is False


async def test_nobody_turns_it_off_in_their_personal_organization(
    api: httpx.AsyncClient, scene: Scene, computer: OfficePC
) -> None:
    refused = await api.patch(
        f"/api/orgs/{scene.ada.org_id}",
        json={"members_computers_allowed": False},
        headers=scene.ada.headers(),
    )

    assert refused.status_code == 400, refused.text
    chat = await _chat_on_the_computer(api, scene, scene.own)
    assert isinstance(await _next_message(scene, chat), LocalPCShim)


# ── A setting that can't be read ─────────────────────────────────────────────


async def test_a_setting_that_cannot_be_read_refuses_in_words_of_its_own(
    api: httpx.AsyncClient,
    scene: Scene,
    computer: OfficePC,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    at_acme = scene.at(scene.acme)
    chat = await _chat_on_the_computer(api, scene, scene.acme)
    own_chat = await _chat_on_the_computer(api, scene, scene.own)
    shown = await _status(api, scene, chat)
    assert (await _allow_computer_use(api, scene, chat, shown)).status_code == 200
    turn = await _turn(scene, chat)
    before = list(computer.asked)

    monkeypatch.setattr(
        org_db, "get_org_computers", AsyncMock(side_effect=ConnectionError("away"))
    )

    for refused in (
        await api.get(EXECUTORS, headers=at_acme),
        await _browse(api, at_acme),
        await _start(api, at_acme),
        await _add_folder(api, scene, scene.acme, chat),
        await api.get(f"/api/copilot/sessions/{chat}/executor", headers=at_acme),
        await _allow_computer_use(api, scene, chat, shown),
        await _record(api, scene, chat),
    ):
        assert refused.status_code == 503, refused.text
        assert refused.json()["detail"]["message"] == UNCHECKED
        assert refused.headers["Retry-After"]
    assert await _next_message(scene, chat) == UNCHECKED
    answer = read(await turn.call(SEE))
    assert answer["code"] == "COMPUTER_USE_ORGANIZATION_UNCHECKED"
    assert computer.asked == before

    # Her own organization has no such setting, so nothing changes in it.
    assert (await _status(api, scene, own_chat))["kind"] == "shim"
    assert isinstance(await _next_message(scene, own_chat), LocalPCShim)


# ── What the people, the page and the engine do ──────────────────────────────


async def _change(
    api: httpx.AsyncClient, who: Account, place: Place, **change: Any
) -> dict[str, Any]:
    changed = await api.patch(
        f"/api/orgs/{place.org_id}",
        json=change,
        headers=who.headers(place.org_id, place.team_id),
    )
    assert changed.status_code == 200, changed.text
    return changed.json()


async def _browse(api: httpx.AsyncClient, headers: dict[str, str]) -> httpx.Response:
    return await api.post(
        f"{EXECUTORS}/{MACHINE}/directories",
        json={"expected_connection_id": CONNECTION},
        headers=headers,
    )


def _pick(folder: str) -> dict[str, str]:
    return {
        "expected_connection_id": CONNECTION,
        "browse_id": "browse-1",
        "directory_ref": folder,
    }


async def _start(
    api: httpx.AsyncClient, headers: dict[str, str], **chat: str
) -> httpx.Response:
    target = {"kind": "local", "machine_id": MACHINE, **_pick("projects")}
    return await api.post(
        SESSIONS,
        json={"session_id": str(uuid.uuid4()), "execution_target": target, **chat},
        headers=headers,
    )


async def _chat_on_the_computer(
    api: httpx.AsyncClient, scene: Scene, place: Place
) -> str:
    made = await _start(api, scene.at(place))
    assert made.status_code == 200, made.text
    assert made.json()["organization_id"] == place.org_id
    return made.json()["id"]


async def _add_folder(
    api: httpx.AsyncClient, scene: Scene, place: Place, chat: str
) -> httpx.Response:
    return await api.post(
        f"{SESSIONS}/{chat}/folders", json=_pick("invoices"), headers=scene.at(place)
    )


async def _status(
    api: httpx.AsyncClient,
    scene: Scene,
    chat: str,
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    """What the chat's page reads of its computer every few seconds."""
    status = await api.get(
        f"/api/copilot/sessions/{chat}/executor",
        headers=headers or scene.at(scene.acme),
    )
    assert status.status_code == 200, status.text
    return status.json()


async def _allow_computer_use(
    api: httpx.AsyncClient,
    scene: Scene,
    chat: str,
    shown: dict[str, Any],
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    """Allow in the pop-up what the page has *shown* there."""
    return await api.post(
        f"/api/copilot/sessions/{chat}/executor/consent",
        json={
            "approved": True,
            "expected_machine_id": MACHINE,
            "expected_driver": "cua-driver 0.38.0",
            "expected_tools": shown["computer_use_tools"],
        },
        headers=headers or scene.at(scene.acme),
    )


async def _record(
    api: httpx.AsyncClient,
    scene: Scene,
    chat: str,
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    return await api.post(
        f"/api/copilot/sessions/{chat}/executor/recording/start",
        json={},
        headers=headers or scene.at(scene.acme),
    )


async def _next_message(scene: Scene, chat: str) -> LocalPCShim | str:
    """The computer the chat's next turn works on, set up as the engine sets it
    up, or what the turn says instead."""
    session = await get_chat_session(chat, scene.ada.user_id)
    assert session is not None
    target = session.metadata.execution_target
    assert target.kind == "local"
    try:
        shim = await service._setup_local_pc_executor(
            chat,
            scene.ada.user_id,
            service.config,
            target,
            [f for f in local_folders(chat, session.metadata) if not f.is_primary],
            organization_id=session.organization_id,
        )
    except OrganizationRefusedError as refused:
        return refused.message
    assert shim is not None
    assert shim.allowed_root == FOLDERS["projects"]
    return shim


async def _begin(scene: Scene, chat: str, computer: LocalPCShim) -> Turn:
    session = await get_chat_session(chat, scene.ada.user_id)
    assert session is not None
    return await begin_turn(scene.ada.user_id, session, computer)


async def _turn(scene: Scene, chat: str) -> Turn:
    working = await _next_message(scene, chat)
    assert isinstance(working, LocalPCShim)
    return await _begin(scene, chat, working)


def _refused(response: httpx.Response, words: str) -> None:
    assert response.status_code == 403, response.text
    assert response.json()["detail"]["message"] == words


def _text(result: dict[str, Any]) -> str:
    return result["content"][0]["text"]
