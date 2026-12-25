"""Folders of a Local PC chat changed from two tabs at once, and by whom, over
HTTP: the routes, the database and Redis are real. The person's computer is a
stand-in that keeps, as the real one does, one open folder per session id."""

import asyncio
import uuid
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from backend.api.features.chat import routes as chat_routes
from backend.api.request_path.conftest import Account, Accounts
from backend.copilot import transports
from backend.copilot.model import get_chat_session_metadata
from backend.copilot.tools.local_pc_machine import (
    MachineControlError,
    MachineSessionBinding,
)
from backend.copilot.tools.local_pc_shim import ShimHello

pytestmark = pytest.mark.asyncio(loop_scope="session")

SESSIONS = "/api/chat/sessions"
# A cap against a hang, never a wait a passing test sits through.
HANG_SECONDS = 60


class Computer:
    def __init__(self) -> None:
        self.open: dict[str, str] = {}
        self._held: dict[tuple[str, str], tuple[asyncio.Event, asyncio.Event]] = {}

    def hold(self, step: str, folder: str) -> tuple[asyncio.Event, asyncio.Event]:
        """The computer stops at *step* ("attach" or "detach") of *folder*:
        the first event says that it got there, the second lets it go on."""
        self._held[step, folder] = asyncio.Event(), asyncio.Event()
        return self._held[step, folder]

    async def attach(
        self, _presence: Any, *, session_id: str, browse_id: str, directory_ref: str
    ) -> MachineSessionBinding:
        await self._stop_at("attach", directory_ref)
        if session_id in self.open:
            raise MachineControlError(
                "SESSION_ALREADY_ACTIVE", "already open", refused=True
            )
        self.open[session_id] = directory_ref
        return MachineSessionBinding(
            session_id=session_id,
            allowed_root=f"/work/{directory_ref}",
            fingerprint="a" * 64,
            revision=1,
            root_grant=f"grant:{session_id}:{directory_ref}",
        )

    async def detach(self, _presence: Any, session_id: str) -> None:
        folder = self.open.pop(session_id, None)
        if folder:
            await self._stop_at("detach", folder)

    async def _stop_at(self, step: str, folder: str) -> None:
        reached, go_on = self._held.pop((step, folder), (None, None))
        if reached and go_on:
            reached.set()
            async with asyncio.timeout(HANG_SECONDS):
                await go_on.wait()


@pytest.fixture
def computer(monkeypatch: pytest.MonkeyPatch) -> Computer:
    fake = Computer()
    shims = MagicMock(
        wait_for=AsyncMock(),
        get_hello_async=AsyncMock(
            side_effect=lambda session_id: ShimHello(
                machine_id="machine-1",
                platform="linux",
                arch="x86_64",
                allowed_root=f"/work/{fake.open[session_id]}",
            )
        ),
        close_existing_session=AsyncMock(),
    )
    monkeypatch.setattr(transports, "is_deployment_chat_available", lambda: True)
    for name, stand_in in {
        "is_local_executor_enabled": AsyncMock(return_value=True),
        "get_machine_presence": AsyncMock(
            return_value=MagicMock(connection_id="connection-1")
        ),
        "attach_machine_session": fake.attach,
        "detach_machine_session": fake.detach,
        "activate_machine_session": AsyncMock(side_effect=lambda _p, bound: bound),
        "get_shim_manager": lambda: shims,
    }.items():
        monkeypatch.setattr(chat_routes, name, stand_in)
    return fake


@pytest.fixture
def organizations_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")


async def test_two_tabs_that_add_a_folder_at_once_each_keep_theirs(
    api: httpx.AsyncClient, accounts: Accounts, computer: Computer
) -> None:
    """The first tab's add is about to be saved when the second tab adds
    another folder, and a message already works in that one."""
    person = await accounts.personal()
    chat = await _start_chat(api, person)
    reached, go_on = computer.hold("detach", "docs")
    first = asyncio.create_task(_add(api, person, chat, "docs"))
    async with asyncio.timeout(HANG_SECONDS):
        await reached.wait()

    second = await _add(api, person, chat, "app")
    assert second.status_code == 200, second.text
    in_use = await _session_of(chat, person, "app")
    computer.open[in_use] = "app"
    go_on.set()

    assert (await first).status_code == 200, (await first).text
    assert computer.open == {in_use: "app"}
    assert await _folders(api, person, chat) == {"home", "docs", "app"}
    # Each folder's grant is for its own session on the computer.
    for folder in ("docs", "app"):
        await _session_of(chat, person, folder)


async def test_a_tab_that_removes_its_old_folder_again_leaves_the_others_alone(
    api: httpx.AsyncClient, accounts: Accounts, computer: Computer
) -> None:
    """The first tab's add is under way while the second adds a folder and
    removes it. Its page is slow, and it presses Remove once more."""
    person = await accounts.personal()
    chat = await _start_chat(api, person)
    reached, go_on = computer.hold("attach", "docs")
    first = asyncio.create_task(_add(api, person, chat, "docs"))
    async with asyncio.timeout(HANG_SECONDS):
        await reached.wait()
    assert (await _add(api, person, chat, "app")).status_code == 200
    shown = await _folder_id(chat, person, "app")
    assert (await _remove(api, person, chat, shown)).status_code == 200
    go_on.set()
    assert (await first).status_code == 200

    again = await _remove(api, person, chat, shown)

    assert again.status_code == 404
    assert await _folders(api, person, chat) == {"home", "docs"}


async def test_only_the_chats_owner_in_its_organization_changes_its_folders(
    api: httpx.AsyncClient,
    accounts: Accounts,
    computer: Computer,
    organizations_on: None,
) -> None:
    owner, colleague = await accounts.personal(), await accounts.personal()
    org_id, team_id = await accounts.team_org(owner)
    await accounts.join(colleague, org_id, team_id)
    in_team = owner.headers(org_id, team_id)
    chat = await _start_chat(api, owner, in_team)
    assert (await _add(api, owner, chat, "docs", in_team)).status_code == 200
    docs = await _folder_id(chat, owner, "docs")

    for headers in (owner.headers(), colleague.headers(org_id, team_id)):
        added = await _add(api, owner, chat, "app", headers)
        removed = await _remove(api, owner, chat, docs, headers)
        assert (added.status_code, removed.status_code) == (404, 404)

    assert await _folders(api, owner, chat, in_team) == {"home", "docs"}
    assert computer.open == {}
    assert (await _remove(api, owner, chat, docs, in_team)).status_code == 200


async def _start_chat(
    api: httpx.AsyncClient, person: Account, headers: dict[str, str] | None = None
) -> str:
    chat = str(uuid.uuid4())
    made = await api.post(
        SESSIONS,
        json={
            "session_id": chat,
            "execution_target": {
                "kind": "local",
                "machine_id": "machine-1",
                **_pick("home"),
            },
        },
        headers=headers or person.headers(),
    )
    assert made.status_code == 200, made.text
    return chat


async def _add(
    api: httpx.AsyncClient,
    person: Account,
    chat: str,
    folder: str,
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    return await api.post(
        f"{SESSIONS}/{chat}/folders",
        json=_pick(folder),
        headers=headers or person.headers(),
    )


async def _remove(
    api: httpx.AsyncClient,
    person: Account,
    chat: str,
    folder_id: str,
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    return await api.delete(
        f"{SESSIONS}/{chat}/folders/{folder_id}", headers=headers or person.headers()
    )


def _pick(folder: str) -> dict[str, str]:
    return {
        "expected_connection_id": "connection-1",
        "browse_id": "browse-1",
        "directory_ref": folder,
    }


async def _folders(
    api: httpx.AsyncClient,
    person: Account,
    chat: str,
    headers: dict[str, str] | None = None,
) -> set[str]:
    """The folders the chat's page lists."""
    shown = await api.get(f"{SESSIONS}/{chat}", headers=headers or person.headers())
    assert shown.status_code == 200, shown.text
    folders = shown.json()["metadata"]["execution_target"]["folders"]
    return {folder["allowed_root"].removeprefix("/work/") for folder in folders}


async def _folder_id(chat: str, person: Account, folder: str) -> str:
    stored = await get_chat_session_metadata(chat, person.user_id)
    assert stored
    [held] = [
        f for f in stored.metadata.local_folders if f.allowed_root == f"/work/{folder}"
    ]
    return held.folder_id


async def _session_of(chat: str, person: Account, folder: str) -> str:
    """The computer's session for *folder*, which its grant must name."""
    stored = await get_chat_session_metadata(chat, person.user_id)
    assert stored
    session = f"{chat}-{await _folder_id(chat, person, folder)}"
    grants = {f.root_grant for f in stored.metadata.local_folders}
    assert f"grant:{session}:{folder}" in grants
    return session


async def test_a_chat_cannot_be_given_the_id_of_a_folders_session(
    api: httpx.AsyncClient, accounts: Accounts, computer: Computer
) -> None:
    """A folder's session on the computer is named after its chat and folder."""
    me = await accounts.personal()
    chat_id = f"{uuid.uuid4()}-f1"

    refused = await api.post(
        SESSIONS, headers=me.signed_in(), json={"session_id": chat_id}
    )

    assert refused.status_code == 422, refused.text
    assert await get_chat_session_metadata(chat_id) is None
    listed = await api.get(SESSIONS, headers=me.signed_in())
    assert listed.json()["sessions"] == []
