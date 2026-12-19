"""Real-database coverage for #18287: the Files page names the chat each file
was made in, and links to it only when the chat page would open that chat in
the organization the user has open.

The chats are real rows, made, deleted and reset by the code that does it in
production. The files are listed through the route the Files page calls,
directly and over HTTP through the REST app and its organization gate.
"""

from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import httpx
import pytest
from autogpt_libs.auth import get_user_id
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from prisma.models import Expert

from backend.api import org_rollout
from backend.api.features.experts import reset as expert_reset
from backend.api.features.orgs.db import create_org, get_user_default_team
from backend.api.features.workspace.routes import list_workspace_files
from backend.api.rest_api import app
from backend.copilot.model import (
    create_chat_session,
    delete_chat_session,
    update_session_title,
)
from backend.data.user import get_or_create_user
from backend.data.workspace import create_workspace_file, get_or_create_workspace
from backend.util.test import SpinTestServer

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest.fixture
def title_embeddings():
    """Setting a title schedules a background embed of it; stubbed, so no
    embed is left running after the test."""
    with patch(
        "backend.copilot.chat_session_embeddings.schedule_chat_session_embedding"
    ) as schedule:
        yield schedule


@pytest.fixture
def reset_externals():
    """An expert reset also erases its memory graph and its computer, which
    live outside the test database, and tells PostHog."""
    with (
        patch.object(expert_reset, "erase_scope", new=AsyncMock(return_value=0)),
        patch.object(
            expert_reset, "_erase_computer", new=AsyncMock(return_value=False)
        ),
        patch.object(expert_reset, "emit_funnel_event"),
    ):
        yield


@pytest.fixture
async def client():
    # Restored, not cleared: the session's SpinTestServer keeps its own
    # get_user_id override on this app. The organization gate is installed
    # again as rest_api does, since a test before may have cleared it.
    previous = dict(app.dependency_overrides)
    org_rollout.install_org_rollout_boundary(app)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c
    app.dependency_overrides.clear()
    app.dependency_overrides.update(previous)


async def test_a_file_links_only_to_a_chat_the_chat_page_would_open(
    server: SpinTestServer, title_embeddings: MagicMock, reset_externals: None
) -> None:
    user_id, personal = await _user()
    someone_else, _ = await _user()
    shared = str(uuid4())

    in_shared = await create_chat_session(
        user_id, dry_run=False, organization_id=shared
    )
    assert await update_session_title(in_shared.session_id, user_id, "Q3 revenue plan")
    in_personal = await create_chat_session(user_id, dry_run=False)
    # An expert's chat stays in its owner's personal org, and opens in any.
    scout = await _expert(user_id)
    with_expert = await create_chat_session(user_id, dry_run=False, expert_id=scout)
    # Resetting an expert archives its chats: kept, but never opened again.
    reset_one = await _expert(user_id)
    reset = await create_chat_session(user_id, dry_run=False, expert_id=reset_one)
    assert await update_session_title(reset.session_id, user_id, "Old plan")
    deleted = await create_chat_session(user_id, dry_run=False, organization_id=shared)
    # A teammate's chat in the same org: a shared workspace shows its files,
    # but the chat isn't the user's to open.
    theirs = await create_chat_session(
        someone_else, dry_run=False, organization_id=shared
    )
    chats = {
        "shared.md": in_shared,
        "personal.md": in_personal,
        "expert.md": with_expert,
        "reset.md": reset,
        "deleted.md": deleted,
        "theirs.md": theirs,
    }
    for name, chat in chats.items():
        await _file(user_id, name, chat.session_id)
    assert await delete_chat_session(deleted.session_id, user_id)
    await expert_reset.reset_expert(user_id, reset_one)
    # Each title went to the stub, so no real embed was started.
    assert [c.args for c in title_embeddings.call_args_list] == [
        (in_shared.session_id, user_id, "Q3 revenue plan"),
        (reset.session_id, user_id, "Old plan"),
    ]

    # (expert, chat link, chat title) for each file.
    assert await _sources(user_id, shared) == {
        "shared.md": (None, in_shared.session_id, "Q3 revenue plan"),
        "personal.md": (None, None, None),
        "expert.md": (scout, with_expert.session_id, None),
        "reset.md": (reset_one, None, None),
        "deleted.md": (None, None, None),
        "theirs.md": (None, None, None),
    }
    assert await _sources(user_id, personal) == {
        "shared.md": (None, None, None),
        "personal.md": (None, in_personal.session_id, None),
        "expert.md": (scout, with_expert.session_id, None),
        "reset.md": (reset_one, None, None),
        "deleted.md": (None, None, None),
        "theirs.md": (None, None, None),
    }


async def test_files_list_and_rename_in_an_organization_the_user_is_not_in(
    server: SpinTestServer, client: httpx.AsyncClient
) -> None:
    """The workspace is the user's own in every organization. A request that
    names one the gate refuses still lists and renames its files, as before
    chat links; only the links go."""
    user_id, _ = await _user()
    stranger, _ = await _user()
    suffix = uuid4().hex[:8]
    not_theirs = (await create_org(f"Team {suffix}", f"team-{suffix}", stranger)).id
    scout = await _expert(user_id)
    chat = await create_chat_session(user_id, dry_run=False)
    with_expert = await create_chat_session(user_id, dry_run=False, expert_id=scout)
    notes_id = await _file(user_id, "notes.md", chat.session_id)
    await _file(user_id, "brief.md", with_expert.session_id)
    away = {"X-Org-Id": not_theirs}

    listed = await _as(
        client, user_id, "GET", "/api/internal/workspace/files", headers=away
    )
    assert listed.status_code == 200, listed.text
    assert _links(listed.json()["files"]) == {
        "notes.md": (None, None),
        "brief.md": (scout, None),
    }
    renamed = await _as(
        client,
        user_id,
        "PATCH",
        f"/api/internal/workspace/files/{notes_id}",
        headers=away,
        json={"name": "minutes.md"},
    )
    assert renamed.status_code == 200, renamed.text
    assert _links([renamed.json()]) == {"minutes.md": (None, None)}

    # Naming no organization opens the personal one, where both chats open.
    listed = await _as(client, user_id, "GET", "/api/internal/workspace/files")
    assert listed.status_code == 200, listed.text
    assert _links(listed.json()["files"]) == {
        "minutes.md": (None, chat.session_id),
        "brief.md": (scout, with_expert.session_id),
    }
    renamed = await _as(
        client,
        user_id,
        "PATCH",
        f"/api/internal/workspace/files/{notes_id}",
        json={"name": "notes.md"},
    )
    assert renamed.status_code == 200, renamed.text
    assert _links([renamed.json()]) == {"notes.md": (None, chat.session_id)}


async def _user() -> tuple[str, str]:
    """A signed-up user and their personal org, the one a request that names
    none opens."""
    user_id = str(uuid4())
    await get_or_create_user({"sub": user_id, "email": f"{user_id}@example.com"})
    org_id, _ = await get_user_default_team(user_id)
    assert org_id is not None
    return user_id, org_id


async def _expert(owner_id: str) -> str:
    expert = await Expert.prisma().create(
        data={
            "ownerUserId": owner_id,
            "name": "Scout",
            "role": "Research",
            "identity": "Finds things out.",
        }
    )
    return expert.id


async def _file(user_id: str, name: str, session_id: str) -> str:
    workspace = await get_or_create_workspace(user_id)
    file_id = str(uuid4())
    await create_workspace_file(
        workspace_id=workspace.id,
        file_id=file_id,
        name=name,
        path=f"/sessions/{session_id}/{name}",
        storage_path=f"local://{file_id}",
        mime_type="text/markdown",
        size_bytes=5,
    )
    return file_id


async def _sources(
    user_id: str, org_id: str
) -> dict[str, tuple[str | None, str | None, str | None]]:
    response = await list_workspace_files(
        user_id=user_id,
        chat_org_id=org_id,
        session_id=None,
        limit=200,
        offset=0,
        q=None,
        origin=None,
        folder_id=None,
        root_only=False,
        expert_id=None,
        include_user_files=False,
    )
    return {
        f.name: (f.expert_id, f.session_id, f.session_title) for f in response.files
    }


async def _as(
    client: httpx.AsyncClient, user_id: str, method: str, url: str, **kwargs
) -> httpx.Response:
    payload = {"sub": user_id, "role": "user", "email": f"{user_id}@example.com"}
    app.dependency_overrides[get_jwt_payload] = lambda: payload
    app.dependency_overrides[get_user_id] = lambda: user_id
    return await client.request(method, url, **kwargs)


def _links(files: list[dict]) -> dict[str, tuple[str | None, str | None]]:
    """(expert, chat link) for each file."""
    return {f["name"]: (f["expert_id"], f["session_id"]) for f in files}
