"""Real-database coverage for #18287: the Files page names the chat each file
was made in, and links to it only when the chat page would open that chat in
the organization and team the files are listed in.

A chat's files are written in its owner's workspace, in the chat's own
organization and team (`get_workspace_manager`), and each person lists only
their own workspace, in the organization and team the request resolves to. So
only a chat's owner ever lists its files, and the link follows the chat page's
own scoping (`_own_org_scope`).

The chats are real rows, made, deleted and reset by the code that does it in
production. The files are listed through the route the Files page calls,
directly and over HTTP through the REST app and its organization gate.
"""

from unittest.mock import AsyncMock, patch
from uuid import uuid4

import httpx
import pytest
from autogpt_libs.auth import get_user_id
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from autogpt_libs.auth.models import RequestContext
from prisma.models import Expert, Team

from backend.api import org_rollout
from backend.api.features.experts import reset as expert_reset
from backend.api.features.orgs.db import (
    add_org_member,
    create_org,
    get_user_default_team,
)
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
    server: SpinTestServer, reset_externals: None
) -> None:
    user_id, personal, team = await _user()
    someone_else, theirs_org, theirs_team = await _user()
    other_org, other_team = await _team_org(user_id)

    chat = await create_chat_session(
        user_id, dry_run=False, organization_id=personal, team_id=team
    )
    assert await update_session_title(chat.session_id, user_id, "Q3 revenue plan")
    # An expert's chat is pinned to its owner's personal organization.
    scout = await _expert(user_id)
    with_expert = await create_chat_session(user_id, dry_run=False, expert_id=scout)
    # Resetting an expert archives its chats: kept, but never opened again.
    reset_one = await _expert(user_id)
    reset = await create_chat_session(user_id, dry_run=False, expert_id=reset_one)
    assert await update_session_title(reset.session_id, user_id, "Old plan")
    deleted = await create_chat_session(
        user_id, dry_run=False, organization_id=personal, team_id=team
    )
    # Not the user's to open here: someone else's chat, and the user's own
    # chat in another organization.
    theirs = await create_chat_session(
        someone_else, dry_run=False, organization_id=theirs_org, team_id=theirs_team
    )
    elsewhere = await create_chat_session(
        user_id, dry_run=False, organization_id=other_org, team_id=other_team
    )
    chats = {
        "chat.md": chat,
        "expert.md": with_expert,
        "reset.md": reset,
        "deleted.md": deleted,
        "theirs.md": theirs,
        "elsewhere.md": elsewhere,
    }
    for name, made_in in chats.items():
        await _file(user_id, name, made_in.session_id, personal, team)
    assert await delete_chat_session(deleted.session_id, user_id, personal, team)
    await expert_reset.reset_expert(user_id, reset_one)

    # (expert, chat link, chat title) for each file.
    assert await _sources(user_id, personal, team) == {
        "chat.md": (None, chat.session_id, "Q3 revenue plan"),
        "expert.md": (scout, with_expert.session_id, None),
        "reset.md": (reset_one, None, None),
        "deleted.md": (None, None, None),
        "theirs.md": (None, None, None),
        "elsewhere.md": (None, None, None),
    }


async def test_a_teammates_chat_never_links_in_a_team_they_share(
    server: SpinTestServer,
) -> None:
    """In a team both people are in, the user's own chat links and their
    teammate's doesn't: it isn't the user's to open."""
    user_id, _, _ = await _user()
    teammate, _, _ = await _user()
    org, team = await _team_org(user_id)
    await add_org_member(org, teammate)
    ours = await create_chat_session(
        user_id, dry_run=False, organization_id=org, team_id=team
    )
    theirs = await create_chat_session(
        teammate, dry_run=False, organization_id=org, team_id=team
    )
    await _file(user_id, "ours.md", ours.session_id, org, team)
    await _file(user_id, "theirs.md", theirs.session_id, org, team)

    assert await _sources(user_id, org, team) == {
        "ours.md": (None, ours.session_id, None),
        "theirs.md": (None, None, None),
    }


async def test_the_files_page_links_its_chats_through_the_organization_gate(
    server: SpinTestServer, client: httpx.AsyncClient
) -> None:
    """Over HTTP, as the Files page asks. Naming no organization lists the
    personal workspace, where both chats open, and a rename keeps the link.
    Files are listed in an organization, so one the user isn't in is refused
    whole."""
    user_id, personal, team = await _user()
    stranger, _, _ = await _user()
    not_theirs, _ = await _team_org(stranger)
    scout = await _expert(user_id)
    chat = await create_chat_session(
        user_id, dry_run=False, organization_id=personal, team_id=team
    )
    with_expert = await create_chat_session(user_id, dry_run=False, expert_id=scout)
    notes_id = await _file(user_id, "notes.md", chat.session_id, personal, team)
    await _file(user_id, "brief.md", with_expert.session_id, personal, team)

    listed = await _as(client, user_id, "GET", "/api/workspace/files")
    assert listed.status_code == 200, listed.text
    assert _links(listed.json()["files"]) == {
        "notes.md": (None, chat.session_id),
        "brief.md": (scout, with_expert.session_id),
    }
    renamed = await _as(
        client,
        user_id,
        "PATCH",
        f"/api/workspace/files/{notes_id}",
        json={"name": "minutes.md"},
    )
    assert renamed.status_code == 200, renamed.text
    assert _links([renamed.json()]) == {"minutes.md": (None, chat.session_id)}

    away = {"X-Org-Id": not_theirs}
    refused = await _as(client, user_id, "GET", "/api/workspace/files", headers=away)
    assert refused.status_code == 403, refused.text


async def _user() -> tuple[str, str, str]:
    """A signed-up user, with their personal organization and its default
    team: where a request that names none works."""
    user_id = str(uuid4())
    await get_or_create_user({"sub": user_id, "email": f"{user_id}@example.com"})
    org_id, team_id = await get_user_default_team(user_id)
    assert org_id is not None and team_id is not None
    return user_id, org_id, team_id


async def _team_org(owner_id: str) -> tuple[str, str]:
    """A team organization *owner_id* owns, and its default team."""
    suffix = uuid4().hex[:8]
    org = await create_org(f"Team {suffix}", f"team-{suffix}", owner_id)
    team = await Team.prisma().find_first_or_raise(
        where={"orgId": org.id, "isDefault": True}
    )
    return org.id, team.id


async def _expert(owner_id: str) -> str:
    """An expert hired into its owner's personal workspace."""
    org_id, team_id = await get_user_default_team(owner_id)
    expert = await Expert.prisma().create(
        data={
            "ownerUserId": owner_id,
            "name": "Scout",
            "role": "Research",
            "identity": "Finds things out.",
            "organizationId": org_id,
            "teamId": team_id,
        }
    )
    return expert.id


async def _file(
    user_id: str, name: str, session_id: str, org_id: str, team_id: str
) -> str:
    """A file in *user_id*'s workspace, made in *session_id* and written in
    the organization and team it is listed in."""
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
        organization_id=org_id,
        team_id=team_id,
    )
    return file_id


async def _sources(
    user_id: str, org_id: str, team_id: str
) -> dict[str, tuple[str | None, str | None, str | None]]:
    ctx = RequestContext(
        user_id=user_id,
        org_id=org_id,
        team_id=team_id,
        is_org_owner=True,
        is_org_admin=True,
        is_org_billing_manager=False,
        is_team_admin=True,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )
    response = await list_workspace_files(
        ctx=ctx,
        session_id=None,
        limit=200,
        offset=0,
        q=None,
        origin=None,
        folder_id=None,
        root_only=False,
        expert_id=None,
        include_user_files=False,
        include_internal=False,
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
