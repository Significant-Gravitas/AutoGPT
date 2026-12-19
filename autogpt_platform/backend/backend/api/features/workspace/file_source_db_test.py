"""Real-database coverage for #18287: the Files page names the chat each file
was made in, and links to it only when the chat page would open that chat in
the organization the user has open.

The chats are real rows, made and deleted by the code that does it in
production, and the files are listed through the route the Files page calls.
"""

from uuid import uuid4

import pytest
from autogpt_libs.auth.models import RequestContext
from prisma.models import Expert

from backend.api.features.orgs.db import get_user_default_team
from backend.api.features.workspace.routes import list_workspace_files
from backend.copilot.model import (
    create_chat_session,
    delete_chat_session,
    update_session_title,
)
from backend.data.user import get_or_create_user
from backend.data.workspace import create_workspace_file, get_or_create_workspace
from backend.util.test import SpinTestServer

pytestmark = pytest.mark.asyncio(loop_scope="session")


async def test_a_file_links_only_to_a_chat_the_chat_page_would_open(
    server: SpinTestServer,
) -> None:
    user_id, personal = await _user()
    someone_else, _ = await _user()
    shared = _context(user_id, org_id=str(uuid4()))

    in_shared = await create_chat_session(
        user_id, dry_run=False, organization_id=shared.org_id
    )
    assert await update_session_title(in_shared.session_id, user_id, "Q3 revenue plan")
    in_personal = await create_chat_session(user_id, dry_run=False)
    # An expert's chat stays in its owner's personal org, and opens in any.
    with_expert = await create_chat_session(
        user_id, dry_run=False, expert_id=await _expert(user_id)
    )
    deleted = await create_chat_session(
        user_id, dry_run=False, organization_id=shared.org_id
    )
    # A teammate's chat in the same org: a shared workspace shows its files,
    # but the chat isn't the user's to open.
    theirs = await create_chat_session(
        someone_else, dry_run=False, organization_id=shared.org_id
    )
    chats = {
        "shared.md": in_shared,
        "personal.md": in_personal,
        "expert.md": with_expert,
        "deleted.md": deleted,
        "theirs.md": theirs,
    }
    for name, chat in chats.items():
        await _file(user_id, name, chat.session_id)
    assert await delete_chat_session(deleted.session_id, user_id)

    assert await _sources(user_id, shared) == {
        "shared.md": (in_shared.session_id, "Q3 revenue plan"),
        "personal.md": (None, None),
        "expert.md": (with_expert.session_id, None),
        "deleted.md": (None, None),
        "theirs.md": (None, None),
    }
    assert await _sources(user_id, personal) == {
        "shared.md": (None, None),
        "personal.md": (in_personal.session_id, None),
        "expert.md": (with_expert.session_id, None),
        "deleted.md": (None, None),
        "theirs.md": (None, None),
    }


async def _user() -> tuple[str, RequestContext]:
    """A signed-up user, with their personal org as the open one."""
    user_id = str(uuid4())
    await get_or_create_user({"sub": user_id, "email": f"{user_id}@example.com"})
    org_id, team_id = await get_user_default_team(user_id)
    assert org_id is not None
    return user_id, _context(user_id, org_id=org_id, team_id=team_id)


def _context(
    user_id: str, *, org_id: str, team_id: str | None = None
) -> RequestContext:
    return RequestContext(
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


async def _file(user_id: str, name: str, session_id: str) -> None:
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


async def _sources(
    user_id: str, ctx: RequestContext
) -> dict[str, tuple[str | None, str | None]]:
    response = await list_workspace_files(
        user_id=user_id,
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
    )
    return {f.name: (f.session_id, f.session_title) for f in response.files}
