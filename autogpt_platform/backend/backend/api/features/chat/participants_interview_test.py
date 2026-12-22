"""Nobody is added to an onboarding interview and no shared copy is made of
one, as no link shares one. The people routes, with the chat and every
database call they make stood in for."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock

import fastapi
import httpx
import pytest
from autogpt_libs import auth
from autogpt_libs.auth.models import RequestContext
from pydantic import BaseModel, ConfigDict

from backend.api.features.chat import participants
from backend.copilot.model import ONBOARDING_INTERVIEW_KIND, ChatSession
from backend.data.entitlement import enforce_payment_paywall

OWNER = "owner-1"
TEAMMATE = "teammate-1"
ORG = "org-1"

app = fastapi.FastAPI()
app.include_router(participants.router, prefix="/api/chat")
app.dependency_overrides[auth.get_user_id] = lambda: OWNER
app.dependency_overrides[participants._execute_resource_context] = (
    lambda: RequestContext(
        user_id=OWNER,
        org_id=ORG,
        team_id=None,
        is_org_owner=True,
        is_org_admin=True,
        is_org_billing_manager=False,
        is_team_admin=False,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )
)
app.dependency_overrides[enforce_payment_paywall] = lambda: None


class Chat(BaseModel):
    """The chat the routes act on, and the writes that would let people in."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    session: ChatSession
    added: AsyncMock
    copied: AsyncMock


@pytest.fixture
def chat(mocker) -> Chat:
    session = ChatSession.new(OWNER, dry_run=False, organization_id=ORG)

    @asynccontextmanager
    async def in_the_chat(*_args) -> AsyncIterator[ChatSession]:
        yield session

    mocker.patch.object(participants, "_live_chat_people_action", in_the_chat)
    mocker.patch.object(participants, "refuse_people_outside", AsyncMock())
    mocker.patch.object(
        participants,
        "chat_db",
        return_value=MagicMock(get_next_sequence=AsyncMock(return_value=0)),
    )
    mocker.patch.object(participants, "invalidate_session_cache", AsyncMock())
    mocker.patch.object(
        participants.participants_db,
        "list_chat_participants",
        AsyncMock(return_value=[]),
    )
    return Chat(
        session=session,
        added=mocker.patch.object(
            participants.participants_db, "add_chat_participants", AsyncMock()
        ),
        copied=mocker.patch.object(
            participants.shared_copy,
            "share_as_copy",
            AsyncMock(return_value="copy-1"),
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kind, allowed",
    [(ONBOARDING_INTERVIEW_KIND, False), ("normal", True)],
    ids=["onboarding interview", "ordinary chat"],
)
async def test_nobody_is_added_to_an_onboarding_interview(
    chat: Chat, kind: str, allowed: bool
):
    chat.session.metadata.kind = kind

    response = await _post(chat, "participants")

    assert response.status_code == (200 if allowed else 404), response.text
    assert chat.added.await_count == (1 if allowed else 0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kind, allowed",
    [(ONBOARDING_INTERVIEW_KIND, False), ("normal", True)],
    ids=["onboarding interview", "ordinary chat"],
)
async def test_no_shared_copy_is_made_of_an_onboarding_interview(
    chat: Chat, kind: str, allowed: bool
):
    chat.session.metadata.kind = kind

    response = await _post(chat, "shared-copies")

    assert response.status_code == (200 if allowed else 404), response.text
    assert chat.copied.await_count == (1 if allowed else 0)


async def _post(chat: Chat, route: str) -> httpx.Response:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        return await client.post(
            f"/api/chat/sessions/{chat.session.session_id}/{route}",
            json={"user_ids": [TEAMMATE]},
        )
