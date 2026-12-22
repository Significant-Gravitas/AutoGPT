"""A new user's onboarding interview, against a real database.

The chat routes find a session only in the organization and team the request
acts in, so the interview has to be made where a personal request acts: the
user's personal organization and its default team. Made anywhere else, every
message, read and review on it is "not found".
"""

from uuid import uuid4

import pytest
from autogpt_libs.auth.models import RequestContext
from prisma.models import ChatSession

from backend.api.features.chat.routes import _validate_and_get_session
from backend.api.features.orgs.db import get_user_default_team
from backend.copilot.onboarding_interview import (
    get_or_create_onboarding_interview_session,
)
from backend.data.user import get_or_create_user
from backend.util.test import SpinTestServer

pytestmark = pytest.mark.asyncio(loop_scope="session")


async def test_a_new_users_interview_is_found_by_the_chat_routes(
    server: SpinTestServer,
) -> None:
    user_id = str(uuid4())
    await get_or_create_user({"sub": user_id, "email": f"{user_id}@example.com"})
    org_id, team_id = await get_user_default_team(user_id)
    assert org_id is not None
    personal = RequestContext(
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

    interview = await get_or_create_onboarding_interview_session(user_id)

    # What reading the interview and sending it a message each ask for.
    for access in ("view", "execute"):
        found = await _validate_and_get_session(
            interview.session_id, user_id, personal, access
        )
        assert found.session_id == interview.session_id
    row = await ChatSession.prisma().find_unique_or_raise(
        where={"id": interview.session_id}
    )
    assert (row.organizationId, row.teamId) == (org_id, team_id)
