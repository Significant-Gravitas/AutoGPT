"""Fixtures the chat route tests share."""

from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_mock

from backend.api.features.chat import routes
from backend.copilot.chats import sessions as chat_sessions


@pytest.fixture
def chat_access_holds(mocker: pytest_mock.MockerFixture) -> None:
    """The reader may still use the chat, as every live check of it answers
    here without a database: access to its workspace, which a stream or read
    checks before it starts and again while it runs (`ChatSessionAccessGuard`,
    through `routes.credit_db`), and the chat still being theirs in its
    organization and team, which that guard and the chat's live actions
    (`routes._live_chat_session_action`) each ask."""
    mocker.patch.object(
        routes,
        "credit_db",
        return_value=MagicMock(has_live_resource_access=AsyncMock(return_value=True)),
    )
    mocker.patch(
        "backend.data.db_accessors.require_exact_chat_session_scope", new=AsyncMock()
    )
    mocker.patch.object(routes, "require_exact_chat_session_scope", new=AsyncMock())


@pytest.fixture
def chat_lookups_read_routes(mocker: pytest_mock.MockerFixture) -> None:
    """The chat lookup a route makes through the chat service
    (``backend.copilot.chats.sessions``) reads the chat and the reader's access
    through ``routes``, where these tests stub both, so a stub there decides
    the service's lookup too."""

    async def chat_session_metadata(*args, **kwargs):
        return await routes.get_chat_session_metadata(*args, **kwargs)

    async def live_resource_access(*args, **kwargs):
        return await routes.has_live_resource_access(*args, **kwargs)

    mocker.patch.object(
        chat_sessions, "get_chat_session_metadata", new=chat_session_metadata
    )
    mocker.patch.object(
        chat_sessions, "has_live_resource_access", new=live_resource_access
    )


@pytest.fixture
def organizations_restrict_nobody(mocker: pytest_mock.MockerFixture) -> None:
    """A chat on the person's computer asks the organization it is in, which is
    read from the database (``local_executor/organization.py``). Here each one
    is their own, and that restricts nobody."""
    mocker.patch(
        "backend.api.features.local_executor.organization.team_org_snapshot",
        new=AsyncMock(return_value=None),
    )
