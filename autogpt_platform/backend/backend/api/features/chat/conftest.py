"""Fixtures the chat route tests share."""

from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_mock

from backend.api.features.chat import routes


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
