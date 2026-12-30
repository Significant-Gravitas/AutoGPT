"""Override session-scoped fixtures so unit tests run without the server."""

from collections.abc import Callable
from unittest.mock import MagicMock

import pytest
from autogpt_libs.auth.models import RequestContext


@pytest.fixture(scope="session")
def server():
    yield None


@pytest.fixture(autouse=True)
def resume_after_reconnect(mocker) -> MagicMock:
    """A connect resumes the owner's paused scheduled chats in the background.
    Without the server there are none, so the call is only recorded."""
    return mocker.patch(
        "backend.api.features.integrations.router.resume_after_reconnect_in_background"
    )


@pytest.fixture
def personal_request_context(test_user_id: str) -> Callable[[], RequestContext]:
    """The caller acting without an organization header, in their personal
    scope: connections made there need no live membership row."""

    def context() -> RequestContext:
        return RequestContext(
            user_id=test_user_id,
            org_id=None,
            team_id=None,
            is_org_owner=True,
            is_org_admin=True,
            is_org_billing_manager=False,
            is_team_admin=False,
            is_team_billing_manager=False,
            seat_status="ACTIVE",
        )

    return context


@pytest.fixture(autouse=True)
def trigger_inbox_discovery(mocker) -> MagicMock:
    """Connecting Google or Microsoft kicks off background inbox tool discovery.
    Unit tests record the trigger without running a live scan."""
    mock = MagicMock()
    mocker.patch(
        "backend.api.features.integrations.router.trigger_inbox_discovery_in_background",
        mock,
    )
    mocker.patch(
        "backend.api.features.integrations.sign_in_connection."
        "trigger_inbox_discovery_in_background",
        mock,
    )
    return mock
