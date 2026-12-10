"""Tests for PlatformInfoTool: Otto's guidance goes to Otto, not to MCP clients."""

from unittest.mock import AsyncMock, patch

import pytest

from backend.copilot.rate_limit import SubscriptionTier
from backend.copilot.tools.models import PlatformInfoResponse
from backend.copilot.tools.platform_info import (
    _OTTO_PLATFORM_GUIDANCE,
    PlatformInfoTool,
)

from ._test_data import make_session

_USER = "test-user-platform-info"
_PATH = "backend.copilot.tools.platform_info"


@pytest.fixture(params=[False, True], ids=["billing off", "billing on"])
def billing(request):
    """Both answers the tool gives: open access without billing, or a plan."""
    with patch(
        f"{_PATH}.is_platform_payment_enabled", return_value=request.param
    ), patch(
        f"{_PATH}.get_user_tier", new=AsyncMock(return_value=SubscriptionTier.PRO)
    ):
        yield request.param


def _facts(billing: bool) -> str:
    return "Pro plan" if billing else "Billing is not enabled"


@pytest.mark.asyncio
async def test_otto_gets_the_facts_and_its_guidance(billing):
    session = make_session(_USER)

    result = await PlatformInfoTool()._execute(
        user_id=_USER, session=session, topic="subscription"
    )

    assert isinstance(result, PlatformInfoResponse)
    assert _facts(billing) in result.message
    assert result.message.endswith(f" {_OTTO_PLATFORM_GUIDANCE}")


@pytest.mark.asyncio
async def test_an_mcp_client_gets_the_facts_without_ottos_guidance(billing):
    """An MCP client's model follows its own instructions, and would read
    Otto's script about model providers as one more."""
    session = make_session(_USER)
    session.external_caller = True

    result = await PlatformInfoTool()._execute(
        user_id=_USER, session=session, topic="subscription"
    )

    assert isinstance(result, PlatformInfoResponse)
    assert _facts(billing) in result.message
    for phrase in ("OpenRouter", "Claude SDK", "only mention", "Never direct"):
        assert phrase not in result.message
