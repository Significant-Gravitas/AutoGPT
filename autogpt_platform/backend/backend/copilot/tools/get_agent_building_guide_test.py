"""Tests for GetAgentBuildingGuideTool."""

import pytest

from backend.copilot.model import ChatSession
from backend.copilot.tools.enter_building_mode import BuildingModeResponse
from backend.copilot.tools.get_agent_building_guide import (
    _TRIGGER_AGENTS_HEADING,
    AgentBuildingGuideResponse,
    GetAgentBuildingGuideTool,
    _load_guide,
    _strip_h3_section,
)
from backend.copilot.tools.models import ResponseType


def test_load_guide_returns_string():
    guide = _load_guide()
    assert isinstance(guide, str)
    assert len(guide) > 100


def test_load_guide_caches():
    guide1 = _load_guide()
    guide2 = _load_guide()
    assert guide1 is guide2


def test_guide_contains_trigger_agents_heading():
    """Sanity check: the heading sentinel used to gate the trigger-agents
    section must actually appear in the guide. If this fails, either the
    heading was renamed or the section was removed — update the sentinel
    in get_agent_building_guide.py to match."""
    guide = _load_guide()
    assert f"\n### {_TRIGGER_AGENTS_HEADING}" in guide


def test_guide_mandates_separate_trigger_and_action_agents():
    """OPEN-3155: the trigger-agents guidance must tell the model to split
    polling and action into two separate agents (not one scheduled agent that
    runs every poll). If this phrase is reworded, update the sentinel here —
    but keep the two-agent-separation guidance present."""
    guide = _load_guide()
    assert "TWO SEPARATE agents" in guide


def test_guide_warns_against_over_splitting_scheduled_agents():
    """OPEN-3155: the guidance must also warn against over-splitting — a plain
    'do X on a schedule' agent that acts every run should stay a single agent.
    Guards the boundary clause from being dropped in future edits."""
    guide = _load_guide()
    assert "do NOT over-split" in guide


def test_strip_h3_section_preserves_following_sections():
    """A future H3 section appended after the gated one must survive
    the strip — that's the whole reason the gating is section-aware
    rather than strip-to-EOF."""
    guide = "\n".join(
        [
            "## Title",
            "",
            "### First Section",
            "",
            "alpha",
            "",
            "### Building Trigger Agents",
            "",
            "secret",
            "",
            "### Future Section",
            "",
            "beta",
        ]
    )
    stripped = _strip_h3_section(guide, "Building Trigger Agents")
    assert "alpha" in stripped
    assert "secret" not in stripped
    assert "Building Trigger Agents" not in stripped
    assert "### Future Section" in stripped
    assert "beta" in stripped


def test_strip_h3_section_no_op_when_heading_missing():
    """Stripping a missing heading is a no-op (defensive — guards
    against the heading being renamed without the sentinel updated)."""
    guide = "## Title\n\n### Only Section\n\ncontent"
    assert _strip_h3_section(guide, "Building Trigger Agents") == guide


def _make_session(user_id: str = "user-1") -> ChatSession:
    return ChatSession.new(user_id=user_id, dry_run=False)


@pytest.mark.asyncio
async def test_guide_includes_trigger_section_when_flag_enabled(mocker):
    mocker.patch(
        "backend.copilot.tools.get_agent_building_guide.is_feature_enabled",
        new=mocker.AsyncMock(return_value=True),
    )
    tool = GetAgentBuildingGuideTool()
    result = await tool._execute(user_id="user-1", session=_make_session())
    assert isinstance(result, AgentBuildingGuideResponse)
    assert result.type == ResponseType.AGENT_BUILDER_GUIDE
    assert "Building Trigger Agents" in result.content


@pytest.mark.asyncio
async def test_guide_strips_trigger_section_when_flag_disabled(mocker):
    mocker.patch(
        "backend.copilot.tools.get_agent_building_guide.is_feature_enabled",
        new=mocker.AsyncMock(return_value=False),
    )
    tool = GetAgentBuildingGuideTool()
    result = await tool._execute(user_id="user-1", session=_make_session())
    assert isinstance(result, AgentBuildingGuideResponse)
    assert result.type == ResponseType.AGENT_BUILDER_GUIDE
    assert "Building Trigger Agents" not in result.content
    # Pre-trigger content (e.g. block-ID examples) must still be present.
    assert "AgentExecutorBlock" in result.content


@pytest.mark.asyncio
async def test_guide_strips_trigger_section_when_no_user_id(mocker):
    """Anonymous CoPilot calls (no user_id) must not see the trigger
    section — there's no user context to evaluate the flag against, so
    default to off."""
    spy = mocker.patch(
        "backend.copilot.tools.get_agent_building_guide.is_feature_enabled",
        new=mocker.AsyncMock(return_value=True),
    )
    tool = GetAgentBuildingGuideTool()
    result = await tool._execute(user_id=None, session=_make_session())
    assert isinstance(result, AgentBuildingGuideResponse)
    assert "Building Trigger Agents" not in result.content
    spy.assert_not_called()


@pytest.mark.asyncio
async def test_guide_stubbed_when_already_in_system_prompt():
    """Building sessions carry the guide in the cached system prompt — the
    tool returns a pointer instead of duplicating ~9K tokens in context."""
    tool = GetAgentBuildingGuideTool()
    session = _make_session()
    session.guide_in_system_prompt = True

    result = await tool._execute(user_id="user-1", session=session)
    assert isinstance(result, AgentBuildingGuideResponse)

    assert result.type == ResponseType.AGENT_BUILDER_GUIDE
    assert "system prompt" in result.content
    assert len(result.content) < 500


@pytest.mark.asyncio
async def test_guide_returned_in_full_without_flag(mocker):
    mocker.patch(
        "backend.copilot.tools.get_agent_building_guide.is_feature_enabled",
        new=mocker.AsyncMock(return_value=True),
    )
    tool = GetAgentBuildingGuideTool()
    session = _make_session()

    result = await tool._execute(user_id="user-1", session=session)
    assert isinstance(result, AgentBuildingGuideResponse)

    assert result.type == ResponseType.AGENT_BUILDER_GUIDE
    assert len(result.content) > 10_000


@pytest.mark.asyncio
async def test_enter_building_mode_sets_request_flag():
    from backend.copilot.tools.enter_building_mode import EnterAgentBuildingModeTool

    tool = EnterAgentBuildingModeTool()
    session = _make_session()
    session.sdk_turn_active = True

    result = await tool._execute(user_id="user-1", session=session)
    assert isinstance(result, BuildingModeResponse)

    assert session.building_mode_requested is True
    assert "upgraded" in result.content


@pytest.mark.asyncio
async def test_enter_building_mode_noop_when_already_active():
    from backend.copilot.tools.enter_building_mode import EnterAgentBuildingModeTool

    tool = EnterAgentBuildingModeTool()
    session = _make_session()
    session.guide_in_system_prompt = True

    result = await tool._execute(user_id="user-1", session=session)
    assert isinstance(result, BuildingModeResponse)

    assert session.building_mode_requested is False
    assert "already active" in result.content


def test_enter_building_mode_available_on_baseline():
    """enter_agent_building_mode is reachable on the baseline path too — it
    branches per path (SDK restart / engine switch / inline guide on
    SDK-less deployments).  Both tools are deferred, so the model reaches
    them by id through run_capability rather than from the schema list."""
    from backend.copilot.tools import reachable_tool_names

    names = reachable_tool_names()
    assert "enter_agent_building_mode" in names
    assert "get_agent_building_guide" in names


@pytest.mark.asyncio
async def test_enter_building_mode_baseline_switch_message(mocker):
    """Baseline turn + SDK-capable deployment: tool registers the switch and
    instructs the model to end its turn."""
    from unittest.mock import MagicMock

    from backend.copilot.tools.enter_building_mode import EnterAgentBuildingModeTool

    mocker.patch(
        "backend.copilot.tools.enter_building_mode.chat_config",
        MagicMock(transport=MagicMock(supports_sdk=True)),
    )
    tool = EnterAgentBuildingModeTool()
    session = _make_session()

    result = await tool._execute(user_id="user-1", session=session)
    assert isinstance(result, BuildingModeResponse)

    assert session.building_mode_requested is False
    assert "switches to the agent-building engine" in result.content


@pytest.mark.asyncio
async def test_enter_building_mode_local_degrades_to_guide(mocker):
    """SDK-less deployment: tool serves the full guide inline."""
    from unittest.mock import MagicMock

    from backend.copilot.tools.enter_building_mode import EnterAgentBuildingModeTool

    mocker.patch(
        "backend.copilot.tools.enter_building_mode.chat_config",
        MagicMock(transport=MagicMock(supports_sdk=False)),
    )
    mocker.patch(
        "backend.copilot.tools.get_agent_building_guide.is_feature_enabled",
        new=mocker.AsyncMock(return_value=True),
    )
    tool = EnterAgentBuildingModeTool()
    session = _make_session()

    result = await tool._execute(user_id="user-1", session=session)
    assert isinstance(result, BuildingModeResponse)

    assert len(result.content) > 10_000


@pytest.mark.asyncio
async def test_enter_building_mode_sdk_turn_requests_restart():
    from backend.copilot.tools.enter_building_mode import EnterAgentBuildingModeTool

    tool = EnterAgentBuildingModeTool()
    session = _make_session()
    session.sdk_turn_active = True

    result = await tool._execute(user_id="user-1", session=session)
    assert isinstance(result, BuildingModeResponse)

    assert session.building_mode_requested is True
    assert "upgraded" in result.content


@pytest.mark.asyncio
async def test_enter_building_mode_baseline_registers_engine_switch(mocker):
    from unittest.mock import MagicMock

    from backend.copilot import engine_switch
    from backend.copilot.tools.enter_building_mode import EnterAgentBuildingModeTool

    mocker.patch(
        "backend.copilot.tools.enter_building_mode.chat_config",
        MagicMock(transport=MagicMock(supports_sdk=True)),
    )
    tool = EnterAgentBuildingModeTool()
    session = _make_session()
    session.organization_id = "org-9"
    session.team_id = "team-9"

    await tool._execute(user_id="user-1", session=session)

    switch = engine_switch.pop_switch(session.session_id)
    assert switch is not None and switch.user_id == "user-1"
    # Full tenancy tuple must be captured — a dropped org/team would break
    # continuations for org users and only surface as a dispatch refusal.
    assert switch.organization_id == "org-9"
    assert switch.team_id == "team-9"
    assert engine_switch.pop_switch(session.session_id) is None  # pop-once


@pytest.mark.asyncio
async def test_enter_building_mode_on_an_xai_chat_serves_the_guide(mocker):
    """An xAI chat stays on its own engine even where the deployment has the
    other one, so switching would only ask for the switch again each turn."""
    from unittest.mock import MagicMock

    from backend.copilot.tools.enter_building_mode import EnterAgentBuildingModeTool

    mocker.patch(
        "backend.copilot.tools.enter_building_mode.chat_config",
        MagicMock(transport=MagicMock(supports_sdk=True)),
    )
    mocker.patch(
        "backend.copilot.tools.get_agent_building_guide.is_feature_enabled",
        new=mocker.AsyncMock(return_value=True),
    )
    session = _make_session()
    session.metadata.llm_auth_provider = "xai"

    result = await EnterAgentBuildingModeTool()._execute(
        user_id="user-1", session=session
    )
    assert isinstance(result, BuildingModeResponse)

    assert len(result.content) > 10_000


def test_building_tools_open_once_an_xai_chat_has_the_guide(mocker):
    """No engine switch is coming, so nothing is left to wait for."""
    from unittest.mock import MagicMock

    from backend.copilot.tools.helpers import require_guide_read

    mocker.patch(
        "backend.copilot.tools.helpers.chat_config",
        MagicMock(transport=MagicMock(supports_sdk=True)),
    )
    session = _make_session()
    session.metadata.llm_auth_provider = "xai"
    session.announce_inflight_tool_call("enter_agent_building_mode")

    assert require_guide_read(session, "create_agent") is None
