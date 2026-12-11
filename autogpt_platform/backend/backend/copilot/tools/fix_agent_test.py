"""Tests for FixAgentGraphTool."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.copilot.tools.agent_generator.pipeline import (
    MAX_AGENT_JSON_SIZE,
    fix_validate_and_save,
)
from backend.copilot.tools.agent_generator.validation import AgentFixer
from backend.copilot.tools.fix_agent import FixAgentGraphTool
from backend.copilot.tools.models import ErrorResponse, FixResultResponse

from ._test_data import make_session

_TEST_USER_ID = "test-user-fix-agent"


@pytest.fixture
def tool():
    return FixAgentGraphTool()


@pytest.fixture
def session():
    return make_session(_TEST_USER_ID)


@pytest.mark.asyncio
async def test_missing_agent_json_returns_error(tool, session):
    """Missing agent_json returns ErrorResponse."""
    result = await tool._execute(user_id=_TEST_USER_ID, session=session)
    assert isinstance(result, ErrorResponse)
    assert result.error is not None
    assert "agent_json" in result.error.lower()


@pytest.mark.asyncio
async def test_empty_nodes_returns_error(tool, session):
    """Agent JSON with no nodes returns ErrorResponse."""
    result = await tool._execute(
        user_id=_TEST_USER_ID,
        session=session,
        agent_json={"nodes": [], "links": []},
    )
    assert isinstance(result, ErrorResponse)
    assert "no nodes" in result.message.lower()


@pytest.mark.asyncio
async def test_fix_and_validate_success(tool, session):
    """Fixer applies fixes and validator passes -> valid_after_fix=True."""
    agent_json = {
        "nodes": [
            {
                "id": "node-1",
                "block_id": "block-1",
                "input_default": {},
                "metadata": {"position": {"x": 0, "y": 0}},
            }
        ],
        "links": [],
    }

    fixed_agent = dict(agent_json)  # Fixer returns the full agent dict

    mock_fixer = MagicMock()
    mock_fixer.apply_all_fixes = MagicMock(return_value=fixed_agent)
    mock_fixer.get_fixes_applied.return_value = ["Fixed node UUID format"]
    mock_fixer.fixes_count = 1

    mock_validator = MagicMock()
    mock_validator.validate.return_value = (True, None)
    mock_validator.errors = []

    with (
        patch(
            "backend.copilot.tools.fix_agent.get_blocks_as_dicts",
            return_value=[],
        ),
        patch(
            "backend.copilot.tools.fix_agent.AgentFixer",
            return_value=mock_fixer,
        ),
        patch(
            "backend.copilot.tools.fix_agent.AgentValidator",
            return_value=mock_validator,
        ),
    ):
        result = await tool._execute(
            user_id=_TEST_USER_ID,
            session=session,
            agent_json=agent_json,
        )

    assert isinstance(result, FixResultResponse)
    assert result.valid_after_fix is True
    assert result.fix_count == 1
    assert result.fixes_applied == ["Fixed node UUID format"]
    assert result.remaining_errors == []


@pytest.mark.asyncio
async def test_fix_with_remaining_errors(tool, session):
    """Fixer applies some fixes but validation still fails."""
    agent_json = {
        "nodes": [
            {
                "id": "node-1",
                "block_id": "block-1",
                "input_default": {},
                "metadata": {},
            }
        ],
        "links": [
            {
                "id": "link-1",
                "source_id": "node-1",
                "source_name": "output",
                "sink_id": "node-2",
                "sink_name": "input",
            }
        ],
    }

    fixed_agent = dict(agent_json)

    mock_fixer = MagicMock()
    mock_fixer.apply_all_fixes = MagicMock(return_value=fixed_agent)
    mock_fixer.get_fixes_applied.return_value = ["Fixed UUID"]
    mock_fixer.fixes_count = 1

    mock_validator = MagicMock()
    mock_validator.validate.return_value = (
        False,
        "Link references non-existent node 'node-2'",
    )
    mock_validator.errors = ["Link references non-existent node 'node-2'"]

    with (
        patch(
            "backend.copilot.tools.fix_agent.get_blocks_as_dicts",
            return_value=[],
        ),
        patch(
            "backend.copilot.tools.fix_agent.AgentFixer",
            return_value=mock_fixer,
        ),
        patch(
            "backend.copilot.tools.fix_agent.AgentValidator",
            return_value=mock_validator,
        ),
    ):
        result = await tool._execute(
            user_id=_TEST_USER_ID,
            session=session,
            agent_json=agent_json,
        )

    assert isinstance(result, FixResultResponse)
    assert result.valid_after_fix is False
    assert result.fix_count == 1
    assert len(result.remaining_errors) == 1


@pytest.mark.asyncio
async def test_fixer_exception_returns_error(tool, session):
    """Fixer exception returns ErrorResponse."""
    agent_json = {
        "nodes": [{"id": "n1", "block_id": "b1", "input_default": {}, "metadata": {}}],
        "links": [],
    }

    mock_fixer = MagicMock()
    mock_fixer.apply_all_fixes = MagicMock(side_effect=RuntimeError("fixer crashed"))

    with (
        patch(
            "backend.copilot.tools.fix_agent.get_blocks_as_dicts",
            return_value=[],
        ),
        patch(
            "backend.copilot.tools.fix_agent.AgentFixer",
            return_value=mock_fixer,
        ),
    ):
        result = await tool._execute(
            user_id=_TEST_USER_ID,
            session=session,
            agent_json=agent_json,
        )

    assert isinstance(result, ErrorResponse)
    assert result.error is not None
    assert "fix_exception" in result.error


@pytest.mark.parametrize("external_caller", [True, False])
@pytest.mark.asyncio
async def test_a_fixer_failure_tells_an_external_caller_no_internals(
    tool, session, external_caller
):
    session.external_caller = external_caller
    agent_json = {
        "nodes": [{"id": "n1", "block_id": "b1", "input_default": {}, "metadata": {}}],
        "links": [],
    }
    mock_fixer = MagicMock()
    mock_fixer.apply_all_fixes = MagicMock(
        side_effect=KeyError("internal_registry_slot")
    )

    with (
        patch("backend.copilot.tools.fix_agent.get_blocks_as_dicts", return_value=[]),
        patch("backend.copilot.tools.fix_agent.AgentFixer", return_value=mock_fixer),
    ):
        result = await tool._execute(
            user_id=_TEST_USER_ID, session=session, agent_json=agent_json
        )

    assert isinstance(result, ErrorResponse)
    assert ("internal_registry_slot" in result.message) is not external_caller


def _agent(nodes_extra: dict | None = None) -> dict:
    node = {
        "id": "node-1",
        "block_id": "block-1",
        "input_default": {},
        "metadata": {"position": {"x": 0, "y": 0}},
    }
    if nodes_extra:
        node.update(nodes_extra)
    return {"nodes": [node], "links": []}


def _fix_patches(fixed_agent: dict, fixes: list[str]):
    mock_fixer = MagicMock()
    mock_fixer.apply_all_fixes = MagicMock(return_value=fixed_agent)
    mock_fixer.get_fixes_applied.return_value = fixes
    mock_fixer.fixes_count = len(fixes)

    mock_validator = MagicMock()
    mock_validator.validate.return_value = (True, None)
    mock_validator.errors = []

    return (
        patch(
            "backend.copilot.tools.fix_agent.get_blocks_as_dicts",
            return_value=[],
        ),
        patch("backend.copilot.tools.fix_agent.AgentFixer", return_value=mock_fixer),
        patch(
            "backend.copilot.tools.fix_agent.AgentValidator",
            return_value=mock_validator,
        ),
    )


@pytest.mark.asyncio
async def test_write_to_returns_file_ref_and_diff(tool, session):
    """write_to persists the fixed JSON and returns a ref + diff instead of
    the full JSON."""
    agent_json = _agent()
    fixed_agent = _agent({"id": "node-1-fixed"})

    mock_record = MagicMock()
    mock_record.path = "/agent.json"
    mock_manager = MagicMock()
    mock_manager.write_file = AsyncMock(return_value=mock_record)

    p1, p2, p3 = _fix_patches(fixed_agent, ["Fixed node UUID format"])
    with (
        p1,
        p2,
        p3,
        patch(
            "backend.copilot.tools.agent_json_input.get_workspace_manager",
            new=AsyncMock(return_value=mock_manager),
        ),
    ):
        result = await tool._execute(
            user_id=_TEST_USER_ID,
            session=session,
            agent_json=agent_json,
            write_to="agent.json",
        )

    assert isinstance(result, FixResultResponse)
    assert result.fixed_agent_ref == "@@agptfile:workspace:///agent.json"
    assert result.fixed_agent_json is None
    assert result.fix_diff is not None
    assert "node-1-fixed" in result.fix_diff
    assert "@@agptfile:workspace:///agent.json" in result.message

    written = mock_manager.write_file.call_args.kwargs
    assert written["filename"] == "agent.json"
    assert written["overwrite"] is True
    assert b'\n  "nodes"' in written["content"]  # pretty-printed


@pytest.mark.asyncio
async def test_write_to_with_directory_falls_back_inline(tool, session):
    """write_to containing a path separator is rejected; JSON stays inline."""
    agent_json = _agent()

    p1, p2, p3 = _fix_patches(dict(agent_json), [])
    with p1, p2, p3:
        result = await tool._execute(
            user_id=_TEST_USER_ID,
            session=session,
            agent_json=agent_json,
            write_to="subdir/agent.json",
        )

    assert isinstance(result, FixResultResponse)
    assert result.fixed_agent_ref is None
    assert result.fixed_agent_json is not None
    assert "plain filename" in result.message


@pytest.mark.asyncio
async def test_write_to_failure_falls_back_inline(tool, session):
    """A workspace write failure degrades to inline JSON with a note."""
    agent_json = _agent()

    p1, p2, p3 = _fix_patches(dict(agent_json), ["fix"])
    with (
        p1,
        p2,
        p3,
        patch(
            "backend.copilot.tools.agent_json_input.get_workspace_manager",
            new=AsyncMock(side_effect=RuntimeError("workspace down")),
        ),
    ):
        result = await tool._execute(
            user_id=_TEST_USER_ID,
            session=session,
            agent_json=agent_json,
            write_to="agent.json",
        )

    assert isinstance(result, FixResultResponse)
    assert result.fixed_agent_ref is None
    assert result.fixed_agent_json is not None
    assert "could not write" in result.message


@pytest.mark.asyncio
async def test_an_oversized_workflow_is_refused_before_the_fixer_runs(tool, session):
    """The same bound as the save path: the fixer's cost grows with the
    workflow, and it runs on the event loop."""
    node = {
        "id": "n1",
        "block_id": "b1",
        "input_default": {"text": "x" * MAX_AGENT_JSON_SIZE},
        "metadata": {},
    }

    with patch("backend.copilot.tools.fix_agent.AgentFixer") as fixer:
        result = await tool._execute(
            user_id=_TEST_USER_ID,
            session=session,
            agent_json={"nodes": [node], "links": []},
        )

    assert isinstance(result, ErrorResponse)
    assert result.error == "agent_json_too_large"
    assert "This workflow is too large" in result.message
    fixer.assert_not_called()


@pytest.mark.asyncio
async def test_the_save_path_refuses_an_oversized_workflow_before_the_fixer_runs():
    """create_agent and edit_agent save through fix_validate_and_save, which
    checks the same bound before its fixer runs, and saves nothing."""
    node = {
        "id": "n1",
        "block_id": "b1",
        "input_default": {"text": "x" * MAX_AGENT_JSON_SIZE},
        "metadata": {},
    }
    pipeline = "backend.copilot.tools.agent_generator.pipeline"
    save = AsyncMock()

    with (
        patch(f"{pipeline}.AgentFixer") as fixer,
        patch(f"{pipeline}.save_agent_to_library", save),
    ):
        result = await fix_validate_and_save(
            {"nodes": [node], "links": []},
            user_id=_TEST_USER_ID,
            session_id="session-1",
        )

    assert isinstance(result, ErrorResponse)
    assert result.error == "agent_json_too_large"
    assert "This workflow is too large" in result.message
    assert result.session_id == "session-1"
    fixer.assert_not_called()
    save.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_fix_count_past_the_log_cap_is_every_fix_not_the_listed_ones(
    tool, session
):
    """The fixer lists at most MAX_FIXES_LOGGED fixes and appends one summary
    line, so a run past the cap would otherwise report 201 of 10,001."""
    agent_json = {
        "nodes": [{"id": "node-1", "block_id": "block-1", "input_default": {}}],
        "links": [],
    }
    listed = [f"Fixed thing {i}" for i in range(AgentFixer.MAX_FIXES_LOGGED)]
    listed.append("... and 9801 more fix(es) not listed.")

    mock_fixer = MagicMock()
    mock_fixer.apply_all_fixes = MagicMock(return_value=dict(agent_json))
    mock_fixer.get_fixes_applied.return_value = listed
    mock_fixer.fixes_count = 10_001

    mock_validator = MagicMock()
    mock_validator.validate.return_value = (True, None)
    mock_validator.errors = []

    with (
        patch(
            "backend.copilot.tools.fix_agent.get_blocks_as_dicts",
            return_value=[],
        ),
        patch(
            "backend.copilot.tools.fix_agent.AgentFixer",
            return_value=mock_fixer,
        ),
        patch(
            "backend.copilot.tools.fix_agent.AgentValidator",
            return_value=mock_validator,
        ),
    ):
        result = await tool._execute(
            user_id=_TEST_USER_ID,
            session=session,
            agent_json=agent_json,
        )

    assert isinstance(result, FixResultResponse)
    assert result.fix_count == 10_001
    assert "Applied 10001 fix(es)" in result.message
    assert len(result.fixes_applied) == AgentFixer.MAX_FIXES_LOGGED + 1
