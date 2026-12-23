"""Tests for ValidateAgentGraphTool."""

from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import pytest

from backend.copilot.tools.models import ErrorResponse, ValidationResultResponse
from backend.copilot.tools.validate_agent import ValidateAgentGraphTool

from ._test_data import make_session

_TEST_USER_ID = "test-user-validate-agent"
_VALIDATE = "backend.copilot.tools.validate_agent"


@pytest.fixture
def tool():
    return ValidateAgentGraphTool()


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
async def test_valid_agent_returns_success(tool, session):
    """Valid agent returns ValidationResultResponse with valid=True."""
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

    with _patched_validator((True, None)):
        result = await tool._execute(
            user_id=_TEST_USER_ID,
            session=session,
            agent_json=agent_json,
        )

    assert isinstance(result, ValidationResultResponse)
    assert result.valid is True
    assert result.error_count == 0
    assert result.errors == []


@pytest.mark.asyncio
async def test_invalid_agent_returns_errors(tool, session):
    """Invalid agent returns ValidationResultResponse with errors."""
    agent_json = {
        "nodes": [
            {
                "id": "node-1",
                "block_id": "nonexistent-block",
                "input_default": {},
                "metadata": {},
            }
        ],
        "links": [],
    }

    errors = [
        "Block 'nonexistent-block' not found in registry",
        "Missing required input field 'prompt'",
    ]

    with _patched_validator((False, "Validation failed"), errors):
        result = await tool._execute(
            user_id=_TEST_USER_ID,
            session=session,
            agent_json=agent_json,
        )

    assert isinstance(result, ValidationResultResponse)
    assert result.valid is False
    assert result.error_count == 2
    assert len(result.errors) == 2


@pytest.mark.asyncio
async def test_validation_exception_returns_error(tool, session):
    """Validator exception returns ErrorResponse."""
    agent_json = {
        "nodes": [{"id": "n1", "block_id": "b1", "input_default": {}, "metadata": {}}],
        "links": [],
    }

    with _patched_validator(RuntimeError("unexpected error")):
        result = await tool._execute(
            user_id=_TEST_USER_ID,
            session=session,
            agent_json=agent_json,
        )

    assert isinstance(result, ErrorResponse)
    assert result.error is not None
    assert "validation_exception" in result.error


@pytest.mark.parametrize("external_caller", [True, False])
@pytest.mark.asyncio
async def test_a_validator_failure_tells_an_external_caller_no_internals(
    tool, session, external_caller
):
    session.external_caller = external_caller
    agent_json = {
        "nodes": [{"id": "n1", "block_id": "b1", "input_default": {}, "metadata": {}}],
        "links": [],
    }
    with _patched_validator(
        AttributeError("'Node' object has no attribute 'secret_column'")
    ):
        result = await tool._execute(
            user_id=_TEST_USER_ID, session=session, agent_json=agent_json
        )

    assert isinstance(result, ErrorResponse)
    assert ("secret_column" in result.message) is not external_caller


@pytest.mark.asyncio
async def test_agent_json_as_json_string(tool, session):
    """agent_json passed as a raw JSON string is parsed and validated."""
    agent_json = (
        '{"nodes": [{"id": "node-1", "block_id": "block-1", '
        '"input_default": {}, "metadata": {"position": {"x": 0, "y": 0}}}], '
        '"links": []}'
    )

    with _patched_validator((True, None)):
        result = await tool._execute(
            user_id=_TEST_USER_ID,
            session=session,
            agent_json=agent_json,
        )

    assert isinstance(result, ValidationResultResponse)
    assert result.valid is True


@pytest.mark.asyncio
async def test_agent_json_unresolved_file_ref_string_returns_error(tool, session):
    """An unexpanded @@agptfile reference to an unreadable path returns a
    sanitized error (resolved server-side, path never echoed back)."""
    result = await tool._execute(
        user_id=_TEST_USER_ID,
        session=session,
        agent_json="@@agptfile:/home/user/agent.json",
    )
    assert isinstance(result, ErrorResponse)
    assert "agent.json" in result.message
    assert "/home/user" not in result.message


@pytest.mark.asyncio
async def test_a_capped_validation_reports_its_count_as_a_floor(tool, session):
    """Past the cap the run stopped, so the reported count is a lower bound and
    leaves out the summary line the cap appended."""
    errors = [f"Error {i}" for i in range(200)]
    errors.append("More than 200 errors found; the rest are not listed.")

    with _patched_validator((False, "Validation failed"), errors, truncated=True):
        result = await tool._execute(
            user_id=_TEST_USER_ID,
            session=session,
            agent_json={
                "nodes": [
                    {
                        "id": "node-1",
                        "block_id": "b1",
                        "input_default": {},
                        "metadata": {},
                    }
                ],
                "links": [],
            },
        )

    assert isinstance(result, ValidationResultResponse)
    assert result.error_count == 200
    assert len(result.errors) == 201
    assert "Found at least 200 validation error(s)" in result.message


@pytest.mark.asyncio
async def test_an_over_long_id_is_refused_with_the_shared_invalid_code(tool, session):
    """Every agent-graph tool names an unreadable graph the same way, whatever
    this tool passes for the missing case."""
    result = await tool._execute(
        user_id=_TEST_USER_ID,
        session=session,
        agent_json={"nodes": [{"id": "n" * 257}], "links": []},
    )

    assert isinstance(result, ErrorResponse)
    assert result.error == "invalid_agent_json"
    assert "at most 256 characters" in result.message


@contextmanager
def _patched_validator(
    verdict: tuple[bool, str | None] | Exception,
    errors: list[str] | None = None,
    truncated: bool = False,
):
    """The validator returns verdict with errors, or raises it.

    ``truncated`` makes the last of ``errors`` the cap's own summary line, as a
    capped run leaves it.
    """
    validator = MagicMock()
    if isinstance(verdict, Exception):
        validator.validate.side_effect = verdict
    else:
        validator.validate.return_value = verdict
        validator.errors = errors or []
        validator.truncated = truncated
        validator.listed_error_count = len(validator.errors) - int(truncated)
    with (
        patch(f"{_VALIDATE}.get_blocks_as_dicts", return_value=[]),
        patch(f"{_VALIDATE}.AgentValidator", return_value=validator),
    ):
        yield
