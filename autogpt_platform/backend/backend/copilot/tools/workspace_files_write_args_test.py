"""``write_workspace_file`` called without a ``filename`` names the real cause."""

from typing import Any

import pytest

from backend.copilot.tools._test_data import make_session
from backend.copilot.tools.models import ErrorResponse
from backend.copilot.tools.workspace_files import WriteWorkspaceFileTool


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "arguments",
    [
        {"content": "hello"},
        {"content": ""},
        {"content_base64": "aGVsbG8="},
        {"source_path": "/home/user/file.md"},
    ],
    ids=["content", "empty content", "content_base64", "source_path"],
)
async def test_content_without_a_filename_asks_for_the_filename(
    arguments: dict[str, Any],
):
    resp = await WriteWorkspaceFileTool()._execute(
        user_id="user-1", session=make_session("user-1"), **arguments
    )

    assert isinstance(resp, ErrorResponse)
    assert resp.message == "Please provide a filename"


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"content": None},
        {"content_base64": None},
        {"source_path": None},
    ],
    ids=["no arguments", "content", "content_base64", "source_path"],
)
async def test_no_filename_and_no_content_reports_a_truncated_call(
    arguments: dict[str, Any],
):
    resp = await WriteWorkspaceFileTool()._execute(
        user_id="user-1", session=make_session("user-1"), **arguments
    )

    assert isinstance(resp, ErrorResponse)
    assert "Tool call appears truncated (no arguments received)" in resp.message
