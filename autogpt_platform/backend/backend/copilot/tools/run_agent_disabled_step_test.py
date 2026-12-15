"""run_agent tells the user which step is switched off and what replaces it.

``add_graph_execution`` raises ``BlockDisabledError`` for a saved workflow
with a switched-off block (the Ayrshare "Post To X" block, SECRT-2143). The
user must read that message, not "An error occurred while executing
run_agent", on a direct run and on a preset run alike.
"""

import logging
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.blocks.ayrshare.post_to_x import PostToXBlock
from backend.util.exceptions import BlockDisabledError

from ._test_data import make_session
from .models import ErrorResponse
from .run_agent import RunAgentTool

_X_BLOCK = PostToXBlock()


@pytest.fixture
def switched_off_run(mocker):
    """Every step up to the enqueue passes; the enqueue finds the X block."""
    graph = MagicMock(id="graph-1", version=1, has_external_trigger=False)
    graph.name = "Post the news"
    library_agent = MagicMock(graph_id="graph-1", graph_version=1, id="lib-1")
    library_agent.name = "Post the news"
    preset = MagicMock(id="preset-1", inputs={}, credentials={})

    module = "backend.copilot.tools.run_agent"
    mocker.patch(
        f"{module}._agent_graph", AsyncMock(return_value=(graph, library_agent))
    )
    mocker.patch(f"{module}._preset_graph", AsyncMock(return_value=(preset, graph)))
    mocker.patch(f"{module}.require_installed_workflow", AsyncMock(return_value=None))
    mocker.patch(f"{module}._provider_refusal", return_value=None)
    mocker.patch.object(
        RunAgentTool, "_check_prerequisites", AsyncMock(return_value=({}, None))
    )
    mocker.patch(
        f"{module}.get_or_create_library_agent",
        AsyncMock(return_value=library_agent),
    )
    mocker.patch(f"{module}.pauses_irreversible_actions", AsyncMock(return_value=False))
    return mocker.patch(
        f"{module}.execution_utils.add_graph_execution",
        AsyncMock(
            side_effect=BlockDisabledError(
                _X_BLOCK.disabled_message(), block_id=_X_BLOCK.id
            )
        ),
    )


@pytest.mark.parametrize("external_caller", [True, False])
@pytest.mark.parametrize(
    "call",
    [{"username_agent_slug": "someone/post-the-news"}, {"preset_id": "preset-1"}],
    ids=["direct", "preset"],
)
@pytest.mark.asyncio(loop_scope="session")
async def test_a_run_with_a_switched_off_step_names_its_replacement(
    switched_off_run, caplog, call, external_caller
):
    session = make_session(user_id="user-1")
    session.external_caller = external_caller
    session.organization_id, session.team_id = "org-1", "team-1"

    with caplog.at_level(logging.INFO, logger="backend.copilot.tools.run_agent"):
        response = await RunAgentTool()._execute(
            user_id="user-1", session=session, **call
        )

    switched_off_run.assert_awaited_once()
    assert isinstance(response, ErrorResponse)
    assert response.message == _X_BLOCK.disabled_message()
    assert '"Twitter Post Tweet"' in response.message
    assert response.error == "step_disabled"
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
