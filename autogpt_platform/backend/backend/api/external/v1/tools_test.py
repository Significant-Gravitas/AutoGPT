"""The v1 tool routes run a chat tool for an API key, in a session nobody watches."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.api.external.v1 import tools as v1_tools
from backend.copilot.gate import gate_active
from backend.copilot.model import ChatSession
from backend.copilot.tools.models import ExecutionStartedResponse

_RUN = {"username_agent_slug": "someone/weekly-report", "use_defaults": True}
_SCHEDULE = {**_RUN, "schedule_name": "Weekly", "cron": "0 9 * * 1"}


@pytest.mark.parametrize("body", [_RUN, _SCHEDULE], ids=["run", "schedule"])
@pytest.mark.usefixtures("v1_counter")
async def test_a_workflow_run_over_the_api_does_not_wait_for_an_approval(
    mocker, v1_client, v1_generated_keys, body
):
    """An approval card needs somebody in the chat to answer it, and a key's call
    has neither: the key's own permission is the authorization, as over MCP."""
    mocker.patch("backend.copilot.gate.get_flag_variant", return_value=True)
    # The gate's first lookup. Unstubbed, a call that got this far would retry the
    # database for minutes before the test failed.
    mocker.patch(
        "backend.copilot.gate.review_store.find_review",
        side_effect=AssertionError("the gate was asked"),
    )
    mocker.patch(
        "backend.copilot.tools.base.credit_db",
        return_value=MagicMock(has_live_resource_access=AsyncMock(return_value=True)),
    )
    started = ExecutionStartedResponse(
        message="Started",
        execution_id="run-1",
        graph_id="graph-1",
        graph_name="Weekly report",
    )
    run = mocker.patch.object(
        v1_tools.run_agent_tool, "_execute", AsyncMock(return_value=started)
    )
    # The control: a chat somebody watches is gated, so only what kind of session
    # the route opens keeps the gate off the call.
    assert await gate_active("user-1", ChatSession.new("user-1", dry_run=False))

    response = await v1_client.post(
        "/v1/tools/run-agent",
        headers={"X-API-Key": v1_generated_keys[0].key},
        json=body,
    )

    assert response.status_code == 200, response.text
    assert response.json() == started.model_dump(mode="json", exclude_none=True)
    run.assert_awaited_once()
    assert {name: run.await_args.kwargs[name] for name in body} == body
