"""A tool call that hits an agent-graph limit sends Sentry one event: grouped by
limit, naming the user, and carrying no part of the user's graph."""

import json
from collections.abc import Iterator

import pytest
import sentry_sdk
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sentry_sdk.integrations.asyncio import AsyncioIntegration

from backend.copilot.tools._test_data import make_session
from backend.copilot.tools.agent_generator import validator as validator_module
from backend.copilot.tools.agent_generator.limits import log_limit_hit
from backend.copilot.tools.agent_generator.pipeline import MAX_AGENT_JSON_SIZE
from backend.copilot.tools.agent_generator.validator import AgentValidator
from backend.copilot.tools.agent_json_input import MAX_GRAPH_ID_LENGTH
from backend.copilot.tools.validate_agent import ValidateAgentGraphTool
from backend.util import metrics
from backend.util.logging_test_helpers import CapturingTransport

_USER = "user-4c1b"
# Neither may appear in anything sent to Sentry.
_MARK = "privategraph9t2"
_BLOCK = "00000000-0000-0000-0000-00000000beef"


def _nodes(count: int) -> list[dict]:
    return [
        {"id": f"{_MARK}-{n}", "block_id": _BLOCK, "input_default": {}, "metadata": {}}
        for n in range(count)
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "graph, limit, measured, cap",
    [
        pytest.param(
            {"name": _MARK * (MAX_AGENT_JSON_SIZE // len(_MARK)), "nodes": _nodes(1)},
            "agent_json_bytes",
            None,
            MAX_AGENT_JSON_SIZE,
            id="agent_json_bytes",
        ),
        pytest.param(
            {"nodes": [{"id": _MARK * 40}], "links": []},
            "agent_graph_id_length",
            len(_MARK) * 40,
            MAX_GRAPH_ID_LENGTH,
            id="id_length",
        ),
        pytest.param(
            {
                "nodes": _nodes(1),
                "links": [{"id": "l1", "sink_id": [], "sink_name": ""}],
            },
            "agent_graph_id_length",
            None,
            MAX_GRAPH_ID_LENGTH,
            id="endpoint-not-a-string",
        ),
        pytest.param(
            {"nodes": _nodes(AgentValidator.MAX_ERRORS + 1), "links": []},
            "validation_errors",
            AgentValidator.MAX_ERRORS,
            AgentValidator.MAX_ERRORS,
            id="validation_errors",
        ),
    ],
)
async def test_a_limit_hit_reaches_sentry_as_its_own_issue(
    sentry, graph, limit, measured, cap
):
    # An earlier log line in the turn leaves a node's id in a breadcrumb.
    validator_module.logger.warning(f"validating {_MARK}-0")

    await ValidateAgentGraphTool()._execute(
        user_id=_USER, session=make_session(_USER), agent_json=graph
    )

    [event] = [e for e in sentry.events if e.get("logentry")]
    assert event["logentry"]["message"] == f"Copilot agent-graph limit hit: {limit}"
    assert event["fingerprint"] == ["copilot-agent-graph-limit", limit]
    assert event["user"] == {"id": _USER}
    fields = event["extra"]["json_fields"]
    assert fields["agent_graph_limit"] == limit
    assert fields["cap"] == cap
    assert fields["user_id"] == _USER
    if measured is None:
        assert fields["measured"] is None or fields["measured"] > cap
    else:
        assert fields["measured"] == measured
    assert _MARK not in sentry.payload


def test_a_limit_hit_inside_a_request_sends_no_request_body(sentry):
    """Under an MCP call the request-scoped integration has already attached the
    request body, which is the graph, and a forked isolation scope inherits that
    processor. ``send_default_pii=False`` does not gate it."""
    app = FastAPI()

    @app.post("/mcp")
    async def _mcp(payload: dict) -> dict:
        log_limit_hit("agent_json_bytes", user_id=_USER, measured=2, cap=1)
        return {"ok": True}

    with TestClient(app) as client:
        client.post("/mcp", json={"nodes": [{"id": f"{_MARK}-0"}]})

    [event] = [e for e in sentry.events if e.get("logentry")]
    assert (
        event["logentry"]["message"]
        == "Copilot agent-graph limit hit: agent_json_bytes"
    )
    assert event["user"] == {"id": _USER}
    assert "data" not in event.get("request", {})
    assert _MARK not in json.dumps(event)


@pytest.fixture
def sentry(monkeypatch: pytest.MonkeyPatch) -> Iterator[CapturingTransport]:
    """What production's Sentry client, built from ``sentry_init()``'s options,
    would send while the test runs."""
    calls: list[dict] = []
    with monkeypatch.context() as during_init:
        during_init.setattr(metrics, "_sentry_init", lambda **kw: calls.append(kw))
        during_init.setattr(metrics, "_running_under_pytest", lambda: False)
        metrics.sentry_init()
    [options] = calls
    options["dsn"] = "https://key@o1.ingest.us.sentry.io/1"
    options["profile_session_sample_rate"] = 0.0
    options["integrations"] = [
        i for i in options["integrations"] if not isinstance(i, AsyncioIntegration)
    ]
    transport = CapturingTransport()
    client = sentry_sdk.Client(**options, transport=transport)
    monkeypatch.setattr(sentry_sdk.get_global_scope(), "client", client)
    yield transport
    client.close()
