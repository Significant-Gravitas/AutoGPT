"""A webhook delivery starts a run only where its owner may start background
work (`backend.api.org_rollout.background_start_refusal`), as a signed-in
request there would be let in. A refused delivery starts nothing and leaves
the webhook's node or preset as it is; a delivery can't wait for a later tick,
so it is dropped, as one in a scope the owner has left is."""

import logging
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from prometheus_client import REGISTRY

from backend.api.features.integrations.router import (
    _execute_webhook_node_trigger,
    _execute_webhook_preset_trigger,
)

_PATH = "backend.api.features.integrations.router"


def _webhook() -> MagicMock:
    webhook = MagicMock(id="wh-1", user_id="user-1")
    webhook.organization_id = None
    webhook.team_id = None
    return webhook


@asynccontextmanager
async def _still_attached(*_args):
    yield True


@pytest.mark.parametrize("allowed", [True, False])
async def test_a_node_trigger_starts_a_run_only_where_its_owner_may_start_one(
    allowed: bool,
):
    node = MagicMock(id="node-1", graph_id="graph-1", graph_version=1)
    node.is_triggered_by_event_type.return_value = True
    graph_row = SimpleNamespace(
        userId="user-1", organizationId="org-1", teamId="team-1"
    )
    graphs = MagicMock()
    graphs.prisma.return_value.find_unique = AsyncMock(return_value=graph_row)

    with (
        patch(f"{_PATH}.PrismaAgentGraph", graphs),
        patch(f"{_PATH}.has_live_resource_access", AsyncMock(return_value=True)),
        patch(
            f"{_PATH}.background_start_refusal",
            AsyncMock(return_value=None if allowed else "off"),
        ) as gate,
        patch(f"{_PATH}._live_node_webhook_trigger", _still_attached),
        patch(f"{_PATH}.add_graph_execution", AsyncMock()) as start,
        patch(f"{_PATH}.product_analytics"),
    ):
        await _execute_webhook_node_trigger(node, _webhook(), "wh-1", "push", {})

    gate.assert_awaited_once_with("user-1", "org-1", "team-1")
    assert start.await_count == (1 if allowed else 0)


async def test_a_preset_trigger_starts_no_run_where_its_owner_may_not_start_one():
    trigger_node = MagicMock(id="abc123-0")
    trigger_node.block.is_triggered_by_event_type.return_value = True
    graph = MagicMock(webhook_input_node=trigger_node)
    preset = MagicMock(
        id="preset-1",
        is_active=True,
        graph_id="graph-1",
        graph_version=1,
        user_id="user-1",
        organization_id="org-1",
        team_id=None,
        inputs={"_node_input_mask_abc123": {"events": {"push": True}}},
        credentials={},
        expert_id=None,
    )

    @asynccontextmanager
    async def attached(live_preset, _webhook):
        yield live_preset

    with (
        patch(f"{_PATH}.get_graph", AsyncMock(return_value=graph)),
        patch(f"{_PATH}.has_live_resource_access", AsyncMock(return_value=True)),
        patch(
            f"{_PATH}.background_start_refusal", AsyncMock(return_value="off")
        ) as gate,
        patch(f"{_PATH}._live_preset_webhook_trigger", attached),
        patch(f"{_PATH}.add_graph_execution", AsyncMock()) as start,
        patch(f"{_PATH}.update_preset", AsyncMock()) as deactivate,
        patch(f"{_PATH}.set_preset_webhook", AsyncMock()) as detach,
    ):
        await _execute_webhook_preset_trigger(preset, _webhook(), "wh-1", "push", {})

    gate.assert_awaited_once_with("user-1", "org-1", None)
    start.assert_not_awaited()
    deactivate.assert_not_awaited()
    detach.assert_not_awaited()


def _refused(reason: str) -> float:
    return (
        REGISTRY.get_sample_value(
            "autogpt_background_starts_refused_total",
            {"start": "webhook", "reason": reason},
        )
        or 0.0
    )


def _preset() -> MagicMock:
    trigger_node = MagicMock(id="abc123-0")
    trigger_node.block.is_triggered_by_event_type.return_value = True
    return MagicMock(
        id="preset-1",
        is_active=True,
        graph_id="graph-1",
        graph_version=1,
        user_id="user-1",
        organization_id="org-1",
        team_id="team-1",
        inputs={"_node_input_mask_abc123": {"events": {"push": True}}},
        credentials={},
        expert_id=None,
        webhook_input_node=trigger_node,
    )


async def _deliver_to(path: str) -> None:
    """A delivery to a node trigger or a preset trigger in org-1."""
    if path == "node":
        node = MagicMock(id="node-1", graph_id="graph-1", graph_version=1)
        node.is_triggered_by_event_type.return_value = True
        await _execute_webhook_node_trigger(node, _webhook(), "wh-1", "push", {})
        return
    preset = _preset()
    await _execute_webhook_preset_trigger(preset, _webhook(), "wh-1", "push", {})


@pytest.mark.parametrize("path", ["node", "preset"])
@pytest.mark.parametrize("reason", ["off", "flag_unanswered", "flag_unconfigured"])
async def test_a_dropped_delivery_is_logged_at_warning_and_counted_with_why(
    path: str,
    reason: str,
    caplog: pytest.LogCaptureFixture,
):
    """A delivery can't wait for a later tick, so a refused one is lost: it
    is logged at warning and counted with the reason the gate's own read
    gave, on a node trigger's path and a preset trigger's."""
    graphs = MagicMock()
    graphs.prisma.return_value.find_unique = AsyncMock(
        return_value=SimpleNamespace(
            userId="user-1", organizationId="org-1", teamId="team-1"
        )
    )
    preset = _preset()

    @asynccontextmanager
    async def attached(live_preset, _webhook):
        yield live_preset

    before = _refused(reason)

    with (
        caplog.at_level(logging.INFO),
        patch(f"{_PATH}.PrismaAgentGraph", graphs),
        patch(
            f"{_PATH}.get_graph",
            AsyncMock(
                return_value=MagicMock(webhook_input_node=preset.webhook_input_node)
            ),
        ),
        patch(f"{_PATH}.has_live_resource_access", AsyncMock(return_value=True)),
        patch(f"{_PATH}.background_start_refusal", AsyncMock(return_value=reason)),
        patch(f"{_PATH}._live_node_webhook_trigger", _still_attached),
        patch(f"{_PATH}._live_preset_webhook_trigger", attached),
        patch(f"{_PATH}.add_graph_execution", AsyncMock()) as start,
    ):
        await _deliver_to(path)

    dropped = [
        record
        for record in caplog.records
        if "Dropped a delivery of webhook" in record.getMessage()
    ]
    start.assert_not_awaited()
    assert [(r.levelno, reason in r.getMessage()) for r in dropped] == [
        (logging.WARNING, True)
    ]
    assert _refused(reason) == before + 1
