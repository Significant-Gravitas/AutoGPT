"""Runs whose start was lost, against a real Postgres: a claim nobody started is
claimed again and started once, never while it may still be starting."""

import asyncio
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from prisma.models import (
    AgentGraph,
    AgentGraphExecution,
    CollectionRowChange,
    CollectionRuleFire,
    LibraryAgent,
)

from backend.data.user import get_or_create_user
from backend.util.test import SpinTestServer

from . import db, rule_dispatch, rule_store, rule_sweep
from .model import OWNER, FieldSpec, FieldType, workflow_writer
from .rule_model import RuleSpec, RuleStart, RuleWorkflow
from .rules import RULE_TRIGGER

pytestmark = pytest.mark.asyncio(loop_scope="session")

SYNC = workflow_writer("graph-crm-sync")
# Years from any other test's claims, so only this file's fall in a sweep's window;
# changes other tests left waiting are claimed at DRAINED, outside it.
CLAIMED = datetime(2031, 3, 4, 9, 0, tzinfo=UTC)
LATER = CLAIMED + rule_sweep.LOST_AFTER + timedelta(minutes=5)
DRAINED = CLAIMED - timedelta(days=30)


@pytest.fixture
async def user_id(server: SpinTestServer) -> str:
    user = await get_or_create_user(
        {
            "sub": str(uuid.uuid4()),
            "email": f"sweep-{uuid.uuid4().hex[:8]}@example.com",
            "name": "Ines",
        }
    )
    await db.create_collection(
        user.id, "Deals", [FieldSpec(name="deal", type=FieldType.TEXT)], writer=OWNER
    )
    return user.id


async def test_a_claimed_run_whose_start_was_lost_starts_once(user_id: str):
    lost = await _lost_claim(user_id)

    first = await _swept(user_id, LATER)
    again = await _swept(user_id, LATER + timedelta(minutes=5))

    assert [s.inputs for s in first] == [{"deal": "Annual plan"}]
    assert first[0].fire_id != lost.fire_id
    assert again == []
    old = await CollectionRuleFire.prisma().find_unique(where={"id": lost.fire_id})
    assert old is not None and old.status == "failed"


async def test_a_claim_younger_than_a_start_can_take_is_left_alone(user_id: str):
    lost = await _lost_claim(user_id)

    assert await _swept(user_id, CLAIMED + rule_sweep.LOST_AFTER / 2) == []
    fire = await CollectionRuleFire.prisma().find_unique(where={"id": lost.fire_id})
    assert fire is not None and fire.status == "claimed"


async def test_a_run_that_started_but_lost_its_record_is_recorded_not_restarted(
    user_id: str,
):
    lost = await _lost_claim(user_id)
    run = await AgentGraphExecution.prisma().create(
        data={
            "agentGraphId": lost.graph_id,
            "agentGraphVersion": lost.graph_version,
            "userId": user_id,
            "triggerSource": RULE_TRIGGER,
            "triggerRef": lost.fire_id,
        }
    )

    assert await _swept(user_id, LATER) == []
    fire = await CollectionRuleFire.prisma().find_unique(where={"id": lost.fire_id})
    assert fire is not None and (fire.status, fire.runId) == ("started", run.id)


async def test_two_sweeps_at_once_start_a_lost_run_once(
    user_id: str, monkeypatch: pytest.MonkeyPatch
):
    lost = await _lost_claim(user_id)
    # Both sweeps have read the fire as claimed before either claims it again.
    both = asyncio.Barrier(2)
    real = rule_sweep._started_run

    async def meet_first(tx: Any, fire: CollectionRuleFire) -> str | None:
        found = await real(tx, fire)
        if fire.id == lost.fire_id:
            await asyncio.wait_for(both.wait(), timeout=10)
        return found

    monkeypatch.setattr(rule_sweep, "_started_run", meet_first)
    sweeps = [
        asyncio.create_task(rule_sweep.restart_lost_rule_starts(now=LATER))
        for _ in range(2)
    ]
    done = await asyncio.wait_for(asyncio.gather(*sweeps), timeout=30)

    assert len([s for found in done for s in found if s.user_id == user_id]) == 1


async def _lost_claim(user_id: str) -> RuleStart:
    """A rule's run claimed at CLAIMED whose start never happened, as when the
    scheduler dies between the claim and the start."""
    workflow = await _workflow(user_id)
    spec = RuleSpec.model_validate(
        {
            "name": "Welcome",
            "event": "row_added",
            "workflow": workflow.library_agent_id,
            "inputs": {"deal": "deal"},
        }
    )
    await rule_store.set_rule(user_id, "Deals", spec, workflow)
    while await CollectionRowChange.prisma().count(where={"ruleCheck": True}):
        await rule_dispatch.claim_rule_starts(now=DRAINED)
    await db.write_rows(user_id, "Deals", [{"deal": "Annual plan"}], writer=SYNC)
    (start,) = await rule_dispatch.claim_rule_starts(now=CLAIMED)
    return start


async def _swept(user_id: str, now: datetime) -> list[RuleStart]:
    """This user's runs a sweep at *now* starts again; other tests share the table."""
    found = await rule_sweep.restart_lost_rule_starts(now=now)
    return [s for s in found if s.user_id == user_id]


async def _workflow(user_id: str) -> RuleWorkflow:
    graph = await AgentGraph.prisma().create(
        data={"id": str(uuid.uuid4()), "version": 1, "userId": user_id, "name": "Hi"}
    )
    agent = await LibraryAgent.prisma().create(
        data={
            "userId": user_id,
            "agentGraphId": graph.id,
            "agentGraphVersion": 1,
            "isCreatedByUser": True,
        }
    )
    return RuleWorkflow(
        library_agent_id=agent.id,
        name="Send welcome pack",
        input_names=["deal"],
        required_inputs=[],
    )
