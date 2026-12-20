"""Runs whose start was lost, against a real Postgres: a claim nobody started is
claimed again and started once, never while it may still be starting."""

import asyncio
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock

import pytest
from prisma.models import (
    AgentGraph,
    AgentGraphExecution,
    CollectionRowChange,
    CollectionRule,
    CollectionRuleFire,
    Expert,
    ExpertWorkflow,
    LibraryAgent,
)

from backend.data.user import get_or_create_user
from backend.util.feature_flag import Flag
from backend.util.test import SpinTestServer, join_org

from . import db, history, rule_dispatch, rule_store, rule_sweep
from .model import OWNER, FieldSpec, FieldType, workflow_writer
from .rule_model import RuleSpec, RuleStart, RuleWorkflow
from .rules import RULE_TRIGGER

# The organization every collection and page here is made in.
ORG = "org-pages-test"

pytestmark = pytest.mark.asyncio(loop_scope="session")

SYNC = workflow_writer("graph-crm-sync")
# Years from any other test's claims, so only this file's fall in a sweep's window;
# changes other tests left waiting are claimed at DRAINED, outside it.
CLAIMED = datetime(2031, 3, 4, 9, 0, tzinfo=UTC)
LATER = CLAIMED + rule_sweep.LOST_AFTER + timedelta(minutes=5)
DRAINED = CLAIMED - timedelta(days=30)


@pytest.fixture(autouse=True)
def collections_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """The owners here have Collections; a rule starts nothing for one who doesn't."""
    monkeypatch.setattr(
        rule_dispatch, "evaluate_feature_flag", AsyncMock(return_value=(True, True))
    )


@pytest.fixture
async def user_id(server: SpinTestServer) -> str:
    user = await get_or_create_user(
        {
            "sub": str(uuid.uuid4()),
            "email": f"sweep-{uuid.uuid4().hex[:8]}@example.com",
            "name": "Ines",
        }
    )
    await join_org(user.id, ORG)
    await db.create_collection(
        user.id,
        "Deals",
        [FieldSpec(name="deal", type=FieldType.TEXT)],
        writer=OWNER,
        organization_id=ORG,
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
    user_id: str, monkeypatch: pytest.MonkeyPatch
):
    lost = await _lost_claim(user_id)
    run = await _its_run(user_id, lost)
    real = history.rule_ran
    tries: list[str] = []

    async def fails_once(*args: Any, **kwargs: Any) -> None:
        tries.append(run)
        if len(tries) == 1:
            raise ConnectionError("lost")
        await real(*args, **kwargs)

    # The record and its history commit together: a failed history write leaves it.
    monkeypatch.setattr(history, "rule_ran", fails_once)
    assert await _swept(user_id, LATER) == []
    fire = await CollectionRuleFire.prisma().find_unique(where={"id": lost.fire_id})
    assert fire is not None and fire.status == "claimed"
    assert await _swept(user_id, LATER + timedelta(minutes=5)) == []

    fire = await CollectionRuleFire.prisma().find_unique(where={"id": lost.fire_id})
    assert fire is not None and (fire.status, fire.runId) == ("started", run)
    assert (
        await CollectionRowChange.prisma().count(
            where={"userId": user_id, "kind": "rule_ran"}
        )
        == 1
    )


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
    try:
        await asyncio.wait_for(asyncio.wait(sweeps), timeout=30)
        done = [sweep.result() for sweep in sweeps]
    finally:
        # A failed run leaves no sweep behind to change the next test's rows.
        for sweep in sweeps:
            sweep.cancel()
        await asyncio.gather(*sweeps, return_exceptions=True)

    assert len([s for found in done for s in found if s.user_id == user_id]) == 1


async def test_one_unreadable_row_does_not_lose_the_other_restarts(
    user_id: str, monkeypatch: pytest.MonkeyPatch
):
    await _lost_claims(user_id, ["Annual plan", "Renewal"])
    real = rule_dispatch._inputs

    async def unreadable(rule: Any, row: Any) -> dict[str, Any]:
        if row.data.get("deal") == "Annual plan":
            raise ConnectionError("lost")
        return await real(rule, row)

    monkeypatch.setattr(rule_dispatch, "_inputs", unreadable)
    restarted = await _swept(user_id, LATER)

    assert [s.inputs for s in restarted] == [{"deal": "Renewal"}]
    retries = await CollectionRuleFire.prisma().find_many(
        where={"userId": user_id, "changeId": {"startswith": rule_sweep.RETRY_PREFIX}}
    )
    assert sorted((f.status, f.error or "") for f in retries) == [
        ("claimed", ""),
        ("failed", rule_dispatch.UNREADABLE_ROW),
    ]


async def test_one_failed_retake_keeps_the_others(
    user_id: str, monkeypatch: pytest.MonkeyPatch
):
    lost = await _lost_claims(user_id, ["Annual plan", "Renewal"])
    failing = next(s for s in lost if s.inputs == {"deal": "Annual plan"})
    real = rule_sweep._retake

    async def fails_for_one(fire_id: str, now: datetime, owner_on: bool) -> Any:
        if fire_id == failing.fire_id:
            raise ConnectionError("lost")
        return await real(fire_id, now, owner_on)

    monkeypatch.setattr(rule_sweep, "_retake", fails_for_one)

    assert [s.inputs for s in await _swept(user_id, LATER)] == [{"deal": "Renewal"}]


@pytest.mark.parametrize(
    "read, left",
    [
        ((False, True), ("failed", rule_sweep.OWNER_OFF)),
        # No answer is no "off": the fire stays claimed for the next sweep.
        ((False, False), ("claimed", None)),
    ],
    ids=["off", "unanswered"],
)
async def test_a_lost_run_is_not_started_again_once_its_owner_has_collections_off(
    user_id: str,
    monkeypatch: pytest.MonkeyPatch,
    read: tuple[bool, bool],
    left: tuple[str, str | None],
):
    lost = await _lost_claim(user_id)

    async def collections_for(flag: Flag, owner: str) -> tuple[bool, bool]:
        return read if owner == user_id else (True, True)

    monkeypatch.setattr(
        rule_dispatch, "evaluate_feature_flag", AsyncMock(side_effect=collections_for)
    )

    assert await _swept(user_id, LATER) == []
    fire = await CollectionRuleFire.prisma().find_unique(where={"id": lost.fire_id})
    assert fire is not None and (fire.status, fire.error) == left


async def test_an_experts_lost_run_is_not_started_again_once_it_lost_the_workflow(
    user_id: str,
):
    expert = await Expert.prisma().create(
        data={"ownerUserId": user_id, "name": "Scout", "role": "Sales", "identity": "."}
    )
    (lost,) = await _lost_claims(user_id, ["Annual plan"], expert_id=expert.id)
    # As experts_db.remove_workflow takes it away, in the hour before the sweep.
    await ExpertWorkflow.prisma().delete_many(where={"expertId": expert.id})

    assert lost.expert_id == expert.id
    assert await _swept(user_id, LATER) == []
    fire = await CollectionRuleFire.prisma().find_unique(where={"id": lost.fire_id})
    rule = await CollectionRule.prisma().find_unique(where={"id": lost.rule_id})
    assert fire is not None and fire.error == rule_dispatch.UNINSTALLED
    assert rule is not None and rule.pausedReason == rule_dispatch.UNINSTALLED


async def _lost_claim(user_id: str) -> RuleStart:
    (start,) = await _lost_claims(user_id, ["Annual plan"])
    return start


async def _lost_claims(
    user_id: str, deals: list[str], expert_id: str | None = None
) -> list[RuleStart]:
    """A rule's runs claimed at CLAIMED whose starts never happened, as when the
    scheduler dies between the claim and the start; *expert_id*'s, if given."""
    workflow = await _workflow(user_id)
    if expert_id:
        await ExpertWorkflow.prisma().create(
            data={"expertId": expert_id, "libraryAgentId": workflow.library_agent_id}
        )
        workflow = workflow.model_copy(update={"expert_id": expert_id})
    spec = RuleSpec.model_validate(
        {
            "name": "Welcome",
            "event": "row_added",
            "workflow": workflow.library_agent_id,
            "inputs": {"deal": "deal"},
        }
    )
    await rule_store.set_rule(user_id, "Deals", spec, workflow, organization_id=ORG)
    while await CollectionRowChange.prisma().count(where={"ruleCheck": True}):
        await rule_dispatch.claim_rule_starts(now=DRAINED)
    await db.write_rows(
        user_id, "Deals", [{"deal": d} for d in deals], writer=SYNC, organization_id=ORG
    )
    return await rule_dispatch.claim_rule_starts(now=CLAIMED)


async def _its_run(user_id: str, lost: RuleStart) -> str:
    """The run the lost claim's own start made, as add_graph_execution writes it."""
    run = await AgentGraphExecution.prisma().create(
        data={
            "agentGraphId": lost.graph_id,
            "agentGraphVersion": lost.graph_version,
            "userId": user_id,
            "triggerSource": RULE_TRIGGER,
            "triggerRef": lost.fire_id,
        }
    )
    return run.id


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
