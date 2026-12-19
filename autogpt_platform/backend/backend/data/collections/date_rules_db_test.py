"""Date rules against a real Postgres: a rule runs for the rows whose date is N
days away in the owner's morning, once per row and date, within the caps."""

import uuid
from datetime import UTC, date, datetime, timedelta
from unittest.mock import AsyncMock

import pytest
from prisma.models import AgentGraph, Collection, CollectionRule, LibraryAgent, User

from backend.data.user import get_or_create_user
from backend.util.test import SpinTestServer, join_org

from . import db, rule_dispatch, rule_store, rule_sweep
from .model import OWNER, CollectionError, FieldSpec, FieldType, workflow_writer
from .rule_model import RuleSpec, RuleStart, RuleUpdate, RuleWorkflow
from .schema import SchemaChange, TypeChange

# The organization every collection and page here is made in.
ORG = "org-pages-test"

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest.fixture(autouse=True)
def collections_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """The owners here have Collections; a rule starts nothing for one who doesn't."""
    monkeypatch.setattr(
        rule_dispatch, "evaluate_feature_flag", AsyncMock(return_value=(True, True))
    )


SYNC = workflow_writer("graph-billing-sync")
# 08:30 UTC on 28 Nov: past 07:00 for a person in UTC.
MORNING = datetime(2026, 11, 28, 8, 30, tzinfo=UTC)
NEXT_MORNING = MORNING + timedelta(days=1)


@pytest.fixture
async def user_id(server: SpinTestServer) -> str:
    user = await get_or_create_user(
        {
            "sub": str(uuid.uuid4()),
            "email": f"dates-{uuid.uuid4().hex[:8]}@example.com",
            "name": "Ines",
        }
    )
    await join_org(user.id, ORG)
    return user.id


@pytest.fixture
async def invoices(user_id: str) -> str:
    created = await db.create_collection(
        user_id,
        "Invoices",
        [
            FieldSpec(name="invoice", type=FieldType.TEXT),
            FieldSpec(name="due", type=FieldType.DATE),
            FieldSpec(name="memo", type=FieldType.TEXT),
        ],
        key_field="invoice",
        writer=OWNER,
        organization_id=ORG,
    )
    return created.id


@pytest.fixture
async def workflow(user_id: str) -> RuleWorkflow:
    graph = await AgentGraph.prisma().create(
        data={
            "id": str(uuid.uuid4()),
            "version": 1,
            "userId": user_id,
            "name": "Send reminder",
        }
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
        name="Send reminder",
        input_names=["invoice"],
        required_inputs=[],
    )


async def test_a_date_rule_runs_for_the_rows_on_its_date_once(
    user_id: str, invoices: str, workflow: RuleWorkflow
):
    await _add(user_id, "INV-1", "2026-12-01")
    await _add(user_id, "INV-2", "2026-12-02")
    await _add(user_id, "INV-3", "2026-11-30")
    await _rule(user_id, workflow, days=-3)

    assert await _invoices(MORNING, user_id) == ["INV-1"]
    assert await _invoices(MORNING, user_id) == []
    # Even a pass that looks again the same morning starts nothing twice.
    await _forget_checked(user_id)
    assert await _invoices(MORNING, user_id) == []

    assert await _invoices(NEXT_MORNING, user_id) == ["INV-2"]


async def test_a_moved_date_runs_again_on_its_new_day(
    user_id: str, invoices: str, workflow: RuleWorkflow
):
    await _add(user_id, "INV-1", "2026-11-28")
    await _rule(user_id, workflow, days=0)
    assert await _invoices(MORNING, user_id) == ["INV-1"]

    await db.update_row(
        user_id,
        "Invoices",
        {"due": "2026-11-29"},
        writer=SYNC,
        key="INV-1",
        organization_id=ORG,
    )
    assert await _invoices(NEXT_MORNING, user_id) == ["INV-1"]


async def test_a_date_rule_waits_for_the_owners_own_morning(
    user_id: str, invoices: str, workflow: RuleWorkflow
):
    await _add(user_id, "INV-1", "2026-11-26")
    await _rule(user_id, workflow, days=2)

    assert await _invoices(MORNING.replace(hour=6), user_id) == []
    # 00:30 UTC is 09:30 in Tokyo, already the 28th there.
    await User.prisma().update(where={"id": user_id}, data={"timezone": "Asia/Tokyo"})
    assert await _invoices(MORNING.replace(hour=0), user_id) == ["INV-1"]


# A removed field pauses its rules as the schema changes; a retyped one, at the morning.
@pytest.mark.parametrize(
    "change, reason",
    [
        (SchemaChange(remove_fields=["due"]), "Its field 'due' was removed"),
        (
            SchemaChange(change_types=[TypeChange(field="due", type=FieldType.TEXT)]),
            "'due' is no longer a date field",
        ),
    ],
)
async def test_a_rule_whose_date_field_went_pauses_and_says_so(
    user_id: str,
    invoices: str,
    workflow: RuleWorkflow,
    change: SchemaChange,
    reason: str,
):
    await _rule(user_id, workflow, days=0)
    await db.change_schema(
        user_id, "Invoices", change, writer=OWNER, organization_id=ORG
    )

    assert await _invoices(MORNING, user_id) == []
    (rule,) = await rule_store.list_rules(user_id, "Invoices", organization_id=ORG)
    assert rule.paused_reason == reason


async def test_a_date_rule_over_its_hourly_cap_pauses(
    user_id: str, invoices: str, workflow: RuleWorkflow
):
    await _add(user_id, "INV-1", "2026-11-28")
    await _add(user_id, "INV-2", "2026-11-28")
    await _rule(user_id, workflow, days=0, hourly_cap=1)

    assert await _invoices(MORNING, user_id) == ["INV-1"]
    (rule,) = await rule_store.list_rules(user_id, "Invoices", organization_id=ORG)
    assert rule.paused_reason == "Ran 1 times in an hour, its limit"


async def test_a_rule_that_fails_its_claim_leaves_the_others_runs_started(
    user_id: str,
    invoices: str,
    workflow: RuleWorkflow,
    monkeypatch: pytest.MonkeyPatch,
):
    await _add(user_id, "INV-1", "2026-11-28")
    remind = await _rule(user_id, workflow, days=0)
    chase = await rule_store.set_rule(
        user_id,
        "Invoices",
        RuleSpec(
            name="Chase",
            event="date_reached",
            field="due",
            days=0,
            workflow="w",
            inputs={"invoice": "invoice"},
        ),
        workflow,
        organization_id=ORG,
    )
    claim = rule_dispatch._claim_dated

    async def times_out(rule_id: str, today: date, now: datetime):
        if rule_id == chase.id:
            raise RuntimeError("Transaction already closed")
        return await claim(rule_id, today, now)

    monkeypatch.setattr(rule_dispatch, "_claim_dated", times_out)
    assert await _rule_ids(MORNING, user_id) == [remind.id]

    # The failed claim rolled back unchecked, so the next pass that morning runs it.
    monkeypatch.setattr(rule_dispatch, "_claim_dated", claim)
    assert await _rule_ids(MORNING + timedelta(hours=1), user_id) == [chase.id]


async def test_a_date_run_whose_start_was_lost_starts_once_in_a_later_morning(
    user_id: str, invoices: str, workflow: RuleWorkflow
):
    await _add(user_id, "INV-1", "2026-11-28")
    await _rule(user_id, workflow, days=0)
    # Claimed, and the scheduler died before starting it.
    assert await _invoices(MORNING, user_id) == ["INV-1"]
    later = MORNING + rule_sweep.LOST_AFTER + timedelta(minutes=5)

    by_changes = await _lost(later, user_id, dated=False)
    by_mornings = await _lost(later, user_id, dated=True)
    again = await _lost(later, user_id, dated=True)

    # Only the date pass restarts a date rule's run.
    assert (by_changes, by_mornings, again) == ([], ["INV-1"], [])


async def test_a_switched_off_date_rule_runs_nothing(
    user_id: str, invoices: str, workflow: RuleWorkflow
):
    await _add(user_id, "INV-1", "2026-11-28")
    rule = await _rule(user_id, workflow, days=0)
    await rule_store.update_rule(
        user_id,
        "Invoices",
        rule.id,
        RuleUpdate(enabled=False),
        organization_id=ORG,
    )

    assert await _invoices(MORNING, user_id) == []


@pytest.mark.parametrize("event", ["field_changed", "row_added"])
async def test_a_date_rule_replaced_mid_pass_neither_runs_nor_pauses(
    user_id: str,
    invoices: str,
    workflow: RuleWorkflow,
    monkeypatch: pytest.MonkeyPatch,
    event: str,
):
    await _add(user_id, "INV-1", "2026-11-28")
    remind = await _rule(user_id, workflow, days=0)
    claim = rule_dispatch._claim_dated

    # Replaced after the pass listed it as a date rule, before its claim locked it.
    async def replaced_first(rule_id: str, today: date, now: datetime):
        if rule_id == remind.id:
            await rule_store.set_rule(
                user_id,
                "Invoices",
                RuleSpec.model_validate(
                    {
                        "name": "Remind",
                        "event": event,
                        "field": "due" if event == "field_changed" else None,
                        "workflow": "w",
                        "inputs": {"invoice": "invoice"},
                    }
                ),
                workflow,
                organization_id=ORG,
            )
        return await claim(rule_id, today, now)

    monkeypatch.setattr(rule_dispatch, "_claim_dated", replaced_first)

    assert await _invoices(MORNING, user_id) == []
    (rule,) = await rule_store.list_rules(user_id, "Invoices", organization_id=ORG)
    assert (rule.event, rule.paused_reason) == (event, None)


async def test_a_date_rule_waits_for_its_morning_not_for_a_change(
    user_id: str, invoices: str, workflow: RuleWorkflow
):
    await _rule(user_id, workflow, days=0)
    other = workflow.model_copy(update={"name": "Log it"})
    await rule_store.set_rule(
        user_id,
        "Invoices",
        RuleSpec(name="Log", event="row_added", workflow="w", inputs={}),
        other,
        organization_id=ORG,
    )
    await _add(user_id, "INV-1", "2026-11-27")
    await db.update_row(
        user_id,
        "Invoices",
        {"due": "2026-11-28"},
        writer=SYNC,
        key="INV-1",
        organization_id=ORG,
    )

    starts = await rule_dispatch.claim_rule_starts(now=MORNING)
    names = {
        r.id: r.name
        for r in await rule_store.list_rules(user_id, "Invoices", organization_id=ORG)
    }
    assert [names[s.rule_id] for s in starts if s.user_id == user_id] == ["Log"]


async def test_only_a_date_rule_leaves_changes_unwatched(
    user_id: str, invoices: str, workflow: RuleWorkflow
):
    await _rule(user_id, workflow, days=0)

    found = await Collection.prisma().find_unique(where={"id": invoices})
    assert found is not None and found.activeRules == 0


@pytest.mark.parametrize(
    "spec, refused",
    [
        (
            {"event": "date_reached", "field": "memo", "days": 0},
            "'memo' isn't a date field",
        ),
        (
            {"event": "date_reached", "field": "due", "days": 0, "value": "x"},
            "Only a rule on a field changed to a value has one",
        ),
        ({"event": "date_reached", "field": "due"}, "Say how many days"),
        ({"event": "row_added", "days": 3}, "Only a rule on a date says how many"),
    ],
)
async def test_a_date_rule_is_checked_when_set(
    user_id: str,
    invoices: str,
    workflow: RuleWorkflow,
    spec: dict[str, object],
    refused: str,
):
    with pytest.raises(CollectionError, match=refused):
        await rule_store.set_rule(
            user_id,
            "Invoices",
            RuleSpec.model_validate({"name": "Remind", "workflow": "w", **spec}),
            workflow,
            organization_id=ORG,
        )


async def test_a_date_rule_reads_back_its_days(
    user_id: str, invoices: str, workflow: RuleWorkflow
):
    info = await _rule(user_id, workflow, days=-3)

    assert (info.event, info.field, info.days) == ("date_reached", "due", -3)


async def _rule(
    user_id: str, workflow: RuleWorkflow, *, days: int, hourly_cap: int = 60
):
    return await rule_store.set_rule(
        user_id,
        "Invoices",
        RuleSpec(
            name="Remind",
            event="date_reached",
            field="due",
            days=days,
            workflow="w",
            inputs={"invoice": "invoice"},
            hourly_cap=hourly_cap,
        ),
        workflow,
        organization_id=ORG,
    )


async def _invoices(now: datetime, user_id: str) -> list[str]:
    """The invoices the morning pass at *now* started runs for, for this user;
    other tests' rules share the database."""
    starts: list[RuleStart] = await rule_dispatch.claim_date_rule_starts(now=now)
    return sorted(str(s.inputs["invoice"]) for s in starts if s.user_id == user_id)


async def _rule_ids(now: datetime, user_id: str) -> list[str]:
    starts = await rule_dispatch.claim_date_rule_starts(now=now)
    return [s.rule_id for s in starts if s.user_id == user_id]


async def _lost(now: datetime, user_id: str, *, dated: bool) -> list[str]:
    """The invoices whose lost runs a sweep at *now* starts again, for this user."""
    starts = await rule_sweep.restart_lost_rule_starts(now=now, dated=dated)
    return sorted(str(s.inputs["invoice"]) for s in starts if s.user_id == user_id)


async def _add(user_id: str, invoice: str, due: str) -> None:
    await db.write_rows(
        user_id,
        "Invoices",
        [{"invoice": invoice, "due": due}],
        writer=SYNC,
        organization_id=ORG,
    )


async def _forget_checked(user_id: str) -> None:
    await CollectionRule.prisma().update_many(
        where={"userId": user_id}, data={"datesCheckedAt": None}
    )
