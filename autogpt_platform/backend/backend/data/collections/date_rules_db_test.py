"""Date rules against a real Postgres: a rule runs for the rows whose date is N
days away in the owner's morning, once per row and date, within the caps."""

import uuid
from datetime import UTC, datetime, timedelta

import pytest
from prisma.models import AgentGraph, Collection, CollectionRule, LibraryAgent, User

from backend.data.user import get_or_create_user
from backend.util.test import SpinTestServer, join_org

from . import db, rule_dispatch, rule_store
from .model import CollectionError, FieldSpec, FieldType, workflow_writer
from .rule_model import RuleSpec, RuleStart, RuleUpdate, RuleWorkflow
from .schema import SchemaChange

# The organization every collection and page here is made in.
ORG = "org-pages-test"

pytestmark = pytest.mark.asyncio(loop_scope="session")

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


async def test_a_rule_whose_date_field_went_pauses_and_says_so(
    user_id: str, invoices: str, workflow: RuleWorkflow
):
    await _rule(user_id, workflow, days=0)
    await db.change_schema(
        user_id, "Invoices", SchemaChange(remove_fields=["due"]), organization_id=ORG
    )

    assert await _invoices(MORNING, user_id) == []
    (rule,) = await rule_store.list_rules(user_id, "Invoices", organization_id=ORG)
    assert rule.paused_reason == "'due' is no longer a date field"


async def test_a_date_rule_over_its_hourly_cap_pauses(
    user_id: str, invoices: str, workflow: RuleWorkflow
):
    await _add(user_id, "INV-1", "2026-11-28")
    await _add(user_id, "INV-2", "2026-11-28")
    await _rule(user_id, workflow, days=0, hourly_cap=1)

    assert await _invoices(MORNING, user_id) == ["INV-1"]
    (rule,) = await rule_store.list_rules(user_id, "Invoices", organization_id=ORG)
    assert rule.paused_reason == "Ran 1 times in an hour, its limit"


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
