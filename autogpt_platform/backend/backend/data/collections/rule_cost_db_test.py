"""What a rule costs, against a real Postgres: the estimate Otto quotes before
setting one, what the runs a rule started cost, and the rules that paused."""

import logging
import uuid
from datetime import UTC, date, datetime, timedelta
from unittest.mock import AsyncMock

import pytest
from prisma.models import (
    AgentGraph,
    AgentGraphExecution,
    Collection,
    CollectionRowChange,
    CollectionRule,
    CollectionRuleFire,
    LibraryAgent,
)

from backend.data.user import get_or_create_user
from backend.util.json import SafeJson
from backend.util.test import SpinTestServer, join_org

from . import db, rule_dispatch, rule_store
from .model import IMPORTED, OWNER, FieldSpec, FieldType, workflow_writer
from .rule_model import MAX_RULE_DEPTH, RuleSpec, RuleStart, RuleUpdate, RuleWorkflow
from .schema import FieldRename, SchemaChange

# The organization every collection and page here is made in.
ORG = "org-pages-test"

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest.fixture(autouse=True)
def collections_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """The owners here have Collections; a rule starts nothing for one who doesn't."""
    monkeypatch.setattr(
        rule_dispatch, "evaluate_feature_flag", AsyncMock(return_value=(True, True))
    )


SYNC = workflow_writer("graph-crm-sync")
STAGE_WON = {"stage": {"old": "Lead", "new": "Closed won"}}


@pytest.fixture
async def user_id(server: SpinTestServer) -> str:
    return await _user()


@pytest.fixture
async def deals(user_id: str) -> str:
    created = await db.create_collection(
        user_id,
        "Deals",
        [
            FieldSpec(name="deal", type=FieldType.TEXT),
            FieldSpec(
                name="stage", type=FieldType.SELECT, options=["Lead", "Closed won"]
            ),
            FieldSpec(name="score", type=FieldType.NUMBER),
        ],
        key_field="deal",
        writer=OWNER,
        organization_id=ORG,
    )
    return created.id


@pytest.mark.parametrize(
    "finished, run_cents, basis", [(2, 250.0, "minimum"), (3, 6.0, "runs")]
)
async def test_a_run_is_priced_from_the_workflows_own_runs_once_it_has_three(
    user_id: str, deals: str, finished: int, run_cents: float, basis: str
):
    workflow = await _workflow(user_id, preflight_cents=250)
    for cost in [4, 6, 8][:finished]:
        await _run(user_id, workflow, cost=cost)
    # Neither a dry run nor a run still going says what a run costs.
    await _run(user_id, workflow, cost=900, dry_run=True)
    await _run(user_id, workflow, cost=900, status="RUNNING")
    # Nor does a run of another version: the rule runs the workflow's own.
    await AgentGraph.prisma().create(
        data={"id": workflow.graph_id, "version": 2, "userId": user_id, "name": "Hi"}
    )
    await _run(user_id, workflow, cost=900, version=2)

    estimate = await rule_store.estimate_rule(
        user_id,
        "Deals",
        _spec(workflow, "row_added"),
        workflow,
        runs_per_day=10,
        organization_id=ORG,
    )

    assert (estimate.run_cents, estimate.run_basis) == (run_cents, basis)
    assert (estimate.volume_basis, estimate.month_cents) == (
        "stated",
        round(run_cents * 10 * 30),
    )
    assert (estimate.cap_runs_per_day, estimate.cap_month_cents) == (
        500,
        round(run_cents * 500 * 30),
    )


@pytest.mark.parametrize(
    "event, field, value, matching",
    [
        ("row_added", None, None, 2),
        ("field_changed", "stage", None, 4),
        ("field_set_to", "stage", "closed WON", 3),
    ],
)
async def test_without_a_stated_rate_the_last_30_days_of_changes_set_it(
    user_id: str,
    deals: str,
    event: str,
    field: str | None,
    value: str | None,
    matching: int,
):
    await _aged(deals, days=40)
    for _ in range(2):
        await _change(user_id, deals, days_ago=3, kind="created")
    for days_ago in (1, 5, 20):
        await _change(user_id, deals, days_ago=days_ago, changes=STAGE_WON)
    back = {"stage": {"old": "Closed won", "new": "Lead"}}
    await _change(user_id, deals, days_ago=2, changes=back)
    await _change(user_id, deals, days_ago=2, changes={"score": {"old": 1, "new": 2}})
    # None of these would have run it: an import, a change too deep to fire,
    # and one from before the window.
    await _change(user_id, deals, days_ago=3, kind="created", writer=IMPORTED)
    await _change(user_id, deals, days_ago=4, changes=STAGE_WON, writer=IMPORTED)
    await _change(user_id, deals, days_ago=4, changes=STAGE_WON, depth=MAX_RULE_DEPTH)
    await _change(user_id, deals, days_ago=35, changes=STAGE_WON)
    workflow = await _workflow(user_id, preflight_cents=10)
    spec = _spec(workflow, event, field=field, value=value)

    estimate = await rule_store.estimate_rule(
        user_id, "Deals", spec, workflow, organization_id=ORG
    )

    assert estimate.volume_basis == "changes"
    assert estimate.runs_per_day == pytest.approx(matching / 30, rel=0.001)


async def test_changes_made_before_a_rename_count_toward_the_renamed_fields_rate(
    user_id: str, deals: str
):
    await _aged(deals, days=40)
    for days_ago in (1, 5, 20):
        await _change(user_id, deals, days_ago=days_ago, changes=STAGE_WON)
    renamed = SchemaChange(rename_fields=[FieldRename(field="stage", to="phase")])
    await db.change_schema(user_id, "Deals", renamed, writer=OWNER, organization_id=ORG)
    workflow = await _workflow(user_id, preflight_cents=10)
    spec = _spec(workflow, "field_changed", field="phase")

    estimate = await rule_store.estimate_rule(
        user_id, "Deals", spec, workflow, organization_id=ORG
    )

    assert estimate.runs_per_day == pytest.approx(3 / 30, rel=0.001)


async def test_a_new_collection_has_no_pace_of_its_own_so_the_rate_is_unknown(
    user_id: str, deals: str
):
    for _ in range(30):
        await _change(user_id, deals, days_ago=0, kind="created")
    workflow = await _workflow(user_id, preflight_cents=10)

    estimate = await rule_store.estimate_rule(
        user_id,
        "Deals",
        _spec(workflow, "row_added"),
        workflow,
        organization_id=ORG,
    )

    assert (estimate.runs_per_day, estimate.month_cents) == (None, None)
    assert estimate.describe().startswith("How often it would run isn't known")


async def test_a_date_rule_is_rated_by_the_rows_it_would_run_for_in_the_next_30_days(
    user_id: str,
):
    await db.create_collection(
        user_id,
        "Invoices",
        [
            FieldSpec(name="invoice", type=FieldType.TEXT),
            FieldSpec(name="due", type=FieldType.DATE),
        ],
        key_field="invoice",
        writer=OWNER,
        organization_id=ORG,
    )
    today = datetime.now(UTC).date()
    # Three days before it is due: 1 has passed, 40 is too far off.
    rows = [_due("INV-1", today, 1), _due("INV-5", today, 5)]
    rows += [_due("INV-20", today, 20), _due("INV-40", today, 40)]
    await db.write_rows(user_id, "Invoices", rows, writer=SYNC, organization_id=ORG)
    workflow = await _workflow(user_id, preflight_cents=10)
    spec = RuleSpec(
        name="Remind",
        event="date_reached",
        field="due",
        days=-3,
        workflow=workflow.library_agent_id,
    )

    estimate = await rule_store.estimate_rule(
        user_id, "Invoices", spec, workflow, organization_id=ORG
    )

    assert estimate.volume_basis == "dates"
    assert estimate.runs_per_day == pytest.approx(2 / 30)


async def test_a_rules_cost_is_what_the_runs_it_started_in_the_last_30_days_cost(
    user_id: str, deals: str
):
    workflow = await _workflow(user_id, preflight_cents=10)
    rule = await rule_store.set_rule(
        user_id,
        "Deals",
        _spec(workflow, "row_added"),
        workflow,
        organization_id=ORG,
    )
    await _fired(rule.id, user_id, await _run(user_id, workflow, cost=12), days_ago=1)
    await _fired(rule.id, user_id, await _run(user_id, workflow, cost=30), days_ago=29)
    await _fired(rule.id, user_id, await _run(user_id, workflow, cost=500), days_ago=31)
    # The same workflow run by hand is not the rule's.
    await _run(user_id, workflow, cost=70)

    (listed,) = await rule_store.list_rules(user_id, deals, organization_id=ORG)

    assert (listed.runs_last_30_days, listed.cost_last_30_days_cents) == (2, 42)


async def test_home_hears_of_a_rule_that_paused_itself_until_it_is_switched_off(
    user_id: str, deals: str
):
    workflow = await _workflow(user_id, preflight_cents=10)
    spec = _spec(workflow, "row_added").model_copy(update={"hourly_cap": 1})
    rule = await rule_store.set_rule(
        user_id, "Deals", spec, workflow, organization_id=ORG
    )
    someone_else = await _user()
    await db.create_collection(
        someone_else,
        "Deals",
        [FieldSpec(name="deal", type=FieldType.TEXT)],
        writer=OWNER,
        organization_id=ORG,
    )
    their = await _workflow(someone_else, preflight_cents=10)
    theirs = await rule_store.set_rule(
        someone_else,
        "Deals",
        _spec(their, "row_added"),
        their,
        organization_id=ORG,
    )
    await CollectionRule.prisma().update(
        where={"id": theirs.id}, data={"pausedReason": "Ran 60 times in an hour"}
    )
    for deal in ("Annual plan", "Pilot"):
        await db.write_rows(
            user_id, "Deals", [{"deal": deal}], writer=SYNC, organization_id=ORG
        )
    now = datetime.now(UTC)

    while await rule_dispatch.claim_rule_starts(now=now):
        pass

    (notice,) = await rule_store.paused_rule_notices(user_id)
    assert (notice.rule_id, notice.collection_name, notice.reason) == (
        rule.id,
        "Deals",
        "Ran 1 times in an hour, its limit",
    )
    await rule_store.update_rule(
        user_id, deals, rule.id, RuleUpdate(enabled=False), organization_id=ORG
    )
    assert await rule_store.paused_rule_notices(user_id) == []


@pytest.mark.parametrize(
    "limit_cents, paused",
    [
        (None, None),
        (50, None),
        (42, "Reached its limit of $0.42 in 30 days"),
        (40, "Reached its limit of $0.40 in 30 days"),
    ],
)
async def test_a_rule_pauses_once_its_runs_over_30_days_cost_its_monthly_limit(
    user_id: str,
    deals: str,
    caplog: pytest.LogCaptureFixture,
    limit_cents: int | None,
    paused: str | None,
):
    workflow = await _workflow(user_id, preflight_cents=10)
    spec = _spec(workflow, "row_added", monthly_cap_cents=limit_cents)
    rule = await rule_store.set_rule(
        user_id, "Deals", spec, workflow, organization_id=ORG
    )
    await _fired(rule.id, user_id, await _run(user_id, workflow, cost=12), days_ago=1)
    await _fired(rule.id, user_id, await _run(user_id, workflow, cost=30), days_ago=29)
    await _fired(rule.id, user_id, await _run(user_id, workflow, cost=500), days_ago=31)
    await db.write_rows(
        user_id, "Deals", [{"deal": "Pilot"}], writer=SYNC, organization_id=ORG
    )

    with caplog.at_level(logging.ERROR, logger=rule_dispatch.__name__):
        starts = await _claim_all(rule.id)

    (listed,) = await rule_store.list_rules(user_id, deals, organization_id=ORG)
    assert (len(starts), listed.paused_reason) == (0 if paused else 1, paused)
    hits = [r for r in caplog.records if vars(r).get("rule_id") == rule.id]
    assert [(r.levelno, r.measured, r.cap) for r in hits] == (
        [(logging.ERROR, 42, limit_cents)] if paused else []
    )


@pytest.mark.parametrize(
    "own_run, running_cents, started",
    [(True, None, 2), (False, None, 3), (True, 20, 1), (True, 70, 0)],
)
async def test_runs_still_going_count_at_what_the_workflows_finished_runs_cost(
    user_id: str, deals: str, own_run: bool, running_cents: int | None, started: int
):
    """$1.00 limit, $0.40 a run: a burst of changes stops a run past the limit,
    priced by the rule's own finished runs, else by the workflow's."""
    workflow = await _workflow(user_id, preflight_cents=10)
    spec = _spec(workflow, "row_added", monthly_cap_cents=100)
    rule = await rule_store.set_rule(
        user_id, "Deals", spec, workflow, organization_id=ORG
    )
    run = await _run(user_id, workflow, cost=40)
    if own_run:
        await _fired(rule.id, user_id, run, days_ago=1)
        # Run by hand: the workflow's, not the rule's, so not its price.
        await _run(user_id, workflow, cost=10)
    if running_cents is not None:
        # Its cost so far counts once, and only where it is past the price.
        going = await _run(user_id, workflow, cost=running_cents, status="RUNNING")
        await _fired(rule.id, user_id, going, days_ago=0)
    rows = [{"deal": deal} for deal in ("Annual", "Pilot", "Renewal", "Upsell")]
    await db.write_rows(user_id, "Deals", rows, writer=SYNC, organization_id=ORG)

    starts = await _claim_all(rule.id)

    (listed,) = await rule_store.list_rules(user_id, deals, organization_id=ORG)
    assert (len(starts), listed.paused_reason) == (
        started,
        "Reached its limit of $1.00 in 30 days",
    )


async def test_the_owner_sets_changes_and_removes_a_rules_monthly_limit(
    user_id: str, deals: str
):
    workflow = await _workflow(user_id, preflight_cents=10)
    spec = _spec(workflow, "row_added", monthly_cap_cents=500)

    estimate = await rule_store.estimate_rule(
        user_id,
        "Deals",
        spec,
        workflow,
        runs_per_day=10,
        organization_id=ORG,
    )
    rule = await rule_store.set_rule(
        user_id, "Deals", spec, workflow, organization_id=ORG
    )
    left = await rule_store.update_rule(
        user_id,
        deals,
        rule.id,
        RuleUpdate(enabled=False),
        organization_id=ORG,
    )
    raised = await rule_store.update_rule(
        user_id,
        deals,
        rule.id,
        RuleUpdate(monthly_cap_cents=1250),
        organization_id=ORG,
    )
    removed = await rule_store.update_rule(
        user_id,
        deals,
        rule.id,
        RuleUpdate.model_validate({"monthly_cap_cents": None}),
        organization_id=ORG,
    )

    assert "A limit of $5.00 over 30 days" in estimate.describe()
    assert [r.monthly_cap_cents for r in (rule, left, raised, removed)] == [
        500,
        500,
        1250,
        None,
    ]


def _spec(
    workflow: RuleWorkflow,
    event: str,
    *,
    field: str | None = None,
    value: str | None = None,
    monthly_cap_cents: int | None = None,
) -> RuleSpec:
    return RuleSpec.model_validate(
        {
            "name": "Welcome",
            "event": event,
            "field": field,
            "value": value,
            "workflow": workflow.library_agent_id,
            "monthly_cap_cents": monthly_cap_cents,
        }
    )


async def _claim_all(rule_id: str) -> list[RuleStart]:
    """This rule's starts, out of every change waiting, from any test."""
    starts: list[RuleStart] = []
    while claimed := await rule_dispatch.claim_rule_starts():
        starts += [s for s in claimed if s.rule_id == rule_id]
    return starts


async def _change(
    user_id: str,
    collection_id: str,
    *,
    days_ago: float,
    kind: str = "changed",
    changes: dict | None = None,
    writer: str = SYNC,
    depth: int = 0,
) -> None:
    await CollectionRowChange.prisma().create(
        data={
            "at": datetime.now(UTC) - timedelta(days=days_ago),
            "rowId": str(uuid.uuid4()),
            "collectionId": collection_id,
            "userId": user_id,
            "writer": writer,
            "kind": kind,
            "changes": SafeJson(changes or {}),
            "rowTitle": "A deal",
            "depth": depth,
        }
    )


async def _aged(collection_id: str, *, days: int) -> None:
    await Collection.prisma().update(
        where={"id": collection_id},
        data={"createdAt": datetime.now(UTC) - timedelta(days=days)},
    )


def _due(invoice: str, today: date, days: int) -> dict:
    return {"invoice": invoice, "due": (today + timedelta(days=days)).isoformat()}


async def _run(
    user_id: str,
    workflow: RuleWorkflow,
    *,
    cost: int,
    dry_run: bool = False,
    status: str = "COMPLETED",
    version: int = 1,
) -> str:
    run = await AgentGraphExecution.prisma().create(
        data={
            "agentGraphId": workflow.graph_id,
            "agentGraphVersion": version,
            "userId": user_id,
            "executionStatus": status,
            "stats": SafeJson({"cost": cost, "is_dry_run": dry_run}),
        }
    )
    return run.id


async def _fired(rule_id: str, user_id: str, run_id: str, *, days_ago: int) -> None:
    await CollectionRuleFire.prisma().create(
        data={
            "at": datetime.now(UTC) - timedelta(days=days_ago),
            "ruleId": rule_id,
            "userId": user_id,
            "changeId": str(uuid.uuid4()),
            "rowId": str(uuid.uuid4()),
            "depth": 1,
            "status": "started",
            "runId": run_id,
        }
    )


async def _workflow(user_id: str, *, preflight_cents: int) -> RuleWorkflow:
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
        name="Hi",
        input_names=[],
        required_inputs=[],
        graph_id=graph.id,
        graph_version=1,
        preflight_cents=preflight_cents,
    )


async def _user() -> str:
    user = await get_or_create_user(
        {
            "sub": str(uuid.uuid4()),
            "email": f"rule-cost-{uuid.uuid4().hex[:8]}@example.com",
            "name": "Ines",
        }
    )
    await join_org(user.id, ORG)
    return user.id
