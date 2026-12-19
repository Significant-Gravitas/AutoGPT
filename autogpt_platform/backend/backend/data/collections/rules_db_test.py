"""Rules against a real Postgres: what fires, what fires once, and what stops a
rule. A rule's run is stood in for by an execution row carrying the rule's
trigger, which is all the store reads to know a write came from that run."""

import asyncio
import json
import uuid
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any, get_args
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from prisma.models import (
    AgentGraph,
    AgentGraphExecution,
    ChatMessage,
    ChatSession,
    Collection,
    CollectionRowChange,
    CollectionRule,
    CollectionRuleFire,
    Expert,
    ExpertWorkflow,
    LibraryAgent,
    Organization,
    OrgMember,
    Team,
    User,
)
from pydantic import ValidationError

from backend.copilot.background_task import (
    BACKGROUND_STAGE_KEY,
    BACKGROUND_TASK_KEY,
    BackgroundStage,
)
from backend.data.db import query_raw_with_schema
from backend.data.user import get_or_create_user
from backend.executor import collection_rules
from backend.util.feature_flag import Flag
from backend.util.json import SafeJson
from backend.util.service import _build_return_adapter
from backend.util.test import SpinTestServer, join_org

from . import db, history, rule_dispatch, rule_store, rule_sweep, rules
from .model import (
    OTTO,
    OWNER,
    CollectionError,
    CollectionNotFoundError,
    FieldSpec,
    FieldType,
    workflow_writer,
)
from .rule_model import (
    GIVE_UP_AFTER,
    RuleSpec,
    RuleStart,
    RuleUpdate,
    RuleWorkflow,
)
from .rules import COPILOT_TRIGGER, RULE_TRIGGER, SENT_FROM_KEY, TURN_RUN_KEY
from .schema import FieldRename, SchemaChange

# The organization every collection and page here is made in.
ORG = "org-pages-test"

pytestmark = pytest.mark.asyncio(loop_scope="session")

SYNC = workflow_writer("graph-crm-sync")
NOW = datetime(2026, 11, 28, 12, 30, tzinfo=UTC)
TEXT, NUMBER, SELECT = FieldType.TEXT, FieldType.NUMBER, FieldType.SELECT


@pytest.fixture(autouse=True)
def collections_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """The owners here have Collections; a rule starts nothing for one who doesn't."""
    monkeypatch.setattr(
        rule_dispatch, "evaluate_feature_flag", AsyncMock(return_value=(True, True))
    )


@pytest.fixture
async def user_id(server: SpinTestServer) -> str:
    return await _user()


@pytest.fixture
async def deals(user_id: str) -> str:
    created = await db.create_collection(
        user_id,
        "Deals",
        [
            FieldSpec(name="deal", type=TEXT),
            FieldSpec(name="stage", type=SELECT, options=["Lead", "Closed won"]),
            FieldSpec(name="score", type=NUMBER),
            FieldSpec(name="memo", type=TEXT),
        ],
        key_field="deal",
        writer=OWNER,
        organization_id=ORG,
    )
    return created.id


@pytest.fixture
async def workflow(user_id: str) -> RuleWorkflow:
    return await _workflow(user_id, "Send welcome pack")


@pytest.fixture
async def sized(user_id: str, deals: str, workflow: RuleWorkflow) -> str:
    """Companies, each on a deal; each deal's size the sum of its companies'
    employees, a rule on that size, and tidewell.com on Annual plan. A value a
    deal looked up from its company would start no rule. Returns the Companies
    collection's id."""
    companies = await db.create_collection(
        user_id,
        "Companies",
        [
            FieldSpec(name="domain", type=TEXT),
            FieldSpec(name="employees", type=NUMBER),
            FieldSpec(name="deal", type=FieldType.LINK, target="Deals"),
        ],
        key_field="domain",
        writer=OWNER,
        organization_id=ORG,
    )
    await db.change_schema(
        user_id,
        deals,
        SchemaChange(
            add_fields=[
                FieldSpec(name="size", type=NUMBER, formula="sum(Companies.employees)")
            ]
        ),
        writer=OWNER,
        organization_id=ORG,
    )
    await _add(user_id, "Annual plan")
    await db.write_rows(
        user_id,
        "Companies",
        [{"domain": "tidewell.com", "employees": 40, "deal": "Annual plan"}],
        writer=SYNC,
        organization_id=ORG,
    )
    await _rule(user_id, workflow, "Resize", "field_changed", field="size", inputs={})
    return companies.id


async def test_a_change_fires_a_rule_once_however_often_it_is_read(
    user_id: str, deals: str, workflow: RuleWorkflow
):
    await _rule(user_id, workflow, "Welcome", "row_added", inputs={"deal": "deal"})
    await _add(user_id, "Annual plan", stage="Lead")

    (start,) = await rule_dispatch.claim_rule_starts(now=NOW)
    assert start.inputs == {"deal": "Annual plan"}
    assert start.graph_id and start.graph_version == 1
    assert await rule_dispatch.claim_rule_starts(now=NOW) == []

    await CollectionRowChange.prisma().update_many(
        where={"collectionId": deals}, data={"ruleCheck": True}
    )
    assert await rule_dispatch.claim_rule_starts(now=NOW) == []


@pytest.mark.parametrize("path", ["claimed", "lost"])
async def test_a_rules_run_starts_in_its_collections_organization(
    user_id: str, deals: str, workflow: RuleWorkflow, path: str
):
    # The workflow's library entry is filed elsewhere; the collection decides.
    await _org_holding(workflow)
    await _rule(user_id, workflow, "Welcome", "row_added", inputs={"deal": "deal"})
    await _add(user_id, "Annual plan", stage="Lead")
    (start,) = await rule_dispatch.claim_rule_starts(now=NOW)
    if path == "lost":
        later = NOW + rule_sweep.LOST_AFTER + timedelta(minutes=1)
        swept = await rule_sweep.restart_lost_rule_starts(now=later)
        (start,) = [s for s in swept if s.user_id == user_id]
    # The scheduler gets it from the database manager, over its RPC.
    adapter = _build_return_adapter(
        rule_dispatch.claim_rule_starts, list[RuleStart], "claim_rule_starts"
    )
    assert adapter is not None
    (delivered,) = adapter.validate_python(json.loads(f"[{start.model_dump_json()}]"))

    started = await _started_with(delivered)

    assert (started.get("organization_id"), started.get("team_id")) == (ORG, None)


async def test_owners_changes_are_claimed_in_turn(
    user_id: str, deals: str, workflow: RuleWorkflow
):
    await _rule(user_id, workflow, "Welcome", "row_added", inputs={"deal": "deal"})
    for n in range(4):
        await _add(user_id, f"Plan {n}")
    other = await _user()
    await db.create_collection(
        other,
        "Deals",
        [FieldSpec(name="deal", type=TEXT)],
        key_field="deal",
        writer=OWNER,
        organization_id=ORG,
    )
    await _rule(
        other,
        await _workflow(other, "Send welcome pack"),
        "Welcome",
        "row_added",
        inputs={"deal": "deal"},
    )
    await _add(other, "Renewal")

    first = await rule_dispatch.claim_rule_starts(limit=2, now=NOW)
    rest = await rule_dispatch.claim_rule_starts(now=NOW)

    assert sorted((s.user_id == other, s.inputs["deal"]) for s in first) == [
        (False, "Plan 0"),
        (True, "Renewal"),
    ]
    assert [s.inputs["deal"] for s in rest] == ["Plan 1", "Plan 2", "Plan 3"]


async def test_a_field_whose_name_has_a_dot_reaches_the_workflow_as_that_field(
    user_id: str, deals: str, workflow: RuleWorkflow
):
    """A CSV header such as "Company.Name" is a field, not a link and its field."""
    await _add(user_id, "Annual plan", **{"Company.Name": "Acme"})
    await _rule(
        user_id, workflow, "Welcome", "row_added", inputs={"deal": "Company.Name"}
    )
    await _add(user_id, "Renewal", **{"Company.Name": "Brightline"})

    (start,) = await rule_dispatch.claim_rule_starts(now=NOW)
    assert start.inputs == {"deal": "Brightline"}


async def test_a_rules_own_run_never_fires_it_again(
    user_id: str, deals: str, workflow: RuleWorkflow
):
    await _add(user_id, "Annual plan", stage="Lead")
    await _rule(
        user_id, workflow, "Score it", "field_changed", field="stage", inputs={}
    )
    await _update(user_id, "Annual plan", stage="Closed won")

    (start,) = await rule_dispatch.claim_rule_starts(now=NOW)
    run = await _start(start)
    await _update(user_id, "Annual plan", run=run, stage="Lead", score=80)

    assert await rule_dispatch.claim_rule_starts(now=NOW) == []


async def test_a_resumed_sub_workflow_of_a_rules_run_never_fires_it_again(
    user_id: str, deals: str, workflow: RuleWorkflow
):
    """A sub-workflow resumed after a review writes with its own run as the root."""
    await _add(user_id, "Annual plan", stage="Lead")
    rule = await _rule(
        user_id, workflow, "Score it", "field_changed", field="stage", inputs={}
    )
    await _update(user_id, "Annual plan", stage="Closed won")

    (start,) = await rule_dispatch.claim_rule_starts(now=NOW)
    run = await _start(start)
    await _update(user_id, "Annual plan", run=await _child(run), stage="Lead")

    assert await rule_dispatch.claim_rule_starts(now=NOW) == []
    (traced,) = await CollectionRowChange.prisma().find_many(
        where={"collectionId": deals, "kind": "changed", "causeRuleId": rule.id}
    )
    assert traced.runId == run


async def test_an_autopilot_step_in_a_rules_run_never_fires_it_again(
    user_id: str, deals: str, workflow: RuleWorkflow
):
    """Otto in the run writes with its chat and no run; its turn names the run."""
    await _add(user_id, "Annual plan", stage="Lead")
    await _rule(
        user_id,
        workflow,
        "Score it",
        "field_changed",
        field="stage",
        inputs={},
        hourly_cap=3,
    )
    await _update(user_id, "Annual plan", stage="Closed won")

    fired, stage = 0, "Closed won"
    while found := await rule_dispatch.claim_rule_starts(now=NOW):
        (start,) = found
        fired += 1
        chat = await _chat(user_id, run=await _start(start))
        stage = _next(stage)
        await db.update_row(
            user_id,
            "Deals",
            {"stage": stage},
            writer=OTTO,
            key="Annual plan",
            session=chat,
            organization_id=ORG,
        )

    assert fired == 1


@pytest.mark.parametrize("via", ["foreground", "background", "follow-up"])
async def test_a_sub_session_otto_opens_in_a_rules_run_never_fires_it_again(
    user_id: str, deals: str, workflow: RuleWorkflow, via: str
):
    """A foreground sub's turn names the chat that sent it, a background subtask's
    chat names the chat that started it, and the follow-up its result wakes goes on
    with the turn that started it; that turn names the run."""
    await _add(user_id, "Annual plan", stage="Lead")
    rule = await _rule(
        user_id, workflow, "Score it", "field_changed", field="stage", inputs={}
    )
    await _update(user_id, "Annual plan", stage="Closed won")

    (start,) = await rule_dispatch.claim_rule_starts(now=NOW)
    run = await _start(start)
    step = await _chat(user_id, run=run)
    if via == "foreground":
        sub = await _chat(user_id, run=None, sent_from=step)
    elif via == "background":
        sub = await _chat(user_id, run=None, delegated_by=step)
    else:
        sub = await _followed_up(step)
    await db.update_row(
        user_id,
        "Deals",
        {"stage": "Lead"},
        writer=OTTO,
        key="Annual plan",
        session=sub,
        organization_id=ORG,
    )

    assert await rule_dispatch.claim_rule_starts(now=NOW) == []
    (traced,) = await CollectionRowChange.prisma().find_many(
        where={"collectionId": deals, "kind": "changed", "causeRuleId": rule.id}
    )
    assert (traced.runId, traced.sessionId) == (run, sub)


@pytest.mark.parametrize("handed_off", [False, True], ids=["own", "handed off"])
async def test_a_chats_write_with_no_run_behind_it_fires_rules_as_before(
    user_id: str, deals: str, workflow: RuleWorkflow, handed_off: bool
):
    await _add(user_id, "Annual plan", stage="Lead")
    await _rule(
        user_id, workflow, "Score it", "field_changed", field="stage", inputs={}
    )
    # Another chat's newer turn runs inside a run; it is not this chat's, even when
    # that chat handed this thread off and a person writes in it.
    other = await _chat(user_id, run=(await _run(user_id, workflow))[0], sequence=1)
    by = other if handed_off else None
    plain = await _chat(user_id, run=None, delegated_by=by, stage=None)

    await db.update_row(
        user_id,
        "Deals",
        {"stage": "Closed won"},
        writer=OTTO,
        key="Annual plan",
        session=plain,
        organization_id=ORG,
    )

    assert len(await rule_dispatch.claim_rule_starts(now=NOW)) == 1
    (change,) = await CollectionRowChange.prisma().find_many(
        where={"collectionId": deals, "kind": "changed"}
    )
    assert (change.runId, change.sessionId, change.depth) == (None, plain, 0)


async def test_every_change_a_run_makes_names_the_run(
    user_id: str, deals: str, workflow: RuleWorkflow
):
    run, graph_id = await _run(user_id, workflow)
    writer = workflow_writer(graph_id)
    await db.write_rows(
        user_id,
        "Deals",
        [{"deal": "Annual plan"}],
        writer=writer,
        run=run,
        organization_id=ORG,
    )
    await db.update_row(
        user_id,
        "Deals",
        {"stage": "Lead"},
        writer=writer,
        key="Annual plan",
        run=run,
        organization_id=ORG,
    )
    row = await db.get_row(user_id, deals, key="Annual plan", organization_id=ORG)
    assert row is not None
    history = await db.row_history(user_id, deals, row.id, organization_id=ORG)
    await db.delete_rows(
        user_id,
        "Deals",
        keys=["Annual plan"],
        writer=writer,
        run=run,
        organization_id=ORG,
    )

    (deleted,) = await CollectionRowChange.prisma().find_many(
        where={"collectionId": deals, "kind": "deleted"}
    )
    assert [(c.kind, c.run_id, c.library_agent_id) for c in history] == [
        ("changed", run, workflow.library_agent_id),
        ("created", run, workflow.library_agent_id),
    ]
    assert (deleted.kind, deleted.runId) == ("deleted", run)


async def test_a_held_value_opens_the_run_under_the_graph_that_ran(
    user_id: str, deals: str, workflow: RuleWorkflow
):
    run, _ = await _run(user_id, workflow)
    # A block in a sub-workflow writes as its own graph, inside the parent's run.
    inner = workflow_writer("graph-inner-step")
    await _add(user_id, "Annual plan", score=10)
    row = await db.get_row(user_id, deals, key="Annual plan", organization_id=ORG)
    assert row is not None
    await db.edit_row(
        user_id,
        deals,
        row.id,
        {"score": 20},
        based_on=row.revision,
        organization_id=ORG,
    )

    await db.update_row(
        user_id,
        "Deals",
        {"score": 30},
        writer=inner,
        key="Annual plan",
        run=run,
        organization_id=ORG,
    )

    held = await db.get_row(user_id, deals, key="Annual plan", organization_id=ORG)
    assert held is not None
    where = held.pending_from["score"]
    assert (where.writer, where.run_id, where.library_agent_id) == (
        inner,
        run,
        workflow.library_agent_id,
    )
    newest = (await db.row_history(user_id, deals, row.id, organization_id=ORG))[0]
    assert (newest.kind, newest.library_agent_id) == (
        "held",
        workflow.library_agent_id,
    )


async def test_a_run_that_is_not_the_users_is_not_recorded(
    user_id: str, deals: str, workflow: RuleWorkflow
):
    stranger = await _user()
    theirs, _ = await _run(stranger, await _workflow(stranger, "Theirs"))
    await db.write_rows(
        user_id,
        "Deals",
        [{"deal": "Annual plan"}],
        writer=SYNC,
        run=theirs,
        organization_id=ORG,
    )

    (record,) = await CollectionRowChange.prisma().find_many(
        where={"collectionId": deals}
    )
    assert record.runId is None


async def test_a_chain_of_rules_stops_three_runs_deep(
    user_id: str, deals: str, workflow: RuleWorkflow
):
    """Stage runs A, whose run sets the score; score runs B, whose run sets the
    memo; memo runs C, whose run sets the stage again, which would run A."""
    await _add(user_id, "Annual plan", stage="Lead")
    for name, field in [("A", "stage"), ("B", "score"), ("C", "memo")]:
        await _rule(user_id, workflow, name, "field_changed", field=field, inputs={})
    writes = {"A": {"score": 1}, "B": {"memo": "x"}, "C": {"stage": "Lead"}}
    await _update(user_id, "Annual plan", stage="Closed won")

    ran: list[str] = []
    for _ in range(10):
        starts = await rule_dispatch.claim_rule_starts(now=NOW)
        if not starts:
            break
        for start in starts:
            name = await _rule_name(start)
            ran.append(name)
            run = await _start(start)
            await _update(user_id, "Annual plan", run=run, **writes[name])
            writes[name] = {k: _next(v) for k, v in writes[name].items()}

    assert ran == ["A", "B", "C"]


async def test_a_write_that_changes_nothing_fires_nothing(
    user_id: str, deals: str, workflow: RuleWorkflow
):
    await _add(user_id, "Annual plan", stage="Lead")
    await _rule(
        user_id, workflow, "On stage", "field_changed", field="stage", inputs={}
    )
    for _ in range(3):
        await db.write_rows(
            user_id,
            "Deals",
            [{"deal": "Annual plan", "stage": "Lead"}],
            writer=SYNC,
            match_on_key=True,
            organization_id=ORG,
        )

    assert await rule_dispatch.claim_rule_starts(now=NOW) == []


async def test_a_change_waiting_for_its_rule_outlasts_the_rows_history_cap(
    user_id: str,
    deals: str,
    workflow: RuleWorkflow,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(history, "MAX_CHANGES_PER_ROW", 3)
    await _add(user_id, "Annual plan", stage="Lead")
    await _rule(
        user_id, workflow, "Score it", "field_changed", field="stage", inputs={}
    )
    await _update(user_id, "Annual plan", stage="Closed won")
    for n in range(4):
        await _update(user_id, "Annual plan", memo=f"note {n}")

    assert len(await rule_dispatch.claim_rule_starts(now=NOW)) == 1


async def test_the_hourly_cap_pauses_the_rule_and_its_skipped_changes_never_run(
    user_id: str, deals: str, workflow: RuleWorkflow
):
    rule = await _rule(
        user_id, workflow, "Welcome", "row_added", inputs={"deal": "deal"}, hourly_cap=2
    )
    for n in range(3):
        await _add(user_id, f"Deal {n}")

    assert len(await rule_dispatch.claim_rule_starts(now=NOW)) == 2
    (paused,) = await rule_store.list_rules(user_id, deals, organization_id=ORG)
    assert paused.paused_reason == "Ran 2 times in an hour, its limit"
    assert (await _collection(deals)).activeRules == 0

    await _add(user_id, "Deal 3")
    await rule_store.update_rule(
        user_id, deals, rule.id, RuleUpdate(enabled=True), organization_id=ORG
    )
    assert (await _collection(deals)).activeRules == 1
    await _add(user_id, "Deal 4")
    # Two hours on the cap has room, so only the skip keeps Deal 2 and 3 out.
    (start,) = await rule_dispatch.claim_rule_starts(now=NOW + timedelta(hours=2))
    assert start.inputs == {"deal": "Deal 4"}


async def test_two_dispatchers_at_once_keep_a_rule_within_its_cap(
    user_id: str,
    deals: str,
    workflow: RuleWorkflow,
    monkeypatch: pytest.MonkeyPatch,
):
    # Changes other tests left flagged would take this test's batch slots.
    while await rule_dispatch.claim_rule_starts(now=NOW):
        pass
    await _rule(user_id, workflow, "Welcome", "row_added", inputs={}, hourly_cap=2)
    for n in range(4):
        await _add(user_id, f"Deal {n}")
    real = rule_dispatch._claim
    second: list[asyncio.Task[list[RuleStart]]] = []

    async def claim_then_start_another_dispatcher(tx: Any, *args: Any):
        found = await real(tx, *args)
        if not second:
            # This dispatcher has claimed a fire and not committed it.
            (me,) = await query_raw_with_schema(
                "SELECT pg_backend_pid() AS pid", client=tx
            )
            # Room for all four: past the two this one holds, it claims the other
            # two and so reaches the owner's lock.
            second.append(
                asyncio.create_task(rule_dispatch.claim_rule_starts(limit=4, now=NOW))
            )
            await asyncio.wait_for(_blocked_by(me["pid"], second[0]), timeout=10)
        return found

    monkeypatch.setattr(rule_dispatch, "_claim", claim_then_start_another_dispatcher)
    try:
        first = await rule_dispatch.claim_rule_starts(limit=2, now=NOW)
        later = await asyncio.wait_for(second[0], timeout=10)
    finally:
        await _ended(second)

    assert len(first) + len(later) == 2


async def test_a_change_another_dispatcher_claimed_meanwhile_is_not_handled_again(
    user_id: str,
    deals: str,
    workflow: RuleWorkflow,
    monkeypatch: pytest.MonkeyPatch,
):
    """The second dispatcher reads the change as still flagged, then reaches its
    row once the first has committed; handling it again would count the first's
    run against a rule exactly at its cap and pause it."""
    while await rule_dispatch.claim_rule_starts(now=NOW):
        pass
    await _rule(user_id, workflow, "Welcome", "row_added", inputs={}, hourly_cap=1)
    await _add(user_id, "Deal 0")
    real_claim, real_query = rule_dispatch._claim, rule_dispatch.query_raw_with_schema
    flagged = 'WHERE "ruleCheck") flagged'
    second: list[asyncio.Task[list[RuleStart]]] = []

    async def waiting_for_the_first(sql: str, *args: Any, **kwargs: Any) -> Any:
        # Past its snapshot, it waits on a lock the first holds until it commits.
        if flagged in sql:
            wait = "pg_advisory_xact_lock_shared(4242)::text = ''"
            sql = sql.replace(flagged, f'WHERE "ruleCheck" AND {wait}) flagged')
        return await real_query(sql, *args, **kwargs)

    async def claim_then_start_another_dispatcher(tx: Any, *args: Any):
        found = await real_claim(tx, *args)
        if not second:
            await tx.execute_raw("SELECT pg_advisory_xact_lock(4242)")
            (me,) = await real_query("SELECT pg_backend_pid() AS pid", client=tx)
            monkeypatch.setattr(
                rule_dispatch, "query_raw_with_schema", waiting_for_the_first
            )
            second.append(asyncio.create_task(rule_dispatch.claim_rule_starts(now=NOW)))
            await asyncio.wait_for(_blocked_by(me["pid"], second[0]), timeout=10)
        return found

    monkeypatch.setattr(rule_dispatch, "_claim", claim_then_start_another_dispatcher)
    try:
        first = await rule_dispatch.claim_rule_starts(now=NOW)
        later = await asyncio.wait_for(second[0], timeout=10)
    finally:
        await _ended(second)

    assert (len(first), later) == (1, [])
    (rule,) = await rule_store.list_rules(user_id, deals, organization_id=ORG)
    assert rule.paused_reason is None


async def test_a_rule_pausing_while_another_is_switched_on_leaves_that_one_listening(
    user_id: str,
    deals: str,
    workflow: RuleWorkflow,
    monkeypatch: pytest.MonkeyPatch,
):
    while await rule_dispatch.claim_rule_starts(now=NOW):
        pass
    off = await _rule(
        user_id, workflow, "Score it", "field_changed", field="stage", inputs={}
    )
    await rule_store.update_rule(
        user_id, deals, off.id, RuleUpdate(enabled=False), organization_id=ORG
    )
    await _rule(user_id, workflow, "Welcome", "row_added", inputs={}, hourly_cap=1)
    await _add(user_id, "Deal 0")
    assert len(await rule_dispatch.claim_rule_starts(now=NOW)) == 1
    await _add(user_id, "Deal 1")
    real = rules.refresh_active
    pausing: list[asyncio.Task[list[RuleStart]]] = []

    async def recount_then_let_welcome_pause(tx: Any, collection_id: str) -> None:
        await real(tx, collection_id)
        if pausing:
            return
        # Score it is switched on, not yet committed, when Welcome hits its cap.
        (me,) = await query_raw_with_schema("SELECT pg_backend_pid() AS pid", client=tx)
        pausing.append(asyncio.create_task(rule_dispatch.claim_rule_starts(now=NOW)))
        await asyncio.wait_for(_blocked_by(me["pid"], pausing[0]), timeout=10)

    monkeypatch.setattr(rules, "refresh_active", recount_then_let_welcome_pause)
    try:
        await rule_store.update_rule(
            user_id, deals, off.id, RuleUpdate(enabled=True), organization_id=ORG
        )
        paused = await asyncio.wait_for(pausing[0], timeout=10)
    finally:
        await _ended(pausing)

    assert paused == []
    assert (await _collection(deals)).activeRules == 1


async def test_five_failed_starts_in_a_row_pause_the_rule(
    user_id: str, deals: str, workflow: RuleWorkflow
):
    await _rule(user_id, workflow, "Welcome", "row_added", inputs={})
    for n in range(6):
        await _add(user_id, f"Deal {n}")

    starts = await rule_dispatch.claim_rule_starts(now=NOW)
    assert len(starts) == 6
    for start in starts[:4]:
        await rule_dispatch.rule_start_failed(start.fire_id, "No credits left")
    # The client retries a call whose answer was lost after it committed.
    await rule_dispatch.rule_start_failed(starts[3].fire_id, "No credits left")
    (rule,) = await rule_store.list_rules(user_id, deals, organization_id=ORG)
    assert rule.paused_reason is None
    # A start skipped while the rule's expert is paused is no failure of its own.
    await rule_dispatch.rule_start_failed(starts[4].fire_id, "Paused", counted=False)
    (rule,) = await rule_store.list_rules(user_id, deals, organization_id=ORG)
    assert rule.paused_reason is None
    await rule_dispatch.rule_start_failed(starts[5].fire_id, "No credits left")

    (rule,) = await rule_store.list_rules(user_id, deals, organization_id=ORG)
    assert rule.paused_reason == "Couldn't start 5 times in a row: No credits left"


async def test_a_held_value_fires_only_once_the_owner_accepts_it(
    user_id: str, deals: str, workflow: RuleWorkflow
):
    await _add(user_id, "Annual plan", stage="Lead")
    await _rule(
        user_id,
        workflow,
        "Won",
        "field_set_to",
        field="stage",
        value="closed won",
        inputs={"deal": "deal", "stage": "stage"},
    )
    row = await db.get_row(user_id, deals, key="Annual plan", organization_id=ORG)
    assert row is not None
    edited = await db.edit_row(
        user_id,
        deals,
        row.id,
        {"stage": "Lead", "memo": "mine"},
        based_on=row.revision,
        organization_id=ORG,
    )
    await _update(user_id, "Annual plan", stage="Closed won")
    held = await db.get_row(user_id, deals, row_id=row.id, organization_id=ORG)
    assert held is not None and held.pending == {"stage": "Closed won"}
    assert edited.revision < held.revision
    assert await rule_dispatch.claim_rule_starts(now=NOW) == []

    await db.accept_pending_values(
        user_id,
        deals,
        row.id,
        ["stage"],
        based_on=held.revision,
        organization_id=ORG,
    )
    (start,) = await rule_dispatch.claim_rule_starts(now=NOW)
    assert start.inputs == {"deal": "Annual plan", "stage": "Closed won"}


@pytest.mark.parametrize(
    "left, reason",
    [
        (
            "organization",
            "Its creator can no longer run workflows where the collection is",
        ),
        ("collection", "The collection belongs to someone else now"),
    ],
)
async def test_a_rule_pauses_rather_than_runs_once_its_creator_has_left(
    user_id: str, deals: str, workflow: RuleWorkflow, left: str, reason: str
):
    await _rule(user_id, workflow, "Welcome", "row_added", inputs={"deal": "deal"})
    await _add(user_id, "Annual plan", stage="Lead")
    if left == "organization":
        await OrgMember.prisma().delete_many(where={"orgId": ORG, "userId": user_id})
    else:
        await Collection.prisma().update(
            where={"id": deals}, data={"userId": await _user()}
        )

    starts = await rule_dispatch.claim_rule_starts(now=NOW)

    paused = await CollectionRule.prisma().find_first(where={"collectionId": deals})
    assert starts == []
    assert paused is not None and paused.pausedReason == reason


async def test_a_started_run_shows_on_the_rows_history(
    user_id: str, deals: str, workflow: RuleWorkflow
):
    await _rule(user_id, workflow, "Welcome", "row_added", inputs={})
    await _add(user_id, "Annual plan")
    (start,) = await rule_dispatch.claim_rule_starts(now=NOW)
    run = await _start(start)
    # The client retries a call whose answer was lost after it committed.
    await rule_dispatch.rule_started(start.fire_id, run)

    row = await db.get_row(user_id, deals, key="Annual plan", organization_id=ORG)
    assert row is not None
    ran, created = await db.row_history(user_id, deals, row.id, organization_id=ORG)
    assert (ran.kind, created.kind) == ("rule_ran", "created")
    assert ran.ran is not None
    assert (ran.ran.rule, ran.ran.workflow, ran.ran.run_id) == (
        "Welcome",
        "Send welcome pack",
        run,
    )


async def test_a_rule_is_checked_against_the_collection_and_the_workflow(
    user_id: str, deals: str, workflow: RuleWorkflow
):
    refusals = [
        ({"event": "field_changed", "field": "owner"}, "no field named 'owner'"),
        ({"event": "row_added", "inputs": {"region": "deal"}}, "no input named"),
        ({"event": "row_added", "inputs": {"stage": "stage"}}, "needs deal"),
        ({"event": "field_set_to", "field": "stage"}, "Say which value"),
        (
            {"event": "field_set_to", "field": "score", "value": "oops"},
            "'oops' is not a number",
        ),
    ]
    for args, match in refusals:
        spec = RuleSpec.model_validate(
            {"name": "Bad", "workflow": workflow.library_agent_id, **args}
        )
        with pytest.raises(CollectionError, match=match):
            await rule_store.set_rule(
                user_id, deals, spec, _requiring(workflow), organization_id=ORG
            )
    with pytest.raises(ValidationError, match="A rule needs a name"):
        RuleSpec(name="   ", event="row_added", workflow=workflow.library_agent_id)
    for n in range(5):
        await _rule(user_id, workflow, f"Rule {n}", "row_added", inputs={})
    with pytest.raises(CollectionError, match="5 rules"):
        await _rule(user_id, workflow, "Sixth", "row_added", inputs={})
    await _rule(user_id, workflow, "Rule 0", "row_added", inputs={"deal": "deal"})


async def test_a_rule_reads_a_time_in_the_owners_zone_as_a_row_write_does(
    server: SpinTestServer,
):
    user_id = await _user()
    # Before any read: the user lookup is cached for five minutes.
    await User.prisma().update(
        where={"id": user_id}, data={"timezone": "Europe/Amsterdam"}
    )
    await db.create_collection(
        user_id,
        "Deals",
        [
            FieldSpec(name="deal", type=TEXT),
            FieldSpec(name="call", type=FieldType.DATE),
        ],
        key_field="deal",
        writer=OWNER,
        organization_id=ORG,
    )
    workflow = await _workflow(user_id, "Call back")
    await _rule(
        user_id,
        workflow,
        "Call booked",
        "field_set_to",
        field="call",
        value="2026-12-14T09:00",
        inputs={"deal": "deal"},
    )
    await _add(user_id, "Annual plan")
    await _update(user_id, "Annual plan", call="2026-12-14T09:00")

    (start,) = await rule_dispatch.claim_rule_starts(now=NOW)
    assert await _rule_name(start) == "Call booked"


async def test_another_users_collection_takes_no_rule_from_them(
    user_id: str, deals: str, workflow: RuleWorkflow
):
    await _rule(user_id, workflow, "Welcome", "row_added", inputs={})
    stranger = await _user()
    theirs = await _workflow(stranger, "Their workflow")
    spec = RuleSpec(
        name="Mine now", event="row_added", workflow=theirs.library_agent_id
    )

    with pytest.raises(CollectionNotFoundError):
        await rule_store.set_rule(stranger, deals, spec, theirs, organization_id=ORG)
    with pytest.raises(CollectionNotFoundError):
        await rule_store.list_rules(stranger, deals, organization_id=ORG)
    with pytest.raises(CollectionNotFoundError):
        await rule_store.delete_rule(
            stranger, deals, name="Welcome", organization_id=ORG
        )
    assert [
        r.name for r in await rule_store.list_rules(user_id, deals, organization_id=ORG)
    ] == ["Welcome"]


async def test_an_edit_to_a_row_a_formula_reads_fires_the_formulas_rule(
    user_id: str, sized: str
):
    tidewell = await _company(user_id)
    await db.edit_row(
        user_id,
        sized,
        tidewell.id,
        {"employees": 45},
        based_on=tidewell.revision,
        organization_id=ORG,
    )

    (start,) = await rule_dispatch.claim_rule_starts(now=NOW)
    assert await _rule_name(start) == "Resize"


async def test_a_put_back_fires_no_rule_on_a_formula_that_reads_its_row(
    user_id: str, sized: str
):
    await db.update_row(
        user_id,
        "Companies",
        {"employees": 60},
        writer=SYNC,
        key="tidewell.com",
        organization_id=ORG,
    )
    assert len(await rule_dispatch.claim_rule_starts(now=NOW)) == 1
    tidewell = await _company(user_id)
    (change, *_) = await db.row_history(
        user_id, sized, tidewell.id, organization_id=ORG
    )

    await db.put_back_change(user_id, sized, change.id, organization_id=ORG)

    assert await _size(user_id, "Annual plan") == 40
    assert await rule_dispatch.claim_rule_starts(now=NOW) == []


async def test_a_restore_fires_no_rule_on_a_formula_that_reads_its_row(
    user_id: str, sized: str
):
    tidewell = await _company(user_id)
    await db.delete_rows(
        user_id, "Companies", keys=["tidewell.com"], writer=SYNC, organization_id=ORG
    )
    assert len(await rule_dispatch.claim_rule_starts(now=NOW)) == 1

    await db.restore_deleted(user_id, sized, tidewell.id, organization_id=ORG)

    assert await _size(user_id, "Annual plan") == 40
    assert await rule_dispatch.claim_rule_starts(now=NOW) == []


async def test_an_undo_fires_no_rule_on_a_formula_that_reads_its_rows(
    user_id: str, sized: str, workflow: RuleWorkflow
):
    await _add(user_id, "Pilot")
    run, _ = await _run(user_id, workflow)
    await db.update_row(
        user_id,
        "Companies",
        {"employees": 60},
        writer=SYNC,
        key="tidewell.com",
        run=run,
        organization_id=ORG,
    )
    await db.write_rows(
        user_id,
        "Companies",
        [{"domain": "oko.studio", "employees": 5, "deal": "Pilot"}],
        writer=SYNC,
        run=run,
        organization_id=ORG,
    )
    assert len(await rule_dispatch.claim_rule_starts(now=NOW)) == 2

    undone = await db.undo_run(user_id, run, organization_id=ORG)

    assert undone.deleted == 1
    assert await _size(user_id, "Annual plan") == 40
    assert await _size(user_id, "Pilot") == 0
    assert await rule_dispatch.claim_rule_starts(now=NOW) == []


@pytest.mark.parametrize(
    "read, waited, started_later",
    [
        # A real "off" checks off what it skips, so nothing replays.
        ((False, True), None, ["Renewal"]),
        # A read PostHog didn't answer is no "off": the change waits for its answer,
        # but no longer than a lost start is retried.
        ((False, False), None, ["Annual plan", "Renewal"]),
        (TimeoutError(), None, ["Annual plan", "Renewal"]),
        ((False, False), GIVE_UP_AFTER + timedelta(minutes=1), ["Renewal"]),
    ],
    ids=["off", "unanswered", "timed out", "unanswered past the window"],
)
async def test_a_rule_starts_nothing_while_its_owner_has_collections_off(
    user_id: str,
    deals: str,
    workflow: RuleWorkflow,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    read: tuple[bool, bool] | TimeoutError,
    waited: timedelta | None,
    started_later: list[str],
):
    await _rule(user_id, workflow, "Welcome", "row_added", inputs={"deal": "deal"})
    await _add(user_id, "Annual plan")

    async def collections_for(flag: Flag, owner: str) -> tuple[bool, bool]:
        if owner != user_id:
            return True, True
        if isinstance(read, TimeoutError):
            raise read
        return read

    off = AsyncMock(side_effect=collections_for)
    monkeypatch.setattr(rule_dispatch, "evaluate_feature_flag", off)
    now = datetime.now(UTC) + waited if waited else NOW
    skipped = await rule_dispatch.claim_rule_starts(now=now)
    monkeypatch.setattr(
        rule_dispatch, "evaluate_feature_flag", AsyncMock(return_value=(True, True))
    )
    await _add(user_id, "Renewal")
    later = await rule_dispatch.claim_rule_starts(now=NOW)

    assert [s for s in skipped if s.user_id == user_id] == []
    off.assert_any_await(Flag.COLLECTIONS, user_id)
    mine = [s.inputs["deal"] for s in later if s.user_id == user_id]
    assert mine == started_later
    dropped = [
        r
        for r in caplog.records
        if r.levelname == "ERROR" and r.__dict__.get("user_id") == user_id
    ]
    assert [r.__dict__["dropped_changes"] for r in dropped] == ([1] if waited else [])


async def test_a_row_whose_values_cant_be_read_fails_only_its_own_start(
    user_id: str, deals: str, workflow: RuleWorkflow, monkeypatch: pytest.MonkeyPatch
):
    while await rule_dispatch.claim_rule_starts(now=NOW):
        pass
    rule = await _rule(
        user_id, workflow, "Welcome", "row_added", inputs={"deal": "deal"}
    )
    await _add(user_id, "Annual plan")
    await _add(user_id, "Renewal")
    real = rule_dispatch._inputs

    async def unreadable(read: CollectionRule, row: Any) -> dict[str, Any]:
        if row.data.get("deal") == "Annual plan":
            raise ConnectionError("lost")
        return await real(read, row)

    monkeypatch.setattr(rule_dispatch, "_inputs", unreadable)
    starts = await rule_dispatch.claim_rule_starts(now=NOW)

    assert [s.inputs for s in starts] == [{"deal": "Renewal"}]
    failed = await CollectionRuleFire.prisma().find_many(
        where={"ruleId": rule.id, "status": "failed"}
    )
    assert [f.error for f in failed] == [rule_dispatch.UNREADABLE_ROW]


async def test_a_change_queued_before_its_field_is_renamed_still_runs_the_rule(
    user_id: str, deals: str, workflow: RuleWorkflow
):
    await _add(user_id, "Annual plan", stage="Lead")
    await _rule(
        user_id, workflow, "Score it", "field_changed", field="stage", inputs={}
    )
    await _update(user_id, "Annual plan", stage="Closed won")
    rename = SchemaChange(rename_fields=[FieldRename(field="stage", to="status")])
    await db.change_schema(user_id, "Deals", rename, writer=OWNER, organization_id=ORG)

    (start,) = await rule_dispatch.claim_rule_starts(now=NOW)
    assert await _rule_name(start) == "Score it"


async def test_removing_the_field_a_rule_watches_pauses_it_and_says_why(
    user_id: str, deals: str, workflow: RuleWorkflow
):
    score = await _rule(
        user_id, workflow, "Score it", "field_changed", field="stage", inputs={}
    )
    await _rule(user_id, workflow, "Welcome", "row_added", inputs={"stage": "stage"})
    await _rule(
        user_id,
        workflow,
        "Memo",
        "field_changed",
        field="memo",
        inputs={"deal": "deal"},
    )
    note = FieldSpec(name="note", type=TEXT)
    link = FieldSpec(name="deal", type=FieldType.LINK, target="Deals")
    await db.create_collection(
        user_id, "Notes", [note, link], writer=OWNER, organization_id=ORG
    )
    reads = RuleSpec(
        name="Follow up",
        event="row_added",
        workflow=workflow.library_agent_id,
        inputs={"stage": "deal.stage"},
    )
    follow_up = await rule_store.set_rule(
        user_id, "Notes", reads, workflow, organization_id=ORG
    )

    await db.change_schema(
        user_id,
        "Deals",
        SchemaChange(remove_fields=["Stage"]),
        writer=OWNER,
        organization_id=ORG,
    )

    paused = {
        r.name: r.paused_reason
        for collection in (deals, "Notes")
        for r in await rule_store.list_rules(user_id, collection, organization_id=ORG)
    }
    assert paused == {
        "Score it": "Its field 'stage' was removed",
        "Welcome": "Its field 'stage' was removed",
        "Memo": None,
        "Follow up": "Its field 'deal.stage' was removed",
    }
    assert (await _collection(deals)).activeRules == 1
    on = RuleUpdate(enabled=True)
    still = await rule_store.update_rule(
        user_id, deals, score.id, on, organization_id=ORG
    )
    assert still.paused_reason == "Its field 'stage' was removed"
    linked = await rule_store.update_rule(
        user_id, "Notes", follow_up.id, on, organization_id=ORG
    )
    assert linked.paused_reason == "Its field 'deal.stage' was removed"
    back = SchemaChange(add_fields=[FieldSpec(name="stage", type=SELECT)])
    await db.change_schema(user_id, "Deals", back, writer=OWNER, organization_id=ORG)
    resumed = await rule_store.update_rule(
        user_id, deals, score.id, on, organization_id=ORG
    )
    assert resumed.paused_reason is None
    relinked = await rule_store.update_rule(
        user_id, "Notes", follow_up.id, on, organization_id=ORG
    )
    assert relinked.paused_reason is None


async def test_a_workflow_otto_starts_in_a_rules_run_keeps_the_rules_depth(
    user_id: str, deals: str, workflow: RuleWorkflow
):
    """Rule A runs W; W's AutoPilot step has Otto run W2, which writes A's field."""
    await _add(user_id, "Annual plan", stage="Lead")
    rule = await _rule(
        user_id, workflow, "Score it", "field_changed", field="stage", inputs={}
    )
    await _update(user_id, "Annual plan", stage="Closed won")
    (start,) = await rule_dispatch.claim_rule_starts(now=NOW)
    step = await _chat(user_id, run=await _start(start))
    from_step, _ = await _run(user_id, workflow, otto_chat=step)
    await _update(user_id, "Annual plan", run=from_step, stage="Lead")

    assert await rule_dispatch.claim_rule_starts(now=NOW) == []
    (traced,) = await CollectionRowChange.prisma().find_many(
        where={"collectionId": deals, "kind": "changed", "causeRuleId": rule.id}
    )
    assert (traced.depth, traced.runId) == (1, from_step)

    # A workflow Otto starts from a chat nobody's rule runs fires A as before.
    from_chat, _ = await _run(
        user_id, workflow, otto_chat=await _chat(user_id, run=None)
    )
    await _update(user_id, "Annual plan", run=from_chat, stage="Closed won")
    assert len(await rule_dispatch.claim_rule_starts(now=NOW)) == 1


async def test_deleting_a_rule_by_id_leaves_a_rule_named_with_that_id(
    user_id: str, deals: str, workflow: RuleWorkflow
):
    doomed = await _rule(user_id, workflow, "Welcome", "row_added", inputs={})
    await _rule(user_id, workflow, doomed.id, "row_added", inputs={})

    assert await rule_store.delete_rule(
        user_id, deals, rule_id=doomed.id, organization_id=ORG
    )
    assert [
        r.name for r in await rule_store.list_rules(user_id, deals, organization_id=ORG)
    ] == [doomed.id]


async def test_a_collection_named_like_another_ones_id_does_not_answer_for_it(
    user_id: str, deals: str, workflow: RuleWorkflow
):
    await _rule(user_id, workflow, "Welcome", "row_added", inputs={})
    await db.create_collection(
        user_id,
        deals,
        [FieldSpec(name="deal", type=TEXT)],
        writer=OWNER,
        organization_id=ORG,
    )
    # Rewritten, so Deals' row now sits after its namesake's in the table.
    await Collection.prisma().update(where={"id": deals}, data={"revision": 1})

    assert [
        r.name for r in await rule_store.list_rules(user_id, deals, organization_id=ORG)
    ] == ["Welcome"]


async def test_a_rule_finds_its_collection_by_a_respaced_name(
    user_id: str, workflow: RuleWorkflow
):
    leads = [FieldSpec(name="lead", type=TEXT)]
    await db.create_collection(
        user_id, "Open Leads", leads, writer=OWNER, organization_id=ORG
    )
    spec = RuleSpec(
        name="Welcome", event="row_added", workflow=workflow.library_agent_id
    )

    await rule_store.set_rule(
        user_id, "open  leads", spec, workflow, organization_id=ORG
    )

    named = await rule_store.list_rules(user_id, "Open  Leads", organization_id=ORG)
    assert [r.name for r in named] == ["Welcome"]


@pytest.mark.parametrize("kept", [True, False], ids=["kept", "removed from it"])
async def test_an_experts_rule_runs_as_the_expert_while_it_has_the_workflow(
    user_id: str, deals: str, workflow: RuleWorkflow, kept: bool
):
    expert = await Expert.prisma().create(
        data={
            "ownerUserId": user_id,
            "name": "Scout",
            "role": "Sales",
            "identity": "Chases deals.",
        }
    )
    spec = RuleSpec(
        name="Welcome", event="row_added", workflow=workflow.library_agent_id
    )
    installed = await ExpertWorkflow.prisma().create(
        data={"expertId": expert.id, "libraryAgentId": workflow.library_agent_id}
    )
    await rule_store.set_rule(
        user_id,
        "Deals",
        spec,
        workflow.model_copy(update={"expert_id": expert.id}),
        organization_id=ORG,
    )
    if not kept:
        # As experts_db.remove_workflow takes it away.
        await ExpertWorkflow.prisma().delete(where={"id": installed.id})
    await _add(user_id, "Annual plan")

    starts = await rule_dispatch.claim_rule_starts(now=NOW)
    (rule,) = await rule_store.list_rules(user_id, deals, organization_id=ORG)
    assert [s.expert_id for s in starts] == ([expert.id] if kept else [])
    assert rule.paused_reason == (None if kept else rule_dispatch.UNINSTALLED)


async def _rule(
    user_id: str,
    workflow: RuleWorkflow,
    name: str,
    event: str,
    *,
    field: str | None = None,
    value: str | None = None,
    inputs: dict[str, str],
    hourly_cap: int = 60,
):
    spec = RuleSpec.model_validate(
        {
            "name": name,
            "event": event,
            "field": field,
            "value": value,
            "workflow": workflow.library_agent_id,
            "inputs": inputs,
            "hourly_cap": hourly_cap,
        }
    )
    return await rule_store.set_rule(
        user_id, "Deals", spec, workflow, organization_id=ORG
    )


async def _run(
    user_id: str, workflow: RuleWorkflow, otto_chat: str | None = None
) -> tuple[str, str]:
    """A run of *workflow* nobody's rule started, or that Otto started from
    *otto_chat* as run_agent stores one, and the workflow's graph."""
    agent = await LibraryAgent.prisma().find_unique(
        where={"id": workflow.library_agent_id}
    )
    assert agent is not None
    started = {"triggerSource": COPILOT_TRIGGER, "triggerRef": otto_chat}
    run = await AgentGraphExecution.prisma().create(
        data={
            "agentGraphId": agent.agentGraphId,
            "agentGraphVersion": 1,
            "userId": user_id,
            **(started if otto_chat else {}),
        }
    )
    return run.id, agent.agentGraphId


async def _org_holding(workflow: RuleWorkflow) -> tuple[str, str]:
    """An organization and team of literal ids that *workflow*'s library entry is in."""
    org, team = f"rule-org-{uuid.uuid4().hex[:8]}", f"rule-team-{uuid.uuid4().hex[:8]}"
    await Organization.prisma().create(
        data={"id": org, "name": "Rule org", "slug": org, "isPersonal": False}
    )
    await Team.prisma().create(
        data={"id": team, "name": "General", "orgId": org, "isDefault": True}
    )
    await LibraryAgent.prisma().update(
        where={"id": workflow.library_agent_id},
        data={"organizationId": org, "teamId": team},
    )
    return org, team


async def _started_with(start: RuleStart) -> dict[str, Any]:
    """What the scheduler passes to add_graph_execution for *start*."""
    add = AsyncMock(return_value=SimpleNamespace(id="run-1"))
    rpc = MagicMock(rule_started=AsyncMock(), rule_start_failed=AsyncMock())
    with (
        patch.object(collection_rules.execution_utils, "add_graph_execution", add),
        patch.object(
            collection_rules, "get_database_manager_async_client", return_value=rpc
        ),
    ):
        await collection_rules._start(start)
    return add.await_args.kwargs


async def _add(user_id: str, deal: str, **values: object) -> None:
    await db.write_rows(
        user_id, "Deals", [{"deal": deal, **values}], writer=SYNC, organization_id=ORG
    )


async def _update(
    user_id: str, deal: str, *, run: str | None = None, **values: object
) -> None:
    await db.update_row(
        user_id, "Deals", values, writer=SYNC, key=deal, run=run, organization_id=ORG
    )


async def _start(start: RuleStart) -> str:
    """Stand in for the scheduler: the run row add_graph_execution writes, then
    the dispatcher told it started."""
    run = await AgentGraphExecution.prisma().create(
        data={
            "agentGraphId": start.graph_id,
            "agentGraphVersion": start.graph_version,
            "userId": start.user_id,
            "triggerSource": RULE_TRIGGER,
            "triggerRef": start.fire_id,
        }
    )
    await rule_dispatch.rule_started(start.fire_id, run.id)
    return run.id


async def _child(run: str) -> str:
    """A sub-workflow's run of *run*, stored as AgentExecutorBlock stores one."""
    parent = await AgentGraphExecution.prisma().find_unique(where={"id": run})
    assert parent is not None
    child = await AgentGraphExecution.prisma().create(
        data={
            "agentGraphId": parent.agentGraphId,
            "agentGraphVersion": parent.agentGraphVersion,
            "userId": parent.userId,
            "triggerSource": "subgraph",
            "triggerRef": run,
        }
    )
    return child.id


async def _chat(
    user_id: str,
    *,
    run: str | None,
    sequence: int = 0,
    sent_from: str | None = None,
    delegated_by: str | None = None,
    stage: str | None = "child",
) -> str:
    """A chat whose latest turn runs inside *run*, as an AutoPilot step's does,
    that another chat *sent_from* sent, as run_sub_session's does, or that
    *delegated_by* started, as start_background_subtask makes one, its turn
    stamped *stage*."""
    delegated = {"delegated_by_session_id": delegated_by} if delegated_by else {}
    chat = await ChatSession.prisma().create(
        data={"userId": user_id, "metadata": SafeJson(delegated)}
    )
    metadata = {TURN_RUN_KEY: run} if run else {}
    if sent_from:
        metadata[SENT_FROM_KEY] = sent_from
    if delegated_by and stage:
        metadata[BACKGROUND_STAGE_KEY] = stage
    await ChatMessage.prisma().create(
        data={
            "sessionId": chat.id,
            "role": "user",
            "sequence": sequence,
            "content": "Keep the deals moving.",
            **({"metadata": SafeJson(metadata)} if metadata else {}),
        }
    )
    return chat.id


async def _company(user_id: str):
    row = await db.get_row(
        user_id, "Companies", key="tidewell.com", organization_id=ORG
    )
    assert row is not None
    return row


async def _size(user_id: str, deal: str) -> object:
    row = await db.get_row(user_id, "Deals", key=deal, organization_id=ORG)
    assert row is not None
    return row.values.get("size")


async def _followed_up(chat: str) -> str:
    """*chat* with a finished background subtask's report as its latest turn, as
    background_task_db appends one."""
    # rules.py reads copilot's stage by value; a rename there must fail here.
    assert {rules.CHILD, rules.FOLLOW_UP} <= set(get_args(BackgroundStage))
    followup = {BACKGROUND_TASK_KEY: "task-1", BACKGROUND_STAGE_KEY: "followup"}
    await ChatMessage.prisma().create(
        data={
            "sessionId": chat,
            "role": "user",
            "sequence": 1,
            "content": "Background subtask completed.",
            "metadata": SafeJson(followup),
        }
    )
    return chat


async def _rule_name(start: RuleStart) -> str:
    rules = await rule_store.list_rules(start.user_id, "Deals", organization_id=ORG)
    return next(r.name for r in rules if r.id == start.rule_id)


async def _workflow(user_id: str, name: str) -> RuleWorkflow:
    graph = await AgentGraph.prisma().create(
        data={"id": str(uuid.uuid4()), "version": 1, "userId": user_id, "name": name}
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
        name=name,
        input_names=["deal", "stage"],
        required_inputs=[],
    )


async def _ended(tasks: list[asyncio.Task[Any]]) -> None:
    """End every task a race test started, so a failed run leaves none behind
    to change the database under the next test."""
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


async def _blocked_by(pid: int, task: asyncio.Task[Any]) -> None:
    """Returns once some session waits on *pid*'s locks, or *task* has ended."""
    while not task.done() and not await query_raw_with_schema(
        "SELECT 1 FROM pg_stat_activity WHERE $1::int = ANY(pg_blocking_pids(pid))",
        pid,
    ):
        await asyncio.sleep(0.02)


def _requiring(workflow: RuleWorkflow) -> RuleWorkflow:
    return workflow.model_copy(update={"required_inputs": ["deal"]})


async def _collection(collection_id: str) -> Collection:
    found = await Collection.prisma().find_unique(where={"id": collection_id})
    assert found is not None
    return found


def _next(value: object) -> object:
    if isinstance(value, int):
        return value + 1
    return {"Lead": "Closed won", "Closed won": "Lead"}.get(str(value), f"{value}x")


async def _user() -> str:
    user = await get_or_create_user(
        {
            "sub": str(uuid.uuid4()),
            "email": f"rules-{uuid.uuid4().hex[:8]}@example.com",
            "name": "Ines",
        }
    )
    await join_org(user.id, ORG)
    return user.id
