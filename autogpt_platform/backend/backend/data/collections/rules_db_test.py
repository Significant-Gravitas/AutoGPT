"""Rules against a real Postgres: what fires, what fires once, and what stops a
rule. A rule's run is stood in for by an execution row carrying the rule's
trigger, which is all the store reads to know a write came from that run."""

import asyncio
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from prisma.models import (
    AgentGraph,
    AgentGraphExecution,
    ChatMessage,
    ChatSession,
    Collection,
    CollectionRowChange,
    LibraryAgent,
)

from backend.data.db import query_raw_with_schema
from backend.data.user import get_or_create_user
from backend.util.json import SafeJson
from backend.util.test import SpinTestServer

from . import db, history, rule_dispatch, rule_store, rules
from .model import (
    OTTO,
    CollectionError,
    CollectionNotFoundError,
    FieldSpec,
    FieldType,
    workflow_writer,
)
from .rule_model import RuleSpec, RuleStart, RuleUpdate, RuleWorkflow
from .rules import RULE_TRIGGER, SENT_FROM_KEY, TURN_RUN_KEY
from .schema import SchemaChange

pytestmark = pytest.mark.asyncio(loop_scope="session")

SYNC = workflow_writer("graph-crm-sync")
NOW = datetime(2026, 11, 28, 12, 30, tzinfo=UTC)
TEXT, NUMBER, SELECT = FieldType.TEXT, FieldType.NUMBER, FieldType.SELECT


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
    )
    return created.id


@pytest.fixture
async def workflow(user_id: str) -> RuleWorkflow:
    return await _workflow(user_id, "Send welcome pack")


@pytest.fixture
async def sized(user_id: str, deals: str, workflow: RuleWorkflow) -> str:
    """Companies; each deal's size read from its company, a rule on that size,
    and Annual plan at tidewell.com. Returns the Companies collection's id."""
    companies = await db.create_collection(
        user_id,
        "Companies",
        [FieldSpec(name="domain", type=TEXT), FieldSpec(name="employees", type=NUMBER)],
        key_field="domain",
    )
    await db.change_schema(
        user_id,
        deals,
        SchemaChange(
            add_fields=[
                FieldSpec(name="company", type=FieldType.LINK, target="Companies"),
                FieldSpec(name="size", type=NUMBER, formula="company.employees"),
            ]
        ),
    )
    await db.write_rows(
        user_id,
        "Companies",
        [{"domain": "tidewell.com", "employees": 40}],
        writer=SYNC,
    )
    await _add(user_id, "Annual plan", company="tidewell.com")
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
        )

    assert fired == 1


async def test_a_sub_session_otto_opens_in_a_rules_run_never_fires_it_again(
    user_id: str, deals: str, workflow: RuleWorkflow
):
    """The sub's turn names only the chat that sent it, whose turn names the run."""
    await _add(user_id, "Annual plan", stage="Lead")
    rule = await _rule(
        user_id, workflow, "Score it", "field_changed", field="stage", inputs={}
    )
    await _update(user_id, "Annual plan", stage="Closed won")

    (start,) = await rule_dispatch.claim_rule_starts(now=NOW)
    run = await _start(start)
    sub = await _chat(user_id, run=None, sent_from=await _chat(user_id, run=run))
    await db.update_row(
        user_id, "Deals", {"stage": "Lead"}, writer=OTTO, key="Annual plan", session=sub
    )

    assert await rule_dispatch.claim_rule_starts(now=NOW) == []
    (traced,) = await CollectionRowChange.prisma().find_many(
        where={"collectionId": deals, "kind": "changed", "causeRuleId": rule.id}
    )
    assert (traced.runId, traced.sessionId) == (run, sub)


async def test_a_chats_write_with_no_run_behind_it_fires_rules_as_before(
    user_id: str, deals: str, workflow: RuleWorkflow
):
    await _add(user_id, "Annual plan", stage="Lead")
    await _rule(
        user_id, workflow, "Score it", "field_changed", field="stage", inputs={}
    )
    plain = await _chat(user_id, run=None)
    # Another chat's newer turn runs inside a run; it is not this chat's.
    await _chat(user_id, run=(await _run(user_id, workflow))[0], sequence=1)

    await db.update_row(
        user_id,
        "Deals",
        {"stage": "Closed won"},
        writer=OTTO,
        key="Annual plan",
        session=plain,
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
        user_id, "Deals", [{"deal": "Annual plan"}], writer=writer, run=run
    )
    await db.update_row(
        user_id, "Deals", {"stage": "Lead"}, writer=writer, key="Annual plan", run=run
    )
    row = await db.get_row(user_id, deals, key="Annual plan")
    assert row is not None
    history = await db.row_history(user_id, deals, row.id)
    await db.delete_rows(user_id, "Deals", keys=["Annual plan"], writer=writer, run=run)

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
    row = await db.get_row(user_id, deals, key="Annual plan")
    assert row is not None
    await db.edit_row(user_id, deals, row.id, {"score": 20}, based_on=row.revision)

    await db.update_row(
        user_id, "Deals", {"score": 30}, writer=inner, key="Annual plan", run=run
    )

    held = await db.get_row(user_id, deals, key="Annual plan")
    assert held is not None
    where = held.pending_from["score"]
    assert (where.writer, where.run_id, where.library_agent_id) == (
        inner,
        run,
        workflow.library_agent_id,
    )
    newest = (await db.row_history(user_id, deals, row.id))[0]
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
        user_id, "Deals", [{"deal": "Annual plan"}], writer=SYNC, run=theirs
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
    (paused,) = await rule_store.list_rules(user_id, deals)
    assert paused.paused_reason == "Ran 2 times in an hour, its limit"
    assert (await _collection(deals)).activeRules == 0

    await _add(user_id, "Deal 3")
    await rule_store.update_rule(user_id, deals, rule.id, RuleUpdate(enabled=True))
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
            second.append(
                asyncio.create_task(rule_dispatch.claim_rule_starts(limit=2, now=NOW))
            )
            await asyncio.wait_for(_blocked_by(me["pid"], second[0]), timeout=10)
        return found

    monkeypatch.setattr(rule_dispatch, "_claim", claim_then_start_another_dispatcher)
    first = await rule_dispatch.claim_rule_starts(limit=2, now=NOW)
    later = await asyncio.wait_for(second[0], timeout=10)

    assert len(first) + len(later) == 2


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
    await rule_store.update_rule(user_id, deals, off.id, RuleUpdate(enabled=False))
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
    await rule_store.update_rule(user_id, deals, off.id, RuleUpdate(enabled=True))

    assert await asyncio.wait_for(pausing[0], timeout=10) == []
    assert (await _collection(deals)).activeRules == 1


async def test_five_failed_starts_in_a_row_pause_the_rule(
    user_id: str, deals: str, workflow: RuleWorkflow
):
    await _rule(user_id, workflow, "Welcome", "row_added", inputs={})
    for n in range(5):
        await _add(user_id, f"Deal {n}")

    starts = await rule_dispatch.claim_rule_starts(now=NOW)
    assert len(starts) == 5
    for start in starts[:4]:
        await rule_dispatch.rule_start_failed(start.fire_id, "No credits left")
    # The client retries a call whose answer was lost after it committed.
    await rule_dispatch.rule_start_failed(starts[3].fire_id, "No credits left")
    (rule,) = await rule_store.list_rules(user_id, deals)
    assert rule.paused_reason is None
    await rule_dispatch.rule_start_failed(starts[4].fire_id, "No credits left")

    (rule,) = await rule_store.list_rules(user_id, deals)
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
    row = await db.get_row(user_id, deals, key="Annual plan")
    assert row is not None
    edited = await db.edit_row(
        user_id, deals, row.id, {"stage": "Lead", "memo": "mine"}, based_on=row.revision
    )
    await _update(user_id, "Annual plan", stage="Closed won")
    held = await db.get_row(user_id, deals, row_id=row.id)
    assert held is not None and held.pending == {"stage": "Closed won"}
    assert edited.revision < held.revision
    assert await rule_dispatch.claim_rule_starts(now=NOW) == []

    await db.accept_pending_values(
        user_id, deals, row.id, ["stage"], based_on=held.revision
    )
    (start,) = await rule_dispatch.claim_rule_starts(now=NOW)
    assert start.inputs == {"deal": "Annual plan", "stage": "Closed won"}


async def test_a_started_run_shows_on_the_rows_history(
    user_id: str, deals: str, workflow: RuleWorkflow
):
    await _rule(user_id, workflow, "Welcome", "row_added", inputs={})
    await _add(user_id, "Annual plan")
    (start,) = await rule_dispatch.claim_rule_starts(now=NOW)
    run = await _start(start)

    row = await db.get_row(user_id, deals, key="Annual plan")
    assert row is not None
    ran, created = await db.row_history(user_id, deals, row.id)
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
            await rule_store.set_rule(user_id, deals, spec, _requiring(workflow))
    for n in range(5):
        await _rule(user_id, workflow, f"Rule {n}", "row_added", inputs={})
    with pytest.raises(CollectionError, match="5 rules"):
        await _rule(user_id, workflow, "Sixth", "row_added", inputs={})
    await _rule(user_id, workflow, "Rule 0", "row_added", inputs={"deal": "deal"})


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
        await rule_store.set_rule(stranger, deals, spec, theirs)
    with pytest.raises(CollectionNotFoundError):
        await rule_store.list_rules(stranger, deals)
    with pytest.raises(CollectionNotFoundError):
        await rule_store.delete_rule(stranger, deals, "Welcome")
    assert [r.name for r in await rule_store.list_rules(user_id, deals)] == ["Welcome"]


async def test_an_edit_to_a_row_a_formula_reads_fires_the_formulas_rule(
    user_id: str, sized: str
):
    tidewell = await _company(user_id)
    await db.edit_row(
        user_id, sized, tidewell.id, {"employees": 45}, based_on=tidewell.revision
    )

    (start,) = await rule_dispatch.claim_rule_starts(now=NOW)
    assert await _rule_name(start) == "Resize"


async def test_a_put_back_fires_no_rule_on_a_formula_that_reads_its_row(
    user_id: str, sized: str
):
    await db.update_row(
        user_id, "Companies", {"employees": 60}, writer=SYNC, key="tidewell.com"
    )
    assert len(await rule_dispatch.claim_rule_starts(now=NOW)) == 1
    tidewell = await _company(user_id)
    (change, *_) = await db.row_history(user_id, sized, tidewell.id)

    await db.put_back_change(user_id, sized, change.id)

    assert await _size(user_id, "Annual plan") == 40
    assert await rule_dispatch.claim_rule_starts(now=NOW) == []


async def test_a_restore_fires_no_rule_on_a_formula_that_reads_its_row(
    user_id: str, sized: str
):
    tidewell = await _company(user_id)
    await db.delete_rows(user_id, "Companies", keys=["tidewell.com"], writer=SYNC)
    assert len(await rule_dispatch.claim_rule_starts(now=NOW)) == 1

    await db.restore_deleted(user_id, sized, tidewell.id)

    assert await _size(user_id, "Annual plan") == 40
    assert await rule_dispatch.claim_rule_starts(now=NOW) == []


async def test_an_undo_fires_no_rule_on_a_formula_that_reads_its_rows(
    user_id: str, sized: str, workflow: RuleWorkflow
):
    run, _ = await _run(user_id, workflow)
    await db.update_row(
        user_id,
        "Companies",
        {"employees": 60},
        writer=SYNC,
        key="tidewell.com",
        run=run,
    )
    await db.write_rows(
        user_id,
        "Companies",
        [{"domain": "oko.studio", "employees": 5}],
        writer=SYNC,
        run=run,
    )
    await _add(user_id, "Pilot", company="oko.studio")
    assert len(await rule_dispatch.claim_rule_starts(now=NOW)) == 1

    undone = await db.undo_run(user_id, run)

    assert undone.deleted == 1
    assert await _size(user_id, "Annual plan") == 40
    assert await _size(user_id, "Pilot") is None
    assert await rule_dispatch.claim_rule_starts(now=NOW) == []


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
    return await rule_store.set_rule(user_id, "Deals", spec, workflow)


async def _run(user_id: str, workflow: RuleWorkflow) -> tuple[str, str]:
    """A run of *workflow* nobody's rule started, and the workflow's graph."""
    agent = await LibraryAgent.prisma().find_unique(
        where={"id": workflow.library_agent_id}
    )
    assert agent is not None
    run = await AgentGraphExecution.prisma().create(
        data={
            "agentGraphId": agent.agentGraphId,
            "agentGraphVersion": 1,
            "userId": user_id,
        }
    )
    return run.id, agent.agentGraphId


async def _add(user_id: str, deal: str, **values: object) -> None:
    await db.write_rows(user_id, "Deals", [{"deal": deal, **values}], writer=SYNC)


async def _update(
    user_id: str, deal: str, *, run: str | None = None, **values: object
) -> None:
    await db.update_row(user_id, "Deals", values, writer=SYNC, key=deal, run=run)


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
    user_id: str, *, run: str | None, sequence: int = 0, sent_from: str | None = None
) -> str:
    """A chat whose latest turn runs inside *run*, as an AutoPilot step's does, or
    that another chat *sent_from* sent, as run_sub_session's does."""
    chat = await ChatSession.prisma().create(data={"userId": user_id})
    metadata = {TURN_RUN_KEY: run} if run else {}
    if sent_from:
        metadata[SENT_FROM_KEY] = sent_from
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
    row = await db.get_row(user_id, "Companies", key="tidewell.com")
    assert row is not None
    return row


async def _size(user_id: str, deal: str) -> object:
    row = await db.get_row(user_id, "Deals", key=deal)
    assert row is not None
    return row.values.get("size")


async def _rule_name(start: RuleStart) -> str:
    rules = await rule_store.list_rules(start.user_id, "Deals")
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
    return user.id
