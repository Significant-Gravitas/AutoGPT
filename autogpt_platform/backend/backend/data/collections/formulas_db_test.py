"""Formula fields against a real Postgres: worked out on every write and read
like any value, a parent's sum kept current by its children, a value read
through a link following that row, a changed formula recomputed in batches,
and the schema changes the formulas no longer fit refused."""

import asyncio
import uuid
from typing import Any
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

from backend.data.db import query_raw_with_schema
from backend.data.user import get_or_create_user
from backend.util.test import SpinTestServer

from . import computed, db, rule_dispatch, rule_store
from .fields import stored_fields
from .model import (
    OWNER,
    Aggregate,
    CollectionError,
    Condition,
    FieldSpec,
    FieldType,
    RowQuery,
    Sort,
    workflow_writer,
)
from .rule_model import RuleSpec, RuleWorkflow
from .schema import FieldRename, FormulaChange, SchemaChange, TypeChange

pytestmark = pytest.mark.asyncio(loop_scope="session")

SYNC = workflow_writer("graph-crm-sync")
TEXT, NUMBER, LINK = FieldType.TEXT, FieldType.NUMBER, FieldType.LINK


@pytest.fixture
async def user_id(server: SpinTestServer) -> str:
    user = await get_or_create_user(
        {
            "sub": str(uuid.uuid4()),
            "email": f"formulas-{uuid.uuid4().hex[:8]}@example.com",
            "name": "Ines",
        }
    )
    return user.id


@pytest.fixture
async def crm(user_id: str) -> dict[str, str]:
    """Companies, Deals linking to one, and Lines linking to a deal; Deals works
    out a weighted amount, a label from it, its lines' total and open count,
    and its company's size."""
    companies = await db.create_collection(
        user_id,
        "Companies",
        [FieldSpec(name="domain", type=TEXT), FieldSpec(name="employees", type=NUMBER)],
        key_field="domain",
        writer=OWNER,
    )
    deals = await db.create_collection(
        user_id,
        "Deals",
        [
            FieldSpec(name="deal", type=TEXT),
            FieldSpec(name="amount", type=NUMBER),
            FieldSpec(name="probability", type=NUMBER),
            FieldSpec(name="company", type=LINK, target="Companies"),
        ],
        key_field="deal",
        writer=OWNER,
    )
    lines = await db.create_collection(
        user_id,
        "Lines",
        [
            FieldSpec(name="line", type=TEXT),
            FieldSpec(name="amount", type=NUMBER),
            FieldSpec(name="open", type=FieldType.CHECKBOX),
            FieldSpec(name="deal", type=LINK, target="Deals"),
        ],
        key_field="line",
        writer=OWNER,
    )
    await db.change_schema(
        user_id,
        deals.id,
        SchemaChange(
            add_fields=[
                _formula("weighted", "amount * probability"),
                _formula("label", 'deal & ": " & weighted'),
                _formula("total", "sum(Lines.amount)"),
                _formula("open lines", "sum(Lines.open)"),
                _formula("size", "company.employees"),
            ]
        ),
        writer=OWNER,
    )
    await db.write_rows(
        user_id,
        "Companies",
        [{"domain": "tidewell.com", "employees": 40}, {"domain": "oko.studio"}],
        writer=SYNC,
    )
    return {"companies": companies.id, "deals": deals.id, "lines": lines.id}


async def test_a_rows_formulas_are_stored_on_write_and_read_like_any_value(
    user_id: str, crm: dict[str, str]
):
    await db.write_rows(
        user_id,
        "Deals",
        [
            {
                "deal": "Annual",
                "amount": 1000,
                "probability": 0.25,
                "company": "tidewell.com",
            },
            {"deal": "Pilot", "amount": 300, "probability": 0.5},
            {"deal": "Lost", "amount": 500},
        ],
        writer=SYNC,
    )

    annual = await _values(user_id, "Deals", "Annual")
    assert (annual["weighted"], annual["label"], annual["size"]) == (
        250,
        "Annual: 250",
        40,
    )
    assert (annual["total"], annual["open lines"]) == (0, 0)
    assert "weighted" not in await _values(user_id, "Deals", "Lost")
    page = await db.query_rows(
        user_id,
        "Deals",
        RowQuery(
            conditions=[Condition(field="weighted", op="gt", value=100)],
            sort=Sort(field="weighted", direction="desc"),
        ),
    )
    assert [row.values["deal"] for row in page.rows] == ["Annual", "Pilot"]
    assert await db.aggregate_rows(
        user_id, "Deals", [Aggregate(op="sum", field="weighted")]
    ) == [400.0]


async def test_a_write_to_a_formula_field_is_refused_with_its_name(
    user_id: str, crm: dict[str, str]
):
    with pytest.raises(
        CollectionError, match="'weighted' is worked out by its formula"
    ):
        await db.write_rows(
            user_id, "Deals", [{"deal": "Annual", "weighted": 5}], writer=SYNC
        )
    # A number formula and a text one: both types can key a row, a formula can't.
    for formula in ("weighted", "label"):
        with pytest.raises(CollectionError, match=f"'{formula}' is a formula"):
            await db.change_schema(
                user_id, crm["deals"], SchemaChange(key_field=formula), writer=OWNER
            )


async def test_a_childs_writes_update_its_parents_sum_once_and_flag_it_for_rules(
    user_id: str, crm: dict[str, str]
):
    await db.write_rows(user_id, "Deals", [{"deal": "Annual"}], writer=SYNC)
    await Collection.prisma().update(
        where={"id": crm["deals"]}, data={"activeRules": 1}
    )

    await db.write_rows(
        user_id,
        "Lines",
        [
            {"line": "L1", "amount": 100, "open": True, "deal": "Annual"},
            {"line": "L2", "amount": 250, "deal": "Annual"},
            {"line": "L3", "amount": 50, "open": True, "deal": "Annual"},
        ],
        writer=SYNC,
    )

    annual = await db.get_row(user_id, "Deals", key="Annual")
    assert annual is not None
    assert (annual.values["total"], annual.values["open lines"]) == (400, 2)
    entries = [
        c
        for c in await db.row_history(user_id, crm["deals"], annual.id)
        if c.kind == "changed" and "total" in c.changes
    ]
    assert len(entries) == 1
    assert entries[0].writer == SYNC
    assert entries[0].changes["total"].new == 400
    assert entries[0].changes["open lines"].new == 2
    flagged = await CollectionRowChange.prisma().count(
        where={"rowId": annual.id, "ruleCheck": True}
    )
    assert flagged == 1


async def test_moving_or_deleting_a_child_updates_both_parents(
    user_id: str, crm: dict[str, str]
):
    await db.write_rows(
        user_id, "Deals", [{"deal": "Annual"}, {"deal": "Pilot"}], writer=SYNC
    )
    await db.write_rows(
        user_id,
        "Lines",
        [
            {"line": "L1", "amount": 100, "deal": "Annual"},
            {"line": "L2", "amount": 250, "deal": "Annual"},
        ],
        writer=SYNC,
    )

    await db.update_row(user_id, "Lines", {"deal": "Pilot"}, writer=SYNC, key="L2")
    assert await _totals(user_id) == (100, 250)
    await db.delete_rows(user_id, "Lines", keys=["L1"], writer=SYNC)
    assert await _totals(user_id) == (0, 250)


async def test_a_runs_delete_names_the_run_on_the_parents_new_total(
    user_id: str, crm: dict[str, str]
):
    await db.write_rows(user_id, "Deals", [{"deal": "Annual"}], writer=SYNC)
    await db.write_rows(
        user_id, "Lines", [{"line": "L1", "amount": 100, "deal": "Annual"}], writer=SYNC
    )
    run = await _run(user_id)

    await db.delete_rows(user_id, "Lines", keys=["L1"], writer=SYNC, run=run)

    annual = await db.get_row(user_id, "Deals", key="Annual")
    assert annual is not None
    (latest, *_) = await db.row_history(user_id, crm["deals"], annual.id)
    assert (latest.changes["total"].new, latest.run_id) == (0, run)


async def test_a_rules_run_deleting_a_child_keeps_the_rule_on_the_parents_total(
    user_id: str, crm: dict[str, str]
):
    """So that rule never fires on its own run's change, nor restarts the chain."""
    await db.write_rows(user_id, "Deals", [{"deal": "Annual"}], writer=SYNC)
    await db.write_rows(
        user_id, "Lines", [{"line": "L1", "amount": 100, "deal": "Annual"}], writer=SYNC
    )
    fire, rule = await _fire(user_id, crm["deals"])
    run = await _run(user_id, fire=fire)

    await db.delete_rows(user_id, "Lines", keys=["L1"], writer=SYNC, run=run)

    annual = await db.get_row(user_id, "Deals", key="Annual")
    assert annual is not None
    total = await CollectionRowChange.prisma().find_first(
        where={"rowId": annual.id, "kind": "changed", "runId": run}
    )
    assert total is not None
    assert (total.causeRuleId, total.depth) == (rule, 1)


@pytest.mark.parametrize(
    "edit, expected",
    [
        ({"memo": "Call Friday"}, {"memo": "Call Friday", "weighted": 250}),
        ({"amount": 2000}, {"amount": 2000, "weighted": 500}),
    ],
    ids=["a field no formula reads", "a formula's input"],
)
async def test_an_edit_landing_under_a_refresh_keeps_its_values_and_their_formulas(
    user_id: str,
    crm: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    edit: dict[str, Any],
    expected: dict[str, Any],
):
    """A line's delete refreshes Annual's total; the owner's edit of Annual
    commits after that refresh read Annual and before it writes."""
    await db.write_rows(
        user_id,
        "Deals",
        [{"deal": "Annual", "amount": 1000, "probability": 0.25, "memo": "Draft"}],
        writer=SYNC,
    )
    await db.write_rows(
        user_id, "Lines", [{"line": "L1", "amount": 100, "deal": "Annual"}], writer=SYNC
    )
    met = asyncio.Barrier(2)
    edited = asyncio.Event()
    work_out = computed.work_out_rows
    held: list[bool] = []

    async def refresh_waits_for_the_edit(tx: Any, user: str, plan: Any, rows: Any):
        # The first rows worked out are the refresh's, just read.
        if not held:
            held.append(True)
            await asyncio.wait_for(met.wait(), timeout=10)
            await asyncio.wait_for(edited.wait(), timeout=10)
        return await work_out(tx, user, plan, rows)

    async def edit_once_the_refresh_has_read() -> None:
        await asyncio.wait_for(met.wait(), timeout=10)
        await db.update_row(user_id, "Deals", edit, writer=SYNC, key="Annual")
        edited.set()

    monkeypatch.setattr(computed, "work_out_rows", refresh_waits_for_the_edit)
    editing = asyncio.create_task(edit_once_the_refresh_has_read())
    await db.delete_rows(user_id, "Lines", keys=["L1"], writer=SYNC)
    await editing

    annual = await _values(user_id, "Deals", "Annual")
    assert {k: annual.get(k) for k in [*expected, "total"]} == {**expected, "total": 0}


async def test_a_value_read_through_a_link_follows_the_linked_row(
    user_id: str, crm: dict[str, str]
):
    await db.write_rows(
        user_id, "Deals", [{"deal": "Annual", "company": "tidewell.com"}], writer=SYNC
    )
    owner_edit = workflow_writer("graph-headcount")

    await db.update_row(
        user_id, "Companies", {"employees": 55}, writer=owner_edit, key="tidewell.com"
    )

    annual = await db.get_row(user_id, "Deals", key="Annual")
    assert annual is not None and annual.values["size"] == 55
    (latest, *_) = await db.row_history(user_id, crm["deals"], annual.id)
    assert latest.writer == owner_edit
    assert latest.changes["size"].old == 40 and latest.changes["size"].new == 55


@pytest.mark.parametrize(
    "field, change, looked_up",
    [
        ("size", "headcount", True),
        ("size", "company deleted", True),
        ("total", "line added", False),
        ("total", "line deleted", False),
        ("weighted", "own amount", False),
    ],
)
async def test_a_deals_rule_starts_on_its_own_change_or_its_total_not_on_a_lookup(
    user_id: str,
    crm: dict[str, str],
    field: str,
    change: str,
    looked_up: bool,
    monkeypatch: pytest.MonkeyPatch,
):
    """A company every deal reads would otherwise start a run per deal. The
    history entry of a looked-up value says so."""
    # The owner has Collections, without which no rule starts.
    monkeypatch.setattr(
        rule_dispatch, "evaluate_feature_flag", AsyncMock(return_value=(True, True))
    )
    await db.write_rows(
        user_id,
        "Deals",
        [
            {
                "deal": "Annual",
                "amount": 1000,
                "probability": 0.25,
                "company": "tidewell.com",
            }
        ],
        writer=SYNC,
    )
    await db.write_rows(
        user_id, "Lines", [{"line": "L1", "amount": 100, "deal": "Annual"}], writer=SYNC
    )
    rule = await _rule(user_id, field)
    was = (await _values(user_id, "Deals", "Annual")).get(field)

    await _change(user_id, change)

    annual = await db.get_row(user_id, "Deals", key="Annual")
    assert annual is not None and annual.values.get(field) != was
    claimed = await rule_dispatch.claim_rule_starts()
    assert len([s for s in claimed if s.rule_id == rule]) == (0 if looked_up else 1)
    (entry, *_) = [
        c
        for c in await db.row_history(user_id, crm["deals"], annual.id)
        if c.kind == "changed" and field in c.changes
    ]
    assert entry.looked_up == looked_up


async def test_a_changed_formula_recomputes_in_batches_behind_a_marker(
    user_id: str, crm: dict[str, str], monkeypatch: pytest.MonkeyPatch
):
    await db.write_rows(
        user_id,
        "Deals",
        [{"deal": f"D{i}", "amount": i, "probability": 1} for i in range(5)],
        writer=SYNC,
    )
    monkeypatch.setattr(computed, "RECOMPUTE_BATCH", 2)
    batches: list[bool] = []
    batch = computed._recompute_batch

    async def watched(user: str, collection_id: str, after: str) -> str | None:
        if collection_id == crm["deals"]:
            marker = await Collection.prisma().find_unique(where={"id": collection_id})
            batches.append(bool(marker and marker.recomputing))
        return await batch(user, collection_id, after)

    monkeypatch.setattr(computed, "_recompute_batch", watched)

    info = await db.change_schema(
        user_id,
        crm["deals"],
        SchemaChange(
            change_formulas=[FormulaChange(field="weighted", formula="amount * 2")]
        ),
        writer=OWNER,
    )

    assert batches == [True, True, True]
    assert info.recomputing is False
    for i in range(5):
        values = await _values(user_id, "Deals", f"D{i}")
        assert (values["weighted"], values["label"]) == (i * 2, f"D{i}: {i * 2}")


async def test_a_schema_change_the_formulas_no_longer_fit_is_refused(
    user_id: str, crm: dict[str, str]
):
    refusals: list[tuple[str, Any]] = [
        (
            "Formula 'weighted': There's no field named 'probability'",
            db.change_schema(
                user_id,
                crm["deals"],
                SchemaChange(remove_fields=["probability"]),
                writer=OWNER,
            ),
        ),
        (
            "'weighted' takes its type from its formula",
            db.change_schema(
                user_id,
                crm["deals"],
                SchemaChange(change_types=[TypeChange(field="weighted", type=TEXT)]),
                writer=OWNER,
            ),
        ),
        (
            "Formula 'weighted': A formula can't be empty",
            db.change_schema(
                user_id,
                crm["deals"],
                SchemaChange(
                    change_formulas=[FormulaChange(field="weighted", formula=" ")]
                ),
                writer=OWNER,
            ),
        ),
        (
            "Formula 'weighted': '\\*' works on numbers",
            db.change_schema(
                user_id,
                crm["deals"],
                SchemaChange(change_types=[TypeChange(field="probability", type=TEXT)]),
                writer=OWNER,
            ),
        ),
        (
            "'Deals' reads this collection. Formula 'total': No collection named 'Lines'",
            db.change_schema(
                user_id, crm["lines"], SchemaChange(rename="Items"), writer=OWNER
            ),
        ),
        (
            "'Deals' reads this collection. Formula 'total': 'Lines' has no field "
            "named 'amount'",
            db.change_schema(
                user_id,
                crm["lines"],
                SchemaChange(remove_fields=["amount"]),
                writer=OWNER,
            ),
        ),
        (
            "A formula in 'Deals' is worked out from 'Lines'",
            db.delete_collection(user_id, "Lines"),
        ),
    ]
    for problem, change in refusals:
        with pytest.raises(CollectionError, match=problem):
            await change


async def test_a_retype_moves_the_saved_type_of_a_formula_that_reads_it(
    user_id: str, crm: dict[str, str]
):
    """Deals' size reads Companies' employees, so it turns text with them."""
    before = await _collection(crm["deals"])

    await db.change_schema(
        user_id,
        crm["companies"],
        SchemaChange(change_types=[TypeChange(field="employees", type=TEXT)]),
        writer=OWNER,
    )

    after = await _collection(crm["deals"])
    size = next(f for f in stored_fields(after.fields) if f.name == "size")
    assert (size.type, after.revision) == (TEXT, before.revision + 1)


async def test_changes_to_two_collections_that_read_each_other_both_land(
    user_id: str, monkeypatch: pytest.MonkeyPatch
):
    """Each change moves a formula's type in the other collection, so each saves
    the other's fields too."""
    await db.create_collection(
        user_id, "Left", [FieldSpec(name="n", type=NUMBER)], writer=OWNER
    )
    await db.create_collection(
        user_id,
        "Right",
        [
            FieldSpec(name="n", type=NUMBER),
            FieldSpec(name="peer", type=LINK, target="Left"),
            _formula("copy", "peer.n"),
        ],
        writer=OWNER,
    )
    await db.change_schema(
        user_id,
        "Left",
        SchemaChange(
            add_fields=[
                FieldSpec(name="peer", type=LINK, target="Right"),
                _formula("copy", "peer.n"),
            ]
        ),
        writer=OWNER,
    )
    met = asyncio.Barrier(2)
    passed: list[str] = []
    check = computed.check_change

    async def meet_then_check(tx: Any, user: str, collection_id: str, *rest: Any):
        # Each change holds its locks here: it waits for the other to get here
        # too, unless the other is already past or waits on these locks.
        if not passed:
            (me,) = await query_raw_with_schema(
                "SELECT pg_backend_pid() AS pid", client=tx
            )
            await asyncio.wait_for(_met_or_waited_on(met, me["pid"]), timeout=10)
        passed.append(collection_id)
        await check(tx, user, collection_id, *rest)

    monkeypatch.setattr(computed, "check_change", meet_then_check)
    retype = SchemaChange(change_types=[TypeChange(field="n", type=TEXT)])
    await asyncio.gather(
        db.change_schema(user_id, "Left", retype, writer=OWNER),
        db.change_schema(user_id, "Right", retype, writer=OWNER),
    )

    for name in ("Left", "Right"):
        info = await db.get_collection(user_id, name)
        assert info is not None
        assert next(f for f in info.fields if f.name == "copy").type is TEXT
    assert len(passed) == 2


async def test_a_renamed_field_still_feeds_the_formulas_that_named_it(
    user_id: str, crm: dict[str, str]
):
    await db.change_schema(
        user_id,
        crm["deals"],
        SchemaChange(rename_fields=[FieldRename(field="amount", to="value")]),
        writer=OWNER,
    )
    await db.write_rows(
        user_id,
        "Deals",
        [{"deal": "Annual", "value": 80, "probability": 0.5}],
        writer=SYNC,
    )
    assert (await _values(user_id, "Deals", "Annual"))["weighted"] == 40


async def test_a_formula_declared_with_a_new_collection_takes_its_type(user_id: str):
    info = await db.create_collection(
        user_id,
        "Tasks",
        [FieldSpec(name="hours", type=NUMBER), _formula("long", "hours > 8")],
        writer=OWNER,
    )
    assert next(f for f in info.fields if f.name == "long").type is FieldType.CHECKBOX
    with pytest.raises(CollectionError, match="Formula 'bad': There's no field"):
        await db.create_collection(
            user_id, "Broken", [_formula("bad", "nope + 1")], writer=OWNER
        )


async def _run(user_id: str, *, fire: str | None = None) -> str:
    """A run of a new workflow; with *fire*, the run that rule fire started."""
    graph = await AgentGraph.prisma().create(
        data={"id": str(uuid.uuid4()), "version": 1, "userId": user_id, "name": "Prune"}
    )
    trigger = {"triggerSource": "collection", "triggerRef": fire} if fire else {}
    run = await AgentGraphExecution.prisma().create(
        data={
            "agentGraphId": graph.id,
            "agentGraphVersion": 1,
            "userId": user_id,
            **trigger,
        }
    )
    return run.id


async def _fire(user_id: str, collection_id: str) -> tuple[str, str]:
    """A rule on *collection_id* and its fire one run deep; the fire and the rule."""
    rule = await CollectionRule.prisma().create(
        data={
            "collectionId": collection_id,
            "userId": user_id,
            "name": "Chase",
            "event": "field_changed",
            "field": "total",
            "libraryAgentId": str(uuid.uuid4()),
        }
    )
    fire = await CollectionRuleFire.prisma().create(
        data={
            "ruleId": rule.id,
            "userId": user_id,
            "changeId": str(uuid.uuid4()),
            "rowId": str(uuid.uuid4()),
            "depth": 1,
            "status": "started",
        }
    )
    return fire.id, rule.id


async def _rule(user_id: str, field: str) -> str:
    """A rule on Deals running a new workflow when *field* changes."""
    graph = await AgentGraph.prisma().create(
        data={"id": str(uuid.uuid4()), "version": 1, "userId": user_id, "name": "Chase"}
    )
    agent = await LibraryAgent.prisma().create(
        data={
            "userId": user_id,
            "agentGraphId": graph.id,
            "agentGraphVersion": 1,
            "isCreatedByUser": True,
        }
    )
    spec = RuleSpec(
        name="Chase",
        event="field_changed",
        field=field,
        workflow=agent.id,
    )
    workflow = RuleWorkflow(
        library_agent_id=agent.id, name="Chase", input_names=[], required_inputs=[]
    )
    return (await rule_store.set_rule(user_id, "Deals", spec, workflow)).id


async def _change(user_id: str, change: str) -> None:
    match change:
        case "headcount":
            await db.update_row(
                user_id, "Companies", {"employees": 55}, writer=SYNC, key="tidewell.com"
            )
        case "company deleted":
            await db.delete_rows(
                user_id, "Companies", keys=["tidewell.com"], writer=SYNC
            )
        case "line added":
            await db.write_rows(
                user_id,
                "Lines",
                [{"line": "L2", "amount": 250, "deal": "Annual"}],
                writer=SYNC,
            )
        case "line deleted":
            await db.delete_rows(user_id, "Lines", keys=["L1"], writer=SYNC)
        case "own amount":
            await db.update_row(
                user_id, "Deals", {"amount": 2000}, writer=SYNC, key="Annual"
            )


async def _met_or_waited_on(met: asyncio.Barrier, pid: int) -> None:
    """Returns once the other party reached *met*, or some session waits on the
    locks of the backend *pid*."""
    arrived = asyncio.ensure_future(met.wait())
    try:
        while not arrived.done() and not await query_raw_with_schema(
            "SELECT 1 FROM pg_stat_activity "
            "WHERE $1::int = ANY(pg_blocking_pids(pid))",
            pid,
        ):
            await asyncio.sleep(0.02)
    finally:
        arrived.cancel()


async def _collection(collection_id: str) -> Collection:
    found = await Collection.prisma().find_unique(where={"id": collection_id})
    assert found is not None
    return found


def _formula(name: str, expression: str) -> FieldSpec:
    return FieldSpec(name=name, type=NUMBER, formula=expression)


async def _values(user_id: str, collection: str, key: str) -> dict[str, Any]:
    row = await db.get_row(user_id, collection, key=key)
    assert row is not None
    return row.values


async def _totals(user_id: str) -> tuple[Any, Any]:
    annual = await _values(user_id, "Deals", "Annual")
    pilot = await _values(user_id, "Deals", "Pilot")
    return annual["total"], pilot["total"]
