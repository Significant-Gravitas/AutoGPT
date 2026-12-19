"""Formula fields against a real Postgres: worked out on every write and read
like any value, a parent's sum kept current by its children, a value read
through a link following that row, a changed formula recomputed in batches,
and the schema changes the formulas no longer fit refused."""

import asyncio
import json
import logging
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager, nullcontext
from typing import Any
from unittest.mock import AsyncMock

import pytest
from prisma.errors import RawQueryError
from prisma.models import (
    AgentGraph,
    AgentGraphExecution,
    Collection,
    CollectionRow,
    CollectionRowChange,
    CollectionRule,
    CollectionRuleFire,
    LibraryAgent,
)

from backend.data.db import query_raw_with_schema, transaction
from backend.data.db_errors import sqlstate_of
from backend.data.user import get_or_create_user
from backend.util.test import SpinTestServer, join_org

from . import computed, db, rule_dispatch, rule_store
from .fields import stored_fields
from .model import (
    MAX_ROW_BYTES,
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

# The organization every collection and page here is made in.
ORG = "org-pages-test"

pytestmark = pytest.mark.asyncio(loop_scope="session")

SYNC = workflow_writer("graph-crm-sync")
TEXT, NUMBER, LINK = FieldType.TEXT, FieldType.NUMBER, FieldType.LINK
# With a 2,000-character lookup beside them, a row is just past 8 KB.
_TEXTS = {f"text {n}": "x" * 1_550 for n in range(4)}


@pytest.fixture
async def user_id(server: SpinTestServer) -> str:
    user = await get_or_create_user(
        {
            "sub": str(uuid.uuid4()),
            "email": f"formulas-{uuid.uuid4().hex[:8]}@example.com",
            "name": "Ines",
        }
    )
    await join_org(user.id, ORG)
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
        organization_id=ORG,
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
        organization_id=ORG,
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
        organization_id=ORG,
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
        organization_id=ORG,
    )
    await db.write_rows(
        user_id,
        "Companies",
        [{"domain": "tidewell.com", "employees": 40}, {"domain": "oko.studio"}],
        writer=SYNC,
        organization_id=ORG,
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
        organization_id=ORG,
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
        organization_id=ORG,
    )
    assert [row.values["deal"] for row in page.rows] == ["Annual", "Pilot"]
    assert await db.aggregate_rows(
        user_id,
        "Deals",
        [Aggregate(op="sum", field="weighted")],
        organization_id=ORG,
    ) == [400.0]


async def test_a_write_to_a_formula_field_is_refused_with_its_name(
    user_id: str, crm: dict[str, str]
):
    with pytest.raises(
        CollectionError, match="'weighted' is worked out by its formula"
    ):
        await db.write_rows(
            user_id,
            "Deals",
            [{"deal": "Annual", "weighted": 5}],
            writer=SYNC,
            organization_id=ORG,
        )
    # A number formula and a text one: both types can key a row, a formula can't.
    for formula in ("weighted", "label"):
        with pytest.raises(CollectionError, match=f"'{formula}' is a formula"):
            await db.change_schema(
                user_id,
                crm["deals"],
                SchemaChange(key_field=formula),
                writer=OWNER,
                organization_id=ORG,
            )


async def test_a_childs_writes_update_its_parents_sum_once_and_flag_it_for_rules(
    user_id: str, crm: dict[str, str]
):
    await db.write_rows(
        user_id, "Deals", [{"deal": "Annual"}], writer=SYNC, organization_id=ORG
    )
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
        organization_id=ORG,
    )

    annual = await db.get_row(user_id, "Deals", key="Annual", organization_id=ORG)
    assert annual is not None
    assert (annual.values["total"], annual.values["open lines"]) == (400, 2)
    entries = [
        c
        for c in await db.row_history(
            user_id, crm["deals"], annual.id, organization_id=ORG
        )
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

    # Two children whose sum is past a float's range leave it empty.
    await db.write_rows(
        user_id,
        "Lines",
        [{"line": f"L{n}", "amount": 1e308, "deal": "Annual"} for n in (4, 5)],
        writer=SYNC,
        organization_id=ORG,
    )
    assert (await _values(user_id, "Deals", "Annual")).get("total") is None


async def test_moving_or_deleting_a_child_updates_both_parents(
    user_id: str, crm: dict[str, str]
):
    await db.write_rows(
        user_id,
        "Deals",
        [{"deal": "Annual"}, {"deal": "Pilot"}],
        writer=SYNC,
        organization_id=ORG,
    )
    await db.write_rows(
        user_id,
        "Lines",
        [
            {"line": "L1", "amount": 100, "deal": "Annual"},
            {"line": "L2", "amount": 250, "deal": "Annual"},
        ],
        writer=SYNC,
        organization_id=ORG,
    )

    await db.update_row(
        user_id, "Lines", {"deal": "Pilot"}, writer=SYNC, key="L2", organization_id=ORG
    )
    assert await _totals(user_id) == (100, 250)
    await db.delete_rows(
        user_id, "Lines", keys=["L1"], writer=SYNC, organization_id=ORG
    )
    assert await _totals(user_id) == (0, 250)


async def test_a_runs_delete_names_the_run_on_the_parents_new_total(
    user_id: str, crm: dict[str, str]
):
    await db.write_rows(
        user_id, "Deals", [{"deal": "Annual"}], writer=SYNC, organization_id=ORG
    )
    await db.write_rows(
        user_id,
        "Lines",
        [{"line": "L1", "amount": 100, "deal": "Annual"}],
        writer=SYNC,
        organization_id=ORG,
    )
    run = await _run(user_id)

    await db.delete_rows(
        user_id, "Lines", keys=["L1"], writer=SYNC, run=run, organization_id=ORG
    )

    annual = await db.get_row(user_id, "Deals", key="Annual", organization_id=ORG)
    assert annual is not None
    (latest, *_) = await db.row_history(
        user_id, crm["deals"], annual.id, organization_id=ORG
    )
    assert (latest.changes["total"].new, latest.run_id) == (0, run)


async def test_a_rules_run_deleting_a_child_keeps_the_rule_on_the_parents_total(
    user_id: str, crm: dict[str, str]
):
    """So that rule never fires on its own run's change, nor restarts the chain."""
    await db.write_rows(
        user_id, "Deals", [{"deal": "Annual"}], writer=SYNC, organization_id=ORG
    )
    await db.write_rows(
        user_id,
        "Lines",
        [{"line": "L1", "amount": 100, "deal": "Annual"}],
        writer=SYNC,
        organization_id=ORG,
    )
    fire, rule = await _fire(user_id, crm["deals"])
    run = await _run(user_id, fire=fire)

    await db.delete_rows(
        user_id, "Lines", keys=["L1"], writer=SYNC, run=run, organization_id=ORG
    )

    annual = await db.get_row(user_id, "Deals", key="Annual", organization_id=ORG)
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
        organization_id=ORG,
    )
    await db.write_rows(
        user_id,
        "Lines",
        [{"line": "L1", "amount": 100, "deal": "Annual"}],
        writer=SYNC,
        organization_id=ORG,
    )

    # The first rows worked out are the refresh's, just read.
    async with _racing(
        monkeypatch,
        "work_out_rows",
        lambda: db.update_row(
            user_id, "Deals", edit, writer=SYNC, key="Annual", organization_id=ORG
        ),
    ):
        await db.delete_rows(
            user_id, "Lines", keys=["L1"], writer=SYNC, organization_id=ORG
        )

    annual = await _values(user_id, "Deals", "Annual")
    assert {k: annual.get(k) for k in [*expected, "total"]} == {**expected, "total": 0}


@pytest.mark.parametrize(
    "write, changed, change, expected",
    [
        (
            {"employees": 55},
            "deals",
            SchemaChange(
                change_formulas=[
                    FormulaChange(field="size", formula="company.employees * 10")
                ]
            ),
            {"size": 550},
        ),
        (
            {"revenue": 7},
            "deals",
            SchemaChange(
                change_formulas=[
                    FormulaChange(field="size", formula="company.revenue * 10")
                ]
            ),
            {"size": 70},
        ),
        (
            {"employees": 55},
            "lines",
            SchemaChange(rename_fields=[FieldRename(field="amount", to="value")]),
            {"size": 55, "total": 100},
        ),
    ],
    ids=[
        "its formula, on the value written",
        "its formula, on a value only it reads",
        "a field it sums, renamed",
    ],
)
async def test_a_refresh_crossing_a_formula_change_ends_with_the_new_formula(
    user_id: str,
    crm: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    write: dict[str, Any],
    changed: str,
    change: SchemaChange,
    expected: dict[str, Any],
):
    """Annual is refreshed for its company's write while the owner changes size's
    formula or renames the field total sums: whichever runs second reads the
    other's result."""
    await db.write_rows(
        user_id,
        "Companies",
        [{"domain": "tidewell.com", "revenue": 1}],
        writer=SYNC,
        match_on_key=True,
        organization_id=ORG,
    )
    await db.write_rows(
        user_id,
        "Deals",
        [{"deal": "Annual", "company": "tidewell.com"}],
        writer=SYNC,
        organization_id=ORG,
    )
    await db.write_rows(
        user_id,
        "Lines",
        [{"line": "L1", "amount": 100, "deal": "Annual"}],
        writer=SYNC,
        organization_id=ORG,
    )

    # The first rows worked out are the refresh's, with the formulas it read.
    async with _racing(
        monkeypatch,
        "work_out_rows",
        lambda: db.change_schema(
            user_id, crm[changed], change, writer=OWNER, organization_id=ORG
        ),
    ):
        await db.update_row(
            user_id,
            "Companies",
            write,
            writer=SYNC,
            key="tidewell.com",
            organization_id=ORG,
        )

    annual = await _values(user_id, "Deals", "Annual")
    assert {name: annual.get(name) for name in expected} == expected


async def test_a_formula_collection_made_during_a_retype_of_its_source_waits_for_it(
    user_id: str, crm: dict[str, str], monkeypatch: pytest.MonkeyPatch
):
    """A new collection's formula multiplies Companies' headcount while the owner
    retypes it to text: the retype, which runs second, sees the new reader."""
    retype = SchemaChange(change_types=[TypeChange(field="employees", type=TEXT)])

    with pytest.raises(CollectionError, match="Formula 'double'"):
        # The retype starts once the create's formulas have passed their check.
        async with _racing(
            monkeypatch,
            "check_change",
            lambda: db.change_schema(
                user_id, crm["companies"], retype, writer=OWNER, organization_id=ORG
            ),
            after=True,
        ):
            await db.create_collection(
                user_id,
                "Accounts",
                [
                    FieldSpec(name="company", type=LINK, target="Companies"),
                    _formula("double", "company.employees * 2"),
                ],
                writer=OWNER,
                organization_id=ORG,
            )


async def test_a_formula_collection_whose_link_target_is_deleted_meanwhile_is_refused(
    user_id: str, monkeypatch: pytest.MonkeyPatch
):
    """Vendors is deleted after the create resolved its link to it and before
    the create's formulas are checked."""
    vendors = [FieldSpec(name="employees", type=NUMBER)]
    await db.create_collection(
        user_id, "Vendors", vendors, writer=OWNER, organization_id=ORG
    )

    with pytest.raises(CollectionError, match="no longer exists"):
        async with _racing(
            monkeypatch,
            "lock_schema_changes",
            lambda: db.delete_collection(user_id, "Vendors", organization_id=ORG),
        ):
            await db.create_collection(
                user_id,
                "Accounts",
                [
                    FieldSpec(name="vendor", type=LINK, target="Vendors"),
                    _formula("double", "vendor.employees * 2"),
                ],
                writer=OWNER,
                organization_id=ORG,
            )


async def test_a_collection_deleted_while_a_formula_on_it_is_added_refuses_one(
    user_id: str, monkeypatch: pytest.MonkeyPatch
):
    """Items is deleted while Orders adds a total of it: the delete, which runs
    second, sees the new reader."""
    orders = [FieldSpec(name="order", type=TEXT)]
    await db.create_collection(
        user_id, "Orders", orders, writer=OWNER, organization_id=ORG
    )
    items = [
        FieldSpec(name="amount", type=NUMBER),
        FieldSpec(name="order", type=LINK, target="Orders"),
    ]
    await db.create_collection(
        user_id, "Items", items, writer=OWNER, organization_id=ORG
    )
    total = SchemaChange(add_fields=[_formula("total", "sum(Items.amount)")])

    with pytest.raises(CollectionError, match="A formula in 'Orders'"):
        async with _racing(
            monkeypatch,
            "check_change",
            lambda: db.delete_collection(user_id, "Items", organization_id=ORG),
            after=True,
        ):
            await db.change_schema(
                user_id, "Orders", total, writer=OWNER, organization_id=ORG
            )


async def test_a_value_read_through_a_link_follows_the_linked_row(
    user_id: str, crm: dict[str, str]
):
    await db.write_rows(
        user_id,
        "Deals",
        [{"deal": "Annual", "company": "tidewell.com"}],
        writer=SYNC,
        organization_id=ORG,
    )
    owner_edit = workflow_writer("graph-headcount")

    await db.update_row(
        user_id,
        "Companies",
        {"employees": 55},
        writer=owner_edit,
        key="tidewell.com",
        organization_id=ORG,
    )

    annual = await db.get_row(user_id, "Deals", key="Annual", organization_id=ORG)
    assert annual is not None and annual.values["size"] == 55
    (latest, *_) = await db.row_history(
        user_id, crm["deals"], annual.id, organization_id=ORG
    )
    assert latest.writer == owner_edit
    assert latest.changes["size"].old == 40 and latest.changes["size"].new == 55


@pytest.mark.parametrize(
    "field, change, looked_up",
    [
        ("size", "headcount", True),
        ("size", "headcount, company links back", True),
        ("size", "company deleted", True),
        ("size", "company deleted, company links back", True),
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
        organization_id=ORG,
    )
    await db.write_rows(
        user_id,
        "Lines",
        [{"line": "L1", "amount": 100, "deal": "Annual"}],
        writer=SYNC,
        organization_id=ORG,
    )
    rule = await _rule(user_id, field)
    was = (await _values(user_id, "Deals", "Annual")).get(field)

    await _change(user_id, change)

    annual = await db.get_row(user_id, "Deals", key="Annual", organization_id=ORG)
    assert annual is not None and annual.values.get(field) != was
    claimed = await rule_dispatch.claim_rule_starts()
    assert len([s for s in claimed if s.rule_id == rule]) == (0 if looked_up else 1)
    (entry, *_) = [
        c
        for c in await db.row_history(
            user_id, crm["deals"], annual.id, organization_id=ORG
        )
        if c.kind == "changed" and field in c.changes
    ]
    assert entry.looked_up == looked_up


DEADLOCK, TIMED_OUT = "40P01", "57014"


@pytest.mark.parametrize(
    "faults, calls, landed, failed",
    [
        ([], 3, 5, None),
        ([None, DEADLOCK, DEADLOCK, DEADLOCK], 4, 2, DEADLOCK),
        ([None, DEADLOCK, None, DEADLOCK, DEADLOCK], 6, 5, None),
        ([None, TIMED_OUT], 2, 2, TIMED_OUT),
    ],
    ids=[
        "every batch",
        "a batch that deadlocks on every try",
        "a deadlock on one batch and two on the next",
        "a batch stopped by another error",
    ],
)
async def test_a_changed_formula_recomputes_in_batches_behind_a_marker(
    user_id: str,
    crm: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    faults: list[str | None],
    calls: int,
    landed: int,
    failed: str | None,
):
    """*faults* fails the batch writes in turn, after each has written; a write
    past the list lands. *landed* rows, in batch order, end on the new formula."""
    await db.write_rows(
        user_id,
        "Deals",
        # No zero amount: a row the new formula leaves alone writes nothing to fail.
        [{"deal": f"D{i}", "amount": i + 1, "probability": 1} for i in range(5)],
        writer=SYNC,
        organization_id=ORG,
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
    execute = computed.execute_raw_with_schema
    writes = 0

    async def failing(query: str, *args: Any, **kwargs: Any) -> int:
        nonlocal writes
        done = await execute(query, *args, **kwargs)
        if "jsonb_to_recordset" in query and args[0] == crm["deals"]:
            writes += 1
            fault = faults[writes - 1] if writes <= len(faults) else None
            if fault:
                raise RawQueryError(_failed(fault))
        return done

    monkeypatch.setattr(computed, "execute_raw_with_schema", failing)

    with pytest.raises(RawQueryError) if failed else nullcontext() as stopped:
        await db.change_schema(
            user_id,
            crm["deals"],
            SchemaChange(
                change_formulas=[FormulaChange(field="weighted", formula="amount * 2")]
            ),
            writer=OWNER,
            organization_id=ORG,
        )

    assert (sqlstate_of(stopped.value) if stopped else None) == failed
    assert batches == [True] * calls
    marker = await Collection.prisma().find_unique(where={"id": crm["deals"]})
    assert marker and marker.recomputing is False
    in_batches = await CollectionRow.prisma().find_many(
        where={"collectionId": crm["deals"]}, order={"id": "asc"}
    )
    for done, row in enumerate(in_batches):
        found = await db.get_row(user_id, "Deals", row_id=row.id, organization_id=ORG)
        assert found is not None
        amount = found.values["amount"]
        weighted = amount * 2 if done < landed else amount
        assert (found.values["weighted"], found.values["label"]) == (
            weighted,
            f"{found.values['deal']}: {weighted}",
        )
    gave_up = [
        (r.getMessage(), r.__dict__.get("collection_id"), r.__dict__.get("tries"))
        for r in caplog.records
        if r.name == computed.__name__ and r.levelno == logging.ERROR
    ]
    assert gave_up == (
        [
            (
                "A formula recompute batch deadlocked on every try",
                crm["deals"],
                computed.RECOMPUTE_TRIES,
            )
        ]
        if failed == DEADLOCK
        else []
    )


def _failed(sqlstate: str) -> dict[str, Any]:
    """What the engine sends for a raw query Postgres stopped with *sqlstate*."""
    return {
        "user_facing_error": {
            "error_code": "P2010",
            "message": f"Raw query failed. Code: `{sqlstate}`.",
            "meta": {"code": sqlstate, "message": sqlstate},
        }
    }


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
                organization_id=ORG,
            ),
        ),
        (
            "'weighted' takes its type from its formula",
            db.change_schema(
                user_id,
                crm["deals"],
                SchemaChange(change_types=[TypeChange(field="weighted", type=TEXT)]),
                writer=OWNER,
                organization_id=ORG,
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
                organization_id=ORG,
            ),
        ),
        (
            "Formula 'weighted': '\\*' works on numbers",
            db.change_schema(
                user_id,
                crm["deals"],
                SchemaChange(change_types=[TypeChange(field="probability", type=TEXT)]),
                writer=OWNER,
                organization_id=ORG,
            ),
        ),
        (
            "'Deals' reads this collection. Formula 'total': No collection named 'Lines'",
            db.change_schema(
                user_id,
                crm["lines"],
                SchemaChange(rename="Items"),
                writer=OWNER,
                organization_id=ORG,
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
                organization_id=ORG,
            ),
        ),
        (
            "A formula in 'Deals' is worked out from 'Lines'",
            db.delete_collection(user_id, "Lines", organization_id=ORG),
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
        organization_id=ORG,
    )

    after = await _collection(crm["deals"])
    size = next(f for f in stored_fields(after.fields) if f.name == "size")
    assert (size.type, after.revision) == (TEXT, before.revision + 1)


@pytest.mark.parametrize("change", ["retype", "edit"])
async def test_changes_to_two_collections_that_read_each_other_both_land(
    user_id: str, monkeypatch: pytest.MonkeyPatch, change: str
):
    """Left and Right each copy the other's n. A retype of n moves a formula's type
    in the other collection, so each saves the other's fields too; an edit of a
    note moves nothing the other reads, so neither refresh locks the other."""
    note = FieldSpec(name="note", type=TEXT)
    await db.create_collection(
        user_id,
        "Left",
        [FieldSpec(name="n", type=NUMBER), note],
        writer=OWNER,
        organization_id=ORG,
    )
    await db.create_collection(
        user_id,
        "Right",
        [
            FieldSpec(name="n", type=NUMBER),
            note,
            FieldSpec(name="peer", type=LINK, target="Left"),
            _formula("copy", "peer.n"),
        ],
        writer=OWNER,
        organization_id=ORG,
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
        organization_id=ORG,
    )
    if change == "edit":
        # One link each way, between different rows: two rows linking to each other
        # would wait on each other's row in links.sync, which this doesn't test.
        (r1,) = (
            await db.write_rows(
                user_id, "Right", [{"n": 2}], writer=SYNC, organization_id=ORG
            )
        ).rows
        (left, l2) = (
            await db.write_rows(
                user_id,
                "Left",
                [{"n": 1, "peer": r1.id}, {"n": 3}],
                writer=SYNC,
                organization_id=ORG,
            )
        ).rows
        (right,) = (
            await db.write_rows(
                user_id,
                "Right",
                [{"n": 4, "peer": l2.id}],
                writer=SYNC,
                organization_id=ORG,
            )
        ).rows
    met = asyncio.Barrier(2)
    passed: list[str] = []
    # A retype holds its locks at the check, an edit at the refresh of the other.
    hold = "check_change" if change == "retype" else "refresh_readers"
    real = getattr(computed, hold)

    async def meet_then(tx: Any, *rest: Any):
        # Each change holds its locks here: it waits for the other to get here
        # too, unless the other is already past or waits on these locks.
        if not passed:
            await asyncio.wait_for(_met_or_waited_on(met, await _pid(tx)), timeout=10)
        passed.append(hold)
        await real(tx, *rest)

    monkeypatch.setattr(computed, hold, meet_then)
    if change == "retype":
        retype = SchemaChange(change_types=[TypeChange(field="n", type=TEXT)])
        async with asyncio.TaskGroup() as both:
            both.create_task(
                db.change_schema(
                    user_id, "Left", retype, writer=OWNER, organization_id=ORG
                )
            )
            both.create_task(
                db.change_schema(
                    user_id, "Right", retype, writer=OWNER, organization_id=ORG
                )
            )
    else:
        async with asyncio.TaskGroup() as both:
            for name, row, text in (("Left", left, "a"), ("Right", right, "b")):
                note = {"note": text}
                both.create_task(
                    db.update_row(
                        user_id,
                        name,
                        note,
                        writer=SYNC,
                        row_id=row.id,
                        organization_id=ORG,
                    )
                )
        for name, row, text in (("Left", left, "a"), ("Right", right, "b")):
            stored = await db.get_row(user_id, name, row_id=row.id, organization_id=ORG)
            assert stored is not None and stored.values["note"] == text
    for name in ("Left", "Right"):
        info = await db.get_collection(user_id, name, organization_id=ORG)
        assert info is not None
        copy = next(f for f in info.fields if f.name == "copy")
        assert copy.type is (TEXT if change == "retype" else NUMBER)
    assert len(passed) == 2


async def test_a_schema_change_by_a_respaced_name_locks_the_collections_reading_it(
    user_id: str,
):
    lines = [FieldSpec(name="amount", type=NUMBER)]
    await db.create_collection(
        user_id, "Order Lines", lines, writer=OWNER, organization_id=ORG
    )
    orders = await db.create_collection(
        user_id,
        "Orders",
        [
            FieldSpec(name="line", type=LINK, target="Order Lines"),
            _formula("amount", "line.amount"),
        ],
        writer=OWNER,
        organization_id=ORG,
    )

    async with transaction() as tx:
        await computed.lock_for_change(tx, user_id, "order  lines", organization_id=ORG)
        with pytest.raises(RawQueryError) as locked:
            await query_raw_with_schema(
                'SELECT "id" FROM {schema_prefix}"Collection" '
                'WHERE "id" = $1 FOR UPDATE NOWAIT',
                orders.id,
            )
    assert sqlstate_of(locked.value) == "55P03"


async def test_a_renamed_field_still_feeds_the_formulas_that_named_it(
    user_id: str, crm: dict[str, str]
):
    await db.change_schema(
        user_id,
        crm["deals"],
        SchemaChange(rename_fields=[FieldRename(field="amount", to="value")]),
        writer=OWNER,
        organization_id=ORG,
    )
    await db.write_rows(
        user_id,
        "Deals",
        [{"deal": "Annual", "value": 80, "probability": 0.5}],
        writer=SYNC,
        organization_id=ORG,
    )
    assert (await _values(user_id, "Deals", "Annual"))["weighted"] == 40


async def test_a_formula_declared_with_a_new_collection_takes_its_type(user_id: str):
    info = await db.create_collection(
        user_id,
        "Tasks",
        [FieldSpec(name="hours", type=NUMBER), _formula("long", "hours > 8")],
        writer=OWNER,
        organization_id=ORG,
    )
    assert next(f for f in info.fields if f.name == "long").type is FieldType.CHECKBOX
    with pytest.raises(CollectionError, match="Formula 'bad': There's no field"):
        await db.create_collection(
            user_id,
            "Broken",
            [_formula("bad", "nope + 1")],
            writer=OWNER,
            organization_id=ORG,
        )


async def test_a_formula_turned_from_a_number_to_a_checkbox_rewrites_its_values(
    user_id: str,
):
    long = [
        FieldSpec(name="hours", type=NUMBER),
        _formula("long", "if(hours > 8, 1, 0)"),
    ]
    await db.create_collection(
        user_id, "Tasks", long, writer=OWNER, organization_id=ORG
    )
    await db.write_rows(
        user_id, "Tasks", [{"hours": 10}], writer=SYNC, organization_id=ORG
    )
    flag = FormulaChange(field="long", formula="hours > 8")

    await db.change_schema(
        user_id,
        "Tasks",
        SchemaChange(change_formulas=[flag]),
        writer=OWNER,
        organization_id=ORG,
    )

    checked = Condition(field="long", op="is", value=True)
    page = await db.query_rows(
        user_id, "Tasks", RowQuery(conditions=[checked]), organization_id=ORG
    )
    assert [row.values["long"] is True for row in page.rows] == [True]


async def test_a_rows_formulas_dont_count_toward_its_size(user_id: str):
    notes = await _grown_past_8_kb(user_id)

    await db.update_row(
        user_id,
        "Notes",
        {"text 1": "y" * 1_550},
        writer=SYNC,
        key="n1",
        organization_id=ORG,
    )
    await db.write_rows(
        user_id,
        "Notes",
        [{"note": "n2", **_TEXTS, "source": "s1"}],
        writer=SYNC,
        organization_id=ORG,
    )

    assert (await _values(user_id, "Notes", "n1"))["text 1"] == "y" * 1_550
    assert await _stored_bytes(notes, "n2") > MAX_ROW_BYTES


@pytest.mark.parametrize(
    "field, to",
    [("text 0", "text 9"), ("echo", "lookup")],
    ids=["another field", "the formula field"],
)
async def test_a_row_grown_by_its_formulas_leaves_its_fields_renamable(
    user_id: str, field: str, to: str
):
    notes = await _grown_past_8_kb(user_id)

    await db.change_schema(
        user_id,
        notes,
        SchemaChange(rename_fields=[FieldRename(field=field, to=to)]),
        writer=OWNER,
        organization_id=ORG,
    )

    assert to in await _values(user_id, "Notes", "n1")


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
    return (
        await rule_store.set_rule(user_id, "Deals", spec, workflow, organization_id=ORG)
    ).id


async def _change(user_id: str, change: str) -> None:
    match change:
        case "headcount":
            await db.update_row(
                user_id,
                "Companies",
                {"employees": 55},
                writer=SYNC,
                key="tidewell.com",
                organization_id=ORG,
            )
        case "headcount, company links back" | "company deleted, company links back":
            # A link to the deal that no roll-up of Deals reads.
            back = FieldSpec(name="lead", type=LINK, target="Deals")
            await db.change_schema(
                user_id,
                "Companies",
                SchemaChange(add_fields=[back]),
                writer=OWNER,
                organization_id=ORG,
            )
            await db.update_row(
                user_id,
                "Companies",
                {"lead": "Annual"},
                writer=SYNC,
                key="tidewell.com",
                organization_id=ORG,
            )
            await _change(user_id, change.split(", ")[0])
        case "company deleted":
            await db.delete_rows(
                user_id,
                "Companies",
                keys=["tidewell.com"],
                writer=SYNC,
                organization_id=ORG,
            )
        case "line added":
            await db.write_rows(
                user_id,
                "Lines",
                [{"line": "L2", "amount": 250, "deal": "Annual"}],
                writer=SYNC,
                organization_id=ORG,
            )
        case "line deleted":
            await db.delete_rows(
                user_id, "Lines", keys=["L1"], writer=SYNC, organization_id=ORG
            )
        case "own amount":
            await db.update_row(
                user_id,
                "Deals",
                {"amount": 2000},
                writer=SYNC,
                key="Annual",
                organization_id=ORG,
            )


async def _met_or_waited_on(met: asyncio.Barrier, pid: int) -> None:
    """Returns once the other party reached *met*, or some session waits on the
    locks of the backend *pid*."""
    arrived = asyncio.ensure_future(met.wait())
    try:
        await _waited_on_or_done(pid, arrived)
    finally:
        arrived.cancel()
        await asyncio.gather(arrived, return_exceptions=True)


async def _waited_on_or_done(pid: int, other: asyncio.Future[Any]) -> None:
    """Returns once some session waits on the locks of the backend *pid*, or
    *other* is done; at most 10 s."""
    async with asyncio.timeout(10):
        while not other.done() and not await query_raw_with_schema(
            "SELECT 1 FROM pg_stat_activity "
            "WHERE $1::int = ANY(pg_blocking_pids(pid))",
            pid,
        ):
            await asyncio.sleep(0.02)


@asynccontextmanager
async def _racing(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    call: Callable[[], Awaitable[Any]],
    *,
    after: bool = False,
) -> AsyncIterator[None]:
    """Patches computed.<name> so its first call starts *call*, before the real one
    or *after* it, and goes on once *call* waits on that transaction's locks or has
    ended. On the way out *call* is awaited, raising what it raised."""
    real = getattr(computed, name)
    tasks: list[asyncio.Task[Any]] = []

    async def racing(tx: Any, *args: Any) -> Any:
        result = await real(tx, *args) if after else None
        if not tasks:
            tasks.append(asyncio.create_task(call()))
            await _waited_on_or_done(await _pid(tx), tasks[0])
        return result if after else await real(tx, *args)

    monkeypatch.setattr(computed, name, racing)
    try:
        yield
        await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def _pid(tx: Any) -> int:
    (me,) = await query_raw_with_schema("SELECT pg_backend_pid() AS pid", client=tx)
    return me["pid"]


async def _collection(collection_id: str) -> Collection:
    found = await Collection.prisma().find_unique(where={"id": collection_id})
    assert found is not None
    return found


def _formula(name: str, expression: str) -> FieldSpec:
    return FieldSpec(name=name, type=NUMBER, formula=expression)


async def _values(user_id: str, collection: str, key: str) -> dict[str, Any]:
    row = await db.get_row(user_id, collection, key=key, organization_id=ORG)
    assert row is not None
    return row.values


async def _grown_past_8_kb(user_id: str) -> str:
    """Notes' row n1, past 8 KB once its lookup of a linked row grew: a write to
    that row grows it, and no write to n1 can shrink it."""
    await db.create_collection(
        user_id,
        "Sources",
        [FieldSpec(name="name", type=TEXT), FieldSpec(name="body", type=TEXT)],
        key_field="name",
        writer=OWNER,
        organization_id=ORG,
    )
    notes = await db.create_collection(
        user_id,
        "Notes",
        [
            FieldSpec(name="note", type=TEXT),
            *[FieldSpec(name=name, type=TEXT) for name in _TEXTS],
            FieldSpec(name="source", type=LINK, target="Sources"),
        ],
        key_field="note",
        writer=OWNER,
        organization_id=ORG,
    )
    echo = FieldSpec(name="echo", type=TEXT, formula="source.body")
    await db.change_schema(
        user_id,
        notes.id,
        SchemaChange(add_fields=[echo]),
        writer=OWNER,
        organization_id=ORG,
    )
    await db.write_rows(
        user_id,
        "Sources",
        [{"name": "s1", "body": "a"}],
        writer=SYNC,
        organization_id=ORG,
    )
    await db.write_rows(
        user_id,
        "Notes",
        [{"note": "n1", **_TEXTS, "source": "s1"}],
        writer=SYNC,
        organization_id=ORG,
    )
    await db.update_row(
        user_id,
        "Sources",
        {"body": "b" * 2_000},
        writer=SYNC,
        key="s1",
        organization_id=ORG,
    )
    assert await _stored_bytes(notes.id, "n1") > MAX_ROW_BYTES
    return notes.id


async def _stored_bytes(collection_id: str, key: str) -> int:
    row = await CollectionRow.prisma().find_first(
        where={"collectionId": collection_id, "key": key}
    )
    assert row is not None
    return len(json.dumps(row.data, ensure_ascii=False).encode())


async def _totals(user_id: str) -> tuple[Any, Any]:
    annual = await _values(user_id, "Deals", "Annual")
    pilot = await _values(user_id, "Deals", "Pilot")
    return annual["total"], pilot["total"]
