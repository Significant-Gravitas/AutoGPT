"""Formula fields against a real Postgres: worked out on every write and read
like any value, a parent's sum kept current by its children, a value read
through a link following that row, a changed formula recomputed in batches,
and the schema changes the formulas no longer fit refused."""

import uuid
from typing import Any

import pytest
from prisma.models import (
    AgentGraph,
    AgentGraphExecution,
    Collection,
    CollectionRowChange,
)

from backend.data.user import get_or_create_user
from backend.util.test import SpinTestServer

from . import computed, db
from .model import (
    Aggregate,
    CollectionError,
    Condition,
    FieldSpec,
    FieldType,
    RowQuery,
    Sort,
    workflow_writer,
)
from .schema import FieldRename, FormulaChange, SchemaChange, TypeChange

# The organization every collection and page here is made in.
ORG = "org-pages-test"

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
    with pytest.raises(CollectionError, match="'weighted' is a formula"):
        await db.change_schema(
            user_id,
            crm["deals"],
            SchemaChange(key_field="weighted"),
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


async def test_a_changed_formula_recomputes_in_batches_behind_a_marker(
    user_id: str, crm: dict[str, str], monkeypatch: pytest.MonkeyPatch
):
    await db.write_rows(
        user_id,
        "Deals",
        [{"deal": f"D{i}", "amount": i, "probability": 1} for i in range(5)],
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

    info = await db.change_schema(
        user_id,
        crm["deals"],
        SchemaChange(
            change_formulas=[FormulaChange(field="weighted", formula="amount * 2")]
        ),
        organization_id=ORG,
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
                organization_id=ORG,
            ),
        ),
        (
            "'weighted' takes its type from its formula",
            db.change_schema(
                user_id,
                crm["deals"],
                SchemaChange(change_types=[TypeChange(field="weighted", type=TEXT)]),
                organization_id=ORG,
            ),
        ),
        (
            "Formula 'weighted': '\\*' works on numbers",
            db.change_schema(
                user_id,
                crm["deals"],
                SchemaChange(change_types=[TypeChange(field="probability", type=TEXT)]),
                organization_id=ORG,
            ),
        ),
        (
            "'Deals' reads this collection. Formula 'total': No collection named 'Lines'",
            db.change_schema(
                user_id, crm["lines"], SchemaChange(rename="Items"), organization_id=ORG
            ),
        ),
        (
            "'Deals' reads this collection. Formula 'total': 'Lines' has no field "
            "named 'amount'",
            db.change_schema(
                user_id,
                crm["lines"],
                SchemaChange(remove_fields=["amount"]),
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


async def test_a_renamed_field_still_feeds_the_formulas_that_named_it(
    user_id: str, crm: dict[str, str]
):
    await db.change_schema(
        user_id,
        crm["deals"],
        SchemaChange(rename_fields=[FieldRename(field="amount", to="value")]),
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
        organization_id=ORG,
    )
    assert next(f for f in info.fields if f.name == "long").type is FieldType.CHECKBOX
    with pytest.raises(CollectionError, match="Formula 'bad': There's no field"):
        await db.create_collection(
            user_id, "Broken", [_formula("bad", "nope + 1")], organization_id=ORG
        )


async def _run(user_id: str) -> str:
    graph = await AgentGraph.prisma().create(
        data={"id": str(uuid.uuid4()), "version": 1, "userId": user_id, "name": "Prune"}
    )
    run = await AgentGraphExecution.prisma().create(
        data={"agentGraphId": graph.id, "agentGraphVersion": 1, "userId": user_id}
    )
    return run.id


def _formula(name: str, expression: str) -> FieldSpec:
    return FieldSpec(name=name, type=NUMBER, formula=expression)


async def _values(user_id: str, collection: str, key: str) -> dict[str, Any]:
    row = await db.get_row(user_id, collection, key=key, organization_id=ORG)
    assert row is not None
    return row.values


async def _totals(user_id: str) -> tuple[Any, Any]:
    annual = await _values(user_id, "Deals", "Annual")
    pilot = await _values(user_id, "Deals", "Pilot")
    return annual["total"], pilot["total"]
