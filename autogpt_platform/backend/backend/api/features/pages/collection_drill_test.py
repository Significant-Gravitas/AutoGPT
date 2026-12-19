"""A page's number, board column or chart bar carries the conditions that list
its rows, and those conditions find exactly the rows the number counted."""

import uuid
from unittest.mock import AsyncMock, patch

import pytest

from backend.data.collections import db as collections_db
from backend.data.collections.model import (
    OWNER,
    FieldSpec,
    FieldType,
    RowQuery,
    workflow_writer,
)
from backend.data.user import get_or_create_user
from backend.util.test import SpinTestServer

from .design import PageDesign
from .resolved import (
    Drill,
    PageCollectionBoard,
    PageCollectionChart,
    PageCollectionNumbers,
)
from .service import check, resolve_page

# The organization every collection and page here is made in.
ORG = "org-pages-test"

pytestmark = pytest.mark.asyncio(loop_scope="session")

ROWS = [
    ("INV-1", 400, "Paid", "2026-11-03"),
    ("INV-2", 1200, "Needs review", "2026-11-09"),
    # A Sunday, the last day of INV-2's week.
    ("INV-3", 800, "Needs review", "2026-11-15"),
    ("INV-4", 50, None, "2026-12-01"),
    ("INV-5", 60, "Paid", None),
]


@pytest.fixture
async def invoices(server: SpinTestServer) -> tuple[str, str]:
    user = await get_or_create_user(
        {
            "sub": str(uuid.uuid4()),
            "email": f"drill-{uuid.uuid4().hex[:8]}@example.com",
            "name": "Ines",
        }
    )
    created = await collections_db.create_collection(
        user.id,
        "Invoices",
        [
            FieldSpec(name="invoice", type=FieldType.TEXT),
            FieldSpec(name="amount", type=FieldType.NUMBER, unit="$"),
            FieldSpec(
                name="status", type=FieldType.SELECT, options=["Paid", "Needs review"]
            ),
            FieldSpec(name="due", type=FieldType.DATE),
        ],
        key_field="invoice",
        writer=OWNER,
        organization_id=ORG,
    )
    await collections_db.write_rows(
        user.id,
        "Invoices",
        [{"invoice": i, "amount": a, "status": s, "due": d} for i, a, s, d in ROWS],
        writer=workflow_writer("graph-billing"),
        organization_id=ORG,
    )
    return user.id, created.id


async def test_each_number_bar_and_column_lists_the_rows_it_counted(
    invoices: tuple[str, str],
):
    user_id, collection = invoices
    big = {"field": "amount", "op": "gte", "value": 100}
    numbers, board, by_status, by_week, by_month, by_day = await _resolve(
        user_id,
        collection,
        [
            {
                "kind": "collection_numbers",
                "numbers": [
                    {"label": "Open", "op": "count", "filter": [_review()]},
                    {"label": "All", "op": "sum", "field": "amount"},
                ],
            },
            {
                "kind": "collection_board",
                "group_by": "status",
                "card_title": "invoice",
                "filter": [big],
            },
            _chart("status", filter=[big]),
            _chart("due", bucket="week"),
            _chart("due", bucket="month"),
            _chart("due", bucket="day"),
        ],
    )

    assert isinstance(numbers, PageCollectionNumbers)
    assert await _found(user_id, collection, numbers.drills) == [
        ["INV-2", "INV-3"],
        ["INV-1", "INV-2", "INV-3", "INV-4", "INV-5"],
    ]
    assert isinstance(board, PageCollectionBoard)
    assert [c.option for c in board.columns] == ["Paid", "Needs review"]
    assert await _found(user_id, collection, [c.drill for c in board.columns]) == [
        ["INV-1"],
        ["INV-2", "INV-3"],
    ]
    for chart, listed in [
        (by_status, [["INV-1"], ["INV-2", "INV-3"]]),
        (by_week, [["INV-1"], ["INV-2", "INV-3"], ["INV-4"], ["INV-5"]]),
        (by_month, [["INV-1", "INV-2", "INV-3"], ["INV-4"], ["INV-5"]]),
        (by_day, [["INV-1"], ["INV-2"], ["INV-3"], ["INV-4"], ["INV-5"]]),
    ]:
        assert isinstance(chart, PageCollectionChart) and chart.block is not None
        counted = [int(v) for v in chart.block.series[0].values]
        assert counted == [len(rows) for rows in listed]
        assert await _found(user_id, collection, chart.drills) == listed


async def test_a_bar_one_query_cant_list_has_no_drill(invoices: tuple[str, str]):
    user_id, collection = invoices
    many = [
        {"field": "amount", "op": "gte", "value": 1},
        {"field": "invoice", "op": "not_empty"},
    ]
    by_month, by_status = await _resolve(
        user_id,
        collection,
        [_chart("due", bucket="month", filter=many), _chart("status", filter=many)],
    )

    assert isinstance(by_month, PageCollectionChart)
    # A month takes two conditions; the rows with no date take one.
    assert [d is None for d in by_month.drills] == [True, True, False]
    assert isinstance(by_status, PageCollectionChart)
    assert by_status.drills and all(d is not None for d in by_status.drills)


async def test_a_day_left_off_an_average_chart_takes_its_drill_with_it(
    invoices: tuple[str, str],
):
    user_id, collection = invoices
    # No amount, so the 20th has no average to plot.
    await collections_db.write_rows(
        user_id,
        "Invoices",
        [{"invoice": "INV-6", "due": "2026-11-20"}],
        writer=workflow_writer("graph-billing"),
        organization_id=ORG,
    )

    (by_day,) = await _resolve(
        user_id,
        collection,
        [_chart("due", bucket="day", value="average", value_field="amount")],
    )

    assert isinstance(by_day, PageCollectionChart) and by_day.block is not None
    assert len(by_day.block.x_labels) == len(by_day.drills) == 5
    assert await _found(user_id, collection, by_day.drills) == [
        ["INV-1"],
        ["INV-2"],
        ["INV-3"],
        ["INV-4"],
        ["INV-5"],
    ]


def _chart(group: str, **extra: object) -> dict[str, object]:
    return {"kind": "collection_chart", "group_by": group, **extra}


def _review() -> dict[str, object]:
    return {"field": "status", "op": "is", "value": "Needs review"}


async def _resolve(user_id: str, collection: str, sections: list[dict]) -> list:
    source = {"type": "collection", "id": collection}
    design = PageDesign.model_validate(
        {
            "title": "Invoices",
            "sections": [{**s, "source": source} for s in sections],
        }
    )
    with patch(
        "backend.api.features.pages.sources.is_feature_enabled",
        AsyncMock(return_value=True),
    ):
        sources, problems = await check(user_id, design, organization_id=ORG)
        assert problems == []
        page = await resolve_page(user_id, design, sources)
    return page.sections


async def _found(user_id: str, collection: str, drills: list[Drill]) -> list:
    """The invoices each drill finds, as the collection page would list them."""
    found = []
    for drill in drills:
        assert drill is not None
        page = await collections_db.query_rows(
            user_id,
            collection,
            RowQuery(conditions=drill, limit=50),
            organization_id=ORG,
        )
        found.append(sorted(str(r.values["invoice"]) for r in page.rows))
    return found
