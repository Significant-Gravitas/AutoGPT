"""Board, cards and chart sections, row buttons, and the CSV export, against Postgres."""

import csv
import io
import uuid
from datetime import date, timedelta
from typing import Any
from unittest.mock import AsyncMock, patch

import fastapi
import pytest
from autogpt_libs.auth.dependencies import get_request_context
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from httpx import ASGITransport, AsyncClient

from backend.api.features.library import db as library_db
from backend.api.features.pages.design import PageDesign
from backend.api.features.pages.resolved import (
    PageCollectionActivity,
    PageCollectionBoard,
    PageCollectionCards,
    PageCollectionChart,
)
from backend.api.features.pages.service import check, resolve_page
from backend.api.model import CreateGraph
from backend.api.rest_api import app as rest_app
from backend.data.collections import db as collections_db
from backend.data.collections.model import (
    OWNER,
    CollectionInfo,
    FieldSpec,
    FieldType,
    workflow_writer,
)
from backend.data.user import get_or_create_user
from backend.usecases.sample import create_test_graph
from backend.util.test import SpinTestServer, acting_in, join_org

from . import routes

pytestmark = pytest.mark.asyncio(loop_scope="session")
SOURCES_FLAG = "backend.api.features.pages.sources.is_feature_enabled"


async def _user() -> str:
    user = await get_or_create_user(
        {
            "sub": str(uuid.uuid4()),
            "email": f"board-{uuid.uuid4().hex[:8]}@example.com",
            "name": "Jonas",
        }
    )
    return user.id


@pytest.fixture
async def desk(server: SpinTestServer) -> dict[str, str]:
    """Jonas's content ideas, and a workflow of his to put on the page."""
    user_id = await _user()
    graph = await server.agent_server.test_create_graph(
        CreateGraph(graph=create_test_graph()), user_id
    )
    agent = await library_db.get_library_agent_by_graph_id(user_id, graph.id)
    assert agent is not None
    created = await collections_db.create_collection(
        user_id,
        "Content ideas",
        [
            FieldSpec(name="keyword", type=FieldType.TEXT),
            FieldSpec(name="volume", type=FieldType.NUMBER),
            FieldSpec(
                name="status",
                type=FieldType.SELECT,
                options=["New", "Drafted", "Posted"],
            ),
            FieldSpec(name="posted_on", type=FieldType.DATE),
        ],
        key_field="keyword",
        writer=OWNER,
        organization_id=await _org(user_id),
    )
    await collections_db.write_rows(
        user_id,
        created.id,
        [
            {"keyword": "cohort retention chart", "volume": 1900, "status": "New"},
            {"keyword": "cohort analysis example", "volume": 1300, "status": "Drafted"},
            {
                "keyword": "weekly cohort table",
                "volume": 480,
                "status": "Posted",
                "posted_on": "2026-11-03",
            },
            {
                "keyword": "cohort churn formula",
                "volume": 390,
                "status": "Posted",
                "posted_on": "2026-11-12",
            },
        ],
        writer=workflow_writer(graph.id),
        organization_id=await _org(user_id),
    )
    return {
        "user_id": user_id,
        "collection": created.id,
        "workflow": agent.id,
        "graph": graph.id,
    }


def _design(desk: dict[str, str], *sections: dict[str, Any]) -> PageDesign:
    return PageDesign.model_validate(
        {
            "title": "Content desk",
            "sections": [
                *sections,
                {
                    "kind": "run_form",
                    "workflow": desk["workflow"],
                    "fields": [{"input": "input_1"}, {"input": "input_2"}],
                },
            ],
        }
    )


async def _resolve(desk: dict[str, str], design: PageDesign):
    with patch(SOURCES_FLAG, AsyncMock(return_value=True)):
        sources, problems = await check(
            desk["user_id"], design, organization_id=await _org(desk["user_id"])
        )
        return await resolve_page(desk["user_id"], design, sources), problems


async def test_activity_carries_every_field_so_a_change_reads_as_its_history(desk):
    page, problems = await _resolve(
        desk,
        _design(
            desk,
            {
                "kind": "collection_activity",
                "source": {"type": "collection", "id": desk["collection"]},
            },
        ),
    )

    activity = page.sections[0]
    assert problems == []
    assert isinstance(activity, PageCollectionActivity)
    assert [(c.field, c.type) for c in activity.columns] == [
        ("keyword", FieldType.TEXT),
        ("volume", FieldType.NUMBER),
        ("status", FieldType.SELECT),
        ("posted_on", FieldType.DATE),
    ]
    assert activity.columns[2].options == ["New", "Drafted", "Posted"]
    assert activity.changes


async def test_a_board_shows_a_column_per_option_with_its_draft_button(desk):
    source = {"type": "collection", "id": desk["collection"]}
    button = {
        "label": "Draft",
        "workflow": desk["workflow"],
        "inputs": {"input_1": "Keyword", "input_2": "status"},
    }

    page, problems = await _resolve(
        desk,
        _design(
            desk,
            {
                "kind": "collection_board",
                "source": source,
                "group_by": "status",
                "card_title": "keyword",
                "card_fields": ["volume"],
                "filter": [
                    {"field": "keyword", "op": "contains", "value": "cohort"},
                    {"field": "volume", "op": "gt", "value": 0},
                    {"field": "status", "op": "not_empty"},
                ],
                "buttons": [button],
            },
        ),
    )

    board = page.sections[0]
    assert problems == []
    assert isinstance(board, PageCollectionBoard)
    assert [(c.option, c.total) for c in board.columns] == [
        ("New", 1),
        ("Drafted", 1),
        ("Posted", 2),
    ]
    assert board.columns[0].rows[0].values == {
        "keyword": "cohort retention chart",
        "volume": 1900,
        "status": "New",
    }
    assert [(b.label, b.graph_id, b.inputs) for b in board.buttons] == [
        ("Draft", desk["graph"], {"input_1": "keyword", "input_2": "status"})
    ]


async def test_cards_and_a_chart_read_the_same_rows(desk):
    source = {"type": "collection", "id": desk["collection"]}

    page, problems = await _resolve(
        desk,
        _design(
            desk,
            {
                "kind": "collection_cards",
                "source": source,
                "card_title": "keyword",
                "card_fields": ["volume", "status"],
                "sort": {"field": "volume", "direction": "desc"},
                "limit": 3,
            },
            {
                "kind": "collection_chart",
                "source": source,
                "value": "sum",
                "value_field": "volume",
                "group_by": "status",
            },
            {
                "kind": "collection_chart",
                "source": source,
                "group_by": "posted_on",
                "bucket": "week",
                "chart": "line",
                "filter": [{"field": "posted_on", "op": "not_empty"}],
            },
        ),
    )

    cards, by_status, by_week = page.sections[:3]
    assert problems == []
    assert isinstance(cards, PageCollectionCards)
    assert [r.values["keyword"] for r in cards.rows] == [
        "cohort retention chart",
        "cohort analysis example",
        "weekly cohort table",
    ]
    assert cards.total == 4
    assert isinstance(by_status, PageCollectionChart) and by_status.block
    assert by_status.block.x_labels == ["New", "Drafted", "Posted"]
    assert by_status.block.series[0].values == [1900.0, 1300.0, 870.0]
    assert isinstance(by_week, PageCollectionChart) and by_week.block
    assert by_week.block.x_labels == ["Week of 2026-11-02", "Week of 2026-11-09"]


@pytest.mark.parametrize("by_workflow", [True, False], ids=["a workflow's", "owner's"])
async def test_a_board_cards_and_a_chart_say_whose_names_they_show(desk, by_workflow):
    made = await collections_db.create_collection(
        desk["user_id"],
        "Pipeline",
        [
            FieldSpec(name="stage", type=FieldType.SELECT, options=["New", "Won"]),
            FieldSpec(name="deal", type=FieldType.TEXT),
            FieldSpec(name="photo", type=FieldType.FILE),
        ],
        writer=workflow_writer(desk["graph"]) if by_workflow else OWNER,
        organization_id=await _org(desk["user_id"]),
    )
    source = {"type": "collection", "id": made.id}

    page, problems = await _resolve(
        desk,
        _design(
            desk,
            {
                "kind": "collection_board",
                "source": source,
                "group_by": "stage",
                "card_title": "deal",
                "image_field": "Photo",
            },
            {
                "kind": "collection_cards",
                "source": source,
                "card_title": "deal",
                "card_fields": ["stage"],
                "image_field": "Photo",
            },
            {"kind": "collection_chart", "source": source, "group_by": "stage"},
        ),
    )

    board, cards, chart = page.sections[:3]
    assert problems == []
    assert isinstance(board, PageCollectionBoard)
    assert isinstance(cards, PageCollectionCards)
    assert isinstance(chart, PageCollectionChart)
    assert [
        board.collection_named_from_outside,
        board.card_title.named_from_outside,
        cards.collection_named_from_outside,
        cards.card_fields[0].named_from_outside,
        chart.collection_named_from_outside,
    ] == [by_workflow] * 5
    assert (board.image_field, cards.image_field) == ("photo", "photo")


async def test_a_chart_draws_its_latest_50_groups_and_clips_a_long_label(desk):
    long_status = "Waiting on the client's legal team to sign the revised statement"
    days = [
        {"keyword": f"day {i}", "posted_on": str(date(2026, 9, 1) + timedelta(i))}
        for i in range(50)
    ]
    await collections_db.write_rows(
        desk["user_id"],
        desk["collection"],
        [*days, {"keyword": "held up", "status": long_status}],
        writer="otto",
        organization_id=await _org(desk["user_id"]),
    )
    source = {"type": "collection", "id": desk["collection"]}

    page, problems = await _resolve(
        desk,
        _design(
            desk,
            {
                "kind": "collection_chart",
                "source": source,
                "title": "T" * 120,
                "group_by": "posted_on",
                "bucket": "day",
                "filter": [{"field": "posted_on", "op": "not_empty"}],
            },
            {"kind": "collection_chart", "source": source, "group_by": "status"},
            # "held up" has a status and no volume: nothing to average.
            {
                "kind": "collection_chart",
                "source": source,
                "group_by": "status",
                "value": "average",
                "value_field": "volume",
            },
        ),
    )

    by_day, by_status, average = page.sections[:3]
    assert problems == []
    assert isinstance(by_day, PageCollectionChart) and by_day.block
    assert by_day.block.title == "T" * 101 + "… · 50 of 52 points"
    assert by_day.block.x_labels[-1] == "2026-11-12"
    assert isinstance(by_status, PageCollectionChart) and by_status.block
    assert by_status.block.x_labels[-2] == long_status[:59] + "…"
    assert isinstance(average, PageCollectionChart) and average.block
    assert long_status[:59] + "…" not in average.block.x_labels


@pytest.mark.parametrize(
    "section, message",
    [
        (
            {
                "kind": "collection_board",
                "group_by": "keyword",
                "card_title": "keyword",
            },
            "a board groups by a select field",
        ),
        (
            {"kind": "collection_chart", "group_by": "volume"},
            "a chart groups by a select or a date field",
        ),
        (
            {
                "kind": "collection_cards",
                "card_title": "keyword",
                "image_field": "keyword",
            },
            "a card's picture comes from a file field",
        ),
        (
            {
                "kind": "collection_board",
                "group_by": "status",
                "card_title": "keyword",
                "image_field": "keyword",
            },
            "a card's picture comes from a file field",
        ),
        (
            {
                "kind": "collection_cards",
                "card_title": "keyword",
                "buttons": [
                    {
                        "label": "Go",
                        "workflow": "WORKFLOW",
                        "inputs": {"topic": "keyword"},
                    }
                ],
            },
            "has no input named 'topic'",
        ),
        (
            {
                "kind": "collection_cards",
                "card_title": "keyword",
                "buttons": [
                    {
                        "label": "Go",
                        "workflow": "elsewhere",
                        "inputs": {"input_1": "keyword"},
                    }
                ],
            },
            "names a workflow that has no section on this page",
        ),
        (
            {
                "kind": "collection_cards",
                "card_title": "keyword",
                "buttons": [
                    {
                        "label": "Go",
                        "workflow": "WORKFLOW",
                        "inputs": {"input_1": "keyword"},
                    }
                ],
            },
            "button leaves out required input 'input_2'",
        ),
    ],
    ids=[
        "board on text",
        "chart on number",
        "cards pictured by text",
        "board pictured by text",
        "missing input",
        "workflow off the page",
        "required input left out",
    ],
)
async def test_a_section_that_does_not_fit_says_why(desk, section, message):
    for button in section.get("buttons", []):
        if button["workflow"] == "WORKFLOW":
            button["workflow"] = desk["workflow"]
    source = {"type": "collection", "id": desk["collection"]}

    _, problems = await _resolve(desk, _design(desk, {**section, "source": source}))

    assert any(message in p.message for p in problems), problems


async def test_a_field_name_that_reads_as_a_formula_is_inert_in_the_export():
    info = CollectionInfo.model_validate(
        {
            "id": "c1",
            "name": "Leads",
            "fields": [
                {"name": '=HYPERLINK("x")', "type": "text"},
                {"name": "company", "type": "text"},
            ],
            "revision": 1,
            "updated_at": "2026-11-22T09:00:00Z",
        }
    )

    # The header is the export's first chunk, written before any row is read.
    pages = routes.csv_pages("user-1", info, organization_id="org-1")
    header = next(csv.reader(io.StringIO(await anext(pages))))
    await pages.aclose()

    assert header == ['\'=HYPERLINK("x")', "company"]


async def test_the_export_is_every_row_with_formulas_made_inert(desk):
    user_id = desk["user_id"]
    await collections_db.write_rows(
        user_id,
        desk["collection"],
        [{"keyword": '=HYPERLINK("x")', "volume": -40, "status": "New"}],
        writer="otto",
        organization_id=await _org(user_id),
    )
    app = fastapi.FastAPI(exception_handlers=rest_app.exception_handlers)
    app.include_router(routes.router, prefix="/api")
    as_user = {"id": user_id}
    app.dependency_overrides[get_jwt_payload] = lambda: {
        "sub": as_user["id"],
        "role": "user",
        "email": "jonas@example.com",
    }
    app.dependency_overrides[get_request_context] = acting_in()

    with patch.object(routes, "is_feature_enabled", AsyncMock(return_value=True)):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as http:
            mine = await http.get(f"/api/collections/{desk['collection']}/export")
            rename = await http.patch(
                f"/api/collections/{desk['collection']}", json={"rename": "請求書"}
            )
            renamed = await http.get(f"/api/collections/{desk['collection']}/export")
            as_user["id"] = await _user()
            theirs = await http.get(f"/api/collections/{desk['collection']}/export")

    rows = list(csv.reader(io.StringIO(mine.text)))
    assert mine.status_code == 200
    assert mine.headers["content-type"].startswith("text/csv")
    assert 'filename="Content ideas.csv"' in mine.headers["content-disposition"]
    assert rows[0] == ["keyword", "volume", "status", "posted_on"]
    assert len(rows) == 6
    assert ['\'=HYPERLINK("x")', "-40", "New", ""] in rows
    assert rename.status_code == 200 and renamed.status_code == 200
    assert renamed.headers["content-disposition"] == (
        "attachment; filename*=UTF-8''%E8%AB%8B%E6%B1%82%E6%9B%B8.csv"
    )
    assert theirs.status_code == 404


async def _org(user_id: str) -> str:
    """The org ``test_create_graph`` files the user's workflows in, which the
    user's requests, chats and runs here act in too."""
    organization_id = f"test-org-{user_id}"
    await join_org(user_id, organization_id)
    return organization_id
