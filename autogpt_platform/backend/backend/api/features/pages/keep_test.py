"""Keeping a page's result table as a collection: every row of the workflow's
output, not the 20 the page shows, from the run the page shows."""

import uuid
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from backend.api.features.library import db as library_db
from backend.api.model import CreateGraph
from backend.data.collections import db as collections_db
from backend.data.collections.model import CollectionError, RowQuery
from backend.data.execution import GraphExecution
from backend.data.user import get_or_create_user
from backend.usecases.sample import create_test_graph
from backend.util.exceptions import NotFoundError
from backend.util.test import SpinTestServer

from . import db as pages_db
from . import keep
from .design import PageDesign

# The organization every collection and page here is made in.
ORG = "org-pages-test"

pytestmark = pytest.mark.asyncio(loop_scope="session")

INVOICES = [{"invoice": f"INV-{i}", "amount": i * 10} for i in range(1, 26)]
# The stats card's output is missing, so the page drops it: the chart is block 0
# and the table block 1.
CARDS: list[dict[str, Any]] = [
    {"type": "stats", "items": [{"label": "Total", "output": "missing"}]},
    {
        "type": "chart",
        "kind": "bar",
        "output": "invoices",
        "x_key": "invoice",
        "y_keys": ["amount"],
    },
    {
        "type": "table",
        "output": "invoices",
        "columns": [
            {"label": "Invoice", "key": "invoice"},
            {"label": "Amount", "key": "amount"},
        ],
    },
]


@pytest.fixture
async def page(server: SpinTestServer) -> dict[str, str]:
    user = await get_or_create_user(
        {
            "sub": str(uuid.uuid4()),
            "email": f"keep-{uuid.uuid4().hex[:8]}@example.com",
            "name": "Maya",
        }
    )
    graph = await server.agent_server.test_create_graph(
        CreateGraph(graph=create_test_graph()), user.id
    )
    agent = await library_db.get_library_agent_by_graph_id(user.id, graph.id)
    assert agent is not None
    design = PageDesign.model_validate(
        {
            "title": "Invoices",
            "sections": [
                {"kind": "text", "body": "Month end."},
                {"kind": "latest_result", "workflow": agent.id, "cards": CARDS},
            ],
        }
    )
    created = await pages_db.create_page(
        user.id,
        "Invoices",
        design.model_dump(mode="json", exclude_none=True),
        organization_id=ORG,
    )
    return {"user": user.id, "page": created.id, "graph": graph.id}


def _run(graph_id: str) -> GraphExecution:
    return GraphExecution.model_construct(
        id="run-1", graph_id=graph_id, outputs={"invoices": [INVOICES]}
    )


def _keep(block: int, name: str = "Invoices kept") -> keep.KeepResultTable:
    return keep.KeepResultTable(block=block, run_id="run-1", name=name)


async def test_the_whole_output_is_kept_not_the_rows_the_page_shows(
    page: dict[str, str],
) -> None:
    with patch.object(keep, "execution_db") as executions:
        executions.return_value.get_graph_execution = AsyncMock(
            return_value=_run(page["graph"])
        )
        result = await keep.keep_result_table(
            page["user"], page["page"], 1, _keep(1), organization_id=ORG
        )

    assert result.added == 25
    assert [f.name for f in result.collection.fields] == ["Invoice", "Amount"]
    rows = await collections_db.query_rows(
        page["user"],
        result.collection.id,
        RowQuery(limit=50),
        organization_id=ORG,
    )
    assert {r.values["Invoice"] for r in rows.rows} == {i["invoice"] for i in INVOICES}


async def test_a_block_that_is_no_table_is_refused(page: dict[str, str]) -> None:
    with patch.object(keep, "execution_db") as executions:
        executions.return_value.get_graph_execution = AsyncMock(
            return_value=_run(page["graph"])
        )
        with pytest.raises(CollectionError, match="isn't a table"):
            await keep.keep_result_table(
                page["user"], page["page"], 1, _keep(0), organization_id=ORG
            )


async def test_a_run_of_another_workflow_or_a_section_without_one_is_not_found(
    page: dict[str, str],
) -> None:
    with patch.object(keep, "execution_db") as executions:
        executions.return_value.get_graph_execution = AsyncMock(
            return_value=_run("someone-elses-graph")
        )
        with pytest.raises(NotFoundError, match="no longer available"):
            await keep.keep_result_table(
                page["user"], page["page"], 1, _keep(1), organization_id=ORG
            )
        with pytest.raises(NotFoundError, match="no workflow"):
            await keep.keep_result_table(
                page["user"], page["page"], 0, _keep(1), organization_id=ORG
            )
