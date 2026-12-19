"""Views, bulk row actions and add-to-page, against Postgres and the app's handlers."""

import asyncio
import uuid
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import fastapi
import pytest
from autogpt_libs.auth.dependencies import get_request_context
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from httpx import ASGITransport, AsyncClient
from prisma.models import User

from backend.api.features.pages import db as pages_db
from backend.api.features.pages import sources as page_sources
from backend.api.rest_api import app as rest_app
from backend.data.collections import db
from backend.data.collections.model import OWNER, FieldSpec, FieldType, workflow_writer
from backend.data.collections.schema import SchemaChange
from backend.data.user import get_or_create_user, get_user_by_id
from backend.util.test import SpinTestServer, acting_in

from . import filter_text, view_routes

# The organization every collection and page here is made in.
ORG = "org-pages-test"

pytestmark = pytest.mark.asyncio(loop_scope="session")

SYNC = workflow_writer("graph-ledger-sync")
BOARD = {"name": "By stage", "kind": "board", "group_by": "stage"}


@pytest.fixture
async def deals(server: SpinTestServer) -> tuple[str, str, list[str]]:
    user = await get_or_create_user(
        {
            "sub": str(uuid.uuid4()),
            "email": f"view-routes-{uuid.uuid4().hex[:8]}@example.com",
            "name": "Dana",
        }
    )
    created = await db.create_collection(
        user.id,
        "Deals",
        [
            FieldSpec(name="deal", type=FieldType.TEXT),
            FieldSpec(name="stage", type=FieldType.SELECT, options=["Open", "Won"]),
            FieldSpec(name="amount", type=FieldType.NUMBER),
        ],
        key_field="deal",
        writer=OWNER,
        organization_id=ORG,
    )
    written = await db.write_rows(
        user.id,
        created.id,
        [
            {"deal": "Brightline", "stage": "Open", "amount": 1200},
            {"deal": "Kestrel", "stage": "Won", "amount": 800},
            {"deal": "Oko", "stage": "Open", "amount": 300},
        ],
        writer=SYNC,
        organization_id=ORG,
    )
    return user.id, created.id, [r.id for r in written.rows]


@pytest.fixture
async def client(deals: tuple[str, str, list[str]]) -> AsyncIterator[AsyncClient]:
    app = fastapi.FastAPI(exception_handlers=rest_app.exception_handlers)
    app.include_router(view_routes.router, prefix="/api")
    app.dependency_overrides[get_jwt_payload] = lambda: _payload(deals[0])
    app.dependency_overrides[get_request_context] = acting_in(ORG)
    with (
        patch.object(view_routes, "is_feature_enabled", return_value=True),
        patch.object(page_sources, "is_feature_enabled", return_value=True),
    ):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as http:
            yield http


def _payload(user_id: str) -> dict[str, str]:
    return {"sub": user_id, "role": "user", "email": "dana@example.com"}


async def test_a_view_is_saved_listed_renamed_and_deleted(
    client: AsyncClient, deals: tuple[str, str, list[str]]
) -> None:
    _, collection_id, _ = deals
    base = f"/api/collections/{collection_id}/views"

    saved = await client.post(base, json=BOARD)
    assert saved.status_code == 200, saved.text
    view_id = saved.json()["id"]
    renamed = await client.put(f"{base}/{view_id}", json=BOARD | {"name": "Pipeline"})
    listed = await client.get(base)
    deleted = await client.delete(f"{base}/{view_id}")
    gone = await client.delete(f"{base}/{view_id}")

    assert renamed.json()["name"] == "Pipeline"
    assert [v["name"] for v in listed.json()] == ["Pipeline"]
    assert (deleted.status_code, gone.status_code) == (204, 404)


async def test_a_view_the_collection_cannot_show_answers_400(
    client: AsyncClient, deals: tuple[str, str, list[str]]
) -> None:
    _, collection_id, _ = deals

    refused = await client.post(
        f"/api/collections/{collection_id}/views",
        json={"name": "Nope", "kind": "board", "group_by": "amount"},
    )

    assert refused.status_code == 400
    assert "select" in refused.json()["detail"]


async def test_a_board_view_is_drawn_as_a_page_draws_it(
    client: AsyncClient, deals: tuple[str, str, list[str]]
) -> None:
    _, collection_id, _ = deals
    view = BOARD | {"conditions": [{"field": "amount", "op": "gt", "value": 500}]}

    drawn = await client.post(
        f"/api/collections/{collection_id}/views/resolve", json={"view": view}
    )

    assert drawn.status_code == 200, drawn.text
    columns = {c["option"]: c for c in drawn.json()["columns"]}
    assert [r["values"]["deal"] for r in columns["Open"]["rows"]] == ["Brightline"]
    assert [r["values"]["deal"] for r in columns["Won"]["rows"]] == ["Kestrel"]


async def test_a_view_shows_its_times_in_the_owners_zone(
    client: AsyncClient, deals: tuple[str, str, list[str]]
) -> None:
    user_id, collection_id, _ = deals
    await db.change_schema(
        user_id,
        collection_id,
        SchemaChange(add_fields=[FieldSpec(name="closes", type=FieldType.DATE)]),
        writer=OWNER,
        organization_id=ORG,
    )
    await User.prisma().update(where={"id": user_id}, data={"timezone": "Asia/Tokyo"})
    get_user_by_id.cache_delete(user_id)

    drawn = await client.post(
        f"/api/collections/{collection_id}/views/resolve",
        json={"view": {"name": "Cards", "kind": "cards"}},
    )

    assert drawn.status_code == 200, drawn.text
    zones = {c["field"]: c.get("zone") for c in drawn.json()["card_fields"]}
    assert (zones["stage"], zones["closes"]) == (None, "Asia/Tokyo")


async def test_a_collection_with_no_fields_left_answers_400_not_500(
    client: AsyncClient, deals: tuple[str, str, list[str]]
) -> None:
    user_id, collection_id, _ = deals
    await db.change_schema(
        user_id,
        collection_id,
        SchemaChange(remove_fields=["deal", "stage", "amount"]),
        writer=OWNER,
        organization_id=ORG,
    )
    base = f"/api/collections/{collection_id}/views"
    cards = {"name": "Cards", "kind": "cards"}

    drawn = await client.post(f"{base}/resolve", json={"view": cards})
    added = await client.post(f"{base}/add-to-page", json={"view": cards})

    assert (drawn.status_code, added.status_code) == (400, 400)
    assert "no fields" in drawn.json()["detail"]


async def test_chosen_rows_are_set_then_deleted(
    client: AsyncClient, deals: tuple[str, str, list[str]]
) -> None:
    user_id, collection_id, row_ids = deals
    base = f"/api/collections/{collection_id}/rows"

    set_ = await client.post(
        f"{base}/set",
        json={"row_ids": row_ids[:2], "field": "stage", "value": "Won"},
    )
    deleted = await client.post(f"{base}/delete", json={"row_ids": row_ids[1:]})

    assert set_.json() == {"changed": 2}
    assert deleted.json() == {"deleted": 2}
    info = await db.get_collection(user_id, collection_id, organization_id=ORG)
    assert info is not None and info.row_count == 1


async def test_a_view_goes_on_a_new_page_then_on_an_existing_one(
    client: AsyncClient, deals: tuple[str, str, list[str]]
) -> None:
    user_id, collection_id, _ = deals
    add = f"/api/collections/{collection_id}/views/add-to-page"
    table: dict[str, Any] = {"name": "Big deals", "hidden": ["stage"]}

    created = await client.post(add, json={"view": table})
    assert created.status_code == 200, created.text
    page_id = created.json()["id"]
    grown = await client.post(add, json={"view": BOARD, "page_id": page_id})

    assert grown.status_code == 200, grown.text
    record = await pages_db.get_page(user_id, page_id, organization_id=ORG)
    assert record is not None
    kinds = [s["kind"] for s in record.design["sections"]]
    assert kinds == ["collection_table", "collection_board"]
    assert record.design["sections"][0]["columns"] == ["deal", "amount"]
    assert record.previous_design is not None


async def test_another_users_collection_answers_404(
    client: AsyncClient, server: SpinTestServer
) -> None:
    stranger = await get_or_create_user(
        {
            "sub": str(uuid.uuid4()),
            "email": f"view-stranger-{uuid.uuid4().hex[:8]}@example.com",
            "name": "Sam",
        }
    )
    theirs = await db.create_collection(
        stranger.id,
        "Secrets",
        [FieldSpec(name="note", type=FieldType.TEXT)],
        writer=OWNER,
        organization_id=ORG,
    )

    listed = await client.get(f"/api/collections/{theirs.id}/views")
    saved = await client.post(
        f"/api/collections/{theirs.id}/views", json={"name": "Peek"}
    )

    assert (listed.status_code, saved.status_code) == (404, 404)


class _Messages:
    def __init__(self, answer: str, *, hang: bool = False):
        self.answer, self.hang, self.sent = answer, hang, {}

    async def create(self, **kwargs: Any) -> Any:
        self.sent = kwargs
        if self.hang:
            await asyncio.Event().wait()
        return SimpleNamespace(
            stop_reason="end_turn",
            content=[SimpleNamespace(type="text", text=self.answer)],
            usage=SimpleNamespace(input_tokens=900, output_tokens=60),
        )


async def test_a_sentence_comes_back_as_conditions_and_its_cost_is_logged(
    client: AsyncClient, deals: tuple[str, str, list[str]]
) -> None:
    _, collection_id, _ = deals
    answer = '{"conditions": [{"field": "stage", "op": "is", "value": "Open"}, {"field": "owner", "op": "is", "value": "Kai"}], "sort": null}'
    messages = _Messages(answer)
    logged = AsyncMock()

    with (
        patch.object(
            filter_text,
            "get_anthropic_client",
            return_value=SimpleNamespace(messages=messages),
        ),
        patch.object(filter_text, "log_platform_cost_safe", logged),
    ):
        got = await client.post(
            f"/api/collections/{collection_id}/filter-from-text",
            json={"text": "open deals of Kai's"},
        )

    assert got.status_code == 200, got.text
    assert got.json()["conditions"] == [{"field": "stage", "op": "is", "value": "Open"}]
    assert got.json()["left_out"] == ["owner is Kai"]
    assert messages.sent["model"] == filter_text.MODEL
    assert messages.sent["thinking"] == {"type": "disabled"}
    assert "open deals of Kai's" in messages.sent["messages"][0]["content"]
    [entry] = [c.args[0] for c in logged.await_args_list]
    assert (entry.input_tokens, entry.output_tokens) == (900, 60)


async def test_a_model_call_that_hangs_answers_503(
    client: AsyncClient, deals: tuple[str, str, list[str]]
) -> None:
    _, collection_id, _ = deals

    with (
        patch.object(
            filter_text,
            "get_anthropic_client",
            return_value=SimpleNamespace(messages=_Messages("{}", hang=True)),
        ),
        patch.object(filter_text, "CALL_TIMEOUT_SECONDS", 0.05),
    ):
        got = await client.post(
            f"/api/collections/{collection_id}/filter-from-text",
            json={"text": "open deals"},
        )

    assert got.status_code == 503
