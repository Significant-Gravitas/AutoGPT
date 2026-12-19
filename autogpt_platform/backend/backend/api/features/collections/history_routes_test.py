"""The routes that take back writes, against Postgres and the app's own error
handlers: a collection's history, put back, its deleted rows, and a run."""

import uuid
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import patch

import fastapi
import pytest
from autogpt_libs.auth.dependencies import get_request_context
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from httpx import ASGITransport, AsyncClient
from prisma.models import AgentGraph, AgentGraphExecution

from backend.api.rest_api import app as rest_app
from backend.data.collections import db
from backend.data.collections.model import OWNER, FieldSpec, FieldType, workflow_writer
from backend.data.user import get_or_create_user
from backend.util.test import SpinTestServer, acting_in

from . import history_routes

# The organization every collection and page here is made in.
ORG = "org-pages-test"

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest.fixture
async def owner(server: SpinTestServer) -> dict[str, Any]:
    user = await get_or_create_user(
        {
            "sub": str(uuid.uuid4()),
            "email": f"undo-{uuid.uuid4().hex[:8]}@example.com",
            "name": "Sam",
        }
    )
    graph = await AgentGraph.prisma().create(
        data={"id": str(uuid.uuid4()), "version": 1, "userId": user.id, "name": "Sync"}
    )
    run = await AgentGraphExecution.prisma().create(
        data={"agentGraphId": graph.id, "agentGraphVersion": 1, "userId": user.id}
    )
    created = await db.create_collection(
        user.id,
        "Invoices",
        [
            FieldSpec(name="invoice", type=FieldType.TEXT),
            FieldSpec(name="amount", type=FieldType.NUMBER),
        ],
        key_field="invoice",
        writer=OWNER,
        organization_id=ORG,
    )
    writer = workflow_writer(graph.id)
    await db.write_rows(
        user.id,
        "Invoices",
        [{"invoice": "INV-7", "amount": 3400}, {"invoice": "INV-8", "amount": 90}],
        writer=writer,
        organization_id=ORG,
    )
    await db.update_row(
        user.id,
        "Invoices",
        {"amount": 340},
        writer=writer,
        key="INV-7",
        run=run.id,
        organization_id=ORG,
    )
    return {"user": user.id, "collection": created.id, "run": run.id}


@pytest.fixture
async def client(
    owner: dict[str, Any],
) -> AsyncIterator[tuple[AsyncClient, dict[str, Any]]]:
    app = fastapi.FastAPI(exception_handlers=rest_app.exception_handlers)
    app.include_router(history_routes.router, prefix="/api")
    as_user = {"id": owner["user"], "flag": True}
    app.dependency_overrides[get_jwt_payload] = lambda: {
        "sub": as_user["id"],
        "role": "user",
        "email": "sam@example.com",
    }
    app.dependency_overrides[get_request_context] = acting_in(ORG)

    async def flag(*_args: Any, **_kwargs: Any) -> bool:
        return bool(as_user["flag"])

    with patch.object(history_routes, "is_feature_enabled", flag):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as http:
            yield http, as_user


async def test_the_owner_puts_back_restores_and_undoes_through_the_routes(
    client, owner
):
    http, _ = client
    base = f"/api/collections/{owner['collection']}"
    run = f"/api/collections/runs/{owner['run']}"

    history = (await http.get(f"{base}/history")).json()
    (latest, *_) = history["changes"]
    assert (latest["kind"], latest["can_put_back"], latest["run_id"]) == (
        "changed",
        ["amount"],
        owner["run"],
    )
    assert [w["label"] for w in history["writers"]] == ["Sync"]

    rows = (await http.get(f"{run}/rows")).json()
    assert (rows["total"], rows["undoable"]) == (1, 1)

    put = await http.post(f"{base}/history/{latest['id']}/put-back")
    assert put.status_code == 200, put.text
    assert put.json()["row"]["values"]["amount"] == 3400
    again = await http.post(f"{base}/history/{latest['id']}/put-back")
    assert again.status_code == 400
    assert (await http.post(f"{run}/undo")).json()["skipped"] == 1

    inv8 = await db.get_row(owner["user"], "Invoices", key="INV-8", organization_id=ORG)
    assert inv8 is not None
    await db.delete_rows(
        owner["user"], "Invoices", keys=["INV-8"], writer="user", organization_id=ORG
    )
    kept = (await http.get(f"{base}/trash")).json()
    assert [r["title"] for r in kept["rows"]] == ["INV-8"]
    restored = await http.post(f"{base}/trash/{inv8.id}/restore")
    assert restored.status_code == 200, restored.text
    await db.delete_rows(
        owner["user"], "Invoices", keys=["INV-8"], writer="user", organization_id=ORG
    )
    assert (await http.delete(f"{base}/trash/{inv8.id}")).status_code == 204
    assert (await http.delete(f"{base}/trash/{inv8.id}")).status_code == 404


async def test_without_the_flag_or_for_someone_else_the_routes_answer_404(
    client, owner
):
    http, as_user = client
    base = f"/api/collections/{owner['collection']}"
    as_user["flag"] = False
    assert (await http.get(f"{base}/history")).status_code == 404
    assert (
        await http.get(f"/api/collections/runs/{owner['run']}/rows")
    ).status_code == 404

    as_user["flag"] = True
    stranger = await get_or_create_user(
        {"sub": str(uuid.uuid4()), "email": f"s-{uuid.uuid4().hex[:6]}@example.com"}
    )
    as_user["id"] = stranger.id
    assert (await http.get(f"{base}/history")).status_code == 404
    assert (await http.get(f"{base}/trash")).status_code == 404
    rows = (await http.get(f"/api/collections/runs/{owner['run']}/rows")).json()
    assert rows["total"] == 0
