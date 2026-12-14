"""File fields against a real Postgres: a cell holds references to the owner's
workspace files, checked on write and marked when a file has since been
deleted; another user's file is refused, clearing a cell leaves the file, and a
rule hands a workflow the file as a workspace:// reference."""

import uuid
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock, patch

import fastapi
import pytest
from autogpt_libs.auth.dependencies import get_request_context
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from httpx import ASGITransport, AsyncClient
from prisma.models import (
    Collection,
    CollectionRow,
    CollectionRule,
    UserWorkspace,
    UserWorkspaceFile,
)

from backend.api.features.collections import routes
from backend.api.rest_api import app as rest_app
from backend.data.user import get_or_create_user
from backend.data.workspace import WorkspaceFile
from backend.util.test import SpinTestServer, acting_in

from . import db, rule_dispatch
from .model import (
    CollectionError,
    Condition,
    FieldSpec,
    FieldType,
    RowQuery,
    workflow_writer,
)
from .schema import SchemaChange, TypeChange

# The organization every collection and page here is made in.
ORG = "org-pages-test"

pytestmark = pytest.mark.asyncio(loop_scope="session")

INTAKE = workflow_writer("graph-receipts")


async def _user() -> str:
    user = await get_or_create_user(
        {
            "sub": str(uuid.uuid4()),
            "email": f"files-{uuid.uuid4().hex[:8]}@example.com",
            "name": "Noor",
        }
    )
    return user.id


async def _files(user_id: str, names: list[str]) -> list[str]:
    workspace = await UserWorkspace.prisma().create(data={"userId": user_id})
    ids = []
    for name in names:
        mime = "image/png" if name.endswith(".png") else "application/pdf"
        made = await UserWorkspaceFile.prisma().create(
            data={
                "workspaceId": workspace.id,
                "name": name,
                "path": f"/{name}",
                "storagePath": f"local://{uuid.uuid4().hex}",
                "mimeType": mime,
                "sizeBytes": 1200,
            }
        )
        ids.append(made.id)
    return ids


@pytest.fixture
async def expenses(server: SpinTestServer) -> dict[str, Any]:
    """Noor's expenses with a receipt field, seven of her files, and one of
    someone else's."""
    user_id = await _user()
    created = await db.create_collection(
        user_id,
        "Expenses",
        [
            FieldSpec(name="item", type=FieldType.TEXT),
            FieldSpec(name="receipt", type=FieldType.FILE),
        ],
        key_field="item",
        organization_id=ORG,
    )
    mine = await _files(user_id, [f"receipt-{n}.pdf" for n in range(6)] + ["lunch.png"])
    theirs = await _files(await _user(), ["payslip.pdf"])
    return {"user": user_id, "id": created.id, "mine": mine, "theirs": theirs[0]}


async def test_a_reference_is_checked_and_reads_back_as_the_owners_file(expenses):
    user, mine = expenses["user"], expenses["mine"]
    await db.write_rows(
        user,
        "Expenses",
        [{"item": "Taxi", "receipt": f"workspace://{mine[0]}"}],
        writer=INTAKE,
        organization_id=ORG,
    )

    taxi = await db.get_row(user, "Expenses", key="Taxi", organization_id=ORG)
    assert taxi is not None
    assert taxi.values["receipt"] == [
        {
            "file_id": mine[0],
            "name": "receipt-0.pdf",
            "mime": "application/pdf",
            "size": 1200,
            "removed": False,
        }
    ]


@pytest.mark.parametrize(
    "written",
    [
        lambda f: f"workspace://{f}",
        lambda f: {"file_id": f, "name": "mine.pdf", "mime": "image/png", "size": 1},
    ],
    ids=["reference", "made-up details"],
)
async def test_another_users_file_is_refused(expenses, written):
    with pytest.raises(CollectionError, match="There's no file"):
        await db.write_rows(
            expenses["user"],
            "Expenses",
            [{"item": "Payslip", "receipt": written(expenses["theirs"])}],
            writer=INTAKE,
            organization_id=ORG,
        )
    assert (
        await db.get_row(
            expenses["user"], "Expenses", key="Payslip", organization_id=ORG
        )
        is None
    )


async def test_five_files_fit_in_a_cell_and_a_sixth_is_refused(expenses):
    user, mine = expenses["user"], expenses["mine"]
    refs = [f"workspace://{f}" for f in mine[:6]]
    await db.write_rows(
        user,
        "Expenses",
        [{"item": "Trip", "receipt": refs[:5]}],
        writer=INTAKE,
        organization_id=ORG,
    )

    with pytest.raises(CollectionError, match="at most 5 files"):
        await db.write_rows(
            user,
            "Expenses",
            [{"item": "Trip", "receipt": refs}],
            writer=INTAKE,
            match_on_key=True,
            organization_id=ORG,
        )
    with pytest.raises(CollectionError, match="by its path"):
        await db.write_rows(
            user,
            "Expenses",
            [{"item": "Path", "receipt": "workspace:///receipt-0.pdf"}],
            writer=INTAKE,
            organization_id=ORG,
        )
    trip = await db.get_row(user, "Expenses", key="Trip", organization_id=ORG)
    assert trip is not None and len(trip.values["receipt"]) == 5


async def test_a_deleted_file_reads_as_removed_and_clearing_a_cell_keeps_it(
    expenses,
):
    user, mine = expenses["user"], expenses["mine"]
    await db.write_rows(
        user,
        "Expenses",
        [{"item": "Hotel", "receipt": [f"workspace://{f}" for f in mine[:2]]}],
        writer=INTAKE,
        organization_id=ORG,
    )
    await UserWorkspaceFile.prisma().update(
        where={"id": mine[0]}, data={"isDeleted": True}
    )

    hotel = await db.get_row(user, "Expenses", key="Hotel", organization_id=ORG)
    assert hotel is not None
    assert [r["removed"] for r in hotel.values["receipt"]] == [True, False]

    kept = await db.edit_row(
        user,
        expenses["id"],
        hotel.id,
        {"receipt": [{"file_id": mine[0]}, {"file_id": mine[1]}]},
        based_on=hotel.revision,
        organization_id=ORG,
    )
    assert [r["file_id"] for r in kept.values["receipt"]] == mine[:2]
    cleared = await db.edit_row(
        user,
        expenses["id"],
        hotel.id,
        {"receipt": None},
        based_on=kept.revision,
        organization_id=ORG,
    )

    assert cleared.values.get("receipt") is None
    still = await UserWorkspaceFile.prisma().find_unique(where={"id": mine[1]})
    assert still is not None and not still.isDeleted


async def test_history_names_the_files_added_and_removed(expenses):
    user, mine = expenses["user"], expenses["mine"]
    await db.write_rows(
        user,
        "Expenses",
        [{"item": "Dinner", "receipt": f"workspace://{mine[6]}"}],
        writer=INTAKE,
        organization_id=ORG,
    )
    await db.write_rows(
        user,
        "Expenses",
        [{"item": "Dinner", "receipt": f"workspace://{mine[1]}"}],
        writer=INTAKE,
        match_on_key=True,
        organization_id=ORG,
    )

    dinner = await db.get_row(user, "Expenses", key="Dinner", organization_id=ORG)
    assert dinner is not None
    changed = [
        c.changes["receipt"]
        for c in await db.row_history(
            user, expenses["id"], dinner.id, organization_id=ORG
        )
        if c.kind == "changed" and "receipt" in c.changes
    ]
    assert [(c.old, c.new) for c in changed] == [(["lunch.png"], ["receipt-1.pdf"])]
    (stored,) = [c.stored for c in changed]
    assert stored is not None
    assert [r["file_id"] for r in stored.old] == [mine[6]]
    assert [r["file_id"] for r in stored.new] == [mine[1]]


async def test_a_file_field_filters_by_empty_and_is_never_a_key_title_or_retyped(
    expenses,
):
    user, mine = expenses["user"], expenses["mine"]
    await db.write_rows(
        user,
        "Expenses",
        [{"item": "Fuel", "receipt": f"workspace://{mine[2]}"}, {"item": "Parking"}],
        writer=INTAKE,
        organization_id=ORG,
    )

    with_receipt = await db.query_rows(
        user,
        expenses["id"],
        RowQuery(conditions=[Condition(field="receipt", op="not_empty")]),
        organization_id=ORG,
    )
    assert [r.key for r in with_receipt.rows] == ["Fuel"]
    with pytest.raises(CollectionError, match="empty or not_empty only"):
        await db.query_rows(
            user,
            expenses["id"],
            RowQuery(conditions=[Condition(field="receipt", op="is", value="x")]),
            organization_id=ORG,
        )
    for change, refusal in [
        (SchemaChange(key_field="receipt"), "can't be the key"),
        (SchemaChange(title_field="receipt"), "can't be titled"),
        (
            SchemaChange(
                change_types=[TypeChange(field="receipt", type=FieldType.TEXT)]
            ),
            "to or from files",
        ),
    ]:
        with pytest.raises(CollectionError, match=refusal):
            await db.change_schema(user, expenses["id"], change, organization_id=ORG)


async def test_a_rule_hands_the_workflow_the_first_file_as_a_reference(expenses):
    user, mine = expenses["user"], expenses["mine"]
    await db.write_rows(
        user,
        "Expenses",
        [{"item": "Flight", "receipt": [f"workspace://{f}" for f in mine[3:5]]}],
        writer=INTAKE,
        organization_id=ORG,
    )
    flight = await db.get_row(user, "Expenses", key="Flight", organization_id=ORG)
    assert flight is not None
    collection = await Collection.prisma().find_unique(where={"id": expenses["id"]})
    row = await CollectionRow.prisma().find_unique(where={"id": flight.id})
    assert collection is not None and row is not None
    rule = CollectionRule.model_construct(
        userId=user,
        inputs={"document": "receipt", "what": "item"},
        Collection=collection,
    )

    assert await rule_dispatch._inputs(rule, row) == {
        "document": f"workspace://{mine[3]}",
        "what": "Flight",
    }


@pytest.fixture
async def client(expenses) -> AsyncIterator[tuple[AsyncClient, dict[str, Any]]]:
    app = fastapi.FastAPI(exception_handlers=rest_app.exception_handlers)
    app.include_router(routes.router, prefix="/api")
    as_user = {"id": expenses["user"]}
    app.dependency_overrides[get_jwt_payload] = lambda: {
        "sub": as_user["id"],
        "role": "user",
        "email": "noor@example.com",
    }
    app.dependency_overrides[get_request_context] = acting_in(ORG)

    async def flag(*_args: Any, **_kwargs: Any) -> bool:
        return True

    with patch.object(routes, "is_feature_enabled", flag):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as http:
            yield http, as_user


@patch("backend.api.features.workspace.service.WorkspaceManager")
async def test_an_upload_lands_in_the_collections_folder_beside_a_namesake(
    manager, client, expenses
):
    http, as_user = client
    stored = WorkspaceFile(
        id="file-new",
        workspace_id="ws",
        created_at="2026-11-29T01:00:00Z",
        updated_at="2026-11-29T01:00:00Z",
        name="receipt (1).pdf",
        path="/Collections/Expenses/receipt (1).pdf",
        storage_path="local://x",
        mime_type="application/pdf",
        size_bytes=1200,
    )
    manager.return_value.write_file = AsyncMock(return_value=stored)
    url = f"/api/collections/{expenses['id']}/files"
    upload = {"file": ("receipt.pdf", b"%PDF-1.4", "application/pdf")}

    response = await http.post(url, files=upload)
    as_user["id"] = await _user()
    stranger = await http.post(url, files=upload)

    assert response.status_code == 200
    assert response.json() == {
        "file_id": "file-new",
        "name": "receipt (1).pdf",
        "mime": "application/pdf",
        "size": 1200,
        "removed": False,
    }
    kwargs = manager.return_value.write_file.call_args.kwargs
    assert kwargs["path"] == "/Collections/Expenses/receipt.pdf"
    assert kwargs["rename_on_conflict"] is True
    assert kwargs["overwrite"] is False
    assert stranger.status_code == 404
    assert manager.return_value.write_file.await_count == 1
