"""File fields against a real Postgres: a cell holds references to the owner's
workspace files, checked on write and marked when a file has since been
deleted; another user's file is refused, clearing a cell leaves the file, a
rule hands a workflow the file as a workspace:// reference, and an upload is
filed in its collection's folder in the owner's files."""

import uuid
from collections.abc import AsyncIterator, Iterator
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
    UserWorkspaceFolder,
)

from backend.api.features.collections import routes
from backend.api.features.library.exceptions import FolderValidationError
from backend.api.rest_api import app as rest_app
from backend.blocks.collections import AddToCollectionBlock
from backend.data.execution import ExecutionContext
from backend.data.user import get_or_create_user
from backend.data.workspace import WorkspaceFile
from backend.data.workspace_scope import WorkspaceScope
from backend.util.test import SpinTestServer, acting_in

from . import db, files, rule_dispatch
from .model import (
    OTTO,
    OWNER,
    CollectionError,
    Condition,
    FieldSpec,
    FieldType,
    RowQuery,
    expert_writer,
    workflow_writer,
)
from .schema import SchemaChange, TypeChange
from .tenancy import Tenancy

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
        writer=OWNER,
        organization_id=ORG,
    )
    mine = await _files(user_id, [f"receipt-{n}.pdf" for n in range(6)] + ["lunch.png"])
    theirs = await _files(await _user(), ["payslip.pdf"])
    return {"user": user_id, "id": created.id, "mine": mine, "theirs": theirs[0]}


@pytest.mark.parametrize("by_owner", [False, True], ids=["workflow", "owner"])
async def test_a_reference_is_checked_and_reads_back_as_the_owners_file(
    expenses, by_owner: bool
):
    user, mine = expenses["user"], expenses["mine"]
    row = {"item": "Taxi", "receipt": f"workspace://{mine[0]}"}
    if by_owner:
        await db.add_row(user, expenses["id"], row, organization_id=ORG)
    else:
        await db.write_rows(user, "Expenses", [row], writer=INTAKE, organization_id=ORG)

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
    # Even the owner's own file reads as from outside: its details are Files'.
    assert "receipt" in taxi.outside_values()


@pytest.mark.parametrize(
    "written",
    [
        lambda f: f"workspace://{f}",
        lambda f: {"file_id": f, "name": "mine.pdf", "mime": "image/png", "size": 1},
    ],
    ids=["reference", "made-up details"],
)
async def test_another_users_file_is_refused(expenses, written):
    row = {"item": "Payslip", "receipt": written(expenses["theirs"])}
    with pytest.raises(CollectionError, match="There's no file"):
        await db.write_rows(
            expenses["user"], "Expenses", [row], writer=INTAKE, organization_id=ORG
        )
    # The owner's own add from the app is checked the same way.
    with pytest.raises(CollectionError, match="There's no file"):
        await db.add_row(expenses["user"], expenses["id"], row, organization_id=ORG)
    assert (
        await db.get_row(
            expenses["user"], "Expenses", key="Payslip", organization_id=ORG
        )
        is None
    )


@pytest.mark.parametrize(
    "path, writer, refused, copied",
    [
        ("/sessions/chat-b/secret.pdf", expert_writer("expert-a"), True, False),
        ("/sessions/chat-a/notes.pdf", expert_writer("expert-a"), False, False),
        ("/receipts/lunch.png", expert_writer("expert-a"), False, False),
        ("/sessions/chat-b/secret.pdf", OTTO, False, False),
        ("/sessions/chat-b/secret.pdf", "a workflow expert-a runs", True, False),
        ("/sessions/chat-b/secret.pdf", expert_writer("expert-a"), True, True),
    ],
)
async def test_an_expert_writes_only_files_in_its_scope(
    expenses,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    writer: str,
    refused: bool,
    copied: bool,
):
    """Expert A, in its chat-a, reads its own conversations and Noor's own files,
    never another expert's conversation in chat-b."""
    scope = WorkspaceScope(
        expert_id="expert-a", session_ids=["chat-a"], reads_user_files=True
    )
    monkeypatch.setattr(
        db, "resolve_expert_workspace_scope", AsyncMock(return_value=scope)
    )
    monkeypatch.setattr(
        AddToCollectionBlock,
        "_guard",
        AsyncMock(return_value=Tenancy(organization_id=ORG)),
    )
    user = expenses["user"]
    workspace = await UserWorkspace.prisma().find_unique(where={"userId": user})
    assert workspace is not None
    made = await UserWorkspaceFile.prisma().create(
        data={
            "workspaceId": workspace.id,
            "name": path.rsplit("/", 1)[1],
            "path": path,
            "storagePath": f"local://{uuid.uuid4().hex}",
            "mimeType": "application/pdf",
            "sizeBytes": 1200,
        }
    )
    row = {"item": "Taxi", "receipt": f"workspace://{made.id}"}
    if copied:
        # The owner attached it to the receipt; the expert names it there and in a
        # new cell, where the receipt holding it exempts nothing.
        await db.add_row(user, expenses["id"], row, organization_id=ORG)
        copy = SchemaChange(add_fields=[FieldSpec(name="copy", type=FieldType.FILE)])
        await db.change_schema(
            user, "Expenses", copy, writer=OWNER, organization_id=ORG
        )
        row = {**row, "copy": row["receipt"]}

    async def write() -> None:
        if writer.startswith("expert:") or writer == OTTO:
            await db.write_rows(
                user,
                "Expenses",
                [row],
                writer=writer,
                session="chat-a",
                match_on_key=copied,
                organization_id=ORG,
            )
            return
        block = AddToCollectionBlock()
        async for _ in block.run(
            block.input_schema(collection="Expenses", row=row),
            user_id=user,
            graph_id=str(uuid.uuid4()),
            graph_version=1,
            node_exec_id=str(uuid.uuid4()),
            execution_context=ExecutionContext(
                user_id=user, expert_id="expert-a", session_id="chat-a"
            ),
        ):
            pass

    if refused:
        with pytest.raises(
            CollectionError, match="outside this expert's scope"
        ) as stopped:
            await write()
        assert made.id in str(stopped.value) and made.name not in str(stopped.value)
        after = await db.get_row(user, "Expenses", key="Taxi", organization_id=ORG)
        assert (after.values.get("copy") if copied else after) is None
        return
    await write()
    taxi = await db.get_row(user, "Expenses", key="Taxi", organization_id=ORG)
    assert taxi is not None and taxi.values["receipt"][0]["file_id"] == made.id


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
    await UserWorkspaceFile.prisma().update(
        where={"id": mine[1]}, data={"name": "taxi.pdf"}
    )

    hotel = await db.get_row(user, "Expenses", key="Hotel", organization_id=ORG)
    assert hotel is not None
    assert [r["removed"] for r in hotel.values["receipt"]] == [True, False]
    # A live file reads as it is in Files now; a deleted one as it was stored.
    assert [r["name"] for r in hotel.values["receipt"]] == ["receipt-0.pdf", "taxi.pdf"]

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


async def test_accepting_a_held_file_the_owner_deleted_is_refused(expenses):
    user, mine = expenses["user"], expenses["mine"]
    await db.write_rows(
        user, "Expenses", [{"item": "Taxi"}], writer=INTAKE, organization_id=ORG
    )
    taxi = await db.get_row(user, "Expenses", key="Taxi", organization_id=ORG)
    assert taxi is not None
    taxi = await db.edit_row(
        user,
        expenses["id"],
        taxi.id,
        {"receipt": f"workspace://{mine[0]}"},
        based_on=taxi.revision,
        organization_id=ORG,
    )
    await db.write_rows(
        user,
        "Expenses",
        [{"item": "Taxi", "receipt": f"workspace://{mine[1]}"}],
        writer=INTAKE,
        match_on_key=True,
        organization_id=ORG,
    )
    await UserWorkspaceFile.prisma().update(
        where={"id": mine[1]}, data={"isDeleted": True}
    )
    held = await db.get_row(user, "Expenses", key="Taxi", organization_id=ORG)
    assert held is not None

    with pytest.raises(CollectionError, match="There's no file 'receipt-1.pdf'"):
        await db.accept_pending_values(
            user,
            expenses["id"],
            held.id,
            ["receipt"],
            based_on=held.revision,
            organization_id=ORG,
        )
    kept = await db.get_row(user, "Expenses", key="Taxi", organization_id=ORG)
    assert kept is not None
    assert [r["file_id"] for r in kept.values["receipt"]] == [mine[0]]
    assert [r["file_id"] for r in kept.pending["receipt"]] == [mine[1]]

    await UserWorkspaceFile.prisma().update(
        where={"id": mine[1]}, data={"isDeleted": False}
    )
    accepted = await db.accept_pending_values(
        user,
        expenses["id"],
        held.id,
        ["receipt"],
        based_on=held.revision,
        organization_id=ORG,
    )
    assert [r["file_id"] for r in accepted.values["receipt"]] == [mine[1]]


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
                add_fields=[
                    FieldSpec(name="cost", type=FieldType.NUMBER, formula="receipt")
                ]
            ),
            "holds files",
        ),
        (
            SchemaChange(
                change_types=[TypeChange(field="receipt", type=FieldType.TEXT)]
            ),
            "to or from files",
        ),
    ]:
        with pytest.raises(CollectionError, match=refusal):
            await db.change_schema(
                user, expenses["id"], change, writer=OWNER, organization_id=ORG
            )


async def test_a_rule_hands_the_workflow_the_first_file_as_a_reference(expenses):
    user, mine = expenses["user"], expenses["mine"]
    await db.write_rows(
        user,
        "Expenses",
        [{"item": "Flight", "receipt": [f"workspace://{f}" for f in mine[3:5]]}],
        writer=INTAKE,
        organization_id=ORG,
    )
    trips = await db.create_collection(
        user,
        "Trips",
        [
            FieldSpec(name="trip", type=FieldType.TEXT),
            FieldSpec(name="expense", type=FieldType.LINK, target="Expenses"),
        ],
        key_field="trip",
        writer=OWNER,
        organization_id=ORG,
    )
    await db.write_rows(
        user,
        "Trips",
        [{"trip": "Lisbon", "expense": "Flight"}],
        writer=INTAKE,
        organization_id=ORG,
    )
    flight = await db.get_row(user, "Expenses", key="Flight", organization_id=ORG)
    lisbon = await db.get_row(user, "Trips", key="Lisbon", organization_id=ORG)
    assert flight is not None and lisbon is not None

    assert await _rule_inputs(
        user, expenses["id"], flight.id, {"document": "receipt", "what": "item"}
    ) == {"document": f"workspace://{mine[3]}", "what": "Flight"}
    assert await _rule_inputs(
        user, trips.id, lisbon.id, {"document": "expense.receipt", "trip": "trip"}
    ) == {"document": f"workspace://{mine[3]}", "trip": "Lisbon"}


async def _rule_inputs(
    user_id: str, collection_id: str, row_id: str, inputs: dict[str, str]
) -> dict[str, Any]:
    collection = await Collection.prisma().find_unique(where={"id": collection_id})
    row = await CollectionRow.prisma().find_unique(where={"id": row_id})
    assert collection is not None and row is not None
    rule = CollectionRule.model_construct(
        userId=user_id, inputs=inputs, Collection=collection
    )
    return await rule_dispatch._inputs(rule, row)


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
        "unfiled": None,
    }
    kwargs = manager.return_value.write_file.call_args.kwargs
    assert kwargs["path"] == "/Collections/Expenses/receipt.pdf"
    assert kwargs["rename_on_conflict"] is True
    assert kwargs["overwrite"] is False
    assert stranger.status_code == 404
    assert manager.return_value.write_file.await_count == 1


@pytest.fixture
def real_uploads(expenses) -> Iterator[list[str]]:
    """Each upload is a row in the owner's files, as storing one makes it; the
    paths it was stored under, in order."""
    paths: list[str] = []

    async def write_file(_content: bytes, filename: str, **kwargs: Any):
        paths.append(kwargs["path"])
        workspace = await UserWorkspace.prisma().find_unique(
            where={"userId": expenses["user"]}
        )
        assert workspace is not None
        made = await UserWorkspaceFile.prisma().create(
            data={
                "workspaceId": workspace.id,
                "name": filename,
                "path": f"/uploads/{uuid.uuid4().hex}/{filename}",
                "storagePath": f"local://{uuid.uuid4().hex}",
                "mimeType": "application/pdf",
                "sizeBytes": 1200,
            }
        )
        return WorkspaceFile.from_db(made)

    with patch("backend.api.features.workspace.service.WorkspaceManager") as manager:
        manager.return_value.write_file = AsyncMock(side_effect=write_file)
        yield paths


async def test_an_upload_is_filed_in_collections_under_the_collections_name(
    client, expenses, real_uploads
):
    http, _ = client

    uploaded = await _upload(http, expenses["id"])

    folder = await _folder_of(uploaded["file_id"])
    assert folder is not None and folder.name == "Expenses"
    parent = await UserWorkspaceFolder.prisma().find_unique(
        where={"id": folder.parentId or ""}
    )
    assert parent is not None
    assert (parent.name, parent.parentId) == ("Collections", None)
    assert uploaded["unfiled"] is None


async def test_a_second_upload_goes_in_the_same_folder(client, expenses, real_uploads):
    http, _ = client

    first = await _upload(http, expenses["id"])
    second = await _upload(http, expenses["id"])

    one = await _folder_of(first["file_id"])
    two = await _folder_of(second["file_id"])
    assert one is not None and two is not None and one.id == two.id


async def test_a_renamed_collection_keeps_its_folder_and_its_old_name_gets_another(
    client, expenses, real_uploads
):
    http, _ = client
    user = expenses["user"]
    before = await _upload(http, expenses["id"])
    await db.change_schema(
        user,
        expenses["id"],
        SchemaChange(rename="Receipts"),
        writer=OWNER,
        organization_id=ORG,
    )
    newcomer = await db.create_collection(
        user,
        "Expenses",
        [FieldSpec(name="item", type=FieldType.TEXT)],
        writer=OWNER,
        organization_id=ORG,
    )

    after = await _upload(http, expenses["id"])
    other = await _upload(http, newcomer.id)

    kept = await _folder_of(before["file_id"])
    later = await _folder_of(after["file_id"])
    theirs = await _folder_of(other["file_id"])
    assert kept is not None and later is not None and theirs is not None
    assert (later.id, later.name) == (kept.id, "Expenses")
    assert theirs.id != kept.id and theirs.name == "Expenses (2)"
    # A free name is picked among the files of the folder each upload goes in.
    assert real_uploads[1:] == [
        "/Collections/Expenses/receipt.pdf",
        "/Collections/Expenses _2_/receipt.pdf",
    ]


async def test_an_upload_stays_at_the_top_of_files_when_no_folder_can_be_made(
    client, expenses, real_uploads, monkeypatch: pytest.MonkeyPatch
):
    async def refuse(*_args: Any, **_kwargs: Any):
        raise FolderValidationError("You have the most folders your files take")

    monkeypatch.setattr(files, "create_folder", refuse)
    http, _ = client

    uploaded = await _upload(http, expenses["id"])

    assert await _folder_of(uploaded["file_id"]) is None
    assert uploaded["unfiled"].startswith("Saved at the top of your files")
    assert "the most folders" in uploaded["unfiled"]


async def _upload(http: AsyncClient, collection_id: str) -> dict[str, Any]:
    response = await http.post(
        f"/api/collections/{collection_id}/files",
        files={"file": ("receipt.pdf", b"%PDF-1.4", "application/pdf")},
    )
    assert response.status_code == 200, response.text
    return response.json()


async def _folder_of(file_id: str) -> UserWorkspaceFolder | None:
    stored = await UserWorkspaceFile.prisma().find_unique(
        where={"id": file_id}, include={"Folder": True}
    )
    assert stored is not None
    return stored.Folder
