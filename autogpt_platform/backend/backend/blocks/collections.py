"""Blocks that read and write the user's collections: tables of their own,
named, typed, and shown on their pages.

They run only in a workflow version the user saved: one installed, or a
version a colleague saved, could name a collection its author never saw.
"""

from typing import Any, Literal

from backend.blocks._base import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
)
from backend.copilot.constants import COPILOT_SESSION_PREFIX
from backend.data.collections.model import (
    MAX_CONDITIONS,
    MAX_QUERY_LIMIT,
    OTTO,
    CollectionError,
    CollectionInfo,
    CollectionRowRecord,
    Condition,
    FieldSpec,
    OwnedRowsError,
    RowNote,
    RowPage,
    RowQuery,
    Sort,
    Writer,
    WriteResult,
    expert_writer,
    workflow_writer,
)
from backend.data.collections.tenancy import Tenancy, acting_tenancy
from backend.data.db_accessors import collections_db, graph_db
from backend.data.execution import ExecutionContext
from backend.data.model import SchemaField
from backend.util.feature_flag import Flag, is_feature_enabled

INSTALLED_REFUSAL = (
    "Collection blocks run only in workflows you made. This version of the "
    "workflow was made by someone else, so it can't read or write your collections."
)
_COLLECTION_HELP = "The collection's name; one is made on the first write."
_SAMPLE_TENANCY = Tenancy(organization_id="sample-org")


class CollectionBlockBase(Block):
    feature_flag = Flag.COLLECTIONS

    async def _guard(
        self,
        user_id: str,
        graph_id: str,
        graph_version: int | None,
        context: ExecutionContext,
    ) -> Tenancy:
        """The organization the run reads and writes collections in, once the
        workflow may touch them at all."""
        if not await is_feature_enabled(Flag.COLLECTIONS, user_id, default=False):
            raise CollectionError("Collections are not available on your account yet")
        # The version that runs: each version has its own owner.
        if not graph_id.startswith(COPILOT_SESSION_PREFIX) and (
            graph_version is None
            or not await graph_db().is_graph_version_owner(
                graph_id, graph_version, user_id
            )
        ):
            raise CollectionError(INSTALLED_REFUSAL)
        return await acting_tenancy(user_id, context.organization_id, context.team_id)


class AddToCollectionBlock(CollectionBlockBase):
    """Adds a row to a collection, or with "match on key" updates the row with
    that key and adds it otherwise. A field the collection lacks is added."""

    class Input(BlockSchemaInput):
        collection: str = SchemaField(description=_COLLECTION_HELP)
        row: dict[str, Any] = SchemaField(description="Field name to value.")
        match_on_key: bool = SchemaField(
            description="Update the row whose key field holds this row's key.",
            default=False,
        )
        create_missing_links: bool = SchemaField(
            description=(
                "A link to a key no row has adds a row with that key. The linked "
                "collection needs a key field."
            ),
            default=False,
            advanced=True,
        )

    class Output(BlockSchemaOutput):
        row: dict[str, Any] = SchemaField(description="The row as stored, with _id.")
        row_id: str = SchemaField(description="The row's id.")
        added: bool = SchemaField(
            description="True for a new row, False for an update."
        )
        kept_fields: list[str] = SchemaField(
            description="Fields where a person's edit was kept over this value."
        )

    def __init__(self):
        super().__init__(
            id="5c2f0b7e-4a6d-4e35-9d0e-6a3f1b2c8d41",
            description=_doc(AddToCollectionBlock),
            categories={BlockCategory.DATA},
            input_schema=AddToCollectionBlock.Input,
            output_schema=AddToCollectionBlock.Output,
            test_input={
                "collection": "Content ideas",
                "row": {"keyword": "cohort retention chart", "volume": 1900},
                "match_on_key": True,
            },
            test_output=[
                (
                    "row",
                    {"keyword": "cohort retention chart", "volume": 1900, "_id": "r1"},
                ),
                ("row_id", "r1"),
                ("added", True),
                ("kept_fields", []),
            ],
            test_mock={
                "_guard": lambda *args, **kwargs: _SAMPLE_TENANCY,
                "_write": lambda *args, **kwargs: _sample_write(),
            },
            effect=BlockEffect.WORKSPACE,
        )

    async def run(
        self,
        input_data: Input,
        *,
        user_id: str,
        graph_id: str,
        node_exec_id: str,
        execution_context: ExecutionContext,
        graph_version: int | None = None,
        **kwargs,
    ) -> BlockOutput:
        tenancy = await self._guard(user_id, graph_id, graph_version, execution_context)
        if execution_context.dry_run:
            yield "row", {**input_data.row, "_id": ""}
            return
        result = await self._write(
            user_id,
            input_data.collection,
            input_data.row,
            writer=_writer(graph_id, execution_context),
            match_on_key=input_data.match_on_key,
            write_id=node_exec_id,
            create_missing_links=input_data.create_missing_links,
            run=execution_context.root_execution_id,
            # Otto running the block itself has its chat and no run.
            session=execution_context.session_id,
            expert=execution_context.expert_id,
            tenancy=tenancy,
        )
        (row,) = result.rows
        yield "row", _row(row)
        yield "row_id", row.id
        yield "added", result.added == 1
        yield "kept_fields", sorted(result.held)

    async def _write(
        self,
        user_id: str,
        collection: str,
        row: dict[str, Any],
        *,
        writer: Writer,
        match_on_key: bool,
        write_id: str,
        create_missing_links: bool,
        run: str | None,
        session: str | None,
        expert: str | None,
        tenancy: Tenancy,
    ) -> WriteResult:
        return await collections_db().write_rows(
            user_id,
            collection,
            [row],
            writer=writer,
            match_on_key=match_on_key,
            write_id=write_id,
            create_missing_links=create_missing_links,
            run=run,
            session=session,
            expert=expert,
            organization_id=tenancy.organization_id,
            team_id=tenancy.team_id,
        )


class UpdateCollectionRowBlock(CollectionBlockBase):
    """Changes the named fields of one row in a collection, found by its key or id."""

    class Input(BlockSchemaInput):
        collection: str = SchemaField(description="The collection's name.")
        key: str | None = SchemaField(
            description="The row's value in the key field.", default=None
        )
        row_id: str | None = SchemaField(description="Or the row's id.", default=None)
        values: dict[str, Any] = SchemaField(description="Field name to new value.")

    class Output(BlockSchemaOutput):
        row: dict[str, Any] = SchemaField(description="The row as stored, with _id.")
        row_id: str = SchemaField(description="The row's id.")

    def __init__(self):
        super().__init__(
            id="8e1d4c3a-2b7f-4f60-a5d9-3c0e7b1f2a96",
            description=_doc(UpdateCollectionRowBlock),
            categories={BlockCategory.DATA},
            input_schema=UpdateCollectionRowBlock.Input,
            output_schema=UpdateCollectionRowBlock.Output,
            test_input={
                "collection": "Content ideas",
                "key": "cohort retention chart",
                "values": {"status": "Drafted"},
            },
            test_output=[
                (
                    "row",
                    {"keyword": "cohort retention chart", "volume": 1900, "_id": "r1"},
                ),
                ("row_id", "r1"),
            ],
            test_mock={
                "_guard": lambda *args, **kwargs: _SAMPLE_TENANCY,
                "_update": lambda *args, **kwargs: _sample_row(),
            },
            effect=BlockEffect.WORKSPACE,
        )

    async def run(
        self,
        input_data: Input,
        *,
        user_id: str,
        graph_id: str,
        execution_context: ExecutionContext,
        graph_version: int | None = None,
        **kwargs,
    ) -> BlockOutput:
        tenancy = await self._guard(user_id, graph_id, graph_version, execution_context)
        if execution_context.dry_run:
            yield "row", {**input_data.values, "_id": input_data.row_id or ""}
            return
        row = await self._update(
            user_id,
            input_data,
            writer=_writer(graph_id, execution_context),
            run=execution_context.root_execution_id,
            session=execution_context.session_id,
            expert=execution_context.expert_id,
            tenancy=tenancy,
        )
        yield "row", _row(row)
        yield "row_id", row.id

    async def _update(
        self,
        user_id: str,
        input_data: Input,
        *,
        writer: Writer,
        run: str | None,
        session: str | None,
        expert: str | None,
        tenancy: Tenancy,
    ) -> CollectionRowRecord:
        return await collections_db().update_row(
            user_id,
            input_data.collection,
            input_data.values,
            writer=writer,
            key=input_data.key,
            row_id=input_data.row_id,
            run=run,
            session=session,
            expert=expert,
            organization_id=tenancy.organization_id,
        )


class AddNoteToCollectionRowBlock(CollectionBlockBase):
    """Adds a note to one row of a collection, found by its key or id. Notes are
    kept with the row, newest first, and are never edited."""

    class Input(BlockSchemaInput):
        collection: str = SchemaField(description="The collection's name.")
        key: str | None = SchemaField(
            description="The row's value in the key field.", default=None
        )
        row_id: str | None = SchemaField(description="Or the row's id.", default=None)
        note: str = SchemaField(description="The note's text, up to 4,000 characters.")

    class Output(BlockSchemaOutput):
        note_id: str = SchemaField(description="The note's id.")
        row_id: str = SchemaField(description="The row the note is on.")

    def __init__(self):
        super().__init__(
            id="6d677f5f-e278-4ae6-87bb-cc56c853ae87",
            description=_doc(AddNoteToCollectionRowBlock),
            categories={BlockCategory.DATA},
            input_schema=AddNoteToCollectionRowBlock.Input,
            output_schema=AddNoteToCollectionRowBlock.Output,
            test_input={
                "collection": "Content ideas",
                "key": "cohort retention chart",
                "note": "Ranks 4th for the keyword; the top three are all vendors.",
            },
            test_output=[("note_id", "n1"), ("row_id", "r1")],
            test_mock={
                "_guard": lambda *args, **kwargs: _SAMPLE_TENANCY,
                "_add": lambda *args, **kwargs: _sample_note(),
            },
            effect=BlockEffect.WORKSPACE,
        )

    async def run(
        self,
        input_data: Input,
        *,
        user_id: str,
        graph_id: str,
        execution_context: ExecutionContext,
        graph_version: int | None = None,
        **kwargs,
    ) -> BlockOutput:
        tenancy = await self._guard(user_id, graph_id, graph_version, execution_context)
        if not (input_data.key or input_data.row_id):
            raise CollectionError("Name the row by its key or its id")
        if execution_context.dry_run:
            yield "note_id", ""
            yield "row_id", input_data.row_id or ""
            return
        note = await self._add(
            user_id,
            input_data,
            author=_writer(graph_id, execution_context),
            tenancy=tenancy,
        )
        yield "note_id", note.id
        yield "row_id", note.row_id

    async def _add(
        self, user_id: str, input_data: Input, *, author: Writer, tenancy: Tenancy
    ) -> RowNote:
        return await collections_db().add_note(
            user_id,
            input_data.collection,
            input_data.note,
            author=author,
            key=input_data.key,
            row_id=input_data.row_id,
            organization_id=tenancy.organization_id,
        )


class FindCollectionRowsBlock(CollectionBlockBase):
    """Finds rows in a collection that meet up to three conditions, sorted,
    up to a limit; gives the rows as a list, each row on its own, and a count."""

    class Input(BlockSchemaInput):
        collection: str = SchemaField(description="The collection's name.")
        conditions: list[Condition] = SchemaField(
            description="All must hold: is, is_not, contains, gt, lt, gte, lte, "
            "empty or not_empty.",
            default_factory=list,
            max_length=MAX_CONDITIONS,
        )
        sort_by: str | None = SchemaField(
            description="A field to sort on.", default=None
        )
        sort_direction: Literal["asc", "desc"] = SchemaField(
            description="Smallest first, or largest first.", default="asc"
        )
        limit: int = SchemaField(
            description="At most this many rows.", default=50, ge=1, le=MAX_QUERY_LIMIT
        )

    class Output(BlockSchemaOutput):
        rows: list[dict[str, Any]] = SchemaField(description="The rows, with _id.")
        row: dict[str, Any] = SchemaField(description="Each row, one at a time.")
        count: int = SchemaField(description="How many rows meet the conditions.")

    def __init__(self):
        super().__init__(
            id="2a9b6e1f-7c3d-4b8a-9f05-d4e2c6a1b37e",
            description=_doc(FindCollectionRowsBlock),
            categories={BlockCategory.DATA},
            input_schema=FindCollectionRowsBlock.Input,
            output_schema=FindCollectionRowsBlock.Output,
            test_input={
                "collection": "Follow-ups",
                "conditions": [{"field": "done", "op": "is", "value": False}],
                "sort_by": "due",
            },
            test_output=[
                (
                    "rows",
                    [
                        {
                            "keyword": "cohort retention chart",
                            "volume": 1900,
                            "_id": "r1",
                        }
                    ],
                ),
                (
                    "row",
                    {"keyword": "cohort retention chart", "volume": 1900, "_id": "r1"},
                ),
                ("count", 1),
            ],
            test_mock={
                "_guard": lambda *args, **kwargs: _SAMPLE_TENANCY,
                "_find": lambda *args, **kwargs: RowPage(rows=[_sample_row()], total=1),
            },
            effect=BlockEffect.READ,
        )

    async def run(
        self,
        input_data: Input,
        *,
        user_id: str,
        graph_id: str,
        execution_context: ExecutionContext,
        graph_version: int | None = None,
        **kwargs,
    ) -> BlockOutput:
        tenancy = await self._guard(user_id, graph_id, graph_version, execution_context)
        query = RowQuery(
            conditions=input_data.conditions,
            sort=(
                Sort(field=input_data.sort_by, direction=input_data.sort_direction)
                if input_data.sort_by
                else None
            ),
            limit=input_data.limit,
        )
        page = await self._find(user_id, input_data.collection, query, tenancy=tenancy)
        rows = [_row(row) for row in page.rows]
        yield "rows", rows
        for row in rows:
            yield "row", row
        yield "count", page.total

    async def _find(
        self, user_id: str, collection: str, query: RowQuery, *, tenancy: Tenancy
    ) -> RowPage:
        return await collections_db().query_rows(
            user_id, collection, query, organization_id=tenancy.organization_id
        )


class GetCollectionRowBlock(CollectionBlockBase):
    """Reads one row of a collection by its key or id."""

    class Input(BlockSchemaInput):
        collection: str = SchemaField(description="The collection's name.")
        key: str | None = SchemaField(
            description="The row's value in the key field.", default=None
        )
        row_id: str | None = SchemaField(description="Or the row's id.", default=None)

    class Output(BlockSchemaOutput):
        row: dict[str, Any] = SchemaField(description="The row, with _id.")
        not_found: str = SchemaField(description="Set when no row matches.")

    def __init__(self):
        super().__init__(
            id="b47c1e9d-0f2a-4d6b-8e3c-7a5f9d1b2c60",
            description=_doc(GetCollectionRowBlock),
            categories={BlockCategory.DATA},
            input_schema=GetCollectionRowBlock.Input,
            output_schema=GetCollectionRowBlock.Output,
            test_input={"collection": "Content ideas", "key": "cohort retention chart"},
            test_output=[
                (
                    "row",
                    {"keyword": "cohort retention chart", "volume": 1900, "_id": "r1"},
                )
            ],
            test_mock={
                "_guard": lambda *args, **kwargs: _SAMPLE_TENANCY,
                "_get": lambda *args, **kwargs: _sample_row(),
            },
            effect=BlockEffect.READ,
        )

    async def run(
        self,
        input_data: Input,
        *,
        user_id: str,
        graph_id: str,
        execution_context: ExecutionContext,
        graph_version: int | None = None,
        **kwargs,
    ) -> BlockOutput:
        tenancy = await self._guard(user_id, graph_id, graph_version, execution_context)
        row = await self._get(user_id, input_data, tenancy=tenancy)
        if row is None:
            yield "not_found", f"No row in '{input_data.collection}' matches"
            return
        yield "row", _row(row)

    async def _get(
        self, user_id: str, input_data: Input, *, tenancy: Tenancy
    ) -> CollectionRowRecord | None:
        return await collections_db().get_row(
            user_id,
            input_data.collection,
            key=input_data.key,
            row_id=input_data.row_id,
            organization_id=tenancy.organization_id,
        )


class DeleteCollectionRowBlock(CollectionBlockBase):
    """Deletes one row of a collection by its key or id."""

    class Input(BlockSchemaInput):
        collection: str = SchemaField(description="The collection's name.")
        key: str | None = SchemaField(
            description="The row's value in the key field.", default=None
        )
        row_id: str | None = SchemaField(description="Or the row's id.", default=None)
        with_owned_rows: bool = SchemaField(
            description="Also delete the rows that belong to it.", default=False
        )

    class Output(BlockSchemaOutput):
        deleted: bool = SchemaField(description="False when no row matched.")

    def __init__(self):
        super().__init__(
            id="d93e5a27-6b1c-4f8e-a0d4-1e7c3b9f5a82",
            description=_doc(DeleteCollectionRowBlock),
            categories={BlockCategory.DATA},
            input_schema=DeleteCollectionRowBlock.Input,
            output_schema=DeleteCollectionRowBlock.Output,
            test_input={"collection": "Stock", "key": "TT-104"},
            test_output=[("deleted", True)],
            test_mock={
                "_guard": lambda *args, **kwargs: _SAMPLE_TENANCY,
                "_delete": lambda *args, **kwargs: 1,
            },
            # Like every delete in the user's workspace: they may have put it there.
            effect=BlockEffect.PLATFORM,
        )

    async def run(
        self,
        input_data: Input,
        *,
        user_id: str,
        graph_id: str,
        execution_context: ExecutionContext,
        graph_version: int | None = None,
        **kwargs,
    ) -> BlockOutput:
        tenancy = await self._guard(user_id, graph_id, graph_version, execution_context)
        if not (input_data.key or input_data.row_id):
            raise CollectionError("Name the row by its key or its id")
        if execution_context.dry_run:
            yield "deleted", False
            return
        try:
            deleted = await self._delete(
                user_id,
                input_data,
                writer=_writer(graph_id, execution_context),
                run=execution_context.root_execution_id,
                session=execution_context.session_id,
                tenancy=tenancy,
            )
        except OwnedRowsError as e:
            them = "it" if e.children == 1 else "them"
            raise CollectionError(
                f"{e}. Turn on 'With Owned Rows' to include {them}."
            ) from e
        yield "deleted", deleted > 0

    async def _delete(
        self,
        user_id: str,
        input_data: Input,
        *,
        writer: Writer,
        run: str | None,
        session: str | None,
        tenancy: Tenancy,
    ) -> int:
        # The id wins over the key, as in Get and Update; passing both would
        # delete two rows when they name different ones.
        return await collections_db().delete_rows(
            user_id,
            input_data.collection,
            keys=(
                [input_data.key] if input_data.key and not input_data.row_id else None
            ),
            row_ids=[input_data.row_id] if input_data.row_id else None,
            with_children=input_data.with_owned_rows,
            writer=writer,
            run=run,
            session=session,
            organization_id=tenancy.organization_id,
        )


class CreateCollectionBlock(CollectionBlockBase):
    """Declares a collection's fields and key up front, for when types inferred
    from the first write are not wanted. An existing collection is left as it is."""

    class Input(BlockSchemaInput):
        name: str = SchemaField(description="The collection's name.")
        fields: list[FieldSpec] = SchemaField(
            description="Each field's name and type: text, number, date, select, "
            "multi_select, checkbox, text.url, text.email or text.phone.",
        )
        key_field: str | None = SchemaField(
            description="A field whose value identifies one row: a text, number, "
            "text.url, text.email or text.phone field.",
            default=None,
        )

    class Output(BlockSchemaOutput):
        collection_id: str = SchemaField(description="The collection's id.")
        created: bool = SchemaField(description="False when it already existed.")

    def __init__(self):
        super().__init__(
            id="7f6a2d1c-9e4b-4c37-b8a1-5d0f3e6c9b24",
            description=_doc(CreateCollectionBlock),
            categories={BlockCategory.DATA},
            input_schema=CreateCollectionBlock.Input,
            output_schema=CreateCollectionBlock.Output,
            test_input={
                "name": "Stock",
                "fields": [
                    {"name": "sku", "type": "text"},
                    {"name": "on_hand", "type": "number"},
                ],
                "key_field": "sku",
            },
            test_output=[("collection_id", "c1"), ("created", True)],
            test_mock={
                "_guard": lambda *args, **kwargs: _SAMPLE_TENANCY,
                "_existing": lambda *args, **kwargs: None,
                "_create": lambda *args, **kwargs: _sample_write().collection,
            },
            effect=BlockEffect.WORKSPACE,
        )

    async def run(
        self,
        input_data: Input,
        *,
        user_id: str,
        graph_id: str,
        execution_context: ExecutionContext,
        graph_version: int | None = None,
        **kwargs,
    ) -> BlockOutput:
        tenancy = await self._guard(user_id, graph_id, graph_version, execution_context)
        existing = await self._existing(user_id, input_data.name, tenancy=tenancy)
        if existing is not None:
            yield "collection_id", existing.id
            yield "created", False
            return
        if execution_context.dry_run:
            yield "created", False
            return
        try:
            created = await self._create(
                user_id,
                input_data,
                writer=_writer(graph_id, execution_context),
                tenancy=tenancy,
            )
        except CollectionError:
            # A parallel run may have made it since the look above.
            existing = await self._existing(user_id, input_data.name, tenancy=tenancy)
            if existing is None:
                raise
            yield "collection_id", existing.id
            yield "created", False
            return
        yield "collection_id", created.id
        yield "created", True

    async def _existing(
        self, user_id: str, name: str, *, tenancy: Tenancy
    ) -> CollectionInfo | None:
        return await collections_db().get_collection(
            user_id, name, organization_id=tenancy.organization_id
        )

    async def _create(
        self, user_id: str, input_data: Input, *, writer: Writer, tenancy: Tenancy
    ) -> CollectionInfo:
        return await collections_db().create_collection(
            user_id,
            input_data.name,
            input_data.fields,
            input_data.key_field,
            writer=writer,
            organization_id=tenancy.organization_id,
            team_id=tenancy.team_id,
        )


def _writer(graph_id: str, context: ExecutionContext) -> Writer:
    """Who a row is from: run from a chat, Otto or its expert; else the workflow."""
    if not graph_id.startswith(COPILOT_SESSION_PREFIX):
        return workflow_writer(graph_id)
    return expert_writer(context.expert_id) if context.expert_id else OTTO


def _row(row: CollectionRowRecord) -> dict[str, Any]:
    return {**row.values, "_id": row.id}


def _doc(block: type) -> str:
    return " ".join((block.__doc__ or "").split())


def _sample_row() -> CollectionRowRecord:
    return CollectionRowRecord.model_validate(
        {
            "id": "r1",
            "key": "cohort retention chart",
            "values": {"keyword": "cohort retention chart", "volume": 1900},
            "written_by": "workflow:g1",
            "revision": 1,
            "created_at": "2026-11-22T09:00:00Z",
            "updated_at": "2026-11-22T09:00:00Z",
        }
    )


def _sample_note() -> RowNote:
    return RowNote.model_validate(
        {
            "id": "n1",
            "row_id": "r1",
            "author": "workflow:g1",
            "body": "Ranks 4th for the keyword; the top three are all vendors.",
            "created_at": "2026-11-22T09:00:00Z",
        }
    )


def _sample_write() -> WriteResult:
    collection = CollectionInfo.model_validate(
        {
            "id": "c1",
            "name": "Content ideas",
            "fields": [],
            "revision": 1,
            "updated_at": "2026-11-22T09:00:00Z",
        }
    )
    return WriteResult(collection=collection, rows=[_sample_row()], added=1)
