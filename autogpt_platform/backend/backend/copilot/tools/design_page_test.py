from datetime import UTC, datetime
from unittest.mock import AsyncMock, patch

import pytest

from backend.api.features.pages.resolved import (
    PageCollectionActivity,
    PageCollectionBoard,
    PageCollectionCards,
    PageCollectionChart,
    PageCollectionNumbers,
    PageCollectionTable,
    PageTableColumn,
    ResolvedPage,
)
from backend.api.features.pages.sources import PageSources
from backend.copilot.gate.policy import Effect, effect_for
from backend.copilot.gate.subject import NO_OP
from backend.copilot.model import ChatSession
from backend.copilot.tools.render_ui_models import StatItem, StatsBlock
from backend.data.collections.model import (
    OWNER,
    ChangeKind,
    CollectionField,
    CollectionInfo,
    CollectionRowRecord,
    FieldChange,
    FieldType,
    HeldFrom,
    LinkRef,
    RowChange,
    StoredChange,
)

from . import flag_disabled_tools, get_available_tools
from .design_page import (
    _PREVIEW_TABLE_CHARS,
    DESIGN_PAGE_TOOL,
    DesignPageTool,
    PageResponse,
    _clip_tables,
    _outside_parts,
    pages_disabled_tools,
)

_FLAG = "backend.copilot.tools.design_page.is_feature_enabled"


def _session(**metadata: object) -> ChatSession:
    session = ChatSession.new(user_id="user-1", dry_run=False)
    return session.model_copy(
        update={"metadata": session.metadata.model_copy(update=metadata)}
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "flag_on,metadata,hidden",
    [
        (False, {}, True),
        (True, {}, False),
        (True, {"source_platform": "discord"}, True),
        (True, {"text_only_result": True}, True),
    ],
    ids=["flag off", "flag on", "chat platform", "text-only caller"],
)
async def test_the_tool_is_offered_only_where_its_card_is_seen(
    flag_on: bool, metadata: dict[str, object], hidden: bool
) -> None:
    with patch(_FLAG, AsyncMock(return_value=flag_on)):
        disabled = await pages_disabled_tools(_session(**metadata))

    assert (DESIGN_PAGE_TOOL in disabled) is hidden


@pytest.mark.asyncio
async def test_a_preview_asks_nothing_and_a_save_is_a_platform_edit() -> None:
    tool = DesignPageTool()
    session = _session()

    preview = await tool.gate_subject("user-1", session, {"page": {}})
    save = await tool.gate_subject("user-1", session, {"page": {}, "save": True})

    assert preview == NO_OP
    assert save is None
    assert effect_for(DESIGN_PAGE_TOOL) is Effect.PLATFORM


@pytest.mark.asyncio
async def test_with_the_flag_off_a_turn_declares_exactly_what_dev_declares() -> None:
    """The page tool costs a flag-off turn nothing: its tool list is the one
    the registry gives without the tool."""
    session = _session()
    with patch(_FLAG, AsyncMock(return_value=False)):
        hidden = await flag_disabled_tools(session)
    without_the_tool = get_available_tools(disabled_tools=hidden | {DESIGN_PAGE_TOOL})

    assert get_available_tools(disabled_tools=hidden) == without_the_tool
    with patch(_FLAG, AsyncMock(return_value=True)):
        hidden_flag_on = await flag_disabled_tools(session)
    names = {
        t["function"]["name"]
        for t in get_available_tools(disabled_tools=hidden_flag_on)
    }
    assert DESIGN_PAGE_TOOL in names


@pytest.mark.asyncio
@pytest.mark.parametrize("tables", [1, 4], ids=["one long table", "four long tables"])
async def test_long_collection_tables_are_cut_so_the_card_still_gets_its_page(
    tables: int,
) -> None:
    page = ResolvedPage(
        title="Research", sections=[_long_table(i) for i in range(tables)]
    )
    design = "backend.copilot.tools.design_page"

    with (
        patch(_FLAG, AsyncMock(return_value=True)),
        patch(f"{design}.check", AsyncMock(return_value=(PageSources(), []))),
        patch(f"{design}.resolve_page", AsyncMock(return_value=page)),
        patch(
            "backend.copilot.tools.base._persist_and_summarize",
            AsyncMock(return_value="stored"),
        ) as stored,
    ):
        result = await DesignPageTool().execute(
            "user-1",
            _session(),
            "call-1",
            page={"title": "Research", "sections": [{"kind": "text", "body": "Hi"}]},
        )

    # Past the output limit the chat gets a stored copy's summary, which the card
    # can't draw.
    stored.assert_not_awaited()
    assert isinstance(result.output, str)
    response = PageResponse.model_validate_json(result.output)
    assert response.clipped is True and response.page is not None
    shown = response.page.sections
    assert all(isinstance(s, PageCollectionTable) and s.read_only for s in shown)
    first = shown[0]
    assert isinstance(first, PageCollectionTable)
    assert (len(first.rows), first.total) == (10, 50)
    assert len(first.rows[0].values["note_0"]) == 200


def _long_table(index: int) -> PageCollectionTable:
    """50 rows of 8 notes, each note 2,000 characters."""
    notes = [f"note_{n}" for n in range(8)]
    now = datetime.now(UTC)
    return PageCollectionTable(
        kind="collection_table",
        index=index,
        collection_id=f"c{index}",
        collection_name="Research notes",
        columns=[PageTableColumn(field=n, type=FieldType.TEXT) for n in notes],
        rows=[
            CollectionRowRecord(
                id=f"r{i}",
                values={n: "x" * 2_000 for n in notes},
                written_by="workflow:g1",
                revision=1,
                created_at=now,
                updated_at=now,
            )
            for i in range(50)
        ],
        total=50,
        read_only=False,
    )


@pytest.mark.asyncio
async def test_a_preview_counts_column_options_against_its_budget() -> None:
    options = [f"{n:02d}" + "o" * 98 for n in range(20)]
    page = ResolvedPage(
        title="Pipeline",
        sections=[
            _table(i, [f"stage_{n}" for n in range(30)], FieldType.SELECT, options)
            for i in range(2)
        ],
    )
    design = "backend.copilot.tools.design_page"

    with (
        patch(_FLAG, AsyncMock(return_value=True)),
        patch(f"{design}.check", AsyncMock(return_value=(PageSources(), []))),
        patch(f"{design}.resolve_page", AsyncMock(return_value=page)),
        patch(
            "backend.copilot.tools.base._persist_and_summarize",
            AsyncMock(return_value="stored"),
        ) as stored,
    ):
        result = await DesignPageTool().execute(
            "user-1",
            _session(),
            "call-1",
            page={"title": "Pipeline", "sections": [{"kind": "text", "body": "Hi"}]},
        )

    stored.assert_not_awaited()
    assert isinstance(result.output, str)
    shown = PageResponse.model_validate_json(result.output).page
    assert shown is not None
    tables = [s for s in shown.sections if isinstance(s, PageCollectionTable)]
    assert len(tables) == 2 and all(t.read_only for t in tables)
    assert sum(len(t.model_dump_json()) for t in tables) < _PREVIEW_TABLE_CHARS


def test_an_overflowing_row_leaves_its_room_to_the_next_table() -> None:
    # Each row of the first is about 7.9 KB once its cells are cut to 200
    # characters, so its third overflows with room to spare.
    wide = _table(0, [f"note_{n}" for n in range(36)], FieldType.TEXT, rows=3)
    small = _table(1, ["note"], FieldType.TEXT, rows=1)

    page, cut = _clip_tables(ResolvedPage(title="Notes", sections=[wide, small]))

    first, second = page.sections
    assert isinstance(first, PageCollectionTable)
    assert isinstance(second, PageCollectionTable)
    assert cut is True and len(first.rows) == 2
    assert len(second.rows) == 1


def test_a_previewed_rows_link_titles_held_titles_and_hops_reach_the_judge() -> None:
    table = _table(0, ["deal"], FieldType.TEXT, rows=1)
    row = table.rows[0]
    table.rows = [
        row.model_copy(
            update={
                "links": {"company": [LinkRef(id="c1", title="Linked title")]},
                "pending": {"company": "c2"},
                "pending_from": {
                    "company": HeldFrom(
                        writer="workflow:g1", at=row.created_at, titles=["Held title"]
                    )
                },
                "hops": {"company.domain": "hop.example"},
            }
        )
    ]

    page = ResolvedPage(title="Deals", sections=[table])
    parts = str(_outside_parts(page, PageSources()))

    assert all(v in parts for v in ("Linked title", "Held title", "hop.example"))


@pytest.mark.parametrize("from_outside", [True, False], ids=["a workflow's", "owner's"])
def test_a_page_declares_the_names_someone_else_gave_its_collection(
    from_outside: bool,
) -> None:
    table = _table(0, ["stage", "note"], FieldType.TEXT, rows=1)
    table.collection_named_from_outside = from_outside
    table.columns[0].named_from_outside = from_outside
    # Neither is a column, yet the key field and a hand-edited field show by name.
    table.key_field = "lead_id"
    table.rows[0].manual_fields = ["budget"]
    fields = {"stage": from_outside, "note": False, "lead_id": from_outside}
    pipeline = _pipeline("c0", fields | {"budget": from_outside}, from_outside)
    numbers = PageCollectionNumbers(
        kind="collection_numbers",
        index=1,
        collection_id="c1",
        collection_name="Pipeline",
        collection_named_from_outside=from_outside,
        block=StatsBlock(type="stats", items=[StatItem(label="Booked", value="1")]),
    )

    parts = _outside_parts(
        ResolvedPage(title="Leads", sections=[table, numbers]),
        PageSources(collections={"c0": pipeline}),
    )

    names = [p for p in parts if isinstance(p, list) and "Pipeline" in p]
    assert names == (
        [["Pipeline", "stage", "lead_id", "budget"], ["Pipeline"]]
        if from_outside
        else []
    )


@pytest.mark.parametrize("from_outside", [True, False], ids=["a workflow's", "owner's"])
def test_cards_a_board_and_a_chart_declare_the_names_someone_else_gave(
    from_outside: bool,
) -> None:
    deal = PageTableColumn(
        field="deal", type=FieldType.TEXT, named_from_outside=from_outside
    )
    note = PageTableColumn(field="note", type=FieldType.TEXT)
    source = {
        "collection_id": "c1",
        "collection_name": "Pipeline",
        "collection_named_from_outside": from_outside,
    }
    cards = PageCollectionCards.model_validate(
        {
            **source,
            "kind": "collection_cards",
            "index": 0,
            "card_title": deal,
            "card_fields": [note],
            "rows": [],
            "total": 0,
        }
    )
    board = PageCollectionBoard.model_validate(
        {
            **source,
            "kind": "collection_board",
            "index": 1,
            "group_by": "stage",
            "card_title": note,
            "card_fields": [deal],
            "columns": [],
            "read_only": True,
        }
    )
    chart = PageCollectionChart.model_validate(
        {**source, "kind": "collection_chart", "index": 2}
    )

    # "stage" groups the board but is on no card; a card's row can still name it.
    fields = {"deal": from_outside, "note": False, "stage": from_outside}
    pipeline = _pipeline("c1", fields, from_outside)

    parts = _outside_parts(
        ResolvedPage(title="Leads", sections=[cards, board, chart]),
        PageSources(collections={"c1": pipeline}),
    )

    names = [p for p in parts if isinstance(p, list) and "Pipeline" in p]
    every = ["Pipeline", "deal", "stage"]
    assert names == ([every, every, ["Pipeline"]] if from_outside else [])


def test_an_activity_declares_all_but_the_values_its_owner_typed() -> None:
    workflow = "workflow:g1"
    changes = [
        _change(OWNER, "created", "Ana's deal", deal="Ana's deal", note="Call Ana"),
        _change(workflow, "created", "Lumen lead", memo="From the form"),
        # Its old value is in no other change: the write that set it left the window.
        _change(
            OWNER,
            "changed",
            "Lumen lead",
            memo=FieldChange(old="Synced from the CRM", new="Met them"),
        ),
        _change(OWNER, "accepted", "Lumen lead", note="Suggested follow-up"),
        _change(
            OWNER,
            "changed",
            "Ana's deal",
            company=FieldChange(new="Bolt Logistics", stored=StoredChange(new="c9")),
        ),
        _change(workflow, "changed", "Lumen lead", dropped="Old import"),
    ]
    activity = PageCollectionActivity(
        kind="collection_activity",
        index=0,
        collection_id="c1",
        collection_name="Pipeline",
        columns=[
            PageTableColumn(field=f, type=FieldType.TEXT)
            for f in ("deal", "note", "memo", "company")
        ],
        changes=changes,
    )

    # A workflow named "memo"; "dropped" is a removed field's name.
    pipeline = _pipeline("c1", {"deal": False, "memo": True}, False)
    parts = _outside_parts(
        ResolvedPage(title="Deals", sections=[activity]),
        PageSources(collections={"c1": pipeline}),
    )

    text = str(parts)
    # A workflow's title and values, the value an owner's edit replaced, a value
    # they accepted, a link's title, and a removed field's value.
    shown = [
        "Lumen lead",
        "From the form",
        "Synced from the CRM",
        "Suggested follow-up",
        "Bolt Logistics",
    ]
    assert [v for v in (*shown, "Old import") if v not in text] == []
    assert [v for v in ("Ana's deal", "Call Ana", "Met them") if v in text] == []
    assert ["memo", "dropped"] in parts


def _change(
    writer: str, kind: ChangeKind, title: str, **values: FieldChange | str
) -> RowChange:
    return RowChange(
        id=f"{kind}-{title}",
        at=datetime.now(UTC),
        row_id=title,
        row_title=title,
        writer=writer,
        kind=kind,
        changes={
            name: v if isinstance(v, FieldChange) else FieldChange(new=v)
            for name, v in values.items()
        },
    )


def test_learned_card_options_are_judged_even_when_no_row_matches() -> None:
    learned = PageTableColumn(
        field="stage", type=FieldType.SELECT, options=["Learned stage"]
    )
    title = PageTableColumn(field="deal", type=FieldType.TEXT)
    source = {"collection_id": "c1", "collection_name": "Pipeline"}
    cards = PageCollectionCards.model_validate(
        {
            **source,
            "kind": "collection_cards",
            "index": 0,
            "card_title": title,
            "card_fields": [learned],
            "rows": [],
            "total": 0,
        }
    )
    board = PageCollectionBoard.model_validate(
        {
            **source,
            "kind": "collection_board",
            "index": 1,
            "group_by": "deal",
            "card_title": learned,
            "card_fields": [],
            "columns": [],
            "read_only": True,
        }
    )

    for section in (cards, board):
        parts = _outside_parts(
            ResolvedPage(title="Leads", sections=[section]), PageSources()
        )
        assert ["Learned stage"] in parts, section.kind


def _pipeline(
    collection_id: str, fields: dict[str, bool], named_from_outside: bool
) -> CollectionInfo:
    """Pipeline, each field named by a workflow (True) or by the owner."""
    return CollectionInfo(
        id=collection_id,
        name="Pipeline",
        fields=[
            CollectionField(name=n, type=FieldType.TEXT, named_from_outside=outside)
            for n, outside in fields.items()
        ],
        revision=1,
        updated_at=datetime.now(UTC),
        named_from_outside=named_from_outside,
    )


def _table(
    index: int,
    fields: list[str],
    kind: FieldType,
    options: list[str] | None = None,
    rows: int = 0,
) -> PageCollectionTable:
    now = datetime.now(UTC)
    return PageCollectionTable(
        kind="collection_table",
        index=index,
        collection_id=f"c{index}",
        collection_name="Pipeline",
        columns=[
            PageTableColumn(field=f, type=kind, options=options or []) for f in fields
        ],
        rows=[
            CollectionRowRecord(
                id=f"r{i}",
                values={f: "x" * 2_000 for f in fields},
                written_by="workflow:g1",
                revision=1,
                created_at=now,
                updated_at=now,
            )
            for i in range(rows)
        ],
        total=rows,
        read_only=False,
    )
