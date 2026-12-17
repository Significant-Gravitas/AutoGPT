"""DesignPageTool - Otto composes a page from the user's workflows and experts."""

import json
from typing import Any

from pydantic import ValidationError

from backend.api.features.pages.design import MAX_SECTIONS, PageDesign
from backend.api.features.pages.resolve import resolve_page
from backend.api.features.pages.resolved import (
    PageCollectionActivity,
    PageCollectionBoard,
    PageCollectionCards,
    PageCollectionChart,
    PageCollectionNumbers,
    PageCollectionTable,
    PageExpertLearned,
    PageExpertWork,
    PageLatestResult,
    PageRecentRuns,
    PageRunForm,
    PageRunHistory,
    PageTableColumn,
    PageWaiting,
    ResolvedPage,
)
from backend.api.features.pages.service import (
    check,
    dated,
    resolve_record,
    stored_design,
)
from backend.api.features.pages.sources import PageSources
from backend.copilot.gate.subject import NO_OP, Subject
from backend.copilot.model import ChatSession
from backend.data.collections.model import (
    OWNER,
    CollectionRowRecord,
    FieldChange,
    RowChange,
)
from backend.data.collections.titles import UNTITLED, title_text
from backend.data.db_accessors import pages_db
from backend.util.feature_flag import Flag, is_feature_enabled

from .base import BaseTool
from .models import ErrorResponse, ResponseType, ToolResponseBase
from .render_ui_models import compact_schema

DESIGN_PAGE_TOOL = "design_page"
# Tool data replays into context on later turns; the page shows the rest.
_MAX_OUTPUT_CHARS = 2_000
_MAX_REPORTED_PROBLEMS = 5
# The chat's copy of a page's collection tables: each table's first rows, cells
# cut short, within one budget for them all; the page itself shows them whole.
_PREVIEW_ROWS = 10
_PREVIEW_CELL_CHARS = 200
_PREVIEW_TABLE_CHARS = 25_000


class PageResponse(ToolResponseBase):
    """A page for the chat to draw, its stored design, or the section catalogue."""

    type: ResponseType = ResponseType.PAGE
    page: ResolvedPage | None = None
    design: dict[str, Any] | None = None
    catalogue: dict[str, Any] | None = None
    saved: bool = False
    # A collection table on the page was cut for the chat; the card says so.
    clipped: bool = False


class DesignPageTool(BaseTool):
    has_gate_subject = True

    @property
    def name(self) -> str:
        return DESIGN_PAGE_TOOL

    @property
    def description(self) -> str:
        return (
            "Compose a page the user opens from Pages, from any mix of their "
            "workflows, experts and collections: forms to run workflows, latest "
            "results, run history, schedules, what an expert is doing and has "
            "learned, approvals waiting on them, and a collection shown as a table, board, cards, numbers or a chart. "
            "Call with no arguments first for the "
            "section catalogue; with page_id alone to read a stored page. Show a "
            "preview (save false) and save only once the user applies it, passing "
            "the revision you previewed as based_on. Say 'workflow' in page text, "
            "never 'agent'."
        )

    @property
    def requires_auth(self) -> bool:
        return True

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "page_id": {
                    "type": "string",
                    "description": "A stored page to read or change; omit for a new page.",
                    "entity": None,
                },
                "page": {
                    "type": "object",
                    "description": "The whole page design, in the catalogue's shape.",
                },
                "pin_to_workflow": {
                    "type": "string",
                    "description": "A library workflow id whose library view opens on this page.",
                    "entity": "library_agent",
                },
                "save": {
                    "type": "boolean",
                    "description": "Store the page. Only after the user applied it.",
                },
                "based_on": {
                    "type": "integer",
                    "description": "The stored page's revision the preview showed.",
                },
            },
        }

    async def gate_subject(
        self, user_id: str, session: ChatSession, args: dict[str, Any]
    ) -> Subject | None:
        """A preview or a read stores nothing, so nothing asks; a save is a platform edit."""
        return None if args.get("save") is True else NO_OP

    async def _execute(
        self,
        user_id: str | None,
        session: ChatSession,
        **kwargs: Any,
    ) -> ToolResponseBase:
        session_id = session.session_id
        if not user_id or not await is_feature_enabled(Flag.PAGES, user_id):
            return _error("Pages are not available.", "unavailable", session_id)
        page_id = str(kwargs.get("page_id") or "") or None
        raw_page = kwargs.get("page")
        if raw_page is None and page_id is None:
            return PageResponse(
                message="The section catalogue. Compose a page in this shape.",
                session_id=session_id,
                catalogue=catalogue(),
            ).from_outside()
        record = await pages_db().get_page(user_id, page_id) if page_id else None
        if page_id and record is None:
            return _error("No page with that id.", "page_not_found", session_id)
        if raw_page is None:
            assert record is not None
            return PageResponse(
                message=f"The stored design, at revision {record.revision}.",
                session_id=session_id,
                design=stored_design(record).model_dump(mode="json", exclude_none=True),
            ).from_outside()
        try:
            design = dated(PageDesign.model_validate(raw_page))
        except ValidationError as e:
            return _error(_describe(e), "invalid_page", session_id)
        pin = str(kwargs.get("pin_to_workflow") or "") or None
        sources, problems = await check(user_id, design, pin_to=pin)
        if problems:
            return _error(_problems(problems), "invalid_page", session_id)
        if kwargs.get("save") is True:
            return await _save(
                user_id, session, design, sources, record, pin, kwargs.get("based_on")
            )
        page = await resolve_page(
            user_id,
            design,
            sources,
            page_id=page_id,
            revision=record.revision if record else None,
            chat_session_id=session_id,
        )
        based_on = f" with based_on {record.revision}" if record else ""
        return _page_response(
            f"Preview shown to the user. Save it{based_on} only once they apply it.",
            session_id,
            page,
            sources,
            saved=False,
        )


async def _save(
    user_id: str,
    session: ChatSession,
    design: PageDesign,
    sources: PageSources,
    record: Any,
    pin: str | None,
    based_on: Any,
) -> ToolResponseBase:
    session_id = session.session_id
    stored = design.model_dump(mode="json", exclude_none=True)
    if record is None:
        made = [
            p
            for p in await pages_db().list_pages(user_id)
            if p.chat_session_id == session_id
        ]
        if made:
            # An older preview applied again would make a second page.
            return _error(
                f"This chat already made page {made[0].id}. To change it, pass that "
                "page_id and its revision as based_on; for another page, start a new chat.",
                "stale_page",
                session_id,
            )
        try:
            saved = await pages_db().create_page(
                user_id, design.title, stored, chat_session_id=session_id
            )
        except ValueError as e:
            return _error(str(e), "page_limit", session_id)
    elif not isinstance(based_on, int):
        return _error(
            "Pass based_on: the revision your preview showed.",
            "invalid_page",
            session_id,
        )
    else:
        try:
            saved = await pages_db().save_page_design(
                user_id, record.id, design.title, stored, based_on=based_on
            )
        except ValueError as e:
            return _error(
                f"{e}. Read the page again and preview it.", "stale_page", session_id
            )
    if pin:
        saved = await pages_db().set_page_pin(user_id, saved.id, pin)
    page = await resolve_record(user_id, saved)
    where = " It also opens with the workflow in the library." if pin else ""
    return _page_response(
        f"Saved at revision {saved.revision}. The page is in Pages.{where}",
        session_id,
        page,
        sources,
        saved=True,
    )


def catalogue() -> dict[str, Any]:
    return {
        "limits": {
            "sections": MAX_SECTIONS,
            "workflows_per_page": 6,
            "experts_per_page": 4,
        },
        "notes": [
            "A section's 'workflow' is a library workflow id; its 'expert' an expert id.",
            "Bind fields and cards only to that workflow's own input and output names.",
            "A row button or a from_output field names a workflow that has its own "
            "section on the page.",
            "'cards' holds fixed content you write; everything else is read live.",
            "collection_table, _board, _cards, _numbers and _chart show one of "
            "the user's collections (the collection tool lists them): source "
            "{type: 'collection', id}, naming its fields exactly. A board groups "
            "by a select field. A row button runs a workflow on this page with "
            "the row's fields as its inputs.",
            "Lead with what the user checks most: the result or number they asked "
            "about, then what they act on.",
            "Put a run form or a row button beside the result or rows it changes.",
            "One page per job. A second job is a second page.",
            'Title sections in the user\'s own words ("Unpaid invoices"), not by the '
            "section's kind.",
        ],
        "page": compact_schema(PageDesign),
    }


def _page_response(
    message: str,
    session_id: str,
    page: ResolvedPage,
    sources: PageSources,
    *,
    saved: bool,
) -> ToolResponseBase:
    page, clipped = _clipped(page)
    return PageResponse(
        message=message,
        session_id=session_id,
        page=page,
        saved=saved,
        clipped=clipped,
    ).from_outside(*_outside_parts(page, sources))


def _outside_parts(page: ResolvedPage, sources: PageSources) -> list[Any]:
    """Every value on *page* read from a run, a review or memory, not written by Otto."""
    parts: list[Any] = []
    for s in page.sections:
        if isinstance(s, PageLatestResult):
            parts += [s.blocks, s.other_outputs, [r.values for r in s.row_runs]]
        elif isinstance(s, PageRunHistory):
            parts.append([row.cells for row in s.rows])
        elif isinstance(s, PageRecentRuns):
            parts.append([run.summary for run in s.runs])
        elif isinstance(s, PageExpertWork):
            parts.append([item.summary for item in s.items])
        elif isinstance(s, PageExpertLearned):
            parts.append([fact.fact for fact in s.facts])
        elif isinstance(s, PageWaiting):
            parts.append([review.payload for review in s.reviews])
        elif isinstance(s, PageRunForm):
            # A default can be another workflow's output or the last run's input.
            parts.append([field.default for field in s.fields])
        elif isinstance(s, PageCollectionTable):
            parts += [p for row in s.rows for p in _outside_row(row, s.key_field)]
            parts += [c.options for c in s.columns if c.options]
            parts += _outside_names(s, _named_from_outside(sources, s.collection_id))
        elif isinstance(s, PageCollectionCards):
            parts += [p for row in s.rows for p in _outside_row(row, None)]
            parts += [c.options for c in (s.card_title, *s.card_fields) if c.options]
            parts += _outside_names(s, _named_from_outside(sources, s.collection_id))
        elif isinstance(s, PageCollectionBoard):
            # A column is one of the grouping field's learned options.
            parts.append([c.option for c in s.columns if c.option])
            parts += [
                p for c in s.columns for r in c.rows for p in _outside_row(r, None)
            ]
            parts += [c.options for c in (s.card_title, *s.card_fields) if c.options]
            parts += _outside_names(s, _named_from_outside(sources, s.collection_id))
        elif isinstance(s, (PageCollectionNumbers, PageCollectionChart)):
            parts.append(s.block)
            parts += _outside_names(s, [])
        elif isinstance(s, PageCollectionActivity):
            parts += _outside_changes(s.changes)
            parts += [c.options for c in s.columns if c.options]
            # A change keeps the name its field had then, or a removed field's.
            named = {name for change in s.changes for name in change.changes}
            gone = sorted(named - {c.field for c in s.columns})
            parts += _outside_names(
                s, _named_from_outside(sources, s.collection_id) + gone
            )
    return parts


def _outside_changes(changes: list[RowChange]) -> list[Any]:
    """An activity's titles and values but what the owner typed in the app: the
    value an edit of theirs replaced may be a workflow's, as may one they accepted."""
    typed = [
        c.new
        for change in changes
        for c in change.changes.values()
        if _typed(change, c) and c.new is not None
    ]
    mine = {UNTITLED} | {t for v in typed for t in (str(v), title_text(v)) if t}
    parts: list[Any] = [ch.row_title for ch in changes if ch.row_title not in mine]
    return parts + [
        v
        for change in changes
        for c in change.changes.values()
        for v in ((c.old,) if _typed(change, c) else (c.old, c.new))
        if v is not None
    ]


def _typed(change: RowChange, value: FieldChange) -> bool:
    """Whether the owner typed *value* in the app; a link's shows other rows' titles."""
    return (
        change.writer == OWNER
        and change.kind in ("created", "changed")
        and value.stored is None
    )


def _outside_names(
    section: (
        PageCollectionTable
        | PageCollectionCards
        | PageCollectionBoard
        | PageCollectionNumbers
        | PageCollectionChart
        | PageCollectionActivity
    ),
    fields: list[str],
) -> list[list[str]]:
    """The collection's name and *fields*, where someone other than the owner
    gave them."""
    named = [section.collection_name] if section.collection_named_from_outside else []
    return [named + fields] if named or fields else []


def _named_from_outside(sources: PageSources, collection_id: str) -> list[str]:
    # A shown row names every field it was edited in, not only the shown ones.
    collection = sources.collections.get(collection_id)
    fields = collection.fields if collection else []
    return [f.name for f in fields if f.named_from_outside]


def _outside_row(row: CollectionRowRecord, key_field: str | None) -> list[Any]:
    """A shown row's key, which shows even when its field is not a column, its
    values, but for what only the owner typed in the app, and what it shows of
    the rows it links to."""
    key = None if key_field in row.typed_fields else row.key
    parts = [p for p in (key, row.outside_values(), row.pending) if p]
    return parts + row.linked_values()


def _clipped(page: ResolvedPage) -> tuple[ResolvedPage, bool]:
    """*page* with each long output cut down for the transcript, and whether a
    collection table on it was cut."""
    sections = [
        (
            s.model_copy(
                update={
                    "other_outputs": {
                        name: [_clip_value(v) for v in values]
                        for name, values in s.other_outputs.items()
                    },
                    "row_runs": [
                        r.model_copy(
                            update={"values": [_clip_value(v) for v in r.values]}
                        )
                        for r in s.row_runs
                    ],
                }
            )
            if isinstance(s, PageLatestResult)
            else s
        )
        for s in page.sections
    ]
    return _clip_tables(page.model_copy(update={"sections": sections}))


def _clip_tables(page: ResolvedPage) -> tuple[ResolvedPage, bool]:
    room = _PREVIEW_TABLE_CHARS
    sections = []
    for section in page.sections:
        if isinstance(section, PageCollectionTable):
            section, room = _clip_table(section, room)
        sections.append(section)
    cut = any(new is not old for old, new in zip(page.sections, sections))
    return page.model_copy(update={"sections": sections}), cut


def _clip_table(
    table: PageCollectionTable, room: int
) -> tuple[PageCollectionTable, int]:
    """*table*'s first rows that fit in *room* characters, and the room left.
    Its columns are charged first, keeping only the options shown rows use
    when every option would not fit."""
    candidates = [
        row.model_copy(
            update={
                "key": _clip_cell(row.key),
                "values": {k: _clip_cell(v) for k, v in row.values.items()},
                "pending": {k: _clip_cell(v) for k, v in row.pending.items()},
            }
        )
        for row in table.rows[:_PREVIEW_ROWS]
    ]
    columns = table.columns
    if _size(columns) > room:
        columns = _used_options(columns, candidates)
    room = max(room - _size(columns), 0)
    rows = []
    for row in candidates:
        size = len(row.model_dump_json())
        if size > room:
            break
        room -= size
        rows.append(row)
    if rows == table.rows and columns is table.columns:
        return table, room
    # Edited from the card, a cut cell would save the cut text as its value, and
    # a select cut to the options shown would offer only those.
    return (
        table.model_copy(update={"rows": rows, "columns": columns, "read_only": True}),
        room,
    )


def _used_options(
    columns: list[PageTableColumn], rows: list[CollectionRowRecord]
) -> list[PageTableColumn]:
    used = {
        str(value)
        for row in rows
        for cell in (*row.values.values(), *row.pending.values())
        for value in (cell if isinstance(cell, list) else [cell])
    }
    return [
        c.model_copy(update={"options": [o for o in c.options if o in used]})
        for c in columns
    ]


def _size(columns: list[PageTableColumn]) -> int:
    return len(json.dumps([c.model_dump(mode="json") for c in columns]))


def _clip_cell(value: Any) -> Any:
    if not isinstance(value, str) or len(value) <= _PREVIEW_CELL_CHARS:
        return value
    return value[: _PREVIEW_CELL_CHARS - 1] + "…"


def _clip_value(value: Any) -> Any:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    if len(text) <= _MAX_OUTPUT_CHARS:
        return value
    return text[: _MAX_OUTPUT_CHARS - 1] + "…"


def _error(message: str, error: str, session_id: str) -> ErrorResponse:
    return ErrorResponse(
        message=message, error=error, session_id=session_id
    ).from_outside()


def _problems(problems: list[Any]) -> str:
    shown = "; ".join(
        f"section {p.section}: {p.message}" if p.section >= 0 else p.message
        for p in problems[:_MAX_REPORTED_PROBLEMS]
    )
    return f"Invalid page. {shown}"


def _describe(error: ValidationError) -> str:
    problems = [
        f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}"
        for item in error.errors(include_input=False, include_url=False)
    ]
    return f"Invalid page. {'; '.join(problems[:_MAX_REPORTED_PROBLEMS])}"


async def pages_disabled_tools(session: ChatSession) -> frozenset[str]:
    """Hide the tool where its preview card can't be seen, and without the flag."""
    hidden = frozenset({DESIGN_PAGE_TOOL})
    metadata = session.metadata
    if metadata.source_platform or metadata.text_only_result or not session.user_id:
        return hidden
    if metadata.delegated_by_session_id and not metadata.handed_off_from_expert_id:
        return hidden
    enabled = await is_feature_enabled(Flag.PAGES, session.user_id)
    return frozenset() if enabled else hidden
