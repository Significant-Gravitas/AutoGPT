"""Collection sections resolved for the page's owner, through their row source."""

import asyncio
import unicodedata
from datetime import date, timedelta
from typing import Any

from backend.copilot.tools.render_ui_models import (
    ChartBlock,
    ChartSeries,
    StatItem,
    StatsBlock,
)
from backend.data.collections.model import (
    MAX_CONDITIONS,
    Aggregate,
    CollectionField,
    CollectionRowRecord,
    Condition,
    FieldType,
    RowQuery,
)

from .collection_design import (
    CollectionActivitySection,
    CollectionBoardSection,
    CollectionCardsSection,
    CollectionChartSection,
    CollectionNumbersSection,
    CollectionTableSection,
    RowButton,
    section_buttons,
)
from .resolved import (
    BoardColumn,
    Drill,
    PageButton,
    PageCollectionActivity,
    PageCollectionBoard,
    PageCollectionCards,
    PageCollectionChart,
    PageCollectionNumbers,
    PageCollectionTable,
    PageSection,
    PageTableColumn,
)
from .row_sources import RowSource
from .sources import PageSources

TABLE_PAGE_ROWS = 50
BOARD_COLUMN_ROWS = 25
# ChartBlock's own limits: 50 points, 60-character labels.
CHART_POINTS = 50
CHART_LABEL_CHARS = 60
NO_VALUE = "No value"


async def resolve_collection(
    index: int,
    section: Any,
    source: RowSource,
    sources: PageSources,
    user_id: str,
    today: date,
    zone: str,
) -> PageSection:
    by_name = _by_name(source.fields)
    buttons = _buttons(section_buttons(section), sources, by_name)
    button_fields = {f for b in section_buttons(section) for f in b.inputs.values()}
    # A button input one link away ("company.domain") is read through the link.
    keep = {
        by_name[n.casefold()].name for n in button_fields if n.casefold() in by_name
    } | {n for n in button_fields if "." in n}
    base = {
        "index": index,
        "collection_id": source.id,
        "collection_name": source.name,
        "collection_named_from_outside": source.named_from_outside,
        "paused_rules": await source.paused_rules(user_id),
        "recomputing": source.recomputing,
    }
    if isinstance(section, CollectionTableSection):
        return await _table(
            section, source, user_id, today, zone, by_name, keep, buttons, base
        )
    if isinstance(section, CollectionNumbersSection):
        return await _numbers(section, source, user_id, today, by_name, base)
    if isinstance(section, CollectionBoardSection):
        return await _board(
            section, source, user_id, today, zone, by_name, keep, buttons, base
        )
    if isinstance(section, CollectionCardsSection):
        return await _cards(
            section, source, user_id, today, zone, by_name, keep, buttons, base
        )
    if isinstance(section, CollectionActivitySection):
        changes = await source.activity(user_id, section.limit)
        return PageCollectionActivity(
            kind="collection_activity",
            columns=[_column(f, zone) for f in source.fields],
            changes=changes,
            **base,
        )
    assert isinstance(section, CollectionChartSection)
    return await _chart(section, source, user_id, today, by_name, base)


async def _table(
    section: CollectionTableSection,
    source: RowSource,
    user_id: str,
    today: date,
    zone: str,
    by_name: dict[str, CollectionField],
    keep: set[str],
    buttons: list[PageButton],
    base: dict[str, Any],
) -> PageCollectionTable:
    shown = [by_name[c.casefold()] for c in section.columns if c.casefold() in by_name]
    page = await source.query(
        user_id,
        RowQuery(
            conditions=section.filter,
            sort=section.sort,
            limit=TABLE_PAGE_ROWS,
            today=today,
            hops=_hops(keep, by_name),
        ),
    )
    names = {field.name for field in shown} | keep
    return PageCollectionTable(
        kind="collection_table",
        **base,
        title=section.title,
        columns=[_column(f, zone) for f in shown],
        dropped_columns=[c for c in section.columns if c.casefold() not in by_name],
        rows=[_only(row, names) for row in page.rows],
        total=page.total,
        next_cursor=page.next_cursor,
        waiting=page.waiting,
        filter=section.filter,
        sort=section.sort,
        read_only=not (section.editable and source.writable),
        key_field=source.key_field,
        buttons=buttons,
    )


async def _numbers(
    section: CollectionNumbersSection,
    source: RowSource,
    user_id: str,
    today: date,
    by_name: dict[str, CollectionField],
    base: dict[str, Any],
) -> PageCollectionNumbers:
    values = await asyncio.gather(
        *(
            source.aggregate(
                user_id, [Aggregate(op=n.op, field=n.field)], n.filter, today
            )
            for n in section.numbers
        )
    )
    items = [
        StatItem(
            label=number.label,
            value=_number_text(
                value, by_name.get((number.field or "").casefold()), number.op
            ),
        )
        for number, (value,) in zip(section.numbers, values)
    ]
    return PageCollectionNumbers(
        kind="collection_numbers",
        **base,
        block=StatsBlock(type="stats", items=items),
        drills=[_drill(n.filter) for n in section.numbers],
    )


async def _board(
    section: CollectionBoardSection,
    source: RowSource,
    user_id: str,
    today: date,
    zone: str,
    by_name: dict[str, CollectionField],
    keep: set[str],
    buttons: list[PageButton],
    base: dict[str, Any],
) -> PageCollectionBoard:
    group = by_name[section.group_by.casefold()]
    title = by_name[section.card_title.casefold()]
    fields = [by_name[f.casefold()] for f in section.card_fields]
    options: list[str | None] = [*group.options, None]
    pages = await asyncio.gather(
        *(
            source.query(
                user_id,
                RowQuery(
                    conditions=[*section.filter, _in_column(group, option)],
                    limit=BOARD_COLUMN_ROWS,
                    today=today,
                    hops=_hops(keep, by_name),
                ),
            )
            for option in options
        )
    )
    image = _image(section.image_field, by_name)
    names = {group.name, title.name, *(f.name for f in fields), *image} | keep
    columns = [
        BoardColumn(
            option=option,
            rows=[_only(row, names) for row in page.rows],
            total=page.total,
            drill=_drill([*section.filter, _in_column(group, option)]),
        )
        for option, page in zip(options, pages)
        if option is not None or page.total
    ]
    return PageCollectionBoard(
        kind="collection_board",
        **base,
        title=section.title,
        group_by=group.name,
        card_title=_column(title, zone),
        card_fields=[_column(f, zone) for f in fields],
        image_field=next(iter(image), None),
        columns=columns,
        read_only=not (section.editable and source.writable),
        buttons=buttons,
    )


async def _cards(
    section: CollectionCardsSection,
    source: RowSource,
    user_id: str,
    today: date,
    zone: str,
    by_name: dict[str, CollectionField],
    keep: set[str],
    buttons: list[PageButton],
    base: dict[str, Any],
) -> PageCollectionCards:
    title = by_name[section.card_title.casefold()]
    fields = [by_name[f.casefold()] for f in section.card_fields]
    page = await source.query(
        user_id,
        RowQuery(
            conditions=section.filter,
            sort=section.sort,
            limit=section.limit,
            today=today,
            hops=_hops(keep, by_name),
        ),
    )
    image = _image(section.image_field, by_name)
    names = {title.name, *(f.name for f in fields), *image} | keep
    return PageCollectionCards(
        kind="collection_cards",
        **base,
        title=section.title,
        card_title=_column(title, zone),
        card_fields=[_column(f, zone) for f in fields],
        image_field=next(iter(image), None),
        rows=[_only(row, names) for row in page.rows],
        total=page.total,
        buttons=buttons,
    )


async def _chart(
    section: CollectionChartSection,
    source: RowSource,
    user_id: str,
    today: date,
    by_name: dict[str, CollectionField],
    base: dict[str, Any],
) -> PageCollectionChart:
    group = by_name[section.group_by.casefold()]
    measured = by_name.get((section.value_field or "").casefold())
    groups = await source.group(
        user_id,
        group.name,
        Aggregate(op=section.value, field=measured.name if measured else None),
        bucket=section.bucket if group.type is FieldType.DATE else None,
        conditions=section.filter,
        today=today,
    )
    # An average, min or max of no values has no point to plot; a sum of none is 0.
    points = [g for g in groups if g.value is not None or section.value == "sum"]
    block, drills = None, []
    if points:
        shown = points[-CHART_POINTS:]
        drills = [
            _drill([*section.filter, *_in_group(group, g.label, section.bucket)])
            for g in shown
        ]
        name = "Rows" if section.value == "count" or measured is None else measured.name
        block = ChartBlock(
            type="chart",
            title=_with_count(section.title, len(shown), len(points)),
            kind=section.chart,
            x_labels=[
                _clip(_group_label(g.label, section.bucket, group)) for g in shown
            ],
            series=[ChartSeries(name=name, values=[g.value or 0.0 for g in shown])],
            unit=measured.unit if measured and section.value != "count" else None,
        )
    return PageCollectionChart(
        kind="collection_chart",
        **base,
        title=section.title,
        block=block,
        drills=drills,
    )


def _buttons(
    buttons: list[RowButton],
    sources: PageSources,
    by_name: dict[str, CollectionField],
) -> list[PageButton]:
    resolved = []
    for button in buttons:
        target = sources.workflows.get(button.workflow)
        if target is None:
            continue
        # Rows carry each field's current name, not a design's alias or casing.
        inputs: dict[str, str] = {}
        for name, field in button.inputs.items():
            found = by_name.get(field.casefold())
            inputs[name] = found.name if found else field
        resolved.append(
            PageButton(
                label=button.label,
                library_agent_id=target.id,
                graph_id=target.graph_id,
                graph_version=target.graph_version,
                inputs=inputs,
            )
        )
    return resolved


def _drill(conditions: list[Condition]) -> Drill:
    return list(conditions) if len(conditions) <= MAX_CONDITIONS else None


def _in_group(
    group: CollectionField, label: str | None, bucket: str
) -> list[Condition]:
    """The rows one bar counted: a select's option, or a date's day, week or month."""
    if label is None or group.type is not FieldType.DATE or bucket == "day":
        return [_in_column(group, label)]
    start = date.fromisoformat(label if bucket == "week" else f"{label}-01")
    if bucket == "week":
        end = start + timedelta(days=7)
    else:
        end = (start + timedelta(days=31)).replace(day=1)
    return [
        Condition(field=group.name, op="gte", value=start.isoformat()),
        Condition(field=group.name, op="lt", value=end.isoformat()),
    ]


def _in_column(group: CollectionField, option: str | None) -> Condition:
    if option is None:
        return Condition(field=group.name, op="empty")
    return Condition(field=group.name, op="is", value=option)


def _group_label(label: str | None, bucket: str, field: CollectionField) -> str:
    if label is None:
        return NO_VALUE
    if field.type is FieldType.DATE and bucket == "week":
        return f"Week of {label}"
    return label


def _clip(text: str) -> str:
    if len(text) <= CHART_LABEL_CHARS:
        return text
    return text[: CHART_LABEL_CHARS - 1] + "…"


def _with_count(title: str | None, shown: int, total: int) -> str | None:
    if shown == total:
        return title
    note = f"{shown} of {total} points"
    if not title:
        return note
    # Only the title is shortened: the note is all that says points were left out.
    room = 120 - len(note) - 3
    return f"{title if len(title) <= room else title[: room - 1] + '…'} · {note}"


def _column(field: CollectionField, zone: str) -> PageTableColumn:
    return PageTableColumn(
        field=field.name,
        type=field.type,
        zone=zone if field.type is FieldType.DATE else None,
        options=field.options,
        unit=field.unit,
        named_from_outside=field.named_from_outside,
        target=field.target,
        many=field.many,
        formula=field.formula,
    )


def _image(name: str | None, by_name: dict[str, CollectionField]) -> set[str]:
    field = by_name.get(name.casefold()) if name else None
    return {field.name} if field is not None else set()


def _by_name(fields: list[CollectionField]) -> dict[str, CollectionField]:
    found: dict[str, CollectionField] = {}
    for field in fields:
        for name in (field.name, *field.aliases):
            found[name.casefold()] = field
    return found


def _only(row: CollectionRowRecord, names: set[str]) -> CollectionRowRecord:
    # pending_from stays whole: a value held in a hidden field marks the Open button.
    return row.model_copy(
        update={
            "values": {k: v for k, v in row.values.items() if k in names},
            "pending": {k: v for k, v in row.pending.items() if k in names},
            "links": {k: v for k, v in row.links.items() if k in names},
        }
    )


def _hops(keep: set[str], by_name: dict[str, CollectionField]) -> list[str]:
    # A field's own name with a dot in it ("Company.f1") is that field, not a hop.
    return sorted(n for n in keep if "." in n and n.casefold() not in by_name)


def _number_text(value: float | None, field: CollectionField | None, op: str) -> str:
    if value is None:
        return "–"
    if op == "count":
        return f"{int(value):,}"
    text = f"{value:,.0f}" if float(value).is_integer() else f"{value:,.2f}"
    unit = field.unit if field and field.type is FieldType.NUMBER else None
    return _with_unit(text, unit)


def _with_unit(text: str, unit: Any) -> str:
    """ "$1,200", "40%", "12 kg": a currency sign goes first, any other sign last."""
    if not unit:
        return text
    if len(unit) == 1 and unicodedata.category(unit) == "Sc":
        return f"{unit}{text}"
    if len(unit) == 1 and not unit.isalnum():
        return f"{text}{unit}"
    return f"{text} {unit}"
