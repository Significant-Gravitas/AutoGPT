"""SQL for reading rows by filter, search, sort and aggregate.

Built from a collection's stored fields only. Every field name and value is a
bound parameter; the SQL text holds nothing a design, a block input or a
person typed.
"""

import json
from datetime import date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from .fields import FieldSet, coerce
from .model import (
    SORT_PREFIX_CHARS,
    WRITER_KINDS_WITH_IDS,
    WRITTEN_BY,
    Aggregate,
    CollectionError,
    CollectionField,
    Condition,
    FieldType,
    RowQuery,
    Sort,
)

_ORDERED = {FieldType.NUMBER, FieldType.DATE}
RELATIVE_OPS = frozenset(
    {"today", "before_today", "last_days", "next_days", "this_month"}
)
# A time as fields.py stores it; anything else in a date cell is a calendar date.
_STORED_TIME = "____-__-__T__:__:__Z"
_WALL_TIME = 'YYYY-MM-DD"T"HH24:MI:SS'


class Params:
    def __init__(
        self,
        *initial: Any,
        today: date | None = None,
        zone: str = "UTC",
        link_titles: dict[str, str | None] | None = None,
    ):
        self.values: list[Any] = list(initial)
        # The owner's time zone, which a stored time's day and today are read in.
        self.zone = zone
        self.today = today or datetime.now(ZoneInfo(zone)).date()
        # Per link field, the field its target's rows are titled by.
        self.link_titles = link_titles or {}

    def add(self, value: Any) -> str:
        self.values.append(value)
        return f"${len(self.values)}"


def where_clause(fields: FieldSet, query: RowQuery | None, params: Params) -> str:
    """Conditions after the owner and collection, which are $1 and $2."""
    parts = ['r."userId" = $1', 'r."collectionId" = $2']
    if query is None:
        return " AND ".join(parts)
    parts += [_condition(fields, c, params) for c in query.conditions]
    if query.links_to:
        parts.append(
            'r."id" IN (SELECT l."fromRowId" FROM {schema_prefix}"CollectionRowLink" l '
            f'WHERE l."toRowId" = {params.add(query.links_to)} AND l."userId" = $1)'
        )
    if query.search and query.search.strip():
        searched = [f for f in fields.fields if _searched(f)]
        if searched:
            pattern = params.add(f"%{_escape_like(query.search.strip())}%")
            parts.append(
                "("
                + " OR ".join(
                    f"{_text(params.add(f.name))} ILIKE {pattern} ESCAPE '\\'"
                    for f in searched
                )
                + ")"
            )
        else:
            parts.append("false")
    if query.waiting_only:
        # No braces: the statement goes through str.format for its schema.
        parts.append('r."pending" <> jsonb_build_object()')
    for name, options in query.chips.items():
        field = fields.require(name)
        if not options:
            continue
        chosen = [_equals(field, option, params) for option in options[:20]]
        parts.append("(" + " OR ".join(chosen) + ")")
    return " AND ".join(parts)


def where_conditions(
    fields: FieldSet, conditions: list[Condition], params: Params
) -> str:
    """*conditions* alone, for an aggregate, which takes no search or chips."""
    return where_clause(fields, RowQuery(conditions=conditions), params)


def order_clause(fields: FieldSet, sort: Sort | None, params: Params) -> str:
    tie = 'r."createdAt" DESC, r."id" ASC'
    if sort is None:
        return tie
    expr, _ = sort_expr(fields, sort, params)
    direction = "DESC" if sort.direction == "desc" else "ASC"
    return f"{expr} {direction} NULLS LAST, {tie}"


def sort_expr(fields: FieldSet, sort: Sort, params: Params) -> tuple[str, str]:
    """The value rows are sorted by, and the type a cursor's copy of it is read as."""
    field = fields.require(sort.field)
    if field.type in (FieldType.LINK, FieldType.FILE):
        raise CollectionError(
            f"Rows can't be sorted by a {field.type.value} field ('{field.name}')"
        )
    cast = {FieldType.NUMBER: "numeric", FieldType.CHECKBOX: "boolean"}.get(
        field.type, "text"
    )
    return _sortable(field, params), cast


def aggregate_expr(fields: FieldSet, aggregate: Aggregate, params: Params) -> str:
    if aggregate.op == "count":
        return "count(*)::float8"
    if not aggregate.field:
        raise CollectionError(f"A {aggregate.op} names a number field")
    field = fields.require(aggregate.field)
    if field.type is not FieldType.NUMBER:
        raise CollectionError(
            f"A {aggregate.op} needs a number field; '{field.name}' is {field.type.value}"
        )
    function = {"sum": "sum", "average": "avg", "min": "min", "max": "max"}[
        aggregate.op
    ]
    return f"{function}({_number(params.add(field.name))})::float8"


def group_expr(field: CollectionField, bucket: str | None, params: Params) -> str:
    """The label rows are grouped under: a select's option, or a date's day,
    week (its Monday) or month."""
    name = params.add(field.name)
    if field.type is FieldType.SELECT:
        return _text(name)
    if field.type is not FieldType.DATE:
        raise CollectionError(
            f"A chart groups by a select or a date field; '{field.name}' is "
            f"{field.type.value}"
        )
    day = _day(name, params)
    if bucket == "month":
        return f"left({day}, 7)"
    if bucket == "week":
        return f"to_char(date_trunc('week', ({day})::date), 'YYYY-MM-DD')"
    return day


def _condition(fields: FieldSet, condition: Condition, params: Params) -> str:
    if condition.field == WRITTEN_BY:
        return _written_by(condition, params)
    field = fields.require(condition.field)
    op = condition.op
    if op in ("empty", "not_empty"):
        empty = _is_empty(field, params.add(field.name))
        return empty if op == "empty" else f"NOT {empty}"
    if op in RELATIVE_OPS:
        return _relative(field, op, condition.value, params)
    if condition.value is None:
        raise CollectionError(f"'{op}' on '{field.name}' needs a value")
    if op == "is":
        return _equals(field, condition.value, params)
    if op == "is_not":
        return f"NOT coalesce({_equals(field, condition.value, params)}, false)"
    if op == "contains":
        return _contains(field, condition.value, params)
    return _compare(field, op, condition.value, params)


def _written_by(condition: Condition, params: Params) -> str:
    writer = condition.value
    if (
        condition.op not in ("is", "is_not")
        or not isinstance(writer, str)
        or not writer
    ):
        raise CollectionError("'written by' takes is or is_not and a writer")
    if writer in WRITER_KINDS_WITH_IDS:
        match = f'r."writtenBy" LIKE {params.add(f"{writer}:%")}'
    else:
        match = f'r."writtenBy" = {params.add(writer)}'
    return match if condition.op == "is" else f"NOT {match}"


def _equals(field: CollectionField, value: Any, params: Params) -> str:
    if field.type is FieldType.LINK:
        return _links_to(field, value, params)
    if field.type is FieldType.FILE:
        raise CollectionError(
            f"A file field filters by empty or not_empty only ('{field.name}')"
        )
    if field.type is FieldType.CHECKBOX:
        # Containment, which the GIN index on data serves; an empty box is unticked.
        ticked = _holds(field.name, True, params)
        return ticked if _value(field, value, params) else f"NOT {ticked}"
    if field.type is FieldType.SELECT:
        # Stored options are spelled as declared, so containment matches as before.
        return _holds(field.name, _one_option(field, value), params)
    name = params.add(field.name)
    if field.type is FieldType.NUMBER:
        return f"{_number(name)} = {params.add(str(_value(field, value, params)))}::numeric"
    if field.type is FieldType.DATE:
        day = _value(field, value, params)
        if len(day) == 10:
            return f"{_day(name, params)} = {params.add(day)}"
        return f"{_text(name)} = {params.add(day)}"
    if field.type is FieldType.MULTI_SELECT:
        return _has_option(name, _one_option(field, value), params)
    if field.type.is_text:
        # Converted as a write is, so an email matches in the case it was stored in.
        value = _value(field, value, params)
    return f"lower({_text(name)}) = lower({params.add(str(value).strip())})"


def _contains(field: CollectionField, value: Any, params: Params) -> str:
    name = params.add(field.name)
    if field.type is FieldType.MULTI_SELECT:
        return _has_option(name, _one_option(field, value), params)
    if not _searched(field):
        raise CollectionError(f"'contains' does not apply to {field.type.value} fields")
    pattern = params.add(f"%{_escape_like(str(value).strip())}%")
    return f"{_text(name)} ILIKE {pattern} ESCAPE '\\'"


def _compare(field: CollectionField, op: str, value: Any, params: Params) -> str:
    if field.type not in _ORDERED:
        raise CollectionError(
            f"'{op}' compares numbers and dates; '{field.name}' is {field.type.value}"
        )
    sign = {"gt": ">", "lt": "<", "gte": ">=", "lte": "<="}[op]
    name = params.add(field.name)
    converted = _value(field, value, params)
    if field.type is FieldType.NUMBER:
        return f"{_number(name)} {sign} {params.add(str(converted))}::numeric"
    if len(converted) == 10:
        return f"{_day(name, params)} {sign} {params.add(converted)}"
    # A time bound in the owner's wall time too, so a filter agrees with the sort.
    bound, zone = params.add(converted), params.add(params.zone)
    wall = f"to_char(({bound})::timestamptz AT TIME ZONE {zone}::text, '{_WALL_TIME}')"
    return f"{_wall(name, params)} {sign} {wall}"


def _relative(field: CollectionField, op: str, value: Any, params: Params) -> str:
    if field.type is not FieldType.DATE:
        raise CollectionError(
            f"'{op}' applies to date fields; '{field.name}' is {field.type.value}"
        )
    day = _day(params.add(field.name), params)
    today = params.today
    if op == "today":
        return f"{day} = {params.add(today.isoformat())}"
    if op == "before_today":
        return f"{day} < {params.add(today.isoformat())}"
    if op == "this_month":
        return f"left({day}, 7) = {params.add(today.isoformat()[:7])}"
    days = timedelta(days=_day_count(op, value))
    start, end = (today - days, today) if op == "last_days" else (today, today + days)
    return f"{day} BETWEEN {params.add(start.isoformat())} AND {params.add(end.isoformat())}"


def _day_count(op: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise CollectionError(f"'{op}' takes a number of days")
    try:
        days = int(float(value))
    except (ValueError, OverflowError):
        raise CollectionError(f"'{op}' takes a number of days") from None
    if not 1 <= days <= 366:
        raise CollectionError(f"'{op}' takes 1 to 366 days")
    return days


def _is_empty(field: CollectionField, name: str) -> str:
    if field.type in (FieldType.LINK, FieldType.FILE):
        return (
            f"coalesce(r.\"data\" -> {name}, 'null'::jsonb) "
            "IN ('null'::jsonb, '[]'::jsonb)"
        )
    if field.type is FieldType.MULTI_SELECT:
        return (
            f'coalesce(jsonb_array_length(CASE WHEN jsonb_typeof(r."data" -> {name})'
            f" = 'array' THEN r.\"data\" -> {name} END), 0) = 0"
        )
    if field.type is FieldType.CHECKBOX:
        return f"jsonb_typeof(r.\"data\" -> {name}) IS DISTINCT FROM 'boolean'"
    return f"coalesce({_text(name)}, '') = ''"


def _links_to(field: CollectionField, value: Any, params: Params) -> str:
    """The cell links to a row whose id, key or title is *value*."""
    if isinstance(value, bool) or value is None:
        raise CollectionError(
            f"Filter on '{field.name}': name a row by its key or title"
        )
    text = params.add(str(value).strip())
    title = params.link_titles.get(field.name)
    by_title = (
        f' OR lower(t."data" ->> {params.add(title)}) = lower({text})' if title else ""
    )
    return (
        'EXISTS (SELECT 1 FROM {schema_prefix}"CollectionRowLink" l '
        'JOIN {schema_prefix}"CollectionRow" t ON t."id" = l."toRowId" '
        f'WHERE l."fromRowId" = r."id" AND l."field" = {params.add(field.name)} '
        f'AND (t."id" = {text} OR lower(t."key") = lower({text}){by_title}))'
    )


def _holds(field: str, value: Any, params: Params) -> str:
    return f'(r."data" @> {params.add(json.dumps({field: value}))}::jsonb)'


def _has_option(name: str, option: str, params: Params) -> str:
    return (
        f"coalesce(r.\"data\" -> {name}, '[]'::jsonb) @> "
        f"jsonb_build_array({params.add(option)}::text)"
    )


def _sortable(field: CollectionField, params: Params) -> str:
    name = params.add(field.name)
    if field.type is FieldType.NUMBER:
        return _number(name)
    if field.type is FieldType.CHECKBOX:
        return _bool(name)
    if field.type is FieldType.DATE:
        return _wall(name, params)
    return f"lower(left({_text(name)}, {SORT_PREFIX_CHARS}))"


def _value(field: CollectionField, value: Any, params: Params) -> Any:
    try:
        return coerce(field, value, zone=params.zone)
    except (TypeError, ValueError) as e:
        raise CollectionError(f"Filter on '{field.name}': {e}") from e


def _searched(field: CollectionField) -> bool:
    return field.type.is_text or field.type in (
        FieldType.SELECT,
        FieldType.MULTI_SELECT,
    )


def _one_option(field: CollectionField, value: Any) -> str:
    text = str(value).strip()
    return next((o for o in field.options if o.casefold() == text.casefold()), text)


def _text(name: str) -> str:
    return f'(r."data" ->> {name})'


def _day(name: str, params: Params) -> str:
    """A date cell's day: a calendar date as written, a time's day where the owner is."""
    return _local(name, params, "YYYY-MM-DD", f"left({_text(name)}, 10)")


def _wall(name: str, params: Params) -> str:
    """A date cell as the owner's wall time: a date sorts among its day's times."""
    return _local(name, params, _WALL_TIME, _text(name))


def _local(name: str, params: Params, shape: str, otherwise: str) -> str:
    text = _text(name)
    zone = params.add(params.zone)
    return (
        f"(CASE WHEN {text} LIKE '{_STORED_TIME}' THEN to_char(({text})::timestamptz "
        f"AT TIME ZONE {zone}::text, '{shape}') ELSE {otherwise} END)"
    )


def _number(name: str) -> str:
    return (
        f"(CASE WHEN jsonb_typeof(r.\"data\" -> {name}) = 'number' "
        f'THEN (r."data" ->> {name})::numeric END)'
    )


def _bool(name: str) -> str:
    return (
        f"(CASE WHEN jsonb_typeof(r.\"data\" -> {name}) = 'boolean' "
        f'THEN (r."data" ->> {name})::boolean ELSE false END)'
    )


def _escape_like(text: str) -> str:
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
