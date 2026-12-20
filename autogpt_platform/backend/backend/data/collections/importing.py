"""Getting rows in from outside: a CSV file, or a table Otto or a workflow
showed. Each column's type is guessed from its values, and for a file the owner
can change it before anything is written."""

import asyncio
import csv
import io
import itertools
import json
import re
from typing import Any

from pydantic import BaseModel

from backend.util.csv_delimiter import guess_delimiter

from . import db
from .fields import (
    FieldSet,
    check_key_field,
    check_row_size,
    coerce,
    infer_type,
    is_email,
    key_text,
)
from .import_model import (
    IMPORT_BATCH,
    IMPORTABLE,
    MAX_IMPORT_BYTES,
    MAX_IMPORT_ROWS,
    PREVIEW_ROWS,
    ImportColumn,
    ImportPreview,
    ImportResult,
    ImportSettings,
    SkippedRow,
)
from .model import (
    IMPORTED,
    KEY_TYPES,
    MAX_FIELD_NAME_CHARS,
    MAX_FIELDS,
    MAX_OPTIONS,
    CollectionError,
    CollectionField,
    CollectionFullError,
    CollectionInfo,
    CollectionNotFoundError,
    FieldSpec,
    FieldType,
    WriteResult,
)
from .schema import SchemaChange

# The export puts a ' before a cell a spreadsheet would run as a formula.
FORMULA_STARTS = ("=", "+", "-", "@", "\t", "\r")
_NUMBER = re.compile(
    r"(?P<unit>[$€£])?\s*(?P<n>-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|-?\.\d+)\s*(?P<pct>%)?"
)
# A zip code or an id keeps its leading zero only as text.
_LEADING_ZERO = re.compile(r"[$€£]?\s*-?0\d")
_TRUE, _FALSE = {"true", "yes"}, {"false", "no"}
_MAX_OPTION_CHARS = 60
_MAX_CHOICE_CHARS = 100
SKIPPED_SHOWN = 5


class ParsedCsv(BaseModel):
    columns: list[str]
    rows: list[list[str]]
    # Each row's number as a spreadsheet shows the file: blank rows count, and a
    # cell over several lines is one row.
    lines: list[int]


async def preview(
    user_id: str, raw: bytes, collection_id: str | None, *, organization_id: str
) -> ImportPreview:
    existing = await _existing(user_id, collection_id, organization_id)
    fields = FieldSet(existing.fields) if existing else None
    parsed, columns, key_candidates = await asyncio.to_thread(_read, raw, fields, {})
    return ImportPreview(
        columns=columns,
        rows=[dict(zip(parsed.columns, row)) for row in parsed.rows[:PREVIEW_ROWS]],
        total=len(parsed.rows),
        key_candidates=key_candidates,
        key_field=existing.key_field if existing else None,
        key_types=[t for t in FieldType if t in KEY_TYPES],
    )


async def import_csv(
    user_id: str,
    raw: bytes,
    settings: ImportSettings,
    *,
    organization_id: str,
    team_id: str | None = None,
) -> ImportResult:
    """The file's rows written as the owner's: into a new collection with the
    chosen types and key, or into an existing one, updating the rows whose key
    matches. An empty cell never clears a value, and a row that doesn't fit is
    skipped and counted."""
    chosen = {c.name: c.type for c in settings.columns}
    parsed, columns, key_candidates = await asyncio.to_thread(_read, raw, None, chosen)
    if settings.collection_id:
        info = await _into_existing(
            user_id, settings.collection_id, columns, organization_id
        )
    else:
        info = await _new(
            user_id, settings, columns, parsed, key_candidates, organization_id, team_id
        )
    return await _write(user_id, info, columns, parsed, organization_id)


async def keep_table(
    user_id: str,
    name: str,
    headers: list[str],
    rows: list[list[Any]],
    *,
    organization_id: str,
    team_id: str | None = None,
) -> ImportResult:
    """A shown table as a new collection, each column's type guessed."""
    if len(rows) > MAX_IMPORT_ROWS:
        raise CollectionError(
            f"That table has {len(rows):,} rows; a collection keeps {MAX_IMPORT_ROWS:,} at a time"
        )
    parsed = ParsedCsv(
        columns=_names(headers),
        rows=[_padded([_text(cell) for cell in row], len(headers)) for row in rows],
        lines=list(range(2, len(rows) + 2)),
    )
    _, columns, _ = await asyncio.to_thread(_read, parsed, None, {})
    info = await db.create_collection(
        user_id,
        name,
        [_spec(c) for c in columns],
        writer=IMPORTED,
        organization_id=organization_id,
        team_id=team_id,
    )
    return await _write(user_id, info, columns, parsed, organization_id)


def _read(
    file: bytes | ParsedCsv, fields: FieldSet | None, chosen: dict[str, FieldType]
) -> tuple[ParsedCsv, list[ImportColumn], list[str]]:
    """The file parsed, each column typed, and the columns that could be its key."""
    parsed = file if isinstance(file, ParsedCsv) else parse_csv(file)
    columns = [
        _column(name, [row[i] for row in parsed.rows], fields, chosen.get(name))
        for i, name in enumerate(parsed.columns)
    ]
    keys = [
        name
        for i, name in enumerate(parsed.columns)
        if _could_be_key(_stored_keys(columns[i], [row[i] for row in parsed.rows]))
    ]
    return parsed, columns, keys


def parse_csv(raw: bytes) -> ParsedCsv:
    if len(raw) > MAX_IMPORT_BYTES:
        raise CollectionError(
            f"A CSV file can be up to {MAX_IMPORT_BYTES // (1024 * 1024)} MB"
        )
    text = _decode(raw)
    records = _rows(text, ",")
    if records and len(records[0][1]) < 2 and (other := guess_delimiter(text, ",")):
        records = _rows(text, other)
    if len(records) < 2:
        raise CollectionError("That file has no rows under its header row")
    (_, header), body = records[0], records[1:]
    if len(header) > MAX_FIELDS:
        raise CollectionError(
            f"That file has {len(header)} columns; a collection takes {MAX_FIELDS}"
        )
    if len(body) > MAX_IMPORT_ROWS:
        raise CollectionError(
            f"That file has more than {MAX_IMPORT_ROWS:,} rows; an import takes {MAX_IMPORT_ROWS:,} at a time"
        )
    columns = _names([_unguarded(name) for name in header])
    rows = [_padded([_unguarded(c) for c in row], len(columns)) for _, row in body]
    return ParsedCsv(columns=columns, rows=rows, lines=[n for n, _ in body])


def guess(name: str, values: list[str]) -> ImportColumn:
    """The type every non-empty value fits, most specific first."""
    filled = [v.strip() for v in values if v.strip()]
    if not filled:
        return ImportColumn(name=name, type=FieldType.TEXT)
    numbers = [_NUMBER.fullmatch(v) for v in filled]
    if all(numbers) and not any(_LEADING_ZERO.match(v) for v in filled):
        units = {m["unit"] or ("%" if m["pct"] else None) for m in numbers if m}
        unit = units.pop() if len(units) == 1 else None
        return ImportColumn(name=name, type=FieldType.NUMBER, unit=unit)
    if all(v.casefold() in _TRUE | _FALSE for v in filled):
        return ImportColumn(name=name, type=FieldType.CHECKBOX)
    for kind in (FieldType.DATE, FieldType.URL):
        if all(infer_type(v) is kind for v in filled):
            return ImportColumn(name=name, type=kind)
    if all(is_email(v) for v in filled):
        return ImportColumn(name=name, type=FieldType.EMAIL)
    distinct = list(dict.fromkeys(filled))
    if (
        len(distinct) <= MAX_OPTIONS
        and len(filled) >= 2 * len(distinct)
        and all(len(v) <= _MAX_OPTION_CHARS for v in distinct)
    ):
        return ImportColumn(name=name, type=FieldType.SELECT, options=distinct)
    return ImportColumn(name=name, type=FieldType.TEXT)


def typed(column: ImportColumn, text: str) -> Any:
    """A cell's text as the value its column's field takes; None when empty."""
    clean = text.strip()
    if not clean:
        return None
    if column.type is FieldType.NUMBER and (m := _NUMBER.fullmatch(clean)):
        digits = m["n"].replace(",", "")
        # Through a float, an integer past 2**53 comes back rounded.
        if "." not in digits:
            try:
                return int(digits)
            except ValueError:  # past Python's digit limit; the field refuses it
                return clean
        number = float(digits)
        return int(number) if number.is_integer() else number
    if column.type is FieldType.CHECKBOX and clean.casefold() in _TRUE | _FALSE:
        return clean.casefold() in _TRUE
    return clean


async def _existing(
    user_id: str, collection_id: str | None, organization_id: str
) -> CollectionInfo | None:
    if not collection_id:
        return None
    found = await db.get_collection(
        user_id, collection_id, organization_id=organization_id
    )
    if found is None:
        raise CollectionNotFoundError("That collection is no longer available")
    return found


def _column(
    name: str,
    values: list[str],
    fields: FieldSet | None,
    chosen: FieldType | None = None,
) -> ImportColumn:
    field = fields.find(name) if fields else None
    if field is not None:
        return ImportColumn(
            name=name,
            type=field.type,
            options=list(field.options or []),
            unit=field.unit,
            field=field.name,
        )
    if chosen is not None and chosen not in IMPORTABLE:
        raise CollectionError(f"A column can't be imported as a {chosen.value} field")
    guessed = guess(name, values)
    if chosen is None or chosen is guessed.type:
        return guessed
    if chosen is FieldType.SELECT:
        options = list(dict.fromkeys(v.strip() for v in values if v.strip()))
        if len(options) > MAX_OPTIONS or any(
            len(o) > _MAX_CHOICE_CHARS for o in options
        ):
            raise CollectionError(
                f"'{name}' has more than {MAX_OPTIONS} different values, or one over "
                f"{_MAX_CHOICE_CHARS} characters, so it can't be a choice field"
            )
        return ImportColumn(name=name, type=chosen, options=options)
    return ImportColumn(name=name, type=chosen)


async def _into_existing(
    user_id: str,
    collection_id: str,
    columns: list[ImportColumn],
    organization_id: str,
) -> CollectionInfo:
    info = await _existing(user_id, collection_id, organization_id)
    assert info is not None
    fields = FieldSet(info.fields)
    claimed: dict[str, str] = {}
    for column in columns:
        if (field := fields.find(column.name)) is not None:
            if field.name in claimed:
                raise CollectionError(
                    f"'{claimed[field.name]}' and '{column.name}' both fill "
                    f"{field.name}; keep one of them in the file"
                )
            claimed[field.name] = column.name
            column.field, column.type = field.name, field.type
    new = [_spec(c) for c in columns if c.field is None]
    if not new:
        return info
    return await db.change_schema(
        user_id,
        info.id,
        SchemaChange(add_fields=new),
        writer=IMPORTED,
        organization_id=organization_id,
    )


async def _new(
    user_id: str,
    settings: ImportSettings,
    columns: list[ImportColumn],
    parsed: ParsedCsv,
    key_candidates: list[str],
    organization_id: str,
    team_id: str | None,
) -> CollectionInfo:
    if not settings.name or not settings.name.strip():
        raise CollectionError("Give the new collection a name")
    if settings.key is not None:
        if settings.key not in parsed.columns:
            raise CollectionError(f"The file has no column '{settings.key}'")
        index = parsed.columns.index(settings.key)
        check_key_field(
            FieldSet([CollectionField(name=settings.key, type=columns[index].type)]),
            settings.key,
        )
        if settings.key not in key_candidates:
            raise CollectionError(
                f"'{settings.key}' is empty or repeated in some rows, so it can't name each row"
            )
    return await db.create_collection(
        user_id,
        settings.name.strip(),
        [_spec(c) for c in columns],
        settings.key,
        writer=IMPORTED,
        organization_id=organization_id,
        team_id=team_id,
    )


async def _write(
    user_id: str,
    info: CollectionInfo,
    columns: list[ImportColumn],
    parsed: ParsedCsv,
    organization_id: str,
) -> ImportResult:
    fields = FieldSet(info.fields)
    targets = [fields.find(c.field or c.name) for c in columns]
    key = info.key_field
    rows: list[tuple[int, dict[str, Any]]] = []
    skipped: list[SkippedRow] = []
    for line, row in zip(parsed.lines, parsed.rows):
        values = {
            field.name: typed(column, text)
            for column, field, text in zip(columns, targets, row)
            if field is not None and not field.formula and text.strip()
        }
        reason = _refusal(fields, values, key)
        if reason:
            skipped.append(SkippedRow(line=line, reason=reason))
        elif values:
            rows.append((line, values))
    result = ImportResult(collection=info)
    for start in range(0, len(rows), IMPORT_BATCH):
        batch = rows[start : start + IMPORT_BATCH]
        try:
            _count(
                result,
                await _write_rows(
                    user_id, info, [v for _, v in batch], organization_id
                ),
            )
        except CollectionFullError as error:
            result.stopped = str(error)
            break
        except CollectionError:
            # A row naming a missing linked row or file fails its whole batch;
            # written a row at a time, only that row is skipped.
            result.stopped = await _row_by_row(
                user_id, info, batch, result, skipped, organization_id
            )
            if result.stopped:
                break
    skipped.sort(key=lambda row: row.line)
    result.skipped, result.skipped_rows = len(skipped), skipped[:SKIPPED_SHOWN]
    return result


async def _row_by_row(
    user_id: str,
    info: CollectionInfo,
    batch: list[tuple[int, dict[str, Any]]],
    result: ImportResult,
    skipped: list[SkippedRow],
    organization_id: str,
) -> str | None:
    """Writes *batch* one row at a time, skipping each row refused; why writing
    stopped, when the collection or the account filled up."""
    for line, values in batch:
        try:
            _count(result, await _write_rows(user_id, info, [values], organization_id))
        except CollectionFullError as error:
            return str(error)
        except CollectionError as error:
            skipped.append(SkippedRow(line=line, reason=str(error)))
    return None


async def _write_rows(
    user_id: str,
    info: CollectionInfo,
    rows: list[dict[str, Any]],
    organization_id: str,
) -> WriteResult:
    return await db.write_rows(
        user_id,
        info.id,
        rows,
        writer=IMPORTED,
        match_on_key=info.key_field is not None,
        create=False,
        organization_id=organization_id,
    )


def _count(result: ImportResult, written: WriteResult) -> None:
    result.collection = written.collection
    result.added += written.added
    result.updated += written.updated
    result.held += sum(written.held.values())


def _refusal(fields: FieldSet, values: dict[str, Any], key: str | None) -> str | None:
    if key is not None and values.get(key) is None:
        return f"It has no {key}"
    try:
        row = fields.coerce_row(values, grow=False)
        check_row_size(row, fields)
    except CollectionError as error:
        return str(error)
    # A key that cleans to nothing, such as a NUL-only cell, names no row.
    if key is not None and key_text(row.get(key)) is None:
        return f"It has no {key}"
    return None


def _spec(column: ImportColumn) -> FieldSpec:
    return FieldSpec(
        name=column.name,
        type=column.type,
        options=list(column.options),
        unit=column.unit,
    )


def _stored_keys(column: ImportColumn, values: list[str]) -> list[str]:
    """Each value as the key its row is matched on: as numbers, 01 and 1 are one."""
    field = CollectionField(name=column.name, type=column.type, unit=column.unit)
    keys: list[str] = []
    for text in values:
        try:
            keys.append(key_text(coerce(field, typed(column, text))) or "")
        except (TypeError, ValueError):
            keys.append(text)
    return keys


def _could_be_key(values: list[str]) -> bool:
    clean = [v.strip() for v in values]
    return all(clean) and len(set(clean)) == len(clean)


def _decode(raw: bytes) -> str:
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


def _rows(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """The file's rows that hold anything, each with its number in the file."""
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    kept = (
        (number, row)
        for number, row in enumerate(reader, start=1)
        if any(cell.strip() for cell in row)
    )
    try:
        # The header, the most rows an import takes, and one more to refuse the file by.
        return list(itertools.islice(kept, MAX_IMPORT_ROWS + 2))
    except csv.Error as error:
        raise CollectionError(f"That file isn't a CSV this can read: {error}") from None


def _names(header: list[str]) -> list[str]:
    names = [""] * len(header)
    seen: set[str] = set()
    # Names as written go first, so a real id column keeps id over an _id one.
    renamed = [raw.strip()[:1] in ("", "_") for raw in header]
    for index in sorted(range(len(header)), key=lambda i: renamed[i]):
        raw = header[index]
        # A field name can't start with _, so an _id column imports as id.
        base = raw.strip().lstrip("_ ")[:MAX_FIELD_NAME_CHARS] or f"column {index + 1}"
        name, n = base, 2
        while name.casefold() in seen:
            name, n = f"{base[: MAX_FIELD_NAME_CHARS - 4]} {n}", n + 1
        seen.add(name.casefold())
        names[index] = name
    return names


def _padded(row: list[str], width: int) -> list[str]:
    return (row + [""] * width)[:width]


def _unguarded(cell: str) -> str:
    return cell[1:] if cell[:1] == "'" and cell[1:2] in FORMULA_STARTS else cell


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float, str)):
        return str(value)
    return json.dumps(value, ensure_ascii=False)
