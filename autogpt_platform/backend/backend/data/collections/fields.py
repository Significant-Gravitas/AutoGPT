"""Field types: what fits each one, what converts without loss, and what a new
field's type is inferred from."""

import json
import math
import re
from datetime import UTC, date, datetime
from typing import Any
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

from backend.util.json import sanitize_string

from .model import (
    KEY_TYPES,
    MAX_FIELD_NAME_CHARS,
    MAX_FIELDS,
    MAX_FILES_PER_CELL,
    MAX_LINK_FIELDS,
    MAX_LINK_TARGETS,
    MAX_OPTIONS,
    MAX_ROW_BYTES,
    MAX_TEXT_CHARS,
    CollectionError,
    CollectionField,
    FieldType,
)

_NUMBER = re.compile(r"[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?")
_INTEGER = re.compile(r"[+-]?\d+")
MAX_EMAIL_CHARS = 320
_PHONE = re.compile(r"[0-9 ()+\-]+")
# Fewer digits is a short code or a stray number, not a number to call back.
MIN_PHONE_DIGITS = 5
# Only the extended form: fromisoformat also reads "20261122-1" and "2026-W47-1".
_EXTENDED_DATE = re.compile(r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}.*)?")
_TRUE = {"true", "yes", "1"}
_FALSE = {"false", "no", "0", ""}


class FieldSet:
    """A collection's fields, found by name or alias without case, and grown
    as writers name new ones."""

    def __init__(self, fields: list[CollectionField], *, zone: str = "UTC"):
        self.fields = [f.model_copy(deep=True) for f in fields]
        self.changed = False
        # The owner's time zone: a time typed without one is read in it.
        self.zone = zone

    def find(self, name: str) -> CollectionField | None:
        wanted = name.strip().casefold()
        for field in self.fields:
            if field.name.casefold() == wanted or wanted in (
                a.casefold() for a in field.aliases
            ):
                return field
        return None

    def require(self, name: str) -> CollectionField:
        field = self.find(name)
        if field is None:
            raise CollectionError(f"This collection has no field named '{name}'")
        return field

    def add(self, field: CollectionField) -> CollectionField:
        check_field_name(field.name)
        # Stored trimmed, the form find() compares a name against.
        field.name = field.name.strip()
        if self.find(field.name):
            raise CollectionError(f"A field named '{field.name}' already exists")
        if len(self.fields) >= MAX_FIELDS:
            raise CollectionError(
                f"A collection holds at most {MAX_FIELDS} fields; '{field.name}' "
                "would be one more"
            )
        if field.type is FieldType.LINK and len(self.links()) >= MAX_LINK_FIELDS:
            raise CollectionError(
                f"A collection holds at most {MAX_LINK_FIELDS} link fields; "
                f"'{field.name}' would be one more"
            )
        self.fields.append(field)
        self.changed = True
        return field

    def links(self) -> list[CollectionField]:
        return [f for f in self.fields if f.type is FieldType.LINK]

    def formula_names(self) -> list[str]:
        return [f.name for f in self.fields if f.formula]

    def coerce_row(self, values: dict[str, Any], *, grow: bool) -> dict[str, Any]:
        """*values* keyed by canonical field name and converted to each type;
        with *grow*, an unknown name becomes a field of the inferred type. Only
        an automated write grows a collection, so such a name is from outside."""
        row: dict[str, Any] = {}
        for name, value in values.items():
            field = self.find(name)
            if field is None:
                if not grow:
                    raise CollectionError(
                        f"This collection has no field named '{name}'"
                    )
                field = self.add(
                    CollectionField(
                        name=name.strip(),
                        type=infer_type(value),
                        named_from_outside=True,
                    )
                )
            if field.formula:
                raise CollectionError(
                    f"'{field.name}' is worked out by its formula, so it can't be written"
                )
            row[field.name] = self._coerce(field, value)
        return row

    def _coerce(self, field: CollectionField, value: Any) -> Any:
        try:
            converted = coerce(field, value, zone=self.zone)
        except (TypeError, ValueError) as e:
            raise CollectionError(f"Field '{field.name}': {e}") from e
        if field.type in (FieldType.SELECT, FieldType.MULTI_SELECT):
            converted = self._with_options(field, converted)
        return converted

    def _with_options(self, field: CollectionField, value: Any) -> Any:
        picked = value if isinstance(value, list) else [value]
        resolved = []
        for option in picked:
            if option is None:
                continue
            known = _known_option(field, option)
            if known is None:
                if len(field.options) >= MAX_OPTIONS:
                    raise CollectionError(
                        f"Field '{field.name}' has the most options a field takes "
                        f"({MAX_OPTIONS}); '{option}' is not one of them"
                    )
                field.options.append(option)
                self.changed = True
                known = option
            resolved.append(known)
        if isinstance(value, list):
            return list(dict.fromkeys(resolved))
        return resolved[0] if resolved else None


def stored_fields(raw: Any) -> list[CollectionField]:
    """A collection's fields as its row in the database holds them."""
    return (
        [CollectionField.model_validate(f) for f in raw]
        if isinstance(raw, list)
        else []
    )


def coerce(field: CollectionField, value: Any, *, zone: str = "UTC") -> Any:
    """*value* as *field*'s type, converted only where nothing is lost; None clears.
    A time without a zone is read in *zone*, the owner's."""
    value = _without_control_chars(value)
    if value is None:
        return None
    if field.type is FieldType.DATE:
        return _date(value, zone)
    if field.type is FieldType.LINK:
        return _link_refs(field, value)
    if field.type is FieldType.FILE:
        # No files is an empty cell, never [], which a workflow input reads as text.
        return _file_refs(value) or None
    if field.type is FieldType.MULTI_SELECT:
        items = value if isinstance(value, list) else [value]
        return [_option(item) for item in items if item is not None]
    return _COERCERS[field.type](value)


def as_stored(field: CollectionField, value: Any, *, zone: str = "UTC") -> Any:
    """*value* in the form a write to *field* stores it, options matched without
    case but never added; a time without a zone read in *zone*."""
    converted = coerce(field, value, zone=zone)
    if field.type not in (FieldType.SELECT, FieldType.MULTI_SELECT):
        return converted
    if not isinstance(converted, list):
        return _known_option(field, converted) or converted
    return list(dict.fromkeys(_known_option(field, o) or o for o in converted))


def infer_type(value: Any) -> FieldType:
    # A file field skips empty entries, so inferring one does too.
    named = [v for v in value if v is not None] if isinstance(value, list) else []
    if _names_a_file(value) or (named and all(_names_a_file(v) for v in named)):
        return FieldType.FILE
    if isinstance(value, bool):
        return FieldType.CHECKBOX
    if isinstance(value, (int, float)):
        return FieldType.NUMBER
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return FieldType.MULTI_SELECT
    if isinstance(value, str):
        text = value.strip()
        if _as_date(text) is not None:
            return FieldType.DATE
        if _is_http_url(text):
            return FieldType.URL
    # Email and phone stay text unless declared: an order number reads like a phone.
    return FieldType.TEXT


def check_field_name(name: str) -> None:
    clean = name.strip()
    if not clean or len(clean) > MAX_FIELD_NAME_CHARS:
        raise CollectionError(f"A field name is 1 to {MAX_FIELD_NAME_CHARS} characters")
    if clean.startswith("_"):
        raise CollectionError("A field name cannot start with '_'")


def check_key_field(fields: FieldSet, name: str) -> str:
    """The name of the field *name* finds, refused unless its type can key a row."""
    field = fields.require(name)
    if field.type not in KEY_TYPES:
        example = (
            " (a date can be written as text, like 2026-12-14)"
            if field.type is FieldType.DATE
            else ""
        )
        raise CollectionError(
            f"'{field.name}' is a {_TYPE_NAMES.get(field.type, field.type.value)} "
            f"field, which can't be the key; key by a text field instead{example}"
        )
    if field.formula:
        raise CollectionError(f"'{field.name}' is a formula, which can't be the key")
    return field.name


def check_title_field(fields: FieldSet, name: str) -> str:
    """The title field's canonical name; a link's value is a row id, no title."""
    field = fields.require(name)
    if field.type is FieldType.LINK:
        raise CollectionError(
            f"'{field.name}' is a link field, which can't be the title"
        )
    if field.type is FieldType.FILE:
        raise CollectionError(f"'{field.name}' holds files; rows can't be titled by it")
    return field.name


def name_key(name: str) -> str:
    """The one form a collection's name is stored and looked up in."""
    return " ".join(name.split()).casefold()


def check_row_size(values: dict[str, Any], fields: FieldSet) -> None:
    size = written_size(values, fields)
    if size > MAX_ROW_BYTES:
        raise CollectionError(
            f"A row holds at most {MAX_ROW_BYTES // 1024} KB; this one is "
            f"{math.ceil(size / 1024)} KB"
        )


def written_size(values: dict[str, Any], fields: FieldSet) -> int:
    """The bytes a row's typed and written values take. A formula's value is left
    out: a write to another row can grow it, and each is cut to MAX_TEXT_CHARS."""
    formulas = set(fields.formula_names())
    written = {name: value for name, value in values.items() if name not in formulas}
    return len(json.dumps(written, ensure_ascii=False).encode())


def key_text(value: Any) -> str | None:
    """A key field's value as the text the row is matched on."""
    if value is None or value == "" or value == []:
        return None
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, list):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def _text(value: Any) -> str:
    if isinstance(value, (dict, list)):
        raise ValueError("a list or an object is not text")
    text = value if isinstance(value, str) else _plain(value)
    if len(text) > MAX_TEXT_CHARS:
        raise ValueError(f"text is at most {MAX_TEXT_CHARS:,} characters")
    return text


def _number(value: Any) -> int | float:
    if isinstance(value, bool):
        raise ValueError("a checkbox value is not a number")
    if isinstance(value, int):
        return _storable(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("not a finite number")
        return value
    if isinstance(value, str) and _NUMBER.fullmatch(text := value.strip()):
        # Whole numbers skip float, whose 53 bits would merge two long ids into one key.
        if _INTEGER.fullmatch(text):
            try:
                whole = int(text)
            except ValueError:  # past Python's 4,300-digit conversion limit
                raise ValueError("too large a number to store") from None
            return _storable(whole)
        number = float(text)
        if not math.isfinite(number):
            raise ValueError("not a finite number")
        return int(number) if number.is_integer() and "." not in text else number
    raise ValueError(f"'{_short(value)}' is not a number")


def _date(value: Any, zone: str) -> str:
    if not isinstance(value, str) or (parsed := _as_date(value.strip(), zone)) is None:
        raise ValueError(
            f"'{_short(value)}' is not a date; use 2026-11-22 or 2026-11-22T14:00"
        )
    return parsed


def _checkbox(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str) and value.strip().casefold() in _TRUE | _FALSE:
        return value.strip().casefold() in _TRUE
    raise ValueError(f"'{_short(value)}' is not true or false")


def _url(value: Any) -> str:
    if not isinstance(value, str) or not _is_http_url(value.strip()):
        raise ValueError(f"'{_short(value)}' is not an http or https address")
    return _text(value.strip())


def _email(value: Any) -> str:
    if not isinstance(value, str) or not is_email(value.strip()):
        raise ValueError(f"'{_short(value)}' is not an email address")
    # One case, so a key, a filter and a match on key find it however it was typed.
    return _text(value.strip().lower())


def _phone(value: Any) -> str:
    # Kept as typed, under a loose check: a number is written many ways.
    whole = isinstance(value, int) and not isinstance(value, bool)
    text = str(value) if whole else value
    if not isinstance(text, str) or not _is_phone(text.strip()):
        raise ValueError(
            f"'{_short(value)}' is not a phone number; use digits, spaces and + - ( )"
        )
    return _text(text.strip())


def is_email(text: str) -> bool:
    """name@domain.tld with no spaces, read in one pass whatever its length."""
    if len(text) > MAX_EMAIL_CHARS or any(c.isspace() for c in text):
        return False
    local, at, domain = text.partition("@")
    return bool(local and at) and "@" not in domain and "." in domain[1:-1]


def _option(value: Any) -> str:
    if isinstance(value, (dict, list, bool)):
        raise ValueError(f"'{_short(value)}' is not an option")
    text = _plain(value) if not isinstance(value, str) else value.strip()
    if not text or len(text) > 100:
        raise ValueError("an option is 1 to 100 characters")
    return text


def _link_refs(field: CollectionField, value: Any) -> str | list[str] | None:
    """The rows a link names, by id or by the target's key; the store resolves them."""
    items = value if isinstance(value, list) else [value]
    refs = list(dict.fromkeys(_link_ref(item) for item in items if item is not None))
    refs = [ref for ref in refs if ref]
    if not field.many:
        if len(refs) > 1:
            raise ValueError("links to one row; name one")
        return refs[0] if refs else None
    if len(refs) > MAX_LINK_TARGETS:
        raise ValueError(f"links to at most {MAX_LINK_TARGETS} rows")
    return refs


def _link_ref(value: Any) -> str:
    if isinstance(value, dict):
        value = value.get("id")
    if isinstance(value, (dict, list, bool)) or value is None:
        raise ValueError(f"'{_short(value)}' names no row; use its key or id")
    text = _plain(value).strip()
    if len(text) > 200:
        raise ValueError("a row's key or id is at most 200 characters")
    return text


def _file_refs(value: Any) -> list[dict[str, Any]]:
    """Each file as {"file_id"}, or the stored reference when given one back;
    the store checks every new id against the owner's files."""
    items = value if isinstance(value, list) else [value]
    refs: dict[str, dict[str, Any]] = {}
    for item in items:
        if item is None:
            continue
        if isinstance(item, dict) and isinstance(item.get("file_id"), str):
            refs[item["file_id"]] = {k: item[k] for k in _FILE_KEYS if k in item}
            continue
        if not isinstance(item, str) or not _is_file_ref(item):
            raise ValueError(
                f"'{_short(item)}' is not a file; name one of the user's files as "
                "workspace://<file id>"
            )
        raw = item.strip().removeprefix("workspace://").split("#", 1)[0]
        if not raw or raw.startswith("/"):
            raise ValueError(
                f"'{_short(item)}' names a file by its path; use workspace://<file id>"
            )
        refs.setdefault(raw, {"file_id": raw})
    if len(refs) > MAX_FILES_PER_CELL:
        raise ValueError(f"a file field holds at most {MAX_FILES_PER_CELL} files")
    return list(refs.values())


def _is_file_ref(value: Any) -> bool:
    return isinstance(value, str) and value.strip().startswith("workspace://")


def _names_a_file(value: Any) -> bool:
    """A file as a file field takes it: workspace://<id>, or a reference read back."""
    return _is_file_ref(value) or (
        isinstance(value, dict) and isinstance(value.get("file_id"), str)
    )


_FILE_KEYS = ("file_id", "name", "mime", "size")

_COERCERS = {
    FieldType.TEXT: _text,
    FieldType.NUMBER: _number,
    FieldType.SELECT: _option,
    FieldType.CHECKBOX: _checkbox,
    FieldType.URL: _url,
    FieldType.EMAIL: _email,
    FieldType.PHONE: _phone,
}
_TYPE_NAMES = {FieldType.MULTI_SELECT: "multi-select"}


def _as_date(text: str, zone: str = "UTC") -> str | None:
    if not _EXTENDED_DATE.fullmatch(text):
        return None
    try:
        if len(text) == 10:
            return date.fromisoformat(text).isoformat()
        moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=ZoneInfo(zone))
    moment = moment.astimezone(UTC)
    return moment.replace(tzinfo=None).isoformat(timespec="seconds") + "Z"


def _is_http_url(text: str) -> bool:
    if any(c.isspace() for c in text):
        return False
    try:
        parsed = urlparse(text)
    except ValueError:  # "http://[draft" is no address, but urlparse raises on it
        return False
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


def _is_phone(text: str) -> bool:
    return bool(_PHONE.fullmatch(text)) and (
        sum(c.isdigit() for c in text) >= MIN_PHONE_DIGITS
    )


def _known_option(field: CollectionField, option: str) -> str | None:
    return next((o for o in field.options if o.casefold() == option.casefold()), None)


def _storable(number: int) -> int:
    # Past float range a number can't be compared, summed or shown, nor written as text.
    try:
        float(number)
    except OverflowError:
        raise ValueError("too large a number to store") from None
    return number


def _without_control_chars(value: Any) -> Any:
    """The text the database keeps of *value*, so a key and its value agree."""
    if isinstance(value, str):
        return sanitize_string(value)
    if isinstance(value, list):
        return [sanitize_string(v) if isinstance(v, str) else v for v in value]
    return value


def _plain(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _short(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    return text if len(text) <= 40 else text[:39] + "…"
