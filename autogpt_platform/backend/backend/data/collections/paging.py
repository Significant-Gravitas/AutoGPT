"""Paging a collection's rows by a cursor: a page ends at its last row's sort
value, creation time and id, and the next page starts after them, so rows added
or deleted meanwhile never repeat a row or skip one that was already there."""

import base64
import binascii
import json
import re
from datetime import date, datetime

from pydantic import BaseModel, ValidationError

from .model import CollectionError
from .query import Params


class Mark(BaseModel):
    """Where a page ended, and the order it was read in."""

    order: str | None
    value: str | None
    created: str
    id: str
    # The date "today" was read as, so every page matches the same rows.
    today: date | None = None


def encode(mark: Mark) -> str:
    return base64.urlsafe_b64encode(mark.model_dump_json().encode()).decode()


def decode(cursor: str, order: str | None) -> Mark:
    try:
        mark = Mark.model_validate_json(base64.urlsafe_b64decode(cursor.encode()))
    except (binascii.Error, ValueError, ValidationError):
        raise CollectionError("That cursor isn't one this list gave") from None
    if mark.order != order:
        raise CollectionError(
            "That cursor is for another sort order; start again from the first page"
        )
    return mark


class TimeMark(BaseModel):
    """Where a newest-first list by time ended: a history's or the deleted rows'."""

    at: datetime
    id: str


def encode_time(at: datetime, item_id: str) -> str:
    mark = TimeMark(at=at, id=item_id)
    return base64.urlsafe_b64encode(mark.model_dump_json().encode()).decode()


def decode_time(cursor: str) -> TimeMark:
    try:
        return TimeMark.model_validate_json(base64.urlsafe_b64decode(cursor.encode()))
    except (binascii.Error, ValueError, ValidationError):
        raise CollectionError("That cursor isn't one this list gave") from None


def order_key(field: str | None, direction: str) -> str | None:
    return json.dumps([field, direction]) if field else None


def after(
    mark: Mark,
    sortable: tuple[str, str] | None,
    descending: bool,
    params: Params,
) -> str:
    """The rows after *mark* in the order rows are listed: by the sort value
    with empty values last, then newest first, then by id."""
    _refuse_unreadable(mark, sortable[1] if sortable else None)
    created = f"{params.add(mark.created)}::timestamp"
    row_id = params.add(mark.id)
    tie = f'(r."createdAt" < {created} OR (r."createdAt" = {created} AND r."id" > {row_id}))'
    if sortable is None:
        return tie
    expr, cast = sortable
    if mark.value is None:
        return f"({expr} IS NULL AND {tie})"
    value = f"{params.add(mark.value)}::{cast}"
    beyond = "<" if descending else ">"
    return (
        f"({expr} {beyond} {value} OR {expr} IS NULL OR ({expr} = {value} AND {tie}))"
    )


def _refuse_unreadable(mark: Mark, cast: str | None) -> None:
    """A mark whose time or sort value the database could not read as its type."""
    try:
        datetime.fromisoformat(mark.created)
        if mark.value is not None and cast == "numeric":
            # Only the plain decimal form a page writes.
            readable = re.fullmatch(r"-?[0-9]+(\.[0-9]+)?", mark.value) is not None
        else:
            readable = (
                mark.value is None
                or cast != "boolean"
                or mark.value in ("true", "false")
            )
    except ValueError:
        readable = False
    if not readable:
        raise CollectionError("That cursor isn't one this list gave")
