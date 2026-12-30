import base64
import hashlib
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict

# What a cursor's ``group_id`` holds: a personal wallet's pages are keyed by
# each group's id (1), an organization's by a hash of it (2,
# `queries._ORGANIZATION`). A cursor of another version keys its position
# differently, so it would skip or repeat the charges sharing its time; it is
# refused.
CursorVersion = Literal[1, 2]
PERSONAL_CURSOR: CursorVersion = 1
ORGANIZATION_CURSOR: CursorVersion = 2


class CreditHistoryCursor(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: CursorVersion = PERSONAL_CURSOR
    snapshot_at: datetime
    transaction_time: datetime
    group_id: str
    scope: str


def cursor_scope(
    user_id: str,
    organization_id: str | None,
    kind: str | None,
    filter_key: str = "",
) -> str:
    ledger = (
        f"org:{organization_id}" if organization_id is not None else f"user:{user_id}"
    )
    # Without a filter it is what it was before there were any, so the pages
    # somebody is reading go on.
    narrowed = f"|{filter_key}" if filter_key else ""
    return hashlib.sha256(f"{ledger}|{kind or ''}{narrowed}".encode()).hexdigest()


def cursor_version(organization_id: str | None) -> CursorVersion:
    return PERSONAL_CURSOR if organization_id is None else ORGANIZATION_CURSOR


def as_utc(value: datetime) -> datetime:
    return (
        value.replace(tzinfo=timezone.utc)
        if value.tzinfo is None
        else value.astimezone(timezone.utc)
    )


def decode_cursor(
    cursor: str, scope: str, version: CursorVersion = PERSONAL_CURSOR
) -> CreditHistoryCursor:
    try:
        if len(cursor) > 4096:
            raise ValueError("Cursor too long")
        decoded = base64.b64decode(
            cursor + "=" * (-len(cursor) % 4), altchars=b"-_", validate=True
        )
        position = CreditHistoryCursor.model_validate_json(decoded)
        if (
            position.version != version
            or position.scope != scope
            or position.snapshot_at.tzinfo is None
            or position.transaction_time.tzinfo is None
            or position.transaction_time > position.snapshot_at
            or not position.group_id
        ):
            raise ValueError("Invalid cursor fields")
        return position
    except ValueError as exc:
        raise ValueError("Invalid credit history cursor") from exc


def encode_cursor(position: CreditHistoryCursor) -> str:
    # Cursors are unsigned, untrusted pagination state. The server derives the
    # expected scope and query's ledger owner separately from the authorized
    # request; the scope hash is only a reuse check, not authorization.
    return (
        base64.urlsafe_b64encode(position.model_dump_json().encode())
        .decode()
        .rstrip("=")
    )
