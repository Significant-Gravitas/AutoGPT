"""The QuickBooks query language: SQL-like, with AND only, ORDERBY as one word,
and every value quoted (Intuit's Java SDK builds queries this way)."""

from datetime import date
from typing import Literal

PaymentStatus = Literal["any", "unpaid", "overdue", "paid"]


def select(entity: str, where: list[str], order_by: str, limit: int) -> str:
    statement = f"SELECT * FROM {entity}"
    if where:
        statement += " WHERE " + " AND ".join(where)
    return f"{statement} ORDERBY {order_by} MAXRESULTS {limit}"


def status_filters(status: PaymentStatus, today: date) -> list[str]:
    """Filters on what is still owed; `today` decides what counts as overdue."""
    if status == "unpaid":
        return ["Balance > '0'"]
    if status == "overdue":
        return ["Balance > '0'", f"DueDate < {literal(today.isoformat())}"]
    if status == "paid":
        # Voiding zeroes a document's total as well as its balance, so a
        # voided invoice or bill would otherwise count as paid.
        return ["Balance = '0'", "TotalAmt > '0'"]
    return []


def date_range(field: str, start: date | None, end: date | None) -> list[str]:
    """Filters keeping `field` between `start` and `end`, both included."""
    filters = []
    if start:
        filters.append(f"{field} >= {literal(start.isoformat())}")
    if end:
        filters.append(f"{field} <= {literal(end.isoformat())}")
    return filters


def equals(field: str, value: str) -> list[str]:
    """A filter on `field`, or none when `value` is blank."""
    return [f"{field} = {literal(value.strip())}"] if value.strip() else []


def contains(field: str, value: str) -> list[str]:
    """A LIKE filter matching `value` anywhere in `field`, or none when blank.

    QuickBooks also reads `_` as a wildcard for any one character (measured on
    a sandbox company, though its docs name only `%`). It is let through,
    because refusing it would leave a name with an underscore unsearchable;
    such a search can also find names that differ only at that character."""
    if "%" in value:
        raise ValueError(
            "QuickBooks reads % in a name search as a wildcard; search without it."
        )
    return (
        [f"{field} LIKE {literal('%' + value.strip() + '%')}"] if value.strip() else []
    )


def literal(value: str) -> str:
    """A quoted literal, with quotes and backslashes escaped by a backslash."""
    escaped = value.replace("\\", "\\\\").replace("'", "\\'")
    return f"'{escaped}'"
