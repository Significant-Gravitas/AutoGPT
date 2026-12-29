"""Query parameters for Xero's list endpoints.

Xero filters a list with its own query parameters where it has them
(Statuses, ContactIDs, InvoiceNumbers, SearchTerm) and with a `where`
expression otherwise: C#-like, with == for equals, AND between conditions,
strings in double quotes and dates as DateTime(yyyy, mm, dd).
"""

from datetime import date
from typing import Literal

from ._api import xero_id

PaymentStatus = Literal["any", "unpaid", "overdue", "paid", "draft"]

PAYMENT_STATUS_HELP = (
    "unpaid: approved and still owed; overdue: owed and past its due date "
    "where the organisation is; paid: paid in full; draft: not approved yet (draft or awaiting "
    "approval), so not in the books; any: every status, voided and deleted "
    "included"
)

# The statuses of an invoice or bill per filter; overdue adds a due-date check.
_STATUSES: dict[PaymentStatus, str] = {
    "unpaid": "AUTHORISED",
    "overdue": "AUTHORISED",
    "paid": "PAID",
    "draft": "DRAFT,SUBMITTED",
}


def billable_params(
    kind: Literal["ACCREC", "ACCPAY"],
    status: PaymentStatus,
    contact_id: str,
    number: str,
    due_from: date | None,
    due_to: date | None,
    limit: int,
    today: date | None,
) -> dict[str, str]:
    """GET /Invoices parameters for sales invoices (ACCREC) or bills (ACCPAY),
    soonest due first. A number names one document, so it is found whatever
    its status. `today` is only read for the overdue ones."""
    where = [f"Type=={quoted(kind)}"]
    params: dict[str, str] = {}
    if number.strip():
        params["InvoiceNumbers"] = list_value(number, "An invoice or bill number")
    elif status in _STATUSES:
        params["Statuses"] = _STATUSES[status]
        if status == "overdue":
            if today is None:
                raise ValueError("What is overdue depends on today's date.")
            where.append(f"DueDate<{datetime_literal(today)}")
    if contact_id.strip():
        params["ContactIDs"] = xero_id(contact_id, "A Xero contact id")
    where += date_range("DueDate", due_from, due_to)
    return {
        **params,
        "where": " AND ".join(where),
        "order": "DueDate",
        # A page brings each document's lines, which a plain list leaves out.
        "page": "1",
        "pageSize": str(limit),
        "unitdp": "4",
    }


def date_range(field: str, start: date | None, end: date | None) -> list[str]:
    """Conditions keeping `field` between `start` and `end`, both included."""
    conditions = []
    if start:
        conditions.append(f"{field}>={datetime_literal(start)}")
    if end:
        conditions.append(f"{field}<={datetime_literal(end)}")
    return conditions


def datetime_literal(day: date) -> str:
    return f"DateTime({day.year}, {day.month:02d}, {day.day:02d})"


def quoted(value: str) -> str:
    """A string literal for a `where` expression. Xero documents no escape
    for a quote inside one, so a value with a quote or backslash is refused
    rather than let it end the string early."""
    if '"' in value or "\\" in value:
        raise ValueError(f"A Xero filter value can't contain \" or \\: {value!r}.")
    return f'"{value}"'


def list_value(value: str, what: str) -> str:
    """One value for a comma-separated list parameter."""
    text = value.strip()
    if "," in text:
        raise ValueError(f"{what} can't contain a comma: {value!r}.")
    return text
