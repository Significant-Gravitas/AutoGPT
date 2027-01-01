"""Invoices as Square's API sends them, and as the blocks output them.

https://developer.squareup.com/reference/square/objects/Invoice
An invoice holds the payment schedule; what is billed is on its order.
"""

from datetime import date, datetime
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field

from ._api import SquareAPI, path_id
from ._money import Money, show, show_money, units
from ._paging import Page

_OWED_STATUSES = {"UNPAID", "SCHEDULED", "PARTIALLY_PAID", "PAYMENT_PENDING"}


class _PaymentRequest(BaseModel):
    due_date: date | None = None
    computed_amount_money: Money | None = None
    total_completed_amount_money: Money | None = None
    automatic_payment_source: str | None = None

    @property
    def owed(self) -> int:
        return max(
            units(self.computed_amount_money)
            - units(self.total_completed_amount_money),
            0,
        )


class _Recipient(BaseModel):
    customer_id: str | None = None
    given_name: str | None = None
    family_name: str | None = None
    company_name: str | None = None
    email_address: str | None = None

    @property
    def name(self) -> str:
        person = " ".join(part for part in (self.given_name, self.family_name) if part)
        return person or self.company_name or ""


class InvoiceRecord(BaseModel):
    id: str = Field(min_length=1)
    version: int = 0
    status: str = ""
    invoice_number: str | None = None
    title: str | None = None
    description: str | None = None
    location_id: str | None = None
    order_id: str | None = None
    delivery_method: str | None = None
    public_url: str | None = None
    scheduled_at: str | None = None
    timezone: str | None = None
    created_at: str | None = None
    primary_recipient: _Recipient | None = None
    payment_requests: list[_PaymentRequest] | None = None

    @property
    def requests(self) -> list[_PaymentRequest]:
        return self.payment_requests or []

    @property
    def recipient(self) -> _Recipient:
        return self.primary_recipient or _Recipient()

    @property
    def charges_automatically(self) -> bool:
        return any(
            request.automatic_payment_source not in (None, "NONE")
            for request in self.requests
        )

    @property
    def next_due(self) -> date | None:
        """The earliest due date with something still owed on it."""
        if self.status not in _OWED_STATUSES | {"DRAFT"}:
            return None
        dates = [r.due_date for r in self.requests if r.due_date and r.owed]
        return min(dates, default=None)

    def is_overdue(self, now: datetime) -> bool:
        if self.status not in {"UNPAID", "PARTIALLY_PAID"} or not self.next_due:
            return False
        return self.next_due < now.astimezone(ZoneInfo(self.timezone or "UTC")).date()


class SquareInvoice(BaseModel):
    id: str = Field(description="Invoice ID, which the other Square blocks take")
    invoice_number: str = Field(default="", description="The number customers see")
    status: str = Field(
        description="DRAFT, SCHEDULED, UNPAID, PARTIALLY_PAID, PAYMENT_PENDING, PAID, "
        "PARTIALLY_REFUNDED, REFUNDED, CANCELED or FAILED"
    )
    overdue: bool = Field(default=False, description="Owed and past its due date")
    title: str = ""
    message: str = ""
    customer_id: str = ""
    customer_name: str = ""
    customer_email: str = ""
    currency: str = ""
    total: str = Field(default="", description="The whole invoice, tax included")
    paid: str = Field(default="", description="Paid so far")
    owed: str = Field(
        default="",
        description="Still owed; 0 for a draft, which nobody has been asked for",
    )
    due_date: str = Field(default="", description="The next due date, if any is owed")
    delivery_method: str = Field(
        default="",
        description="EMAIL or SMS: Square sends it; SHARE_MANUALLY: you send its link",
    )
    payment_url: str = Field(
        default="", description="Where the customer pays; only once published"
    )
    location_id: str = ""
    order_id: str = ""
    created_at: str = ""
    version: int = Field(default=0, description="Goes up each time it is changed")

    @classmethod
    def from_record(cls, record: InvoiceRecord, now: datetime) -> "SquareInvoice":
        amounts = [r.computed_amount_money for r in record.requests]
        currency = next((m.currency for m in amounts if m and m.currency), "")
        owed = (
            sum(r.owed for r in record.requests)
            if record.status in _OWED_STATUSES
            else 0
        )
        paid = sum(units(r.total_completed_amount_money) for r in record.requests)
        return cls(
            id=record.id,
            invoice_number=record.invoice_number or "",
            status=record.status,
            overdue=record.is_overdue(now),
            title=record.title or "",
            message=record.description or "",
            customer_id=record.recipient.customer_id or "",
            customer_name=record.recipient.name,
            customer_email=record.recipient.email_address or "",
            currency=currency,
            total=show(sum(units(m) for m in amounts), currency),
            paid=show(paid, currency),
            owed=show(owed, currency),
            due_date=record.next_due.isoformat() if record.next_due else "",
            delivery_method=record.delivery_method or "",
            payment_url=record.public_url or "",
            location_id=record.location_id or "",
            order_id=record.order_id or "",
            created_at=record.created_at or "",
            version=record.version,
        )


class SquareInvoiceLine(BaseModel):
    name: str
    variation: str = Field(default="", description="E.g. 'Large'")
    note: str = ""
    quantity: str
    unit_price: str
    total: str = Field(description="For the line, with its tax and discounts")


class InvoiceReply(BaseModel):
    invoice: InvoiceRecord


class _InvoicesReply(BaseModel):
    invoices: list[InvoiceRecord] = Field(default_factory=list)
    cursor: str | None = None


class _OrderLine(BaseModel):
    name: str | None = None
    variation_name: str | None = None
    note: str | None = None
    quantity: str = "1"
    base_price_money: Money | None = None
    total_money: Money | None = None


class _Order(BaseModel):
    line_items: list[_OrderLine] | None = None


class _OrderReply(BaseModel):
    order: _Order


async def get_invoice(api: SquareAPI, invoice_id: str) -> InvoiceRecord:
    return (await api.get(InvoiceReply, f"/v2/invoices/{path_id(invoice_id)}")).invoice


async def search_invoices(
    api: SquareAPI, filters: dict[str, list[str]], cursor: str, limit: int
) -> Page[InvoiceRecord]:
    query: dict[str, object] = {
        "query": {
            "filter": filters,
            # Every invoice has this date, drafts included: a draft's is the day
            # it was made, the others' the day they are or were sent.
            "sort": {"field": "INVOICE_SORT_DATE", "order": "DESC"},
        },
        "limit": limit,
    }
    if cursor:
        query["cursor"] = cursor
    reply = await api.search(_InvoicesReply, "/v2/invoices/search", query)
    return Page(records=reply.invoices, cursor=reply.cursor or "")


async def get_lines(api: SquareAPI, order_id: str) -> list[SquareInvoiceLine]:
    reply = await api.get(_OrderReply, f"/v2/orders/{path_id(order_id)}")
    return [
        SquareInvoiceLine(
            name=line.name or "",
            variation=line.variation_name or "",
            note=line.note or "",
            quantity=line.quantity,
            unit_price=show_money(line.base_price_money),
            total=show_money(line.total_money),
        )
        for line in reply.order.line_items or []
    ]
