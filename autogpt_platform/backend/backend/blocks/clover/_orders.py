"""Orders and the money taken for them, as Clover's API sends them.

https://docs.clover.com/dev/reference/ordergetorders
https://docs.clover.com/dev/reference/paygetpayments
"""

from decimal import Decimal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field

from ._api import CloverAPI, Elements, Params, Record, StoredRecord, unwrap
from ._dates import Period, local_time
from ._money import show

# Clover cuts a list inside another record to its first 100 entries.
# https://docs.clover.com/dev/docs/paginating-elements
NESTED_LIMIT = 100
# unitQty is in thousandths of the unit the item is priced by.
_UNIT_QTY_SCALE = 1000


class PaymentRecord(StoredRecord):
    result: str | None = None
    created_time: int | None = None
    amount: int | None = None
    tip_amount: int | None = None
    tax_amount: int | None = None

    @property
    def taken(self) -> bool:
        return self.result == "SUCCESS"

    @property
    def called_off(self) -> bool:
        return self.result in {"FAIL", "VOIDED"}


class RefundRecord(StoredRecord):
    """A refund of a payment. Its amount has the tax and tip in it."""

    created_time: int | None = None
    amount: int | None = None
    status: str | None = None
    voided: bool | None = None

    @property
    def stands(self) -> bool:
        return not self.voided and self.status != "FAIL"


class CreditRecord(StoredRecord):
    """A manual refund: money given back without a sale to refund."""

    created_time: int | None = None
    amount: int | None = None
    result: str | None = None
    voided: bool | None = None

    @property
    def stands(self) -> bool:
        return not self.voided and self.result not in {"FAIL", "VOIDED"}


class _ItemReference(Record):
    id: str | None = None


class _LineRecord(Record):
    item: _ItemReference | None = None
    name: str | None = None
    note: str | None = None
    price: int | None = None
    unit_qty: int | None = None
    unit_name: str | None = None
    refunded: bool | None = None
    exchanged: bool | None = None
    is_order_fee: bool | None = None

    @property
    def quantity(self) -> Decimal:
        """Clover adds one line per piece, and gives a quantity only for what
        is priced by a unit, such as a pound."""
        if not self.unit_name or self.unit_qty is None:
            return Decimal(1)
        return Decimal(self.unit_qty) / _UNIT_QTY_SCALE


class OrderRecord(StoredRecord):
    currency: str | None = None
    created_time: int | None = None
    title: str | None = None
    note: str | None = None
    state: str | None = None
    payment_state: str | None = None
    total: int | None = None
    test_mode: bool | None = None
    line_items: Elements[_LineRecord] | None = None
    payments: Elements[PaymentRecord] | None = None
    refunds: Elements[RefundRecord] | None = None
    credits: Elements[CreditRecord] | None = None


class CloverOrderLine(BaseModel):
    name: str = ""
    item_id: str = Field(default="", description="Empty for a one-off line")
    price: str = Field(
        description="For one, or for one unit such as a pound, before extras, "
        "discounts and any tax added at the till"
    )
    quantity: float = Field(
        description="1 unless it is sold by a unit: two coffees are two lines"
    )
    unit: str = ""
    note: str = ""
    refunded: bool = False
    exchanged: bool = False
    is_service_charge: bool = Field(
        default=False, description="A charge added to the order, not something sold"
    )


class CloverOrderPayment(BaseModel):
    id: str
    status: str = Field(
        description="SUCCESS when the money was taken; others include AUTH (held) "
        "and PENDING"
    )
    created_at: str
    amount: str = Field(description="What was charged, tax included, before the tip")
    tax: str
    tip: str


class CloverOrder(BaseModel):
    id: str
    title: str = Field(default="", description="E.g. an order number or table")
    created_at: str = Field(description="In the business's own time")
    state: str = Field(default="", description="open, or locked once it is paid")
    payment_status: str = Field(
        default="",
        description="OPEN (not paid), PAID, PARTIALLY_PAID, REFUNDED, "
        "PARTIALLY_REFUNDED or CREDITED",
    )
    currency: str
    total: str = Field(
        description="What the order comes to, with discounts, tax and service "
        "charges, before tips and refunds"
    )
    paid: str = Field(description="Taken so far, before tips and refunds")
    tips: str
    refunded: str = Field(description="Given back so far, tax and tip included")
    note: str = ""
    lines: list[CloverOrderLine] = Field(
        description="What is on the order; removed lines are not listed"
    )
    payments: list[CloverOrderPayment]
    incomplete: bool = Field(
        default=False,
        description="True for an order too long for Clover to list in full, so "
        "lines, payments and the amounts added up from them can be missing some",
    )
    is_test: bool = Field(default=False, description="Made in Clover's test mode")

    @classmethod
    def from_record(
        cls, record: OrderRecord, zone: ZoneInfo, currency: str
    ) -> "CloverOrder":
        currency = record.currency or currency
        lines = unwrap(record.line_items)
        payments = unwrap(record.payments)
        refunds = unwrap(record.refunds)
        taken = [payment for payment in payments if payment.taken]
        returned = [refund for refund in refunds if refund.stands]
        return cls(
            id=record.id,
            title=record.title or "",
            created_at=local_time(record.created_time, zone),
            state=record.state or "",
            payment_status=record.payment_state or "",
            currency=currency,
            total=show(record.total or 0, currency),
            paid=show(sum(p.amount or 0 for p in taken), currency),
            tips=show(sum(p.tip_amount or 0 for p in taken), currency),
            refunded=show(sum(r.amount or 0 for r in returned), currency),
            note=record.note or "",
            lines=[_line(line, currency) for line in lines],
            payments=[_payment(payment, zone, currency) for payment in payments],
            incomplete=max(map(len, (lines, payments, refunds))) >= NESTED_LIMIT,
            is_test=bool(record.test_mode),
        )


async def list_orders(
    api: CloverAPI, period: Period, expand: str, offset: int, limit: int
) -> list[OrderRecord]:
    params = [*period.filters(), ("expand", expand), *_paged(offset, limit)]
    return unwrap(await api.get(Elements[OrderRecord], "/orders", params))


async def list_payments(
    api: CloverAPI, period: Period, offset: int, limit: int
) -> list[PaymentRecord]:
    params = [*period.filters(), *_paged(offset, limit)]
    return unwrap(await api.get(Elements[PaymentRecord], "/payments", params))


async def list_refunds(
    api: CloverAPI, period: Period, offset: int, limit: int
) -> list[RefundRecord]:
    params = [*period.filters(), *_paged(offset, limit)]
    return unwrap(await api.get(Elements[RefundRecord], "/refunds", params))


def _paged(offset: int, limit: int) -> Params:
    return [("offset", str(offset)), ("limit", str(limit))]


def _line(line: _LineRecord, currency: str) -> CloverOrderLine:
    return CloverOrderLine(
        name=line.name or "",
        item_id=(line.item and line.item.id) or "",
        price=show(line.price or 0, currency),
        quantity=float(line.quantity),
        unit=line.unit_name or "",
        note=line.note or "",
        refunded=bool(line.refunded),
        exchanged=bool(line.exchanged),
        is_service_charge=bool(line.is_order_fee),
    )


def _payment(
    payment: PaymentRecord, zone: ZoneInfo, currency: str
) -> CloverOrderPayment:
    return CloverOrderPayment(
        id=payment.id,
        status=payment.result or "",
        created_at=local_time(payment.created_time, zone),
        amount=show(payment.amount or 0, currency),
        tax=show(payment.tax_amount or 0, currency),
        tip=show(payment.tip_amount or 0, currency),
    )
