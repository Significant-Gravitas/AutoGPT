"""Payments and refunds as Square's API sends them.

https://developer.squareup.com/reference/square/objects/Payment
https://developer.squareup.com/reference/square/objects/PaymentRefund
"""

from datetime import datetime
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field

from ._api import SquareAPI
from ._money import Money, show, show_money, units
from ._paging import Page

# Cash and payments taken outside Square cost no processing fee.
_UNCHARGED_SOURCES = {"CASH", "EXTERNAL"}


class _Fee(BaseModel):
    amount_money: Money | None = None


class _Card(BaseModel):
    card_brand: str | None = None
    last_4: str | None = None


class _CardDetails(BaseModel):
    card: _Card | None = None


class PaymentRecord(BaseModel):
    id: str
    status: str = ""
    created_at: datetime
    amount_money: Money | None = None
    tip_money: Money | None = None
    total_money: Money | None = None
    app_fee_money: Money | None = None
    refunded_money: Money | None = None
    processing_fee: list[_Fee] | None = None
    source_type: str | None = None
    card_details: _CardDetails | None = None
    customer_id: str | None = None
    order_id: str | None = None
    note: str | None = None
    receipt_url: str | None = None

    @property
    def card(self) -> _Card:
        return (self.card_details and self.card_details.card) or _Card()

    @property
    def fee_units(self) -> int:
        """Square's own fee and any fee another app took from the payment."""
        return _fees(self.processing_fee) + units(self.app_fee_money)

    @property
    def fee_is_missing(self) -> bool:
        """Square adds its fee to a payment some time after taking it."""
        return (
            not self.processing_fee
            and self.source_type not in _UNCHARGED_SOURCES
            and self.card.card_brand != "SQUARE_GIFT_CARD"
        )


class RefundRecord(BaseModel):
    id: str
    status: str | None = None
    created_at: datetime
    amount_money: Money
    app_fee_money: Money | None = None
    processing_fee: list[_Fee] | None = None

    @property
    def fee_units(self) -> int:
        """Below zero when the refund returned a fee to the business."""
        return _fees(self.processing_fee) - units(self.app_fee_money)


class SquarePayment(BaseModel):
    id: str = Field(description="Payment ID in Square")
    status: str = Field(
        description="COMPLETED, APPROVED (held, not yet taken), PENDING, CANCELED "
        "or FAILED"
    )
    created_at: str = Field(description="When it was taken, in the location's time")
    currency: str
    amount: str = Field(description="What was charged, tax included, before the tip")
    tip: str
    total: str = Field(description="Amount and tip together")
    fees: str = Field(description="Processing and app fees taken out of it")
    refunded: str = Field(description="How much of it has been refunded so far")
    paid_with: str = Field(description="E.g. CARD, CASH, WALLET or EXTERNAL")
    card_brand: str = ""
    card_last_4: str = ""
    customer_id: str = ""
    order_id: str = ""
    note: str = ""
    receipt_url: str = ""

    @classmethod
    def from_record(cls, record: PaymentRecord, zone: ZoneInfo) -> "SquarePayment":
        currency = (record.total_money and record.total_money.currency) or ""
        return cls(
            id=record.id,
            status=record.status,
            created_at=record.created_at.astimezone(zone).isoformat(timespec="seconds"),
            currency=currency,
            amount=show(units(record.amount_money), currency),
            tip=show(units(record.tip_money), currency),
            total=show_money(record.total_money),
            fees=show(record.fee_units, currency),
            refunded=show(units(record.refunded_money), currency),
            paid_with=record.source_type or "",
            card_brand=record.card.card_brand or "",
            card_last_4=record.card.last_4 or "",
            customer_id=record.customer_id or "",
            order_id=record.order_id or "",
            note=record.note or "",
            receipt_url=record.receipt_url or "",
        )


class _PaymentsReply(BaseModel):
    payments: list[PaymentRecord] = Field(default_factory=list)
    cursor: str | None = None


class _RefundsReply(BaseModel):
    refunds: list[RefundRecord] = Field(default_factory=list)
    cursor: str | None = None


async def list_payments(
    api: SquareAPI, params: dict[str, str], cursor: str, limit: int
) -> Page[PaymentRecord]:
    """Needs a location_id: without one Square returns only the main location's."""
    reply = await api.get(_PaymentsReply, "/v2/payments", _paged(params, cursor, limit))
    return Page(records=reply.payments, cursor=reply.cursor or "")


async def list_refunds(
    api: SquareAPI, params: dict[str, str], cursor: str, limit: int
) -> Page[RefundRecord]:
    reply = await api.get(_RefundsReply, "/v2/refunds", _paged(params, cursor, limit))
    return Page(records=reply.refunds, cursor=reply.cursor or "")


def _paged(params: dict[str, str], cursor: str, limit: int) -> dict[str, str]:
    page = {**params, "limit": str(limit)}
    return {**page, "cursor": cursor} if cursor else page


def _fees(fees: list[_Fee] | None) -> int:
    return sum(units(fee.amount_money) for fee in fees or [])
