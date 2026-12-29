"""Prices from the carriers connected to a ShipStation account.

https://docs.shipstation.com/rate-shopping
"""

from decimal import Decimal

from pydantic import BaseModel, Field

from ._api import ShipStationAPI, path_id
from ._dates import plain_day
from ._money import Money, add, show, show_money
from ._records import Moment, PageReply, Record, one_line


class ShipStationRate(BaseModel):
    carrier_id: str = Field(description="For Buy ShipStation Label")
    carrier: str
    service_code: str = Field(description="For Buy ShipStation Label")
    service: str
    package_type: str = Field(
        description="For Buy ShipStation Label, when a service has several"
    )
    total: str = Field(description="Shipping, insurance and surcharges together")
    currency: str
    duties_and_taxes: str = Field(
        description="Import duties and taxes, not in the total; empty if none"
    )
    delivery_days: int | None
    delivery_date: str = Field(description="When the carrier expects to deliver")
    guaranteed: bool = Field(description="Whether the carrier guarantees that date")
    trackable: bool
    warnings: list[str]


class RateRecord(Record):
    rate_id: str = ""
    carrier_id: str = ""
    carrier_friendly_name: str = ""
    service_code: str = ""
    service_type: str = ""
    package_type: str = ""
    shipping_amount: Money | None = None
    insurance_amount: Money | None = None
    confirmation_amount: Money | None = None
    other_amount: Money | None = None
    tax_amount: Money | None = None
    delivery_days: int | None = None
    estimated_delivery_date: Moment | None = None
    guaranteed_service: bool = False
    trackable: bool = False
    validation_status: str = ""
    warning_messages: list[str] = Field(default_factory=list)
    error_messages: list[str] = Field(default_factory=list)

    @property
    def total(self) -> Money | None:
        """ShipStation's own sum for "the total purchase price"."""
        if not self.shipping_amount:
            return None
        return add(
            self.shipping_amount,
            self.insurance_amount,
            self.confirmation_amount,
            self.other_amount,
        )

    @property
    def most_it_can_charge(self) -> Money | None:
        """The total and, since ShipStation leaves them out of its sum, any
        duties and taxes."""
        return add(self.total, self.tax_amount) if self.total else None

    @property
    def usable(self) -> bool:
        refused = self.validation_status == "invalid" or bool(self.error_messages)
        return not refused and self.total is not None

    @property
    def problem(self) -> str:
        why = "; ".join(self.error_messages) or "gave no usable price"
        return one_line(f"{self.carrier_friendly_name} {self.service_type}: {why}")

    def shown(self) -> ShipStationRate:
        total = self.total or Money()
        return ShipStationRate(
            carrier_id=self.carrier_id,
            carrier=self.carrier_friendly_name,
            service_code=self.service_code,
            service=self.service_type,
            package_type=self.package_type,
            total=show(total.amount),
            currency=total.currency,
            duties_and_taxes=(
                show_money(self.tax_amount)
                if self.tax_amount and self.tax_amount.amount
                else ""
            ),
            delivery_days=self.delivery_days,
            delivery_date=plain_day(self.estimated_delivery_date),
            guaranteed=self.guaranteed_service,
            trackable=self.trackable,
            warnings=[one_line(warning) for warning in self.warning_messages],
        )


class _RateError(Record):
    message: str = ""


class RateResponse(Record):
    status: str = ""
    rates: list[RateRecord] = Field(default_factory=list)
    invalid_rates: list[RateRecord] = Field(default_factory=list)
    errors: list[_RateError] = Field(default_factory=list)


class RatesReply(Record):
    rate_response: RateResponse


class Quotes(BaseModel):
    """Cheapest first, with what stopped other carriers from giving a price."""

    rates: list[ShipStationRate]
    problems: list[str] = Field(default_factory=list)


class _Carrier(Record):
    carrier_id: str
    disabled_by_billing_plan: bool = False
    connection_status: str = ""


class _CarriersPage(PageReply):
    carriers: list[_Carrier]


async def carrier_ids(api: ShipStationAPI, chosen: list[str]) -> list[str]:
    """The carriers asked for, or every one the account can use."""
    if picked := [path_id(one, "carrier") for one in chosen if one.strip()]:
        return picked
    found: list[_Carrier] = []
    page = pages = 1
    while page <= pages:
        reply = await api.get(
            _CarriersPage,
            "/v2/carriers",
            {"page": str(page), "include_extended_details": "false"},
        )
        found += reply.carriers
        page, pages = page + 1, reply.pages
    usable = [
        carrier.carrier_id
        for carrier in found
        if not carrier.disabled_by_billing_plan
        and carrier.connection_status != "pending_approval"
    ]
    if not usable:
        raise ValueError(
            "This ShipStation account has no carrier it can use yet. Connect one "
            "in ShipStation first."
        )
    return usable


def quotes(response: RateResponse) -> Quotes:
    usable = [rate for rate in response.rates if rate.usable]
    refused = [rate for rate in response.rates if not rate.usable]
    problems = [rate.problem for rate in refused + response.invalid_rates]
    problems += [one_line(error.message) for error in response.errors if error.message]
    if response.status == "working":
        problems.append("Some carriers had not answered yet, so prices are missing.")
    return Quotes(
        rates=[rate.shown() for rate in sorted(usable, key=_price)],
        problems=list(dict.fromkeys(problems)),
    )


def _price(rate: RateRecord) -> tuple[str, Decimal]:
    """Amounts in different currencies can't be compared, so each is on its own."""
    total = rate.total or Money()
    return total.currency, total.amount
