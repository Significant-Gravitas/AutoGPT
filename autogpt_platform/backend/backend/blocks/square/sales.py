"""Add up a Square location's sales over some days."""

from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import date, datetime
from typing import TypeVar

from pydantic import BaseModel

from backend.sdk import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
    SchemaField,
)

from ._api import SquareAPI
from ._config import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    SquareCredentials,
    SquareCredentialsInput,
    square_credentials_field,
)
from ._dates import counted_until, day_start, payment_range, rfc3339
from ._locations import SquareLocation, find_location, location_field
from ._money import Money, show, units
from ._paging import MAX_PAGE_SIZE, Page
from ._payments import PaymentRecord, RefundRecord, list_payments, list_refunds

MAX_SUMMARY_PAGES = 100
# A refund counts from the moment it is made, while its money is still moving.
_COUNTED_REFUNDS = {"COMPLETED", "PENDING"}

Record = TypeVar("Record")


class SalesSummary(BaseModel):
    gross: str
    tips: str
    refunds: str
    fees: str
    net: str
    payment_count: int
    refund_count: int
    missing_fee_count: int
    currency: str
    time_zone: str
    location_name: str


TEST_SUMMARY = SalesSummary(
    gross="1250.00",
    tips="180.00",
    refunds="50.00",
    fees="39.50",
    net="1340.50",
    payment_count=24,
    refund_count=1,
    missing_fee_count=0,
    currency="USD",
    time_zone="America/Chicago",
    location_name="Main Street",
)


class SquareSalesSummaryBlock(Block):
    """What a location took over some days, and what was left after fees."""

    class Input(BlockSchemaInput):
        credentials: SquareCredentialsInput = square_credentials_field()
        start_date: date = SchemaField(
            description="First day to include, in the location's time zone"
        )
        end_date: date | None = SchemaField(
            default=None,
            description="Last day to include. Left out, it covers the first day only",
        )
        location: str = location_field()

    class Output(BlockSchemaOutput):
        gross: str = SchemaField(
            description="Taken from customers before tips, with tax included and "
            "discounts already off"
        )
        tips: str = SchemaField(description="Tips on those payments")
        refunds: str = SchemaField(
            description="Refunds made on these days, including of earlier payments"
        )
        fees: str = SchemaField(
            description="Processing and app fees, less any that refunds returned"
        )
        net: str = SchemaField(description="Gross plus tips, less refunds and fees")
        payment_count: int = SchemaField(description="Completed payments")
        refund_count: int = SchemaField(description="Refunds made on these days")
        missing_fee_count: int = SchemaField(
            description=(
                "Payments Square has not reported a fee for yet. Above 0, fees will "
                "still rise and net will fall; run it again later"
            )
        )
        currency: str = SchemaField(description="The location's currency")
        time_zone: str = SchemaField(description="The time zone the days are in")
        location_name: str = SchemaField(description="The location added up")

    def __init__(self):
        super().__init__(
            id="1231edb9-dc97-4a30-8e18-9b0e7ff5962a",
            description=(
                "Add up a Square location's sales for a day or a range of days: "
                "gross, tips, refunds, fees, net and number of payments, in the "
                "location's own time zone and currency."
            ),
            categories={BlockCategory.DATA},
            input_schema=SquareSalesSummaryBlock.Input,
            output_schema=SquareSalesSummaryBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "start_date": "2026-11-02",
            },
            test_output=list(TEST_SUMMARY.model_dump().items()),
            test_mock={
                "summarize": lambda credentials, start, end, location: TEST_SUMMARY
            },
            effect=BlockEffect.READ,
            display_name="Square Sales Summary",
        )

    @staticmethod
    async def summarize(
        credentials: SquareCredentials, start: date, end: date, location: str
    ) -> SalesSummary:
        api = SquareAPI(credentials)
        place = await find_location(api, location)
        params = {
            "location_id": place.id,
            "sort_order": "ASC",
            **payment_range(start, end, place.zone),
        }
        # One end for both lists, or a sale made and refunded between reading
        # them would count as a refund alone.
        first, last = day_start(start, place.zone), counted_until(end, place.zone)
        params["end_time"] = rfc3339(last)

        def in_range(moment: datetime) -> bool:
            return first <= moment < last

        payments = [
            payment
            async for payment in _every(list_payments, api, params)
            if payment.status == "COMPLETED" and in_range(payment.created_at)
        ]
        refunds = [
            refund
            async for refund in _every(list_refunds, api, params)
            if refund.status in _COUNTED_REFUNDS and in_range(refund.created_at)
        ]
        return _add_up(payments, refunds, place)

    async def run(
        self, input_data: Input, *, credentials: SquareCredentials, **kwargs
    ) -> BlockOutput:
        summary = await self.summarize(
            credentials,
            input_data.start_date,
            input_data.end_date or input_data.start_date,
            input_data.location,
        )
        for name, value in summary.model_dump().items():
            yield name, value


async def _every(
    fetch: Callable[[SquareAPI, dict[str, str], str, int], Awaitable[Page[Record]]],
    api: SquareAPI,
    params: dict[str, str],
) -> AsyncIterator[Record]:
    """Every record, or an error past the cap: a partial total would be wrong."""
    cursor = ""
    for _ in range(MAX_SUMMARY_PAGES):
        page = await fetch(api, params, cursor, MAX_PAGE_SIZE)
        for record in page.records:
            yield record
        cursor = page.cursor
        if not cursor:
            return
    raise ValueError(
        "These days hold more payments or refunds than one summary can add up, so "
        "there is no total. Use fewer days at a time."
    )


def _add_up(
    payments: list[PaymentRecord], refunds: list[RefundRecord], place: SquareLocation
) -> SalesSummary:
    gross = sum(_in_currency(p.amount_money, place) for p in payments)
    tips = sum(_in_currency(p.tip_money, place) for p in payments)
    refunded = sum(_in_currency(r.amount_money, place) for r in refunds)
    fees = sum(p.fee_units for p in payments) + sum(r.fee_units for r in refunds)
    return SalesSummary(
        gross=show(gross, place.currency),
        tips=show(tips, place.currency),
        refunds=show(refunded, place.currency),
        fees=show(fees, place.currency),
        net=show(gross + tips - refunded - fees, place.currency),
        payment_count=len(payments),
        refund_count=len(refunds),
        missing_fee_count=sum(p.fee_is_missing for p in payments),
        currency=place.currency,
        time_zone=place.timezone,
        location_name=place.name,
    )


def _in_currency(money: Money | None, place: SquareLocation) -> int:
    if money and money.amount and money.currency != place.currency:
        raise ValueError(
            f"{place.name} has payments in {money.currency} as well as "
            f"{place.currency}, which can't be added together."
        )
    return units(money)
