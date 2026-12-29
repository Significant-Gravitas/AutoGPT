"""Add up a Clover business's sales over some days."""

from collections.abc import Iterator
from datetime import date
from functools import partial

from pydantic import BaseModel

from backend.blocks._person import PersonUse
from backend.sdk import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
    SchemaField,
)

from ._api import CloverAPI, unwrap
from ._business import Settings, get_settings
from ._config import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    CloverCredentials,
    CloverCredentialsInput,
    clover_credentials_field,
)
from ._dates import Period, days
from ._money import show
from ._orders import (
    NESTED_LIMIT,
    CreditRecord,
    PaymentRecord,
    RefundRecord,
    list_orders,
    list_payments,
    list_refunds,
)
from ._paging import every

MAX_SUMMARY_DAYS = 366
# The most Clover returns at once.
_BATCH_SIZE = 1000
# For the whole summary, all lists and days together. They are read one by one.
MAX_SUMMARY_PAGES = 300
_TOO_MANY = (
    "These days hold more orders or payments than one summary can add up, so "
    "there is no total. Use fewer days at a time."
)


class SalesSummary(BaseModel):
    gross: str
    tax: str
    tips: str
    refunds: str
    manual_refunds: str
    net: str
    payment_count: int
    refund_count: int
    unfinished_count: int
    currency: str
    time_zone: str


TEST_SUMMARY = SalesSummary(
    gross="1250.00",
    tax="92.60",
    tips="180.00",
    refunds="40.00",
    manual_refunds="10.00",
    net="1380.00",
    payment_count=84,
    refund_count=3,
    unfinished_count=0,
    currency="USD",
    time_zone="America/Chicago",
)


class CloverSalesSummaryBlock(Block):
    """What a business took over some days, less what it gave back."""

    person_use = PersonUse.CANT_TELL

    class Input(BlockSchemaInput):
        credentials: CloverCredentialsInput = clover_credentials_field()
        start_date: date = SchemaField(
            description="First day to include, in the business's time zone"
        )
        end_date: date | None = SchemaField(
            default=None,
            description=(
                "Last day to include, at most a year in all. Left out, it covers "
                "the first day only"
            ),
        )

    class Output(BlockSchemaOutput):
        gross: str = SchemaField(
            description="Payments taken, before tips, with tax and service "
            "charges in them and discounts already off"
        )
        tax: str = SchemaField(description="The part of gross that is tax")
        tips: str = SchemaField(description="Tips on those payments")
        refunds: str = SchemaField(
            description="Refunds made on these days, including of earlier "
            "payments, with their tax and tips. Pending ones count too"
        )
        manual_refunds: str = SchemaField(
            description="Money given back on these days without refunding a payment, "
            "on orders made on these days"
        )
        net: str = SchemaField(
            description="Gross plus tips, less both kinds of refund, which Clover's "
            "reports call Amount Collected; their Net Sales leaves tips out. "
            "Clover's processing fees are not taken off"
        )
        payment_count: int = SchemaField(description="Payments taken")
        refund_count: int = SchemaField(description="Refunds of both kinds")
        unfinished_count: int = SchemaField(
            description=(
                "Payments left out because they are held, pending or being "
                "cancelled. Above 0, the totals may still change"
            )
        )
        currency: str = SchemaField(description="The business's currency")
        time_zone: str = SchemaField(description="The time zone the days are in")

    def __init__(self):
        super().__init__(
            id="75cada4f-9e96-4a9b-88b1-79a8c561859a",
            description=(
                "Add up a Clover business's sales for a day or a range of days: "
                "payments taken, tax, tips, refunds and net, in its own time zone "
                "and currency. Unpaid orders and cancelled payments don't count. A "
                "payment counts on the day Clover's servers got it, so one taken "
                "offline can count on a later day."
            ),
            categories={BlockCategory.DATA},
            input_schema=CloverSalesSummaryBlock.Input,
            output_schema=CloverSalesSummaryBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "start_date": "2026-11-02",
            },
            test_output=list(TEST_SUMMARY.model_dump().items()),
            test_mock={"summarize": lambda credentials, first, last: TEST_SUMMARY},
            effect=BlockEffect.READ,
            display_name="Clover Sales Summary",
        )

    @staticmethod
    async def summarize(
        credentials: CloverCredentials, first: date, last: date | None
    ) -> SalesSummary:
        api = CloverAPI(credentials)
        settings = await get_settings(api)
        # One end for every list, or a sale made and refunded between reading
        # two of them would count as a refund alone.
        period = days(first, last, settings.zone, MAX_SUMMARY_DAYS)
        payments: list[PaymentRecord] = []
        refunds: list[RefundRecord] = []
        credits: list[CreditRecord] = []
        # One iterator, so that all the lists share the limit.
        pages = iter(range(MAX_SUMMARY_PAGES))
        for part in period.requests():
            payments += await every(
                partial(list_payments, api, part),
                _BATCH_SIZE,
                pages,
                _TOO_MANY,
            )
            refunds += await every(
                partial(list_refunds, api, part),
                _BATCH_SIZE,
                pages,
                _TOO_MANY,
            )
            credits += await _manual_refunds(api, part, pages)
        return _add_up(
            [payment for payment in payments if period.holds(payment.created_time)],
            [r for r in refunds if r.stands and period.holds(r.created_time)],
            [c for c in credits if c.stands and period.holds(c.created_time)],
            settings,
        )

    async def run(
        self, input_data: Input, *, credentials: CloverCredentials, **kwargs
    ) -> BlockOutput:
        summary = await self.summarize(
            credentials, input_data.start_date, input_data.end_date
        )
        for name, value in summary.model_dump().items():
            yield name, value


async def _manual_refunds(
    api: CloverAPI, period: Period, pages: Iterator[int]
) -> list[CreditRecord]:
    """Clover lists these only with the orders they were made on."""
    orders = await every(
        partial(list_orders, api, period, "credits"),
        _BATCH_SIZE,
        pages,
        _TOO_MANY,
    )
    credits = [unwrap(order.credits) for order in orders]
    if any(len(listed) >= NESTED_LIMIT for listed in credits):
        raise ValueError(
            "An order on these days has more manual refunds than Clover lists, so "
            "there is no total. Leave that day out."
        )
    return [credit for listed in credits for credit in listed]


def _add_up(
    payments: list[PaymentRecord],
    refunds: list[RefundRecord],
    credits: list[CreditRecord],
    settings: Settings,
) -> SalesSummary:
    taken = [payment for payment in payments if payment.taken]
    gross = sum(payment.amount or 0 for payment in taken)
    tips = sum(payment.tip_amount or 0 for payment in taken)
    refunded = sum(refund.amount or 0 for refund in refunds)
    credited = sum(credit.amount or 0 for credit in credits)
    currency = settings.currency
    return SalesSummary(
        gross=show(gross, currency),
        tax=show(sum(payment.tax_amount or 0 for payment in taken), currency),
        tips=show(tips, currency),
        refunds=show(refunded, currency),
        manual_refunds=show(credited, currency),
        net=show(gross + tips - refunded - credited, currency),
        payment_count=len(taken),
        refund_count=len(refunds) + len(credits),
        unfinished_count=sum(not (p.taken or p.called_off) for p in payments),
        currency=currency,
        time_zone=settings.zone.key,
    )
