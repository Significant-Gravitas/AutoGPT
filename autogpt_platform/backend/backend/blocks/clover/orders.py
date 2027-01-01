"""Find a Clover business's orders."""

import re
from datetime import date
from typing import Literal

from pydantic import BaseModel, field_validator

from backend.blocks._person import PersonUse
from backend.sdk import Block, BlockCategory, BlockEffect, BlockOutput, SchemaField

from ._api import CloverAPI
from ._business import get_settings
from ._config import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT, CloverCredentials
from ._dates import MAX_DAYS_PER_REQUEST, Period, days
from ._orders import (
    CloverOrder,
    CloverOrderLine,
    CloverOrderPayment,
    OrderRecord,
    list_orders,
)
from ._paging import MAX_PAGE_SIZE, PageInput, PageOutput, paging_outputs, scan

PaymentStatus = Literal[
    "any",
    "open",
    "paid",
    "partially_paid",
    "refunded",
    "partially_refunded",
    "credited",
]
_CURSOR = re.compile(r"([0-9]{1,15})-([0-9]{1,9})")

TEST_ORDER = CloverOrder(
    id="8WAD6KV8D90KR",
    title="1042",
    created_at="2026-11-02T12:14:33-06:00",
    state="locked",
    payment_status="PAID",
    currency="USD",
    total="9.18",
    paid="9.18",
    tips="1.50",
    refunded="0.00",
    lines=[
        CloverOrderLine(
            name="Flat white", item_id="Z0EPYQ2R5TQ5Y", price="4.25", quantity=1
        ),
        CloverOrderLine(
            name="Almond croissant", item_id="AK5ESN5YR8YWY", price="4.25", quantity=1
        ),
    ],
    payments=[
        CloverOrderPayment(
            id="VKQ3YB2D9W7HG",
            status="SUCCESS",
            created_at="2026-11-02T12:15:02-06:00",
            amount="9.18",
            tax="0.68",
            tip="1.50",
        )
    ],
)


class FoundOrders(BaseModel):
    orders: list[CloverOrder]
    next_cursor: str | None = None


class CloverFindOrdersBlock(Block):
    """List the orders of some days, with what was sold and paid."""

    person_use = PersonUse.CANT_TELL

    class Input(PageInput):
        start_date: date = SchemaField(
            description="First day to include, in the business's time zone"
        )
        end_date: date | None = SchemaField(
            default=None,
            description=(
                "Last day to include, at most "
                f"{MAX_DAYS_PER_REQUEST} days in all. Left out, it covers the "
                "first day only"
            ),
        )
        payment_status: PaymentStatus = SchemaField(
            default="any",
            description=(
                "open: nothing paid yet; credited: money was given back without "
                "refunding a payment"
            ),
        )

        @field_validator("cursor")
        @classmethod
        def _is_ours(cls, value: str) -> str:
            if value.strip() and not _CURSOR.fullmatch(value.strip()):
                raise ValueError(
                    "Use next_cursor from the last run, or leave it empty."
                )
            return value.strip()

    class Output(PageOutput):
        orders: list[CloverOrder] = SchemaField(
            description="Orders, newest first, with their lines, payments and totals"
        )

    def __init__(self):
        super().__init__(
            id="dd6982a6-e837-4043-b33d-6e31f7b9c811",
            description=(
                "Find a Clover business's orders for a day or a range of days, "
                "with line items, payments, tips, refunds and totals. An order is "
                "on the day Clover's servers got it, so one made while a register "
                "was offline can show up on a later day."
            ),
            categories={BlockCategory.DATA},
            input_schema=CloverFindOrdersBlock.Input,
            output_schema=CloverFindOrdersBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "start_date": "2026-11-02",
            },
            test_output=[("orders", [TEST_ORDER]), ("has_more", False)],
            test_mock={
                "find_orders": lambda credentials, data: FoundOrders(
                    orders=[TEST_ORDER]
                )
            },
            effect=BlockEffect.READ,
            display_name="Find Clover Orders",
        )

    @staticmethod
    async def find_orders(credentials: CloverCredentials, data: Input) -> FoundOrders:
        api = CloverAPI(credentials)
        settings = await get_settings(api)
        period = days(
            data.start_date, data.end_date, settings.zone, MAX_DAYS_PER_REQUEST
        )
        offset = 0
        if cursor := _CURSOR.fullmatch(data.cursor):
            # Orders made since the first page would push the rest along.
            end, offset = map(int, cursor.groups())
            period = Period(start=period.start, end=min(end, period.end))
        # Clover can't filter orders by payment status.
        wanted = "" if data.payment_status == "any" else data.payment_status.upper()

        async def fetch(offset: int, limit: int) -> list[OrderRecord]:
            return await list_orders(
                api, period, "lineItems,payments,refunds", offset, limit
            )

        found = await scan(
            fetch,
            data.page_size,
            offset,
            (lambda order: order.payment_state == wanted) if wanted else None,
            MAX_PAGE_SIZE,
        )
        return FoundOrders(
            orders=[
                CloverOrder.from_record(order, settings.zone, settings.currency)
                for order in found.records
            ],
            next_cursor=(
                None
                if found.next_offset is None
                else f"{period.end}-{found.next_offset}"
            ),
        )

    async def run(
        self, input_data: Input, *, credentials: CloverCredentials, **kwargs
    ) -> BlockOutput:
        found = await self.find_orders(credentials, input_data)
        yield "orders", found.orders
        async for output in paging_outputs(found.next_cursor):
            yield output
