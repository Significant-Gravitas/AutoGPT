"""Find payments a Square location took."""

from datetime import date
from typing import Literal

from backend.sdk import Block, BlockCategory, BlockEffect, BlockOutput, SchemaField

from ._api import SquareAPI
from ._config import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT, SquareCredentials
from ._dates import payment_range
from ._locations import find_location, location_field
from ._paging import Page, PageInput, PageOutput, paging_outputs, scan
from ._payments import PaymentRecord, SquarePayment, list_payments

PaymentStatus = Literal["any", "completed", "approved", "pending", "canceled", "failed"]

TEST_PAYMENT = SquarePayment(
    id="bP9mAsEMYPUGjjGNaNO5ZDVyLhSZY",
    status="COMPLETED",
    created_at="2026-11-02T14:34:33-06:00",
    currency="USD",
    amount="50.00",
    tip="10.00",
    total="60.00",
    fees="1.86",
    refunded="0.00",
    paid_with="CARD",
    card_brand="VISA",
    card_last_4="1111",
)


class SquareFindPaymentsBlock(Block):
    """Find payments by date, status or customer."""

    class Input(PageInput):
        start_date: date | None = SchemaField(
            default=None,
            description=(
                "First day to include, in the location's time zone. Left out, it "
                "looks back one year"
            ),
        )
        end_date: date | None = SchemaField(
            default=None,
            description="Last day to include. Left out, it looks up to now",
        )
        status: PaymentStatus = SchemaField(
            default="any",
            description=(
                "completed: the money was taken, even if refunded since; approved: "
                "held on the card but not taken yet"
            ),
        )
        customer_id: str = SchemaField(
            default="",
            description="Only this customer's payments, from Find Square Customers",
        )
        location: str = location_field()

    class Output(PageOutput):
        payments: list[SquarePayment] = SchemaField(
            description="Payments, newest first, with tip, fees and refunds"
        )

    def __init__(self):
        super().__init__(
            id="38a1794b-54db-429b-82d3-1f26da15df33",
            description=(
                "Find payments a Square location took, by date, status or "
                "customer, with the tip, fees and refunds of each."
            ),
            categories={BlockCategory.DATA},
            input_schema=SquareFindPaymentsBlock.Input,
            output_schema=SquareFindPaymentsBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "start_date": "2026-11-02",
                "end_date": "2026-11-02",
            },
            test_output=[("payments", [TEST_PAYMENT]), ("has_more", False)],
            test_mock={
                "find_payments": lambda credentials, data: Page(records=[TEST_PAYMENT])
            },
            effect=BlockEffect.READ,
            display_name="Find Square Payments",
        )

    @staticmethod
    async def find_payments(
        credentials: SquareCredentials, data: Input
    ) -> Page[SquarePayment]:
        api = SquareAPI(credentials)
        location = await find_location(api, data.location)
        params = {
            "location_id": location.id,
            **payment_range(data.start_date, data.end_date, location.zone),
        }
        # Square can't filter payments by status or customer.
        status = "" if data.status == "any" else data.status.upper()
        customer_id = data.customer_id.strip()

        async def fetch(cursor: str, limit: int) -> Page[PaymentRecord]:
            return await list_payments(api, params, cursor, limit)

        def matches(payment: PaymentRecord) -> bool:
            return (not status or payment.status == status) and (
                not customer_id or payment.customer_id == customer_id
            )

        found = await scan(
            fetch,
            data.page_size,
            data.cursor,
            matches if status or customer_id else None,
        )
        return Page(
            records=[
                SquarePayment.from_record(record, location.zone)
                for record in found.records
            ],
            cursor=found.cursor,
        )

    async def run(
        self, input_data: Input, *, credentials: SquareCredentials, **kwargs
    ) -> BlockOutput:
        found = await self.find_payments(credentials, input_data)
        yield "payments", found.records
        async for output in paging_outputs(found):
            yield output
