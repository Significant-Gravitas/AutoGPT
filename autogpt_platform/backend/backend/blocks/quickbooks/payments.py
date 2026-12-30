from datetime import date

from backend.blocks.quickbooks._api import (
    QuickBooksClient,
    QuickBooksLinkedTxn,
    QuickBooksPayment,
    QuickBooksPaymentLine,
)
from backend.blocks.quickbooks._config import (
    QUICKBOOKS_OAUTH_IS_CONFIGURED,
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    QuickBooksCredentials,
    QuickBooksCredentialsInput,
    quickbooks,
)
from backend.blocks.quickbooks._query import date_range, equals
from backend.sdk import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
    SchemaField,
)

MAX_PAYMENTS = 1000

_TEST_PAYMENT = QuickBooksPayment(
    id="178",
    txn_date="2026-11-20",
    total=362.07,
    currency="USD",
    customer_id="24",
    customer_name="Sonnenschein Family Store",
    reference="4021",
    applied=[
        QuickBooksPaymentLine(
            amount=362.07,
            linked=[QuickBooksLinkedTxn(txn_id="130", txn_type="Invoice")],
        )
    ],
)


class QuickBooksFindPaymentsBlock(Block):
    """Find payments received from customers, newest first."""

    class Input(BlockSchemaInput):
        credentials: QuickBooksCredentialsInput = quickbooks.credentials_field(
            description="Your QuickBooks company"
        )
        customer_id: str = SchemaField(
            description="Only this customer's payments (from Find QuickBooks Customers)",
            default="",
        )
        received_from: date | None = SchemaField(
            description="Only payments received on or after this date", default=None
        )
        received_to: date | None = SchemaField(
            description="Only payments received on or before this date", default=None
        )
        limit: int = SchemaField(
            description="Most payments to return, newest first",
            default=100,
            ge=1,
            le=MAX_PAYMENTS,
        )

    class Output(BlockSchemaOutput):
        payments: list[QuickBooksPayment] = SchemaField(
            description="Matching payments, newest first, each with the invoices it paid",
            default_factory=list,
        )
        total_received: float = SchemaField(
            description="What the returned payments came to, in the company's "
            "home currency"
        )

    def __init__(self):
        super().__init__(
            id="bf3aa53f-eb1e-47ee-b383-374459501b2e",
            description=(
                "Find payments QuickBooks Online received from customers, by "
                "customer or date, with the invoices each one paid."
            ),
            categories={BlockCategory.DATA},
            input_schema=QuickBooksFindPaymentsBlock.Input,
            output_schema=QuickBooksFindPaymentsBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "received_from": "2026-11-01",
            },
            test_output=[
                ("payments", [_TEST_PAYMENT]),
                ("total_received", _TEST_PAYMENT.total),
            ],
            test_mock={
                "find_payments": lambda credentials, where, limit: [_TEST_PAYMENT]
            },
            effect=BlockEffect.READ,
            display_name="Find QuickBooks Payments",
            disabled=not QUICKBOOKS_OAUTH_IS_CONFIGURED,
        )

    @staticmethod
    async def find_payments(
        credentials: QuickBooksCredentials, where: list[str], limit: int
    ) -> list[QuickBooksPayment]:
        return await QuickBooksClient(credentials).query(
            QuickBooksPayment, "Payment", where, "TxnDate DESC", limit
        )

    async def run(
        self, input_data: Input, *, credentials: QuickBooksCredentials, **kwargs
    ) -> BlockOutput:
        where = [
            *equals("CustomerRef", input_data.customer_id),
            *date_range("TxnDate", input_data.received_from, input_data.received_to),
        ]
        payments = await self.find_payments(credentials, where, input_data.limit)
        yield "payments", payments
        yield "total_received", round(
            sum(p.total * p.exchange_rate for p in payments), 2
        )
