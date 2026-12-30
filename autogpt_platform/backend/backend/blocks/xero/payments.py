from datetime import date
from typing import Literal

from backend.blocks.xero._api import XeroClient, XeroPayment, xero_id
from backend.blocks.xero._config import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    XERO_OAUTH_IS_CONFIGURED,
    XeroCredentials,
    XeroCredentialsInput,
    xero,
)
from backend.blocks.xero._filters import date_range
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

PaymentDirection = Literal["received", "paid"]
_PAYMENT_TYPES: dict[PaymentDirection, str] = {
    "received": "ACCRECPAYMENT",
    "paid": "ACCPAYPAYMENT",
}

_TEST_PAYMENT = XeroPayment(
    id="b26fd49a-cbae-470a-a8f8-bcbc119e0379",
    date="2026-11-20",
    amount=2025.0,
    currency="USD",
    reference="Check 4021",
    payment_type="ACCRECPAYMENT",
    status="AUTHORISED",
    invoice_id="243216c5-369e-4056-ac67-05388f86dc81",
    invoice_number="INV-0042",
    contact_id="025867f1-d741-4d6b-b1af-9ac774b59ba7",
    contact_name="City Agency",
    account_code="090",
)


class XeroFindPaymentsBlock(Block):
    """Find payments received from customers or paid to suppliers, newest first."""

    class Input(BlockSchemaInput):
        credentials: XeroCredentialsInput = xero.credentials_field(
            description="Your Xero organisation"
        )
        direction: PaymentDirection = SchemaField(
            description="received: from customers against invoices; paid: to "
            "suppliers against bills",
            default="received",
        )
        contact_id: str = SchemaField(
            description="Only this contact's payments (from Find Xero Contacts)",
            default="",
        )
        paid_from: date | None = SchemaField(
            description="Only payments made on or after this date", default=None
        )
        paid_to: date | None = SchemaField(
            description="Only payments made on or before this date", default=None
        )
        limit: int = SchemaField(
            description="Most payments to return, newest first",
            default=100,
            ge=1,
            le=MAX_PAYMENTS,
        )

    class Output(BlockSchemaOutput):
        payments: list[XeroPayment] = SchemaField(
            description="Matching payments, newest first, each with the invoice or "
            "bill it paid",
            default_factory=list,
        )
        total: float = SchemaField(
            description="What the returned payments came to, in the "
            "organisation's base currency"
        )
        has_more: bool = SchemaField(
            description="True when the list is full, so there may be more payments "
            "and total covers only these; raise limit or narrow the dates"
        )

    def __init__(self):
        super().__init__(
            id="cfbfc69b-320f-4129-bd28-2c685a73f611",
            description=(
                "Find payments a Xero organisation received from customers against "
                "invoices or paid to suppliers against bills, by contact or date, "
                "with the invoice or bill each one paid. Refunds, prepayments and "
                "overpayments are not included."
            ),
            categories={BlockCategory.DATA},
            input_schema=XeroFindPaymentsBlock.Input,
            output_schema=XeroFindPaymentsBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "paid_from": "2026-11-01",
            },
            test_output=[
                ("payments", [_TEST_PAYMENT]),
                ("total", _TEST_PAYMENT.amount),
                ("has_more", False),
            ],
            test_mock={
                "find_payments": lambda credentials, params: [_TEST_PAYMENT],
                "base_currency": lambda credentials: "USD",
            },
            effect=BlockEffect.READ,
            display_name="Find Xero Payments",
            disabled=not XERO_OAUTH_IS_CONFIGURED,
        )

    @staticmethod
    async def find_payments(
        credentials: XeroCredentials, params: dict[str, str]
    ) -> list[XeroPayment]:
        return await XeroClient(credentials).list(XeroPayment, "Payments", params)

    @staticmethod
    async def base_currency(credentials: XeroCredentials) -> str:
        return await XeroClient(credentials).base_currency()

    async def run(
        self, input_data: Input, *, credentials: XeroCredentials, **kwargs
    ) -> BlockOutput:
        payments = await self.find_payments(credentials, payment_params(input_data))
        yield "payments", payments
        # Payments all at a rate of 1 are in the base currency already, which
        # saves asking Xero which currency that is.
        if any(p.currency_rate != 1 for p in payments):
            base = await self.base_currency(credentials)
            total = sum(p.in_base_currency(base) for p in payments)
        else:
            total = sum(p.amount for p in payments)
        yield "total", round(total, 2)
        yield "has_more", len(payments) >= input_data.limit


def payment_params(data: XeroFindPaymentsBlock.Input) -> dict[str, str]:
    # A deleted payment was reversed, so only standing ones count.
    where = [
        f'PaymentType=="{_PAYMENT_TYPES[data.direction]}"',
        'Status=="AUTHORISED"',
        *date_range("Date", data.paid_from, data.paid_to),
    ]
    if data.contact_id.strip():
        contact = xero_id(data.contact_id, "A Xero contact id")
        where.append(f'Invoice.Contact.ContactID==guid("{contact}")')
    return {
        "where": " AND ".join(where),
        "order": "Date DESC",
        "page": "1",
        "pageSize": str(data.limit),
    }
