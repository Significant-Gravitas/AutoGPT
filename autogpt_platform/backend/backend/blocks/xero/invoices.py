import asyncio
import logging
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from aiohttp import ClientError
from pydantic import BaseModel, Field, model_validator

from backend.blocks.xero._api import (
    XeroClient,
    XeroContact,
    XeroInvoice,
    XeroLine,
    xero_id,
)
from backend.blocks.xero._config import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    XERO_OAUTH_IS_CONFIGURED,
    XeroCredentials,
    XeroCredentialsInput,
    xero,
)
from backend.blocks.xero._filters import (
    PAYMENT_STATUS_HELP,
    PaymentStatus,
    billable_params,
)
from backend.sdk import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
    SchemaField,
)
from backend.util.request import HTTPServerError

logger = logging.getLogger(__name__)

# How long a sent invoice may take to be read back. Short, because a run that
# reaches its own deadline loses the output saying the email went out.
READ_BACK_SECONDS = 15

MAX_INVOICES = 1000
SALES_INVOICE = "ACCREC"

_TEST_INVOICE = XeroInvoice(
    id="243216c5-369e-4056-ac67-05388f86dc81",
    number="INV-0042",
    status="AUTHORISED",
    date="2026-11-02",
    due_date="2026-12-02",
    contact_id="025867f1-d741-4d6b-b1af-9ac774b59ba7",
    contact_name="City Agency",
    subtotal=1800.0,
    total_tax=225.0,
    total=2025.0,
    amount_due=2025.0,
    currency="USD",
    type=SALES_INVOICE,
    lines=[
        XeroLine(
            description="Onsite project management",
            quantity=1,
            unit_price=1800.0,
            amount=1800.0,
            tax_amount=225.0,
            item_code="PM",
            account_code="200",
            tax_type="OUTPUT",
        )
    ],
)
_TEST_SENT_INVOICE = _TEST_INVOICE.model_copy(update={"sent_to_contact": True})


class XeroFindInvoicesBlock(Block):
    """Find an organisation's sales invoices by what is still owed, customer,
    number or due date."""

    class Input(BlockSchemaInput):
        credentials: XeroCredentialsInput = xero.credentials_field(
            description="Your Xero organisation"
        )
        status: PaymentStatus = SchemaField(
            description=PAYMENT_STATUS_HELP, default="unpaid"
        )
        contact_id: str = SchemaField(
            description="Only this customer's invoices (from Find Xero Contacts)",
            default="",
        )
        invoice_number: str = SchemaField(
            description="Only the invoice with this number, e.g. 'INV-0042', "
            "whatever its status",
            default="",
            advanced=True,
        )
        due_from: date | None = SchemaField(
            description="Only invoices due on or after this date",
            default=None,
            advanced=True,
        )
        due_to: date | None = SchemaField(
            description="Only invoices due on or before this date",
            default=None,
            advanced=True,
        )
        limit: int = SchemaField(
            description="Most invoices to return, soonest due first",
            default=100,
            ge=1,
            le=MAX_INVOICES,
        )

    class Output(BlockSchemaOutput):
        invoices: list[XeroInvoice] = SchemaField(
            description="Matching sales invoices with their lines, soonest due first",
            default_factory=list,
        )
        total_due: float = SchemaField(
            description="What the returned invoices still have owing, in the "
            "organisation's base currency"
        )
        has_more: bool = SchemaField(
            description="True when the list is full, so there may be more invoices "
            "and total_due covers only these; raise limit or narrow the dates"
        )

    def __init__(self):
        super().__init__(
            id="4065efe5-5e17-4e08-8b9c-f500805d6216",
            description=(
                "Find Xero sales invoices that are unpaid, overdue, paid or still "
                "drafts, for one customer, by number or by due date."
            ),
            categories={BlockCategory.DATA},
            input_schema=XeroFindInvoicesBlock.Input,
            output_schema=XeroFindInvoicesBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "contact_id": _TEST_INVOICE.contact_id,
            },
            test_output=[
                ("invoices", [_TEST_INVOICE]),
                ("total_due", _TEST_INVOICE.amount_due),
                ("has_more", False),
            ],
            test_mock={"find_invoices": lambda credentials, params: [_TEST_INVOICE]},
            effect=BlockEffect.READ,
            display_name="Find Xero Invoices",
            disabled=not XERO_OAUTH_IS_CONFIGURED,
        )

    @staticmethod
    async def find_invoices(
        credentials: XeroCredentials, params: dict[str, str]
    ) -> list[XeroInvoice]:
        return await XeroClient(credentials).list(XeroInvoice, "Invoices", params)

    @staticmethod
    async def organisation_date(credentials: XeroCredentials) -> date:
        return await XeroClient(credentials).today()

    async def run(
        self, input_data: Input, *, credentials: XeroCredentials, **kwargs
    ) -> BlockOutput:
        today = (
            await self.organisation_date(credentials)
            if input_data.status == "overdue" and not input_data.invoice_number.strip()
            else None
        )
        invoices = await self.find_invoices(
            credentials, invoice_params(input_data, today)
        )
        yield "invoices", invoices
        yield "total_due", round(sum(i.due_in_base_currency() for i in invoices), 2)
        yield "has_more", len(invoices) >= input_data.limit


def invoice_params(
    data: XeroFindInvoicesBlock.Input, today: date | None
) -> dict[str, str]:
    return billable_params(
        SALES_INVOICE,
        data.status,
        data.contact_id,
        data.invoice_number,
        data.due_from,
        data.due_to,
        data.limit,
        today,
    )


class XeroGetInvoiceBlock(Block):
    """One sales invoice with its lines."""

    class Input(BlockSchemaInput):
        credentials: XeroCredentialsInput = xero.credentials_field(
            description="Your Xero organisation"
        )
        invoice_id: str = SchemaField(
            description="The invoice's id (from Find Xero Invoices), not its number"
        )

    class Output(BlockSchemaOutput):
        invoice: XeroInvoice = SchemaField(description="The invoice")

    def __init__(self):
        super().__init__(
            id="23cb6185-0f04-4012-b4dc-2e9fc0f0a2c9",
            description=(
                "Get one Xero sales invoice, with its lines, tax and what is "
                "still owed."
            ),
            categories={BlockCategory.DATA},
            input_schema=XeroGetInvoiceBlock.Input,
            output_schema=XeroGetInvoiceBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "invoice_id": _TEST_INVOICE.id,
            },
            test_output=[("invoice", _TEST_INVOICE)],
            test_mock={"get_invoice": lambda credentials, invoice_id: _TEST_INVOICE},
            effect=BlockEffect.READ,
            display_name="Get Xero Invoice",
            disabled=not XERO_OAUTH_IS_CONFIGURED,
        )

    @staticmethod
    async def get_invoice(credentials: XeroCredentials, invoice_id: str) -> XeroInvoice:
        invoice = await XeroClient(credentials).get_one(
            XeroInvoice, "Invoices", invoice_id
        )
        if invoice.type != SALES_INVOICE:
            raise ValueError(
                "That id is a bill, not a sales invoice; Get Xero Bill reads it."
            )
        return invoice

    async def run(
        self, input_data: Input, *, credentials: XeroCredentials, **kwargs
    ) -> BlockOutput:
        yield "invoice", await self.get_invoice(credentials, input_data.invoice_id)


class XeroInvoiceLineInput(BaseModel):
    description: str = Field(
        default="",
        description="What the line is for; may be empty when an item code is given",
    )
    item_code: str = Field(
        default="",
        description="Item code from Find Xero Products and Services, whose "
        "price, account and description fill what the line leaves out",
    )
    quantity: float = Field(default=1, gt=0, description="How many units")
    unit_price: float | None = Field(
        default=None,
        ge=0,
        description="Price per unit in the customer's currency, e.g. 275.00; "
        "empty uses the item's sale price",
    )
    account_code: str = Field(
        default="",
        description="Revenue account code from Find Xero Accounts, e.g. '200'; "
        "empty uses the item's sales account",
    )
    tax_type: str = Field(
        default="",
        description="Tax rate's type from Find Xero Tax Rates, e.g. 'OUTPUT2'; "
        "empty uses the account's default rate",
    )

    @model_validator(mode="after")
    def _says_what_it_is(self) -> "XeroInvoiceLineInput":
        if not (self.description.strip() or self.item_code.strip()):
            raise ValueError("An invoice line needs a description or an item code.")
        return self


class XeroCreateInvoiceBlock(Block):
    """Create a sales invoice in Xero; it is not emailed until it is sent."""

    class Input(BlockSchemaInput):
        credentials: XeroCredentialsInput = xero.credentials_field(
            description="Your Xero organisation"
        )
        contact_id: str = SchemaField(
            description="Who is billed (from Find Xero Contacts)"
        )
        lines: list[XeroInvoiceLineInput] = SchemaField(
            description="What is billed: a description or item, quantity and "
            "price per line"
        )
        approve: bool = SchemaField(
            description=(
                "Approve the invoice, so it is in the books and can be emailed. "
                "Off leaves a draft someone can review and approve in Xero."
            ),
            default=False,
        )
        due_date: date | None = SchemaField(
            description="When payment is due, needed to approve the invoice; Xero "
            "does not fill it in from payment terms",
            default=None,
        )
        invoice_date: date | None = SchemaField(
            description="The date on the invoice; empty is today in the "
            "organisation's time zone",
            default=None,
            advanced=True,
        )
        invoice_number: str = SchemaField(
            description="Invoice number; empty lets Xero number it",
            default="",
            advanced=True,
        )
        reference: str = SchemaField(
            description="Reference shown on the invoice, e.g. a purchase order number",
            default="",
            advanced=True,
        )
        prices_include_tax: bool = SchemaField(
            description="Whether the line prices already include tax",
            default=False,
            advanced=True,
        )

    class Output(BlockSchemaOutput):
        invoice_id: str = SchemaField(
            description="The new invoice's id, for Send Xero Invoice"
        )
        invoice_number: str = SchemaField(description="The invoice's number")
        total: float = SchemaField(
            description="The invoice total, tax included, in the invoice's currency"
        )
        invoice: XeroInvoice = SchemaField(description="The created invoice")

    def __init__(self):
        super().__init__(
            id="f9c4331b-9659-457b-a3d0-75efc84ff6eb",
            description=(
                "Create a Xero sales invoice for a customer, in the customer's "
                "currency, as a draft or approved. It is recorded but not emailed."
            ),
            categories={BlockCategory.DATA},
            input_schema=XeroCreateInvoiceBlock.Input,
            output_schema=XeroCreateInvoiceBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "contact_id": _TEST_INVOICE.contact_id,
                "approve": True,
                "due_date": "2026-12-02",
                "lines": [
                    {
                        "description": "Onsite project management",
                        "item_code": "PM",
                        "unit_price": 1800,
                    }
                ],
            },
            test_output=[
                ("invoice_id", _TEST_INVOICE.id),
                ("invoice_number", _TEST_INVOICE.number),
                ("total", _TEST_INVOICE.total),
                ("invoice", _TEST_INVOICE),
            ],
            test_mock={"create": lambda credentials, invoice: _TEST_INVOICE},
            effect=BlockEffect.EXTERNAL_JUDGED,
            display_name="Create Xero Invoice",
            disabled=not XERO_OAUTH_IS_CONFIGURED,
        )

    @staticmethod
    async def create(
        credentials: XeroCredentials, invoice: dict[str, Any]
    ) -> XeroInvoice:
        client = XeroClient(credentials)
        # Xero raises an API invoice in the base currency unless told
        # otherwise; its own screens use the customer's. The exchange rate is
        # left to Xero, which takes the day's rate.
        contact = await client.get_one(
            XeroContact, "Contacts", invoice["Contact"]["ContactID"]
        )
        if contact.default_currency:
            invoice = {**invoice, "CurrencyCode": contact.default_currency}
        return await client.create_invoice(invoice)

    async def run(
        self, input_data: Input, *, credentials: XeroCredentials, **kwargs
    ) -> BlockOutput:
        invoice = await self.create(credentials, invoice_payload(input_data))
        yield "invoice_id", invoice.id
        yield "invoice_number", invoice.number
        yield "total", invoice.total
        yield "invoice", invoice


def invoice_payload(data: XeroCreateInvoiceBlock.Input) -> dict[str, Any]:
    """The Invoice create body. Xero works out each line's amount and tax."""
    if not data.lines:
        raise ValueError("An invoice needs at least one line.")
    if data.approve and not data.due_date:
        raise ValueError(
            "Approving an invoice needs a due date. Give one, or leave the "
            "invoice as a draft."
        )
    payload: dict[str, Any] = {
        "Type": SALES_INVOICE,
        "Contact": {"ContactID": xero_id(data.contact_id, "A Xero contact id")},
        "LineItems": [sales_line(line) for line in data.lines],
        "LineAmountTypes": "Inclusive" if data.prices_include_tax else "Exclusive",
        "Status": "AUTHORISED" if data.approve else "DRAFT",
    }
    if data.invoice_date:
        payload["Date"] = data.invoice_date.isoformat()
    if data.due_date:
        payload["DueDate"] = data.due_date.isoformat()
    if data.invoice_number.strip():
        payload["InvoiceNumber"] = data.invoice_number.strip()
    if data.reference.strip():
        payload["Reference"] = data.reference.strip()
    return payload


def sales_line(line: XeroInvoiceLineInput) -> dict[str, Any]:
    payload: dict[str, Any] = {"Quantity": _four_places(line.quantity)}
    optional = {
        "Description": line.description.strip(),
        "ItemCode": line.item_code.strip(),
        "AccountCode": line.account_code.strip(),
        "TaxType": line.tax_type.strip(),
    }
    payload.update({key: value for key, value in optional.items() if value})
    if line.unit_price is not None:
        payload["UnitAmount"] = _four_places(line.unit_price)
    return payload


def _four_places(value: float) -> float:
    # Xero keeps quantities and unit prices to four decimal places when asked.
    return float(
        Decimal(str(value)).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
    )


class XeroSendInvoiceBlock(Block):
    """Email an approved invoice to the customer from Xero."""

    class Input(BlockSchemaInput):
        credentials: XeroCredentialsInput = xero.credentials_field(
            description="Your Xero organisation"
        )
        invoice_id: str = SchemaField(
            description="The invoice's id (from Create or Find Xero Invoices); it "
            "must be approved or awaiting approval, not a draft"
        )

    class Output(BlockSchemaOutput):
        sent: bool = SchemaField(description="True once Xero has emailed it")
        invoice: XeroInvoice = SchemaField(
            description="The invoice as sent; left out if Xero sent it but could "
            "not be read again"
        )

    def __init__(self):
        super().__init__(
            id="1c674141-764c-458a-83a3-abc2b20b3560",
            description=(
                "Email a Xero sales invoice to the customer's email address and to "
                "the contact people set to receive invoices, using the "
                "organisation's invoice email template."
            ),
            categories={BlockCategory.DATA, BlockCategory.COMMUNICATION},
            input_schema=XeroSendInvoiceBlock.Input,
            output_schema=XeroSendInvoiceBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "invoice_id": _TEST_INVOICE.id,
            },
            test_output=[("sent", True), ("invoice", _TEST_SENT_INVOICE)],
            test_mock={
                "send": lambda credentials, invoice_id: None,
                "get_invoice": lambda credentials, invoice_id: _TEST_SENT_INVOICE,
            },
            effect=BlockEffect.EXTERNAL,
            display_name="Send Xero Invoice",
            disabled=not XERO_OAUTH_IS_CONFIGURED,
        )

    @staticmethod
    async def send(credentials: XeroCredentials, invoice_id: str) -> None:
        await XeroClient(credentials).email_invoice(invoice_id)

    @staticmethod
    async def get_invoice(credentials: XeroCredentials, invoice_id: str) -> XeroInvoice:
        return await XeroClient(credentials).get_one(
            XeroInvoice, "Invoices", invoice_id
        )

    async def run(
        self, input_data: Input, *, credentials: XeroCredentials, **kwargs
    ) -> BlockOutput:
        await self.send(credentials, input_data.invoice_id)
        yield "sent", True
        try:
            async with asyncio.timeout(READ_BACK_SECONDS):
                invoice = await self.get_invoice(credentials, input_data.invoice_id)
        except (HTTPServerError, ClientError, TimeoutError, ValueError) as e:
            # The email is out. Failing the run here would invite a second one,
            # which emails the customer again.
            logger.warning(f"Xero invoice sent but not read back: {type(e).__name__}")
            return
        yield "invoice", invoice
