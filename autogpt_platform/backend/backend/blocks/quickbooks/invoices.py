from datetime import date, datetime, timezone
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from pydantic import BaseModel, Field

from backend.blocks.quickbooks._api import (
    QuickBooksClient,
    QuickBooksInvoice,
    QuickBooksLine,
)
from backend.blocks.quickbooks._config import (
    QUICKBOOKS_OAUTH_IS_CONFIGURED,
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    QuickBooksCredentials,
    QuickBooksCredentialsInput,
    quickbooks,
)
from backend.blocks.quickbooks._currency import invoice_currency
from backend.blocks.quickbooks._query import (
    PaymentStatus,
    date_range,
    equals,
    status_filters,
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

MAX_INVOICES = 1000

_TEST_INVOICE = QuickBooksInvoice(
    id="130",
    doc_number="1037",
    txn_date="2026-11-02",
    due_date="2026-12-02",
    total=362.07,
    balance=362.07,
    currency="USD",
    customer_id="24",
    customer_name="Sonnenschein Family Store",
    email_status="NeedToSend",
    bill_email="Familiystore@intuit.com",
    lines=[
        QuickBooksLine(
            description="Rock Fountain",
            amount=275.0,
            detail_type="SalesItemLineDetail",
            item_id="5",
            item_name="Rock Fountain",
            quantity=1,
            unit_price=275.0,
        )
    ],
)
_TEST_SENT_INVOICE = _TEST_INVOICE.model_copy(update={"email_status": "EmailSent"})


class QuickBooksFindInvoicesBlock(Block):
    """Find a company's invoices by what is still owed, customer, number or due date."""

    class Input(BlockSchemaInput):
        credentials: QuickBooksCredentialsInput = quickbooks.credentials_field(
            description="Your QuickBooks company"
        )
        status: PaymentStatus = SchemaField(
            description=(
                "unpaid: something still owed; overdue: owed and past its due "
                "date (UTC); paid: a total above 0 with nothing left owing, which "
                "leaves out voided ones; any: all, voided included"
            ),
            default="unpaid",
        )
        customer_id: str = SchemaField(
            description="Only this customer's invoices (from Find QuickBooks Customers)",
            default="",
        )
        invoice_number: str = SchemaField(
            description="Only the invoice with this number, e.g. '1037', whatever "
            "its status",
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
        invoices: list[QuickBooksInvoice] = SchemaField(
            description="Matching invoices, soonest due first",
            default_factory=list,
        )
        total_balance: float = SchemaField(
            description="What the returned invoices still have owing, in the "
            "company's home currency"
        )

    def __init__(self):
        super().__init__(
            id="14daa3e0-365b-4203-9669-41d7b6f5c81e",
            description=(
                "Find QuickBooks Online invoices that are unpaid, overdue or paid, "
                "for one customer, by number or by due date."
            ),
            categories={BlockCategory.DATA},
            input_schema=QuickBooksFindInvoicesBlock.Input,
            output_schema=QuickBooksFindInvoicesBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={"credentials": TEST_CREDENTIALS_INPUT, "customer_id": "24"},
            test_output=[
                ("invoices", [_TEST_INVOICE]),
                ("total_balance", _TEST_INVOICE.balance),
            ],
            test_mock={
                "find_invoices": lambda credentials, where, limit: [_TEST_INVOICE]
            },
            effect=BlockEffect.READ,
            display_name="Find QuickBooks Invoices",
            disabled=not QUICKBOOKS_OAUTH_IS_CONFIGURED,
        )

    @staticmethod
    async def find_invoices(
        credentials: QuickBooksCredentials, where: list[str], limit: int
    ) -> list[QuickBooksInvoice]:
        return await QuickBooksClient(credentials).query(
            QuickBooksInvoice, "Invoice", where, "DueDate", limit
        )

    async def run(
        self, input_data: Input, *, credentials: QuickBooksCredentials, **kwargs
    ) -> BlockOutput:
        invoices = await self.find_invoices(
            credentials,
            invoice_filters(input_data, datetime.now(timezone.utc).date()),
            input_data.limit,
        )
        yield "invoices", invoices
        yield "total_balance", round(
            sum(i.balance * i.exchange_rate for i in invoices), 2
        )


def invoice_filters(data: QuickBooksFindInvoicesBlock.Input, today: date) -> list[str]:
    # A number names one invoice, so it is found whether paid or not.
    status = [] if data.invoice_number.strip() else status_filters(data.status, today)
    return [
        *status,
        *equals("CustomerRef", data.customer_id),
        *equals("DocNumber", data.invoice_number),
        *date_range("DueDate", data.due_from, data.due_to),
    ]


class QuickBooksGetInvoiceBlock(Block):
    """One invoice with its lines."""

    class Input(BlockSchemaInput):
        credentials: QuickBooksCredentialsInput = quickbooks.credentials_field(
            description="Your QuickBooks company"
        )
        invoice_id: str = SchemaField(
            description="The invoice's id (from Find QuickBooks Invoices), not its number"
        )

    class Output(BlockSchemaOutput):
        invoice: QuickBooksInvoice = SchemaField(description="The invoice")

    def __init__(self):
        super().__init__(
            id="11e14f25-2423-4c85-b644-2424180359b5",
            description="Get one QuickBooks Online invoice, with its lines and what is still owed.",
            categories={BlockCategory.DATA},
            input_schema=QuickBooksGetInvoiceBlock.Input,
            output_schema=QuickBooksGetInvoiceBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={"credentials": TEST_CREDENTIALS_INPUT, "invoice_id": "130"},
            test_output=[("invoice", _TEST_INVOICE)],
            test_mock={"get_invoice": lambda credentials, invoice_id: _TEST_INVOICE},
            effect=BlockEffect.READ,
            display_name="Get QuickBooks Invoice",
            disabled=not QUICKBOOKS_OAUTH_IS_CONFIGURED,
        )

    @staticmethod
    async def get_invoice(
        credentials: QuickBooksCredentials, invoice_id: str
    ) -> QuickBooksInvoice:
        return await QuickBooksClient(credentials).read(
            QuickBooksInvoice, "Invoice", invoice_id
        )

    async def run(
        self, input_data: Input, *, credentials: QuickBooksCredentials, **kwargs
    ) -> BlockOutput:
        yield "invoice", await self.get_invoice(credentials, input_data.invoice_id)


class QuickBooksInvoiceLineInput(BaseModel):
    item_id: str = Field(
        description="Product or service id from Find QuickBooks Products and Services"
    )
    description: str = Field(default="", description="What the line is for")
    quantity: float = Field(default=1, gt=0)
    unit_price: float = Field(
        ge=0, description="Price per unit in the customer's currency, e.g. 275.00"
    )


class QuickBooksCreateInvoiceBlock(Block):
    """Create an invoice in QuickBooks; it is not emailed until it is sent."""

    class Input(BlockSchemaInput):
        credentials: QuickBooksCredentialsInput = quickbooks.credentials_field(
            description="Your QuickBooks company"
        )
        customer_id: str = SchemaField(
            description="Who is billed (from Find QuickBooks Customers)"
        )
        lines: list[QuickBooksInvoiceLineInput] = SchemaField(
            description="What is billed: a product or service, quantity and price per line"
        )
        due_date: date | None = SchemaField(
            description="When payment is due; empty uses the customer's terms",
            default=None,
        )
        bill_email: str = SchemaField(
            description="Where Send QuickBooks Invoice will email it; empty keeps the customer's",
            default="",
        )
        invoice_number: str = SchemaField(
            description="Invoice number; empty lets QuickBooks number it, if the company allows",
            default="",
            advanced=True,
        )
        message: str = SchemaField(
            description="Message to the customer, printed on the invoice",
            default="",
            advanced=True,
        )

    class Output(BlockSchemaOutput):
        invoice_id: str = SchemaField(
            description="The new invoice's id, for Send QuickBooks Invoice"
        )
        total: float = SchemaField(
            description="The invoice total, tax included, in the invoice's currency"
        )
        invoice: QuickBooksInvoice = SchemaField(description="The created invoice")

    def __init__(self):
        super().__init__(
            id="f74fadcd-ea93-4ba6-b293-8d2f93de02fb",
            description=(
                "Create a QuickBooks Online invoice for a customer from product or "
                "service lines, in the customer's currency. It is recorded in the "
                "books but not emailed."
            ),
            categories={BlockCategory.DATA},
            input_schema=QuickBooksCreateInvoiceBlock.Input,
            output_schema=QuickBooksCreateInvoiceBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "customer_id": "24",
                "lines": [
                    {"item_id": "5", "description": "Rock Fountain", "unit_price": 275}
                ],
            },
            test_output=[
                ("invoice_id", _TEST_INVOICE.id),
                ("total", _TEST_INVOICE.total),
                ("invoice", _TEST_INVOICE),
            ],
            test_mock={"create": lambda credentials, invoice: _TEST_INVOICE},
            effect=BlockEffect.EXTERNAL_JUDGED,
            display_name="Create QuickBooks Invoice",
            disabled=not QUICKBOOKS_OAUTH_IS_CONFIGURED,
        )

    @staticmethod
    async def create(
        credentials: QuickBooksCredentials, invoice: dict[str, Any]
    ) -> QuickBooksInvoice:
        client = QuickBooksClient(credentials)
        currency = await invoice_currency(client, invoice["CustomerRef"]["value"])
        return await client.create_invoice({**invoice, **currency})

    async def run(
        self, input_data: Input, *, credentials: QuickBooksCredentials, **kwargs
    ) -> BlockOutput:
        invoice = await self.create(credentials, invoice_payload(input_data))
        yield "invoice_id", invoice.id
        yield "total", invoice.total
        yield "invoice", invoice


def invoice_payload(data: QuickBooksCreateInvoiceBlock.Input) -> dict[str, Any]:
    """The Invoice create body; QuickBooks refuses a line whose amount is not
    its quantity times its price, so the amount is worked out here."""
    if not data.lines:
        raise ValueError("An invoice needs at least one line.")
    payload: dict[str, Any] = {
        "CustomerRef": {"value": data.customer_id.strip()},
        "Line": [_sales_line(line) for line in data.lines],
    }
    if data.due_date:
        payload["DueDate"] = data.due_date.isoformat()
    if data.bill_email.strip():
        payload["BillEmail"] = {"Address": data.bill_email.strip()}
    if data.invoice_number.strip():
        payload["DocNumber"] = data.invoice_number.strip()
    if data.message.strip():
        payload["CustomerMemo"] = {"value": data.message.strip()}
    return payload


class QuickBooksSendInvoiceBlock(Block):
    """Email an invoice to the customer from QuickBooks."""

    class Input(BlockSchemaInput):
        credentials: QuickBooksCredentialsInput = quickbooks.credentials_field(
            description="Your QuickBooks company"
        )
        invoice_id: str = SchemaField(
            description="The invoice's id (from Create or Find QuickBooks Invoices)"
        )
        send_to: str = SchemaField(
            description="Email address to send it to, which QuickBooks then keeps as "
            "the invoice's billing email; empty uses the billing email it has",
            default="",
        )

    class Output(BlockSchemaOutput):
        email_status: str = SchemaField(
            description="EmailSent once QuickBooks has mailed it"
        )
        invoice: QuickBooksInvoice = SchemaField(description="The invoice as sent")

    def __init__(self):
        super().__init__(
            id="f9daaaa6-7b84-43ed-9089-363221fb974e",
            description=(
                "Email a QuickBooks Online invoice to the customer, with QuickBooks' "
                "link to view and pay it."
            ),
            categories={BlockCategory.DATA, BlockCategory.COMMUNICATION},
            input_schema=QuickBooksSendInvoiceBlock.Input,
            output_schema=QuickBooksSendInvoiceBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={"credentials": TEST_CREDENTIALS_INPUT, "invoice_id": "130"},
            test_output=[
                ("email_status", "EmailSent"),
                ("invoice", _TEST_SENT_INVOICE),
            ],
            test_mock={
                "send": lambda credentials, invoice_id, send_to: _TEST_SENT_INVOICE
            },
            effect=BlockEffect.EXTERNAL,
            display_name="Send QuickBooks Invoice",
            disabled=not QUICKBOOKS_OAUTH_IS_CONFIGURED,
        )

    @staticmethod
    async def send(
        credentials: QuickBooksCredentials, invoice_id: str, send_to: str
    ) -> QuickBooksInvoice:
        return await QuickBooksClient(credentials).send_invoice(invoice_id, send_to)

    async def run(
        self, input_data: Input, *, credentials: QuickBooksCredentials, **kwargs
    ) -> BlockOutput:
        invoice = await self.send(
            credentials, input_data.invoice_id, input_data.send_to.strip()
        )
        yield "email_status", invoice.email_status
        yield "invoice", invoice


def _sales_line(line: QuickBooksInvoiceLineInput) -> dict[str, Any]:
    amount = (Decimal(str(line.quantity)) * Decimal(str(line.unit_price))).quantize(
        Decimal("0.01"), rounding=ROUND_HALF_UP
    )
    sales_line: dict[str, Any] = {
        "DetailType": "SalesItemLineDetail",
        "Amount": float(amount),
        "SalesItemLineDetail": {
            "ItemRef": {"value": line.item_id.strip()},
            "Qty": line.quantity,
            "UnitPrice": line.unit_price,
        },
    }
    if line.description.strip():
        sales_line["Description"] = line.description.strip()
    return sales_line
