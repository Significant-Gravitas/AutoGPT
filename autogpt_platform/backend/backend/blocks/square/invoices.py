"""Find, read and send Square invoices."""

from typing import Literal

from backend.sdk import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
    SchemaField,
)

from ._api import SquareAPI, path_id, run_key
from ._config import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    SquareCredentials,
    SquareCredentialsInput,
    square_credentials_field,
)
from ._dates import utc_now
from ._invoices import (
    InvoiceRecord,
    InvoiceReply,
    SquareInvoice,
    SquareInvoiceLine,
    get_invoice,
    get_lines,
    search_invoices,
)
from ._locations import find_location, location_field
from ._paging import Page, PageInput, PageOutput, paging_outputs, scan

InvoiceStatus = Literal["any", "draft", "unpaid", "overdue", "paid", "canceled"]
_STATUSES = {
    "draft": {"DRAFT"},
    "unpaid": {"UNPAID", "SCHEDULED", "PARTIALLY_PAID", "PAYMENT_PENDING"},
    "paid": {"PAID"},
    "canceled": {"CANCELED", "FAILED"},
}

TEST_DRAFT = SquareInvoice(
    id="inv:0-ChCHu2mZEabLeeHahQnXDjZQECY",
    invoice_number="0000042",
    status="DRAFT",
    title="Kitchen repaint",
    customer_id="JDKYHBWT1D4F8MFH63DBMEN8Y4",
    customer_name="Sam Patel",
    customer_email="sam@example.com",
    currency="USD",
    total="450.00",
    paid="0.00",
    owed="0.00",
    due_date="2026-12-01",
    delivery_method="EMAIL",
    location_id="L88917AVBK2S5",
    order_id="CAISENgvlJ6jLWAzERDzjyHVybY",
)
TEST_SENT = TEST_DRAFT.model_copy(
    update={
        "status": "UNPAID",
        "owed": "450.00",
        "payment_url": "https://squareup.com/pay-invoice/example",
    }
)
_TEST_LINE = SquareInvoiceLine(
    name="Painting", quantity="6", unit_price="75.00", total="450.00"
)


class SquareFindInvoicesBlock(Block):
    """Find a location's invoices by status or customer."""

    class Input(PageInput):
        status: InvoiceStatus = SchemaField(
            default="any",
            description=(
                "unpaid: sent or scheduled, with something still owed; overdue: "
                "unpaid and past its due date"
            ),
        )
        customer_id: str = SchemaField(
            default="",
            description="Only this customer's invoices, from Find Square Customers",
        )
        location: str = location_field()

    class Output(PageOutput):
        invoices: list[SquareInvoice] = SchemaField(
            description="Matching invoices, most recently sent or drafted first"
        )

    def __init__(self):
        super().__init__(
            id="43d26d6a-6ec8-4a11-8e11-6aec44e952c0",
            description=(
                "Find a Square location's invoices that are drafts, unpaid, overdue "
                "or paid, for everyone or one customer, with what is still owed."
            ),
            categories={BlockCategory.DATA},
            input_schema=SquareFindInvoicesBlock.Input,
            output_schema=SquareFindInvoicesBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={"credentials": TEST_CREDENTIALS_INPUT, "status": "unpaid"},
            test_output=[("invoices", [TEST_SENT]), ("has_more", False)],
            test_mock={
                "find_invoices": lambda credentials, data: Page(records=[TEST_SENT])
            },
            effect=BlockEffect.READ,
            display_name="Find Square Invoices",
        )

    @staticmethod
    async def find_invoices(
        credentials: SquareCredentials, data: Input
    ) -> Page[SquareInvoice]:
        api = SquareAPI(credentials)
        location = await find_location(api, data.location)
        filters = {"location_ids": [location.id]}
        if customer_id := data.customer_id.strip():
            filters["customer_ids"] = [customer_id]
        now = utc_now()

        async def fetch(cursor: str, limit: int) -> Page[InvoiceRecord]:
            return await search_invoices(api, filters, cursor, limit)

        # Square can't filter invoices by status.
        def matches(invoice: InvoiceRecord) -> bool:
            if data.status == "overdue":
                return invoice.is_overdue(now)
            return invoice.status in _STATUSES[data.status]

        found = await scan(
            fetch,
            data.page_size,
            data.cursor,
            None if data.status == "any" else matches,
        )
        return Page(
            records=[
                SquareInvoice.from_record(record, now) for record in found.records
            ],
            cursor=found.cursor,
        )

    async def run(
        self, input_data: Input, *, credentials: SquareCredentials, **kwargs
    ) -> BlockOutput:
        found = await self.find_invoices(credentials, input_data)
        yield "invoices", found.records
        async for output in paging_outputs(found):
            yield output


class InvoiceInput(BlockSchemaInput):
    credentials: SquareCredentialsInput = square_credentials_field()
    invoice_id: str = SchemaField(
        description="The invoice's ID, from Find Square Invoices; not its number",
        min_length=1,
    )


class SquareGetInvoiceBlock(Block):
    """One invoice with what it bills for."""

    class Input(InvoiceInput):
        pass

    class Output(BlockSchemaOutput):
        invoice: SquareInvoice = SchemaField(description="The invoice")
        lines: list[SquareInvoiceLine] = SchemaField(description="What it bills for")

    def __init__(self):
        super().__init__(
            id="7b2517e8-4ba1-43f2-a847-7e82a2b881d7",
            description=(
                "Get one Square invoice, with what it bills for, what is still owed "
                "and the link to pay it."
            ),
            categories={BlockCategory.DATA},
            input_schema=SquareGetInvoiceBlock.Input,
            output_schema=SquareGetInvoiceBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "invoice_id": TEST_SENT.id,
            },
            test_output=[("invoice", TEST_SENT), ("lines", [_TEST_LINE])],
            test_mock={
                "get_invoice": lambda credentials, invoice_id: (
                    TEST_SENT,
                    [_TEST_LINE],
                )
            },
            effect=BlockEffect.READ,
            display_name="Get Square Invoice",
        )

    @staticmethod
    async def get_invoice(
        credentials: SquareCredentials, invoice_id: str
    ) -> tuple[SquareInvoice, list[SquareInvoiceLine]]:
        api = SquareAPI(credentials)
        record = await get_invoice(api, invoice_id)
        lines = await get_lines(api, record.order_id) if record.order_id else []
        return SquareInvoice.from_record(record, utc_now()), lines

    async def run(
        self, input_data: Input, *, credentials: SquareCredentials, **kwargs
    ) -> BlockOutput:
        invoice, lines = await self.get_invoice(credentials, input_data.invoice_id)
        yield "invoice", invoice
        yield "lines", lines


class SquarePublishInvoiceBlock(Block):
    """Publish a draft, which sends it to the customer."""

    class Input(InvoiceInput):
        reviewed_version: int | None = SchemaField(
            default=None,
            ge=0,
            description=(
                "The invoice's version when it was looked over, from Get or Create "
                "Square Invoice. If the draft has changed since, nothing is sent"
            ),
        )

    class Output(BlockSchemaOutput):
        invoice: SquareInvoice = SchemaField(description="The invoice as published")
        status: str = SchemaField(
            description="UNPAID once it is out; SCHEDULED if it goes out later"
        )
        sent_by_square: bool = SchemaField(
            description=(
                "True when Square sends it to the customer. False when it was set "
                "up to be shared by hand: send them payment_url"
            )
        )
        payment_url: str = SchemaField(
            description="Where the customer pays it", default=""
        )

    def __init__(self):
        super().__init__(
            id="c5dbb1c6-ed19-42c9-bc00-74cc6bbdcb75",
            description=(
                "Publish a draft Square invoice. Square then sends it to the "
                "customer to pay, unless it was set up to be shared by hand. This "
                "can't be undone, and it never charges a card itself."
            ),
            categories={BlockCategory.DATA, BlockCategory.COMMUNICATION},
            input_schema=SquarePublishInvoiceBlock.Input,
            output_schema=SquarePublishInvoiceBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "invoice_id": TEST_DRAFT.id,
            },
            test_output=[
                ("invoice", TEST_SENT),
                ("status", "UNPAID"),
                ("sent_by_square", True),
                ("payment_url", TEST_SENT.payment_url),
            ],
            test_mock={"publish": lambda credentials, data, run_id: TEST_SENT},
            effect=BlockEffect.EXTERNAL,
            display_name="Publish Square Invoice",
        )

    @staticmethod
    async def publish(
        credentials: SquareCredentials, data: Input, run_id: str
    ) -> SquareInvoice:
        api = SquareAPI(credentials)
        draft = await get_invoice(api, data.invoice_id)
        if draft.status != "DRAFT":
            raise ValueError(
                f"This invoice is not a draft: its status is already {draft.status}, "
                "so there is nothing to publish. An earlier run may have sent it."
            )
        if data.reviewed_version not in (None, draft.version):
            raise ValueError(
                f"This draft has changed since version {data.reviewed_version} was "
                f"looked over: it is now version {draft.version}. Nothing was sent. "
                "Look it over again first."
            )
        if draft.charges_automatically:
            raise ValueError(
                "This invoice is set up to charge the customer's saved card or bank "
                "account, which this block never does. Publish it in Square instead."
            )
        reply = await api.write(
            InvoiceReply,
            f"/v2/invoices/{path_id(draft.id)}/publish",
            {"version": draft.version},
            run_key(credentials, run_id, "publish"),
        )
        return SquareInvoice.from_record(reply.invoice, utc_now())

    async def run(
        self,
        input_data: Input,
        *,
        credentials: SquareCredentials,
        node_exec_id: str = "",
        **kwargs,
    ) -> BlockOutput:
        invoice = await self.publish(credentials, input_data, node_exec_id)
        yield "invoice", invoice
        yield "status", invoice.status
        yield "sent_by_square", invoice.delivery_method in {"EMAIL", "SMS"}
        if invoice.payment_url:
            yield "payment_url", invoice.payment_url
