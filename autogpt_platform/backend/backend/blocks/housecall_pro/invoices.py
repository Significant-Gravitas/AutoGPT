"""List Housecall Pro invoices and what is still owed on them."""

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from backend.blocks._person import PersonUse
from backend.sdk import Block, BlockCategory, BlockEffect, BlockOutput, SchemaField

from ._api import HousecallProAPI
from ._config import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    HousecallProCredentials,
)
from ._dates import check_range, company_zone, day_range
from ._money import dollars
from ._paging import Listing, ListInput, ListOutput, Page, page_of, paging_outputs
from ._records import RecordId, Text

InvoiceStatus = Literal[
    "open", "pending_payment", "paid", "voided", "uncollectible", "canceled"
]


class HousecallProInvoice(BaseModel):
    id: str
    number: str = Field(default="", description="The invoice's number")
    status: str = Field(
        default="",
        description="open, pending_payment, paid, voided, uncollectible or canceled",
    )
    job_id: str = Field(default="", description="The job it bills")
    total: str | None = Field(default=None, description='The amount, as "125.00"')
    owed: str | None = Field(
        default=None, description="The amount Housecall Pro shows as still due"
    )
    invoice_date: str = Field(default="", description="As Housecall Pro gives it")
    due_at: str = Field(default="", description="As Housecall Pro gives it, in UTC")
    sent_at: str = Field(default="", description="Empty when it was not sent")
    paid_at: str = Field(
        default="",
        description=(
            "The last payment. A part-paid invoice has one too, so go by what is owed"
        ),
    )


class _InvoiceRecord(BaseModel):
    id: RecordId
    invoice_number: Text = ""
    status: Text = ""
    job_id: Text = ""
    amount: int | None = None
    due_amount: int | None = None
    invoice_date: Text = ""
    due_at: Text = ""
    sent_at: Text = ""
    paid_at: Text = ""

    def invoice(self) -> HousecallProInvoice:
        return HousecallProInvoice(
            id=self.id,
            number=self.invoice_number,
            status=self.status,
            job_id=self.job_id,
            total=dollars(self.amount),
            owed=dollars(self.due_amount),
            invoice_date=self.invoice_date,
            due_at=self.due_at,
            sent_at=self.sent_at,
            paid_at=self.paid_at,
        )


class _Invoices(Listing):
    invoices: list[_InvoiceRecord]


_TEST_INVOICE = HousecallProInvoice(
    id="invoice_1",
    number="1042",
    status="open",
    job_id="job_1",
    total="180.00",
    owed="80.00",
    invoice_date="2026-03-23T16:00:00Z",
    due_at="2026-04-22T16:00:00Z",
    sent_at="2026-03-23T16:05:00Z",
)


class HousecallProListInvoicesBlock(Block):
    """List invoices, with what is still owed on each."""

    person_use = PersonUse.CANT_TELL

    class Input(ListInput):
        status: list[InvoiceStatus] = SchemaField(
            default_factory=list,
            description=(
                "Only these statuses, such as open for unpaid ones; empty for all"
            ),
            advanced=False,
        )
        customer_id: str = SchemaField(
            default="",
            description="Only this customer's, by ID from Find Housecall Pro Customers",
            advanced=False,
        )
        start_date: date | None = SchemaField(
            default=None,
            description="First day, on the company's calendar",
            advanced=False,
        )
        end_date: date | None = SchemaField(
            default=None,
            description="Last day, all of it included",
            advanced=False,
        )
        date_type: Literal["created", "due", "paid"] = SchemaField(
            default="created",
            description=(
                "Which of the invoice's dates the first and last day are for. "
                "Part-paid invoices count as paid on the day of a payment"
            ),
            advanced=False,
        )

        @model_validator(mode="after")
        def _days_in_order(self):
            check_range(self.start_date, self.end_date)
            return self

    class Output(ListOutput):
        invoices: list[HousecallProInvoice] = SchemaField(
            description="Invoices with number, status, dates, total and what is owed"
        )

    def __init__(self):
        super().__init__(
            id="3de88682-1b3f-450a-b093-82ecbca1b6b7",
            description=(
                "List Housecall Pro invoices by status, customer or date, most "
                "recently created first, with the total and what is still owed "
                "on each. For overdue ones, ask for open invoices due up to "
                "yesterday. Housecall Pro does not put the customer's name on "
                "an invoice here; the job ID says which job it bills."
            ),
            categories={BlockCategory.CRM},
            input_schema=HousecallProListInvoicesBlock.Input,
            output_schema=HousecallProListInvoicesBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={"credentials": TEST_CREDENTIALS_INPUT, "status": ["open"]},
            test_output=[
                ("invoices", [_TEST_INVOICE]),
                ("total_count", 1),
                ("has_more", False),
            ],
            test_mock={
                "list_invoices": lambda *args: Page(rows=[_TEST_INVOICE], total=1)
            },
            effect=BlockEffect.READ,
            display_name="List Housecall Pro Invoices",
        )

    @staticmethod
    async def list_invoices(
        credentials: HousecallProCredentials, input_data: Input
    ) -> Page[HousecallProInvoice]:
        api = HousecallProAPI(credentials)
        params = input_data.paging()
        if input_data.status:
            params["status[]"] = list(input_data.status)
        if customer_id := input_data.customer_id.strip():
            params["customer_uuid[]"] = [customer_id]
        if input_data.start_date or input_data.end_date:
            params |= day_range(
                f"{input_data.date_type}_at",
                input_data.start_date,
                input_data.end_date,
                await company_zone(api),
            )
        found = await api.get(_Invoices, "/invoices", params)
        rows = [record.invoice() for record in found.invoices]
        return page_of(rows, found, input_data.page)

    async def run(
        self, input_data: Input, *, credentials: HousecallProCredentials, **kwargs
    ) -> BlockOutput:
        found = await self.list_invoices(credentials, input_data)
        yield "invoices", found.rows
        async for output in paging_outputs(found):
            yield output
