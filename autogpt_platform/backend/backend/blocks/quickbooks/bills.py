from datetime import date, datetime, timezone

from backend.blocks.quickbooks._api import (
    QuickBooksBill,
    QuickBooksClient,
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

MAX_BILLS = 1000

_TEST_BILL = QuickBooksBill(
    id="25",
    doc_number="56",
    txn_date="2026-11-10",
    due_date="2026-12-10",
    total=102.50,
    balance=102.50,
    currency="USD",
    vendor_id="41",
    vendor_name="Hicks Hardware",
    lines=[
        QuickBooksLine(
            description="Sprinkler heads",
            amount=102.50,
            detail_type="AccountBasedExpenseLineDetail",
            account_name="Job Expenses:Job Materials",
        )
    ],
)


class QuickBooksFindBillsBlock(Block):
    """Find bills from suppliers by what is still owed, vendor, number or due date."""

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
        vendor_id: str = SchemaField(
            description="Only this vendor's bills (from Find QuickBooks Vendors)",
            default="",
        )
        bill_number: str = SchemaField(
            description="Only the bill with this number, as the vendor wrote it, "
            "whatever its status",
            default="",
            advanced=True,
        )
        due_from: date | None = SchemaField(
            description="Only bills due on or after this date",
            default=None,
            advanced=True,
        )
        due_to: date | None = SchemaField(
            description="Only bills due on or before this date",
            default=None,
            advanced=True,
        )
        limit: int = SchemaField(
            description="Most bills to return, soonest due first",
            default=100,
            ge=1,
            le=MAX_BILLS,
        )

    class Output(BlockSchemaOutput):
        bills: list[QuickBooksBill] = SchemaField(
            description="Matching bills, soonest due first", default_factory=list
        )
        total_balance: float = SchemaField(
            description="What the returned bills still have owing, in the "
            "company's home currency"
        )

    def __init__(self):
        super().__init__(
            id="7f3c4d09-0c69-443d-a8ec-d7fe1cddba5c",
            description=(
                "Find QuickBooks Online bills from suppliers that are unpaid, "
                "overdue or paid, for one vendor, by number or by due date."
            ),
            categories={BlockCategory.DATA},
            input_schema=QuickBooksFindBillsBlock.Input,
            output_schema=QuickBooksFindBillsBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={"credentials": TEST_CREDENTIALS_INPUT, "status": "overdue"},
            test_output=[
                ("bills", [_TEST_BILL]),
                ("total_balance", _TEST_BILL.balance),
            ],
            test_mock={"find_bills": lambda credentials, where, limit: [_TEST_BILL]},
            effect=BlockEffect.READ,
            display_name="Find QuickBooks Bills",
            disabled=not QUICKBOOKS_OAUTH_IS_CONFIGURED,
        )

    @staticmethod
    async def find_bills(
        credentials: QuickBooksCredentials, where: list[str], limit: int
    ) -> list[QuickBooksBill]:
        return await QuickBooksClient(credentials).query(
            QuickBooksBill, "Bill", where, "DueDate", limit
        )

    async def run(
        self, input_data: Input, *, credentials: QuickBooksCredentials, **kwargs
    ) -> BlockOutput:
        bills = await self.find_bills(
            credentials,
            bill_filters(input_data, datetime.now(timezone.utc).date()),
            input_data.limit,
        )
        yield "bills", bills
        yield "total_balance", round(sum(b.balance * b.exchange_rate for b in bills), 2)


def bill_filters(data: QuickBooksFindBillsBlock.Input, today: date) -> list[str]:
    # A number names one bill, so it is found whether paid or not.
    status = [] if data.bill_number.strip() else status_filters(data.status, today)
    return [
        *status,
        *equals("VendorRef", data.vendor_id),
        *equals("DocNumber", data.bill_number),
        *date_range("DueDate", data.due_from, data.due_to),
    ]


class QuickBooksGetBillBlock(Block):
    """One bill with its lines."""

    class Input(BlockSchemaInput):
        credentials: QuickBooksCredentialsInput = quickbooks.credentials_field(
            description="Your QuickBooks company"
        )
        bill_id: str = SchemaField(
            description="The bill's id (from Find QuickBooks Bills), not its number"
        )

    class Output(BlockSchemaOutput):
        bill: QuickBooksBill = SchemaField(description="The bill")

    def __init__(self):
        super().__init__(
            id="d3f96a75-b763-41aa-b8b8-b0798bc7e2b5",
            description=(
                "Get one QuickBooks Online bill, with its lines, expense accounts "
                "and what is still owed."
            ),
            categories={BlockCategory.DATA},
            input_schema=QuickBooksGetBillBlock.Input,
            output_schema=QuickBooksGetBillBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={"credentials": TEST_CREDENTIALS_INPUT, "bill_id": "25"},
            test_output=[("bill", _TEST_BILL)],
            test_mock={"get_bill": lambda credentials, bill_id: _TEST_BILL},
            effect=BlockEffect.READ,
            display_name="Get QuickBooks Bill",
            disabled=not QUICKBOOKS_OAUTH_IS_CONFIGURED,
        )

    @staticmethod
    async def get_bill(
        credentials: QuickBooksCredentials, bill_id: str
    ) -> QuickBooksBill:
        return await QuickBooksClient(credentials).read(QuickBooksBill, "Bill", bill_id)

    async def run(
        self, input_data: Input, *, credentials: QuickBooksCredentials, **kwargs
    ) -> BlockOutput:
        yield "bill", await self.get_bill(credentials, input_data.bill_id)
