from datetime import date

from backend.blocks.xero._api import XeroBill, XeroClient, XeroLine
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

MAX_BILLS = 1000
BILL = "ACCPAY"

_TEST_BILL = XeroBill(
    id="22b3fab4-ef56-4d70-a110-a7cc3c1a26cd",
    number="56",
    status="AUTHORISED",
    date="2026-11-10",
    due_date="2026-12-10",
    contact_id="9b9ba9e5-e907-4b4e-8210-54d82b0aa479",
    contact_name="PowerDirect",
    subtotal=89.13,
    total_tax=13.37,
    total=102.50,
    amount_due=102.50,
    currency="USD",
    type=BILL,
    lines=[
        XeroLine(
            description="Monthly electricity",
            quantity=1,
            unit_price=89.13,
            amount=89.13,
            tax_amount=13.37,
            account_code="445",
            tax_type="INPUT",
        )
    ],
)


class XeroFindBillsBlock(Block):
    """Find bills from suppliers by what is still owed, supplier, number or due
    date."""

    class Input(BlockSchemaInput):
        credentials: XeroCredentialsInput = xero.credentials_field(
            description="Your Xero organisation"
        )
        status: PaymentStatus = SchemaField(
            description=PAYMENT_STATUS_HELP, default="unpaid"
        )
        contact_id: str = SchemaField(
            description="Only this supplier's bills (from Find Xero Contacts)",
            default="",
        )
        bill_number: str = SchemaField(
            description="Only the bill with this number, as the supplier wrote it, "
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
        bills: list[XeroBill] = SchemaField(
            description="Matching bills with their lines, soonest due first",
            default_factory=list,
        )
        total_due: float = SchemaField(
            description="What the returned bills still have owing, in the "
            "organisation's base currency"
        )
        has_more: bool = SchemaField(
            description="True when the list is full, so there may be more bills "
            "and total_due covers only these; raise limit or narrow the dates"
        )

    def __init__(self):
        super().__init__(
            id="dfc58616-58ac-4230-86d4-c142e8ff4a76",
            description=(
                "Find Xero bills from suppliers that are unpaid, overdue, paid or "
                "still drafts, for one supplier, by number or by due date."
            ),
            categories={BlockCategory.DATA},
            input_schema=XeroFindBillsBlock.Input,
            output_schema=XeroFindBillsBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={"credentials": TEST_CREDENTIALS_INPUT, "status": "overdue"},
            test_output=[
                ("bills", [_TEST_BILL]),
                ("total_due", _TEST_BILL.amount_due),
                ("has_more", False),
            ],
            test_mock={
                "find_bills": lambda credentials, params: [_TEST_BILL],
                "organisation_date": lambda credentials: date(2026, 11, 28),
            },
            effect=BlockEffect.READ,
            display_name="Find Xero Bills",
            disabled=not XERO_OAUTH_IS_CONFIGURED,
        )

    @staticmethod
    async def find_bills(
        credentials: XeroCredentials, params: dict[str, str]
    ) -> list[XeroBill]:
        return await XeroClient(credentials).list(XeroBill, "Invoices", params)

    @staticmethod
    async def organisation_date(credentials: XeroCredentials) -> date:
        return await XeroClient(credentials).today()

    async def run(
        self, input_data: Input, *, credentials: XeroCredentials, **kwargs
    ) -> BlockOutput:
        today = (
            await self.organisation_date(credentials)
            if input_data.status == "overdue" and not input_data.bill_number.strip()
            else None
        )
        bills = await self.find_bills(credentials, bill_params(input_data, today))
        yield "bills", bills
        yield "total_due", round(sum(b.due_in_base_currency() for b in bills), 2)
        yield "has_more", len(bills) >= input_data.limit


def bill_params(data: XeroFindBillsBlock.Input, today: date | None) -> dict[str, str]:
    return billable_params(
        BILL,
        data.status,
        data.contact_id,
        data.bill_number,
        data.due_from,
        data.due_to,
        data.limit,
        today,
    )


class XeroGetBillBlock(Block):
    """One bill with its lines."""

    class Input(BlockSchemaInput):
        credentials: XeroCredentialsInput = xero.credentials_field(
            description="Your Xero organisation"
        )
        bill_id: str = SchemaField(
            description="The bill's id (from Find Xero Bills), not its number"
        )

    class Output(BlockSchemaOutput):
        bill: XeroBill = SchemaField(description="The bill")

    def __init__(self):
        super().__init__(
            id="35b9e10f-d68f-45cb-bc50-650be9aebe56",
            description=(
                "Get one Xero bill, with its lines, expense accounts and what is "
                "still owed."
            ),
            categories={BlockCategory.DATA},
            input_schema=XeroGetBillBlock.Input,
            output_schema=XeroGetBillBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "bill_id": _TEST_BILL.id,
            },
            test_output=[("bill", _TEST_BILL)],
            test_mock={"get_bill": lambda credentials, bill_id: _TEST_BILL},
            effect=BlockEffect.READ,
            display_name="Get Xero Bill",
            disabled=not XERO_OAUTH_IS_CONFIGURED,
        )

    @staticmethod
    async def get_bill(credentials: XeroCredentials, bill_id: str) -> XeroBill:
        bill = await XeroClient(credentials).get_one(XeroBill, "Invoices", bill_id)
        if bill.type != BILL:
            raise ValueError(
                "That id is a sales invoice, not a bill; Get Xero Invoice reads it."
            )
        return bill

    async def run(
        self, input_data: Input, *, credentials: XeroCredentials, **kwargs
    ) -> BlockOutput:
        yield "bill", await self.get_bill(credentials, input_data.bill_id)
