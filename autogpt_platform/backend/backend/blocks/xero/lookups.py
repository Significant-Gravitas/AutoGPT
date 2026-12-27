"""Look up the contacts, items, accounts and tax rates other blocks need."""

from typing import Literal, TypeVar

from backend.blocks.xero._api import (
    XeroAccount,
    XeroClient,
    XeroContact,
    XeroItem,
    XeroTaxRate,
)
from backend.blocks.xero._config import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    XERO_OAUTH_IS_CONFIGURED,
    XeroCredentials,
    XeroCredentialsInput,
    xero,
)
from backend.blocks.xero._filters import quoted
from backend.sdk import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
    SchemaField,
)

MAX_CONTACTS = 1000
MAX_ITEMS = 1000

ContactRole = Literal["any", "customer", "supplier"]
AccountKind = Literal["any", "revenue", "expense", "bank"]
TaxRateUse = Literal["any", "sales", "purchases"]
Named = TypeVar("Named", XeroItem, XeroAccount)

_TEST_CONTACT = XeroContact(
    id="025867f1-d741-4d6b-b1af-9ac774b59ba7",
    name="City Agency",
    email="accounts@cityagency.example",
    phone="1 800 5551234",
    status="ACTIVE",
    is_customer=True,
    default_currency="USD",
    owed_to_you=2025.0,
)
_TEST_ITEM = XeroItem(
    id="fed07c3f-ca77-4820-b4df-304048b3266f",
    code="PM",
    name="Project management",
    description="Onsite project management",
    sale_price=1800.0,
    sales_account_code="200",
    is_sold=True,
)
_TEST_ACCOUNT = XeroAccount(
    id="4f2a3169-8454-4012-a642-05a88ef32982",
    code="200",
    name="Sales",
    type="REVENUE",
    account_class="REVENUE",
    status="ACTIVE",
    tax_type="OUTPUT",
)
_TEST_TAX_RATE = XeroTaxRate(
    name="Tax on Sales",
    tax_type="OUTPUT",
    rate=12.5,
    status="ACTIVE",
    for_sales=True,
)


class XeroFindContactsBlock(Block):
    """Find customers and suppliers by name or email, for their ids and balances."""

    class Input(BlockSchemaInput):
        credentials: XeroCredentialsInput = xero.credentials_field(
            description="Your Xero organisation"
        )
        search: str = SchemaField(
            description="Part of the contact's name, a person's name, its contact "
            "number or its email; empty lists them all",
            default="",
        )
        email: str = SchemaField(
            description="Only the contact whose email is exactly this",
            default="",
        )
        role: ContactRole = SchemaField(
            description=(
                "customer: has sales invoices; supplier: has bills; any: every "
                "active contact, new ones with neither included"
            ),
            default="any",
        )
        limit: int = SchemaField(
            description="Most contacts to return", default=25, ge=1, le=MAX_CONTACTS
        )

    class Output(BlockSchemaOutput):
        contacts: list[XeroContact] = SchemaField(
            description="Matching active contacts, by name", default_factory=list
        )
        has_more: bool = SchemaField(
            description="True when the list is full, so there may be more contacts; "
            "raise limit or search for part of a name"
        )

    def __init__(self):
        super().__init__(
            id="54d921bb-a54e-49e9-9fc1-d7406df385dc",
            description=(
                "Find Xero contacts (customers and suppliers) by name or email, "
                "with the id the invoice, bill and payment blocks need and what "
                "each one owes or is owed."
            ),
            categories={BlockCategory.CRM, BlockCategory.DATA},
            input_schema=XeroFindContactsBlock.Input,
            output_schema=XeroFindContactsBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={"credentials": TEST_CREDENTIALS_INPUT, "search": "City"},
            test_output=[("contacts", [_TEST_CONTACT]), ("has_more", False)],
            test_mock={"find_contacts": lambda credentials, params: [_TEST_CONTACT]},
            effect=BlockEffect.READ,
            display_name="Find Xero Contacts",
            disabled=not XERO_OAUTH_IS_CONFIGURED,
        )

    @staticmethod
    async def find_contacts(
        credentials: XeroCredentials, params: dict[str, str]
    ) -> list[XeroContact]:
        return await XeroClient(credentials).list(XeroContact, "Contacts", params)

    async def run(
        self, input_data: Input, *, credentials: XeroCredentials, **kwargs
    ) -> BlockOutput:
        contacts = await self.find_contacts(credentials, contact_params(input_data))
        yield "contacts", contacts
        yield "has_more", len(contacts) >= input_data.limit


def contact_params(data: XeroFindContactsBlock.Input) -> dict[str, str]:
    # A page brings every contact field, balances included.
    params = {"page": "1", "pageSize": str(data.limit), "order": "Name"}
    if data.search.strip():
        params["searchTerm"] = data.search.strip()
    where = []
    if data.email.strip():
        # Xero matches it whatever the case.
        where.append(f"EmailAddress=={quoted(data.email.strip())}")
    if data.role == "customer":
        where.append("IsCustomer==true")
    elif data.role == "supplier":
        where.append("IsSupplier==true")
    if where:
        params["where"] = " AND ".join(where)
    return params


class XeroFindItemsBlock(Block):
    """Find the products and services an invoice line can name by code."""

    class Input(BlockSchemaInput):
        credentials: XeroCredentialsInput = xero.credentials_field(
            description="Your Xero organisation"
        )
        name: str = SchemaField(
            description="Part of the item's name or code; empty lists them all",
            default="",
        )
        limit: int = SchemaField(
            description="Most products and services to return",
            default=25,
            ge=1,
            le=MAX_ITEMS,
        )

    class Output(BlockSchemaOutput):
        items: list[XeroItem] = SchemaField(
            description="Matching products and services, by name",
            default_factory=list,
        )
        has_more: bool = SchemaField(
            description="True when more of them match than limit let through"
        )

    def __init__(self):
        super().__init__(
            id="71c36523-29cb-425c-bf87-19608522c82f",
            description=(
                "Find Xero products and services by name or code, with the code, "
                "price and account an invoice line needs."
            ),
            categories={BlockCategory.DATA},
            input_schema=XeroFindItemsBlock.Input,
            output_schema=XeroFindItemsBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={"credentials": TEST_CREDENTIALS_INPUT, "name": "project"},
            test_output=[("items", [_TEST_ITEM]), ("has_more", False)],
            test_mock={"list_items": lambda credentials: [_TEST_ITEM]},
            effect=BlockEffect.READ,
            display_name="Find Xero Products and Services",
            disabled=not XERO_OAUTH_IS_CONFIGURED,
        )

    @staticmethod
    async def list_items(credentials: XeroCredentials) -> list[XeroItem]:
        # Xero lists items whole, with no search or pages; an organisation
        # keeps a few thousand at most.
        return await XeroClient(credentials).list(
            XeroItem, "Items", {"order": "Name", "unitdp": "4"}
        )

    async def run(
        self, input_data: Input, *, credentials: XeroCredentials, **kwargs
    ) -> BlockOutput:
        items = matching(await self.list_items(credentials), input_data.name)
        yield "items", items[: input_data.limit]
        yield "has_more", len(items) > input_data.limit


class XeroFindAccountsBlock(Block):
    """Find accounts in the chart of accounts, for the codes lines are booked to."""

    class Input(BlockSchemaInput):
        credentials: XeroCredentialsInput = xero.credentials_field(
            description="Your Xero organisation"
        )
        kind: AccountKind = SchemaField(
            description=(
                "revenue: where sales lines go; expense: where bill lines go; "
                "bank: where payments go; any: every active account"
            ),
            default="revenue",
        )
        name: str = SchemaField(
            description="Part of the account's name or code; empty lists them all",
            default="",
        )

    class Output(BlockSchemaOutput):
        accounts: list[XeroAccount] = SchemaField(
            description="Matching active accounts, by code", default_factory=list
        )

    def __init__(self):
        super().__init__(
            id="34ec5c6e-7f76-48bc-a0c0-745eb3b3a515",
            description=(
                "Find accounts in a Xero organisation's chart of accounts, with the "
                "code an invoice line is booked to and its default tax rate."
            ),
            categories={BlockCategory.DATA},
            input_schema=XeroFindAccountsBlock.Input,
            output_schema=XeroFindAccountsBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={"credentials": TEST_CREDENTIALS_INPUT},
            test_output=[("accounts", [_TEST_ACCOUNT])],
            test_mock={"find_accounts": lambda credentials, params: [_TEST_ACCOUNT]},
            effect=BlockEffect.READ,
            display_name="Find Xero Accounts",
            disabled=not XERO_OAUTH_IS_CONFIGURED,
        )

    @staticmethod
    async def find_accounts(
        credentials: XeroCredentials, params: dict[str, str]
    ) -> list[XeroAccount]:
        return await XeroClient(credentials).list(XeroAccount, "Accounts", params)

    async def run(
        self, input_data: Input, *, credentials: XeroCredentials, **kwargs
    ) -> BlockOutput:
        accounts = await self.find_accounts(
            credentials, account_params(input_data.kind)
        )
        yield "accounts", matching(accounts, input_data.name)


def account_params(kind: AccountKind) -> dict[str, str]:
    where = ['Status=="ACTIVE"']
    if kind == "revenue":
        where.append('Class=="REVENUE"')
    elif kind == "expense":
        where.append('Class=="EXPENSE"')
    elif kind == "bank":
        where.append('Type=="BANK"')
    return {"where": " AND ".join(where), "order": "Code"}


class XeroFindTaxRatesBlock(Block):
    """Find the tax rates a line can name by tax type."""

    class Input(BlockSchemaInput):
        credentials: XeroCredentialsInput = xero.credentials_field(
            description="Your Xero organisation"
        )
        use: TaxRateUse = SchemaField(
            description="sales: rates for invoice lines; purchases: rates for "
            "bill lines; any: every active rate",
            default="sales",
        )

    class Output(BlockSchemaOutput):
        tax_rates: list[XeroTaxRate] = SchemaField(
            description="Active tax rates", default_factory=list
        )

    def __init__(self):
        super().__init__(
            id="a97672ba-f9c3-4cc4-90ac-b99932051e0b",
            description=(
                "Find a Xero organisation's tax rates, with the tax type an "
                "invoice line names and the rate in percent."
            ),
            categories={BlockCategory.DATA},
            input_schema=XeroFindTaxRatesBlock.Input,
            output_schema=XeroFindTaxRatesBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={"credentials": TEST_CREDENTIALS_INPUT},
            test_output=[("tax_rates", [_TEST_TAX_RATE])],
            test_mock={"list_tax_rates": lambda credentials: [_TEST_TAX_RATE]},
            effect=BlockEffect.READ,
            display_name="Find Xero Tax Rates",
            disabled=not XERO_OAUTH_IS_CONFIGURED,
        )

    @staticmethod
    async def list_tax_rates(credentials: XeroCredentials) -> list[XeroTaxRate]:
        return await XeroClient(credentials).list(
            XeroTaxRate, "TaxRates", {"where": 'Status=="ACTIVE"', "order": "Name"}
        )

    async def run(
        self, input_data: Input, *, credentials: XeroCredentials, **kwargs
    ) -> BlockOutput:
        rates = await self.list_tax_rates(credentials)
        yield "tax_rates", [
            rate
            for rate in rates
            if input_data.use == "any"
            or (rate.for_sales if input_data.use == "sales" else rate.for_purchases)
        ]


def matching(records: list[Named], text: str) -> list[Named]:
    """Records whose name or code holds `text`, whatever the case."""
    needle = text.strip().lower()
    if not needle:
        return records
    return [
        record
        for record in records
        if needle in record.name.lower() or needle in record.code.lower()
    ]
