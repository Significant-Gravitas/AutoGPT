"""Look up the customers, vendors and products or services other blocks need by id."""

import logging
from typing import TypeVar

from backend.blocks._person import PersonUse
from backend.blocks.quickbooks._api import (
    QuickBooksClient,
    QuickBooksCustomer,
    QuickBooksItem,
    QuickBooksVendor,
)
from backend.blocks.quickbooks._config import (
    QUICKBOOKS_OAUTH_IS_CONFIGURED,
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    QuickBooksCredentials,
    QuickBooksCredentialsInput,
    quickbooks,
)
from backend.blocks.quickbooks._query import contains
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

logger = logging.getLogger(__name__)

_TEST_CUSTOMER = QuickBooksCustomer(
    id="24",
    display_name="Sonnenschein Family Store",
    company_name="Sonnenschein Family Store",
    email="Familiystore@intuit.com",
    phone="(650) 557-8463",
    balance=362.07,
)
_TEST_VENDOR = QuickBooksVendor(
    id="41",
    display_name="Hicks Hardware",
    company_name="Hicks Hardware",
    email="hicks@example.com",
    balance=102.50,
)
_TEST_ITEM = QuickBooksItem(
    id="5",
    name="Rock Fountain",
    description="Rock Fountain",
    type="Inventory",
    unit_price=275.0,
)


class QuickBooksFindCustomersBlock(Block):
    """Find customers by name or email, for their ids and open balances."""

    person_use = PersonUse.NOTHING_OF_THEIRS

    class Input(BlockSchemaInput):
        credentials: QuickBooksCredentialsInput = quickbooks.credentials_field(
            description="Your QuickBooks company"
        )
        name: str = SchemaField(
            description="Part of the customer's display name; empty lists them all",
            default="",
        )
        email: str = SchemaField(
            description=(
                "Only the customer whose email is exactly this; one with "
                "several addresses matches any of them"
            ),
            default="",
        )
        limit: int = SchemaField(
            description="Most customers to return", default=25, ge=1, le=MAX_CONTACTS
        )

    class Output(BlockSchemaOutput):
        customers: list[QuickBooksCustomer] = SchemaField(
            description="Matching customers, by name", default_factory=list
        )

    def __init__(self):
        super().__init__(
            id="66fa36f3-71df-42d3-811c-41bcbdf246c6",
            description=(
                "Find QuickBooks Online customers by name or email, with the id the "
                "invoice and payment blocks need and what each one owes."
            ),
            categories={BlockCategory.CRM, BlockCategory.DATA},
            input_schema=QuickBooksFindCustomersBlock.Input,
            output_schema=QuickBooksFindCustomersBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={"credentials": TEST_CREDENTIALS_INPUT, "name": "Sonnenschein"},
            test_output=[("customers", [_TEST_CUSTOMER])],
            test_mock={
                "find_customers": lambda credentials, where, limit: [_TEST_CUSTOMER]
            },
            effect=BlockEffect.READ,
            display_name="Find QuickBooks Customers",
            disabled=not QUICKBOOKS_OAUTH_IS_CONFIGURED,
        )

    @staticmethod
    async def find_customers(
        credentials: QuickBooksCredentials, where: list[str], limit: int
    ) -> list[QuickBooksCustomer]:
        return await QuickBooksClient(credentials).query(
            QuickBooksCustomer, "Customer", where, "DisplayName", limit
        )

    async def run(
        self, input_data: Input, *, credentials: QuickBooksCredentials, **kwargs
    ) -> BlockOutput:
        by_name = contains("DisplayName", input_data.name)
        email = input_data.email.strip().lower()
        if not email:
            yield "customers", await self.find_customers(
                credentials, by_name, input_data.limit
            )
            return
        customers = await self.find_customers(credentials, by_name, MAX_CONTACTS)
        yield "customers", with_email(
            customers, email, input_data.limit, "customer", kwargs.get("user_id")
        )


class QuickBooksFindVendorsBlock(Block):
    """Find vendors (suppliers) by name or email, for their ids and open balances."""

    person_use = PersonUse.NOTHING_OF_THEIRS

    class Input(BlockSchemaInput):
        credentials: QuickBooksCredentialsInput = quickbooks.credentials_field(
            description="Your QuickBooks company"
        )
        name: str = SchemaField(
            description="Part of the vendor's display name; empty lists them all",
            default="",
        )
        email: str = SchemaField(
            description=(
                "Only the vendor whose email is exactly this; one with "
                "several addresses matches any of them"
            ),
            default="",
        )
        limit: int = SchemaField(
            description="Most vendors to return", default=25, ge=1, le=MAX_CONTACTS
        )

    class Output(BlockSchemaOutput):
        vendors: list[QuickBooksVendor] = SchemaField(
            description="Matching vendors, by name", default_factory=list
        )

    def __init__(self):
        super().__init__(
            id="ad498fec-68ae-4f6f-9ede-526326e9ca4a",
            description=(
                "Find QuickBooks Online vendors (suppliers) by name or email, with "
                "the id Find QuickBooks Bills needs and what is owed to each."
            ),
            categories={BlockCategory.CRM, BlockCategory.DATA},
            input_schema=QuickBooksFindVendorsBlock.Input,
            output_schema=QuickBooksFindVendorsBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={"credentials": TEST_CREDENTIALS_INPUT, "name": "Hicks"},
            test_output=[("vendors", [_TEST_VENDOR])],
            test_mock={
                "find_vendors": lambda credentials, where, limit: [_TEST_VENDOR]
            },
            effect=BlockEffect.READ,
            display_name="Find QuickBooks Vendors",
            disabled=not QUICKBOOKS_OAUTH_IS_CONFIGURED,
        )

    @staticmethod
    async def find_vendors(
        credentials: QuickBooksCredentials, where: list[str], limit: int
    ) -> list[QuickBooksVendor]:
        return await QuickBooksClient(credentials).query(
            QuickBooksVendor, "Vendor", where, "DisplayName", limit
        )

    async def run(
        self, input_data: Input, *, credentials: QuickBooksCredentials, **kwargs
    ) -> BlockOutput:
        by_name = contains("DisplayName", input_data.name)
        email = input_data.email.strip().lower()
        if not email:
            yield "vendors", await self.find_vendors(
                credentials, by_name, input_data.limit
            )
            return
        vendors = await self.find_vendors(credentials, by_name, MAX_CONTACTS)
        yield "vendors", with_email(
            vendors, email, input_data.limit, "vendor", kwargs.get("user_id")
        )


class QuickBooksFindItemsBlock(Block):
    """Find the products and services an invoice line can bill."""

    person_use = PersonUse.NOTHING_OF_THEIRS

    class Input(BlockSchemaInput):
        credentials: QuickBooksCredentialsInput = quickbooks.credentials_field(
            description="Your QuickBooks company"
        )
        name: str = SchemaField(
            description="Part of the product or service name; empty lists them all",
            default="",
        )
        limit: int = SchemaField(
            description="Most products and services to return",
            default=25,
            ge=1,
            le=MAX_CONTACTS,
        )

    class Output(BlockSchemaOutput):
        items: list[QuickBooksItem] = SchemaField(
            description="Matching products and services, by name", default_factory=list
        )

    def __init__(self):
        super().__init__(
            id="dac4ab96-9ba4-479b-9f5c-eb5c4913ad55",
            description=(
                "Find QuickBooks Online products and services by name, with the id "
                "and price an invoice line needs."
            ),
            categories={BlockCategory.DATA},
            input_schema=QuickBooksFindItemsBlock.Input,
            output_schema=QuickBooksFindItemsBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={"credentials": TEST_CREDENTIALS_INPUT, "name": "Fountain"},
            test_output=[("items", [_TEST_ITEM])],
            test_mock={"find_items": lambda credentials, where, limit: [_TEST_ITEM]},
            effect=BlockEffect.READ,
            display_name="Find QuickBooks Products and Services",
            disabled=not QUICKBOOKS_OAUTH_IS_CONFIGURED,
        )

    @staticmethod
    async def find_items(
        credentials: QuickBooksCredentials, where: list[str], limit: int
    ) -> list[QuickBooksItem]:
        return await QuickBooksClient(credentials).query(
            QuickBooksItem, "Item", where, "Name", limit
        )

    async def run(
        self, input_data: Input, *, credentials: QuickBooksCredentials, **kwargs
    ) -> BlockOutput:
        where = item_filters(input_data.name)
        yield "items", await self.find_items(credentials, where, input_data.limit)


Contact = TypeVar("Contact", QuickBooksCustomer, QuickBooksVendor)


def with_email(
    contacts: list[Contact], email: str, limit: int, kind: str, user_id: str | None
) -> list[Contact]:
    # QuickBooks may refuse a filter on an email, so it is matched here. Its
    # email field can hold several addresses, separated by commas.
    matches = [
        contact
        for contact in contacts
        if email in (part.strip().lower() for part in contact.email.split(","))
    ]
    if not matches and len(contacts) == MAX_CONTACTS:
        logger.warning(
            "QuickBooks email search reached its contact cap",
            extra={"user_id": user_id, "cap": MAX_CONTACTS, "kind": kind},
        )
        raise ValueError(
            f"No {kind} has that email among the first {MAX_CONTACTS:,} found by "
            f"name. Add part of the {kind}'s name to narrow the search."
        )
    return matches[:limit]


def item_filters(name: str) -> list[str]:
    # A category can't go on an invoice line, and a bundle isn't sent as one.
    return [*contains("Name", name), "Type IN ('Inventory', 'NonInventory', 'Service')"]
