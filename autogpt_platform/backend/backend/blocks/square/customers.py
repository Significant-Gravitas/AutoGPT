"""Find and add Square customers."""

from datetime import datetime, timedelta

from pydantic import BaseModel, field_validator, model_validator

from backend.sdk import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
    SchemaField,
)

from ._api import SquareAPI, SquareError
from ._config import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    SquareCredentials,
    SquareCredentialsInput,
    square_credentials_field,
)
from ._customers import (
    SquareCustomer,
    contact_filters,
    contact_key,
    differences,
    digits,
    every_match,
    search_customers,
)
from ._dates import utc_now
from ._paging import Page, PageInput, PageOutput, paging_outputs, scan

TEST_CUSTOMER = SquareCustomer(
    id="JDKYHBWT1D4F8MFH63DBMEN8Y4",
    given_name="Sam",
    family_name="Patel",
    email_address="sam@example.com",
    phone_number="+15550100100",
    created_at="2026-11-02T15:04:05Z",
)


class SquareFindCustomersBlock(Block):
    """Find customers by name, email or phone."""

    class Input(PageInput):
        name: str = SchemaField(
            default="",
            description=(
                "All or part of a person's or company's name. Square can't search "
                "by name, so each run looks through up to 2,000 customers. While "
                "has_more is true there may be more matches, even if none came "
                "back: run it again with next_cursor"
            ),
        )
        email: str = SchemaField(default="", description="All or part of an email")
        phone: str = SchemaField(
            default="", description="A phone number, or some of its digits in a row"
        )

        @field_validator("phone")
        @classmethod
        def _phone_has_digits(cls, value: str) -> str:
            if value.strip() and not digits(value):
                raise ValueError("Give at least some digits of the phone number.")
            return value

    class Output(PageOutput):
        customers: list[SquareCustomer] = SchemaField(
            description="Customers matching everything given"
        )
        customer_id: str = SchemaField(
            description="The ID when exactly one customer matches", default=""
        )

    def __init__(self):
        super().__init__(
            id="d036b56c-a4bf-4e1f-954a-9417240924b4",
            description=(
                "Find a Square business's customers by name, email or phone, or "
                "list them all. A customer added in the last minute may not show "
                "up yet."
            ),
            categories={BlockCategory.CRM},
            input_schema=SquareFindCustomersBlock.Input,
            output_schema=SquareFindCustomersBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={"credentials": TEST_CREDENTIALS_INPUT, "name": "Patel"},
            test_output=[
                ("customers", [TEST_CUSTOMER]),
                ("customer_id", TEST_CUSTOMER.id),
                ("has_more", False),
            ],
            test_mock={
                "find_customers": lambda credentials, data: Page(
                    records=[TEST_CUSTOMER]
                )
            },
            effect=BlockEffect.READ,
            display_name="Find Square Customers",
        )

    @staticmethod
    async def find_customers(
        credentials: SquareCredentials, data: Input
    ) -> Page[SquareCustomer]:
        api = SquareAPI(credentials)
        filters = contact_filters(data.email.strip(), data.phone.strip())
        # Square can't search by name, so names are matched here.
        words = data.name.casefold().split()

        async def fetch(cursor: str, limit: int) -> Page[SquareCustomer]:
            return await search_customers(api, filters, cursor, limit)

        return await scan(
            fetch,
            data.page_size,
            data.cursor,
            (lambda customer: customer.named(words)) if words else None,
        )

    async def run(
        self, input_data: Input, *, credentials: SquareCredentials, **kwargs
    ) -> BlockOutput:
        found = await self.find_customers(credentials, input_data)
        yield "customers", found.records
        if len(found.records) == 1 and not (input_data.cursor or found.cursor):
            yield "customer_id", found.records[0].id
        async for output in paging_outputs(found):
            yield output


class NewCustomer(BaseModel):
    customer: SquareCustomer
    created: bool


class SquareCreateCustomerBlock(Block):
    """Add a customer, unless they are already there."""

    class Input(BlockSchemaInput):
        credentials: SquareCredentialsInput = square_credentials_field()
        first_name: str = SchemaField(default="", description="First name")
        last_name: str = SchemaField(default="", description="Last name")
        company_name: str = SchemaField(default="", description="Company name")
        email: str = SchemaField(
            default="",
            description="Email address; Square needs one to email them an invoice",
        )
        phone: str = SchemaField(default="", description="Phone number")

        @model_validator(mode="after")
        def _reachable(self):
            # Without either there is nothing to recognise an existing customer by.
            if not (self.email.strip() or self.phone.strip()):
                raise ValueError("Give the customer's email or phone number.")
            if self.phone.strip() and not 9 <= len(digits(self.phone)) <= 16:
                raise ValueError("Give the whole phone number, with its area code.")
            return self

    class Output(BlockSchemaOutput):
        customer_id: str = SchemaField(description="ID of the customer")
        created: bool = SchemaField(
            description=(
                "False when a customer with this email or phone already existed "
                "and was returned instead of adding a duplicate. Two runs within "
                "seconds of each other can both say true for one customer"
            )
        )
        customer: SquareCustomer = SchemaField(description="The customer in Square")
        not_saved: list[str] = SchemaField(
            description=(
                "For an existing customer, the details given that differ from "
                "their record, which was left as it is, e.g. 'phone'. If it has "
                "'email', Square sends invoices to the address already on record"
            ),
            default_factory=list,
        )

    def __init__(self):
        super().__init__(
            id="e0f2d26a-c9c0-42f2-b84c-c70ecd83c1e8",
            description=(
                "Add a customer to Square. It first looks for one with the same "
                "email or phone, and returns that one, unchanged, instead of "
                "adding a duplicate."
            ),
            categories={BlockCategory.CRM},
            input_schema=SquareCreateCustomerBlock.Input,
            output_schema=SquareCreateCustomerBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "first_name": "Sam",
                "last_name": "Patel",
                "email": "sam@example.com",
            },
            test_output=[
                ("customer_id", TEST_CUSTOMER.id),
                ("created", True),
                ("customer", TEST_CUSTOMER),
            ],
            test_mock={
                "find_existing": lambda credentials, email, phone: None,
                "create": lambda credentials, details: NewCustomer(
                    customer=TEST_CUSTOMER, created=True
                ),
            },
            effect=BlockEffect.EXTERNAL_JUDGED,
            display_name="Create Square Customer",
        )

    @staticmethod
    async def find_existing(
        credentials: SquareCredentials, email: str, phone: str
    ) -> SquareCustomer | None:
        api = SquareAPI(credentials)
        by_email: dict[str, SquareCustomer] = {}
        by_phone: dict[str, SquareCustomer] = {}
        # One search each, since Square joins filters with AND.
        if email:
            found = await every_match(api, contact_filters(email, ""))
            by_email = {c.id: c for c in found if c.has_email(email)}
        if phone:
            found = await every_match(api, contact_filters("", phone))
            by_phone = {c.id: c for c in found if c.has_phone(phone)}
        # People in one household or office can share a phone or email, so the
        # customer with both is the one meant.
        both = [customer for id, customer in by_email.items() if id in by_phone]
        same = both or list({**by_email, **by_phone}.values())
        if len(same) > 1:
            raise SquareError(
                f"Square has {len(same)} customers with this email or phone. Find "
                "the right one with Find Square Customers and use their ID.",
                409,
            )
        return same[0] if same else None

    @staticmethod
    async def create(
        credentials: SquareCredentials, details: dict[str, str]
    ) -> NewCustomer:
        started = utc_now()
        try:
            reply = await SquareAPI(credentials).write(
                _CustomerReply,
                "/v2/customers",
                details,
                contact_key(credentials, details, started),
            )
        except SquareError as e:
            if e.code != "IDEMPOTENCY_KEY_REUSED":
                raise
            raise SquareError(
                "A customer with this email or phone was added to Square within "
                "the last hour, with different details, and Square does not list "
                "them yet. Wait a minute, then run this again to get them.",
                409,
                e.code,
            ) from e
        # Square answers a repeated key with the customer it made before. The
        # allowance is for its clock running behind ours.
        added = reply.customer.created_at
        created = not added or (
            datetime.fromisoformat(added) >= started - timedelta(seconds=5)
        )
        return NewCustomer(customer=reply.customer, created=created)

    async def run(
        self, input_data: Input, *, credentials: SquareCredentials, **kwargs
    ) -> BlockOutput:
        details = _details(input_data)
        email, phone = input_data.email.strip(), input_data.phone.strip()
        existing = await self.find_existing(credentials, email, phone)
        if existing:
            result = NewCustomer(customer=existing, created=False)
        else:
            result = await self.create(credentials, details)
        yield "customer_id", result.customer.id
        yield "created", result.created
        yield "customer", result.customer
        if not result.created and (not_saved := differences(details, result.customer)):
            yield "not_saved", not_saved


class _CustomerReply(BaseModel):
    customer: SquareCustomer


def _details(data: SquareCreateCustomerBlock.Input) -> dict[str, str]:
    details = {
        "given_name": data.first_name.strip(),
        "family_name": data.last_name.strip(),
        "company_name": data.company_name.strip(),
        # One spelling, because Square refuses a repeated key with a changed body.
        "email_address": data.email.strip().lower(),
        "phone_number": data.phone.strip(),
    }
    return {field: value for field, value in details.items() if value}
