"""Find and add Clover customers."""

from pydantic import field_validator, model_validator

from backend.blocks._person import PersonUse
from backend.sdk import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
    SchemaField,
)

from ._api import CloverAPI
from ._config import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    CloverCredentials,
    CloverCredentialsInput,
    clover_credentials_field,
)
from ._customers import (
    BATCH_SIZE,
    EXPAND,
    CloverCustomer,
    CustomerRecord,
    NewCustomer,
    differences,
    digits,
    find_same,
    list_customers,
)
from ._paging import (
    MAX_SCAN_PAGES,
    OffsetPageInput,
    Page,
    PageOutput,
    paging_outputs,
    scan,
)
from ._regions import country_codes

TEST_CUSTOMER = CloverCustomer(
    id="KZ4R8JD2M9A1E",
    first_name="Sam",
    last_name="Patel",
    emails=["sam@example.com"],
    phones=["5550100100"],
)


class CloverFindCustomersBlock(Block):
    """Find customers by name, email or phone."""

    person_use = PersonUse.CANT_TELL

    class Input(OffsetPageInput):
        name: str = SchemaField(
            default="", description="All or part of a person's or company's name"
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
        customers: list[CloverCustomer] = SchemaField(
            description="Customers matching everything given"
        )
        customer_id: str = SchemaField(
            description="The ID when exactly one customer matches", default=""
        )

    def __init__(self):
        super().__init__(
            id="a6708965-da36-4d84-b746-edc5f12975af",
            description=(
                "Find a Clover business's customers by name, email or phone, or "
                f"list them all. A search looks through {BATCH_SIZE * MAX_SCAN_PAGES:,} "
                "customers at a time: if it finds nobody but has_more is true, run "
                "it again with next_cursor."
            ),
            categories={BlockCategory.CRM},
            input_schema=CloverFindCustomersBlock.Input,
            output_schema=CloverFindCustomersBlock.Output,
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
            display_name="Find Clover Customers",
        )

    @staticmethod
    async def find_customers(
        credentials: CloverCredentials, data: Input
    ) -> Page[CloverCustomer]:
        api = CloverAPI(credentials)

        async def fetch(offset: int, limit: int) -> list[CloverCustomer]:
            return await list_customers(api, offset, limit)

        def matches(customer: CloverCustomer) -> bool:
            return customer.matches(
                data.name, data.email, data.phone, api.country_codes
            )

        searching = any(part.strip() for part in (data.name, data.email, data.phone))
        return await scan(
            fetch,
            data.page_size,
            data.offset,
            matches if searching else None,
            BATCH_SIZE,
        )

    async def run(
        self, input_data: Input, *, credentials: CloverCredentials, **kwargs
    ) -> BlockOutput:
        found = await self.find_customers(credentials, input_data)
        yield "customers", found.records
        only_page = not input_data.offset and found.next_offset is None
        if only_page and len(found.records) == 1:
            yield "customer_id", found.records[0].id
        async for output in paging_outputs(found.next_offset):
            yield output


class CloverCreateCustomerBlock(Block):
    """Add a customer, unless they are already there."""

    person_use = PersonUse.CANT_TELL

    class Input(BlockSchemaInput):
        credentials: CloverCredentialsInput = clover_credentials_field()
        first_name: str = SchemaField(
            default="", description="First name", max_length=64
        )
        last_name: str = SchemaField(default="", description="Last name", max_length=64)
        company_name: str = SchemaField(
            default="", description="The customer's company, if any", max_length=127
        )
        email: str = SchemaField(default="", description="Email address")
        phone: str = SchemaField(default="", description="Phone number")

        @model_validator(mode="after")
        def _recognisable(self):
            # Without either there is nothing to recognise an existing customer by.
            if not (self.email.strip() or self.phone.strip()):
                raise ValueError("Give the customer's email or phone number.")
            if self.phone.strip() and not 9 <= len(digits(self.phone)) <= 16:
                raise ValueError("Give the whole phone number, with its area code.")
            return self

        def names(self) -> dict[str, str]:
            return {
                "first_name": self.first_name.strip(),
                "last_name": self.last_name.strip(),
                "company_name": self.company_name.strip(),
            }

    class Output(BlockSchemaOutput):
        customer_id: str = SchemaField(description="ID of the customer")
        created: bool = SchemaField(
            description=(
                "False when a customer with this email or phone already existed "
                "and was returned instead of adding a duplicate"
            )
        )
        customer: CloverCustomer = SchemaField(description="The customer in Clover")
        not_saved: list[str] = SchemaField(
            description=(
                "The details given that are not on the customer's record, e.g. "
                "'phone'. An existing customer's record is left as it is"
            ),
            default_factory=list,
        )
        may_be_duplicate: bool = SchemaField(
            description=(
                "True when the business has too many customers to compare them "
                "all, so another one with this email or phone may exist. False for "
                "one found by both"
            ),
            default=False,
        )

    def __init__(self):
        super().__init__(
            id="88bae28b-c0af-49fb-8c3c-b0062aabdd01",
            description=(
                "Add a customer to Clover. It first looks for one with the same "
                "email or phone, and returns that one, unchanged, instead of "
                "adding a duplicate. Two runs at the same moment can still add "
                "the customer twice."
            ),
            categories={BlockCategory.CRM},
            input_schema=CloverCreateCustomerBlock.Input,
            output_schema=CloverCreateCustomerBlock.Output,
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
                ("may_be_duplicate", False),
            ],
            test_mock={
                "find_or_create": lambda credentials, data: NewCustomer(
                    customer=TEST_CUSTOMER, created=True
                )
            },
            effect=BlockEffect.EXTERNAL_JUDGED,
            display_name="Create Clover Customer",
        )

    @staticmethod
    async def find_or_create(
        credentials: CloverCredentials, data: Input
    ) -> NewCustomer:
        api = CloverAPI(credentials)
        email, phone = data.email.strip(), data.phone.strip()
        existing, checked_all = await find_same(api, email, phone)
        if existing:
            return NewCustomer(
                customer=existing, created=False, checked_all=checked_all
            )
        names = data.names()
        body: dict[str, object] = {
            "firstName": names["first_name"],
            "lastName": names["last_name"],
        }
        if email:
            body["emailAddresses"] = [{"emailAddress": email}]
        if phone:
            body["phoneNumbers"] = [{"phoneNumber": phone}]
        if names["company_name"]:
            body["metadata"] = {"businessName": names["company_name"]}
        record = await api.write(
            CustomerRecord,
            "/customers",
            {field: value for field, value in body.items() if value},
            [EXPAND],
            advice="Check that the email address and phone number are real ones.",
        )
        return NewCustomer(
            customer=CloverCustomer.from_record(record),
            created=True,
            checked_all=checked_all,
        )

    async def run(
        self, input_data: Input, *, credentials: CloverCredentials, **kwargs
    ) -> BlockOutput:
        result = await self.find_or_create(credentials, input_data)
        yield "customer_id", result.customer.id
        yield "created", result.created
        yield "customer", result.customer
        if not_saved := differences(
            input_data.names(),
            input_data.email.strip(),
            input_data.phone.strip(),
            result.customer,
            country_codes(credentials),
        ):
            yield "not_saved", not_saved
        yield "may_be_duplicate", not result.checked_all
