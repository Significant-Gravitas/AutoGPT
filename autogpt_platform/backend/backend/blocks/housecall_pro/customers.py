"""Find and add Housecall Pro customers and their service addresses."""

import re

from pydantic import BaseModel, field_validator, model_validator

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

from ._api import HousecallProAPI, HousecallProError, path_id
from ._config import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    HousecallProCredentials,
    HousecallProCredentialsInput,
    housecall_pro_credentials_field,
)
from ._paging import (
    MAX_PAGE_SIZE,
    Listing,
    ListInput,
    ListOutput,
    Page,
    page_of,
    paging_outputs,
)
from ._records import (
    AddressRecord,
    CustomerRecord,
    HousecallProCustomer,
    ServiceAddress,
)

CUSTOMERS_URL = "/customers"
# How far one search for a duplicate reads before it says it can't be sure.
MAX_SEARCH_PAGES = 10
# How many pages of all customers one run reads for a home or work number.
MAX_SCAN_PAGES = 50

_TEST_CUSTOMER = HousecallProCustomer(
    id="cus_1",
    name="Sam Patel",
    email="sam@example.com",
    mobile_phone="9185550100",
    addresses=[
        ServiceAddress(
            id="adr_1",
            type="service",
            address="123 Main St, Tulsa, OK 74103",
            street="123 Main St",
            city="Tulsa",
            state="OK",
            zip_code="74103",
            country="US",
        )
    ],
)


def not_blank(value: str) -> str:
    if not value.strip():
        raise ValueError("Must not be blank.")
    return value


class _Customers(Listing):
    customers: list[CustomerRecord]


class HousecallProFindCustomersBlock(Block):
    """Find customers by name, email, mobile number or address."""

    person_use = PersonUse.CANT_TELL

    class Input(ListInput):
        search: str = SchemaField(
            description="Name, email, mobile number or address to look for",
            min_length=1,
        )

        _search_not_blank = field_validator("search")(not_blank)

    class Output(ListOutput):
        customers: list[HousecallProCustomer] = SchemaField(
            description="Matching customers, with contact details and addresses"
        )
        customer_id: str = SchemaField(
            description="The ID, when exactly one customer matches"
        )

    def __init__(self):
        super().__init__(
            id="f3c511d6-c168-4615-a7ae-a5e94c292f5d",
            description=(
                "Find Housecall Pro customers by name, email, mobile number or "
                "address, most recently added first. Shows their contact "
                "details, their addresses, and whether they are marked as do "
                "not service."
            ),
            categories={BlockCategory.CRM},
            input_schema=HousecallProFindCustomersBlock.Input,
            output_schema=HousecallProFindCustomersBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={"credentials": TEST_CREDENTIALS_INPUT, "search": "Patel"},
            test_output=[
                ("customers", [_TEST_CUSTOMER]),
                ("customer_id", _TEST_CUSTOMER.id),
                ("total_count", 1),
                ("has_more", False),
            ],
            test_mock={
                "find_customers": lambda *args: Page(rows=[_TEST_CUSTOMER], total=1)
            },
            effect=BlockEffect.READ,
            display_name="Find Housecall Pro Customers",
        )

    @staticmethod
    async def find_customers(
        credentials: HousecallProCredentials, input_data: Input
    ) -> Page[HousecallProCustomer]:
        found = await HousecallProAPI(credentials).get(
            _Customers,
            CUSTOMERS_URL,
            {
                **input_data.paging(),
                "q": _search_term(input_data.search),
                "expand[]": ["do_not_service"],
            },
        )
        rows = [record.customer() for record in found.customers]
        return page_of(rows, found, input_data.page)

    async def run(
        self, input_data: Input, *, credentials: HousecallProCredentials, **kwargs
    ) -> BlockOutput:
        found = await self.find_customers(credentials, input_data)
        yield "customers", found.rows
        if found.total == 1 and len(found.rows) == 1:
            yield "customer_id", found.rows[0].id
        async for output in paging_outputs(found):
            yield output


class SavedCustomer(BaseModel):
    customer: HousecallProCustomer
    created: bool
    address_id: str = ""
    checked_all: bool = True


class HousecallProCreateCustomerBlock(Block):
    """Add a customer with a service address, unless they are already there."""

    person_use = PersonUse.CANT_TELL

    class Input(BlockSchemaInput):
        credentials: HousecallProCredentialsInput = housecall_pro_credentials_field()
        first_name: str = SchemaField(
            default="", description="First name", advanced=False
        )
        last_name: str = SchemaField(
            default="", description="Last name", advanced=False
        )
        company: str = SchemaField(
            default="", description="Company name, for a business", advanced=False
        )
        email: str = SchemaField(
            default="", description="Email address", advanced=False
        )
        phone: str = SchemaField(
            default="",
            description="Phone number, saved as their mobile number",
            advanced=False,
        )
        street: str = SchemaField(
            default="",
            description="Street of the service address, such as 123 Main St",
            advanced=False,
        )
        unit: str = SchemaField(
            default="", description="Apartment, unit or suite", advanced=False
        )
        city: str = SchemaField(default="", description="City", advanced=False)
        state: str = SchemaField(
            default="", description="State or province, such as OK", advanced=False
        )
        zip_code: str = SchemaField(
            default="", description="ZIP or postal code", advanced=False
        )
        country: str = SchemaField(
            default="US", description="Two-letter country code, such as US or CA"
        )

        @model_validator(mode="after")
        def _enough_to_save(self):
            names = (self.first_name, self.last_name, self.company)
            if not any(name.strip() for name in names):
                raise ValueError("Give the customer's name or company name.")
            email, phone = self.email.strip(), self.phone.strip()
            if not (email or phone):
                raise ValueError("Give the customer's email or phone number.")
            if email and "@" not in email:
                raise ValueError("That is not an email address.")
            if phone and len(_digits(phone)) < 7:
                raise ValueError("That is not a whole phone number.")
            place = (self.street, self.city, self.state, self.zip_code)
            given = [part for part in (*place, self.unit) if part.strip()]
            if given and not all(part.strip() for part in (*place, self.country)):
                raise ValueError(
                    "Housecall Pro needs the whole address: street, city, state, "
                    "ZIP code and country."
                )
            return self

        def address(self) -> dict[str, str]:
            """The address as Housecall Pro takes it; empty when none is given."""
            if not self.street.strip():
                return {}
            address = {
                "street": self.street,
                "street_line_2": self.unit,
                "city": self.city,
                "state": self.state,
                "zip": self.zip_code,
                "country": self.country,
            }
            return {k: value.strip() for k, value in address.items() if value.strip()}

        def new_customer(self) -> dict[str, object]:
            fields = {
                "first_name": self.first_name,
                "last_name": self.last_name,
                "company": self.company,
                "email": self.email,
                "mobile_number": self.phone,
            }
            customer: dict[str, object] = {
                key: value.strip() for key, value in fields.items() if value.strip()
            }
            if address := self.address():
                customer["addresses"] = [address]
            return customer

    class Output(BlockSchemaOutput):
        customer_id: str = SchemaField(description="ID of the customer")
        created: bool = SchemaField(
            description=(
                "False when a customer with this email or phone was already "
                "there, and was returned instead of adding a duplicate"
            )
        )
        address_id: str = SchemaField(
            description=(
                "ID of the service address given, for Create Housecall Pro Job. "
                "Left out when no address is given or Housecall Pro returns none"
            )
        )
        customer: HousecallProCustomer = SchemaField(
            description="The customer as Housecall Pro has them"
        )
        may_be_duplicate: bool = SchemaField(
            description=(
                "True when there are too many customers to compare them all, so "
                "another one with this as their home or work number may exist"
            )
        )

    def __init__(self):
        super().__init__(
            id="6e8568d0-c820-4ee0-ae00-7a751750f7bf",
            description=(
                "Add a customer to Housecall Pro, with a service address. It "
                "first looks for a customer with the same email or phone, and "
                "returns that one instead of adding a duplicate. It adds the "
                "address to them if they lack it, and leaves their name and "
                "contact details as they are. The match is on the email or "
                "phone given, which nobody has confirmed is theirs."
            ),
            categories={BlockCategory.CRM},
            input_schema=HousecallProCreateCustomerBlock.Input,
            output_schema=HousecallProCreateCustomerBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "first_name": "Sam",
                "last_name": "Patel",
                "phone": "918-555-0100",
                "street": "123 Main St",
                "city": "Tulsa",
                "state": "OK",
                "zip_code": "74103",
            },
            test_output=[
                ("customer_id", _TEST_CUSTOMER.id),
                ("created", True),
                ("address_id", "adr_1"),
                ("customer", _TEST_CUSTOMER),
                ("may_be_duplicate", False),
            ],
            test_mock={
                "save_customer": lambda *args: SavedCustomer(
                    customer=_TEST_CUSTOMER, created=True, address_id="adr_1"
                )
            },
            effect=BlockEffect.EXTERNAL_JUDGED,
            display_name="Create Housecall Pro Customer",
        )

    @staticmethod
    async def save_customer(
        credentials: HousecallProCredentials, input_data: Input
    ) -> SavedCustomer:
        api = HousecallProAPI(credentials)
        existing, checked_all = await _find_existing(
            api, input_data.email.strip(), input_data.phone.strip()
        )
        customer = existing or await api.write(
            CustomerRecord, "POST", CUSTOMERS_URL, input_data.new_customer()
        )
        address = input_data.address()
        place = _find_place(customer, address) if address else None
        if address and not place and not existing and len(customer.places) == 1:
            # Housecall Pro may have written the new address its own way.
            place = customer.places[0]
        if existing and address and not place:
            place = await api.write(
                AddressRecord,
                "POST",
                f"{CUSTOMERS_URL}/{path_id(existing.id)}/addresses",
                address,
            )
            customer.addresses = [*customer.places, place]
        return SavedCustomer(
            customer=customer.customer(),
            created=existing is None,
            address_id=place.id if place else "",
            checked_all=checked_all,
        )

    async def run(
        self, input_data: Input, *, credentials: HousecallProCredentials, **kwargs
    ) -> BlockOutput:
        saved = await self.save_customer(credentials, input_data)
        yield "customer_id", saved.customer.id
        yield "created", saved.created
        if saved.address_id:
            yield "address_id", saved.address_id
        yield "customer", saved.customer
        yield "may_be_duplicate", not saved.checked_all


async def _find_existing(
    api: HousecallProAPI, email: str, phone: str
) -> tuple[CustomerRecord | None, bool]:
    """The customer with this email or phone, and whether everyone was checked."""
    # Nothing says how soon a new customer is searchable, so the latest ones
    # are read beside the searches. The search covers mobile numbers only, in
    # a format nobody documents, so a phone also goes out as bare digits.
    latest = await _customers_page(api, "", 1)
    records = latest.customers
    for term in dict.fromkeys(t for t in (email, phone, _digits(phone)) if t):
        records += await _search_all(api, term)
    checked_all = True
    if phone and not any(_same_number(phone, r.mobile_number) for r in records):
        # The searches found every mobile number. Only reading the customers finds
        # a home or work number, and whether several share it.
        for page in range(2, min(latest.total_pages, MAX_SCAN_PAGES) + 1):
            records += (await _customers_page(api, "", page)).customers
        checked_all = latest.total_pages <= MAX_SCAN_PAGES
        if not checked_all and any(_same_phone(phone, r) for r in records):
            # Someone not read could have this number too.
            raise _too_many_alike()
    by_email = {r.id: r for r in records if _same_email(email, r)}
    by_phone = {r.id: r for r in records if _same_phone(phone, r)}
    # People in one household or office can share a phone or email, so the
    # customer with both is the one meant.
    both = [record for id, record in by_email.items() if id in by_phone]
    same = both or list({**by_email, **by_phone}.values())
    if len(same) > 1:
        raise HousecallProError(
            f"Housecall Pro has {len(same)} customers with this email or phone. "
            "Pick the right one with Find Housecall Pro Customers.",
            422,
        )
    return (same[0] if same else None), checked_all


async def _search_all(api: HousecallProAPI, term: str) -> list[CustomerRecord]:
    records: list[CustomerRecord] = []
    for page in range(1, MAX_SEARCH_PAGES + 1):
        found = await _customers_page(api, term, page)
        records += found.customers
        if page >= found.total_pages:
            return records
    raise _too_many_alike()


def _too_many_alike() -> HousecallProError:
    return HousecallProError(
        "Housecall Pro has too many customers to tell which one this is, so nothing "
        "was changed. Look for them with Find Housecall Pro Customers.",
        422,
    )


async def _customers_page(api: HousecallProAPI, search: str, page: int) -> _Customers:
    params: dict[str, str | list[str]] = {
        "page": str(page),
        "page_size": str(MAX_PAGE_SIZE),
        "sort_by": "created_at",
        "sort_direction": "desc",
        "expand[]": ["do_not_service"],
    }
    if search:
        params["q"] = search
    return await api.get(_Customers, CUSTOMERS_URL, params)


def _find_place(
    customer: CustomerRecord, address: dict[str, str]
) -> AddressRecord | None:
    matches = (
        place
        for place in customer.places
        if place.type != "billing"
        and place.same_place(
            address["street"],
            address.get("street_line_2", ""),
            address["city"],
            address["state"],
            address["zip"],
        )
    )
    return next(matches, None)


def _same_email(email: str, customer: CustomerRecord) -> bool:
    return bool(email) and customer.email.strip().lower() == email.lower()


def _same_phone(phone: str, customer: CustomerRecord) -> bool:
    numbers = (customer.mobile_number, customer.home_number, customer.work_number)
    return any(_same_number(phone, number) for number in numbers)


def _same_number(phone: str, other: str) -> bool:
    return bool(_digits(phone)) and _digits(phone) == _digits(other)


def _search_term(search: str) -> str:
    """The search as given, but a phone number as bare digits: Housecall Pro finds
    nothing for one with a country code."""
    looks_like_phone = re.fullmatch(r"\+?[\d\s().-]+", search.strip())
    digits = _digits(search)
    return digits if looks_like_phone and len(digits) == 10 else search.strip()


def _digits(phone: str) -> str:
    """The number without the country code of the US and Canada, so
    "+1 (918) 555-0100" is "918-555-0100". Another country's code stays."""
    digits = re.sub(r"\D", "", phone)
    return digits[1:] if len(digits) == 11 and digits.startswith("1") else digits
