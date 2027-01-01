"""Customer records, and telling whether someone already has one.

https://docs.clover.com/dev/reference/customersgetcustomers
"""

import re
from collections.abc import Collection, Iterable

from pydantic import BaseModel, Field

from ._api import CloverAPI, CloverError, Elements, Params, Record, StoredRecord, unwrap

EXPAND = ("expand", "emailAddresses,phoneNumbers,metadata")
# Clover can take long over many customers with all their details.
BATCH_SIZE = 200
MAX_CHECK_PAGES = 50
# National numbers have 9 digits in some of Clover's countries and 10 in others.
_NATIONAL_DIGITS = 9


class _Email(Record):
    email_address: str | None = None


class _Phone(Record):
    phone_number: str | None = None


class _Metadata(Record):
    business_name: str | None = None
    note: str | None = None


class CustomerRecord(StoredRecord):
    first_name: str | None = None
    last_name: str | None = None
    customer_since: int | None = None
    email_addresses: Elements[_Email] | None = None
    phone_numbers: Elements[_Phone] | None = None
    metadata: _Metadata | None = None


class CloverCustomer(BaseModel):
    id: str = Field(description="Customer ID in Clover")
    first_name: str = ""
    last_name: str = ""
    company_name: str = ""
    emails: list[str] = Field(default_factory=list)
    phones: list[str] = Field(default_factory=list)
    note: str = ""

    @classmethod
    def from_record(cls, record: CustomerRecord) -> "CloverCustomer":
        metadata = record.metadata or _Metadata()
        return cls(
            id=record.id,
            first_name=record.first_name or "",
            last_name=record.last_name or "",
            company_name=metadata.business_name or "",
            emails=[
                email.email_address
                for email in unwrap(record.email_addresses)
                if email.email_address
            ],
            phones=[
                phone.phone_number
                for phone in unwrap(record.phone_numbers)
                if phone.phone_number
            ],
            note=metadata.note or "",
        )

    def has_email(self, email: str) -> bool:
        wanted = email.strip().casefold()
        return any(saved.strip().casefold() == wanted for saved in self.emails)

    def has_phone(self, phone: str, country_codes: Collection[str]) -> bool:
        return any(same_number(phone, saved, country_codes) for saved in self.phones)

    def matches(
        self, name: str, email: str, phone: str, country_codes: Collection[str]
    ) -> bool:
        """Whether each part given is somewhere in the record."""
        names = f"{self.first_name} {self.last_name} {self.company_name}".casefold()
        return (
            all(word in names for word in name.casefold().split())
            and _within(email.strip().casefold(), [e.casefold() for e in self.emails])
            and (
                self.has_phone(phone, country_codes)
                or _within(digits(phone), map(digits, self.phones))
            )
        )


class NewCustomer(BaseModel):
    customer: CloverCustomer
    created: bool
    checked_all: bool = True


async def list_customers(
    api: CloverAPI, offset: int, limit: int, filters: Params | None = None
) -> list[CloverCustomer]:
    params = [*(filters or []), EXPAND, ("offset", str(offset)), ("limit", str(limit))]
    records = unwrap(await api.get(Elements[CustomerRecord], "/customers", params))
    return [CloverCustomer.from_record(record) for record in records]


async def find_same(
    api: CloverAPI, email: str, phone: str
) -> tuple[CloverCustomer | None, bool]:
    """The customer with this email or phone, and whether everyone was checked.

    A customer with both is the one meant, and Clover can search for the email,
    so that comes first. It matches a phone only as it was typed in, so the
    customers are compared here. Past the cap, that search is what is left."""
    same: dict[str, CloverCustomer] = {}

    def note(customers: list[CloverCustomer]) -> None:
        for customer in customers:
            if (email and customer.has_email(email)) or (
                phone and customer.has_phone(phone, api.country_codes)
            ):
                same[customer.id] = customer

    async def search(field: str, values: list[str]) -> bool:
        """Whether one page held everything found."""
        complete = True
        for value in values:
            filters = [("filter", f"{field}={value}")]
            batch = await list_customers(api, 0, BATCH_SIZE, filters)
            note(batch)
            complete = complete and len(batch) < BATCH_SIZE
        return complete

    if email and phone:
        complete = await search("emailAddress", _spellings_of_email(email))
        both = _with_both(list(same.values()), email, phone, api.country_codes)
        if complete and len(both) == 1:
            return both[0], True

    offset = 0
    checked_all = False
    for _ in range(MAX_CHECK_PAGES):
        batch = await list_customers(api, offset, BATCH_SIZE)
        if not batch:
            checked_all = True
            break
        note(batch)
        offset += len(batch)
    if not checked_all:
        if not phone:
            await search("emailAddress", _spellings_of_email(email))
        await search("phoneNumber", _spellings_of_phone(phone))
    return _the_one(list(same.values()), email, phone, api.country_codes), checked_all


def _the_one(
    same: list[CloverCustomer],
    email: str,
    phone: str,
    country_codes: Collection[str],
) -> CloverCustomer | None:
    # People in one household or office can share a phone or email, so the
    # customer with both is the one meant.
    same = _with_both(same, email, phone, country_codes) or same
    if len(same) > 1:
        raise CloverError(
            f"Clover has {len(same)} customers with this email or phone. Find the "
            "right one with Find Clover Customers and use their ID.",
            409,
        )
    return same[0] if same else None


def _with_both(
    customers: list[CloverCustomer],
    email: str,
    phone: str,
    country_codes: Collection[str],
) -> list[CloverCustomer]:
    if not (email and phone):
        return []
    return [
        customer
        for customer in customers
        if customer.has_email(email) and customer.has_phone(phone, country_codes)
    ]


def same_number(phone: str, other: str, country_codes: Collection[str]) -> bool:
    """Whether two numbers match when only one may have its country code or
    leading zero: "+44 20 7946 0958" is "020 7946 0958". A number without its
    code is taken to be from one of `country_codes`."""
    given, stored = digits(phone).lstrip("0"), digits(other).lstrip("0")
    if given == stored:
        return bool(given)
    (national, short), (full, _) = sorted(
        ((given, phone), (stored, other)), key=lambda number: len(number[0])
    )
    if len(national) < _NATIONAL_DIGITS or _has_country_code(short):
        return False
    # "+44 (0)20 7946 0958" keeps the leading zero after the code.
    code = full.removesuffix(national).rstrip("0")
    return full.endswith(national) and code in country_codes


def digits(phone: str) -> str:
    return re.sub(r"[^0-9]", "", phone)


_LABELS = {
    "first_name": "first name",
    "last_name": "last name",
    "company_name": "company name",
}


def differences(
    names: dict[str, str],
    email: str,
    phone: str,
    customer: CloverCustomer,
    country_codes: Collection[str],
) -> list[str]:
    """What was given that the record does not have."""
    saved = customer.model_dump()
    missing = [
        _LABELS[field]
        for field, value in names.items()
        if value and value.casefold() != saved[field].strip().casefold()
    ]
    if email and not customer.has_email(email):
        missing.append("email")
    if phone and not customer.has_phone(phone, country_codes):
        missing.append("phone")
    return missing


def _within(part: str, values: Iterable[str]) -> bool:
    return not part or any(part in value for value in values)


def _has_country_code(phone: str) -> bool:
    return phone.strip().startswith(("+", "00"))


def _spellings_of_email(email: str) -> list[str]:
    return list(dict.fromkeys(filter(None, (email, email.lower()))))


def _spellings_of_phone(phone: str) -> list[str]:
    number = digits(phone)
    if not number:
        return []
    return list(dict.fromkeys((phone, number, f"+{number}", number[-10:])))
