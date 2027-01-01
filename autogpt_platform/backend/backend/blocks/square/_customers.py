"""Customer records, and telling whether someone already has one."""

import hashlib
import re
from datetime import datetime

from pydantic import BaseModel, Field, field_validator

from backend.sdk import OAuth2Credentials

from ._api import SquareAPI, SquareError
from ._paging import MAX_PAGE_SIZE, MAX_SCAN_PAGES, Page

_FULL_EMAIL = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")
# National numbers have 9 digits in some of Square's countries and 10 in others.
_NATIONAL_DIGITS = 9


class SquareCustomer(BaseModel):
    id: str = Field(
        min_length=1, description="Customer ID, which the other Square blocks take"
    )
    given_name: str = Field(default="", description="First name")
    family_name: str = Field(default="", description="Last name")
    company_name: str = ""
    nickname: str = ""
    email_address: str = ""
    phone_number: str = ""
    note: str = ""
    created_at: str = ""

    @field_validator("*", mode="before")
    @classmethod
    def _null_means_empty(cls, value: object) -> object:
        return "" if value is None else value

    def has_email(self, email: str) -> bool:
        return bool(email) and self.email_address.strip().lower() == email.lower()

    def has_phone(self, phone: str) -> bool:
        return same_number(phone, self.phone_number)

    def named(self, words: list[str]) -> bool:
        names = (self.given_name, self.family_name, self.company_name, self.nickname)
        text = " ".join(names).casefold()
        return all(word in text for word in words)


class _CustomersReply(BaseModel):
    customers: list[SquareCustomer] = Field(default_factory=list)
    cursor: str | None = None


async def search_customers(
    api: SquareAPI,
    filters: dict[str, object],
    cursor: str = "",
    limit: int = MAX_PAGE_SIZE,
) -> Page[SquareCustomer]:
    query: dict[str, object] = {"limit": limit}
    if filters:
        query["query"] = {"filter": filters}
    if cursor:
        query["cursor"] = cursor
    reply = await api.search(_CustomersReply, "/v2/customers/search", query)
    return Page(records=reply.customers, cursor=reply.cursor or "")


async def every_match(
    api: SquareAPI, filters: dict[str, object]
) -> list[SquareCustomer]:
    """All the customers a search finds, since one left unread could be the one
    meant, or the second that makes the match unclear."""
    found: list[SquareCustomer] = []
    cursor = ""
    for _ in range(MAX_SCAN_PAGES):
        page = await search_customers(api, filters, cursor)
        found += page.records
        cursor = page.cursor
        if not cursor:
            return found
    raise SquareError(
        "Square has too many customers like this one to tell whether they are "
        "already there. Find them with Find Square Customers and use their ID.",
        409,
    )


def contact_filters(email: str, phone: str) -> dict[str, object]:
    """Square matches a whole email exactly, ignoring case. A phone is matched
    on its last digits, because Square's exact match needs the country code,
    which people leave out."""
    filters: dict[str, object] = {}
    if email:
        how = "exact" if _FULL_EMAIL.fullmatch(email) else "fuzzy"
        filters["email_address"] = {how: email}
    if phone:
        filters["phone_number"] = {"fuzzy": digits(phone)[-_NATIONAL_DIGITS:]}
    return filters


def same_number(phone: str, other: str) -> bool:
    """Whether two numbers match when only one may have its country code or
    leading zero: "+44 20 7946 0958" is "020 7946 0958"."""
    given, stored = digits(phone).lstrip("0"), digits(other).lstrip("0")
    if given == stored:
        return bool(given)
    if _has_country_code(phone) and _has_country_code(other):
        return False
    shorter, longer = sorted((given, stored), key=len)
    return len(shorter) >= _NATIONAL_DIGITS and longer.endswith(shorter)


def _has_country_code(phone: str) -> bool:
    return phone.strip().startswith(("+", "00"))


def digits(phone: str) -> str:
    return re.sub(r"[^0-9]", "", phone)


_LABELS = {
    "given_name": "first name",
    "family_name": "last name",
    "company_name": "company name",
    "email_address": "email",
    "phone_number": "phone",
}


def contact_key(
    credentials: OAuth2Credentials, details: dict[str, str], now: datetime
) -> str:
    """The same key for the same contact all hour, whichever run asks.

    Square can take a minute to list a new customer, so a second run in that
    minute finds no one to match. Its repeated key is what stops a duplicate.
    The email decides when there is one, so adding or leaving out the phone
    does not make the same person look new."""
    email = details.get("email_address", "").lower()
    phone = digits(details.get("phone_number", ""))[-_NATIONAL_DIGITS:]
    parts = (
        str(credentials.metadata.get("merchant_id")),
        email or phone,
        now.strftime("%Y-%m-%dT%H"),
    )
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def differences(details: dict[str, str], customer: SquareCustomer) -> list[str]:
    saved = customer.model_dump()
    return [
        _LABELS[field]
        for field, value in details.items()
        if value.casefold() != saved[field].strip().casefold()
        and not (field == "phone_number" and customer.has_phone(value))
    ]
