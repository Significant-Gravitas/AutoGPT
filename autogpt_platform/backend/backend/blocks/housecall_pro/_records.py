"""Housecall Pro's records as the API sends them, and as the blocks return them.

https://docs.housecallpro.com/docs/housecall-public-api/a4ca20a18010c-housecall-v1-api
"""

import re
from datetime import datetime, timezone
from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, Field

from ._money import dollars


def _text(value: Any) -> Any:
    if value is None:
        return ""
    return str(value) if type(value) is int else value


# Any text or number the API may also send as null.
Text = Annotated[str, BeforeValidator(_text)]
Moment = Annotated[datetime | None, BeforeValidator(lambda value: value or None)]
RecordId = Annotated[str, Field(min_length=1)]


def not_blank(value: str) -> str:
    if not value.strip():
        raise ValueError("Must not be blank.")
    return value


class Company(BaseModel):
    time_zone: Text = ""


class ServiceAddress(BaseModel):
    id: str = Field(description="Address ID, which Create Housecall Pro Job takes")
    type: str = Field(default="", description="service or billing")
    address: str = Field(description="The address on one line")
    street: str = ""
    unit: str = ""
    city: str = ""
    state: str = ""
    zip_code: str = ""
    country: str = ""


class AddressRecord(BaseModel):
    id: RecordId
    type: Text = ""
    street: Text = ""
    street_line_2: Text = ""
    city: Text = ""
    state: Text = ""
    zip: Text = ""
    country: Text = ""

    def one_line(self) -> str:
        region = " ".join(part for part in (self.state, self.zip) if part)
        parts = (self.street, self.street_line_2, self.city, region)
        return ", ".join(part for part in parts if part)

    def service_address(self) -> ServiceAddress:
        return ServiceAddress(
            id=self.id,
            type=self.type,
            address=self.one_line(),
            street=self.street,
            unit=self.street_line_2,
            city=self.city,
            state=self.state,
            zip_code=self.zip,
            country=self.country,
        )

    def same_place(
        self, street: str, unit: str, city: str, state: str, zip_code: str
    ) -> bool:
        """Whether this is the address given, by street, unit and ZIP code (or
        city and state, when none is on file), ignoring case, punctuation and the usual
        abbreviations.

        A unit on only one side is a different place: a second address is easy
        to spot, while a crew sent to the wrong unit is not."""
        if _norm(self.street) != _norm(street):
            return False
        if _norm_unit(self.street_line_2) != _norm_unit(unit):
            return False
        if self.zip:
            return _norm_zip(self.zip) == _norm_zip(zip_code)
        on_file = self.state.strip().upper()
        if on_file and on_file != state.strip().upper():
            return False
        return _norm(self.city) == _norm(city)


class HousecallProCustomer(BaseModel):
    id: str = Field(description="Customer ID, which the other blocks take")
    name: str = Field(description="The customer's name, or the company's")
    company: str = ""
    email: str = ""
    mobile_phone: str = ""
    home_phone: str = ""
    work_phone: str = ""
    addresses: list[ServiceAddress] = Field(default_factory=list)
    do_not_service: bool = Field(
        default=False, description="Marked in Housecall Pro as do not service"
    )


class _Named(BaseModel):
    first_name: Text = ""
    last_name: Text = ""
    company: Text = ""

    @property
    def name(self) -> str:
        person = " ".join(part for part in (self.first_name, self.last_name) if part)
        return person or self.company


class PersonRecord(_Named):
    """Who a customer or an employee is, as shown on a job or an estimate."""

    id: Text = ""


class CustomerRecord(_Named):
    id: RecordId
    email: Text = ""
    mobile_number: Text = ""
    home_number: Text = ""
    work_number: Text = ""
    addresses: list[AddressRecord | None] | None = None
    do_not_service: bool | None = None

    @property
    def places(self) -> list[AddressRecord]:
        return [place for place in self.addresses or [] if place]

    def customer(self) -> HousecallProCustomer:
        return HousecallProCustomer(
            id=self.id,
            name=self.name,
            company=self.company,
            email=self.email,
            mobile_phone=self.mobile_number,
            home_phone=self.home_number,
            work_phone=self.work_number,
            addresses=[place.service_address() for place in self.places],
            do_not_service=bool(self.do_not_service),
        )


class ScheduleRecord(BaseModel):
    scheduled_start: Moment = None
    scheduled_end: Moment = None
    scheduled_start_local: Moment = None
    scheduled_end_local: Moment = None
    time_zone: Text = ""
    arrival_window: int | None = None

    @property
    def start(self) -> datetime | None:
        return self.scheduled_start_local or assume_utc(self.scheduled_start)

    @property
    def end(self) -> datetime | None:
        return self.scheduled_end_local or assume_utc(self.scheduled_end)


class Visit(BaseModel):
    """When a job or an estimate is booked for."""

    start: str = Field(
        default="",
        description="ISO 8601, on the job's own clock; empty when unscheduled",
    )
    end: str = ""
    time_zone: str = ""
    arrival_window_minutes: int | None = None


def visit(schedule: ScheduleRecord | None) -> Visit:
    if schedule is None:
        return Visit()
    return Visit(
        start=iso(schedule.start),
        end=iso(schedule.end),
        time_zone=schedule.time_zone,
        arrival_window_minutes=schedule.arrival_window,
    )


class HousecallProJob(BaseModel):
    id: str = Field(description="Job ID, which Reschedule Housecall Pro Job takes")
    number: str = Field(default="", description="The job's number in Housecall Pro")
    description: str = ""
    status: str = Field(
        default="",
        description=(
            "needs scheduling, scheduled, in progress, complete rated, complete "
            "unrated, user canceled or pro canceled"
        ),
    )
    customer_id: str = ""
    customer: str = Field(default="", description="The customer's name")
    address_id: str = ""
    address: str = Field(default="", description="The service address on one line")
    schedule: Visit = Field(default_factory=Visit)
    crew: list[str] = Field(
        default_factory=list, description="Names of the employees assigned"
    )
    total: str | None = Field(default=None, description='The job\'s total, as "125.00"')
    owed: str | None = Field(default=None, description="What is still owed on the job")


class JobRecord(BaseModel):
    id: RecordId
    invoice_number: Text = ""
    description: Text = ""
    work_status: Text = ""
    customer: PersonRecord | None = None
    address: AddressRecord | None = None
    schedule: ScheduleRecord | None = None
    assigned_employees: list[PersonRecord] | None = None
    total_amount: int | None = None
    outstanding_balance: int | None = None

    def job(self) -> HousecallProJob:
        return HousecallProJob(
            id=self.id,
            number=self.invoice_number,
            description=self.description,
            status=self.work_status,
            customer_id=self.customer.id if self.customer else "",
            customer=self.customer.name if self.customer else "",
            address_id=self.address.id if self.address else "",
            address=self.address.one_line() if self.address else "",
            schedule=visit(self.schedule),
            crew=names(self.assigned_employees),
            total=dollars(self.total_amount),
            owed=dollars(self.outstanding_balance),
        )


def names(people: list[PersonRecord] | None) -> list[str]:
    return [person.name for person in people or [] if person.name]


def iso(moment: datetime | None) -> str:
    return moment.isoformat() if moment else ""


def assume_utc(moment: datetime | None) -> datetime | None:
    """A time the API gives in UTC, which it does not always say."""
    if moment is None or moment.tzinfo:
        return moment
    return moment.replace(tzinfo=timezone.utc)


_SHORT = {
    "street": "st",
    "avenue": "ave",
    "road": "rd",
    "drive": "dr",
    "lane": "ln",
    "court": "ct",
    "circle": "cir",
    "place": "pl",
    "boulevard": "blvd",
    "highway": "hwy",
    "parkway": "pkwy",
    "terrace": "ter",
    "north": "n",
    "south": "s",
    "east": "e",
    "west": "w",
}


def _words(text: str) -> list[str]:
    return re.sub(r"[.,#]", " ", text.lower()).split()


def _norm(text: str) -> str:
    return " ".join(_SHORT.get(word, word) for word in _words(text))


def _norm_unit(text: str) -> str:
    labels = {"apartment", "apt", "unit", "suite", "ste"}
    return " ".join(word for word in _words(text) if word not in labels)


def _norm_zip(text: str) -> str:
    # The first five digits of a US ZIP+4; a Canadian code without its space.
    code = re.sub(r"\s", "", text.lower())
    return code[:5] if re.fullmatch(r"\d{5}-?\d{4}", code) else code
