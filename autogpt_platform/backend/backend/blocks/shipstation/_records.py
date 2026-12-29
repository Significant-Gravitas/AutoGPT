"""What ShipStation's replies have in common."""

from datetime import datetime, timezone
from decimal import Decimal
from typing import Annotated, Any, TypeVar

from pydantic import (
    AfterValidator,
    AliasChoices,
    BaseModel,
    Field,
    StringConstraints,
    model_validator,
)


def _utc_unless_said(moment: datetime) -> datetime:
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


Moment = Annotated[datetime, AfterValidator(_utc_unless_said)]
# More than zero, and neither infinity nor "not a number".
Positive = Annotated[float, Field(gt=0, allow_inf_nan=False)]
CountryCode = Annotated[
    str,
    StringConstraints(strip_whitespace=True, to_upper=True, pattern="^[A-Za-z]{2}$"),
]
CurrencyCode = Annotated[
    str,
    StringConstraints(strip_whitespace=True, to_upper=True, pattern="^[A-Za-z]{3}$"),
]


class Record(BaseModel):
    """Part of a reply. ShipStation sends null for many fields it documents
    without it, which is read here as the field left out. So is the first day of
    the calendar, which stands for no date."""

    @model_validator(mode="before")
    @classmethod
    def _null_is_missing(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        return {
            name: value
            for name, value in data.items()
            if value is not None and not str(value).startswith("0001-01-01T")
        }


class DatedRecord(Record):
    created_at: Moment | None = None


Dated = TypeVar("Dated", bound=DatedRecord)


class PageReply(Record):
    """https://docs.shipstation.com/apis/shipengine/docs/reference/pagination"""

    total: int
    page: int
    pages: int


class Address(Record):
    name: str = ""
    company_name: str = ""
    city_locality: str = ""
    state_province: str = ""
    postal_code: str = ""
    country_code: str = ""

    @property
    def recipient(self) -> str:
        return self.name or self.company_name

    @property
    def place(self) -> str:
        """E.g. "Austin, TX 78756, US"."""
        region = f"{self.state_province} {self.postal_code}".strip()
        return ", ".join(filter(None, (self.city_locality, region, self.country_code)))


class Weight(Record):
    value: Decimal = Decimal(0)
    # The reference names it unit; the shipment list guide shows units.
    unit: str = Field(default="", validation_alias=AliasChoices("unit", "units"))

    def __str__(self) -> str:
        return f"{self.value.normalize():f} {self.unit}".strip() if self.value else ""


def newest_first(records: list[Dated]) -> list[Dated]:
    """ShipStation picks the newest records for a page, but may put the oldest
    of them first: https://docs.shipstation.com/list-labels"""
    undated = datetime.min.replace(tzinfo=timezone.utc)
    return sorted(records, key=lambda one: one.created_at or undated, reverse=True)


def one_line(text: str, limit: int = 300) -> str:
    """A vendor's message as one short line."""
    return " ".join(text.split())[:limit]
