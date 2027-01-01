"""What CallRail's replies have in common."""

from decimal import Decimal, InvalidOperation
from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, Field, model_validator


class Record(BaseModel):
    """Part of a reply. CallRail sends null for fields that are not set, which
    is read here as the field left out."""

    @model_validator(mode="before")
    @classmethod
    def _null_is_missing(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        return {name: value for name, value in data.items() if value is not None}


# A longer number is no lead's worth, and "1e50000000" would be 50 MB written out.
_MOST_MONEY_DIGITS = 12


def _money(value: Any) -> str:
    """ "$1,250.5" and 1250.5 are "1250.50"; anything but an amount is ""."""
    try:
        amount = Decimal(str(value).replace("$", "").replace(",", "").strip())
    except InvalidOperation:
        return ""
    if not amount.is_finite() or amount.adjusted() >= _MOST_MONEY_DIGITS:
        return ""
    return f"{amount:.2f}"


def _tag_name(tag: Any) -> Any:
    # The reference doesn't show a call's tags; the tag list has objects and
    # text message threads have plain names.
    return tag.get("name") if isinstance(tag, dict) else tag


def _text(value: Any) -> Any:
    # A call summary is a string in one table of the reference, a list in another.
    return " ".join(map(str, value)) if isinstance(value, list) else str(value)


Money = Annotated[str, BeforeValidator(_money)]
TagName = Annotated[str, BeforeValidator(_tag_name)]
Text = Annotated[str, BeforeValidator(_text)]


class Lead(Record):
    """What a call and a form submission both say about a lead."""

    id: str
    customer_name: str = ""
    customer_phone_number: str = ""
    source: str = Field(default="", description="Marketing source, e.g. Google Ads")
    medium: str = ""
    campaign: str = ""
    keywords: Text = ""
    landing_page_url: str = ""
    lead_status: str = Field(
        default="",
        description="good_lead, not_a_lead or previously_marked_good_lead; empty "
        "when not scored",
    )
    value: Money = Field(default="", description="What the lead is worth, e.g. 250.00")
    tags: list[TagName] = Field(default_factory=list)
    note: str = ""
    company_id: str = ""
    company_name: str = ""


# Left out of CallRail's replies unless asked for.
LEAD_FIELDS = ["company_name", "lead_status", "value", "tags", "note"]
