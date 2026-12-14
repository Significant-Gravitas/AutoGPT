"""What the Business Profile blocks report about a location, and how a block
turns the APIs' errors into ones the user can act on."""

from typing import Any, Awaitable, TypeVar

from pydantic import BaseModel, Field

from backend.util.exceptions import BlockInputError

from ._business_profile_api import (
    BusinessProfileError,
    BusinessProfileInputError,
    as_dict,
    business_profile_error,
)
from ._business_profile_hours import (
    OpeningHours,
    SpecialHours,
    hours_from_periods,
    special_hours_from_periods,
)

T = TypeVar("T")


class BusinessLocation(BaseModel):
    """A business location as its Business Profile shows it."""

    location: str = Field(
        description="The location's name for the other Business Profile blocks"
    )
    title: str = Field(default="", description="The business name on Google")
    address: str = Field(default="", description="The storefront address")
    primary_phone: str = Field(default="", description="The main phone number")
    additional_phones: list[str] = Field(
        default_factory=list, description="Up to two more phone numbers"
    )
    website: str = Field(default="", description="The website link")
    description: str = Field(default="", description="The business description")
    category: str = Field(default="", description="The primary business category")
    open_status: str = Field(
        default="",
        description="OPEN, CLOSED_TEMPORARILY or CLOSED_PERMANENTLY",
    )
    regular_hours: list[OpeningHours] = Field(
        default_factory=list,
        description="The usual opening hours; closed days are absent",
    )
    special_hours: list[SpecialHours] = Field(
        default_factory=list, description="Dates with different hours, such as holidays"
    )
    maps_url: str = Field(default="", description="The location on Google Maps")
    review_url: str = Field(
        default="", description="Link customers can use to leave a review"
    )
    place_id: str = Field(default="", description="The Google Maps place ID")
    has_pending_edits: bool = Field(
        default=False, description="Google is still reviewing some changes"
    )


def to_location(account: str, raw: dict[str, Any]) -> BusinessLocation:
    """Map a Business Information ``Location`` to what the blocks output."""
    metadata = as_dict(raw.get("metadata"))
    phones = as_dict(raw.get("phoneNumbers"))
    name = str(raw.get("name") or "")
    return BusinessLocation(
        location=f"{account}/{name}" if account else name,
        title=str(raw.get("title") or ""),
        address=format_address(as_dict(raw.get("storefrontAddress"))),
        primary_phone=str(phones.get("primaryPhone") or ""),
        additional_phones=[
            p for p in phones.get("additionalPhones") or [] if isinstance(p, str)
        ],
        website=str(raw.get("websiteUri") or ""),
        description=str(as_dict(raw.get("profile")).get("description") or ""),
        category=str(
            as_dict(as_dict(raw.get("categories")).get("primaryCategory")).get(
                "displayName"
            )
            or ""
        ),
        open_status=str(as_dict(raw.get("openInfo")).get("status") or ""),
        regular_hours=hours_from_periods(
            as_dict(raw.get("regularHours")).get("periods")
        ),
        special_hours=special_hours_from_periods(
            as_dict(raw.get("specialHours")).get("specialHourPeriods")
        ),
        maps_url=str(metadata.get("mapsUri") or ""),
        review_url=str(metadata.get("newReviewUri") or ""),
        place_id=str(metadata.get("placeId") or ""),
        has_pending_edits=bool(metadata.get("hasPendingEdits")),
    )


def format_address(address: dict[str, Any]) -> str:
    """A ``PostalAddress`` on one line, e.g. "1 Main St, Springfield, IL 62701, US"."""
    region = " ".join(
        str(address[key])
        for key in ("administrativeArea", "postalCode")
        if address.get(key)
    )
    parts = [
        *[str(line) for line in address.get("addressLines") or [] if line],
        str(address.get("locality") or ""),
        region,
        str(address.get("regionCode") or ""),
    ]
    return ", ".join(part for part in parts if part)


async def translate_errors(call: Awaitable[T], block_name: str, block_id: str) -> T:
    """Await a block's calls, reporting Google's refusals and unusable inputs
    as errors the user can act on. Anything else is a fault of the platform's."""
    try:
        return await call
    except BusinessProfileError as e:
        raise business_profile_error(e, block_name, block_id) from e
    except BusinessProfileInputError as e:
        raise BlockInputError(str(e), block_name, block_id) from e
