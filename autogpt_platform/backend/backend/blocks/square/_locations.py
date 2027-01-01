"""The business's locations, and which one a run is about."""

from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field, ValidationInfo, field_validator

from backend.sdk import SchemaField

from ._api import SquareAPI


class SquareLocation(BaseModel):
    id: str = Field(description="Location ID, which the other Square blocks take")
    name: str = Field(default="", description="The location's name in Square")
    status: str = Field(default="ACTIVE", description="ACTIVE or INACTIVE")
    currency: str = Field(description="E.g. USD or JPY")
    timezone: str = Field(default="UTC", description="E.g. America/Chicago")
    country: str = Field(default="", description="Two-letter code, e.g. US")
    phone_number: str = ""
    business_name: str = ""

    @field_validator("*", mode="before")
    @classmethod
    def _null_means_unset(cls, value: object, info: ValidationInfo) -> object:
        field = cls.model_fields[info.field_name or ""]
        return field.default if value is None and not field.is_required() else value

    @property
    def zone(self) -> ZoneInfo:
        return ZoneInfo(self.timezone)


class _LocationsReply(BaseModel):
    locations: list[SquareLocation] = Field(default_factory=list)


def location_field() -> str:
    """Every block's `location` input."""
    return SchemaField(
        default="",
        description=(
            "Location name or ID, from List Square Locations. Only needed when "
            "the business has more than one"
        ),
    )


async def list_locations(api: SquareAPI) -> list[SquareLocation]:
    # Square returns every location in one reply.
    return (await api.get(_LocationsReply, "/v2/locations")).locations


async def find_location(api: SquareAPI, wanted: str) -> SquareLocation:
    """The location named, or the only active one; asks when there are several."""
    locations = await list_locations(api)
    if location := pick_location(locations, wanted):
        return location
    active = [place for place in locations if place.status == "ACTIVE"]
    if not active:
        raise ValueError("This Square account has no active location.")
    raise ValueError(
        f"This Square account has {len(active)} locations: {_listed(active)}. "
        "Which one is this for? Put its name or ID in location."
    )


def pick_location(
    locations: list[SquareLocation], wanted: str
) -> SquareLocation | None:
    """None when nothing was named and there is no single active location."""
    wanted = wanted.strip()
    if not wanted:
        active = [place for place in locations if place.status == "ACTIVE"]
        return active[0] if len(active) == 1 else None
    for place in locations:
        if wanted == place.id or wanted.casefold() == place.name.strip().casefold():
            return place
    raise ValueError(
        f"This Square account has no location {wanted!r}. It has: "
        f"{_listed(locations) or 'none'}."
    )


def _listed(locations: list[SquareLocation]) -> str:
    return ", ".join(f"{place.name or 'unnamed'} ({place.id})" for place in locations)
