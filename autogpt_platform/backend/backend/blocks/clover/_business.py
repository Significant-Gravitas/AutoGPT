"""The connected business, and the time zone and currency its records are in."""

from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field

from ._api import CloverAPI, Record, StoredRecord


class CloverBusiness(BaseModel):
    merchant_id: str = Field(description="The business's ID in Clover")
    name: str = ""
    time_zone: str = Field(description="E.g. America/Chicago")
    currency: str = Field(description="E.g. USD")
    prices_include_tax: bool = Field(
        description="True where item prices already have VAT in them"
    )


class MerchantRecord(StoredRecord):
    name: str | None = None


class Settings(BaseModel):
    zone: ZoneInfo
    currency: str
    prices_include_tax: bool

    model_config = {"arbitrary_types_allowed": True, "frozen": True}


class _PropertiesRecord(Record):
    timezone: str | None = None
    default_currency: str | None = None
    vat: bool | None = None


async def get_merchant(api: CloverAPI) -> MerchantRecord:
    return await api.get(MerchantRecord, "")


async def get_settings(api: CloverAPI) -> Settings:
    record = await api.get(_PropertiesRecord, "/properties")
    if not record.default_currency:
        raise ValueError("Clover does not say which currency this business uses.")
    return Settings(
        zone=_zone(record.timezone or ""),
        currency=record.default_currency.upper(),
        prices_include_tax=bool(record.vat),
    )


def _zone(name: str) -> ZoneInfo:
    # Falling back to UTC would quietly move sales to the wrong day.
    try:
        return ZoneInfo(name)
    except (KeyError, ValueError, OSError):
        raise ValueError(
            f"Clover gives this business's time zone as {name[:64]!r}, which is not "
            "a known one. Check the time zone in Clover's business settings."
        ) from None
