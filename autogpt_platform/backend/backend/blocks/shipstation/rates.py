"""Compare what carriers charge, for a shipment or for any parcel."""

from typing import Literal

from pydantic import model_validator

from backend.blocks._person import PersonUse
from backend.sdk import (
    APIKeyCredentials,
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
    CredentialsMetaInput,
    SchemaField,
)

from ._api import ShipStationAPI, path_id
from ._config import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    shipstation_credentials_field,
)
from ._dates import iso_utc, utc_now
from ._rates import (
    Quotes,
    RateRecord,
    RateResponse,
    RatesReply,
    ShipStationRate,
    carrier_ids,
    quotes,
)
from ._records import CountryCode, Positive

TEST_RATE = ShipStationRate(
    carrier_id="se-123890",
    carrier="FedEx",
    service_code="fedex_ground",
    service="FedEx Ground",
    package_type="",
    total="11.62",
    currency="USD",
    duties_and_taxes="",
    delivery_days=3,
    delivery_date="2026-11-05",
    guaranteed=False,
    trackable=True,
    warnings=[],
)


class RatesOutput(BlockSchemaOutput):
    rates: list[ShipStationRate] = SchemaField(
        description="Cheapest first, within each currency"
    )
    problems: list[str] = SchemaField(
        description="Carriers or services that gave no price, and why"
    )
    is_test: bool = SchemaField(
        description="True with a sandbox key, whose prices may be made up"
    )


def carriers_field() -> list[str]:
    return SchemaField(
        default_factory=list,
        description="Carrier IDs to ask, e.g. se-123890. Empty asks every carrier",
        advanced=True,
    )


class ShipStationCompareRatesBlock(Block):
    """What each carrier charges to send a shipment that is in ShipStation."""

    person_use = PersonUse.CANT_TELL

    class Input(BlockSchemaInput):
        credentials: CredentialsMetaInput = shipstation_credentials_field()
        shipment_id: str = SchemaField(
            description="From List ShipStation Shipments, e.g. se-2102034"
        )
        carrier_ids: list[str] = carriers_field()

    class Output(RatesOutput):
        pass

    def __init__(self):
        super().__init__(
            id="b6a7b5e7-1223-4e0d-b82c-bc3a5c0390e0",
            description=(
                "Compare what carriers charge for a shipment in ShipStation, by "
                "its saved address, weight and size. Buys nothing."
            ),
            categories={BlockCategory.DATA},
            input_schema=ShipStationCompareRatesBlock.Input,
            output_schema=ShipStationCompareRatesBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "shipment_id": "se-2102034",
            },
            test_output=[
                ("rates", [TEST_RATE]),
                ("problems", []),
                ("is_test", False),
            ],
            test_mock={"compare": lambda credentials, data: Quotes(rates=[TEST_RATE])},
            effect=BlockEffect.READ,
            display_name="Compare ShipStation Rates",
        )

    @staticmethod
    async def compare(credentials: APIKeyCredentials, data: Input) -> Quotes:
        api = ShipStationAPI(credentials)
        shipment_id = path_id(data.shipment_id, "shipment")
        # Quick rates are the full prices, but ShipStation saves none of them.
        options = {
            "carrier_ids": await carrier_ids(api, data.carrier_ids),
            "rate_type": "quick",
        }
        reply = await api.query(
            RatesReply,
            "/v2/rates",
            {"shipment_id": shipment_id, "rate_options": options},
        )
        return quotes(reply.rate_response)

    async def run(
        self, input_data: Input, *, credentials: APIKeyCredentials, **kwargs
    ) -> BlockOutput:
        found = await self.compare(credentials, input_data)
        yield "rates", found.rates
        yield "problems", found.problems
        yield "is_test", ShipStationAPI(credentials).is_test


class ShipStationEstimateRatesBlock(Block):
    """About what each carrier charges for a parcel that isn't in ShipStation."""

    person_use = PersonUse.CANT_TELL

    class Input(BlockSchemaInput):
        credentials: CredentialsMetaInput = shipstation_credentials_field()
        from_city: str = SchemaField(description="E.g. Austin", min_length=1)
        from_state: str = SchemaField(
            description="State or province, e.g. TX", min_length=1
        )
        from_postal_code: str = SchemaField(description="E.g. 78756", min_length=1)
        to_city: str = SchemaField(description="E.g. San Jose", min_length=1)
        to_state: str = SchemaField(
            description="State or province, e.g. CA", min_length=1
        )
        to_postal_code: str = SchemaField(description="E.g. 95128", min_length=1)
        weight: Positive = SchemaField(description="Weight, packaging included")
        weight_unit: Literal["ounce", "pound", "gram", "kilogram"] = SchemaField(
            advanced=False, default="ounce", description="What the weight is in"
        )
        length: Positive | None = SchemaField(
            advanced=False,
            default=None,
            description="Box length. Give all three sides, or prices can be too low",
        )
        width: Positive | None = SchemaField(
            advanced=False, default=None, description="Box width"
        )
        height: Positive | None = SchemaField(
            advanced=False, default=None, description="Box height"
        )
        size_unit: Literal["inch", "centimeter"] = SchemaField(
            advanced=False, default="inch", description="What the box sides are in"
        )
        from_country: CountryCode = SchemaField(
            advanced=False,
            default="US",
            description="Two-letter country code",
        )
        to_country: CountryCode = SchemaField(
            advanced=False,
            default="US",
            description="Two-letter country code",
        )
        to_home: Literal["unknown", "yes", "no"] = SchemaField(
            default="unknown",
            description="Whether it goes to a home; some carriers charge more",
            advanced=True,
        )
        carrier_ids: list[str] = carriers_field()

        @model_validator(mode="after")
        def _all_sides_or_none(self):
            sides = [self.length, self.width, self.height]
            if None in sides and any(sides):
                raise ValueError("Give the length, width and height, or none of them.")
            return self

        def parcel(self) -> dict[str, object]:
            parcel: dict[str, object] = {
                "from_city_locality": self.from_city.strip(),
                "from_state_province": self.from_state.strip(),
                "from_postal_code": self.from_postal_code.strip(),
                "from_country_code": self.from_country,
                "to_city_locality": self.to_city.strip(),
                "to_state_province": self.to_state.strip(),
                "to_postal_code": self.to_postal_code.strip(),
                "to_country_code": self.to_country,
                "address_residential_indicator": self.to_home,
                "weight": {"value": self.weight, "unit": self.weight_unit},
            }
            if self.length:
                parcel["dimensions"] = {
                    "unit": self.size_unit,
                    "length": self.length,
                    "width": self.width,
                    "height": self.height,
                }
            return parcel

    class Output(RatesOutput):
        pass

    def __init__(self):
        super().__init__(
            id="5ca9762b-d292-451e-a6c5-991e30fcd67f",
            description=(
                "Estimate what carriers charge to send a parcel today, from its "
                "weight, size and postal codes. An estimate leaves out insurance "
                "and may leave out surcharges."
            ),
            categories={BlockCategory.DATA},
            input_schema=ShipStationEstimateRatesBlock.Input,
            output_schema=ShipStationEstimateRatesBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "from_city": "Austin",
                "from_state": "TX",
                "from_postal_code": "78756",
                "to_city": "San Jose",
                "to_state": "CA",
                "to_postal_code": "95128",
                "weight": 9.6,
            },
            test_output=[
                ("rates", [TEST_RATE]),
                ("problems", []),
                ("is_test", False),
            ],
            test_mock={"estimate": lambda credentials, data: Quotes(rates=[TEST_RATE])},
            effect=BlockEffect.READ,
            display_name="Estimate ShipStation Rates",
        )

    @staticmethod
    async def estimate(credentials: APIKeyCredentials, data: Input) -> Quotes:
        api = ShipStationAPI(credentials)
        rates = await api.query(
            list[RateRecord],
            "/v2/rates/estimate",
            {
                "carrier_ids": await carrier_ids(api, data.carrier_ids),
                "ship_date": iso_utc(utc_now()),
                **data.parcel(),
            },
        )
        return quotes(RateResponse(rates=rates))

    async def run(
        self, input_data: Input, *, credentials: APIKeyCredentials, **kwargs
    ) -> BlockOutput:
        found = await self.estimate(credentials, input_data)
        yield "rates", found.rates
        yield "problems", found.problems
        yield "is_test", ShipStationAPI(credentials).is_test
