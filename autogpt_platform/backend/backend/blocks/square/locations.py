"""List a Square business's locations."""

from backend.sdk import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
    SchemaField,
)

from ._api import SquareAPI
from ._config import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    SquareCredentials,
    SquareCredentialsInput,
    square_credentials_field,
)
from ._locations import SquareLocation, list_locations, pick_location

TEST_LOCATION = SquareLocation(
    id="L88917AVBK2S5",
    name="Main Street",
    currency="USD",
    timezone="America/Chicago",
    country="US",
    business_name="Sam's Salon",
)


class SquareListLocationsBlock(Block):
    """List where the business takes payments."""

    class Input(BlockSchemaInput):
        credentials: SquareCredentialsInput = square_credentials_field()

    class Output(BlockSchemaOutput):
        locations: list[SquareLocation] = SchemaField(
            description="Every location, closed ones included, with currency and "
            "time zone"
        )
        location_id: str = SchemaField(
            description="The ID when exactly one location is active", default=""
        )

    def __init__(self):
        super().__init__(
            id="e523884b-f542-47bb-94e8-8a34e68af397",
            description=(
                "List a Square business's locations, with the currency and time "
                "zone of each, to pick the one other Square blocks should use."
            ),
            categories={BlockCategory.DATA},
            input_schema=SquareListLocationsBlock.Input,
            output_schema=SquareListLocationsBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={"credentials": TEST_CREDENTIALS_INPUT},
            test_output=[
                ("locations", [TEST_LOCATION]),
                ("location_id", TEST_LOCATION.id),
            ],
            test_mock={"list_locations": lambda credentials: [TEST_LOCATION]},
            effect=BlockEffect.READ,
            display_name="List Square Locations",
        )

    @staticmethod
    async def list_locations(credentials: SquareCredentials) -> list[SquareLocation]:
        return await list_locations(SquareAPI(credentials))

    async def run(
        self, input_data: Input, *, credentials: SquareCredentials, **kwargs
    ) -> BlockOutput:
        locations = await self.list_locations(credentials)
        yield "locations", locations
        if only := pick_location(locations, ""):
            yield "location_id", only.id
