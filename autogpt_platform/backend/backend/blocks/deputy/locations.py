"""List a Deputy account's locations and the areas in them."""

from backend.blocks._person import PersonUse
from backend.sdk import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
    SchemaField,
)

from ._api import DeputyAPI
from ._config import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    DeputyCredentials,
    DeputyCredentialsInput,
    deputy_credentials_field,
)
from ._lookups import Area, Location, list_locations

TEST_LOCATION = Location(
    id=1,
    name="Main Street",
    active=True,
    areas=[Area(id=1, name="Kitchen", active=True)],
)


class DeputyListLocationsBlock(Block):
    """Where shifts can be scheduled."""

    person_use = PersonUse.CANT_TELL

    class Input(BlockSchemaInput):
        credentials: DeputyCredentialsInput = deputy_credentials_field()
        include_archived: bool = SchemaField(
            default=False, description="Also list archived locations and areas"
        )

    class Output(BlockSchemaOutput):
        locations: list[Location] = SchemaField(
            description="Sorted by name, each with its areas"
        )
        has_more: bool = SchemaField(
            description="True when Deputy has more than could be read in one run"
        )

    def __init__(self):
        super().__init__(
            id="1fe4e0d0-d226-4abd-9b87-6444a12633d2",
            description=(
                "List the locations in Deputy and the areas in each, whose IDs "
                "the other Deputy blocks take. Shows only what the connected "
                "person may see in Deputy."
            ),
            categories={BlockCategory.PRODUCTIVITY},
            input_schema=DeputyListLocationsBlock.Input,
            output_schema=DeputyListLocationsBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={"credentials": TEST_CREDENTIALS_INPUT},
            test_output=[("locations", [TEST_LOCATION]), ("has_more", False)],
            test_mock={"list_locations": lambda *args: ([TEST_LOCATION], True)},
            effect=BlockEffect.READ,
            display_name="List Deputy Locations",
        )

    @staticmethod
    async def list_locations(
        credentials: DeputyCredentials,
    ) -> tuple[list[Location], bool]:
        return await list_locations(DeputyAPI(credentials))

    async def run(
        self, input_data: Input, *, credentials: DeputyCredentials, **kwargs
    ) -> BlockOutput:
        locations, complete = await self.list_locations(credentials)
        if not input_data.include_archived:
            locations = [
                place.model_copy(
                    update={"areas": [area for area in place.areas if area.active]}
                )
                for place in locations
                if place.active
            ]
        yield "locations", locations
        yield "has_more", not complete
