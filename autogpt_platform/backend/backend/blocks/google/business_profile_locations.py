from typing import Any

from backend.blocks._base import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
)
from backend.data.model import SchemaField

from ._auth import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    GoogleCredentials,
    GoogleCredentialsField,
    GoogleCredentialsInput,
)
from ._business_profile_api import (
    BUSINESS_SCOPE,
    GOOGLE_BUSINESS_PROFILE_DISABLED,
    list_locations,
)
from ._business_profile_models import BusinessLocation, to_location, translate_errors

# A location as the Business Information API returns it, for the blocks' tests.
TEST_ACCOUNT = "accounts/1234567890"
TEST_LOCATION_RAW: dict[str, Any] = {
    "name": "locations/9876543210",
    "title": "Corner Bakery",
    "storefrontAddress": {
        "regionCode": "US",
        "postalCode": "62701",
        "administrativeArea": "IL",
        "locality": "Springfield",
        "addressLines": ["1 Main St"],
    },
    "phoneNumbers": {"primaryPhone": "+1 217-555-0100"},
    "websiteUri": "https://cornerbakery.example",
    "profile": {"description": "Fresh bread every morning."},
    "categories": {
        "primaryCategory": {"name": "categories/gcid:bakery", "displayName": "Bakery"}
    },
    "openInfo": {"status": "OPEN"},
    "regularHours": {
        "periods": [
            {
                "openDay": "MONDAY",
                "openTime": {"hours": 7},
                "closeDay": "MONDAY",
                "closeTime": {"hours": 15},
            }
        ]
    },
    "metadata": {
        "mapsUri": "https://maps.google.com/maps?cid=1",
        "newReviewUri": "https://search.google.com/local/writereview?placeid=abc",
        "placeId": "abc",
    },
}
TEST_LOCATION = to_location(TEST_ACCOUNT, TEST_LOCATION_RAW)
LOCATION_INPUT_DESCRIPTION = (
    "The location, from List Google Business Profile Locations "
    "(accounts/…/locations/…). Leave blank when the account manages only one"
)


class GoogleBusinessProfileListLocationsBlock(Block):
    """List the Business Profile locations the user's Google account manages."""

    class Input(BlockSchemaInput):
        credentials: GoogleCredentialsInput = GoogleCredentialsField([BUSINESS_SCOPE])

    class Output(BlockSchemaOutput):
        locations: list[BusinessLocation] = SchemaField(
            description="Every location the account manages"
        )
        location: BusinessLocation = SchemaField(description="Each location")

    def __init__(self):
        super().__init__(
            id="cb793231-063f-4d71-883b-781351c5786f",
            display_name="List Google Business Profile Locations",
            description=(
                "Lists the businesses your Google account manages on Google Search "
                "and Maps (Google Business Profile), with each one's address, phone, "
                "website, description, category, opening hours, holiday hours and "
                "links. Pass a location to the other Business Profile blocks."
            ),
            categories={BlockCategory.MARKETING, BlockCategory.DATA},
            input_schema=GoogleBusinessProfileListLocationsBlock.Input,
            output_schema=GoogleBusinessProfileListLocationsBlock.Output,
            disabled=GOOGLE_BUSINESS_PROFILE_DISABLED,
            test_input={"credentials": TEST_CREDENTIALS_INPUT},
            test_credentials=TEST_CREDENTIALS,
            test_output=[
                ("location", TEST_LOCATION),
                ("locations", [TEST_LOCATION]),
            ],
            test_mock={
                "_list": lambda *args, **kwargs: [(TEST_ACCOUNT, TEST_LOCATION_RAW)]
            },
            effect=BlockEffect.READ,
        )

    async def run(
        self, input_data: Input, *, credentials: GoogleCredentials, **kwargs
    ) -> BlockOutput:
        found = await translate_errors(self._list(credentials), self.name, self.id)
        locations = [to_location(account, raw) for account, raw in found]
        for location in locations:
            yield "location", location
        yield "locations", locations

    @staticmethod
    async def _list(credentials: GoogleCredentials) -> list[tuple[str, dict[str, Any]]]:
        return await list_locations(credentials)
