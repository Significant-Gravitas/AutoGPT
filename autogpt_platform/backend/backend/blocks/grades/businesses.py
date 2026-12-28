from backend.blocks._person import PersonUse
from backend.sdk import (
    APIKeyCredentials,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaOutput,
    SchemaField,
)

from ._api import (
    TEST_BUSINESS_ID,
    TEST_CREDENTIALS,
    TEST_INPUT,
    GradesBlockBase,
    GradesBusiness,
    GradesInput,
)


class GradesListBusinessesBlock(GradesBlockBase):
    """https://app.grades.com/openapi.json (GET /v1/companies)"""

    person_use = PersonUse.CANT_TELL

    class Input(GradesInput):
        pass

    class Output(BlockSchemaOutput):
        businesses: list[GradesBusiness] = SchemaField(
            description="The businesses (locations) the API key can reach"
        )
        business: GradesBusiness = SchemaField(
            description="One business, output once for each business"
        )
        count: int = SchemaField(description="How many businesses there are")

    def __init__(self):
        super().__init__(
            id="d1b646be-76e8-4612-97a0-378724fea8bc",
            description=(
                "List the businesses (locations) your API key can reach. Every "
                "other Grades.com block needs a business ID from this list."
            ),
            categories={BlockCategory.MARKETING},
            input_schema=self.Input,
            output_schema=self.Output,
            effect=BlockEffect.READ,
            test_input=TEST_INPUT,
            test_credentials=TEST_CREDENTIALS,
            test_mock={
                "request": lambda *_, **__: {
                    "data": [
                        {
                            "uuid": TEST_BUSINESS_ID,
                            "name": "Sample Dental",
                            "location_nickname": "Main Street",
                            "address": {"city": "Austin"},
                            "website": "https://example.com",
                        }
                    ]
                }
            },
            test_output=[
                ("businesses", lambda x: len(x) == 1),
                ("business", lambda x: x.id == TEST_BUSINESS_ID),
                ("count", 1),
            ],
        )

    async def run(
        self, input_data: Input, *, credentials: APIKeyCredentials, **kwargs
    ) -> BlockOutput:
        data = await self.request(credentials, "GET", "/companies")
        businesses = [_business(row) for row in data.get("data") or []]
        yield "businesses", businesses
        for business in businesses:
            yield "business", business
        yield "count", len(businesses)


def _business(row: dict) -> GradesBusiness:
    address = row.get("address") or {}
    return GradesBusiness(
        id=str(row.get("uuid") or ""),
        name=str(row.get("name") or ""),
        location=row.get("location_nickname"),
        city=address.get("city") if isinstance(address, dict) else None,
        website=row.get("website"),
    )
