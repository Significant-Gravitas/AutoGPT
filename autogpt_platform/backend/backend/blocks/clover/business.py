"""Say which Clover business is connected."""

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

from ._api import CloverAPI
from ._business import CloverBusiness, get_merchant, get_settings
from ._config import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    CloverCredentials,
    CloverCredentialsInput,
    clover_credentials_field,
)

TEST_BUSINESS = CloverBusiness(
    merchant_id="7R56PZ0Z0EAB1",
    name="Corner Coffee",
    time_zone="America/Chicago",
    currency="USD",
    prices_include_tax=False,
)


class CloverGetBusinessBlock(Block):
    """The connected business's name, time zone and currency."""

    person_use = PersonUse.CANT_TELL

    class Input(BlockSchemaInput):
        credentials: CloverCredentialsInput = clover_credentials_field()

    class Output(BlockSchemaOutput):
        business: CloverBusiness = SchemaField(description="The connected business")
        name: str = SchemaField(description="Its name in Clover")
        time_zone: str = SchemaField(
            description="The time zone the other Clover blocks count days in"
        )

    def __init__(self):
        super().__init__(
            id="eaa4df98-7021-452d-8517-5b3ac3e35b78",
            description=(
                "Get the connected Clover business's name, time zone and currency, "
                "e.g. to work out which day it is there."
            ),
            categories={BlockCategory.DATA},
            input_schema=CloverGetBusinessBlock.Input,
            output_schema=CloverGetBusinessBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={"credentials": TEST_CREDENTIALS_INPUT},
            test_output=[
                ("business", TEST_BUSINESS),
                ("name", TEST_BUSINESS.name),
                ("time_zone", TEST_BUSINESS.time_zone),
            ],
            test_mock={"get_business": lambda credentials: TEST_BUSINESS},
            effect=BlockEffect.READ,
            display_name="Get Clover Business",
        )

    @staticmethod
    async def get_business(credentials: CloverCredentials) -> CloverBusiness:
        api = CloverAPI(credentials)
        merchant = await get_merchant(api)
        settings = await get_settings(api)
        return CloverBusiness(
            merchant_id=merchant.id,
            name=merchant.name or "",
            time_zone=settings.zone.key,
            currency=settings.currency,
            prices_include_tax=settings.prices_include_tax,
        )

    async def run(
        self, input_data: Input, *, credentials: CloverCredentials, **kwargs
    ) -> BlockOutput:
        business = await self.get_business(credentials)
        yield "business", business
        yield "name", business.name
        yield "time_zone", business.time_zone
