"""Buy the shipping label of a shipment, for no more than a set price."""

from asyncio import timeout
from collections.abc import Awaitable
from decimal import Decimal
from typing import Literal, TypeVar

from pydantic import BaseModel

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
from backend.util.request import HTTPServerError

from ._api import ShipStationAPI, ShipStationError, path_id
from ._claim import claim_purchase
from ._config import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    shipstation_credentials_field,
)
from ._labels import TEST_LABEL, LabelRecord, ShipStationLabel
from ._money import Money, show
from ._purchase import current_price, refuse_a_second_label, shipment_of
from ._rates import RateRecord
from ._records import CurrencyCode, Positive

# A run can be stopped after five minutes. With this limit on each of the three
# checks, the purchase has its full time, so that one is never cut off without
# saying what to check.
CHECK_SECONDS = 50

Checked = TypeVar("Checked")


class Purchase(BaseModel):
    label: ShipStationLabel
    warnings: list[str]


class ShipStationBuyLabelBlock(Block):
    """Checks the price, then buys the label once."""

    # Reaches Redis, for a claim on the shipment that names nobody.
    person_use = PersonUse.NOTHING_OF_THEIRS

    class Input(BlockSchemaInput):
        credentials: CredentialsMetaInput = shipstation_credentials_field()
        shipment_id: str = SchemaField(
            description="The shipment to send, from List ShipStation Shipments"
        )
        carrier_id: str = SchemaField(description="From Compare ShipStation Rates")
        service_code: str = SchemaField(
            description="From Compare ShipStation Rates, e.g. ups_ground", min_length=1
        )
        max_price: Positive = SchemaField(
            description=(
                "The most to pay, insurance, surcharges, duties and taxes included. "
                "If the label costs more, nothing is bought"
            ),
        )
        currency: CurrencyCode = SchemaField(
            advanced=False,
            default="USD",
            description="What max_price is in, e.g. USD or GBP",
        )
        package_type: str = SchemaField(
            default="",
            description=(
                "From Compare ShipStation Rates, e.g. medium_flat_rate_box. Needed "
                "only when the service has a price for several"
            ),
            advanced=True,
        )
        label_size: Literal["4x6", "letter"] = SchemaField(
            default="4x6",
            description="4x6 inches for a label printer, or a letter page",
            advanced=True,
        )

        def objection_to(self, price: Money | None) -> str:
            """Why this price is not within the limit, or nothing if it is."""
            limit = Decimal(str(self.max_price))
            wanted = self.currency
            if price is None:
                return "ShipStation did not give one clear price for this label."
            cost = f"{show(price.amount)} {price.currency}"
            if price.currency != wanted:
                return f"This label costs {cost}, but max_price is in {wanted}."
            if price.amount > limit:
                return f"This label costs {cost}, over the limit of {show(limit)}."
            return ""

    class Output(BlockSchemaOutput):
        label_id: str = SchemaField(description="For Track Package and Void Label")
        tracking_number: str = SchemaField(description="The carrier's tracking number")
        label_url: str = SchemaField(
            description="PDF to print, for 90 days. Anyone with the link can open it"
        )
        price_paid: str = SchemaField(
            description="What the label cost, shipping and insurance together; empty "
            "if not given. Duties and taxes, which max_price covers too, are not in it"
        )
        currency: str = SchemaField(description="What price_paid is in")
        is_test: bool = SchemaField(
            description="True for a sandbox label: nothing was paid, and it can't be used"
        )
        warnings: list[str] = SchemaField(
            description="What to check before handing the parcel over"
        )
        label: ShipStationLabel = SchemaField(description="The whole label")

    def __init__(self):
        super().__init__(
            id="c3f94b12-a2a3-4235-94e6-40f8be3bbd91",
            description=(
                "Buy the shipping label for a shipment in ShipStation. Spends the "
                "account's money. It checks the price first and buys nothing above "
                "your maximum, or if the shipment already has a label. The carrier "
                "can still bill more later if the parcel is bigger or heavier than "
                "ShipStation says."
            ),
            categories={BlockCategory.DATA},
            input_schema=ShipStationBuyLabelBlock.Input,
            output_schema=ShipStationBuyLabelBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "shipment_id": TEST_LABEL.shipment_id,
                "carrier_id": "se-5904054",
                "service_code": "ups_ground",
                "max_price": 20,
            },
            test_output=[
                ("label_id", TEST_LABEL.label_id),
                ("tracking_number", TEST_LABEL.tracking_number),
                ("label_url", TEST_LABEL.label_url),
                ("price_paid", "17.58"),
                ("currency", "USD"),
                ("is_test", False),
                ("warnings", []),
                ("label", TEST_LABEL),
            ],
            test_mock={
                "buy": lambda credentials, data: Purchase(label=TEST_LABEL, warnings=[])
            },
            effect=BlockEffect.EXTERNAL,
            display_name="Buy ShipStation Label",
        )

    @staticmethod
    async def buy(credentials: APIKeyCredentials, data: Input) -> Purchase:
        api = ShipStationAPI(credentials)
        shipment_id = path_id(data.shipment_id, "shipment")
        carrier_id = path_id(data.carrier_id, "carrier")
        # Only the account that has the shipment gets to claim it.
        await _in_time(shipment_of(api, shipment_id))
        claim = await claim_purchase(shipment_id, api.is_test)
        try:
            await _in_time(refuse_a_second_label(api, shipment_id))
            rate = await _in_time(
                current_price(
                    api,
                    shipment_id,
                    carrier_id,
                    data.service_code.strip(),
                    data.package_type.strip(),
                )
            )
            if objection := data.objection_to(rate.most_it_can_charge):
                raise ValueError(f"{objection} Nothing was bought.")
            rate_id = path_id(rate.rate_id, "rate")
        except BaseException:
            await claim.release()
            raise
        try:
            # The rate keeps the price that was just checked.
            label = await api.write(
                LabelRecord,
                "POST",
                f"/v2/labels/rates/{rate_id}",
                {
                    "label_format": "pdf",
                    "label_layout": data.label_size,
                    "label_download_type": "url",
                },
                if_unknown=(
                    "The label may have been bought. Look for it with List "
                    f"ShipStation Labels and shipment_id {shipment_id} before "
                    "trying again."
                ),
            )
        except ShipStationError:
            # A plain refusal. Without a clear answer, the claim stays.
            await claim.release()
            raise
        await claim.settle()
        if label.status == "error":
            raise ValueError(
                f"ShipStation made label {label.label_id}, but reports an error with "
                "it. Check it in ShipStation before trying again."
            )
        return Purchase(
            label=label.shown(api.is_test),
            warnings=_warnings(label, rate, data),
        )

    async def run(
        self, input_data: Input, *, credentials: APIKeyCredentials, **kwargs
    ) -> BlockOutput:
        purchase = await self.buy(credentials, input_data)
        label = purchase.label
        yield "label_id", label.label_id
        yield "tracking_number", label.tracking_number
        yield "label_url", label.label_url
        yield "price_paid", label.cost
        yield "currency", label.currency
        yield "is_test", label.is_test
        yield "warnings", purchase.warnings
        yield "label", label


async def _in_time(check: Awaitable[Checked]) -> Checked:
    try:
        async with timeout(CHECK_SECONDS):
            return await check
    except TimeoutError:
        raise HTTPServerError(
            "ShipStation took too long to answer, so nothing was bought. Try again "
            "in a few minutes.",
            504,
        ) from None


def _warnings(
    label: LabelRecord, rate: RateRecord, data: ShipStationBuyLabelBlock.Input
) -> list[str]:
    warnings = rate.shown().warnings
    if not label.cost:
        warnings.append(
            "The label is bought, but ShipStation gave no clear cost for it. The price "
            "it quoted before was within max_price."
        )
    elif objection := data.objection_to(label.cost):
        warnings.append(
            f"{objection} ShipStation quoted a price within it, and the label is "
            "bought. Void it if that is too much."
        )
    if label.status == "processing":
        warnings.append(
            "ShipStation is still making this label. Get its link from List "
            "ShipStation Labels in a minute."
        )
    return warnings
