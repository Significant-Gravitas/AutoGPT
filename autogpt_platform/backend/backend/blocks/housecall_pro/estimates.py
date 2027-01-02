"""List Housecall Pro estimates."""

from pydantic import BaseModel, Field

from backend.blocks._person import PersonUse
from backend.sdk import Block, BlockCategory, BlockEffect, BlockOutput, SchemaField

from ._api import HousecallProAPI
from ._config import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    HousecallProCredentials,
)
from ._money import dollars
from ._paging import (
    Listing,
    ListOutput,
    Page,
    ScheduledListInput,
    page_of,
    paging_outputs,
)
from ._records import (
    AddressRecord,
    PersonRecord,
    RecordId,
    ScheduleRecord,
    Text,
    Visit,
    names,
    visit,
)


class EstimateOption(BaseModel):
    name: str = ""
    total: str | None = Field(default=None, description='The price, as "125.00"')
    approval: str = Field(
        default="",
        description=(
            "approved, declined, pro approved, pro declined, awaiting response "
            "or expired; empty before anybody was asked"
        ),
    )


class HousecallProEstimate(BaseModel):
    id: str
    number: str = Field(default="", description="The estimate's number")
    status: str = Field(default="", description="Where the estimate visit stands")
    customer_id: str = ""
    customer: str = Field(default="", description="The customer's name")
    address: str = Field(default="", description="The service address on one line")
    schedule: Visit = Field(default_factory=Visit)
    crew: list[str] = Field(
        default_factory=list, description="Names of the employees assigned"
    )
    options: list[EstimateOption] = Field(
        default_factory=list,
        description="The choices offered to the customer, each with its own price",
    )


class _OptionRecord(BaseModel):
    name: Text = ""
    total_amount: int | None = None
    approval_status: Text = ""


class _EstimateRecord(BaseModel):
    id: RecordId
    estimate_number: Text = ""
    work_status: Text = ""
    customer: PersonRecord | None = None
    address: AddressRecord | None = None
    schedule: ScheduleRecord | None = None
    assigned_employees: list[PersonRecord] | None = None
    options: list[_OptionRecord] | None = None

    def estimate(self) -> HousecallProEstimate:
        return HousecallProEstimate(
            id=self.id,
            number=self.estimate_number,
            status=self.work_status,
            customer_id=self.customer.id if self.customer else "",
            customer=self.customer.name if self.customer else "",
            address=self.address.one_line() if self.address else "",
            schedule=visit(self.schedule),
            crew=names(self.assigned_employees),
            options=[
                EstimateOption(
                    name=option.name,
                    total=dollars(option.total_amount),
                    approval=option.approval_status,
                )
                for option in self.options or []
            ],
        )


class _Estimates(Listing):
    estimates: list[_EstimateRecord]


_TEST_ESTIMATE = HousecallProEstimate(
    id="csr_1",
    number="208",
    status="scheduled",
    customer_id="cus_1",
    customer="Sam Patel",
    address="123 Main St, Tulsa, OK 74103",
    schedule=Visit(
        start="2026-03-23T09:00:00-05:00",
        end="2026-03-23T10:00:00-05:00",
        time_zone="America/Chicago",
        arrival_window_minutes=0,
    ),
    crew=["Linda Park"],
    options=[
        EstimateOption(
            name="Tankless heater", total="2400.00", approval="awaiting response"
        )
    ],
)


class HousecallProListEstimatesBlock(Block):
    """List estimates for a period or a customer."""

    person_use = PersonUse.CANT_TELL

    class Input(ScheduledListInput):
        pass

    class Output(ListOutput):
        estimates: list[HousecallProEstimate] = SchemaField(
            description="Estimates with their options, prices and approvals"
        )

    def __init__(self):
        super().__init__(
            id="7c04250b-cf5d-4f36-a811-19e1164f24c4",
            description=(
                "List Housecall Pro estimates for a period, a customer or a "
                "status, with each option's price and whether it was approved. "
                "They come most recently created first. A period covers "
                "estimates whose visit starts in it, so it leaves out "
                "unscheduled ones."
            ),
            categories={BlockCategory.CRM},
            input_schema=HousecallProListEstimatesBlock.Input,
            output_schema=HousecallProListEstimatesBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={"credentials": TEST_CREDENTIALS_INPUT, "customer_id": "cus_1"},
            test_output=[
                ("estimates", [_TEST_ESTIMATE]),
                ("total_count", 1),
                ("has_more", False),
            ],
            test_mock={
                "list_estimates": lambda *args: Page(rows=[_TEST_ESTIMATE], total=1)
            },
            effect=BlockEffect.READ,
            display_name="List Housecall Pro Estimates",
        )

    @staticmethod
    async def list_estimates(
        credentials: HousecallProCredentials, input_data: Input
    ) -> Page[HousecallProEstimate]:
        api = HousecallProAPI(credentials)
        params = await input_data.filters(api)
        found = await api.get(_Estimates, "/estimates", params)
        rows = [record.estimate() for record in found.estimates]
        return page_of(rows, found, input_data.page)

    async def run(
        self, input_data: Input, *, credentials: HousecallProCredentials, **kwargs
    ) -> BlockOutput:
        found = await self.list_estimates(credentials, input_data)
        yield "estimates", found.rows
        async for output in paging_outputs(found):
            yield output
